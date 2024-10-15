using System.Collections.Generic;
using System.Diagnostics;
using TorchSharp;

public static class ModelLoader
{
    public static torch.ScalarType DType => torch.ScalarType.Float16;

    private const string TokenizerLlama3Model = "gpt2";
    private const string Llama3Pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    private const string QWen2Pattern = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    public static Model LoadModel(string modelPath, int contextLength)
    {
        var gguf = GGUF.LoadModel(modelPath);
        var metadata = gguf.Metadata;

        // Load vocabulary and tokenizer
        var vocabulary = LoadVocabulary(metadata);
        var tokenizer = CreateTokenizer(metadata, vocabulary, modelPath);

        // Configuration settings from the model metadata
        int modelContextLength = metadata.ContextLength;
        if (contextLength < 0 || modelContextLength < contextLength)
        {
            contextLength = modelContextLength;
        }

        var config = new Configuration(
             metadata.EmbeddingLength,
             metadata.FeedForwardLength,
             metadata.BlockCount,
             metadata.AttentionHeadCount,
             metadata.AttentionHeadCountKV,
            //metadata.ContainsKey("llama.attention.head_count_kv") ?
            //Convert.ToInt32(metadata["llama.attention.head_count_kv"]) : Convert.ToInt32(metadata["llama.attention.head_count"]),
            vocabulary.Size,
            contextLength,
            false,
            metadata.AttentionLayerNormRMSEpsilon,
            metadata.RopeFreqBase
        );

        // Load the weights from the GGUF file
        var tensorEntries = gguf.Tensors;
        var weights = LoadWeights(tensorEntries, config, metadata);

        return new Model(config, tokenizer, weights, metadata);
    }

    private static Vocabulary LoadVocabulary(Dictionary<string, object> metadata)
    {
        string model = (string)metadata["tokenizer.ggml.model"];
        if (
            !(model == TokenizerLlama3Model || model == "llama") //
            )
        {
            throw new InvalidOperationException($"Expected tokenizer model '{TokenizerLlama3Model}', but found '{model}'");
        }

        string[] tokens = ((object[])metadata["tokenizer.ggml.tokens"]).OfType<string>().ToArray();
        //var me = tokens.Where(t => t.StartsWith("我")).ToArray();
        return new Vocabulary(tokens);
    }

    private static Tokenizer CreateTokenizer(Dictionary<string, object> metadata, Vocabulary vocabulary, string modelFilePath)
    {
        int[] tokenTypes = ((object[])metadata["tokenizer.ggml.token_type"]).OfType<int>().ToArray();
        string[] mergeLines = ((object[])metadata["tokenizer.ggml.merges"]).OfType<string>().ToArray();
        var merges = mergeLines
            .Select(line => line.Split(' '))
            .Select(parts => (
                 vocabulary.GetIndex(parts[0]).GetValueOrDefault(-1),
                 vocabulary.GetIndex(parts[1]).GetValueOrDefault(-1)
                )
                )
            .Where(tuple => tuple.Item1 != -1 && tuple.Item2 != -1)
            .ToList();

        int allTokens = vocabulary.Size;
        int baseTokens = vocabulary.GetIndex("<|endoftext|>").GetValueOrDefault(-1);
        if (baseTokens == -1)
        {
            throw new InvalidOperationException("Base token not found");
        }

        int reservedSpecialTokens = allTokens - baseTokens;
        List<string> specialTokensList = vocabulary.tokens.Skip(baseTokens).Take(reservedSpecialTokens).ToList();

        Debug.Assert(specialTokensList.All(token => vocabulary.GetIndex(token).HasValue));

        Dictionary<string, int> specialTokens = specialTokensList
            .Select((token, index) => new { Token = token, Index = baseTokens + index })
            .ToDictionary(item => item.Token, item => item.Index);

        return new Tokenizer(vocabulary, merges, QWen2Pattern, specialTokens, tokenTypes, modelFilePath);
    }
    static void Parallel_Invoke(params Action[] actions)
    {
        foreach (var action in actions)
        {
            action.Invoke();
        }
    }
    private static Weights LoadWeights(Dictionary<string, GGMLTensorEntry> tensorEntries, Configuration config, Dictionary<string, object> metadata)
    {
        var sw = Stopwatch.StartNew();
        var w = new Weights();

        var ropeScaling = metadata.ContainsKey("general.basename") && metadata["general.basename"].Equals("Meta-Llama-3.1".ToLower());

        var configLayerCount = config.NumberOfLayers;
        Parallel_Invoke(() =>
        {
            var embeddingTokenTables = GGUF.LoadQuantized(tensorEntries["token_embd.weight"]);
            var dim = embeddingTokenTables.Entry.Dimensions;
            w.TokenEmbeddingTable = torch.tensor(embeddingTokenTables.Data, dtype: DType).reshape(dim[1], dim[0]);//1
            Console.WriteLine(w.TokenEmbeddingTable);

        }, () =>
        {
            w.RmsFinalWeight = torch.tensor(GGUF.LoadQuantized(tensorEntries["output_norm.weight"]).Data, dtype: DType);//14
        },
        () =>
        {
            var Wcls = GGUF.LoadQuantized(tensorEntries["output.weight"]);//17
            w.TWcls = torch.tensor(Wcls.Data, dtype: DType).reshape(Wcls.Entry.Dimensions[1], Wcls.Entry.Dimensions[0]);
        }, () =>
        {
            //embeddingTokenTables.GetFloat(0);
            var raw = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_norm.weight"]);//2
            w.RmsAttWeight = torch.tensor(raw.SelectMany(x => x.Data).ToArray(), dtype: DType).reshape(raw.Length, -1);
            var Wq = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_q.weight"]);//3
            var Wk = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_k.weight"]);//4
            var Wv = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_v.weight"]);//5

            w.TWQ = w.LoadWeights(Wq);
            w.TWK = w.LoadWeights(Wk);
            w.TWV = w.LoadWeights(Wv);

            var QBias = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_q.bias"]);//6
            var KBias = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_k.bias"]);//7
            var VBias = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_v.bias"]);//8

            w.TQBias = torch.tensor(QBias.SelectMany(x => x.Data).ToArray(), dtype: DType).reshape(QBias.Length, -1);
            w.TKBias = torch.tensor(KBias.SelectMany(x => x.Data).ToArray(), dtype: DType).reshape(KBias.Length, -1);
            w.TVBias = torch.tensor(VBias.SelectMany(x => x.Data).ToArray(), dtype: DType).reshape(VBias.Length, -1);

            var wo = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_output.weight"]);//9
            w.TWO = w.LoadWeights(wo);

            var rfw = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_norm.weight"]);//10
            w.RmsFfnWeight = torch.tensor(rfw.SelectMany(x => x.Data).ToArray(), dtype: DType).reshape(rfw.Length, -1);

            var W1 = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_gate.weight"]);//11
            var W2 = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_down.weight"]);//12
            var W3 = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_up.weight"]);//13
            w.TW1 = w.LoadWeights(W1);
            w.TW2 = w.LoadWeights(W2);
            w.TW3 = w.LoadWeights(W3);

            LoadRopeWeight(config, w);
            //var freqFactors = RoPE.PrecomputeFreqsCis(config.ContextLength, config.HeadSize, config.RopeTheta);

            //var FreqCisRealTensorEntry = new GGMLTensorEntry("FreqCisReal", GGMLType.F32, [freqFactors.Item1.Length], Array.Empty<byte>());
            //var FreqCisImagTensorEntry = new GGMLTensorEntry("FreqCisImag", GGMLType.F32, [freqFactors.Item1.Length], Array.Empty<byte>());

            //w.FreqCisReal = new ArrayFloatTensor(freqFactors.Item1, FreqCisRealTensorEntry);//15
            //w.FreqCisImag = new ArrayFloatTensor(freqFactors.Item2, FreqCisImagTensorEntry);//16


            //w.FreqCisImag.LoadToGPU();
            //w.FreqCisReal.LoadToGPU();
        });
        sw.Stop();
        Console.WriteLine($"加载权重用时:{sw.ElapsedMilliseconds}");
        return w;
    }

    private static void LoadRopeWeight(Configuration config, Weights w)
    {
        // 修改 PrecomputeFreqsCis 方法
        (float[,,], float[,,]) PrecomputeFreqsCis(int contextLength, int numHeads, int headSize, double theta)
        {
            Debug.Assert(headSize % 2 == 0);
            var real = new float[contextLength, numHeads, headSize / 2];
            var imag = new float[contextLength, numHeads, headSize / 2];

            for (int pos = 0; pos < contextLength; ++pos)
            {
                for (int head = 0; head < numHeads; ++head)
                {
                    for (int i = 0; i < headSize / 2; ++i)
                    {
                        float freq = (float)(1.0 / Math.Pow(theta, (2.0 * i) / headSize));
                        float val = pos * freq;
                        real[pos, head, i] = (float)Math.Cos(val);
                        imag[pos, head, i] = (float)Math.Sin(val);
                    }
                }
            }

            return (real, imag);
        }

        // 在加载代码中使用新的预计算方法 float[,,,] realFactors,imagFactors是
        var (realFactors, imagFactors) = PrecomputeFreqsCis(config.ContextLength, config.NumberOfHeads, config.HeadSize, config.RopeTheta);

        // 创建复数张量
        var freqCisComplex = torch.complex(
            torch.tensor(realFactors),
            torch.tensor(imagFactors)
        );

        // 将复数张量存储在 w.FreqCIS 中
        w.FreqCIS = freqCisComplex;

        // 如果您仍然需要单独的实部和虚部张量，可以这样处理
        var FreqCisRealTensorEntry = new GGMLTensorEntry("FreqCisReal", GGMLType.F32, new[] { config.ContextLength, config.NumberOfHeads, config.HeadSize / 2 }, Array.Empty<byte>());
        var FreqCisImagTensorEntry = new GGMLTensorEntry("FreqCisImag", GGMLType.F32, new[] { config.ContextLength, config.NumberOfHeads, config.HeadSize / 2 }, Array.Empty<byte>());

        //w.FreqCisReal = new ArrayFloatTensor(realFactors.Cast<float>().ToArray(), FreqCisRealTensorEntry);
        //w.FreqCisImag = new ArrayFloatTensor(imagFactors.Cast<float>().ToArray(), FreqCisImagTensorEntry);
        Console.WriteLine($"FreqCIS shape: [{string.Join(", ", w.FreqCIS.shape)}]");
        Console.WriteLine($"Expected shape: [{config.ContextLength}, {config.NumberOfHeads}, {config.HeadSize / 2}]");

        if (w.FreqCIS.shape[0] != config.ContextLength ||
            w.FreqCIS.shape[1] != config.NumberOfHeads ||
            w.FreqCIS.shape[2] != config.HeadSize / 2)
        {
            throw new InvalidOperationException($"Loaded FreqCIS tensor has incorrect shape. " +
                $"Expected: [{config.ContextLength}, {config.NumberOfHeads}, {config.HeadSize / 2}], " +
                $"but got: [{string.Join(", ", w.FreqCIS.shape)}]");
        }

        // 可选：检查一些值
        Console.WriteLine("First few values of FreqCIS:");
        Console.WriteLine(w.FreqCIS.narrow(0, 0, 1).narrow(1, 0, 1).narrow(2, 0, 5));

        // 可选：检查实部和虚部的范围
        //Console.WriteLine($"Real part range: {w.FreqCIS.real().min()} to {w.FreqCIS.real().max()}");
        //Console.WriteLine($"Imaginary part range: {w.FreqCIS.imag().min()} to {w.FreqCIS.imag().max()}");
    }

    //    Llama.Weights qw = new Llama.Weights(
    //        token_embedding_table = tokenEmbeddingTable,  1
    //        attn_norm = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".attn_norm.weight")), 2
    //        wq = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".attn_q.weight")), 3
    //        wk = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".attn_k.weight")), 4
    //        wv = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".attn_v.weight")), 5

    //        q_bias = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".attn_q.bias")), 6
    //        k_bias = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".attn_k.bias")), 7
    //        v_bias = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".attn_v.bias")), 8

    //        attn_output = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".attn_output.weight")), 9 
    //        ffn_norm = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".ffn_norm.weight")), 10
    //        w1 = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".ffn_gate.weight")), // w1 11
    //        w2 = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".ffn_down.weight")), // w2 12
    //        w3 = loadArrayOfQuantized(config.numberOfLayers, i->tensorEntries.get("blk." + i + ".ffn_up.weight")), // w3 13
    //        output_norm = loadQuantized(tensorEntries.get("output_norm.weight")), 14
    //        ropeFreqsReal = new ArrayFloatTensor(ropeFreqsReal), 15
    //        ropeFreqsImag = new ArrayFloatTensor(ropeFreqsImag), 16
    //        wcls = tensorEntries.containsKey("output.weight") 17
    //                ? loadQuantized(tensorEntries.get("output.weight"))
    //                : tokenEmbeddingTable // weights are shared
    //);
    //this.token_embedding_table 1
    //this.rms_att_weight 2
    //this.wq = wq; 3
    //this.wk = wk; 4
    //this.wv = wv; 5

    //this.q_bias = q_bias; 6
    //this.k_bias = k_bias; 7
    //this.v_bias = v_bias; 8

    //this.wo = wo; 9
    //this.rms_ffn_weight = rms_ffn_weight; 10
    //this.w1 = w1; 11
    //this.w2 = w2; 12
    //this.w3 = w3; 13
    //this.rms_final_weight = rms_final_weight; 14
    //this.freq_cis_real = freq_cis_real; 15
    //this.freq_cis_imag = freq_cis_imag; 16
    //this.wcls = wcls; 17


    private static FloatTensor[] LoadQuantizedTensorArray(int count, Func<int, GGMLTensorEntry> tensorInfoFunc)
    {
        var tensors = new FloatTensor[count];
        var parallelOptions = new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount - 2 };

        Parallel.For(0, count, parallelOptions, i =>
        {
            tensors[i] = GGUF.LoadQuantized(tensorInfoFunc(i));
        });
        return tensors;
    }

    private static FloatTensor[] LoadQuantizedTensorArrayX(int count, Func<int, GGMLTensorEntry> tensorInfoFunc)
    {
        var tensors = new FloatTensor[count];
        for (int i = 0; i < count; i++)
        {
            tensors[i] = GGUF.LoadQuantized(tensorInfoFunc(i));
        }
        return tensors;
    }

    private static FloatBuffer[] LoadFloatBufferArray(int count, Func<int, GGMLTensorEntry> tensorInfoFunc)
    {
        var buffers = new FloatBuffer[count];
        for (int i = 0; i < count; i++)
        {
            buffers[i] = GGUF.ToFloatBuffer(tensorInfoFunc(i));
        }
        return buffers;
    }
}
