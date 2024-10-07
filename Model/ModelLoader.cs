using System.Diagnostics;

public static class ModelLoader
{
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

    private static Weights LoadWeights(Dictionary<string, GGMLTensorEntry> tensorEntries, Configuration config, Dictionary<string, object> metadata)
    {
        var sw = Stopwatch.StartNew();
        var w = new Weights();

        var ropeScaling = metadata.ContainsKey("general.basename") && metadata["general.basename"].Equals("Meta-Llama-3.1".ToLower());
        var freqFactors = RoPE.PrecomputeFreqsCis(config.ContextLength, config.HeadSize, config.RopeTheta);

        var configLayerCount = config.NumberOfLayers;
        Parallel.Invoke(() =>
        {
            var embeddingTokenTables = GGUF.LoadQuantized(tensorEntries["token_embd.weight"]);
            w.TokenEmbeddingTable = embeddingTokenTables;//1

        }, () =>
        {
            w.RmsFinalWeight = GGUF.LoadQuantized(tensorEntries["output_norm.weight"]);//14
        },
        () =>
        {
            w.Wcls = GGUF.LoadQuantized(tensorEntries["output.weight"]);//17
        }, () =>
        {
            //embeddingTokenTables.GetFloat(0);

            w.RmsAttWeight = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_norm.weight"]);//2
            w.Wq = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_q.weight"]);//3
            w.Wk = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_k.weight"]);//4
            w.Wv = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_v.weight"]);//5

            w.QBias = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_q.bias"]);//6
            w.KBias = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_k.bias"]);//7
            w.VBias = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_v.bias"]);//8
            w.Wo = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_output.weight"]);//9

            w.RmsFfnWeight = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_norm.weight"]);//10

            w.W1 = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_gate.weight"]);//11
            w.W2 = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_down.weight"]);//12
            w.W3 = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_up.weight"]);//13

            var FreqCisRealTensorEntry = new GGMLTensorEntry("FreqCisReal", GGMLType.F32, [freqFactors.Item1.Length], Array.Empty<byte>());
            var FreqCisImagTensorEntry = new GGMLTensorEntry("FreqCisImag", GGMLType.F32, [freqFactors.Item1.Length], Array.Empty<byte>());

            w.FreqCisReal = new ArrayFloatTensor(freqFactors.Item1, FreqCisRealTensorEntry);//15
            w.FreqCisImag = new ArrayFloatTensor(freqFactors.Item2, FreqCisImagTensorEntry);//16
            w.FreqCisImag.LoadToGPU();
            w.FreqCisReal.LoadToGPU();
        });
        sw.Stop();
        Console.WriteLine($"加载权重用时:{sw.ElapsedMilliseconds}");
        return w;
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
