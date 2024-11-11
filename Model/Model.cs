using LLama;
using System;
using System.Diagnostics;
using System.Numerics;
using System.Windows.Markup;
using TorchSharp;
/// <summary>
/// java中对应的类名是llama
/// </summary>
public partial class Model
{
    public Configuration Configuration { get; }
    public Tokenizer Tokenizer { get; }
    public Weights ModelWeights { get; }
    public Metadata Metadata { get; }

    public Model(Configuration configuration, Tokenizer tokenizer, Weights weights, Metadata metadata)
    {
        Configuration = configuration;
        Tokenizer = tokenizer;
        ModelWeights = weights;
        Metadata = metadata;
    }

    public State CreateNewState() => new State(Configuration)
    {
        LatestToken = Tokenizer.Encode("<|im_start|>", true).First()
        //Tokenizer.SpecialTokens["<|begin_of_text|>"] llama3
    };
}

public partial class Model
{
    public static torch.ScalarType DType => torch.ScalarType.Float32;

    private const string TokenizerLlama3Model = "gpt2";
    public static Model LoadModel(string modelPath, int contextLength)
    {
        var gguf = GGUF.LoadModel(modelPath);
        var metadata = gguf.Metadata;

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
            0,
            contextLength,
            false,
            metadata.AttentionLayerNormRMSEpsilon,
            metadata.RopeFreqBase
        );

        // Load the weights from the GGUF file
        var tensorEntries = gguf.Tensors;

        Weights weights = null;
        Tokenizer tokenizer = null;

        //weights = LoadWeights(tensorEntries, config, metadata);
        //tokenizer = new Tokenizer(modelPath);

        Task.WhenAll(
            Task.Run(() => weights = LoadWeights(tensorEntries, config, metadata)),
            Task.Run(() => tokenizer = new Tokenizer(modelPath))
        ).Wait();

        return new Model(config, tokenizer, weights, metadata);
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
        Parallel.Invoke(() =>
        {
            var embeddingTokenTables = tensorEntries["token_embd.weight"];// GGUF.LoadQuantized(tensorEntries["token_embd.weight"]);
            var dim = embeddingTokenTables.Dimensions;
            w.TokenEmbeddingTable = torch.tensor(embeddingTokenTables.GetFloats(), dtype: DType).reshape(dim[1], dim[0]);//1
            Console.WriteLine(w.TokenEmbeddingTable);
            config.VocabularySize = dim[1];
        }, () =>
        {
            w.RmsFinalWeight = new TorchSharp.Modules.Parameter(
                torch.tensor(tensorEntries["output_norm.weight"].GetFloats(), dtype: DType)
                )
                ;//14
        },
        () =>
        {
            var Wcls = tensorEntries["output.weight"];//17
            w.Wcls = new TorchSharp.Modules.Parameter(
                torch.tensor(Wcls.GetFloats(), dtype: DType).reshape(Wcls.Dimensions[1], Wcls.Dimensions[0])
                );
        }, () =>
        {
            //embeddingTokenTables.GetFloat(0);
            var raw = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_norm.weight"]);//2
            w.RmsAttWeight = torch.tensor(raw.SelectMany(x => x.GetFloats()).ToArray(), dtype: DType).reshape(raw.Length, -1);
            var Wq = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_q.weight"]);//3
            var Wk = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_k.weight"]);//4
            var Wv = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_v.weight"]);//5

            w.WQ = w.LoadWeights(Wq);
            w.WK = w.LoadWeights(Wk);
            w.WV = w.LoadWeights(Wv);

            var QBias = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_q.bias"]);//6
            var KBias = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_k.bias"]);//7
            var VBias = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_v.bias"]);//8

            w.QBias = torch.tensor(QBias.SelectMany(x => x.GetFloats()).ToArray(), dtype: DType).reshape(QBias.Length, -1);
            w.KBias = torch.tensor(KBias.SelectMany(x => x.GetFloats()).ToArray(), dtype: DType).reshape(KBias.Length, -1);
            w.VBias = torch.tensor(VBias.SelectMany(x => x.GetFloats()).ToArray(), dtype: DType).reshape(VBias.Length, -1);

            var wo = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.attn_output.weight"]);//9
            w.WO = w.LoadWeights(wo);

            var rfw = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_norm.weight"]);//10
            w.RmsFfnWeight = torch.tensor(rfw.SelectMany(x => x.GetFloats()).ToArray(), dtype: DType).reshape(rfw.Length, -1);

            var W1 = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_gate.weight"]);//11
            var W2 = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_down.weight"]);//12
            var W3 = LoadQuantizedTensorArray(configLayerCount, i => tensorEntries[$"blk.{i}.ffn_up.weight"]);//13
            w.W1 = w.LoadWeights(W1);
            w.W2 = w.LoadWeights(W2);
            w.W3 = w.LoadWeights(W3);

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
    }
    private static GGMLTensorEntry[] LoadQuantizedTensorArray(int count, Func<int, GGMLTensorEntry> tensorInfoFunc)
    {
        var tensors = new GGMLTensorEntry[count];
        var parallelOptions = new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount - 2 };

        Parallel.For(0, count, parallelOptions, i =>
        {
            tensors[i] = tensorInfoFunc(i);
        });
        return tensors;
    }
}
