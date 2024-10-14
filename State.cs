using TorchSharp;
using static TorchSharp.torch;
public class Info
{
    public const int KVDim = 128;
    public const int Dim = 896;
}
public class State
{
    public FloatTensor X;
    /// <summary>
    /// config.dim:896
    /// </summary>
    public FloatTensor XB;
    public FloatTensor XB2;
    public FloatTensor HB;
    public FloatTensor HB2;
    /// <summary>
    /// 896
    /// </summary>
    public Tensor TQ;
    //public FloatTensor Q;
    /// <summary>
    /// 128
    /// </summary>
    public Tensor TK;
    //public FloatTensor K;

    ///// <summary>
    ///// 128
    ///// </summary>
    public torch.Tensor TV;



    public FloatTensor Attention;
    public FloatTensor Logits;
    ///// <summary>
    ///// 1维表示的(config.NumberOfLayers:24, config.ContextLength:8192, kvDim:128)
    ///// </summary>
    //public FloatTensor[] KeyCache;
    ///// <summary>
    ///// 1维表示的(config.NumberOfLayers:24, config.ContextLength:8192, kvDim:128)
    ///// </summary>
    //public FloatTensor[] ValueCache;

    /// <summary>
    /// (config.NumberOfLayers:24, config.ContextLength:8192, kvDim:128)
    /// </summary>
    public Tensor TKeyCache ;
    /// <summary>
    /// (config.NumberOfLayers:24, config.ContextLength:8192, kvDim:128)
    /// </summary>
    public Tensor TValueCache;
    Configuration config;
    public int LatestToken;
    public int KVDim => (config.Dim * config.NumberOfKeyValueHeads) / config.NumberOfHeads;

    public State(Configuration config)
    {
        this.config = config;
        int kvDim = KVDim;

        X = ArrayFloatTensor.Allocate(config.Dim, "State.X");
        XB = ArrayFloatTensor.Allocate(config.Dim, "State.XB");
        XB2 = ArrayFloatTensor.Allocate(config.Dim, "State.XB2");
        HB = ArrayFloatTensor.Allocate(config.HiddenDim, "State.HB");
        HB2 = ArrayFloatTensor.Allocate(config.HiddenDim, "State.HB2");
        //Q = ArrayFloatTensor.Allocate(config.Dim, "State.Q");
        //K = ArrayFloatTensor.Allocate(kvDim, "State.K");
        //V = ArrayFloatTensor.Allocate(kvDim, "State.V");
        TQ = torch.zeros(config.Dim);
        TK = torch.zeros(kvDim);
        TV = torch.zeros(kvDim);

        Attention = ArrayFloatTensor.Allocate([config.NumberOfHeads, config.ContextLength], "Attention");
        Logits = ArrayFloatTensor.Allocate(config.VocabularySize, "State.Logits");

        TKeyCache = torch.zeros(config.NumberOfLayers, config.ContextLength, kvDim);
        TValueCache = torch.zeros(config.NumberOfLayers, config.ContextLength, kvDim);

        // Initialize keyCache
        //this.KeyCache = Enumerable.Range(0, config.NumberOfLayers)
        //    .Select(_ => ArrayFloatTensor.Allocate([config.ContextLength, kvDim], "KeyCache"))
        //    .ToArray();

        // Initialize valueCache
        //this.ValueCache = Enumerable.Range(0, config.NumberOfLayers)
        //    .Select(_ => ArrayFloatTensor.Allocate([config.ContextLength, kvDim], "ValueCache"))
        //    .ToArray();

    }
}
