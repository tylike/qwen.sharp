using TorchSharp;
using static TorchSharp.torch;
public class Info
{
    public const int KVDim = 128;
    public const int Dim = 896;
}
public class State
{
    //public FloatTensor X;
    public torch.Tensor TX;
    /// <summary>
    /// config.dim:896
    /// </summary>
    //public FloatTensor XB;
    public torch.Tensor TXB;
    public torch.Tensor TXB2;
    public torch.Tensor THB;
    public torch.Tensor HB2;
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



    //public FloatTensor Attention;
    public Tensor Logits;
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
    public Tensor TKeyCache;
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

        //X = ArrayFloatTensor.Allocate(config.Dim, "State.X");
        //XB = ArrayFloatTensor.Allocate(config.Dim, "State.XB");
        TX = torch.zeros(config.Dim, dtype: ModelLoader.DType);
        TXB = torch.zeros(config.Dim, dtype: ModelLoader.DType);

        TXB2 = torch.zeros(config.Dim, dtype: ModelLoader.DType);// ArrayFloatTensor.Allocate(config.Dim, "State.XB2");
        THB = torch.zeros(config.Dim, dtype: ModelLoader.DType); //ArrayFloatTensor.Allocate(config.HiddenDim, "State.HB");
        HB2 = torch.zeros(config.HiddenDim, dtype: ModelLoader.DType);// ArrayFloatTensor.Allocate(config.HiddenDim, "State.HB2");
        //Q = ArrayFloatTensor.Allocate(config.Dim, "State.Q");
        //K = ArrayFloatTensor.Allocate(kvDim, "State.K");
        //V = ArrayFloatTensor.Allocate(kvDim, "State.V");
        TQ = torch.zeros(config.Dim, dtype: ModelLoader.DType);
        TK = torch.zeros(kvDim, dtype: ModelLoader.DType);
        TV = torch.zeros(kvDim, dtype: ModelLoader.DType);

        //Attention = ArrayFloatTensor.Allocate([config.NumberOfHeads, config.ContextLength], "Attention");
        Logits = zeros(config.VocabularySize, dtype: ModelLoader.DType); //ArrayFloatTensor.Allocate(config.VocabularySize, "State.Logits");

        TKeyCache = torch.zeros(config.NumberOfLayers, config.ContextLength, kvDim, dtype: ModelLoader.DType);
        TValueCache = torch.zeros(config.NumberOfLayers, config.ContextLength, kvDim, dtype: ModelLoader.DType);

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
