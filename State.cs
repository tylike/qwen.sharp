using TorchSharp;
using static TorchSharp.torch;

public class Info
{
    public const int KVDim = 128;
    public const int Dim = 896;
}

public class State
{
    public Tensor Attention;

    /// <summary>
    /// Shape: [config.Dim]
    /// </summary>
    public Tensor Xt;

    /// <summary>
    /// Shape: [config.Dim]
    /// </summary>
    public Tensor XBt;

    /// <summary>
    /// Shape: [config.Dim]
    /// </summary>
    public Tensor XB2t;

    /// <summary>
    /// Shape: [config.HiddenDim]
    /// </summary>
    public Tensor HB;

    /// <summary>
    /// Shape: [config.HiddenDim]
    /// </summary>
    public Tensor HB2;

    /// <summary>
    /// Shape: [config.Dim]
    /// </summary>
    public Tensor Qt;

    /// <summary>
    /// Shape: [KVDim]
    /// </summary>
    public Tensor Kt;

    /// <summary>
    /// Shape: [KVDim]
    /// </summary>
    public Tensor Vt;

    /// <summary>
    /// Shape: [config.VocabularySize]
    /// </summary>
    public Tensor Logitsx;

    /// <summary>
    /// Shape: [config.NumberOfLayers, config.ContextLength, KVDim]
    /// </summary>
    public Tensor KeyCache;

    /// <summary>
    /// Shape: [config.NumberOfLayers, config.ContextLength, KVDim]
    /// </summary>
    public Tensor ValueCache;

    Configuration config;
    public int LatestToken;
    public int KVDim => (config.Dim * config.NumberOfKeyValueHeads) / config.NumberOfHeads;

    public State(Configuration config)
    {
        this.config = config;
        int kvDim = KVDim;

        Xt = zeros(config.Dim, dtype: Model.DType);
        XBt = zeros(config.Dim, dtype: Model.DType);
        XB2t = zeros(config.Dim, dtype: Model.DType);
        HB = zeros(config.HiddenDim, dtype: Model.DType);
        HB2 = zeros(config.HiddenDim, dtype: Model.DType);
        Qt = zeros(config.Dim, dtype: Model.DType);
        Kt = zeros(kvDim, dtype: Model.DType);
        Vt = zeros(kvDim, dtype: Model.DType);
        //Logits = zeros(config.VocabularySize, dtype: Model.DType);
        KeyCache = zeros(config.NumberOfLayers, config.ContextLength, kvDim, dtype: Model.DType);
        ValueCache = zeros(config.NumberOfLayers, config.ContextLength, kvDim, dtype: Model.DType);

        Attention = zeros(14,8192, dtype: Model.DType);
    }
}