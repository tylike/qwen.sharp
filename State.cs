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
    public Tensor X;

    /// <summary>
    /// Shape: [config.Dim]
    /// </summary>
    public Tensor XB;

    /// <summary>
    /// Shape: [config.Dim]
    /// </summary>
    public Tensor XB2;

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
    public Tensor Q;

    /// <summary>
    /// Shape: [KVDim]
    /// </summary>
    public Tensor K;

    /// <summary>
    /// Shape: [KVDim]
    /// </summary>
    public Tensor V;

    /// <summary>
    /// Shape: [config.VocabularySize]
    /// </summary>
    public Tensor Logits;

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

        X = zeros(config.Dim, dtype: Model.DType);
        XB = zeros(config.Dim, dtype: Model.DType);
        XB2 = zeros(config.Dim, dtype: Model.DType);
        HB = zeros(config.HiddenDim, dtype: Model.DType);
        HB2 = zeros(config.HiddenDim, dtype: Model.DType);
        Q = zeros(config.Dim, dtype: Model.DType);
        K = zeros(kvDim, dtype: Model.DType);
        V = zeros(kvDim, dtype: Model.DType);
        Logits = zeros(config.VocabularySize, dtype: Model.DType);
        KeyCache = zeros(config.NumberOfLayers, config.ContextLength, kvDim, dtype: Model.DType);
        ValueCache = zeros(config.NumberOfLayers, config.ContextLength, kvDim, dtype: Model.DType);

        Attention = zeros(14,8192, dtype: Model.DType);
    }
}