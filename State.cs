public class State
{
    public FloatTensor X;
    public FloatTensor XB;
    public FloatTensor XB2;
    public FloatTensor HB;
    public FloatTensor HB2;
    public FloatTensor Q;
    public FloatTensor K;
    public FloatTensor V;
    public FloatTensor Attention;
    public FloatTensor Logits;
    public FloatTensor[] KeyCache;
    public FloatTensor[] ValueCache;
    public int LatestToken;

    public State(Configuration config)
    {
        int kvDim = (config.Dim * config.NumberOfKeyValueHeads) / config.NumberOfHeads;

        X = ArrayFloatTensor.Allocate(config.Dim, "State.X");
        XB = ArrayFloatTensor.Allocate(config.Dim, "State.XB");
        XB2 = ArrayFloatTensor.Allocate(config.Dim, "State.XB2");
        HB = ArrayFloatTensor.Allocate(config.HiddenDim, "State.HB");
        HB2 = ArrayFloatTensor.Allocate(config.HiddenDim, "State.HB2");
        Q = ArrayFloatTensor.Allocate(config.Dim, "State.Q");
        K = ArrayFloatTensor.Allocate(kvDim, "State.K");
        V = ArrayFloatTensor.Allocate(kvDim, "State.V");

        Attention = ArrayFloatTensor.Allocate([config.NumberOfHeads, config.ContextLength], "Attention");
        Logits = ArrayFloatTensor.Allocate(config.VocabularySize, "State.Logits");


        // Initialize keyCache
        this.KeyCache = Enumerable.Range(0, config.NumberOfLayers)
            .Select(_ => ArrayFloatTensor.Allocate([config.ContextLength, kvDim], "KeyCache"))
            .ToArray();

        // Initialize valueCache
        this.ValueCache = Enumerable.Range(0, config.NumberOfLayers)
            .Select(_ => ArrayFloatTensor.Allocate([config.ContextLength, kvDim], "ValueCache"))
            .ToArray();

    }
}
