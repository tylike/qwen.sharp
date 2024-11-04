public sealed class Configuration
{
    public int Dim { get; }
    public int HiddenDim { get; }
    public int NumberOfLayers { get; }
    public int NumberOfHeads { get; }
    public int NumberOfKeyValueHeads { get; }
    public int VocabularySize { get; set; }
    public int ContextLength { get; }
    public bool SharedWeights { get; }
    public float RmsNormEps { get; }
    public float RopeTheta { get; }
    public int HeadSize { get; }
    public int KVDim { get=> (Dim * NumberOfKeyValueHeads) / NumberOfHeads; }

    public Configuration(
        int dim,
        int hiddenDim,
        int numberOfLayers,
        int numberOfHeads,
        int numberOfKeyValueHeads,
        int vocabularySize,
        int contextLength,
        bool sharedWeights,
        float rmsNormEps,
        float ropeTheta,
        int headSize)
    {
        Dim = dim;
        HiddenDim = hiddenDim;
        NumberOfLayers = numberOfLayers;
        NumberOfHeads = numberOfHeads;
        NumberOfKeyValueHeads = numberOfKeyValueHeads;
        VocabularySize = vocabularySize;
        ContextLength = contextLength;
        SharedWeights = sharedWeights;
        RmsNormEps = rmsNormEps;
        RopeTheta = ropeTheta;
        HeadSize = headSize;
    }

    public Configuration(
        int dim,
        int hiddenDim,
        int numberOfLayers,
        int numberOfHeads,
        int numberOfKeyValueHeads,
        int vocabularySize,
        int contextLength,
        bool sharedWeights,
        float rmsNormEps,
        float ropeTheta)
        : this(dim, hiddenDim, numberOfLayers, numberOfHeads, numberOfKeyValueHeads, vocabularySize, contextLength, sharedWeights, rmsNormEps, ropeTheta, dim / numberOfHeads)
    {
    }
}