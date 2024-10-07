public sealed record Configuration(int Dim, int HiddenDim, int NumberOfLayers, int NumberOfHeads, int NumberOfKeyValueHeads, int VocabularySize, int ContextLength, bool SharedWeights, float RmsNormEps, float RopeTheta, int HeadSize)
{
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
        float ropeTheta) : this(dim, hiddenDim, numberOfLayers, numberOfHeads, numberOfKeyValueHeads, vocabularySize, contextLength, sharedWeights, rmsNormEps, ropeTheta, dim / numberOfHeads)
    {
    }
}
