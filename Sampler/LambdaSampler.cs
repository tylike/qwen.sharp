public delegate int SamplerDelegate(FloatTensor logits);
public class LambdaSampler : ISampler
{
    private readonly SamplerDelegate _samplerFunc;

    public LambdaSampler(SamplerDelegate samplerFunc)
    {
        _samplerFunc = samplerFunc;
    }

    public int SampleToken(FloatTensor logits)
    {
        return _samplerFunc(logits);
    }
}
