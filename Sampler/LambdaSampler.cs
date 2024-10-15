using TorchSharp;

public delegate int SamplerDelegate(torch.Tensor logits);
public class LambdaSampler : ISampler
{
    private readonly SamplerDelegate _samplerFunc;

    public LambdaSampler(SamplerDelegate samplerFunc)
    {
        _samplerFunc = samplerFunc;
    }

    public int SampleToken(torch.Tensor logits)
    {
        return _samplerFunc(logits);
    }
}
