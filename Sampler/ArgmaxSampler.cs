using static TorchSharp.torch;

public class ArgmaxSampler : ISampler
{
    public int SampleToken(Tensor logits)
    {
        return (int)logits.argmax().item<long>();
    }
}
