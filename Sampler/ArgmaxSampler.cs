public class ArgmaxSampler : ISampler
{
    public int SampleToken(FloatTensor logits)
    {
        return logits.Argmax();
    }
}
