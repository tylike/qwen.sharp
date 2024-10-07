public interface ISampler
{
    public static readonly ISampler ARGMAX = new ArgmaxSampler();
    int SampleToken(FloatTensor logits);
    //Sampler ARGMAX = FloatTensor.argmax;
}
