public interface ISampler
{
    public static readonly ISampler ARGMAX = new ArgmaxSampler();
    int SampleToken(TorchSharp.torch.Tensor logits);
    //Sampler ARGMAX = FloatTensor.argmax;
}
