public class CategoricalSampler : ISampler
{
    private readonly Random _random;

    public CategoricalSampler(Random random)
    {
        _random = random;
    }

    public int SampleToken(TorchSharp.torch.Tensor logits)
    {
        throw new NotImplementedException();
        // Categorical sampling from a probability distribution
        //float totalProb = logits.sum(logits.numel());
        //float threshold = (float)_random.NextDouble() * totalProb;

        //float cumulativeSum = 0;
        //for (int i = 0; i < logits.Size; i++)
        //{
        //    cumulativeSum += logits.Values[i];
        //    if (cumulativeSum > threshold)
        //    {
        //        return i;
        //    }
        //}
        //return logits.Size - 1;
    }
}
