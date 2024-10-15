using static TorchSharp.torch;

public class ToppSampler : ISampler
{
    private readonly int _vocabularySize;
    private readonly float _topp;
    private readonly Random _random;

    public ToppSampler(int vocabularySize, float topp, Random random)
    {
        _vocabularySize = vocabularySize;
        _topp = topp;
        _random = random;
    }

    public int SampleToken(Tensor logits)
    {
        throw new NotImplementedException();
        // Sort logits with their indices
        //var indexedLogits = Enumerable.Range(0, logits.Size)
        //                              .Select(i => new KeyValuePair<int, float>(i, logits.Values[i]))
        //                              .OrderByDescending(pair => pair.Value)
        //                              .ToList();

        //// Apply softmax to the logits
        //float sum = indexedLogits.Sum(pair => (float)Math.Exp(pair.Value));
        //for (int i = 0; i < indexedLogits.Count; i++)
        //{
        //    float softmaxValue = (float)Math.Exp(indexedLogits[i].Value) / sum;
        //    indexedLogits[i] = new KeyValuePair<int, float>(indexedLogits[i].Key, softmaxValue);
        //}

        //// Cumulative probability
        //float cumulativeProbability = 0;
        //List<KeyValuePair<int, float>> toppLogits = new List<KeyValuePair<int, float>>();
        //foreach (var kv in indexedLogits)
        //{
        //    cumulativeProbability += kv.Value;
        //    toppLogits.Add(kv);
        //    if (cumulativeProbability > _topp)
        //    {
        //        break;
        //    }
        //}

        //// Sample from the reduced set of logits
        //float totalProb = toppLogits.Sum(kv => kv.Value);
        //float threshold = (float)_random.NextDouble() * totalProb;

        //float cumulativeSum = 0;
        //foreach (var kv in toppLogits)
        //{
        //    cumulativeSum += kv.Value;
        //    if (cumulativeSum > threshold)
        //    {
        //        return kv.Key;
        //    }
        //}

        //return toppLogits.Last().Key;
    }
}
