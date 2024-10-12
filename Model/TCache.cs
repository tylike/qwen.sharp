using System.Collections.Concurrent;

public class TCache<TValue>
{
    private class CacheKey
    {
        public float[] Para1 { get; }
        public float[] Para2 { get; }
        public int Dim1 { get; }
        public int Dim2 { get; }

        public CacheKey(Memory<float> w3, Memory<float> xb, int hiddenDim, int dim)
        {
            Para1 = w3.ToArray();
            Para2 = xb.ToArray();
            Dim1 = hiddenDim;
            Dim2 = dim;
        }

        public override bool Equals(object obj)
        {
            if (obj is CacheKey other)
            {
                if (Dim1 != other.Dim1 || Dim2 != other.Dim2)
                {
                    return false;
                }
                for (int i = 0; i < Para1.Length; i++)
                {
                    if (Para1[i] != other.Para1[i])
                    {
                        return false;
                    }
                }
                for (int i = 0; i < Para2.Length; i++)
                {
                    if (Para2[i] != other.Para2[i]) { return false; }
                }
                return true;
            }
            return false;
        }

        public override int GetHashCode()
        {
            return HashCode.Combine(Para1, Para2, Dim1, Dim2);
        }
    }

    private readonly ConcurrentDictionary<CacheKey, TValue> cache =
        new ConcurrentDictionary<CacheKey, TValue>();

    public TValue GetOrCompute(Memory<float> para1, Memory<float> para2, int hiddenDim, int dim, Func<TValue> notFound,
        Action<TValue> foundValue = null)
    {
        var found = true;
        var key = new CacheKey(para1, para2, hiddenDim, dim);
        var t = cache.GetOrAdd(key,
            k =>
            {
                found = false;
                //para1.Matmul(output, para2, hiddenDim, dim);
                return notFound();
            });
        if (found && foundValue != null)
        {
            foundValue(t);
        }
        return t;
    }

    public void Clear()
    {
        cache.Clear();
    }
}

