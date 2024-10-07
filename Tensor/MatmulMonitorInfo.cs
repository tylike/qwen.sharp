public class MatmulMonitorInfo
{
    public float Result;
    public float[] SelfSample { get; set; }
    public float[] ThatSample { get; set; }
    public int Count { get; set; } = 1;

    private const float Epsilon = 1e-6f; // 用于浮点数比较的阈值
    public List<string> Callers { get; set; } = new List<string>();

    public bool QuickEquals(MatmulMonitorInfo other)
    {
        return AreListsEqual(SelfSample, other.SelfSample) &&
                           AreListsEqual(ThatSample, other.ThatSample);
    }

    public override bool Equals(object obj)
    {
        if (obj is MatmulMonitorInfo other)
        {
            QuickEquals(other);
        }
        return false;
    }

    private bool AreListsEqual(float[] list1, float[] list2)
    {
        if (list1.Length != list2.Length)
            return false;

        for (int i = 0; i < list1.Length; i++)
        {
            if (Math.Abs(list1[i] - list2[i]) > Epsilon)
                return false;
        }
        return true;
    }

    public override int GetHashCode()
    {
        unchecked
        {
            int hash = 17;
            foreach (var item in SelfSample)
                hash = hash * 23 + FloatToIntBits(item);
            foreach (var item in ThatSample)
                hash = hash * 23 + FloatToIntBits(item);
            return hash;
        }
    }

    private int FloatToIntBits(float f)
    {
        return BitConverter.ToInt32(BitConverter.GetBytes(f), 0);
    }
}