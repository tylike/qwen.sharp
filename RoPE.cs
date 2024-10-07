using System.Diagnostics;

public static class RoPE
{
    public static (float[], float[]) PrecomputeFreqsCis(int contextLength, int headSize, double theta)
    {
        Debug.Assert(headSize % 2 == 0);
        float[] cr = new float[contextLength * (headSize / 2)];
        float[] ci = new float[contextLength * (headSize / 2)];
        int n = 0;
        for (int pos = 0; pos < contextLength; ++pos)
        {
            for (int i = 0; i < headSize; i += 2)
            {
                float freq = (float)(1.0 / Math.Pow(theta, i / (double)headSize));
                float val = pos * freq;
                cr[n] = (float)Math.Cos(val);
                ci[n] = (float)Math.Sin(val);
                n++;
            }
        }
        Debug.Assert(contextLength * (headSize / 2) == n);
        return (cr, ci);
    }
}
