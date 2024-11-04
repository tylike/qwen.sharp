using static TorchSharp.torch;
using static TorchSharp.torch.nn;

public class RotaryPositionEmbedding : Module
{
    private int numHeads;
    private int numKVHeads;
    private int headSize;
    private Weights weights;

    public RotaryPositionEmbedding(Configuration config, Weights weights)
        : base("RotaryPositionEmbedding")
    {
        this.numHeads = config.NumberOfHeads;
        this.numKVHeads = config.NumberOfKeyValueHeads;
        this.headSize = config.HeadSize;
        this.weights = weights;
    }

    public void ApplyRotary(Tensor q, Tensor k, int position)
    {
        var freqCis = weights.FreqCIS[position];
        var freqCisReal = freqCis.real;
        var freqCisImag = freqCis.imag;

        var qReshaped = q.view(numHeads, headSize);
        var kReshaped = k.view(numKVHeads, headSize);
        var combined = cat(new[] { qReshaped, kReshaped }, 0);

        if (freqCisReal.shape[0] < combined.shape[0])
        {
            freqCisReal = freqCisReal.repeat(
                [(long)Math.Ceiling((double)combined.shape[0] / freqCisReal.shape[0]), 1]
            );
            freqCisImag = freqCisImag.repeat(
                [(long)Math.Ceiling((double)combined.shape[0] / freqCisImag.shape[0]), 1]
            );
        }

        freqCisReal = freqCisReal.narrow(0, 0, combined.shape[0]);
        freqCisImag = freqCisImag.narrow(0, 0, combined.shape[0]);

        var halfSize = combined.shape[1] / 2;
        var xReal = combined.narrow(1, 0, halfSize);
        var xImag = combined.narrow(1, halfSize, halfSize);

        var realRotated = xReal * freqCisReal - xImag * freqCisImag;
        var imagRotated = xReal * freqCisImag + xImag * freqCisReal;

        combined.narrow(1, 0, halfSize).copy_(realRotated);
        combined.narrow(1, halfSize, halfSize).copy_(imagRotated);

        q.copy_(combined.narrow(0, 0, numHeads).view(-1));
        k.copy_(combined.narrow(0, numHeads, numKVHeads).view(-1));
    }
}
