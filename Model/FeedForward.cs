using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

public class FeedForward : Module
{
    private Configuration config;
    private Weights weights;
    private int layerIndex;

    private Linear w1Projection;
    private Linear w2Projection;
    private Linear w3Projection;

    public FeedForward(Configuration config, Weights weights, int layerIndex)
        : base($"FeedForward_{layerIndex}")
    {
        this.config = config;
        this.weights = weights;
        this.layerIndex = layerIndex;

        w1Projection = Linear(config.Dim, config.HiddenDim, hasBias: false);
        w2Projection = Linear(config.HiddenDim, config.Dim, hasBias: false);
        w3Projection = Linear(config.Dim, config.HiddenDim, hasBias: false);

        w1Projection.weight = new Parameter(weights.W1[layerIndex]);
        w2Projection.weight = new Parameter(weights.W2[layerIndex]);
        w3Projection.weight = new Parameter(weights.W3[layerIndex]);

        //RegisterComponents();
    }

    protected override void RegisterComponents()
    {
        register_module($"w1_proj_{layerIndex}", w1Projection);
        register_module($"w2_proj_{layerIndex}", w2Projection);
        register_module($"w3_proj_{layerIndex}", w3Projection);
    }

    public Tensor Forward(Tensor input)
    {
        var h = w1Projection.forward(input);
        var h2 = w3Projection.forward(input);

        h = h.silu_().multiply(h2);
        return w2Projection.forward(h);

        //// FFN 计算
        //state.HB = weights.W1[layerIndex].matmul(state.XB);
        //state.HB2 = weights.W3[layerIndex].matmul(state.XB);

        //// SwiGLU 非线性
        //state.HB = state.HB.silu_().multiply(state.HB2);

        //// 最后的矩阵乘法
        //state.XB = weights.W2[layerIndex].matmul(state.HB);

    }
}
