using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch.nn;

public class TransformerLayer : Module
{
    private Configuration config;
    private Weights weights;
    private int layerIndex;

    private LayerNorm attentionNorm;
    private LayerNorm ffnNorm; 
    private FeedForward ffn;

    private MultiHeadAttention attention;

    #region ctor
    public TransformerLayer(Configuration config, Weights weights, int layerIndex) : base($"TransformerLayer_{layerIndex}")
    {
        this.config = config;
        this.weights = weights;
        this.layerIndex = layerIndex;

        // 初始化注意力层的 LayerNorm
        attentionNorm = LayerNorm(config.Dim, eps: config.RmsNormEps);
        attentionNorm.weight = new Parameter( weights.RmsAttWeight[layerIndex]);
        attentionNorm.bias = null;

        // 初始化 FFN 的 LayerNorm
        ffnNorm = LayerNorm(config.Dim, eps: config.RmsNormEps);
        ffnNorm.weight = new Parameter( weights.RmsFfnWeight[layerIndex]);
        ffnNorm.bias = null;
        ffn = new FeedForward(config, weights, layerIndex);

        attention = new MultiHeadAttention(config, weights, layerIndex);

        //RegisterComponents();
    }
    #endregion

    protected override void RegisterComponents()
    {
        Console.WriteLine($"注册层:{layerIndex}");
        register_module($"attention_norm_{layerIndex}", attentionNorm);
        register_module($"ffn_norm_{layerIndex}", ffnNorm);
        register_module($"attention_{layerIndex}", attention);

        register_module($"ffn_{layerIndex}", ffn);

    }

    public void Forward(int position,torch.Tensor input,int token)
    {
        // 注意力 rmsnorm:第一次,state.X是embedding table 中的一个token的embedding
        var xb = attentionNorm.forward(input);        
        // 使用新的注意力模块
        var xb2 = attention.Forward(position,xb,token);
        // 残差连接
        input.add_(xb2);
        //state.X.add_(state.XB2);
        // ffn rmsnorm
        xb = ffnNorm.forward(input); //state.X
        xb = ffn.Forward(xb);
        // 残差连接
        input.add_(xb);
    }
}
