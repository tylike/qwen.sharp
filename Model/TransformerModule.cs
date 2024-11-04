using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

public class TransformerModule : Module
{
    private Configuration config;
    private Weights weights;
    private Tensor indices;
    // 声明所需的子模块
    private LayerNorm finalLayerNorm;
    private Linear outputProjection;
    private TransformerLayer[] layers; 
    
    private TokenEmbedding tokenEmbedding;

    public TransformerModule(Configuration config, Weights weights) : base("TransformerModule")
    {
        this.config = config;
        this.weights = weights;
        // 初始化最后的层标准化和输出投影
        finalLayerNorm = LayerNorm(config.Dim, eps: config.RmsNormEps);
        finalLayerNorm.weight = weights.RmsFinalWeight;
        finalLayerNorm.bias = null;

        tokenEmbedding = new TokenEmbedding(weights.TokenEmbeddingTable);

        outputProjection = Linear(config.Dim, config.VocabularySize, hasBias: false);
        outputProjection.weight = weights.Wcls;

        // 初始化所有层
        layers = new TransformerLayer[config.NumberOfLayers];
        for (int i = 0; i < config.NumberOfLayers; i++)
        {
            layers[i] = new TransformerLayer(config, weights, i);
        }
        RegisterComponents();
    }
    protected override void RegisterComponents()
    {
        //base.RegisterComponents();
        register_module("finalLayerNorm", finalLayerNorm);
        register_module("outputProjection", outputProjection); 
        register_module("token_embedding", tokenEmbedding);

        // 注册所有层
        for (int i = 0; i < layers.Length; i++)
        {
            register_module($"layer_{i}", layers[i]);
        }
    }

    private void ForwardLayers(int position,torch.Tensor input,int token)
    {
        // 使用新的层实现
        for (int i = 0; i < layers.Length; i++)
        {
            layers[i].Forward(position, input, token);
        }
    }

    public Tensor Forward(int token, int position)
    {
        using var grad = no_grad();
        var x = tokenEmbedding.Forward(token).clone();

        // 将 token 嵌入复制到 x
        //state.X.copy_(weights.TokenEmbeddingTable[token]);

        // 使用现有的 ForwardLayers 方法
        ForwardLayers(position,x, token);

        // 使用新的 Module 方式进行最后的处理
        //state.X = finalLayerNorm.forward(state.X);
        x = finalLayerNorm.forward(x);
        //state.Logits = outputProjection.forward(state.X);
        return outputProjection.forward(x);

        //return state.Logits;
    }

    
}
