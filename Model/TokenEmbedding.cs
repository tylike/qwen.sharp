using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

public class TokenEmbedding : Module
{
    private Parameter embeddingTable;

    public TokenEmbedding(Tensor embeddingTable) : base("TokenEmbedding")
    {
        this.embeddingTable = new Parameter(embeddingTable);
        //RegisterComponents();
    }

    protected override void RegisterComponents()
    {
        register_parameter("embedding_table", embeddingTable);
    }

    public Tensor Forward(int token)
    {
        return embeddingTable[token];
    }
}
