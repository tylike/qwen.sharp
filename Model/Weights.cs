using System;
using TorchSharp;

public class Weights
{
    public torch.Tensor LoadWeights(FloatTensor[] wq)
    {
        int numberOfLayers = wq.Length;
        var layers = new List<torch.Tensor>();
        for (int i = 0; i < numberOfLayers; i++)
        {
            var dims = wq[i].Entry.Dimensions;
            layers.Add(torch.tensor(wq[i].Data).reshape(dims[1], dims[0]).contiguous());
        }

        return torch.stack(layers.ToArray()).contiguous();
    }

    public torch.Tensor TWQ;
    public torch.Tensor TWK;
    public torch.Tensor TWV;
    public torch.Tensor TWO;
    public torch.Tensor TW1;
    public torch.Tensor TW2;
    public torch.Tensor TW3;

    public torch.Tensor TQBias;
    public torch.Tensor TKBias;
    public torch.Tensor TVBias;

    public static bool LoadToMemory { get; set; } = true;

    /// <summary>
    /// token_embedding_table
    /// </summary>
    public FloatTensor TokenEmbeddingTable; // (vocab_size, dim)    

    /// <summary>
    /// rms_att_weight
    /// </summary>
    public FloatTensor[] RmsAttWeight; // (layer, dim) rmsnorm weights
                                       // weights for matmuls
    public FloatTensor[] Wq; // (layer, n_heads * head_size)
    public FloatTensor[] Wk; // (layer, n_kv_heads, head_size)
    public FloatTensor[] Wv; // (layer, n_kv_heads * head_size)
    public FloatTensor[] Wo; // (layer, n_heads * head_size, dim)

    public FloatTensor[] QBias; // (layer, dim)
    public FloatTensor[] KBias; // (layer, kv_dim)
    public FloatTensor[] VBias; // (layer, kv_dim)
    /// <summary>
    /// rms_ffn_weight
    /// </summary>
    public FloatTensor[] RmsFfnWeight; // (layer, dim)
                                       // weights for ffn
    public FloatTensor[] W1; // (layer, hidden_dim, dim)
    public FloatTensor[] W2; // (layer, dim, hidden_dim)
    public FloatTensor[] W3; // (layer, hidden_dim, dim)
                             // public final rmsnorm

    /// <summary>
    /// rms_final_weight
    /// </summary>
    public FloatTensor RmsFinalWeight; // (dim,)
                                       // freq_cis for RoPE relatively positional embeddings

    public torch.Tensor FreqCIS;
    /// <summary>
    /// freq_cis_real
    /// </summary>
    public FloatTensor FreqCisReal; // (seq_len, head_size/2)
    /// <summary>
    /// freq_cis_imag
    /// </summary>
    public FloatTensor FreqCisImag; // (seq_len, head_size/2)
                                    // (optional) classifier weights for the logits, on the last layer
    /// <summary>
    /// wcls
    /// </summary>
    public FloatTensor Wcls; // (vocab_size, dim)


}
