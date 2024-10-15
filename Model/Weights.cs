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
            layers.Add(torch.tensor(wq[i].Data, dtype: torch.ScalarType.Float16).reshape(dims[1], dims[0]).contiguous());
        }

        return torch.stack(layers.ToArray()).contiguous();
    }

    /// <summary>
    /// 2D:(layer, n_heads * head_size)
    /// </summary>
    public torch.Tensor TWQ;
    /// <summary>
    /// 3D:(layer, n_kv_heads, head_size)
    /// </summary>
    public torch.Tensor TWK;
    /// <summary>
    /// 2D:(layer, n_kv_heads * head_size)
    /// </summary>
    public torch.Tensor TWV;
    public torch.Tensor TWO;
    public torch.Tensor TW1;
    public torch.Tensor TW2;
    public torch.Tensor TW3;
    /// <summary>
    /// 2D:(layer:24, dim:896)
    /// </summary>
    public torch.Tensor TQBias;
    /// <summary>
    /// 2D:(layer, kv_dim)
    /// </summary>
    public torch.Tensor TKBias;
    /// <summary>
    /// 2D:(layer, kv_dim)
    /// </summary>
    public torch.Tensor TVBias;

    public static bool LoadToMemory { get; set; } = true;

    /// <summary>
    /// token_embedding_table
    /// 2D:(vocab_size, dim)
    /// </summary>
    public torch.Tensor TokenEmbeddingTable;

    /// <summary>
    /// rms_att_weight    
    /// 2D:(layer, dim) rmsnorm weights
    /// </summary>
    public torch.Tensor RmsAttWeight;

    // weights for matmuls
    /// <summary>
    /// 2D:(layer, n_heads * head_size)
    /// </summary>
    //public FloatTensor[] Wq;
    /// <summary>
    /// 3D:(layer, n_kv_heads, head_size) 2D:(layer, n_kv_heads * head_size)
    /// </summary>
    //public FloatTensor[] Wk;
    /// <summary>
    /// 
    /// </summary>
    //public FloatTensor[] Wv;
    /// <summary>
    /// 3D:(layer, n_heads * head_size, dim)
    /// </summary>
    //public FloatTensor[] Wo;
    /// <summary>
    /// 2D:(layer, dim)
    /// </summary>
    //public FloatTensor[] QBias;
    /// <summary>
    /// 2D:(layer, kv_dim)
    /// </summary>
    //public FloatTensor[] KBias;
    /// <summary>
    /// 2D:(layer, kv_dim)
    /// </summary>
    //public FloatTensor[] VBias;

    /// <summary>
    /// rms_ffn_weight
    /// 24X2D:(layer, dim)
    /// </summary>
    public torch.Tensor RmsFfnWeight;
    // weights for ffn
    /// <summary>
    /// 24X3D(layer, hidden_dim, dim)
    /// </summary>
    //public FloatTensor[] W1;

    /// <summary>
    /// (layer, dim, hidden_dim)
    /// </summary>
    //public FloatTensor[] W2;
    /// <summary>
    /// (layer, hidden_dim, dim)
    /// </summary>
    //public FloatTensor[] W3;

    // public final rmsnorm

    /// <summary>
    /// rms_final_weight
    /// (dim,)
    /// </summary>
    public torch.Tensor RmsFinalWeight;

    // freq_cis for RoPE relatively positional embeddings

    public torch.Tensor FreqCIS;
    /// <summary>
    /// freq_cis_real
    /// (seq_len, head_size/2)
    /// </summary>
    //public FloatTensor FreqCisReal;
    /// <summary>
    /// freq_cis_imag
    /// (seq_len, head_size/2)
    /// </summary>
    //public FloatTensor FreqCisImag;


    // (optional) classifier weights for the logits, on the last layer

    /// <summary>
    /// wcls
    /// (vocab_size, dim)
    /// </summary>
    //public FloatTensor Wcls;
    public torch.Tensor TWcls;

}
