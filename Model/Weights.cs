using System;

public class Weights
{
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

    public Weights(
        //FloatTensor tokenEmbeddingTable,
        //FloatTensor[] rmsAttWeight,
        //FloatTensor[] wq,
        //FloatTensor[] wk,
        //FloatTensor[] wv,
        //FloatTensor[] qBias,
        //FloatTensor[] kBias,
        //FloatTensor[] vBias,
        //FloatTensor[] wo,
        //FloatTensor[] rmsFfnWeight,
        //FloatTensor[] w1,
        //FloatTensor[] w2,
        //FloatTensor[] w3,
        //FloatTensor rmsFinalWeight,
        //FloatTensor freqCisReal,
        //FloatTensor freqCisImag,
        //FloatTensor wcls
        )
    {
        //TokenEmbeddingTable = tokenEmbeddingTable;
        //RmsAttWeight = rmsAttWeight;
        //Wq = wq;
        //Wk = wk;
        //Wv = wv;
        //QBias = qBias;
        //KBias = kBias;
        //VBias = vBias;
        //Wo = wo;
        //RmsFfnWeight = rmsFfnWeight;
        //W1 = w1;
        //W2 = w2;
        //W3 = w3;
        //RmsFinalWeight = rmsFinalWeight;
        //FreqCisReal = freqCisReal;
        //FreqCisImag = freqCisImag;
        //Wcls = wcls;
    }
}
