using System;
using System.Collections.Generic;
using TorchSharp;
using TorchSharp.Modules;

public class Weights
{
    public torch.Tensor LoadWeights(GGMLTensorEntry[] wq)
    {
        int numberOfLayers = wq.Length;
        var layers = new List<torch.Tensor>();
        for (int i = 0; i < numberOfLayers; i++)
        {
            var dims = wq[i].Dimensions;
            layers.Add(torch.tensor(wq[i].GetFloats(), dtype: Model.DType).reshape(dims[1], dims[0]).contiguous());            
        }

        return torch.stack(layers.ToArray()).contiguous();
    }

    /// <summary>
    /// Shape: [layer, n_heads * head_size]
    /// </summary>
    public torch.Tensor WQ;

    /// <summary>
    /// Shape: [layer, n_kv_heads, head_size]
    /// </summary>
    public torch.Tensor WK;

    /// <summary>
    /// Shape: [layer, n_kv_heads * head_size]
    /// </summary>
    public torch.Tensor WV;

    /// <summary>
    /// Shape: [layer, n_heads * head_size, dim]
    /// </summary>
    public torch.Tensor WO;

    /// <summary>
    /// Shape: [layer, hidden_dim, dim]
    /// </summary>
    public torch.Tensor W1;

    /// <summary>
    /// Shape: [layer, dim, hidden_dim]
    /// </summary>
    public torch.Tensor W2;

    /// <summary>
    /// Shape: [layer, hidden_dim, dim]
    /// </summary>
    public torch.Tensor W3;

    /// <summary>
    /// Shape: [layer, dim]
    /// </summary>
    public torch.Tensor QBias;

    /// <summary>
    /// Shape: [layer, kv_dim]
    /// </summary>
    public torch.Tensor KBias;

    /// <summary>
    /// Shape: [layer, kv_dim]
    /// </summary>
    public torch.Tensor VBias;

    public static bool LoadToMemory { get; set; } = true;

    /// <summary>
    /// token_embedding_table
    /// Shape: [vocab_size, dim]
    /// </summary>
    public torch.Tensor TokenEmbeddingTable;

    /// <summary>
    /// rms_att_weight    
    /// Shape: [layer, dim]
    /// </summary>
    public torch.Tensor RmsAttWeight;

    /// <summary>
    /// rms_ffn_weight
    /// Shape: [layer, dim]
    /// </summary>
    public torch.Tensor RmsFfnWeight;

    /// <summary>
    /// rms_final_weight
    /// Shape: [dim]
    /// </summary>
    public Parameter RmsFinalWeight;
    
    /// <summary>
    /// freq_cis
    /// Shape: [seq_len, head_size]
    /// </summary>
    public torch.Tensor FreqCIS;

    /// <summary>
    /// wcls
    /// Shape: [vocab_size, dim]
    /// </summary>
    public Parameter Wcls;
}