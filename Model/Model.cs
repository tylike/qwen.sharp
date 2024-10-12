using LLama;
using System;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Windows.Markup;
using TorchSharp;
/// <summary>
/// java中对应的类名是llama
/// </summary>
public class Model
{
    public Configuration Configuration { get; }
    public Tokenizer Tokenizer { get; }
    public Weights ModelWeights { get; }
    public Metadata Metadata { get; }

    public Model(Configuration configuration, Tokenizer tokenizer, Weights weights, Metadata metadata)
    {
        Configuration = configuration;
        Tokenizer = tokenizer;
        ModelWeights = weights;
        Metadata = metadata;
    }

    public State CreateNewState() => new State(Configuration)
    {
        LatestToken = Tokenizer.SpecialTokens["<|im_start|>"]
        //Tokenizer.SpecialTokens["<|begin_of_text|>"] llama3
    };
    public static FloatTensor Forward(Model model, State state, int token, int position)
    {
        // 一些便利变量
        var config = model.Configuration;
        var weights = model.ModelWeights;
        int dim = config.Dim;
        int headSize = config.HeadSize;
        int kvDim = (config.Dim * config.NumberOfKeyValueHeads) / config.NumberOfHeads;
        int kvMul = config.NumberOfHeads / config.NumberOfKeyValueHeads; // 多查询中 kv 共享的整数乘数
        float sqrtHeadSize = (float)Math.Sqrt(headSize);

        // 将 token 嵌入复制到 x
        //*** state.X = weights.TokenEmbeddingTable.Get(CurrentTokenIndex);
        weights.TokenEmbeddingTable.CopyTo(token * dim, state.X, 0, dim);

        ForwardLayers(state, token, position, config, weights, dim, headSize, kvDim, kvMul, sqrtHeadSize);

        // 最后的 rmsnorm
        //*** state.X = state.X RMSNorm weights.RmsFinalWeight
        state.X.RMSNormInPlace(state.X, weights.RmsFinalWeight, dim, config.RmsNormEps);
        state.X.Dump(10, $"[{position}]-x.rmsnorm-state.x = {token}");

        // 分类为 logits
        //*** state.Logits = weights.Wcls * state.X
        state.Logits.MatmulInplace(weights.Wcls, state.X, config.VocabularySize, dim);
        state.Logits.Dump(10, $"[{position}]-Wcls.Matmul*state.Logits = {token}");

        return state.Logits;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ForwardLayers(State state, int token, int position, Configuration config, Weights weights, int dim, int headSize, int kvDim, int kvMul, float sqrtHeadSize)
    {
        // 前向传播所有层
        for (int layerIndex = 0; layerIndex < config.NumberOfLayers; layerIndex++)
        {
            // 注意力 rmsnorm
            // *** state.XB = state.X RMSNorm weights.RmsAttWeight[layerIndex]
            state.XB.RMSNormInPlace(state.X, weights.RmsAttWeight[layerIndex], dim, config.RmsNormEps);

            // 这个位置的 qkv 矩阵乘法
            //*** state.Q = weights.Wq[layerIndex] * state.XB
            //*** state.K = weights.Wk[layerIndex] * state.XB
            //*** state.V = weights.Wv[layerIndex] * state.XB
            //*** state.Q += weights.QBias[l]
            //*** state.K += weights.KBias[l]
            //*** state.V += weights.VBias[l]
            #region 实始化qkv?
            state.Q.MatmulWithBiasInplace(weights.Wq[layerIndex], state.XB, weights.QBias?[layerIndex], dim, dim);
            state.K.MatmulWithBiasInplace(weights.Wk[layerIndex], state.XB, weights.KBias?[layerIndex], kvDim, dim);
            state.V.MatmulWithBiasInplace(weights.Wv[layerIndex], state.XB, weights.VBias?[layerIndex], kvDim, dim);
            #endregion

            //*** state.Q state.K = .....
            #region Rope 位置编码
            ComputeRope(state, position, config, weights, headSize);
            #endregion

            // 将这个时间步（位置）的 key 和 value 保存到我们的 kv 缓存中
            //*** state.KeyCache = state.K
            //*** state.ValueCache = state.V 
            #region 缓存 kv
            state.K.CopyTo(0, state.KeyCache[layerIndex], position * kvDim, kvDim);
            state.V.CopyTo(0, state.ValueCache[layerIndex], position * kvDim, kvDim);
            #endregion

            MultiHeadAttention(state, position, config, headSize, kvDim, kvMul, sqrtHeadSize, layerIndex);
            // 最后的矩阵乘法以获得注意力的输出
            state.XB2.MatmulInplace(weights.Wo[layerIndex], state.XB, dim, dim);
            //woCache.GetOrCompute(weights.Wo[layerIndex],state.XB,state.XB2,config.HiddenDim,dim);

            // 残差连接回 x
            state.X.AddInPlace(state.XB2);
            // ffn rmsnorm ！！！！
            state.XB.RMSNormInPlace(state.X, weights.RmsFfnWeight[layerIndex], dim, config.RmsNormEps);
            // 现在对于 PyTorch 中的 FFN，我们有：self.w2(F.silu(self.w1(x)) * self.w3(x))
            // 首先计算 self.w1(x) 和 self.w3(x)
            state.HB.MatmulInplace(weights.W1[layerIndex], state.XB, config.HiddenDim, dim);
            //w1Cache.GetOrCompute(weights.W1[layerIndex], state.XB, state.HB, config.HiddenDim, dim);
            state.HB2.MatmulInplace(weights.W3[layerIndex], state.XB, config.HiddenDim, dim);

            //w3Cache.GetOrCompute(weights.W3[layerIndex], state.XB, state.HB2, config.HiddenDim, dim);
            // SwiGLU 非线性
            // silu(x)=x*σ(x)，其中 σ(x) 是 logistic sigmoid

            state.HB.ApplySigmoid();
            //.MapInPlace(value => value / (float)(1.0 + Math.Exp(-value)));

            // 与 w3(x) 进行元素级乘法
            state.HB.MultiplyInPlace(state.HB2);
            // 最后的矩阵乘法以获得 ffn 的输出
            state.XB.MatmulInplace(weights.W2[layerIndex], state.HB, dim, config.HiddenDim);
            // 残差连接
            state.X.AddInPlace(state.XB);
        }
    }
    private static void ComputeRope(State state, int position, Configuration config, Weights weights, int headSize)
    {
        var debug = false;

        // 获取 freq_cis_real 和 freq_cis_imag
        var freq_cis_real = weights.FreqCisReal.Values.tensor.narrow(0, position * (headSize / 2), headSize / 2);
        var freq_cis_imag = weights.FreqCisImag.Values.tensor.narrow(0, position * (headSize / 2), headSize / 2);

        for (int h = 0; h < config.NumberOfHeads; ++h)
        {
            int rotn = h < config.NumberOfKeyValueHeads ? 2 : 1;
            int poffset = h * headSize;

            for (int v = 0; v < rotn; v++)
            {
                var vec = v == 0 ? state.Q.Values.tensor : state.K.Values.tensor;

                // 获取实部和虚部
                var real = vec.narrow(0, poffset, headSize / 2);
                var imag = vec.narrow(0, poffset + headSize / 2, headSize / 2);

                // 执行旋转
                var real_rotated = real * freq_cis_real - imag * freq_cis_imag;
                var imag_rotated = real * freq_cis_imag + imag * freq_cis_real;

                // 更新向量
                vec.narrow(0, poffset, headSize / 2).copy_(real_rotated);
                vec.narrow(0, poffset + headSize / 2, headSize / 2).copy_(imag_rotated);

                if (debug)
                {
                    // 打印调试信息
                    for (int ic = 0; ic < headSize / 2; ic++)
                    {
                        Console.WriteLine($"{position} {h} {ic} {real[ic].item<float>()} {imag[ic].item<float>()} {real_rotated[ic].item<float>()} {imag_rotated[ic].item<float>()}");
                    }
                }
            }
        }
    }

    private static void MultiHeadAttention(State state, int position, Configuration config, int headSize, int kvDim, int kvMul, float sqrtHeadSize, int currentLayer)
    {
        int seqLen = position + 1;
        int totalHeadSize = config.NumberOfHeads * headSize;

        // 计算所有头的注意力分数
        var scores = torch.empty(config.NumberOfHeads, seqLen);
        for (int h = 0; h < config.NumberOfHeads; h++)
        {
            int qOffset = h * headSize;
            for (int t = 0; t < seqLen; t++)
            {
                int keyCacheOffset = t * kvDim + (h / kvMul) * headSize;
                float score = state.Q.Values.tensor.narrow(0, qOffset, headSize).dot(
                    state.KeyCache[currentLayer].Values.tensor.narrow(0, keyCacheOffset, headSize)
                ).item<float>() / sqrtHeadSize;
                scores[h, t] = score;
            }
        }

        // 应用 softmax
        var attentionWeights = torch.softmax(scores, dim: 1);

        // 计算加权和
        var output = torch.zeros(totalHeadSize);
        for (int h = 0; h < config.NumberOfHeads; h++)
        {
            int xbOffset = h * headSize;
            for (int t = 0; t < seqLen; t++)
            {
                int vOffset = t * kvDim + (h / kvMul) * headSize;
                float a = attentionWeights[h, t].item<float>();
                output.narrow(0, xbOffset, headSize).add_(
                    state.ValueCache[currentLayer].Values.tensor.narrow(0, vOffset, headSize).mul(a)
                );
            }
        }
        // 更新 XB
        state.XB.Values.tensor.copy_(output);

        // 如果需要，可以在这里释放 scores 和 attentionWeights 的内存
        scores.Dispose();
        attentionWeights.Dispose();
    }

    private static void ComputeRopeOld(State state, int position, Configuration config, Weights weights, int headSize)
    {
        var debug = false;// position > 0;
                          // RoPE 相对位置编码：在每个头中对 q 和 k 进行复值旋转
                          // GPT-NeoX 风格的 RoPE，实部/虚部分量以 headSize/2 的偏移量存储在每个头中，而不是连续存储。
        for (int h = 0; h < config.NumberOfHeads; ++h)
        {
            int rotn = h < config.NumberOfKeyValueHeads ? 2 : 1; // 多少个向量？2 = q & k, 1 = 仅 q
            int poffset = h * headSize;
            for (int i0 = 0; i0 < headSize; i0 += 2)
            {
                int ic = i0 / 2;
                float fcr = weights.FreqCisReal.Values[position * (headSize / 2) + ic];
                float fci = weights.FreqCisImag.Values[position * (headSize / 2) + ic];
                for (int v = 0; v < rotn; v++)
                {
                    FloatTensor vec = v == 0 ? state.Q : state.K; // 要旋转的向量（查询或键）
                    float v0 = vec.Values[poffset + ic];
                    float v1 = vec.Values[poffset + ic + headSize / 2];

                    vec.SetFloat(poffset + ic, v0 * fcr - v1 * fci);
                    vec.SetFloat(poffset + ic + headSize / 2, v0 * fci + v1 * fcr);

                    if (debug)
                    {
                        Debug.WriteLine($"{position} {h} {ic} {v0} {v1} {vec.GetFloat(poffset + ic)} {vec.GetFloat(poffset + ic + headSize / 2)}");
                    }

                }
            }
        }
    }
}

