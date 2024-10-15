using System.Drawing;
using System.Numerics;
using System.Runtime.CompilerServices;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

public static class TransformerForward
{        // 合并 kIndices 和 vIndices
    static Tensor indices;
    public static Tensor Forward(Model model, State state, int token, int position)
    {
        using (torch.no_grad())
        {
            return ForwardCore(model, state, token, position);
        }
    }
    public static Tensor ForwardCore(Model model, State state, int token, int position)
    {
        // 一些便利变量
        var config = model.Configuration;
        var weights = model.ModelWeights;
        int dim = config.Dim;
        int headSize = config.HeadSize;
        int kvDim = (config.Dim * config.NumberOfKeyValueHeads) / config.NumberOfHeads;
        int kvMul = config.NumberOfHeads / config.NumberOfKeyValueHeads; // 多查询中 kv 共享的整数乘数
        float sqrtHeadSize = (float)Math.Sqrt(headSize);

        indices =
        torch.arange(0, config.NumberOfHeads) //, device: state.TKeyCache.device)
        .div(kvMul, rounding_mode: RoundingMode.floor)
        .mul(headSize)
        .unsqueeze(-1)
        .expand(-1, headSize)
        .add(torch.arange(0, headSize));
        indices = indices.view(-1);//, device: state.TKeyCache.device));

        // 将 token 嵌入复制到 x
        state.TX.copy_(weights.TokenEmbeddingTable[token]);
        //var sourceRegion = this.Values.tensor.narrow(0, thisOffset, size);
        //var targetRegion = that.narrow(0, thatOffset, size);
        //targetRegion.copy_(sourceRegion);

        ForwardLayers(state, position, config, weights, dim, headSize, kvDim, kvMul, sqrtHeadSize);

        // 最后的 rmsnorm
        //state.X.RMSNormInPlace(state.X, weights.RmsFinalWeight, dim, config.RmsNormEps);
        state.TX =
                 torch.nn.functional.layer_norm(state.TX, new long[] { dim }, weight: weights.RmsFinalWeight, bias: null, eps: config.RmsNormEps);

        // 分类为 logits
        state.Logits = weights.TWcls.matmul(state.TX);

        return state.Logits;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ForwardLayers(State state, int position, Configuration config, Weights weights, int dim, int headSize, int kvDim, int kvMul, float sqrtHeadSize)
    {
        // 前向传播所有层
        for (int layerIndex = 0; layerIndex < config.NumberOfLayers; layerIndex++)
        {
            // 注意力 rmsnorm
            state.TXB =
                 torch.nn.functional.layer_norm(state.TX, new long[] { dim }, weight: weights.RmsAttWeight[layerIndex], bias: null, eps: config.RmsNormEps);
            //RMSNormInPlace(state.X, weights.RmsAttWeight[layerIndex], dim, config.RmsNormEps);

            // 计算注意力

            ComputeAttention(state, position, config, weights, dim, headSize, kvDim, kvMul, sqrtHeadSize, layerIndex);

            // 残差连接回 x
            state.TX.add_(state.TXB2);

            // ffn rmsnorm
            //state.XB.RMSNormInPlace(state.X, weights.RmsFfnWeight[layerIndex], dim, config.RmsNormEps);
            state.TXB =
                 torch.nn.functional.layer_norm(state.TX, new long[] { dim }, weight: weights.RmsFfnWeight[layerIndex], bias: null, eps: config.RmsNormEps);

            // FFN 计算
            state.THB = weights.TW1[layerIndex].matmul(state.TXB);
            state.HB2 = weights.TW3[layerIndex].matmul(state.TXB);

            // SwiGLU 非线性
            var t = state.THB;
            state.THB = t / (1.0f + (-t).exp());//.ApplySigmoid();
            state.THB = state.THB.multiply(state.HB2);

            // 最后的矩阵乘法以获得 ffn 的输出
            state.TXB = weights.TW2[layerIndex].matmul(state.THB);

            // 残差连接
            state.TX.add_(state.TXB);
        }
    }
    private static void ComputeRope(State state, int position, Configuration config, Weights weights)
    {
        int headSize = config.HeadSize;
        int numHeads = config.NumberOfHeads;
        int numKVHeads = config.NumberOfKeyValueHeads;

        // 获取 FreqCIS
        var freqCis = weights.FreqCIS[position];  // shape: [14, 32]

        var q = state.TQ;
        var k = state.TK;

        // 确保 q 和 k 的形状正确
        if (q.shape[0] != numHeads * headSize || k.shape[0] != numKVHeads * headSize)
        {
            throw new InvalidOperationException($"Unexpected shape for q or k. q shape: {string.Join(", ", q.shape)}, k shape: {string.Join(", ", k.shape)}");
        }

        // 重塑 q 和 k，并合并为一个张量
        var qReshaped = q.view(numHeads, headSize);
        var kReshaped = k.view(numKVHeads, headSize);
        var combined = torch.cat(new[] { qReshaped, kReshaped }, 0);  // shape: [(numHeads + numKVHeads), headSize]

        // 准备 FreqCIS
        var freqCisReal = freqCis.real;
        var freqCisImag = freqCis.imag;

        // 确保 freqCis 的形状与 combined 匹配
        if (freqCisReal.shape[0] < combined.shape[0])
        {
            freqCisReal = freqCisReal.repeat(new long[] { (long)Math.Ceiling((double)combined.shape[0] / freqCisReal.shape[0]), 1 });
            freqCisImag = freqCisImag.repeat(new long[] { (long)Math.Ceiling((double)combined.shape[0] / freqCisImag.shape[0]), 1 });
        }

        // 裁剪 freqCis 以匹配 combined 的行数
        freqCisReal = freqCisReal.narrow(0, 0, combined.shape[0]);
        freqCisImag = freqCisImag.narrow(0, 0, combined.shape[0]);

        // 应用旋转
        var halfSize = combined.shape[1] / 2;

        // 分离实部和虚部
        var x_real = combined.narrow(1, 0, halfSize);
        var x_imag = combined.narrow(1, halfSize, halfSize);

        // 计算旋转
        var real_rotated = x_real * freqCisReal - x_imag * freqCisImag;
        var imag_rotated = x_real * freqCisImag + x_imag * freqCisReal;

        // 直接更新 combined
        combined.narrow(1, 0, halfSize).copy_(real_rotated);
        combined.narrow(1, halfSize, halfSize).copy_(imag_rotated);

        // 分离并重塑回原始形状
        state.TQ = combined.narrow(0, 0, numHeads).view(-1);
        state.TK = combined.narrow(0, numHeads, numKVHeads).view(-1);
    }
    private static void ComputeAttention(State state, int position, Configuration config, Weights weights, int dim, int headSize, int kvDim, int kvMul, float sqrtHeadSize, int layerIndex)
    {
        //n_heads:14
        //headSize:64
        //dim:896
        //layers:24

        //[896] =  matmul([896X896] , [896]).add([896])
        state.TQ = weights.TQBias[layerIndex].addmv(weights.TWQ[layerIndex], state.TXB);
        state.TK = weights.TKBias[layerIndex].addmv(weights.TWK[layerIndex], state.TXB);
        state.TV = weights.TVBias[layerIndex].addmv(weights.TWV[layerIndex], state.TXB);

        ComputeRope(state, position, config, weights);
        state.TKeyCache[layerIndex, position] = (state.TK);
        state.TValueCache[layerIndex, position] = (state.TV);

        int seqLen = position + 1;
        using var Q = state.TQ.view(config.NumberOfHeads, headSize, 1);

        using var K = state.TKeyCache[layerIndex].narrow(0, 0, seqLen)
            .index_select(1, indices)
            .view(seqLen, config.NumberOfHeads, headSize);

        using var V = state.TValueCache[layerIndex].narrow(0, 0, seqLen)
            .index_select(1, indices)
            .view(seqLen, config.NumberOfHeads, headSize);

        using var scores = torch.bmm(K.transpose(0, 1), Q).squeeze(-1).div(sqrtHeadSize);
        using var attentionWeights = torch.softmax(scores, dim: 1);

        var output = torch.bmm(attentionWeights.unsqueeze(-1).transpose(1, 2), V.transpose(0, 1)).squeeze(1).view(-1);

        state.TXB = (output);
        state.TXB2 = matmul(weights.TWO[layerIndex], state.TXB);
    }
}

