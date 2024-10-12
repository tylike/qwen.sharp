using System.Runtime.CompilerServices;
using TorchSharp;
using static TorchSharp.torch;

public static class TransformerForward
{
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
        weights.TokenEmbeddingTable.CopyTo(token * dim, state.X, 0, dim);

        ForwardLayers(state, position, config, weights, dim, headSize, kvDim, kvMul, sqrtHeadSize);

        // 最后的 rmsnorm
        state.X.RMSNormInPlace(state.X, weights.RmsFinalWeight, dim, config.RmsNormEps);
        state.X.Dump(10, $"[{position}]-x.rmsnorm-state.x = {token}");

        // 分类为 logits
        state.Logits.MatmulInplace(weights.Wcls, state.X, config.VocabularySize, dim);
        state.Logits.Dump(10, $"[{position}]-Wcls.Matmul*state.Logits = {token}");

        return state.Logits;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ForwardLayers(State state, int position, Configuration config, Weights weights, int dim, int headSize, int kvDim, int kvMul, float sqrtHeadSize)
    {
        // 前向传播所有层
        for (int layerIndex = 0; layerIndex < config.NumberOfLayers; layerIndex++)
        {
            // 注意力 rmsnorm
            state.XB.RMSNormInPlace(state.X, weights.RmsAttWeight[layerIndex], dim, config.RmsNormEps);

            // 计算注意力
            ComputeAttention(state, position, config, weights, dim, headSize, kvDim, kvMul, sqrtHeadSize, layerIndex);

            // 残差连接回 x
            state.X.AddInPlace(state.XB2);

            // ffn rmsnorm
            state.XB.RMSNormInPlace(state.X, weights.RmsFfnWeight[layerIndex], dim, config.RmsNormEps);

            // FFN 计算
            state.HB.MatmulInplace(weights.W1[layerIndex], state.XB, config.HiddenDim, dim);
            state.HB2.MatmulInplace(weights.W3[layerIndex], state.XB, config.HiddenDim, dim);

            // SwiGLU 非线性
            state.HB.ApplySigmoid();
            state.HB.MultiplyInPlace(state.HB2);

            // 最后的矩阵乘法以获得 ffn 的输出
            state.XB.MatmulInplace(weights.W2[layerIndex], state.HB, dim, config.HiddenDim);

            // 残差连接
            state.X.AddInPlace(state.XB);
        }
    }
    private static void ComputeRope2(State state, int position, Configuration config, Weights weights, int headSize)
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
    private static void ComputeRope(State state, int position, Configuration config, Weights weights)
    {
        int headSize = config.HeadSize;
        int numHeads = config.NumberOfHeads;
        int numKVHeads = config.NumberOfKeyValueHeads;

        // 获取 FreqCIS
        var freqCis = weights.FreqCIS[position];  // shape: [14, 32]

        var q = state.Q.Values.tensor;
        var k = state.K.Values.tensor;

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

        // 并行应用旋转
        ApplyRotationParallel(combined, freqCisReal, freqCisImag);

        // 分离并重塑回原始形状
        q.copy_(combined.narrow(0, 0, numHeads).view(-1));
        k.copy_(combined.narrow(0, numHeads, numKVHeads).view(-1));
    }

    private static void ApplyRotationParallel(Tensor vec, Tensor freqCisReal, Tensor freqCisImag)
    {
        var halfSize = vec.shape[1] / 2;

        // 分离实部和虚部
        var x_real = vec.narrow(1, 0, halfSize);
        var x_imag = vec.narrow(1, halfSize, halfSize);

        // 一次性计算旋转
        var real_rotated = x_real * freqCisReal - x_imag * freqCisImag;
        var imag_rotated = x_real * freqCisImag + x_imag * freqCisReal;

        // 更新向量
        vec.narrow(1, 0, halfSize).copy_(real_rotated);
        vec.narrow(1, halfSize, halfSize).copy_(imag_rotated);
    }
    /*private static void ComputeRope(State state, int position, Configuration config, Weights weights)
    {
        int headSize = config.HeadSize;
        int numHeads = config.NumberOfHeads;
        int numKVHeads = config.NumberOfKeyValueHeads;

        // 获取 FreqCIS
        var freqCis = weights.FreqCIS[position];  // shape: [14, 32]

        var q = state.Q.Values.tensor;
        var k = state.K.Values.tensor;

        // 确保 q 和 k 的形状正确
        if (q.shape[0] != numHeads * headSize || k.shape[0] != numKVHeads * headSize)
        {
            throw new InvalidOperationException($"Unexpected shape for q or k. q shape: {string.Join(", ", q.shape)}, k shape: {string.Join(", ", k.shape)}");
        }

        // 重塑 q 和 k 为 3D 张量
        var qReshaped = q.view(numHeads, 1, headSize);
        var kReshaped = k.view(numKVHeads, 1, headSize);

        // 准备 FreqCIS
        var freqCisExpanded = freqCis.unsqueeze(1);  // [14, 1, 32]
        var freqCisReal = freqCisExpanded.real;
        var freqCisImag = freqCisExpanded.imag;

        // 并行应用旋转
        ApplyRotationParallel(qReshaped, freqCisReal.narrow(0, 0, numHeads), freqCisImag.narrow(0, 0, numHeads));
        ApplyRotationParallel(kReshaped, freqCisReal.narrow(0, 0, numKVHeads), freqCisImag.narrow(0, 0, numKVHeads));

        // 重塑回原始形状
        q.copy_(qReshaped.view(-1));
        k.copy_(kReshaped.view(-1));
    }

    private static void ApplyRotationParallel(Tensor vec, Tensor freqCisReal, Tensor freqCisImag)
    {
        var halfSize = vec.shape[2] / 2;
        var real = vec.narrow(2, 0, halfSize);
        var imag = vec.narrow(2, halfSize, halfSize);

        var real_rotated = real * freqCisReal - imag * freqCisImag;
        var imag_rotated = real * freqCisImag + imag * freqCisReal;

        vec.narrow(2, 0, halfSize).copy_(real_rotated);
        vec.narrow(2, halfSize, halfSize).copy_(imag_rotated);
    }
    */
    private static void PrintTensorInfo(State state, int position, Configuration config, Weights weights, int dim, int headSize, int kvDim, int kvMul, int layerIndex)
    {
        Console.WriteLine("=== Tensor and Variable Information ===");

        Console.WriteLine($"Position: {position}");
        Console.WriteLine($"Config.NumberOfHeads: {config.NumberOfHeads}");
        Console.WriteLine($"HeadSize: {headSize}");
        Console.WriteLine($"Dim: {dim}");
        Console.WriteLine($"KvDim: {kvDim}");
        Console.WriteLine($"KvMul: {kvMul}");

        Console.WriteLine($"Q shape: {string.Join(", ", state.Q.Values.tensor.shape)}");
        Console.WriteLine($"K shape: {string.Join(", ", state.K.Values.tensor.shape)}");
        Console.WriteLine($"V shape: {string.Join(", ", state.V.Values.tensor.shape)}");

        Console.WriteLine($"KeyCache[{layerIndex}] shape: {string.Join(", ", state.KeyCache[layerIndex].Values.tensor.shape)}");
        Console.WriteLine($"ValueCache[{layerIndex}] shape: {string.Join(", ", state.ValueCache[layerIndex].Values.tensor.shape)}");

        Console.WriteLine($"XB shape: {string.Join(", ", state.XB.Values.tensor.shape)}");
        Console.WriteLine($"XB2 shape: {string.Join(", ", state.XB2.Values.tensor.shape)}");

        Console.WriteLine($"Wq[{layerIndex}] shape: {string.Join(", ", weights.Wq[layerIndex].Values.tensor.shape)}");
        Console.WriteLine($"Wk[{layerIndex}] shape: {string.Join(", ", weights.Wk[layerIndex].Values.tensor.shape)}");
        Console.WriteLine($"Wv[{layerIndex}] shape: {string.Join(", ", weights.Wv[layerIndex].Values.tensor.shape)}");
        Console.WriteLine($"Wo[{layerIndex}] shape: {string.Join(", ", weights.Wo[layerIndex].Values.tensor.shape)}");

        if (weights.QBias != null && weights.QBias[layerIndex] != null)
            Console.WriteLine($"QBias[{layerIndex}] shape: {string.Join(", ", weights.QBias[layerIndex].Values.tensor.shape)}");
        if (weights.KBias != null && weights.KBias[layerIndex] != null)
            Console.WriteLine($"KBias[{layerIndex}] shape: {string.Join(", ", weights.KBias[layerIndex].Values.tensor.shape)}");
        if (weights.VBias != null && weights.VBias[layerIndex] != null)
            Console.WriteLine($"VBias[{layerIndex}] shape: {string.Join(", ", weights.VBias[layerIndex].Values.tensor.shape)}");

        Console.WriteLine("======================================");
    }
    private static void ComputeAttention(State state, int position, Configuration config, Weights weights, int dim, int headSize, int kvDim, int kvMul, float sqrtHeadSize, int layerIndex)
    {
        // 初始化 qkv（保持不变）
        state.Q.MatmulWithBiasInplace(weights.Wq[layerIndex], state.XB, weights.QBias?[layerIndex], dim, dim);
        state.K.MatmulWithBiasInplace(weights.Wk[layerIndex], state.XB, weights.KBias?[layerIndex], kvDim, dim);
        state.V.MatmulWithBiasInplace(weights.Wv[layerIndex], state.XB, weights.VBias?[layerIndex], kvDim, dim);

        // Rope 位置编码（保持不变）
        ComputeRope(state, position, config, weights);

        // 缓存 kv（保持不变）
        state.K.CopyTo(0, state.KeyCache[layerIndex], position * kvDim, kvDim);
        state.V.CopyTo(0, state.ValueCache[layerIndex], position * kvDim, kvDim);

        // 多头注意力计算
        int seqLen = position + 1;

        // 重塑 Q、K 和 V
        var Q = state.Q.Values.tensor.view(config.NumberOfHeads, headSize);
        var K = state.KeyCache[layerIndex].Values.tensor.narrow(0, 0, seqLen * kvDim)
            .view(seqLen, config.NumberOfHeads / kvMul, headSize).transpose(0, 1);
        var V = state.ValueCache[layerIndex].Values.tensor.narrow(0, 0, seqLen * kvDim)
            .view(seqLen, config.NumberOfHeads / kvMul, headSize).transpose(0, 1);

        // 计算注意力分数
        var scores = torch.empty(config.NumberOfHeads, seqLen);
        for (int h = 0; h < config.NumberOfHeads; h++)
        {
            var qh = Q.narrow(0, h, 1);
            var kh = K.narrow(0, h / kvMul, 1).squeeze(0);
            scores[h] = torch.matmul(qh, kh.t()) / sqrtHeadSize;
        }

        // 应用 softmax
        var attentionWeights = torch.softmax(scores, dim: -1);

        // 计算加权和
        var output = torch.empty(dim);
        for (int h = 0; h < config.NumberOfHeads; h++)
        {
            var vh = V.narrow(0, h / kvMul, 1).squeeze(0);
            var weightedV = torch.matmul(attentionWeights[h].unsqueeze(0), vh);
            output.narrow(0, h * headSize, headSize).copy_(weightedV.squeeze(0));
        }

        // 更新 XB
        state.XB.Values.tensor.copy_(output);

        // 最后的矩阵乘法以获得注意力的输出（保持不变）
        state.XB2.MatmulInplace(weights.Wo[layerIndex], state.XB, dim, dim);

        // 清理临时张量
        scores.Dispose();
        attentionWeights.Dispose();
        output.Dispose();
    }
    private static void ComputeAttention1(State state, int position, Configuration config, Weights weights, int dim, int headSize, int kvDim, int kvMul, float sqrtHeadSize, int layerIndex)
    {
        PrintTensorInfo(state, position, config, weights, dim, headSize, kvDim, kvMul, layerIndex);
        // 初始化 qkv
        state.Q.MatmulWithBiasInplace(weights.Wq[layerIndex], state.XB, weights.QBias?[layerIndex], dim, dim);
        state.K.MatmulWithBiasInplace(weights.Wk[layerIndex], state.XB, weights.KBias?[layerIndex], kvDim, dim);
        state.V.MatmulWithBiasInplace(weights.Wv[layerIndex], state.XB, weights.VBias?[layerIndex], kvDim, dim);

        // Rope 位置编码
        ComputeRope(state, position, config, weights);

        // 缓存 kv
        state.K.CopyTo(0, state.KeyCache[layerIndex], position * kvDim, kvDim);
        state.V.CopyTo(0, state.ValueCache[layerIndex], position * kvDim, kvDim);

        // 多头注意力计算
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
                    state.KeyCache[layerIndex].Values.tensor.narrow(0, keyCacheOffset, headSize)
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
                    state.ValueCache[layerIndex].Values.tensor.narrow(0, vOffset, headSize).mul(a)
                );
            }
        }

        // 更新 XB
        state.XB.Values.tensor.copy_(output);

        // 如果需要，可以在这里释放 scores 和 attentionWeights 的内存
        scores.Dispose();
        attentionWeights.Dispose();

        // 最后的矩阵乘法以获得注意力的输出
        state.XB2.MatmulInplace(weights.Wo[layerIndex], state.XB, dim, dim);
    }
}

