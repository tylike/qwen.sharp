using System.Diagnostics;
using System.Drawing;
using System.Numerics;
using System.Runtime.CompilerServices;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.jit;
using static TorchSharp.torch.nn;
public static class AttentionVisualizer
{
    public static void PrintAttentionScores(this torch.Tensor attentionScores)
    {
        var headCount = attentionScores.shape[0];
        var positionCount = attentionScores.shape[1]-1;

        Debug.WriteLine("当前token对之前token的注意力分数：");

        //foreach (var t in Llama3.Tokens)
        //{
        //    Console.Write($"{t} ");
        //}

        Debug.WriteLine("头\\位置\t" + string.Join("\t", Enumerable.Range(0, (int)positionCount).Select(i => $"位置{i}")));

        for (int head = 0; head < headCount; head++)
        {
            string row = $"头{head}\t";
            for (int pos = 0; pos < positionCount; pos++)
            {
                float score = attentionScores[head, pos].item<float>();
                row += $"{Llama3.Tokens[pos]}={score:F4}\t";
            }
            Debug.WriteLine(row);
        }
    }
}

public static class TransformerForward
{        // 合并 kIndices 和 vIndices
    static Tensor indices;

    public static Tensor Forward(Model model, State state, int token, int position)
    {
        using var grad = no_grad();
        var config = model.Configuration;
        var weights = model.ModelWeights;
        int dim = config.Dim;
        int headSize = config.HeadSize;
        int kvDim = (config.Dim * config.NumberOfKeyValueHeads) / config.NumberOfHeads;
        int kvMul = config.NumberOfHeads / config.NumberOfKeyValueHeads; // 多查询中 kv 共享的整数乘数
        float sqrtHeadSize = (float)Math.Sqrt(headSize);
        if (Equals(indices, null))
        {
            indices =
            arange(0, config.NumberOfHeads) //, device: state.TKeyCache.device)
            .div(kvMul, rounding_mode: RoundingMode.floor)
            .mul(headSize)
            .unsqueeze(-1)
            .expand(-1, headSize)
            .add(arange(0, headSize));
            indices = indices.view(-1);//, device: state.TKeyCache.device));
        }

        // 将 token 嵌入复制到 x
        state.X.copy_(weights.TokenEmbeddingTable[token]);
        ForwardLayers(state, position, config, weights, dim, headSize, kvDim, kvMul, sqrtHeadSize);
        // 最后的 rmsnorm
        state.X = functional.layer_norm(state.X, [dim], weight: weights.RmsFinalWeight, bias: null, eps: config.RmsNormEps);
        // 分类为 logits
        state.Logits = weights.Wcls.matmul(state.X);
        return state.Logits;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ForwardLayers(State state, int position, Configuration config, Weights weights, int dim, int headSize, int kvDim, int kvMul, float sqrtHeadSize)
    {
        // 前向传播所有层
        for (int layerIndex = 0; layerIndex < config.NumberOfLayers; layerIndex++)
        {
            // 注意力 rmsnorm
            state.XB = functional.layer_norm(state.X, [dim], weight: weights.RmsAttWeight[layerIndex], bias: null, eps: config.RmsNormEps);
            //RMSNormInPlace(state.X, weights.RmsAttWeight[layerIndex], dim, config.RmsNormEps);

            // 计算注意力            
            state.XB = ComputeAttention(state, position, config, weights, dim, headSize, kvDim, kvMul, sqrtHeadSize, layerIndex);

            //state.Attention.copy_(state.XB);

            state.XB2 = matmul(weights.WO[layerIndex], state.XB);
            // 残差连接回 x
            state.X.add_(state.XB2);

            // ffn rmsnorm
            //state.XB.RMSNormInPlace(state.X, weights.RmsFfnWeight[layerIndex], dim, config.RmsNormEps);
            state.XB = functional.layer_norm(state.X, [dim], weight: weights.RmsFfnWeight[layerIndex], bias: null, eps: config.RmsNormEps);

            // FFN 计算
            state.HB = weights.W1[layerIndex].matmul(state.XB);
            state.HB2 = weights.W3[layerIndex].matmul(state.XB);

            // SwiGLU 非线性
            //var t = state.HB;
            //state.HB = t / (1.0f + (-t).exp());//.ApplySigmoid();
            state.HB = state.HB.silu_().multiply(state.HB2);

            // 最后的矩阵乘法以获得 ffn 的输出
            state.XB = weights.W2[layerIndex].matmul(state.HB);

            // 残差连接
            state.X.add_(state.XB);
        }
        var att = state.Attention;
    }
    private static void ComputeRope(State state, int position, Configuration config, Weights weights)
    {
        int headSize = config.HeadSize;
        int numHeads = config.NumberOfHeads;
        int numKVHeads = config.NumberOfKeyValueHeads;

        // 获取 FreqCIS
        var freqCis = weights.FreqCIS[position];  // shape: [14, 32]

        var q = state.Q;
        var k = state.K;

        // 确保 q 和 k 的形状正确
        if (q.shape[0] != numHeads * headSize || k.shape[0] != numKVHeads * headSize)
        {
            throw new InvalidOperationException($"Unexpected shape for q or k. q shape: {string.Join(", ", q.shape)}, k shape: {string.Join(", ", k.shape)}");
        }

        // 重塑 q 和 k，并合并为一个张量
        var qReshaped = q.view(numHeads, headSize);
        var kReshaped = k.view(numKVHeads, headSize);
        var combined = cat(new[] { qReshaped, kReshaped }, 0);  // shape: [(numHeads + numKVHeads), headSize]

        // 准备 FreqCIS
        var freqCisReal = freqCis.real;
        var freqCisImag = freqCis.imag;

        // 确保 freqCis 的形状与 combined 匹配
        if (freqCisReal.shape[0] < combined.shape[0])
        {
            freqCisReal = freqCisReal.repeat([(long)Math.Ceiling((double)combined.shape[0] / freqCisReal.shape[0]), 1]);
            freqCisImag = freqCisImag.repeat([(long)Math.Ceiling((double)combined.shape[0] / freqCisImag.shape[0]), 1]);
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
        state.Q = combined.narrow(0, 0, numHeads).view(-1);
        state.K = combined.narrow(0, numHeads, numKVHeads).view(-1);
    }

    const string functionDefinition = @"
def batch_addmv_qkv(xb: Tensor, wq: Tensor, wk: Tensor, wv: Tensor, 
                    qbias: Tensor, kbias: Tensor, vbias: Tensor) -> List[Tensor]:
    q = torch.addmv(qbias, wq, xb)
    k = torch.addmv(kbias, wk, xb)
    v = torch.addmv(vbias, wv, xb)
    return [q, k, v]
";
    private static Tensor ComputeAttention(State state, int position, Configuration config, Weights weights, int dim, int headSize, int kvDim, int kvMul, float sqrtHeadSize, int layerIndex)
    {
        //n_heads:14
        //headSize:64
        //dim:896
        //layers:24

        //[896] =  matmul([896X896] , [896]).add([896])
        ComputeQKV(state, weights, layerIndex, dim);

        ComputeRope(state, position, config, weights);
        state.KeyCache[layerIndex, position] = (state.K);
        state.ValueCache[layerIndex, position] = (state.V);

        int seqLen = position + 1;
        using var Q = state.Q.view(config.NumberOfHeads, headSize, 1);

        using var K = state.KeyCache[layerIndex].narrow(0, 0, seqLen)
            .index_select(1, indices)
            .view(seqLen, config.NumberOfHeads, headSize);

        using var V = state.ValueCache[layerIndex].narrow(0, 0, seqLen)
            .index_select(1, indices)
            .view(seqLen, config.NumberOfHeads, headSize);

        using var scores = bmm(K.transpose(0, 1), Q).squeeze(-1).div(sqrtHeadSize);
        using var attentionWeights = softmax(scores, dim: 1);
        state.Attention = GetCurrentTokenAttentionScores(attentionWeights, V);
        //tempAttention.narrow(1, 0, seqLen).copy_(attentionWeights);

        return bmm(attentionWeights.unsqueeze(-1).transpose(1, 2), V.transpose(0, 1)).squeeze(1).view(-1);
    }

    public static Tensor GetCurrentTokenAttentionScores(Tensor attentionWeights, Tensor V)
    {
        var headCount = attentionWeights.size(0);
        var currentPosition = attentionWeights.size(1) - 1; // 当前位置是最后一个
        var headSize = V.size(2);

        // 创建一个新的张量来存储结果
        var result = torch.zeros(new long[] { headCount, currentPosition + 1 });

        // 对每个头进行处理
        for (int head = 0; head < headCount; head++)
        {
            for (int pos = 0; pos <= currentPosition; pos++)
            {
                // 获取当前头对应位置的注意力权重
                var headWeight = attentionWeights[head, pos];

                // 获取当前头对应位置的 V 值
                var headV = V[pos, head];

                // 计算加权的 V 值
                var weightedV = headV * headWeight;

                // 使用 L2 范数作为分数
                result[head, pos] = weightedV.norm();
            }
        }

        return result;
    }


    public static void CompileMethod()
    {
        compiledFunc = compile(functionDefinition);
    }

    public static CompilationUnit ComputeRopeModule;
    public static CompilationUnit compiledFunc;
    private static void ComputeQKV(State state, Weights weights, int layerIndex, int dim)
    {
        // 假设我们有以下变量：
        // state.XB, weights.WQ, weights.WK, weights.WV, weights.QBias, weights.KBias, weights.VBias
        // 以及 layerIndex

        // 使用编译后的函数

        var result = compiledFunc.invoke<IList<Tensor>>("batch_addmv_qkv", new Tensor[] {
            state.XB,
            weights.WQ[layerIndex],
            weights.WK[layerIndex],
            weights.WV[layerIndex],
            weights.QBias[layerIndex],
            weights.KBias[layerIndex],
            weights.VBias[layerIndex]
        });
        // 解包结果并赋值给 state
        state.Q = result[0] as Tensor;
        state.K = result[1] as Tensor;
        state.V = result[2] as Tensor;



        //state.Q = weights.QBias[layerIndex].addmv(weights.WQ[layerIndex], state.XB);
        //state.K = weights.KBias[layerIndex].addmv(weights.WK[layerIndex], state.XB);
        //state.V = weights.VBias[layerIndex].addmv(weights.WV[layerIndex], state.XB);

    }

    private static void ComputeRope1(State state, int position, Configuration config, Weights weights, int headSize)
    {
        var debug = false;

        // 获取 freq_cis_real 和 freq_cis_imag
        var freq_cis_real = weights.FreqCIS.real.narrow(0, position * (headSize / 2), headSize / 2).view(-1);
        var freq_cis_imag = weights.FreqCIS.imag.narrow(0, position * (headSize / 2), headSize / 2).view(-1);

        for (int h = 0; h < config.NumberOfHeads; ++h)
        {
            int rotn = h < config.NumberOfKeyValueHeads ? 2 : 1;
            int poffset = h * headSize;

            for (int v = 0; v < rotn; v++)
            {
                var vec = v == 0 ? state.Q : state.K;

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
}

