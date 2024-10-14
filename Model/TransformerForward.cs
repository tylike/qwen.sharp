using System.Numerics;
using System.Runtime.CompilerServices;
using TorchSharp;
using static TorchSharp.torch;

public static class TransformerForward
{        // 合并 kIndices 和 vIndices
    static Tensor indices;
    public static FloatTensor Forward(Model model, State state, int token, int position)
    {
        using (torch.no_grad())
        {
            return ForwardCore(model, state, token, position);
        }
    }
    public static FloatTensor ForwardCore(Model model, State state, int token, int position)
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

        // 并行应用旋转
        ApplyRotationParallel(combined, freqCisReal, freqCisImag);

        // 分离并重塑回原始形状
        state.TQ = (combined.narrow(0, 0, numHeads).view(-1));
        state.TK = (combined.narrow(0, numHeads, numKVHeads).view(-1));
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

    private static void ComputeAttention(State state, int position, Configuration config, Weights weights, int dim, int headSize, int kvDim, int kvMul, float sqrtHeadSize, int layerIndex)
    {
        //n_heads:14
        //headSize:64
        //dim:896
        //layers:24

        //[896] =  matmul([896X896] , [896]).add([896])
        state.TQ = matmul(weights.TWQ[layerIndex], state.XB.Values.tensor).add(weights.TQBias[layerIndex]);
        //[128] =  matmul([128X896], [896]).add([128])
        state.TK = matmul(weights.TWK[layerIndex], state.XB.Values.tensor).add(weights.TKBias[layerIndex]);
        state.TV = matmul(weights.TWV[layerIndex], state.XB.Values.tensor).add(weights.TVBias[layerIndex]);
        //[128] =  matmul([128X896], [896]).add([128])

        ComputeRope(state, position, config, weights);
        //[24,8192,128][layerIndex,position] = [128]
        state.TKeyCache[layerIndex, position] = (state.TK);
        //[24,8192,128][...] = [128]
        state.TValueCache[layerIndex, position] = (state.TV);

        int seqLen = position + 1;

        var Q = state.TQ.view(config.NumberOfHeads, headSize, 1);

        //// 预分配 K 和 V 张量
        var K = torch.empty(new long[] { config.NumberOfHeads, headSize, seqLen }, device: state.TKeyCache.device);
        var V = torch.empty(new long[] { config.NumberOfHeads, headSize, seqLen }, device: state.TValueCache.device);
        //填充 K 和 V
        for (int t = 0; t < seqLen; t++)
        {
            var kSlice = state.TKeyCache[layerIndex, t].index_select(0, indices).view(config.NumberOfHeads, headSize);
            var vSlice = state.TValueCache[layerIndex, t].index_select(0, indices).view(config.NumberOfHeads, headSize);

            K.select(2, t).copy_(kSlice);
            V.select(2, t).copy_(vSlice);
        }

        //==================================================================================

        var scores = bmm(Q.transpose(1, 2), K).squeeze(1) / sqrt((double)headSize);

        var attentionWeights = torch.softmax(scores, dim: 1);

        // 使用转置来匹配之前的维度顺序
        V = V.transpose(1, 2);

        var output = torch.bmm(attentionWeights.unsqueeze(1), V).squeeze(1).view(-1);

        state.XB.Values.tensor.copy_(output);
        scores.Dispose();
        attentionWeights.Dispose();
        state.XB2.MatmulInplace(weights.Wo[layerIndex], state.XB, dim, dim);
    }

    private static void ComputeAttention没整明白版(State state, int position, Configuration config, Weights weights, int dim, int headSize, int kvDim, int kvMul, float sqrtHeadSize, int layerIndex)
    {
        state.TQ = matmul(weights.TWQ[layerIndex], state.XB.Values.tensor).add(weights.TQBias[layerIndex]);
        state.TK = matmul(weights.TWK[layerIndex], state.XB.Values.tensor).add(weights.TKBias[layerIndex]);
        state.TV = matmul(weights.TWV[layerIndex], state.XB.Values.tensor).add(weights.TVBias[layerIndex]);

        // Rope 位置编码
        ComputeRope(state, position, config, weights);

        // 缓存 kv
        // var k = tensor(128);
        // var keyCache = tensor(24,8192,128);
        // keyCache[layerIndex,position].copy_(k);

        state.TKeyCache[layerIndex, position].copy_(state.TK);
        state.TValueCache[layerIndex, position].copy_(state.TV);

        //state.K.CopyTo(0, state.KeyCache[layerIndex], position * kvDim, kvDim);
        //state.V.CopyTo(0, state.ValueCache[layerIndex], position * kvDim, kvDim);

        // 多头注意力计算
        int seqLen = position + 1;
        int totalHeadSize = config.NumberOfHeads * headSize;

        // 计算所有头的注意力分数
        #region 速度=0.1版
        //var scores = torch.empty(config.NumberOfHeads, seqLen);
        ////从0到14(个头)
        //for (int h = 0; h < config.NumberOfHeads; h++)
        //{
        //    int qOffset = h * headSize;//q数据的offset,可能因为不是最佳的维度
        //    int keyCacheOffset = (h / kvMul) * headSize; // h/kvMul(2) * 64,当前kvmul=2,所以  [0..7]是0,[8..16]是64，state.TKeyCache[layerIndex, t]一共长128
        //    for (int t = 0; t < seqLen; t++)
        //    {
        //        float score =
        //            state.TQ.narrow(0, qOffset, headSize) //选取qOffset(头序号*64) , headSize:64个
        //            .dot(state.TKeyCache[layerIndex, t].narrow(0, keyCacheOffset, headSize))
        //            .item<float>() / sqrtHeadSize;

        //        scores[h, t] = score;
        //    }
        //}
        #endregion

        #region 测试2
        //// 首先，将 state.TQ 重塑为 [NumberOfHeads, headSize, 1]
        //var Q = state.TQ.view(config.NumberOfHeads, headSize, 1);

        //var scores = torch.empty(config.NumberOfHeads, seqLen);

        //// 创建 keyCacheOffset 索引
        //var keyCacheOffsetIndices = torch.arange(config.NumberOfHeads).div(kvMul, rounding_mode: RoundingMode.floor).@long() * headSize;
        //// 创建序列索引
        //var seqIndices = torch.arange(seqLen).unsqueeze(0).expand(config.NumberOfHeads, -1);
        //// 创建 keyCache 索引
        //var keyCacheIndices = keyCacheOffsetIndices.unsqueeze(1).unsqueeze(2) + torch.arange(headSize).unsqueeze(0).unsqueeze(1);

        //// 选择 keyCache 数据
        //var keyCacheSelected = state.TKeyCache[layerIndex]
        //    .index_select(0, seqIndices.view(-1))
        //    .view(config.NumberOfHeads, seqLen, -1)
        //    .gather(2, keyCacheIndices.expand(-1, seqLen, -1));

        //// 计算点积
        //scores = torch.bmm(Q.transpose(1, 2), keyCacheSelected).squeeze(1) / sqrtHeadSize;
        #endregion

        #region 速度=1.0版
        //计算所有头的注意力分数
        int kvHeads = config.NumberOfHeads / kvMul;

        // 重塑 Query 张量
        var Q = state.TQ.view(config.NumberOfHeads, headSize, 1);
        //Console.WriteLine($"Q shape: [{string.Join(", ", Q.shape)}], device: {Q.device}, dtype: {Q.dtype}");

        // 创建用于选择正确 key cache 元素的索引
        var kIndices = torch
            .arange(0, config.NumberOfHeads, device: state.TKeyCache.device) //一共几个
            .div(kvMul, rounding_mode: RoundingMode.floor)  // 除2,得到了序列
            .mul(headSize)
            .unsqueeze(-1)
            .expand(-1, headSize)
            .add(torch.arange(0, headSize, device: state.TKeyCache.device));

        // 从 TKeyCache 中选择正确的元素
        var kList = new List<torch.Tensor>();
        for (int t = 0; t < seqLen; t++)
        {
            var k = state.TKeyCache[layerIndex, t].index_select(0, kIndices.view(-1)).view(config.NumberOfHeads, headSize);
            kList.Add(k);
        }
        var K = torch.stack(kList.ToArray(), -1);

        //Console.WriteLine($"K shape: [{string.Join(", ", K.shape)}], device: {K.device}, dtype: {K.dtype}");
        // 计算注意力分数
        var scores = bmm(Q.transpose(1, 2), K).squeeze(1) / sqrt((double)headSize);
        //Console.WriteLine($"Scores shape: [{string.Join(", ", scores.shape)}]");

        #endregion

        // 应用 softmax
        var attentionWeights = torch.softmax(scores, dim: 1);
        //Console.WriteLine($"Attention weights shape: [{string.Join(", ", attentionWeights.shape)}]");

        // 创建用于选择正确 value cache 元素的索引
        var vIndices = torch.arange(0, config.NumberOfHeads, device: state.TValueCache.device)
            .div(kvMul, rounding_mode: RoundingMode.floor)
            .mul(headSize)
            .unsqueeze(-1)
            .expand(-1, headSize)
            .add(torch.arange(0, headSize, device: state.TValueCache.device));

        // 从 TValueCache 中选择正确的元素
        var vList = new List<torch.Tensor>();
        for (int t = 0; t < seqLen; t++)
        {
            var v = state.TValueCache[layerIndex, t].index_select(0, vIndices.view(-1)).view(config.NumberOfHeads, headSize);
            vList.Add(v);
        }

        var V = torch.stack(vList.ToArray(), 1);
        //Console.WriteLine($"V shape: [{string.Join(", ", V.shape)}]");

        // 计算加权和
        var output = torch.bmm(attentionWeights.unsqueeze(1), V).squeeze(1);
        //Console.WriteLine($"Output shape: [{string.Join(", ", output.shape)}]");

        // 重塑输出以匹配原始形状
        output = output.view(-1);
        //Console.WriteLine($"Reshaped output shape: [{string.Join(", ", output.shape)}]");


        // 更新 XB
        state.XB.Values.tensor.copy_(output);

        // 如果需要，可以在这里释放 scores 和 attentionWeights 的内存
        scores.Dispose();
        attentionWeights.Dispose();

        // 最后的矩阵乘法以获得注意力的输出
        state.XB2.MatmulInplace(weights.Wo[layerIndex], state.XB, dim, dim);
    }
}

