using System.Diagnostics;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

public class MultiHeadAttention : Module
{
    private Configuration config;
    private Weights weights;
    private int layerIndex;
    private int headSize;
    private int numHeads;
    private int numKVHeads;
    private int dim;
    private float sqrtHeadSize;
    private int kvDim;
    private int kvMul;
    private Tensor indices;

    // QKV 投影矩阵
    private Linear queryProjection;
    private Linear keyProjection;
    private Linear valueProjection;
    private Linear outputProjection;
    private RotaryPositionEmbedding rope; // 新增 RoPE 模块

    public MultiHeadAttention(Configuration config, Weights weights, int layerIndex)
        : base($"MultiHeadAttention_{layerIndex}")
    {
        this.config = config;
        this.weights = weights;
        this.layerIndex = layerIndex;

        // 初始化参数
        this.headSize = config.HeadSize;
        this.numHeads = config.NumberOfHeads;
        this.numKVHeads = config.NumberOfKeyValueHeads;
        this.dim = config.Dim;
        this.sqrtHeadSize = (float)Math.Sqrt(headSize);
        this.kvDim = (config.Dim * config.NumberOfKeyValueHeads) / config.NumberOfHeads;
        this.kvMul = config.NumberOfHeads / config.NumberOfKeyValueHeads;

        // 初始化投影矩阵
        queryProjection = Linear(dim, dim, true);
        keyProjection = Linear(dim, kvDim, true);
        valueProjection = Linear(dim, kvDim, true);
        outputProjection = Linear(dim, dim, false);

        // 设置权重
        queryProjection.weight = new Parameter(weights.WQ[layerIndex]);
        queryProjection.bias = new Parameter(weights.QBias[layerIndex]);

        keyProjection.weight = new Parameter(weights.WK[layerIndex]);
        keyProjection.bias = new Parameter(weights.KBias[layerIndex]);

        valueProjection.weight = new Parameter(weights.WV[layerIndex]);
        valueProjection.bias = new Parameter(weights.VBias[layerIndex]);

        outputProjection.weight = new Parameter(weights.WO[layerIndex]);

        // 初始化 RoPE
        rope = new RotaryPositionEmbedding(config, weights);

        //RegisterComponents();
        InitializeIndices();
    }

    protected override void RegisterComponents()
    {
        register_module($"query_proj_{layerIndex}", queryProjection);
        register_module($"key_proj_{layerIndex}", keyProjection);
        register_module($"value_proj_{layerIndex}", valueProjection);
        register_module($"output_proj_{layerIndex}", outputProjection);
        register_module($"rope_{layerIndex}", rope);

    }

    private void InitializeIndices()
    {
        if (Object.Equals(indices, null))
        {
            indices = arange(0, numHeads)
                .div(kvMul, rounding_mode: RoundingMode.floor)
                .mul(headSize)
                .unsqueeze(-1)
                .expand(-1, headSize)
                .add(arange(0, headSize))
                .view(-1);
        }
    }

    /// <summary>
    /// Shape: [config.NumberOfLayers, config.ContextLength, KVDim]
    /// </summary>
    static Tensor KeyCache;

    /// <summary>
    /// Shape: [config.NumberOfLayers, config.ContextLength, KVDim]
    /// </summary>
    static Tensor ValueCache;
    public static Tokenizer Tokenizer { get; private set; }
    public static void InitializeCache(Configuration config,Tokenizer tokenizer)
    {
        KeyCache = zeros(config.NumberOfLayers, config.ContextLength, config.KVDim, dtype: Model.DType);
        ValueCache = zeros(config.NumberOfLayers, config.ContextLength,config.KVDim, dtype: Model.DType);
        Tokenizer = tokenizer;
    }

    public Tensor Forward(int position,Tensor xb,int token)
    {
        //以前的写法:
        //state.Q = weights.QBias[layerIndex].addmv(weights.WQ[layerIndex], state.XB);
        //state.K = weights.KBias[layerIndex].addmv(weights.WK[layerIndex], state.XB);
        //state.V = weights.VBias[layerIndex].addmv(weights.WV[layerIndex], state.XB);
        // 1. 计算 QKV,query/key/value Projection 是Linear
        

        var state_Q = queryProjection.forward(xb);
        var state_K = keyProjection.forward(xb);
        var state_V = valueProjection.forward(xb);
        
        // 2. 使用 RoPE 模块应用旋转位置编码
        rope.ApplyRotary(state_Q, state_K, position);

        // 3. 更新缓存
        KeyCache[layerIndex, position] = state_K;
        ValueCache[layerIndex, position] = state_V;

        // 4. 计算注意力得分
        int seqLen = position + 1;

        using var Q = state_Q.view(numHeads, headSize, 1);
        var attentionOutput =
        //    AttentionOps.GroupAttention2(KeyCache, ValueCache, Q, position, config, headSize, kvDim, kvMul, sqrtHeadSize, layerIndex, token);
        //AttentionOps.GroupAttentionOld(KeyCache,ValueCache, Q, position, config, headSize, kvDim, kvMul, sqrtHeadSize, layerIndex,token);
        //AttentionOps.GroupedAttention(Q, KeyCache, ValueCache, layerIndex, position, indices, sqrtHeadSize);

        #region 其他方法
        //AttentionOps.SimpleGroupedAttention(Q, state.KeyCache,state.ValueCache,layerIndex,position,numHeads,kvMul,sqrtHeadSize);
        //AttentionOps.GroupedAttention(Q, state.KeyCache, state.ValueCache, layerIndex, position, indices, sqrtHeadSize);
        //AttentionOps.CausalFlashAttention(Q, state.K, state.V, 256);

        //ScaledDotProductAttention.Forward(
        //        query: Q.transpose(1, 2),  // 调整维度以匹配期望的输入
        //        key: state.K,
        //        value: state.V,
        //        scale: 1.0f / sqrtHeadSize,
        //        is_causal: true,
        //        dropout_p: 0.0f
        //    );

        //AttentionOps.FlashAttention_Reshape(Q, KeyCache, ValueCache, layerIndex, position, sqrtHeadSize, 16384);
        AttentionOps.GroupFlashAttention(KeyCache,ValueCache,Q,position,config,headSize,kvDim,kvMul,sqrtHeadSize,layerIndex,token);

        //AttentionOps.FlashAttention2(Q, state.KeyCache, state.ValueCache, layerIndex, position, indices, sqrtHeadSize, 16384);
        //AttentionOps.GroupedAttention(
        //    query: Q,
        //    keyCache: state.KeyCache,
        //    valueCache: state.ValueCache,
        //    layerIndex: layerIndex,
        //    position: position,
        //    indices: indices,
        //    sqrtHeadSize: sqrtHeadSize
        //);
        #endregion
        // 7. 最终输出投影
        return outputProjection.forward(attentionOutput);
    }
}
public static class AttentionOps
{
    public static Tensor SimpleGroupedAttention(
    Tensor query,           // [num_heads, head_size, 1]
    Tensor keyCache,        // [seq_len, num_groups, head_size]
    Tensor valueCache,      // [seq_len, num_groups, head_size]
    int layerIndex,
    int position,
    int numHeads,
    int numGroups,
    float sqrtHeadSize)
    {
        // 1. 计算分组映射
        var headToGroupMapping = new List<long>();
        int headsPerGroup = numHeads / numGroups;
        for (int i = 0; i < numGroups; i++)
        {
            for (int j = 0; j < headsPerGroup; j++)
            {
                headToGroupMapping.Add(i);
            }
        }
        var indices = torch.tensor(headToGroupMapping.ToArray());

        // 2. 处理键值对
        int seqLen = position + 1;

        var K = keyCache[layerIndex]
            .narrow(0, 0, seqLen)                    // [seqLen, num_groups, head_size]
            .index_select(1, indices)                // [seqLen, num_heads, head_size]
            .transpose(0, 1);                        // [num_heads, seqLen, head_size]

        var V = valueCache[layerIndex]
            .narrow(0, 0, seqLen)                    // [seqLen, num_groups, head_size]
            .index_select(1, indices)                // [seqLen, num_heads, head_size]
            .transpose(0, 1);                        // [num_heads, seqLen, head_size]

        // 3. 计算注意力分数
        var scores = torch.bmm(K, query)             // [num_heads, seqLen, 1]
            .squeeze(-1)                             // [num_heads, seqLen]
            .div(sqrtHeadSize);                      // [num_heads, seqLen]

        // 4. 计算注意力权重
        var attentionWeights = torch.softmax(scores, dim: 1);  // [num_heads, seqLen]

        // 5. 计算输出
        return torch.bmm(
            attentionWeights.unsqueeze(-1).transpose(1, 2),    // [num_heads, 1, seqLen]
            V                                                   // [num_heads, seqLen, head_size]
        ).squeeze(1)                                           // [num_heads, head_size]
         .view(-1);                                           // [num_heads * head_size]
    }

    /// <summary>
    /// 执行分组自注意力计算
    /// </summary>
    /// <param name="query">查询张量 [num_heads, head_size, 1]</param>
    /// <param name="keyCache">键缓存</param>
    /// <param name="valueCache">值缓存</param>
    /// <param name="layerIndex">当前层索引</param>
    /// <param name="position">当前位置</param>
    /// <param name="indices">用于分组注意力的头部映射索引</param>
    /// <param name="sqrtHeadSize">头部大小的平方根，用于缩放注意力分数</param>
    /// <returns>注意力计算的输出 [num_heads * head_size]</returns>
    public static Tensor GroupedAttention(Tensor query, Tensor keyCache, Tensor valueCache, int layerIndex, int position, Tensor indices, float sqrtHeadSize)
    {
        int seqLen = position + 1;

        // 1. 从缓存中获取并重塑键值对
        // narrow(0, 0, seqLen): 只获取到当前位置的历史信息
        // index_select: 实现分组注意力的头部映射

        //这里为什么要使用indices?这是分组注意力,indices中指示了如何取数据,当前是14个前，前7、后7分别共享一份数据
        using var K = keyCache[layerIndex]
            .narrow(0, 0, seqLen)
            .index_select(1, indices)
            .view(seqLen, -1, query.size(1));  // [seq_len, num_heads, head_size]

        using var V = valueCache[layerIndex]
            .narrow(0, 0, seqLen)
            .index_select(1, indices)
            .view(seqLen, -1, query.size(1));  // [seq_len, num_heads, head_size]

        // 2. 计算注意力分数
        // K.transpose(0,1): [num_heads, seq_len, head_size]
        // bmm + squeeze: 批量矩阵乘法并移除单维度
        using var scores = bmm(K.transpose(0, 1), query)
            .squeeze(-1)                        // [num_heads, seq_len]
            .div(sqrtHeadSize);                // 缩放注意力分数

        // 3. 计算注意力权重
        using var attentionWeights = softmax(scores, dim: 1);    // [num_heads, seq_len]

        // 4. 计算最终输出
        // unsqueeze + transpose: 调整维度以进行批量矩阵乘法
        // V.transpose(0,1): [num_heads, seq_len, head_size]
        return bmm(
            attentionWeights.unsqueeze(-1).transpose(1, 2),      // [num_heads, 1, seq_len]
            V.transpose(0, 1)                                    // [num_heads, seq_len, head_size]
        ).squeeze(1)                                             // [num_heads, head_size]
         .view(-1);                                             // [num_heads * head_size]
    }

    //public static Tensor GroupAttention(State state)
    //{
    //    // 1. 计算 QKV
    //    state.Q = queryProjection.forward(state.XB);
    //    state.K = keyProjection.forward(state.XB);
    //    state.V = valueProjection.forward(state.XB);

    //    // 2. 应用 RoPE
    //    //ApplyRoPE(state, position);
    //    // 2. 使用 RoPE 模块应用旋转位置编码
    //    rope.ApplyRotary(state.Q, state.K, position);


    //    // 3. 更新缓存
    //    state.KeyCache[layerIndex, position] = state.K;
    //    state.ValueCache[layerIndex, position] = state.V;

    //    // 4. 计算注意力得分
    //    int seqLen = position + 1;

    //    using var Q = state.Q.view(numHeads, headSize, 1);
    //    using var K = state.KeyCache[layerIndex]
    //        .narrow(0, 0, seqLen)
    //        .index_select(1, indices)
    //        .view(seqLen, numHeads, headSize);
    //    using var V = state.ValueCache[layerIndex]
    //        .narrow(0, 0, seqLen)
    //        .index_select(1, indices)
    //        .view(seqLen, numHeads, headSize);

    //    // 5. 计算注意力权重
    //    using var scores = bmm(K.transpose(0, 1), Q)
    //        .squeeze(-1)
    //        .div(sqrtHeadSize);


    //    using var attentionWeights = softmax(scores, dim: 1);

    //    // 6. 计算输出
    //    var attentionOutput = bmm(
    //        attentionWeights.unsqueeze(-1).transpose(1, 2),
    //        V.transpose(0, 1)
    //    ).squeeze(1).view(-1);

    //    // 7. 最终输出投影
    //    return outputProjection.forward(attentionOutput);
    //}

    public static Tensor ScaledDotProductAttention(Tensor query, Tensor key, Tensor value, Tensor indices, float scaling, Tensor mask = null, float dropout_p = 0.0f, bool training = true)
    {
        // [num_heads, head_dim, 1]
        // [seq_len, num_kv_heads, head_dim]
        // [seq_len, num_kv_heads, head_dim]
        // 用于分组注意力的索引
        // 1/sqrt(head_dim)
        var num_heads = query.size(0);
        var seq_len = key.size(0);

        // 1. 准备 key 和 value
        // 使用 index_select 进行分组注意力的映射
        var k = key.index_select(1, indices)          // [seq_len, num_heads, head_dim]
                 .transpose(0, 1);                    // [num_heads, seq_len, head_dim]

        var v = value.index_select(1, indices)        // [seq_len, num_heads, head_dim]
                    .transpose(0, 1);                 // [num_heads, seq_len, head_dim]

        // 2. 计算注意力分数
        var q = query.transpose(1, 2);                // [num_heads, 1, head_dim]
        var scores = torch.bmm(q, k.transpose(1, 2))  // [num_heads, 1, seq_len]
                         .squeeze(1)                   // [num_heads, seq_len]
                         .mul(scaling);               // 应用缩放因子

        // 3. 应用 mask（如果有）
        if (!Equals(mask, null))
        {
            scores = scores.masked_fill(mask == 0, float.NegativeInfinity);
        }

        // 4. 计算注意力权重
        var attention_weights = torch.softmax(scores, dim: 1)     // [num_heads, seq_len]
                                    .unsqueeze(1);                // [num_heads, 1, seq_len]

        // 5. 应用 dropout（如果需要）
        if (dropout_p > 0.0f && training)
        {
            var dropout_mask = torch.rand_like(attention_weights) > dropout_p;
            attention_weights = attention_weights * dropout_mask;
            attention_weights = attention_weights / (1 - dropout_p);
        }

        // 6. 计算输出
        var output = torch.bmm(attention_weights, v)              // [num_heads, 1, head_dim]
                         .squeeze(1)                              // [num_heads, head_dim]
                         .unsqueeze(2);                          // [num_heads, head_dim, 1]

        return output;
    }

    /// <summary>
    /// Flash Attention 实现
    /// </summary>
    /// <param name="query">查询张量 [num_heads, head_size, 1]</param>
    /// <param name="keyCache">键缓存</param>
    /// <param name="valueCache">值缓存</param>
    /// <param name="layerIndex">当前层索引</param>
    /// <param name="position">当前位置</param>
    /// <param name="indices">分组注意力的头部映射索引</param>
    /// <param name="sqrtHeadSize">缩放因子</param>
    /// <param name="blockSize">计算块大小，根据硬件优化</param>
    public static Tensor FlashAttention(
        Tensor query, Tensor keyCache, Tensor valueCache, int layerIndex, int position,
        Tensor indices, float sqrtHeadSize, int blockSize = 256)  // 块大小可调
    {
        int seqLen = position + 1;
        var numHeads = query.size(0);
        var headSize = query.size(1);

        // 准备输出累加器
        var output = torch.zeros(numHeads, headSize);
        var normalizer = torch.zeros(numHeads, 1);

        // 获取并重塑查询
        using var Q = query.squeeze(-1);  // [num_heads, head_size]

        // 计算块数
        int numBlocks = (seqLen + blockSize - 1) / blockSize;

        // 存储最大值用于数值稳定性
        var maxScore = torch.full(new long[] { numHeads }, float.NegativeInfinity);

        // 第一遍：计算最大注意力分数
        for (int block = 0; block < numBlocks; block++)
        {
            int blockStart = block * blockSize;
            int blockEnd = Math.Min(blockStart + blockSize, seqLen);

            // 获取当前块的K
            using var K_block = keyCache[layerIndex]
                .narrow(0, blockStart, blockEnd - blockStart)
                .index_select(1, indices)
                .view(blockEnd - blockStart, numHeads, headSize)
                .transpose(0, 1);  // [num_heads, block_size, head_size]

            // 计算当前块的注意力分数
            using var scores_block = torch.bmm(
                Q.unsqueeze(1),    // [num_heads, 1, head_size]
                K_block.transpose(1, 2)  // [num_heads, head_size, block_size]
            ).squeeze(1).div(sqrtHeadSize);  // [num_heads, block_size]

            // 更新最大值
            maxScore = torch.maximum(maxScore, torch.max(scores_block, dim: 1).values);
        }

        // 第二遍：计算attention输出
        for (int block = 0; block < numBlocks; block++)
        {
            int blockStart = block * blockSize;
            int blockEnd = Math.Min(blockStart + blockSize, seqLen);

            // 获取当前块的K和V
            using var K_block = keyCache[layerIndex]
                .narrow(0, blockStart, blockEnd - blockStart)
                .index_select(1, indices)
                .view(blockEnd - blockStart, numHeads, headSize)
                .transpose(0, 1);

            using var V_block = valueCache[layerIndex]
                .narrow(0, blockStart, blockEnd - blockStart)
                .index_select(1, indices)
                .view(blockEnd - blockStart, numHeads, headSize)
                .transpose(0, 1);

            // 计算当前块的注意力分数
            var scores_block = torch.bmm(
                Q.unsqueeze(1),
                K_block.transpose(1, 2)
            ).squeeze(1).div(sqrtHeadSize);

            // 应用数值稳定性的偏移
            scores_block = (scores_block - maxScore.unsqueeze(1)).exp();

            // 更新normalizer
            normalizer += torch.sum(scores_block, dim: 1, keepdim: true);

            // 计算当前块的输出贡献
            using var output_block = torch.bmm(
                scores_block.unsqueeze(1),  // [num_heads, 1, block_size]
                V_block  // [num_heads, block_size, head_size]
            ).squeeze(1);  // [num_heads, head_size]

            output += output_block;
        }

        // 归一化最终输出
        output = output.div(normalizer);

        // 重塑为期望的输出格式
        return output.view(-1);  // [num_heads * head_size]
    }

    public static Tensor FlashAttention_易读优化(
    Tensor query, Tensor keyCache, Tensor valueCache, int layerIndex, int position,
    float sqrtHeadSize,Tensor indices, int blockSize = 256)
    {
        // 1. 从缓存中获取并重塑键值对
        // narrow(0, 0, seqLen): 只获取到当前位置的历史信息
        // index_select: 实现分组注意力的头部映射
        //这里为什么要使用indices?这是分组注意力,indices中指示了如何取数据,当前是14个前，前7、后7分别共享一份数据

        int seqLen = position + 1;
        var numHeads = query.size(0);
        var headSize = query.size(1);

        // 初始化输出和归一化因子
        var output = torch.zeros(numHeads, headSize);
        var normalizer = torch.zeros(numHeads, 1);

        // 扁平化查询向量
        using var Q = query.squeeze(-1);  // [num_heads, head_size]

        // 计算块数
        int numBlocks = (seqLen + blockSize - 1) / blockSize;

        // 跟踪最大注意力分数
        var maxScore = torch.full(new long[] { numHeads }, float.NegativeInfinity);

        // 第一次遍历:找到最大注意力分数
        for (int block = 0; block < numBlocks; block++)
        {
            int start = block * blockSize;
            int end = Math.Min(start + blockSize, seqLen);
            int blockLen = end - start;

            // 获取当前块的键矩阵
            using var K_block = keyCache[layerIndex][start..end]
                .index_select(1, indices)
                .view(blockLen, numHeads, headSize)
                .transpose(0, 1);  // [num_heads, block_len, head_size]

            // 计算注意力分数
            using var scores = torch.bmm(
                Q.unsqueeze(1),     // [num_heads, 1, head_size]
                K_block.transpose(1, 2)  // [num_heads, head_size, block_len]
            ).squeeze(1).div(sqrtHeadSize);  // [num_heads, block_len]

            // 更新最大值
            maxScore = torch.maximum(maxScore, torch.max(scores, dim: 1).values);
        }

        // 第二次遍历:计算加权和
        for (int block = 0; block < numBlocks; block++)
        {
            int start = block * blockSize;
            int end = Math.Min(start + blockSize, seqLen);
            int blockLen = end - start;

            // 获取当前块的键值矩阵
            using var K_block = keyCache[layerIndex][start..end]
                .index_select(1, indices)
                .view(blockLen, numHeads, headSize)
                .transpose(0, 1);

            using var V_block = valueCache[layerIndex][start..end]
                .index_select(1, indices)
                .view(blockLen, numHeads, headSize)
                .transpose(0, 1);

            // 计算注意力分数并应用数值稳定性的偏移
            var scores = torch.bmm(
                Q.unsqueeze(1),
                K_block.transpose(1, 2)
            ).squeeze(1).div(sqrtHeadSize);

            scores = (scores - maxScore.unsqueeze(1)).exp();

            // 更新归一化因子
            normalizer += torch.sum(scores, dim: 1, keepdim: true);

            // 计算加权值向量
            using var weighted_values = torch.bmm(
                scores.unsqueeze(1),  // [num_heads, 1, block_len]
                V_block               // [num_heads, block_len, head_size]
            ).squeeze(1);            // [num_heads, head_size]

            output += weighted_values;
        }

        // 归一化并重塑输出
        output = output.div(normalizer);
        return output.view(-1);  // [num_heads * head_size]
    }


    public static Tensor FlashAttention_Reshape(
    Tensor query, Tensor keyCache, Tensor valueCache, int layerIndex, int position,
    float sqrtHeadSize, int blockSize = 256)
    {
        int seqLen = position + 1;
        var numHeads = query.size(0);        // 14
        var headSize = query.size(1);        // 64
        var groupSize = numHeads / 2;        // 7

        // 初始化输出和归一化因子
        var output = torch.zeros(numHeads, headSize);
        var normalizer = torch.zeros(numHeads, 1);

        // 扁平化查询向量
        using var Q = query.squeeze(-1);  // [14, 64]

        // 计算块数
        int numBlocks = (seqLen + blockSize - 1) / blockSize;

        // 跟踪最大注意力分数
        var maxScore = torch.full(new long[] { numHeads }, float.NegativeInfinity);

        // 第一次遍历:找到最大注意力分数
        for (int block = 0; block < numBlocks; block++)
        {
            int start = block * blockSize;
            int end = Math.Min(start + blockSize, seqLen);
            int blockLen = end - start;

            // 获取当前块的键矩阵
            using var K_block = keyCache[layerIndex][start..end];  // [blockLen, 128]

            // 将128分成两部分，分别对应前7个头和后7个头
            var K_first_half = K_block.narrow(1, 0, headSize);      // [blockLen, 64] - 前64列
            var K_second_half = K_block.narrow(1, headSize, headSize); // [blockLen, 64] - 后64列

            // 重塑为所需形状
            var K_first_group = K_first_half.unsqueeze(1)           // [blockLen, 1, 64]
                                           .expand(-1, groupSize, -1);  // [blockLen, 7, 64]
            var K_second_group = K_second_half.unsqueeze(1)         // [blockLen, 1, 64]
                                             .expand(-1, groupSize, -1);  // [blockLen, 7, 64]

            // 连接两组并转置
            using var K_combined = torch.cat(new[] { K_first_group, K_second_group }, 1)  // [blockLen, 14, 64]
                                       .transpose(0, 1);  // [14, blockLen, 64]

            // 计算注意力分数
            using var scores = torch.bmm(
                Q.unsqueeze(1),     // [14, 1, 64]
                K_combined.transpose(1, 2)  // [14, 64, blockLen]
            ).squeeze(1).div(sqrtHeadSize);  // [14, blockLen]

            // 更新最大值
            maxScore = torch.maximum(maxScore, torch.max(scores, dim: 1).values);
        }

        // 第二次遍历:计算加权和
        for (int block = 0; block < numBlocks; block++)
        {
            int start = block * blockSize;
            int end = Math.Min(start + blockSize, seqLen);
            int blockLen = end - start;

            // 处理键矩阵
            using var K_block = keyCache[layerIndex][start..end];
            var K_first_half = K_block.narrow(1, 0, headSize);
            var K_second_half = K_block.narrow(1, headSize, headSize);
            var K_first_group = K_first_half.unsqueeze(1).expand(-1, groupSize, -1);
            var K_second_group = K_second_half.unsqueeze(1).expand(-1, groupSize, -1);
            using var K_combined = torch.cat(new[] { K_first_group, K_second_group }, 1).transpose(0, 1);

            // 处理值矩阵
            using var V_block = valueCache[layerIndex][start..end];
            var V_first_half = V_block.narrow(1, 0, headSize);
            var V_second_half = V_block.narrow(1, headSize, headSize);
            var V_first_group = V_first_half.unsqueeze(1).expand(-1, groupSize, -1);
            var V_second_group = V_second_half.unsqueeze(1).expand(-1, groupSize, -1);
            using var V_combined = torch.cat(new[] { V_first_group, V_second_group }, 1).transpose(0, 1);

            // 计算注意力分数并应用数值稳定性的偏移
            var scores = torch.bmm(
                Q.unsqueeze(1),
                K_combined.transpose(1, 2)
            ).squeeze(1).div(sqrtHeadSize);

            scores = (scores - maxScore.unsqueeze(1)).exp();

            // 更新归一化因子
            normalizer += torch.sum(scores, dim: 1, keepdim: true);

            // 计算加权值向量
            using var weighted_values = torch.bmm(
                scores.unsqueeze(1),
                V_combined
            ).squeeze(1);

            output += weighted_values;
        }

        // 归一化并重塑输出
        output = output.div(normalizer);
        return output.view(-1);  // [896] (14 * 64)
    }

    public static Tensor FlashAttention3(
    Tensor query, Tensor keyCache, Tensor valueCache, int layerIndex, int position,
    Tensor indices, float sqrtHeadSize, int blockSize = 256)
    {
        int seqLen = position + 1;
        var numHeads = query.size(0);
        var headSize = query.size(1);

        // 准备Q和缓存
        using var Q = query.squeeze(-1);  // [num_heads, head_size]

        // 一次性获取所有需要的K和V数据
        using var K_full = keyCache[layerIndex][..seqLen]
            .index_select(1, indices)
            .view(seqLen, numHeads, headSize)
            .transpose(0, 1);  // [num_heads, seqLen, head_size]

        using var V_full = valueCache[layerIndex][..seqLen]
            .index_select(1, indices)
            .view(seqLen, numHeads, headSize)
            .transpose(0, 1);  // [num_heads, seqLen, head_size]

        // 计算块数
        int numBlocks = (seqLen + blockSize - 1) / blockSize;

        // 创建块索引
        var blockIndices = Enumerable.Range(0, numBlocks)
            .Select(i => (start: i * blockSize,
                         end: Math.Min((i + 1) * blockSize, seqLen)))
            .ToList();

        // 1. 计算所有块的最大值
        var allScores = new List<Tensor>();
        foreach (var (start, end) in blockIndices)
        {
            using var K_block = K_full.narrow(1, start, end - start);

            var scores_block = torch.bmm(
                Q.unsqueeze(1),    // [num_heads, 1, head_size]
                K_block.transpose(1, 2)  // [num_heads, head_size, block_size]
            ).squeeze(1).div(sqrtHeadSize);  // [num_heads, block_size]

            allScores.Add(scores_block);
        }

        // 计算全局最大值
        var maxScore = torch.stack(allScores, dim: 1)  // [num_heads, num_blocks, block_size]
            .max(dim: -1).values   // [num_heads, num_blocks]
            .max(dim: -1).values;  // [num_heads]

        // 2. 一次性计算所有输出
        var output = torch.zeros(numHeads, headSize);
        var normalizer = torch.zeros(numHeads, 1);

        foreach (var (start, end) in blockIndices)
        {
            using var K_block = K_full.narrow(1, start, end - start);
            using var V_block = V_full.narrow(1, start, end - start);

            // 计算注意力分数
            var scores_block = torch.bmm(
                Q.unsqueeze(1),
                K_block.transpose(1, 2)
            ).squeeze(1).div(sqrtHeadSize);

            // 应用数值稳定性的偏移并计算exp
            scores_block = (scores_block - maxScore.unsqueeze(1)).exp();

            // 更新normalizer
            normalizer += scores_block.sum(dim: 1, keepdim: true);

            // 计算输出贡献
            using var output_block = torch.bmm(
                scores_block.unsqueeze(1),
                V_block
            ).squeeze(1);

            output += output_block;
        }

        // 归一化输出
        output = output.div(normalizer);

        // 重塑为期望的输出格式
        return output.view(-1);
    }

    public static Tensor FlashAttention2(Tensor query, Tensor keyCache, Tensor valueCache, int layerIndex, int position, Tensor indices, float sqrtHeadSize, int blockSize = 256)
    {
        int seqLen = position + 1;
        var numHeads = query.size(0);
        var headSize = query.size(1);

        using var Q = query.squeeze(-1);  // [num_heads, head_size]
        var output = torch.zeros(numHeads, headSize);

        // 按序列长度分块处理
        for (int start = 0; start < seqLen; start += blockSize)
        {
            int currentBlockSize = Math.Min(blockSize, seqLen - start);

            // 只取当前块的 K,V
            using var K_block = keyCache[layerIndex]
                .narrow(0, start, currentBlockSize)  // 只取当前块的序列
                .index_select(1, indices)
                .view(currentBlockSize, numHeads, headSize)
                .transpose(0, 1);  // [num_heads, block_size, head_size]

            using var V_block = valueCache[layerIndex]
                .narrow(0, start, currentBlockSize)
                .index_select(1, indices)
                .view(currentBlockSize, numHeads, headSize)
                .transpose(0, 1);  // [num_heads, block_size, head_size]

            // 计算这一块的注意力分数
            using var scores_block = torch.bmm(
                Q.unsqueeze(1),        // [num_heads, 1, head_size]
                K_block.transpose(1, 2) // [num_heads, head_size, block_size]
            ).squeeze(1)               // [num_heads, block_size]
             .div(sqrtHeadSize);

            using var attn_block = softmax(scores_block, dim: 1);

            // 累积这一块的输出
            output += bmm(
                attn_block.unsqueeze(1),  // [num_heads, 1, block_size]
                V_block                    // [num_heads, block_size, head_size]
            ).squeeze(1);                 // [num_heads, head_size]
        }

        return output.view(-1);  // [num_heads * head_size]
    }

    // [num_heads, head_size, 1]
    // 优化的因果注意力实现
    public static Tensor CausalFlashAttention(Tensor query, Tensor key, Tensor value, int blockSize = 256)
    {
        var batchSize = query.size(0);
        var numHeads = query.size(1);
        var seqLen = query.size(2);
        var headDim = query.size(3);
        var scale = 1.0f / MathF.Sqrt(headDim);

        var output = torch.zeros_like(query);

        // 使用三角形掩码进行因果注意力计算
        for (int start = 0; start < seqLen; start += blockSize)
        {
            var end = Math.Min(start + blockSize, seqLen);
            var blockLen = end - start;

            var q_block = query.narrow(2, start, blockLen);
            var k_block = key.narrow(2, 0, end);
            var v_block = value.narrow(2, 0, end);

            // 创建因果掩码
            var causalMask = torch.triu(
                torch.ones(blockLen, end),
                diagonal: start + 1)
                .eq(0);

            var scores = torch.matmul(q_block, k_block.transpose(-2, -1));
            scores = scores.mul(scale);

            // 应用因果掩码
            scores = scores.masked_fill(causalMask.unsqueeze(0).unsqueeze(0), float.NegativeInfinity);

            var attn = torch.softmax(scores, dim: -1);
            var block_output = torch.matmul(attn, v_block);

            output.narrow(2, start, blockLen).copy_(block_output);
        }

        return output;
    }
    public static Tensor GroupFlashAttention_爱因斯坦(
    Tensor state_KeyCache, Tensor state_ValueCache,
    Tensor state_Q, int position, Configuration config,
    int headSize, int kvDim, int kvMul, float sqrtHeadSize,
    int currentLayer, int token)
    {
        int seqLen = position + 1;
        int headsCount = config.NumberOfHeads;
        int totalHeadSize = headsCount * headSize;

        // 1. 重塑输入
        var Q = state_Q.view(headsCount, headSize);         // [14, 64]
        var K = state_KeyCache[currentLayer][..seqLen];     // [seqLen, 128]
        var V = state_ValueCache[currentLayer][..seqLen];   // [seqLen, 128]

        // 重塑为分组形式
        var Q_grouped = Q.reshape(-1, kvMul, headSize);     // [2, 7, 64]
        var K_grouped = K.reshape(seqLen, -1, headSize);    // [seqLen, 2, 64]
        var V_grouped = V.reshape(seqLen, -1, headSize);    // [seqLen, 2, 64]

        // 2. Flash Attention实现
        int blockSize = 256; // 可调整的块大小
        var O = torch.zeros_like(Q_grouped);    // [2, 7, 64]
        var L = torch.zeros(2, 7, 1);          // 累积和
        var m = torch.ones(2, 7, 1) * float.NegativeInfinity; // 最大值

        // 按块处理序列
        for (int blockStart = 0; blockStart < seqLen; blockStart += blockSize)
        {
            int blockEnd = Math.Min(blockStart + blockSize, seqLen);
            int currentBlockSize = blockEnd - blockStart;

            // 获取当前块的K和V
            var K_block = K_grouped[blockStart..blockEnd];  // [blockSize, 2, 64]
            var V_block = V_grouped[blockStart..blockEnd];  // [blockSize, 2, 64]

            // 使用einsum计算注意力分数
            // bhd,sbhd->bhs
            // b:batch(2), h:heads(7), s:sequence, d:dim(64)
            var scores = torch.einsum("bhd,sbd->bhs", Q_grouped, K_block)
                        / sqrtHeadSize;  // [2, 7, blockSize]

            // 更新最大值
            var m_block = scores.max(dim: -1, keepdim: true).values;
            var m_new = torch.maximum(m, m_block);

            // 计算局部softmax
            var exp_scores = torch.exp(scores - m_new);     // [2, 7, blockSize]

            // 更新累积和
            var L_block = exp_scores.sum(dim: -1, keepdim: true);
            var L_new = torch.exp(m - m_new) * L + L_block;

            // 使用einsum计算加权值
            // bhs,sbd->bhd
            O = (torch.exp(m - m_new) * O +
                 torch.einsum("bhs,sbd->bhd", exp_scores, V_block));

            // 更新状态
            m = m_new;
            L = L_new;
        }

        // 归一化输出
        O = O / L;

        // 重塑回原始维度
        var output = O.reshape(headsCount * headSize);  // [896]

        return output;
    }
    public static Tensor GroupFlashAttention(
    Tensor state_KeyCache, Tensor state_ValueCache,
    Tensor state_Q, int position, Configuration config,
    int headSize, int kvDim, int kvMul, float sqrtHeadSize,
    int currentLayer, int token)
    {
        int seqLen = position + 1;
        int headsCount = config.NumberOfHeads;
        int totalHeadSize = headsCount * headSize;

        // 1. 重塑输入
        var Q = state_Q.view(headsCount, headSize);         // [14, 64]
        var K = state_KeyCache[currentLayer][..seqLen];     // [seqLen, 128]
        var V = state_ValueCache[currentLayer][..seqLen];   // [seqLen, 128]

        // 重塑为分组形式
        var Q_grouped = Q.reshape(-1, kvMul, headSize);     // [2, 7, 64]
        var K_grouped = K.reshape(seqLen, -1, headSize);    // [seqLen, 2, 64]
        var V_grouped = V.reshape(seqLen, -1, headSize);    // [seqLen, 2, 64]

        // 2. Flash Attention实现
        int blockSize = 2048; // 可调整的块大小
        var O = torch.zeros_like(Q_grouped);    // [2, 7, 64]
        var L = torch.zeros(2, 7, 1);          // 累积和
        var m = torch.ones(2, 7, 1) * float.NegativeInfinity; // 最大值

        // 按块处理序列
        for (int blockStart = 0; blockStart < seqLen; blockStart += blockSize)
        {
            int blockEnd = Math.Min(blockStart + blockSize, seqLen);
            int currentBlockSize = blockEnd - blockStart;

            // 获取当前块的K和V
            var K_block = K_grouped[blockStart..blockEnd];  // [blockSize, 2, 64]
            var V_block = V_grouped[blockStart..blockEnd];  // [blockSize, 2, 64]

            // 计算当前块的注意力分数
            var K_block_t = K_block.permute(1, 0, 2);      // [2, blockSize, 64]
            var scores = torch.matmul(Q_grouped, K_block_t.transpose(-2, -1))
                        / sqrtHeadSize;  // [2, 7, blockSize]

            // 更新最大值
            var m_block = scores.max(dim: -1, keepdim: true).values;  // 只取values
            var m_new = torch.maximum(m, m_block);

            // 计算局部softmax
            var exp_scores = torch.exp(scores - m_new);     // [2, 7, blockSize]

            // 更新累积和
            var L_block = exp_scores.sum(dim: -1, keepdim: true);
            var L_new = torch.exp(m - m_new) * L + L_block;

            // 更新输出
            O = (torch.exp(m - m_new) * O +
                 torch.matmul(exp_scores, V_block.permute(1, 0, 2)));

            // 更新状态
            m = m_new;
            L = L_new;
        }

        // 归一化输出
        O = O / L;

        // 重塑回原始维度
        var output = O.reshape(headsCount * headSize);  // [896]

        return output;
    }


    public static Tensor GroupAttention2(Tensor state_KeyCache, Tensor state_ValueCache,
    Tensor state_Q, int position, Configuration config, int headSize, int kvDim,
    int kvMul, float sqrtHeadSize, int currentLayer, int token)
    {

        // 从缓存中获取并重塑键值对
        // narrow(0, 0, seqLen): 只获取到当前位置的历史信息
        // index_select: 实现分组注意力的头部映射
        //这里为什么要使用indices?这是分组注意力,indices中指示了如何取数据,当前是14个前，前7、后7分别共享一份数据

        int seqLen = position + 1;
        int headsCount = config.NumberOfHeads;
        int totalHeadSize = headsCount * headSize;

        // 1. 重塑输入
        var Q = state_Q.view(headsCount, headSize);         // [14, 64]
        var skc = state_KeyCache[currentLayer];             // [seqLen, 128]
        var svc = state_ValueCache[currentLayer];           // [seqLen, 128]

        // 2. 计算注意力分数 - 无循环版本
        // 重塑Q和K以进行批量计算
        var Q_reshaped = Q.reshape(-1, kvMul, headSize);    // [2, 7, 64]
        var K_reshaped = skc[..seqLen].reshape(seqLen, -1, headSize);  // [seqLen, 2, 64]

        // 调整维度以进行批量矩阵乘法
        Q_reshaped = Q_reshaped.unsqueeze(2);              // [2, 7, 1, 64]
        K_reshaped = K_reshaped.permute(1, 0, 2);          // [2, seqLen, 64]
        K_reshaped = K_reshaped.unsqueeze(1);              // [2, 1, seqLen, 64]

        // 计算注意力分数
        var scores = torch.matmul(Q_reshaped, K_reshaped.transpose(-2, -1)) / sqrtHeadSize;
        scores = scores.reshape(headsCount, seqLen);        // [14, seqLen]

        // 3. 应用softmax
        var attentionWeights = torch.softmax(scores, dim: 1);  // [14, seqLen]

        // 4. 计算输出 - 无循环版本
        // 重塑Value和权重
        var V_reshaped = svc[..seqLen].reshape(seqLen, -1, headSize);   // [seqLen, 2, 64]
        V_reshaped = V_reshaped.permute(1, 0, 2);            // [2, seqLen, 64]

        // 重塑注意力权重
        var weights_reshaped = attentionWeights.reshape(-1, kvMul, seqLen);  // [2, 7, seqLen]

        // 批量计算加权和
        // weights_reshaped: [2, 7, seqLen]
        // V_reshaped: [2, seqLen, 64]
        var output_reshaped = torch.matmul(weights_reshaped, V_reshaped);  // [2, 7, 64]

        // 重塑回原始维度
        var output = output_reshaped.reshape(headsCount * headSize);  // [896]

        return output;
    }

    public static Tensor GroupAttentionOld(Tensor state_KeyCache,Tensor state_ValueCache,Tensor state_Q, int position, Configuration config, int headSize, int kvDim, int kvMul, float sqrtHeadSize, int currentLayer,int token)
    {
        int seqLen = position + 1;
        int headsCount = config.NumberOfHeads;
        int totalHeadSize = headsCount * headSize;

        // 将state.Q从[896]重塑为[14, 64]格式，14个头，每个头64个float数据
        var Q = state_Q.view(headsCount, headSize);

        // 计算所有头的注意力分数
        var scores = torch.empty(headsCount, seqLen);
        var skc = state_KeyCache[currentLayer];

        for (int headIndex = 0; headIndex < headsCount; headIndex++)
        {
            // 获取当前head的query向量
            var currentQuery = Q[headIndex];  // [64]

            for (int tokenPosition = 0; tokenPosition < seqLen; tokenPosition++)
            {
                // 计算在KeyCache中的组索引
                int groupIndex = headIndex / kvMul;  // 将14个头映射到2组,kvMul是指 第几个头共享使用一组数据，当前为2.结就是前7后7分别共享一组数据.
                // 从KeyCache [24, 8192, 128]中获取对应位置和组的key
                // 最后一个参数：取到的是 0..63或64..128
                var beginIndex = groupIndex * headSize;
                var endIndex = beginIndex + headSize;
                var currentKey = skc[tokenPosition, beginIndex..endIndex];
                // 计算注意力分数: 
                float score = currentQuery.dot(currentKey).item<float>() / sqrtHeadSize;
                //14X8192(最大),每个头、每个位置的分数
                scores[headIndex, tokenPosition] = score;
                //Debug.WriteLine($"{currentLayer},{tokenPosition},{headIndex},{score}");
                if(currentLayer == 0 && tokenPosition ==0 && headIndex ==0)
                    Debug.WriteLine($"{currentLayer},{tokenPosition},{headIndex},{ MultiHeadAttention.Tokenizer.Decode( new[] { token } ) },{score}");
            }
        }

        // 应用 softmax,0为按列，1为按行执行softmax 在注意力机制中，通常使用 dim: 1，因为我们希望每个head的注意力权重总和为1。
        var attentionWeights = torch.softmax(scores, dim: 1);

        // 计算加权和
        var output = torch.zeros(totalHeadSize);
        var svc = state_ValueCache[currentLayer];
        for (int headIndex = 0; headIndex < headsCount; headIndex++)
        {
            int outputOffset = headIndex * headSize;
            int groupIndex = headIndex / kvMul;
            
            var beginIndex = groupIndex * headSize;
            var endIndex = beginIndex + headSize;

            for (int tokenPosition = 0; tokenPosition < seqLen; tokenPosition++)
            {
                float weight = attentionWeights[headIndex, tokenPosition].item<float>();

                // 从ValueCache获取对应的值向量
                var value = svc[ tokenPosition, beginIndex..endIndex ];
                // 累加加权值到输出
                output[outputOffset..(outputOffset + headSize)].add_(value.mul(weight));

            }
        }

        return output;
    }

    // 1. 分组映射
    //kvMul = 7  // 表示每7个头共享一组key/value
    // 14个头分成2组: 0-6号头用第0组KV，7-13号头用第1组KV
    // 2. 对每个头计算注意力分数
    //for (head = 0 to 13) {
    //    query = queryReshaped[head]    // [64]维
    //    groupIndex = head / 7          // 0或1，决定用哪组KV

    // 与历史序列中每个位置的key计算分数
    //    for (t = 0 to position) {
    //        key = KeyCache[currentLayer, t, groupIndex * 64:(groupIndex + 1) * 64]
    //        score = dot(query, key) / sqrt(64)
    //    }
    //}
    // 得到scores: [14, seqLen]  // 每个头对每个位置的注意力分数
}