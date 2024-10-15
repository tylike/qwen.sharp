public class Metadata : Dictionary<string, object>
{
    //qwen2.attention.head_count 28
    public int AttentionHeadCount => TryGetValue<int>(["qwen2.attention.head_count", "llama.attention.head_count"]);
    //qwen2.attention.head_count_kv 4
    public int AttentionHeadCountKV => TryGetValue<int>(["qwen2.attention.head_count_kv", "llama.attention.head_count_kv"]);
    //qwen2.attention.layer_norm_rms_epsilon 1e-06
    public float AttentionLayerNormRMSEpsilon => TryGetValue<float>(["qwen2.attention.layer_norm_rms_epsilon", "llama.attention.layer_norm_rms_epsilon"]);
    //qwen2.block_count 28
    public int BlockCount => TryGetValue<int>(["qwen2.block_count", "llama.block_count"]);
    //qwen2.context_length 32768
    public int ContextLength => TryGetValue<int>(["llama.context_length", "qwen2.context_length"]);
    //qwen2.embedding_length 3584
    public int EmbeddingLength => TryGetValue<int>(["qwen2.embedding_length", "llama.embedding_length"]);
    //qwen2.feed_forward_length 18944
    public int FeedForwardLength => TryGetValue<int>(["qwen2.feed_forward_length", "llama.feed_forward_length"]);
    //qwen2.rope.freq_base 1e+06
    public float RopeFreqBase => TryGetValue<float>(["qwen2.rope.freq_base", "llama.rope.freq_base"]);

    T TryGetValue<T>(string[] names)
    {
        foreach (string name in names)
        {
            if (TryGetValue(name, out var value))
            {
                var tv = (T?)Convert.ChangeType(value, typeof(T?));
                if (tv != null)
                {
                    return tv;
                }
                throw new Exception($"类型不对:{name}:{value}");
            }
        }
        throw new Exception($"没找到{string.Join("或", names)}");
    }

}
