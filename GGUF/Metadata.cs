public class Metadata : Dictionary<string, object>
{
    //Metadata
    //general.architecture llama
    //general.file_type Q4_0
    //llama.attention.head_count 32
    //llama.attention.head_count_kv 8
    //llama.attention.layer_norm_rms_epsilon 1e-05
    //llama.block_count 32
    //llama.context_length 131072
    //llama.embedding_length 4096
    //llama.feed_forward_length 14336
    //llama.rope.dimension_count 128
    //llama.rope.freq_base 500000
    //llama.vocab_size 128256
    //tokenizer.ggml.bos_token_id 128000
    //tokenizer.ggml.eos_token_id 128009
    //tokenizer.ggml.merges [Ġ Ġ Ġ ĠĠĠ ĠĠ ĠĠ ĠĠĠ Ġ i n...]
    //tokenizer.ggml.model gpt2
    //tokenizer.ggml.pre llama-bpe
    //tokenizer.ggml.token_type [1 1 1 1 1...]
    //tokenizer.ggml.tokens [!" # $ % ...]
    //Tensors
    //Name token_embd.weight
    //Type Q4_0
    //Shape [4096 128256]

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
