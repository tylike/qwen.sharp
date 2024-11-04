using System.Diagnostics;
using TorchSharp;
using static TorchSharp.torch;

public static class AttentionVisualizer
{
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
