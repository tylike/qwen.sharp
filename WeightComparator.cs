using System.Security.Cryptography;

public class WeightComparator
{
    public static void CompareWeights(Weights weights, string outputFilePath)
    {
        using (StreamWriter writer = new StreamWriter(outputFilePath))
        {
            writer.WriteLine("Weight Comparison Results:");
            //CompareTensor("TokenEmbeddingTable", weights.TokenEmbeddingTable, writer);

            //CompareTensorArray("AttentionRMSWeights", weights.RmsAttWeight, writer);
            //CompareTensorArray("Wq", weights.Wq, writer);
            //CompareTensorArray("Wk", weights.Wk, writer);
            //CompareTensorArray("Wv", weights.Wv, writer);
            //CompareTensorArray("Wo", weights.Wo, writer);

            //CompareTensorArray("FeedForwardRMSWeights", weights.RmsFfnWeight, writer);

            //CompareTensorArray("W1", weights.W1, writer);
            //CompareTensorArray("W2", weights.W2, writer);
            //CompareTensorArray("W3", weights.W3, writer);




            //CompareTensor("FinalRMSWeight", weights.RmsFinalWeight, writer);
            //CompareTensor("RopeFreqsReal", weights.FreqCisReal, writer);
            //CompareTensor("RopeFreqsImag", weights.FreqCisImag, writer);

            //CompareTensor("OutputMatmul", weights.Wcls, writer);
        }

        Console.WriteLine($"Comparison results have been written to: {outputFilePath}");
    }

    private static void CompareFloatBufferArray(string name, FloatBuffer[] buffers, StreamWriter writer)
    {
        if (buffers == null || buffers.Length == 0)
        {
            writer.WriteLine($"{name}: Null or empty buffer array");
            return;
        }

        for (int i = 0; i < buffers.Length; i++)
        {
            CompareFloatBuffer($"{name}[{i}]", buffers[i], writer);
        }
    }

    private static void CompareTensorArray(string name, FloatTensor[] tensors, StreamWriter writer)
    {
        if (tensors == null || tensors.Length == 0)
        {
            writer.WriteLine($"{name}: Null or empty tensor array");
            return;
        }

        for (int i = 0; i < tensors.Length; i++)
        {
            CompareTensor($"{name}[{i}]", tensors[i], writer);
        }
    }

    private static void CompareFloatBuffer(string name, FloatBuffer buffer, StreamWriter writer)
    {
        if (buffer == null)
        {
            writer.WriteLine($"{name}: Null buffer");
            return;
        }

        writer.WriteLine($"{name}:");
        writer.WriteLine($"  First value: {buffer.Get(0)}");
        writer.WriteLine($"  Mean: {CalculateMean(buffer)}");
        writer.WriteLine($"  Std Dev: {CalculateStdDev(buffer)}");
        writer.WriteLine($"  Checksum: {CalculateChecksum(buffer)}");
        writer.WriteLine();
    }

    private static void CompareTensor(string name, FloatTensor tensor, StreamWriter writer)
    {
        if (tensor == null)
        {
            writer.WriteLine($"{name}: Null tensor");
            return;
        }

        writer.WriteLine($"{name}:");
        writer.WriteLine($"  Size: {tensor.Size}");
        writer.WriteLine($"  First value: {tensor.GetFloat(0)}");
        writer.WriteLine($"  Last value: {tensor.GetFloat(tensor.Size - 1)}");
        writer.WriteLine($"  Mean: {CalculateMean(tensor)}");
        writer.WriteLine($"  Std Dev: {CalculateStdDev(tensor)}");
        writer.WriteLine($"  Checksum: {CalculateChecksum(tensor)}");
        writer.WriteLine();
    }

    private static float CalculateMean(FloatBuffer buffer)
    {
        float sum = 0;
        int size = GetBufferSize(buffer);
        for (int i = 0; i < size; i++)
        {
            sum += buffer.Get(i);
        }
        return sum / size;
    }

    private static float CalculateMean(FloatTensor tensor)
    {
        float sum = 0;
        for (int i = 0; i < tensor.Size; i++)
        {
            sum += tensor.GetFloat(i);
        }
        return sum / tensor.Size;
    }

    private static float CalculateStdDev(FloatBuffer buffer)
    {
        float mean = CalculateMean(buffer);
        float sumOfSquaresOfDifferences = 0;
        int size = GetBufferSize(buffer);
        for (int i = 0; i < size; i++)
        {
            float diff = buffer.Get(i) - mean;
            sumOfSquaresOfDifferences += diff * diff;
        }
        return (float)Math.Sqrt(sumOfSquaresOfDifferences / size);
    }

    private static float CalculateStdDev(FloatTensor tensor)
    {
        float mean = CalculateMean(tensor);
        float sumOfSquaresOfDifferences = 0;
        for (int i = 0; i < tensor.Size; i++)
        {
            float diff = tensor.Values[i] - mean;
            sumOfSquaresOfDifferences += diff * diff;
        }
        return (float)Math.Sqrt(sumOfSquaresOfDifferences / tensor.Size);
    }

    private static string CalculateChecksum(FloatBuffer buffer)
    {
        using (var md5 = MD5.Create())
        {
            int size = GetBufferSize(buffer);
            byte[] inputBytes = new byte[size * sizeof(float)];
            for (int i = 0; i < size; i++)
            {
                byte[] floatBytes = BitConverter.GetBytes(buffer.Get(i));
                Buffer.BlockCopy(floatBytes, 0, inputBytes, i * sizeof(float), sizeof(float));
            }
            byte[] hashBytes = md5.ComputeHash(inputBytes);
            return BitConverter.ToString(hashBytes).Replace("-", "").ToLowerInvariant();
        }
    }

    private static string CalculateChecksum(FloatTensor tensor)
    {
        using (var md5 = MD5.Create())
        {
            byte[] inputBytes = new byte[tensor.Size * sizeof(float)];
            for (int i = 0; i < tensor.Size; i++)
            {
                byte[] floatBytes = BitConverter.GetBytes(tensor.GetFloat(i));
                Buffer.BlockCopy(floatBytes, 0, inputBytes, i * sizeof(float), sizeof(float));
            }
            byte[] hashBytes = md5.ComputeHash(inputBytes);
            return BitConverter.ToString(hashBytes).Replace("-", "").ToLowerInvariant();
        }
    }

    private static int GetBufferSize(FloatBuffer buffer)
    {
        // 由于FloatBuffer没有提供Size方法，我们需要一种方法来获取其大小
        // 这里假设有一个方法可以获取大小，实际实现可能需要根据FloatBuffer的具体实现来调整
        // 例如，可能需要在FloatBuffer类中添加一个Size属性或方法
        return buffer.Size;
        throw new NotImplementedException("需要实现获取FloatBuffer大小的方法");
    }
}