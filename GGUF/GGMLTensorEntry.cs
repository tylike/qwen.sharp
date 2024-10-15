using System;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;

public class GGMLTensorEntry
{
    public string Name { get; }
    public GGMLType Type { get; }
    public int[] Dimensions { get; }
    private ReadOnlyMemory<byte> Data { get; }
    public GGUFTensorInfo Info { get; set; }
    public int ElementCount { get; }

    public GGMLTensorEntry(string name, GGMLType type, int[] dimensions, byte[] data)
    {
        Name = name;
        Type = type;
        Dimensions = dimensions;
        Data = data;
        ElementCount = CalculateElementCount(dimensions);
    }

    private static int CalculateElementCount(ReadOnlySpan<int> dimensions)
    {
        if (dimensions.IsEmpty) return 0;

        int count = 1;
        foreach (int dim in dimensions)
        {
            if (dim <= 0)
                throw new ArgumentException($"Invalid dimension: {dim}. All dimensions must be positive.");

            checked { count *= dim; }
        }
        return count;
    }

    public int GetSize() => ElementCount;

    public float[] GetFloats()
    {
        try
        {
            return Type switch
            {
                GGMLType.F32 => GetFromF32Tensor(),
                GGMLType.Q8_0 => GetFromInt8(),
                _ => throw new NotSupportedException($"Quantization format {Type} is not supported.")
            };
        }
        finally
        {
            Console.WriteLine($"加载完成: {Name}");
        }
    }

    private float[] GetFromF32Tensor()
    {
        if (Data.Length < ElementCount * sizeof(float))
            throw new ArgumentException("Buffer size is too small for the specified tensor size.");

        return MemoryMarshal.Cast<byte, float>(Data.Span).ToArray();
    }

    private float[] GetFromInt8()
    {
        var floats = new float[ElementCount];
        int blockSize = Type.GetBlockSize();
        int typeSize = Type.GetTypeSize();

        Parallel.For(0, (ElementCount + blockSize - 1) / blockSize, blockIndex =>
        {
            int start = blockIndex * blockSize;
            int end = Math.Min(start + blockSize, ElementCount);
            int blockOffset = blockIndex * typeSize;

            for (int i = start; i < end; i++)
            {
                int withinBlockIndex = i - start;
                floats[i] = DeQuantize(Data.Span.Slice(blockOffset), withinBlockIndex);
            }
        });

        return floats;
    }

    private static float DeQuantize(ReadOnlySpan<byte> block, int withinBlockIndex)
    {
        sbyte quant = (sbyte)block[2 + withinBlockIndex];
        ushort scaleHalf = BitConverter.ToUInt16(block);
        var scale = (float)BitConverter.UInt16BitsToHalf(scaleHalf);
        return quant * scale;
    }
}