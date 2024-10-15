using static TorchSharp.torch.utils;
using System.Runtime.InteropServices;
using System.Diagnostics;

public class GGMLTensorEntry
{
    public static int NumberOfElements(params int[] dimensions)
    {
        System.Diagnostics.Debug.Assert(dimensions.All(i => i > 0));
        return dimensions.Aggregate((a, b) => checked(a * b));
    }

    public string Name { get; }
    public GGMLType Type { get; }
    public int[] Dimensions { get; }
    byte[] Data { get; }
    public GGUFTensorInfo Info { get; set; }
    public int GetSize()
    {
        int size = 1;
        foreach (int dim in Dimensions)
        {
            if (dim == 0)
            {
                // 如果任何一个维度是 0，张量的大小就是 0
                throw new Exception("有0就错了!");
                return 0;
            }
            size *= dim;
        }
        return size;
    }
    public int ElementCount;
    public GGMLTensorEntry(string name, GGMLType type, int[] dimensions, byte[] data)
    {
        
        Name = name;
        Type = type;
        Dimensions = dimensions;
        ElementCount = NumberOfElements(Dimensions);
        Data = data;
    }
    public float[] GetFloats()
    {
        try
        {
            switch (this.Type)
            {
                case GGMLType.F32: return GetFromF32Tensor();
                case GGMLType.Q8_0: return GetFromInt8();
                default: throw new NotSupportedException($"Quantization format {this.Type} is not supported.");
            }
        }
        finally
        {
            Console.WriteLine("加载完成:" + Name);
        }
    }
    private static byte[] ConvertToLittleEndian(byte[] buffer)
    {
        if (BitConverter.IsLittleEndian)
        {
            return buffer;
        }
        else
        {
            byte[] littleEndianBuffer = new byte[buffer.Length];
            Buffer.BlockCopy(buffer, 0, littleEndianBuffer, 0, buffer.Length);
            Array.Reverse(littleEndianBuffer);
            return littleEndianBuffer;
        }
    }

    private float[] GetFromF32Tensor()
    {
        var data = this.Data;// ConvertToLittleEndian(this.Data);
        if (data.Length < this.ElementCount * sizeof(float))
            throw new ArgumentException("Buffer size is too small for the specified tensor size.");
        return MemoryMarshal.Cast<byte, float>(data).ToArray();
    }

    private float[] GetFromInt8() 
    {
        //Parallel.For()
        var floats = new float[ElementCount];
        for (int i = 0; i < ElementCount; i++)
        {
            floats[i] = DeQuantize(i);
        }
        return floats;
    }


    static int blockSize = GGMLType.Q8_0.GetBlockSize();
    static int typeSize = GGMLType.Q8_0.GetTypeSize();
    public float DeQuantize(int index)
    {
        // 计算块的索引和块内索引
        int blockIndex = index / blockSize;
        int withinBlockIndex = index % blockSize;
        int blockOffset = blockIndex * typeSize;

        // 直接访问 Span，避免切片操作
        Span<byte> span = Data;

        // 提取量化值和缩放值
        //byte quant = span[blockOffset + 2 + withinBlockIndex]; // 2 bytes for float16 scale
        sbyte quant = (sbyte)(span[blockOffset + 2 + withinBlockIndex]);

        // 直接读取半精度浮点数 (ushort) 并转换为 float
        ushort scaleHalf = (ushort)(span[blockOffset] | (span[blockOffset + 1] << 8));
        //float scale = HalfToFloat(scaleHalf);

        // 使用 .NET 5+ 的 System.Half 进行高效的半精度浮点数转换

        float scale = (float)BitConverter.UInt16BitsToHalf(scaleHalf);  // System.Half.ToHalf

        // 返回量化值乘以缩放值
        return quant * scale;
    }


}
