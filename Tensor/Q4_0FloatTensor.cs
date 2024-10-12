using System.Buffers.Binary;
using System.Numerics;

public sealed class Q4_0FloatTensor : FloatTensor
{
    private readonly int _size;
    private readonly Memory<byte> _memorySegment;
    //public override float[] Values => throw new NotImplementedException();

    public Q4_0FloatTensor(int size, Memory<byte> memorySegment, GGMLTensorEntry entry) : base(entry)
    {
        _size = size;
        _memorySegment = memorySegment;
    }
    //public override float[] GetFloats(int offset, int length)
    //{
    //    throw new NotImplementedException();
    //}

    //public override Span<float> GetFloatSpan(int offset, int length)
    //{
    //    throw new NotImplementedException();
    //}
    //public override int Size => _size;

    public override void SetFloat(int index, float value)
    {
        throw new NotSupportedException("setFloat is not supported for Q4_0FloatTensor.");
    }

    public override GGMLType Type => GGMLType.Q4_0;

    public override float GetFloat(int index)
    {
        // Check index bounds
        if (index < 0 || index >= _size)
        {
            throw new ArgumentOutOfRangeException(nameof(index), $"Index must be between 0 and {_size - 1}");
        }

        int blockIndex = index / GGMLType.Q4_0.GetBlockSize();
        int blockOffset = blockIndex * GGMLType.Q4_0.GetTypeSize();
        ushort scaleHalf = BinaryPrimitives.ReadUInt16LittleEndian(_memorySegment.Span.Slice(blockOffset, 2)); // 2 bytes for float16 scale
        float scale = HalfToFloat(scaleHalf);

        int modIndex = index % GGMLType.Q4_0.GetBlockSize();
        byte quant;

        if (modIndex < GGMLType.Q4_0.GetBlockSize() / 2)
        {
            // Lower 4 bits
            quant = (byte)(_memorySegment.Span[blockOffset + 2 + modIndex] & 0x0F);
        }
        else
        {
            // Upper 4 bits
            quant = (byte)((_memorySegment.Span[blockOffset + 2 + modIndex - GGMLType.Q4_0.GetBlockSize() / 2] >> 4) & 0x0F);
        }

        // Convert the quantized value back to float
        quant -= 8;
        return quant * scale;
    }

    public static float HalfToFloat(ushort half)
    {
        // Convert 16-bit float (half) to 32-bit float
        int sign = (half >> 15) & 0x00000001;
        int exponent = (half >> 10) & 0x0000001F;
        int mantissa = half & 0x000003FF;

        if (exponent == 0)
        {
            if (mantissa == 0)
            {
                return BitConverter.Int32BitsToSingle(sign << 31);
            }
            else
            {
                // Subnormal number
                while ((mantissa & 0x00000400) == 0)
                {
                    mantissa <<= 1;
                    exponent -= 1;
                }
                exponent += 1;
                mantissa &= ~0x00000400;
            }
        }
        else if (exponent == 31)
        {
            if (mantissa == 0)
            {
                return BitConverter.Int32BitsToSingle((sign << 31) | 0x7F800000);
            }
            else
            {
                return BitConverter.Int32BitsToSingle((sign << 31) | 0x7F800000 | (mantissa << 13));
            }
        }

        exponent = exponent + (127 - 15);
        mantissa = mantissa << 13;

        return BitConverter.Int32BitsToSingle((sign << 31) | (exponent << 23) | mantissa);
    }

    //public override float Dot(int thisOffset, FloatTensor that, int thatOffset, int size)
    //{
    //    return VectorDot(this, thisOffset, that, thatOffset, size);
    //    //if (FloatTensor.UseVectorAPI)
    //    //{

    //    //}
    //    //else
    //    //{
    //    //    return FloatTensor.ScalarDot(this, thisOffset, that, thatOffset, size);
    //    //}
    //}

    //private static float VectorDot(Q4_0FloatTensor thiz, int thisOffset, FloatTensor that, int thatOffset, int size)
    //{
    //    float result = 0f;
    //    int j = 0;

    //    // Align thisOffset + j to type().GetBlockSize().
    //    ValidateBlockSize(GGMLType.Q4_0.GetBlockSize());
    //    int alignmentBound = AlignOffset(thisOffset, size, GGMLType.Q4_0.GetBlockSize());
    //    if (alignmentBound > 0)
    //    {
    //        result += FloatTensor.ScalarDot(thiz, thisOffset, that, thatOffset, alignmentBound);
    //        j += alignmentBound;
    //    }

    //    Vector<float> val = Vector<float>.Zero;
    //    int blockOffset = CalculateBlockOffset(thisOffset, j, GGMLType.Q4_0.GetBlockSize(), GGMLType.Q4_0.GetTypeSize());
    //    int upperBound = CalculateUpperBound(size, GGMLType.Q4_0.GetBlockSize());

    //    for (; j < upperBound; j += GGMLType.Q4_0.GetBlockSize(), blockOffset += GGMLType.Q4_0.GetTypeSize())
    //    {
    //        Vector<float> scaledVector = GetScaledVector(thiz, blockOffset);
    //        val += scaledVector;
    //    }

    //    result += Vector.Sum(val);

    //    // Handle the remaining elements
    //    if (j < size)
    //    {
    //        result += FloatTensor.ScalarDot(thiz, thisOffset + j, that, thatOffset + j, size - j);
    //    }

    //    return result;
    //}

    private static void ValidateBlockSize(int blockSize)
    {
        if ((blockSize & (blockSize - 1)) != 0)
        {
            throw new InvalidOperationException("BlockSize must be a power of 2.");
        }
    }

    private static int AlignOffset(int thisOffset, int size, int blockSize)
    {
        return Math.Min(size, -thisOffset & (blockSize - 1));
    }

    private static int CalculateBlockOffset(int thisOffset, int j, int blockSize, int typeSize)
    {
        return (thisOffset + j) / blockSize * typeSize;
    }

    private static int CalculateUpperBound(int size, int blockSize)
    {
        return size / blockSize * blockSize;
    }

    private static Vector<float> GetScaledVector(Q4_0FloatTensor thiz, int blockOffset)
    {
        ushort halfScale = BinaryPrimitives.ReadUInt16LittleEndian(thiz._memorySegment.Span.Slice(blockOffset, 2));
        float wScaleValue = HalfToFloat(halfScale);
        Vector<float> wScale = new Vector<float>(wScaleValue);

        Span<byte> wBytesSpan = thiz._memorySegment.Span.Slice(blockOffset + 2, 16);
        return ConvertBytesToFloatVector(wBytesSpan) * wScale;
    }

    private static Vector<float> ConvertBytesToFloatVector(Span<byte> byteSpan)
    {
        Vector<float> floatVector = Vector<float>.Zero;
        for (int i = 0; i < Vector<byte>.Count / 2; i++)
        {
            byte quant = (byte)((byteSpan[i] & 0x0F) - 8);
            floatVector = floatVector.WithElement(i, quant);
        }
        return floatVector;
    }
}

//public sealed class Q4_K_MFloatTensor : FloatTensor
//{
//    private readonly int _size;
//    private readonly Memory<byte> _memorySegment;

//    public Q4_K_MFloatTensor(int size, Memory<byte> memorySegment) : base(size)
//    {
//        _size = size;
//        _memorySegment = memorySegment;
//    }

//    public override int Size => _size;

//    public override void SetFloat(int index, float value)
//    {
//        throw new NotSupportedException("setFloat is not supported for Q4_K_MFloatTensor.");
//    }

//    public override GGMLType Type => GGMLType.Q4_K_M;

//    public override float GetFloat(int index)
//    {
//        if (index < 0 || index >= _size)
//        {
//            throw new ArgumentOutOfRangeException(nameof(index), $"Index must be between 0 and {_size - 1}");
//        }

//        int blockIndex = index / GGMLType.Q4_K_M.GetBlockSize();
//        int blockOffset = blockIndex * GGMLType.Q4_K_M.GetTypeSize();

//        // **New:** Multiple scales and offsets for different sub-blocks
//        // Assuming each block has 'K' sub-blocks and each sub-block has its own scale.
//        int subBlockIndex = (index % GGMLType.Q4_K_M.GetBlockSize()) / GGMLType.Q4_K_M.GetSubBlockSize();

//        // Each sub-block has its own scale (stored as float16)
//        // Assuming scale is stored as the first part of the block
//        ushort scaleHalf = BinaryPrimitives.ReadUInt16LittleEndian(_memorySegment.Span.Slice(blockOffset + subBlockIndex * 2, 2));
//        float scale = HalfToFloat(scaleHalf);

//        // Get the quantized value (4 bits per weight)
//        int modIndex = index % GGMLType.Q4_K_M.GetBlockSize();
//        byte quant;

//        if (modIndex < GGMLType.Q4_K_M.GetBlockSize() / 2)
//        {
//            // Lower 4 bits
//            quant = (byte)(_memorySegment.Span[blockOffset + 2 * GGMLType.Q4_K_M.GetNumSubBlocks() + modIndex] & 0x0F);
//        }
//        else
//        {
//            // Upper 4 bits
//            quant = (byte)((_memorySegment.Span[blockOffset + 2 * GGMLType.Q4_K_M.GetNumSubBlocks() + modIndex - GGMLType.Q4_K_M.GetBlockSize() / 2] >> 4) & 0x0F);
//        }

//        // Convert the quantized value back to float
//        quant -= 8; // Adjust the range to [-8, 7]
//        return quant * scale;
//    }

//    public static float HalfToFloat(ushort half)
//    {
//        // Convert 16-bit float (half) to 32-bit float
//        int sign = (half >> 15) & 0x00000001;
//        int exponent = (half >> 10) & 0x0000001F;
//        int mantissa = half & 0x000003FF;

//        if (exponent == 0)
//        {
//            if (mantissa == 0)
//            {
//                return BitConverter.Int32BitsToSingle(sign << 31);
//            }
//            else
//            {
//                while ((mantissa & 0x00000400) == 0)
//                {
//                    mantissa <<= 1;
//                    exponent -= 1;
//                }
//                exponent += 1;
//                mantissa &= ~0x00000400;
//            }
//        }
//        else if (exponent == 31)
//        {
//            if (mantissa == 0)
//            {
//                return BitConverter.Int32BitsToSingle((sign << 31) | 0x7F800000);
//            }
//            else
//            {
//                return BitConverter.Int32BitsToSingle((sign << 31) | 0x7F800000 | (mantissa << 13));
//            }
//        }

//        exponent = exponent + (127 - 15);
//        mantissa = mantissa << 13;

//        return BitConverter.Int32BitsToSingle((sign << 31) | (exponent << 23) | mantissa);
//    }

//    public override float Dot(int thisOffset, FloatTensor that, int thatOffset, int size)
//    {
//        if (FloatTensor.UseVectorAPI)
//        {
//            return VectorDot(this, thisOffset, that, thatOffset, size);
//        }
//        else
//        {
//            return FloatTensor.ScalarDot(this, thisOffset, that, thatOffset, size);
//        }
//    }

//    private static float VectorDot(Q4_K_MFloatTensor thiz, int thisOffset, FloatTensor that, int thatOffset, int size)
//    {
//        float result = 0f;
//        int j = 0;

//        // Align thisOffset + j to type().GetBlockSize().
//        ValidateBlockSize(GGMLType.Q4_K_M.GetBlockSize());
//        int alignmentBound = AlignOffset(thisOffset, size, GGMLType.Q4_K_M.GetBlockSize());
//        if (alignmentBound > 0)
//        {
//            result += FloatTensor.ScalarDot(thiz, thisOffset, that, thatOffset, alignmentBound);
//            j += alignmentBound;
//        }

//        Vector<float> val = Vector<float>.Zero;
//        int blockOffset = CalculateBlockOffset(thisOffset, j, GGMLType.Q4_K_M.GetBlockSize(), GGMLType.Q4_K_M.GetTypeSize());
//        int upperBound = CalculateUpperBound(size, GGMLType.Q4_K_M.GetBlockSize());

//        for (; j < upperBound; j += GGMLType.Q4_K_M.GetBlockSize(), blockOffset += GGMLType.Q4_K_M.GetTypeSize())
//        {
//            Vector<float> scaledVector = GetScaledVector(thiz, blockOffset);
//            val += scaledVector;
//        }

//        result += Vector.Sum(val);

//        // Remaining entries.
//        if (j < size)
//        {
//            result += FloatTensor.ScalarDot(thiz, thisOffset + j, that, thatOffset + j, size - j);
//        }

//        return result;
//    }

//    private static void ValidateBlockSize(int blockSize)
//    {
//        if ((blockSize & (blockSize - 1)) != 0)
//        {
//            throw new InvalidOperationException("BlockSize must be a power of 2.");
//        }
//    }

//    private static int AlignOffset(int thisOffset, int size, int blockSize)
//    {
//        return Math.Min(size, -thisOffset & (blockSize - 1));
//    }

//    private static int CalculateBlockOffset(int thisOffset, int j, int blockSize, int typeSize)
//    {
//        return (thisOffset + j) / blockSize * typeSize;
//    }

//    private static int CalculateUpperBound(int size, int blockSize)
//    {
//        return size / blockSize * blockSize;
//    }

//    private static Vector<float> GetScaledVector(Q4_K_MFloatTensor thiz, int blockOffset)
//    {
//        ushort halfScale = BinaryPrimitives.ReadUInt16LittleEndian(thiz._memorySegment.Span.Slice(blockOffset, 2));
//        float wScaleValue = HalfToFloat(halfScale);
//        Vector<float> wScale = new Vector<float>(wScaleValue);

//        Span<byte> wBytesSpan = thiz._memorySegment.Span.Slice(blockOffset + 2 * GGMLType.Q4_K_M.GetNumSubBlocks(), 16);
//        return ConvertBytesToFloatVector(wBytesSpan) * wScale;
//    }

//    private static Vector<float> ConvertBytesToFloatVector(Span<byte> byteSpan)
//    {
//        Vector<float> floatVector = Vector<float>.Zero;
//        for (int i = 0; i < Vector<byte>.Count / 2; i++)
//        {
//            byte quant = (byte)((byteSpan[i] & 0x0F) - 8);
//            floatVector = floatVector.WithElement(i, quant);
//        }
//        return floatVector;
//    }
//}

//public static class QuantizationHelper
//{
//    // 假设 BlockSize 是 32（符合 Q8_0 量化块大小）
//    private static int BlockSize = GGMLType.Q8_0.GetBlockSize();

//    // 量化数据解码：将量化的 byte 数据解码为 float
//    public static void DecodeQuantizedData(byte[] quantizedData, float scale, float[] result)
//    {
//        int dataSize = quantizedData.Length;

//        // 使用 Vector<T> 进行并行处理
//        int vectorSize = Vector<byte>.Count;
//        int i = 0;

//        // 批量处理，使用 Vector<T> 加速
//        for (; i <= dataSize - vectorSize; i += vectorSize)
//        {
//            // 加载一组 byte 数据到 Vector<byte> 中
//            Vector<byte> quantizedVector = new Vector<byte>(quantizedData, i);

//            // 将 byte 转换为 float
//            Vector<float> floatVector = Vector.ConvertToSingle(quantizedVector);

//            // 乘以缩放因子
//            floatVector *= scale;

//            // 将结果写入到输出数组中
//            floatVector.CopyTo(result, i);
//        }

//        // 处理剩余的部分（如果不是 vectorSize 的整数倍）
//        for (; i < dataSize; i++)
//        {
//            result[i] = quantizedData[i] * scale;
//        }
//    }
//}