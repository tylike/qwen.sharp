using System.Buffers.Binary;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics;

public sealed class Q8_0FloatTensor : FloatTensor
{
    private readonly int _size;
    private readonly Memory<byte> _memorySegment;

    public Memory<float> floatMemorys;

    //public override float[] Values => floats;
    public Q8_0FloatTensor(int size, Memory<byte> memorySegment, GGMLTensorEntry entry) : base(entry)
    {
        //Parallel.For()
        _size = size;
        _memorySegment = memorySegment;
        if (Weights.LoadToMemory)
        {
            Console.WriteLine($"[{string.Join(",", entry.Dimensions)}]加载量化数量到内存!{size}");
            floats = new float[_size];
            for (int i = 0; i < _size; i++)
            {
                floats[i] = DeQuantize(i);
            }
            floatMemorys = floats;
            this.SetValues(floats);
            //LoadToGPU();
        }
    }
    public static int CalculateRequiredBytes(int floatCount)
    {
        const int BytesPerBlock = 32;
        const int ValuesPerBlock = 30;
        return ((floatCount + ValuesPerBlock - 1) / ValuesPerBlock) * BytesPerBlock;
    }
    public override int Size => _size;

    public override void SetFloat(int index, float value)
    {
        throw new NotSupportedException("setFloat is not supported for Q8_0FloatTensor.");
    }

    public override GGMLType Type => GGMLType.Q8_0;
    static int blockSize = GGMLType.Q8_0.GetBlockSize();
    static int typeSize = GGMLType.Q8_0.GetTypeSize();

    float[] floats;
    public override float GetFloat(int index)
    {
        if (Weights.LoadToMemory)
        {
            return floats[index];
        }
        return DeQuantize(index);
    }

    public override float[] GetFloats(int offset, int length)
    {
        return floats[offset..(offset + length)];
    }
    private float DeQuantize(int index)
    {
        // 计算块的索引和块内索引
        int blockIndex = index / blockSize;
        int withinBlockIndex = index % blockSize;
        int blockOffset = blockIndex * typeSize;

        // 直接访问 Span，避免切片操作
        Span<byte> span = _memorySegment.Span;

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

    //smid实现dot
    //public override float Dot(int thisOffset, FloatTensor that, int thatOffset, int size)
    //{
    //    var thisSpan = this.GetFloatSpan(thisOffset, size);
    //    var thatSpan = that.GetFloatSpan(thatOffset, size);

    //    float sum = 0;
    //    int vectorSize = Vector<float>.Count;
    //    int vectorizedSize = size - (size % vectorSize);

    //    for (int i = 0; i < vectorizedSize; i += vectorSize)
    //    {
    //        Vector<float> v1 = new Vector<float>(thisSpan.Slice(i, vectorSize));
    //        Vector<float> v2 = new Vector<float>(thatSpan.Slice(i, vectorSize));
    //        sum += Vector.Dot(v1, v2);
    //    }

    //    for (int i = vectorizedSize; i < size; i++)
    //    {
    //        sum += thisSpan[i] * thatSpan[i];
    //    }

    //    return sum;
    //    //return ScalarDot(this, thisOffset, that, thatOffset, size);
    //}

    //private static float VectorDot(Q8_0FloatTensor thiz, int thisOffset, FloatTensor that, int thatOffset, int size)
    //{
    //    float result = 0f;
    //    int j = 0;

    //    ValidateBlockSize(GGMLType.Q8_0.GetBlockSize());

    //    int alignmentBound = AlignOffset(thisOffset, size, GGMLType.Q8_0.GetBlockSize());
    //    if (alignmentBound > 0)
    //    {
    //        result += FloatTensor.ScalarDot(thiz, thisOffset, that, thatOffset, alignmentBound);
    //        j += alignmentBound;
    //    }

    //    Vector<float> val = Vector<float>.Zero;
    //    int blockOffset = CalculateBlockOffset(thisOffset, j, GGMLType.Q8_0.GetBlockSize(), GGMLType.Q8_0.GetTypeSize());
    //    int upperBound = CalculateUpperBound(size, GGMLType.Q8_0.GetBlockSize());

    //    for (; j < upperBound; j += GGMLType.Q8_0.GetBlockSize(), blockOffset += GGMLType.Q8_0.GetTypeSize())
    //    {
    //        Vector<float> scaledVector = GetScaledVector(thiz, blockOffset);
    //        val += scaledVector;
    //    }

    //    result += Vector.Sum(val);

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

    private static Vector<float> GetScaledVector(Q8_0FloatTensor thiz, int blockOffset)
    {
        ushort halfScale = BinaryPrimitives.ReadUInt16LittleEndian(thiz._memorySegment.Span.Slice(blockOffset, 2));
        float wScaleValue = HalfToFloat(halfScale);
        Vector<float> wScale = new Vector<float>(wScaleValue);

        Span<byte> wBytesSpan = thiz._memorySegment.Span.Slice(blockOffset + 2, 32);
        return ConvertBytesToFloatVector(wBytesSpan) * wScale;
    }

    private static Vector<float> ConvertBytesToFloatVector(Span<byte> byteSpan)
    {
        Vector<float> floatVector = Vector<float>.Zero;
        for (int i = 0; i < Vector<byte>.Count; i++)
        {
            floatVector = floatVector.WithElement(i, (float)byteSpan[i]);
        }
        return floatVector;
    }

    public static void Quantize(float[] input, Memory<byte> output)
    {
        int blockSize = GGMLType.Q8_0.GetBlockSize();
        int typeSize = GGMLType.Q8_0.GetTypeSize();

        for (int i = 0; i < input.Length; i += blockSize)
        {
            int remainingElements = Math.Min(blockSize, input.Length - i);
            float maxAbs = 0;

            // 找出这个块中的最大绝对值
            for (int j = 0; j < remainingElements; j++)
            {
                maxAbs = Math.Max(maxAbs, Math.Abs(input[i + j]));
            }

            // 计算缩放因子
            float scale = maxAbs / 127.0f;
            ushort scaleHalf = BitConverter.HalfToUInt16Bits((Half)scale);

            // 写入缩放因子
            output.Span[i / blockSize * typeSize] = (byte)(scaleHalf & 0xFF);
            output.Span[i / blockSize * typeSize + 1] = (byte)(scaleHalf >> 8);

            // 量化并写入数据
            for (int j = 0; j < remainingElements; j++)
            {
                byte quantized = (byte)Math.Round(input[i + j] / scale);
                output.Span[i / blockSize * typeSize + 2 + j] = quantized;
            }
        }
    }
    public float[] GetAllFloats()
    {
        float[] result = new float[_size];
        for (int i = 0; i < _size; i++)
        {
            result[i] = GetFloat(i);
        }
        return result;
    }

    public override float Dot(int thisOffset, FloatTensor that, int thatOffset, int size, string callerInfo)
    {
        return 
            VectorDot(thisOffset, that.float1D.Span, thatOffset, size);
            //base.Dot(thisOffset, that, thatOffset, size, callerInfo);
    }

    public float VectorDot(int thisOffset, ReadOnlySpan<float> that, int thatOffset, int size)
    {
        float result = 0f;
        int j = 0;

        // Align thisOffset to blockSize
        int alignmentBound = Math.Min(size, (blockSize - (thisOffset % blockSize)) % blockSize);
        if (alignmentBound > 0)
        {
            for (int i = 0; i < alignmentBound; i++)
            {
                result += DeQuantize(thisOffset + i) * that[thatOffset + i];
            }
            j += alignmentBound;
        }

        // Main loop using SIMD
        int upperBound = size / blockSize * blockSize;
        if (Avx2.IsSupported && Vector256.IsHardwareAccelerated)
        {
            Vector256<float> sum = Vector256<float>.Zero;

            for (; j < upperBound; j += blockSize)
            {
                int blockOffset = (thisOffset + j) / blockSize * typeSize;
                float scale = DeQuantize(thisOffset + j); // Using the first value's scale for the block

                Vector256<float> scaleVec = Vector256.Create(scale);
                Vector256<sbyte> quantVec = Vector256.Create(_memorySegment.Span.Slice(blockOffset + 2, 32).ToArray()).AsSByte();
                Vector256<float> thatVec = Vector256.Create(that.Slice(thatOffset + j, 32).ToArray());

                Vector256<int> quantInt =  quantVec.AsInt32() ;
                Vector256<float> quantFloat = Vector256.ConvertToSingle(quantInt);
                Vector256<float> product = Avx.Multiply(quantFloat, thatVec);
                sum = Avx.Add(sum, Avx.Multiply(product, scaleVec));
            }

            result += Vector256.Sum(sum);
        }
        else
        {
            // Fallback for non-AVX2 systems
            for (; j < upperBound; j += blockSize)
            {
                for (int k = 0; k < blockSize; k++)
                {
                    result += DeQuantize(thisOffset + j + k) * that[thatOffset + j + k];
                }
            }
        }

        // Remaining entries
        for (; j < size; j++)
        {
            result += DeQuantize(thisOffset + j) * that[thatOffset + j];
        }

        return result;
    }

}
