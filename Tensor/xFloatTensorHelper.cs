using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics;

public static class xFloatTensorHelper
{

    //[MethodImpl(MethodImplOptions.AggressiveInlining)]
    //private static unsafe float AVX512DotProduct(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size)
    //{
    //    //public Span<float> GetFloatSpan(int offset, int length)
    //    //{
    //    //    //这是floattensor中的实现方法
    //    //    return float1D.Span.Slice(offset, length);
    //    //}
    //    ////原来的写法
    //    //var thisSpan = self.GetFloatSpan(thisOffset, size);
    //    //var thatSpan = that.GetFloatSpan(thatOffset, size);

    //    //float* pThis = (float*)Unsafe.AsPointer(ref thisSpan[0]);
    //    //float* pThat = (float*)Unsafe.AsPointer(ref thatSpan[0]);

    //    //优化后的写法:但报错了.
    //    float* pThis = (float*)Unsafe.AsPointer(ref self.Values[thisOffset]);
    //    float* pThat = (float*)Unsafe.AsPointer(ref that.Values[thatOffset]);



    //    Vector512<float> sum0 = Vector512<float>.Zero;
    //    Vector512<float> sum1 = Vector512<float>.Zero;
    //    Vector512<float> sum2 = Vector512<float>.Zero;
    //    Vector512<float> sum3 = Vector512<float>.Zero;

    //    int i = 0;
    //    for (; i <= size - 64; i += 64)
    //    {
    //        Vector512<float> a0 = Avx512F.LoadVector512(pThis + i);
    //        Vector512<float> b0 = Avx512F.LoadVector512(pThat + i);
    //        Vector512<float> a1 = Avx512F.LoadVector512(pThis + i + 16);
    //        Vector512<float> b1 = Avx512F.LoadVector512(pThat + i + 16);
    //        Vector512<float> a2 = Avx512F.LoadVector512(pThis + i + 32);
    //        Vector512<float> b2 = Avx512F.LoadVector512(pThat + i + 32);
    //        Vector512<float> a3 = Avx512F.LoadVector512(pThis + i + 48);
    //        Vector512<float> b3 = Avx512F.LoadVector512(pThat + i + 48);

    //        // 预取下一轮的数据
    //        Avx512F.Prefetch0(pThis + i + 256);
    //        Avx512F.Prefetch0(pThat + i + 256);

    //        sum0 = Avx512F.FusedMultiplyAdd(a0, b0, sum0);
    //        sum1 = Avx512F.FusedMultiplyAdd(a1, b1, sum1);
    //        sum2 = Avx512F.FusedMultiplyAdd(a2, b2, sum2);
    //        sum3 = Avx512F.FusedMultiplyAdd(a3, b3, sum3);
    //    }

    //    Vector512<float> sum = Avx512F.Add(Avx512F.Add(sum0, sum1), Avx512F.Add(sum2, sum3));

    //    // 处理剩余的元素（小于64个）
    //    for (; i <= size - 16; i += 16)
    //    {
    //        Vector512<float> a = Avx512F.LoadVector512(pThis + i);
    //        Vector512<float> b = Avx512F.LoadVector512(pThat + i);
    //        sum = Avx512F.FusedMultiplyAdd(a, b, sum);
    //    }

    //    // 水平相加
    //    Vector256<float> sum256 = Avx512F.Add(sum.GetLower(), sum.GetUpper());
    //    Vector128<float> sum128 = Avx.Add(sum256.GetLower(), sum256.GetUpper());
    //    Vector128<float> hi64 = Sse.MoveHighToLow(sum128, sum128);
    //    sum128 = Sse.Add(sum128, hi64);
    //    Vector128<float> hi32 = Sse.Shuffle(sum128, sum128, 0x1);
    //    sum128 = Sse.Add(sum128, hi32);

    //    float result = sum128.GetElement(0);

    //    // 处理剩余元素
    //    for (; i < size; i++)
    //    {
    //        result += pThis[i] * pThat[i];
    //    }

    //    return result;
    //}

    private static unsafe float AVX512DotProduct2(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size)
    {
        var thisSpan = self.GetFloatSpan(thisOffset, size);
        var thatSpan = that.GetFloatSpan(thatOffset, size);

        return AVX512DotProduct(size, thisSpan, thatSpan);
    }
    
    private static unsafe float AVX512DotProduct(int size, Span<float> thisSpan, Span<float> thatSpan)
    {
        float* pThis = (float*)Unsafe.AsPointer(ref thisSpan[0]);
        float* pThat = (float*)Unsafe.AsPointer(ref thatSpan[0]);

        Vector512<float> sum = Vector512<float>.Zero;
        int i = 0;
        for (; i <= size - 16; i += 16)
        {
            Vector512<float> a = Avx512F.LoadVector512(pThis + i);
            Vector512<float> b = Avx512F.LoadVector512(pThat + i);
            sum = Avx512F.Add(sum, Avx512F.Multiply(a, b));
        }

        // 手动进行水平相加
        Vector256<float> sum256 = Avx512F.Add(sum.GetLower(), sum.GetUpper());
        Vector128<float> sum128 = Avx.Add(sum256.GetLower(), sum256.GetUpper());
        Vector128<float> hi64 = Sse.MoveHighToLow(sum128, sum128);
        sum128 = Sse.Add(sum128, hi64);
        Vector128<float> hi32 = Sse.Shuffle(sum128, sum128, 0x1);
        sum128 = Sse.Add(sum128, hi32);

        float result = sum128.GetElement(0);

        // 处理剩余元素
        for (; i < size; i++)
        {
            result += pThis[i] * pThat[i];
        }

        return result;
    }
    private static unsafe float AVX2DotProduct(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size)
    {
        var thisSpan = self.GetFloatSpan(thisOffset, size);
        var thatSpan = that.GetFloatSpan(thatOffset, size);

        float* pThis = (float*)Unsafe.AsPointer(ref thisSpan[0]);
        float* pThat = (float*)Unsafe.AsPointer(ref thatSpan[0]);

        Vector256<float> sum = Vector256<float>.Zero;
        int i = 0;

        for (; i <= size - 32; i += 32)
        {
            Vector256<float> a1 = Avx.LoadVector256(pThis + i);
            Vector256<float> b1 = Avx.LoadVector256(pThat + i);
            Vector256<float> a2 = Avx.LoadVector256(pThis + i + 8);
            Vector256<float> b2 = Avx.LoadVector256(pThat + i + 8);
            Vector256<float> a3 = Avx.LoadVector256(pThis + i + 16);
            Vector256<float> b3 = Avx.LoadVector256(pThat + i + 16);
            Vector256<float> a4 = Avx.LoadVector256(pThis + i + 24);
            Vector256<float> b4 = Avx.LoadVector256(pThat + i + 24);

            sum = Fma.MultiplyAdd(a1, b1, sum);
            sum = Fma.MultiplyAdd(a2, b2, sum);
            sum = Fma.MultiplyAdd(a3, b3, sum);
            sum = Fma.MultiplyAdd(a4, b4, sum);
        }

        Vector128<float> sum128 = Avx.Add(sum.GetLower(), sum.GetUpper());
        sum128 = Sse3.HorizontalAdd(sum128, sum128);
        sum128 = Sse3.HorizontalAdd(sum128, sum128);
        float result = sum128.GetElement(0);

        // 处理剩余元素
        for (; i < size; i++)
        {
            result += pThis[i] * pThat[i];
        }

        return result;
    }
    private static unsafe float AVXDotProduct(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size)
    {
        var thisSpan = self.GetFloatSpan(thisOffset, size);
        var thatSpan = that.GetFloatSpan(thatOffset, size);

        float* pThis = (float*)Unsafe.AsPointer(ref thisSpan[0]);
        float* pThat = (float*)Unsafe.AsPointer(ref thatSpan[0]);

        Vector256<float> sum = Vector256<float>.Zero;
        int i = 0;

        for (; i <= size - 8; i += 8)
        {
            Vector256<float> a = Avx.LoadVector256(pThis + i);
            Vector256<float> b = Avx.LoadVector256(pThat + i);
            sum = Avx.Add(sum, Avx.Multiply(a, b));
        }

        float result = sum.GetElement(0) + sum.GetElement(1) + sum.GetElement(2) + sum.GetElement(3) +
                       sum.GetElement(4) + sum.GetElement(5) + sum.GetElement(6) + sum.GetElement(7);

        // 处理剩余元素
        for (; i < size; i++)
        {
            result += pThis[i] * pThat[i];
        }

        return result;
    }
    //private static float VectorDotProduct(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size)
    //{
    //    var thisSpan = self.GetFloatSpan(thisOffset, size);
    //    var thatSpan = that.GetFloatSpan(thatOffset, size);

    //    int vectorSize = Vector<float>.Count;
    //    Vector<float> sumVector = Vector<float>.Zero;
    //    int i = 0;

    //    for (; i <= size - vectorSize; i += vectorSize)
    //    {
    //        Vector<float> a = new Vector<float>(thisSpan.Slice(i, vectorSize));
    //        Vector<float> b = new Vector<float>(thatSpan.Slice(i, vectorSize));
    //        sumVector += a * b;
    //    }

    //    float result = 0;
    //    for (int j = 0; j < vectorSize; j++)
    //    {
    //        result += sumVector[j];
    //    }

    //    // 处理剩余元素
    //    for (; i < size; i++)
    //    {
    //        result += thisSpan[i] * thatSpan[i];
    //    }

    //    return result;
    //}
    private static unsafe float ScalarDotProduct(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size)
    {
        var thisSpan = self.GetFloatSpan(thisOffset, size);
        var thatSpan = that.GetFloatSpan(thatOffset, size);

        float result = 0;
        for (int i = 0; i < size; i++)
        {
            result += thisSpan[i] * thatSpan[i];
        }

        return result;
    }


    #region 备份
    //public virtual float Dot(int thisOffset, FloatTensor that, int thatOffset, int size)
    //{
    //    //Debug.WriteLine($"{this.Title}*{that.Title}");
    //    const int MinSizeForGPU = 100000; // 根据实际性能测试调整此阈值
    //    const int MinSizeForParallelCPU = 10000; // CPU并行处理的阈值

    //    if (
    //    useGPU
    //    //&& size >= MinSizeForGPU
    //    )
    //    {
    //        return GPU.Instance.Dot(this, thisOffset, that, thatOffset, size);
    //        //return GPUDot(thisOffset, that, thatOffset, size);
    //    }
    //    else if (size >= MinSizeForParallelCPU)
    //    {
    //        return ParallelCPUDot(thisOffset, that, thatOffset, size);
    //    }
    //    else
    //    {
    //        return CPUDot(thisOffset, that, thatOffset, size);
    //    }
    //}

    //#region cpu
    //private float ParallelCPUDot(int thisOffset, FloatTensor that, int thatOffset, int size)
    //{
    //    int numThreads = Environment.ProcessorCount;
    //    int chunkSize = size / numThreads;

    //    var results = new float[numThreads];

    //    Parallel.For(0, numThreads, i =>
    //    {
    //        int start = i * chunkSize;
    //        int end = (i == numThreads - 1) ? size : (i + 1) * chunkSize;
    //        results[i] = CPUDot(thisOffset + start, that, thatOffset + start, end - start);
    //    });

    //    return results.Sum();
    //}

    //private static unsafe float CPUDot(int thisOffset, FloatTensor that, int thatOffset, int size)
    //{
    //    var thisSpan = this.GetFloatSpan(thisOffset, size);
    //    var thatSpan = that.GetFloatSpan(thatOffset, size);

    //    float* pThis = (float*)Unsafe.AsPointer(ref thisSpan[0]);
    //    float* pThat = (float*)Unsafe.AsPointer(ref thatSpan[0]);

    //    float result = 0;
    //    int i = 0;
    //    if (Avx2.IsSupported)
    //    {
    //        Vector256<float> sum = Vector256<float>.Zero;

    //        for (; i <= size - 32; i += 32)
    //        {
    //            Vector256<float> a1 = Avx.LoadVector256(pThis + i);
    //            Vector256<float> b1 = Avx.LoadVector256(pThat + i);
    //            Vector256<float> a2 = Avx.LoadVector256(pThis + i + 8);
    //            Vector256<float> b2 = Avx.LoadVector256(pThat + i + 8);
    //            Vector256<float> a3 = Avx.LoadVector256(pThis + i + 16);
    //            Vector256<float> b3 = Avx.LoadVector256(pThat + i + 16);
    //            Vector256<float> a4 = Avx.LoadVector256(pThis + i + 24);
    //            Vector256<float> b4 = Avx.LoadVector256(pThat + i + 24);

    //            sum = Avx.Add(sum, Avx.Multiply(a1, b1));
    //            sum = Avx.Add(sum, Avx.Multiply(a2, b2));
    //            sum = Avx.Add(sum, Avx.Multiply(a3, b3));
    //            sum = Avx.Add(sum, Avx.Multiply(a4, b4));
    //        }

    //        Vector128<float> sum128 = Avx.Add(sum.GetLower(), sum.GetUpper());
    //        sum128 = Sse3.HorizontalAdd(sum128, sum128);
    //        sum128 = Sse3.HorizontalAdd(sum128, sum128);
    //        result = sum128.GetElement(0);
    //    }
    //    else if (Avx.IsSupported)
    //    {
    //        Vector256<float> sum = Vector256<float>.Zero;

    //        for (; i <= size - 8; i += 8)
    //        {
    //            Vector256<float> a = Avx.LoadVector256(pThis + i);
    //            Vector256<float> b = Avx.LoadVector256(pThat + i);
    //            sum = Avx.Add(sum, Avx.Multiply(a, b));
    //        }

    //        result = sum.GetElement(0) + sum.GetElement(1) + sum.GetElement(2) + sum.GetElement(3) +
    //                 sum.GetElement(4) + sum.GetElement(5) + sum.GetElement(6) + sum.GetElement(7);
    //    }
    //    else if (Vector.IsHardwareAccelerated)
    //    {
    //        int vectorSize = Vector<float>.Count;
    //        Vector<float> sumVector = Vector<float>.Zero;

    //        for (; i <= size - vectorSize; i += vectorSize)
    //        {
    //            Vector<float> a = new Vector<float>(thisSpan.Slice(i, vectorSize));
    //            Vector<float> b = new Vector<float>(thatSpan.Slice(i, vectorSize));
    //            sumVector += a * b;
    //        }

    //        for (int j = 0; j < vectorSize; j++)
    //        {
    //            result += sumVector[j];
    //        }
    //    }
    //    else
    //    {
    //        // 如果不支持任何SIMD指令集，使用简单的循环
    //        for (; i < size; i++)
    //        {
    //            result += pThis[i] * pThat[i];
    //        }
    //        return result; // 在这里直接返回结果，因为所有元素都已处理
    //    }

    //    // 处理剩余的元素（仅针对SIMD情况）
    //    for (; i < size; i++)
    //    {
    //        result += pThis[i] * pThat[i];
    //    }

    //    return result;
    //}
    //#endregion
    #endregion
}
