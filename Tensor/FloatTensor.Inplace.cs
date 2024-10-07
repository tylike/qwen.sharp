using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics;
using System.Runtime.CompilerServices;
using System.Numerics;

public abstract partial class FloatTensor
{
    public delegate float MapFunction(float value);

    public delegate float MapWithIndexFunction(float value, int index);
    public FloatTensor MapInPlace(MapFunction mapFunction) => MapInPlace(0, Size, mapFunction);

    public FloatTensor MapInPlace(int thisOffset, int size, MapFunction mapFunction)
    {
        int endIndex = thisOffset + size;
        for (int i = thisOffset; i < endIndex; ++i)
        {
            Values[i] = mapFunction(Values[i]);
        }
        return this;
    }
    public FloatTensor MapWithIndexInPlace(int thisOffset, int size, MapWithIndexFunction mapWithIndexFunction)
    {
        int endOffset = thisOffset + size;
        for (int i = thisOffset; i < endOffset; ++i)
        {
            Values[i] = mapWithIndexFunction(Values[i], i);
        }
        return this;
    }
    //====================================================================================================

    public static readonly int vectorSize = Vector<float>.Count;
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private float SoftmaxSum(int thisOffset, int size, float maxVal)
    {
        if (size == 0) return 0f;

        if (size < vectorSize)
        {
            return ScalarSoftmaxSum(thisOffset, size, maxVal);
        }

        int vectorizedSize = size - (size % vectorSize);

        Vector<float> vMaxVal = new Vector<float>(maxVal);
        Vector<float> vSum = Vector<float>.Zero;

        int i = 0;
        for (; i < vectorizedSize - vectorSize; i += vectorSize)
        {
            ProcessVector(thisOffset + i, vMaxVal, ref vSum);
        }
        // 处理最后一个完整的向量
        ProcessVector(thisOffset + i, vMaxVal, ref vSum);

        float sum = Vector.Sum(vSum);

        // 处理剩余元素
        i += vectorSize;
        for (; i < size; i++)
        {
            float expVal = MathF.Exp(Values[thisOffset + i] - maxVal);
            Values[thisOffset + i] = expVal;
            sum += expVal;
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public FloatTensor SoftmaxInPlace(int thisOffset, int size)
    {
        if (size == 0) return this;

        float maxVal = Max(thisOffset, size);
        float sum = SoftmaxSum(thisOffset, size, maxVal);
        VectorDivide(thisOffset, size, sum);

        return this;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ProcessVector(int offset, Vector<float> vMaxVal, ref Vector<float> vSum)
    {
        Vector<float> v = new Vector<float>(Values.AsSpan(offset, vectorSize));
        v = Vector.Subtract(v, vMaxVal);
        v = VectorExp(v);
        vSum += v;
        v.CopyTo(Values.AsSpan(offset, vectorSize));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private float ScalarSoftmaxSum(int thisOffset, int size, float maxVal)
    {
        float sum = 0;
        for (int i = 0; i < size; i++)
        {
            float expVal = MathF.Exp(Values[thisOffset + i] - maxVal);
            Values[thisOffset + i] = expVal;
            sum += expVal;
        }
        return sum;
    }

    private void VectorDivide(int thisOffset, int size, float divisor)
    {
        int vectorSize = Vector<float>.Count;
        Vector<float> vDivisor = new Vector<float>(divisor);

        for (int i = 0; i < size; i += vectorSize)
        {
            Vector<float> v = new Vector<float>(this.float1D.Span.Slice(thisOffset + i));
            v = Vector.Divide(v, vDivisor);
            v.CopyTo(Values, thisOffset + i);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> VectorExp(Vector<float> v)
    {
        float[] expValues = new float[Vector<float>.Count];
        for (int i = 0; i < Vector<float>.Count; i++)
        {
            expValues[i] = MathF.Exp(v[i]);
        }
        return new Vector<float>(expValues);
    }


    
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void SaxpyInPlace(int thisOffset, FloatTensor that, int thatOffset, int size, float a)
    {
        var self = this;
        int vectorSize = Vector<float>.Count;
        Vector<float> va = new Vector<float>(a);

        for (int i = 0; i < size; i += vectorSize)
        {
            Vector<float> vThis = new Vector<float>(self.float1D.Span.Slice(thisOffset + i));
            Vector<float> vThat = new Vector<float>(that.float1D.Span.Slice(thatOffset + i));
            Vector<float> result = (va * vThat) + vThis;
            result.CopyTo(self.float1D.Span.Slice(thisOffset + i));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void MatmulWithBiasInplace(FloatTensor selfWeight,FloatTensor input, FloatTensor bias, int outDim, int inDim)
    {
        MatmulWithBias(selfWeight,input,this,bias,outDim,inDim);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void MatmulWithBias(FloatTensor selfWeight, FloatTensor input, FloatTensor output, FloatTensor bias, int outDim, int inDim)
    {
        int vectorSize = Vector<float>.Count;
        int vectorizedOutDim = outDim - (outDim % vectorSize);

        // 处理可以向量化的部分
        for (int i = 0; i < vectorizedOutDim; i += vectorSize)
        {
            var arr = new float[vectorSize];
            for (int j = 0; j < vectorSize; j++)
            {
                arr[j] = selfWeight.Dot((i + j) * inDim, input, 0, inDim, $"{output.Entry.Name} ={selfWeight.Entry.Name} * {input.Entry.Name} 前 + {bias.Entry.Name} ");
            }

            var resultVec = new Vector<float>(arr);
            if (bias != null)
            {
                Vector<float> biasVec = new Vector<float>(bias.Values, i);
                resultVec += biasVec;
            }

            resultVec.CopyTo(output.Values, i);
        }

        // 处理剩余的元素
        for (int i = vectorizedOutDim; i < outDim; i++)
        {
            float result = selfWeight.Dot(i * inDim, input, 0, inDim, $"{output.Entry.Name} ={selfWeight.Entry.Name} * {input.Entry.Name} 前 + {bias.Entry.Name} ");

            if (bias != null)
            {
                result += bias.Values[i];
            }

            output.Values[i] = result;
        }
    }

    //[MethodImpl(MethodImplOptions.AggressiveInlining)]
    //public FloatTensor AddInPlace(int thisOffset, FloatTensor that, int thatOffset, int size)
    //{
    //    if (size == 0) return this;

    //    int vectorSize = Vector<float>.Count;

    //    // 向量化处理所有元素
    //    for (int i = 0; i < size; i += vectorSize)
    //    {
    //        var s1 = float1D.Span.Slice(thisOffset + i);
    //        Vector<float> v1 = new Vector<float>(s1);
    //        Vector<float> v2 = new Vector<float>(that.float1D.Span.Slice(thatOffset + i));
    //        Vector<float> sum = Vector.Add(v1, v2);
    //        sum.CopyTo(s1);
    //    }

    //    return this;
    //}

    //[MethodImpl(MethodImplOptions.AggressiveInlining)]
    //public FloatTensor MultiplyInPlace(int thisOffset, FloatTensor that, int thatOffset, int size)
    //{
    //    if (size == 0) return this;

    //    int vectorSize = Vector<float>.Count;

    //    // 向量化处理所有元素
    //    for (int i = 0; i < size; i += vectorSize)
    //    {
    //        Vector<float> v1 = new Vector<float>(Values.AsSpan(thisOffset + i));
    //        Vector<float> v2 = new Vector<float>(that.Values.AsSpan(thatOffset + i));
    //        Vector<float> product = v1 * v2;
    //        product.CopyTo(Values.AsSpan(thisOffset + i));
    //    }

    //    return this;
    //}
    //[MethodImpl(MethodImplOptions.AggressiveInlining)]
    //public FloatTensor DivideInPlace(int thisOffset, int size, float value)
    //{
    //    if (size == 0) return this;

    //    int vectorSize = Vector<float>.Count;
    //    Vector<float> vValue = new Vector<float>(value);

    //    // 向量化处理所有元素
    //    for (int i = 0; i < size; i += vectorSize)
    //    {
    //        Vector<float> v = new Vector<float>(Values.AsSpan(thisOffset + i));
    //        Vector<float> result = Vector.Divide(v, vValue);
    //        result.CopyTo(Values.AsSpan(thisOffset + i));
    //    }
    //    return this;
    //}

    //[MethodImpl(MethodImplOptions.AggressiveInlining)]
    //public float Sum(int thisOffset, int size)
    //{
    //    if (size == 0) return 0f;

    //    int vectorSize = Vector<float>.Count;
    //    Vector<float> vSum = Vector<float>.Zero;

    //    // 向量化处理所有元素
    //    for (int i = 0; i < size; i += vectorSize)
    //    {
    //        vSum += new Vector<float>(Values.AsSpan(thisOffset + i));
    //    }

    //    // 累加向量中的所有元素
    //    float sum = 0f;
    //    for (int j = 0; j < vectorSize; j++)
    //    {
    //        sum += vSum[j];
    //    }

    //    return sum;
    //}

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Max(int thisOffset, int size)
    {
        if (size == 0)
        {
            return float.NegativeInfinity;
        }

        int vectorSize = Vector<float>.Count;
        Vector<float> vMax = new Vector<float>(float1D.Span.Slice(thisOffset));

        // 向量化处理所有元素
        for (int i = vectorSize; i < size; i += vectorSize)
        {
            vMax = Vector.Max(vMax, new Vector<float>(float1D.Span.Slice(thisOffset + i)));
        }

        // 返回向量中的最大值
        return vMax.GetElement(0);
    }




    public float Reduce(int thisOffset, int size, float seed, AggregateFunction reduce)
    {
        float result = seed;
        for (int i = 0; i < size; ++i)
        {
            result = reduce(result, Values[thisOffset + i]);
        }

        return result;
    }

    public virtual FloatTensor FillInPlace(int thisOffset, int size, float value) => MapInPlace(thisOffset, size, unused => value);
    private string ArrayToString(float[] array) => $"[{string.Join(", ", array.Select(f => f.ToString("F6")))}]";
    public void CopyTo(int thisOffset, FloatTensor that, int thatOffset, int size) => that.MapWithIndexInPlace(thatOffset, size, (value, index) => this.Values[index - thatOffset + thisOffset]);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public FloatTensor MultiplyInPlace(FloatTensor that) => MultiplyInPlace(0, that, 0, Size);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] 
    public FloatTensor AddInPlace(FloatTensor that) => AddInPlace(0, that, 0, Size);



    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void VectorOperation(int offset, int size, Action<Vector<float>, int> operation)
    {
        for (int i = 0; i < size; i += vectorSize)
        {
            Vector<float> v = new Vector<float>(float1D.Span.Slice(offset + i));
            operation(v, i);
        }
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void VectorOperationWithTwo(int thisOffset, FloatTensor that, int thatOffset, int size, Func<Vector<float>, Vector<float>, Vector<float>> operation)
    {
        for (int i = 0; i < size; i += vectorSize)
        {
            var t = float1D.Span.Slice(thisOffset + i);
            Vector<float> v1 = new Vector<float>(t);
            Vector<float> v2 = new Vector<float>(that.float1D.Span.Slice(thatOffset + i));
            Vector<float> result = operation(v1, v2);
            result.CopyTo(t);
        }
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private float VectorReduce(int offset, int size, Vector<float> initial, Func<Vector<float>, Vector<float>, Vector<float>> operation)
    {
        Vector<float> result = initial;
        for (int i = 0; i < size; i += vectorSize)
        {
            Vector<float> v = new Vector<float>(float1D.Span.Slice(offset + i));
            result = operation(result, v);
        }
        return Vector.Sum(result);
    }
    public FloatTensor AddInPlace(int thisOffset, FloatTensor that, int thatOffset, int size)
    {
        VectorOperationWithTwo(thisOffset, that, thatOffset, size, Vector.Add);
        return this;
    }

    public FloatTensor MultiplyInPlace(int thisOffset, FloatTensor that, int thatOffset, int size)
    {
        VectorOperationWithTwo(thisOffset, that, thatOffset, size, Vector.Multiply);
        return this;
    }

    public FloatTensor DivideInPlace(int thisOffset, int size, float value)
    {
        Vector<float> vValue = new Vector<float>(value);
        VectorOperation(thisOffset, size, (v, i) => Vector.Divide(v, vValue).CopyTo(float1D.Span.Slice(thisOffset + i)));
        return this;
    }

    public float Sum(int thisOffset, int size)
    {
        return VectorReduce(thisOffset, size, Vector<float>.Zero, Vector.Add);
    }

    //public float Max(int thisOffset, int size)
    //{
    //    return VectorReduce(thisOffset, size, new Vector<float>(float.NegativeInfinity), Vector.Max);
    //}
}
