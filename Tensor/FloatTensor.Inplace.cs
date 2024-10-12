using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics;
using System.Runtime.CompilerServices;
using System.Numerics;
using TorchSharp;
using System.Diagnostics;
using static TorchSharp.torch;

public abstract partial class FloatTensor
{
    public delegate float MapFunction(float value);

    public delegate float MapWithIndexFunction(float value, int index);

    public void ApplySigmoid()
    {
        if (true)
        {
            using (torch.no_grad())
            {
                // 假设 state.HB.Values.tensor 是一个 TorchSharp 的 Tensor

                // 计算 exp(-x)
                var expNegated = (-Values.tensor).exp();

                // 计算 1.0 + exp(-x)
                var denominator = 1.0f + expNegated;

                // 计算 x / (1.0 + exp(-x))
                var result = Values.tensor / denominator;

                // 将结果赋值回原始 tensor
                Values.tensor.copy_(result);

                //这样也行
                //Values.tensor.mul_(Values.tensor.sigmoid());


            }
        }
        else
        {
            MapInPlace(value => value / (float)(1.0 + Math.Exp(-value)));
            //var r1 = Values.tensor.data<float>().ToArray();
            //var r2 = Values.tensor.sigmoid().data<float>().ToArray();
            //Debug.Assert(r1[0] == r2[0]);
        }
    }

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
        if (gpu)
        {
            // 获取对应的子张量
            var region = this.Values.tensor.narrow(0, thisOffset, size);

            // 计算 softmax
            var softmax = region.softmax(0);

            // 将结果复制回原始张量
            region.copy_(softmax);
        }
        else
        {
            float maxVal = Max(thisOffset, size);
            float sum = SoftmaxSum(thisOffset, size, maxVal);
            VectorDivide(thisOffset, size, sum);
        }
        return this;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ProcessVector(int offset, Vector<float> vMaxVal, ref Vector<float> vSum)
    {
        Vector<float> v = Values.CreateVector(offset);
        v = Vector.Subtract(v, vMaxVal);
        v = VectorExp(v);
        vSum += v;
        //v.CopyTo(Values.AsSpan(offset, vectorSize));
        Values.CopyFromVector(v, offset);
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
            Vector<float> v = Values.CreateVector(thisOffset + i);// new Vector<float>(this.float1D.Span.Slice(thisOffset + i));
            v = Vector.Divide(v, vDivisor);
            //v.CopyTo(Values.values, thisOffset + i);
            Values.CopyFromVector(v, thisOffset + i);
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
        if (gpu)
        {
            //this.Values.tensor 保存的是torchsharp 的 tensor
            //that.Values.tensor 同理，使用tensor 的 内置方法实现下面同样的逻辑
            // 获取对应的子张量
            var thisTensor = this.Values.tensor.narrow(0, thisOffset, size);
            var thatTensor = that.Values.tensor.narrow(0, thatOffset, size);

            // 执行 saxpy 操作: this = a * that + this
            thisTensor.add_(thatTensor.mul(a));
        }
        else
        {
            var self = this;
            int vectorSize = Vector<float>.Count;
            Vector<float> va = new Vector<float>(a);

            for (int i = 0; i < size; i += vectorSize)
            {
                Vector<float> vThis = self.Values.CreateVector(thisOffset + i);
                Vector<float> vThat = that.Values.CreateVector(thatOffset + i);
                Vector<float> result = (va * vThat) + vThis;
                //result.CopyTo(self.float1D.Span.Slice(thisOffset + i));
                self.Values.CopyFromVector(result, thisOffset + i);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void MatmulWithBiasInplace(FloatTensor selfWeight, FloatTensor input, FloatTensor bias, int outDim, int inDim)
    {
        MatmulWithBias(selfWeight, input, this, bias, outDim, inDim);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void MatmulWithBias(FloatTensor selfWeight, FloatTensor input, FloatTensor output, FloatTensor bias, int outDim, int inDim)
    {
        if (gpu)
        {
            using (torch.no_grad())
            {
                // 重塑权重和输入张量
                var weightMatrix = selfWeight.Values.tensor.view(outDim, inDim);
                var inputVector = input.Values.tensor.view(-1);

                // 执行矩阵乘法
                var result = torch.matmul(weightMatrix, inputVector);

                // 如果有偏置，加上偏置
                if (bias != null)
                {
                    result += bias.Values.tensor.view(-1);
                }

                // 将结果直接复制到输出张量
                output.Values.tensor.copy_(result);
            }
        }
        else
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
                    Vector<float> biasVec = bias.Values.CreateVector(i);
                    resultVec += biasVec;
                }
                output.Values.CopyFromVector(resultVec, i);
                //resultVec.CopyTo(output.Values.values, i);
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
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Max(int thisOffset, int size)
    {
        if (size == 0)
        {
            return float.NegativeInfinity;
        }
        Vector<float> vMax = Values.CreateVector(thisOffset);
        // 向量化处理所有元素
        for (int i = vectorSize; i < size; i += vectorSize)
        {
            vMax = Vector.Max(vMax, Values.CreateVector(thisOffset + i));
        }
        // 返回向量中的最大值
        return vMax.GetElement(0);
    }

    public static bool gpu = true;

    public virtual void FillInPlace(int thisOffset, int size, float value)
    {
        if (gpu)
        {
            var region = Values.tensor.narrow(0, thisOffset, size);
            // 使用 fill_ 方法将该区间填充为指定值
            region.fill_(value);
        }
        else
        {
            MapInPlace(thisOffset, size, unused => value);
        }
    }
    public void CopyTo(int thisOffset, FloatTensor that, int thatOffset, int size)
    {
        if (gpu)
        {
            var sourceRegion = this.Values.tensor.narrow(0, thisOffset, size);
            var targetRegion = that.Values.tensor.narrow(0, thatOffset, size);
            targetRegion.copy_(sourceRegion);

            //// 创建目标索引范围
            //var targetIndices = torch.arange(thatOffset, thatOffset + size);

            //// 计算对应的源索引
            //var sourceIndices = targetIndices - thatOffset + thisOffset;

            //// 使用高级索引进行复制
            //that.Values.tensor.index_put_(targetIndices, this.Values.tensor.index(sourceIndices));
        }
        else
        {
            that.MapWithIndexInPlace(thatOffset, size, (value, index) => this.Values[index - thatOffset + thisOffset]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void MultiplyInPlace(FloatTensor that) //=> MultiplyInPlace(0, that, 0, Size);
    {
        if (gpu)
        {
            this.Values.CopyFromTensor(this.Values.tensor.multiply(that.Values.tensor));
        }
        else
        {
            MultiplyInPlace(0, that, 0, Size);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void AddInPlace(FloatTensor that)
    {
        if (gpu)
        {
            this.Values.tensor.add_(that.Values.tensor);
        }
        else
        {
            AddInPlace(0, that, 0, Size);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void VectorOperation(int offset, int size, Action<Vector<float>, int> operation)
    {
        for (int i = 0; i < size; i += vectorSize)
        {
            var v = Values.CreateVector(offset + i);
            operation(v, i);
        }
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void VectorOperationWithTwo(int thisOffset, FloatTensor that, int thatOffset, int size, Func<Vector<float>, Vector<float>, Vector<float>> operation)
    {
        for (int i = 0; i < size; i += vectorSize)
        {
            //var t = float1D.Span.Slice();
            Vector<float> v1 = Values.CreateVector(thisOffset + i);
            Vector<float> v2 = that.Values.CreateVector(thatOffset + i);
            Vector<float> result = operation(v1, v2);
            Values.CopyFromVector(result, thisOffset + i);
            //result.CopyTo(t);
        }
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private float VectorReduce(int offset, int size, Vector<float> initial, Func<Vector<float>, Vector<float>, Vector<float>> operation)
    {
        Vector<float> result = initial;
        for (int i = 0; i < size; i += vectorSize)
        {
            Vector<float> v = Values.CreateVector(offset + i);
            result = operation(result, v);
        }
        return Vector.Sum(result);
    }
    public void AddInPlace(int thisOffset, FloatTensor that, int thatOffset, int size)
    {
        if (gpu)
        {

        }
        else
        {
            VectorOperationWithTwo(thisOffset, that, thatOffset, size, Vector.Add);
        }
    }

    public void MultiplyInPlace(int thisOffset, FloatTensor that, int thatOffset, int size) => VectorOperationWithTwo(thisOffset, that, thatOffset, size, Vector.Multiply);

    public void DivideInPlace(int thisOffset, int size, float value) =>
        VectorOperation(thisOffset, size, (v, i) => Values.CopyFromVector(Vector.Divide(v, new Vector<float>(value)), thisOffset + i));

    public float Sum(int thisOffset, int size) => VectorReduce(thisOffset, size, Vector<float>.Zero, Vector.Add);
}
