using System.Numerics;
using System.Runtime.CompilerServices;

using System.Diagnostics;
using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Buffers;
using System;
using TorchSharp;

/// <summary>
/// Over-simplified, shapeless, float tensor.
/// <para>
/// Not a strict tensor, but rather just a sequence of floats, not required to be backed by memory
/// e.g. can represent a sequence of quantized floats.
/// </para>
/// </summary>
unsafe public abstract partial class FloatTensor
{
    public int ColCount; public int RowCount;
    int rank;
    public void SetValues(float[] values)
    {
        this.Values = new FloatArray(values);
        ColCount = Entry.Dimensions[0];
        rank = Entry.Dimensions.Length;
        if (Entry.Dimensions.Length == 2)
        {
            RowCount = Entry.Dimensions[1];
        }
        else if (Entry.Dimensions.Length == 3)
        {

        }
        this.Data = values;
    }

    public float[] Data;
    //public Memory<float> float1D;
    //Memory<Memory<float>> rows;

    public FloatArray Values;//{ get => _values;  }

    public FloatTensor(GGMLTensorEntry entry) => this.Entry = entry;
    public GGMLTensorEntry Entry { get; set; }
    public int Size => Values.Size;
    public abstract float GetFloat(int index);
    public abstract void SetFloat(int index, float value);
    public abstract GGMLType Type { get; }

    public static int NumberOfElements(params int[] dimensions)
    {
        System.Diagnostics.Debug.Assert(dimensions.All(i => i > 0));
        return dimensions.Aggregate((a, b) => checked(a * b));
    }

    public string Title { get => $"{Entry.Name}[{string.Join(",", Entry.Dimensions.Select(t => t.ToString()))}]"; }

    #region dot


    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Dot(int thisOffset, FloatTensor that, int thatOffset, int size, string callerInfo) => Dot(this, thisOffset, that, thatOffset, size, callerInfo);
    //public static float Dot(FloatTensor a, int thisOffset, FloatTensor b, int thatOffset, int size)
    //{
    //    //return DotCore(a, thisOffset, b, thatOffset, size);
    //    var rst = TensorOperationCache<double>.GetCachedResult(a.float1D.Slice(thisOffset,size), b.float1D.Slice(thatOffset,size), () =>
    //    {
    //        return new float[] { DotCore(a, thisOffset, b, thatOffset, size) };
    //    });
    //    return rst.First();
    //}


    public static float Dot(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size, string callerInfo)
    {
        return DotCore(self, thisOffset, that, thatOffset, size, callerInfo);
        //return dotCache.GetOrCompute(self.float1D.Slice(thisOffset,SampleSize), that.float1D.Slice(thatOffset,SampleSize), size, size, () => DotCore(self, thisOffset, that, thatOffset, size, callerInfo));
    }

    public void LoadToGPU() { }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DotCore(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size, string callerInfo)
    {
        // 确保输入 tensor 是连续的，如果不是，则创建一个连续的副本
        if (gpu)
        {
            using (torch.no_grad())
            {
                // 从指定的偏移量切片 tensor
                var selfSlice = self.Values.tensor.slice(0, thisOffset, thisOffset + size, 1);
                var thatSlice = that.Values.tensor.slice(0, thatOffset, thatOffset + size, 1);

                // 执行点积操作
                var result = torch.dot(selfSlice, thatSlice);

                // 返回结果（标量值）
                return result.item<float>();
            }
        }
        else
        {
            Vector<float> sumVector = Vector<float>.Zero;

            for (int i = 0; i < size; i += vectorSize)
            {
                Vector<float> v1 = self.Values.CreateVector(thisOffset + i);
                Vector<float> v2 = that.Values.CreateVector(thatOffset + i);
                sumVector += v1 * v2;
            }

            // 使用 SIMD 指令一次性计算 vectorSize 个元素的和
            return Vector.Sum(sumVector);
        }

    }
    #endregion

    #region gpu
    #endregion
    private static HashSet<string> uniqueOperations = new HashSet<string>();
    private static void LogUniqueDimensions(int[] thisDims, int[] thatDims, int[] outDims, int rowCounts, int perRowSize)
    {
        string thisShape = string.Join("x", thisDims);
        string thatShape = string.Join("x", thatDims);
        string outShape = string.Join("x", outDims);

        string operationKey = $"[{thisShape}] * [{thatShape}] -> [{outShape}], RowCounts={rowCounts}, Size/PerRow={perRowSize}";

        // 如果这是一个新的唯一操作，则添加到集合中
        if (uniqueOperations.Add(operationKey))
        {
            Console.WriteLine($"{operationKey}");
        }
    }

    public delegate float AggregateFunction(float acc, float value);
    public int Argmax(int thisOffset, int size)
    {
        if (gpu)
        {
            // 获取指定区间的切片
            var region = this.Values.tensor.narrow(0, thisOffset, size);

            // 使用 argmax 找到最大值的索引
            var maxIndex = region.argmax().item<long>();
            // 返回全局索引（加上偏移量）
            return (int)maxIndex + thisOffset;
        }
        else
        {
            System.Diagnostics.Debug.Assert(size > 0);
            int maxIndex = thisOffset;
            float maxValue = this.Values[maxIndex];
            int endIndex = thisOffset + size;
            for (int i = thisOffset; i < endIndex; ++i)
            {
                float f = this.Values[i];
                if (f > maxValue)
                {
                    maxValue = f;
                    maxIndex = i;
                }
            }
            return maxIndex;
        }
    }

    public int Argmax() => Argmax(0, Size);

    public static bool DebugForParallel = true;

    #region matmul

    public void MatmulInplace(FloatTensor self, FloatTensor that, int rowCounts, int perRowSize, [CallerLineNumber] int? line = null)
    {
        MatmulCore(self, that, this, rowCounts, perRowSize, line);
    }
    public void Matmul(FloatTensor that, FloatTensor output, int rowCounts, int perRowSize, [CallerLineNumber] int? line = null)
    {
        MatmulCore(this, that, output, rowCounts, perRowSize, line);
    }
    public static void MatmulCore(FloatTensor self, FloatTensor that, FloatTensor output, int rowCounts, int perRowSize, [CallerLineNumber] int? line = null)
    {
        if (gpu)
        {
            // 成功
            var selfReshaped = self.Values.tensor.view(rowCounts, perRowSize);
            var thatReshaped = that.Values.tensor;//.view(-1, perRowSize).t(); // 转置以便进行矩阵乘法

            // 执行矩阵乘法
            var result = torch.matmul(selfReshaped, thatReshaped);

            // 将结果复制到输出 tensor
            //output.copy_(result.view(-1));
            output.Values.CopyFromTensor(result);
        }
        else
        {
            if (DebugForParallel)
            {
                Parallel.For(0, rowCounts,
                    i => output.Values[i] =
                        Dot(self, i * perRowSize, that, 0, perRowSize, line.ToString())
                );
            }
            else
            {
                for (int i = 0; i < rowCounts; i++)
                {
                    output.Values[i] =
                        Dot(self, i * perRowSize, that, 0, perRowSize, line.ToString());
                }
            }
        }
    }
    #endregion

    public void RMSNormInPlace(FloatTensor inTensor, FloatTensor weight, int size, float eps)
    {
        if (gpu)
        {
            // 确保输入张量的大小正确
            var input = inTensor.Values.tensor.narrow(0, 0, size);
            var w = weight.Values.tensor.narrow(0, 0, size);

            // 计算平方和的均值
            var mean_square = input.pow(2).mean();

            // 添加 eps 并取平方根的倒数
            var inv_rms = torch.rsqrt(mean_square + eps);

            // 归一化并应用权重
            this.Values.tensor.narrow(0, 0, size).copy_(input * inv_rms * w);
        }
        else
        {
            FloatTensor outTensor = this;
            int vectorSize = Vector<float>.Count;

            // Calculate sum of squares
            Vector<float> sumVector = Vector<float>.Zero;
            for (int i = 0; i < size; i += vectorSize)
            {
                Vector<float> vec = inTensor.Values.CreateVector(i);
                sumVector += vec * vec;
            }
            float sumOfSquares = Vector.Sum(sumVector);

            sumOfSquares /= size;
            sumOfSquares += eps;
            float scale = 1.0f / MathF.Sqrt(sumOfSquares);

            // Normalize and scale
            Vector<float> scaleVector = new Vector<float>(scale);
            for (int i = 0; i < size; i += vectorSize)
            {
                Vector<float> inVector = inTensor.Values.CreateVector(i);
                Vector<float> weightVector = weight.Values.CreateVector(i);
                Vector<float> outVector = weightVector * (scaleVector * inVector);
                //outVector.CopyTo(outTensor.Values.values, i);
                outTensor.Values.CopyFromVector(outVector, i);
            }
        }
    }
}