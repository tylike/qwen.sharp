using System.Numerics;
using System.Runtime.CompilerServices;

using System.Diagnostics;
using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Buffers;
using System;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics;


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
        this.Values = values;
        ColCount = Entry.Dimensions[0];
        rank = Entry.Dimensions.Length;
        if (Entry.Dimensions.Length == 2)
        {
            RowCount = Entry.Dimensions[1];
        }
        else if (Entry.Dimensions.Length == 3)
        {

        }
        float1D = Values;
        ConvertToHalf();
        CreateRowViews();
    }

    private void CreateRowViews()
    {
        var trows = new Memory<float>[RowCount];
        for (int i = 0; i < RowCount; i++)
        {
            trows[i] = float1D.Slice(i * ColCount, ColCount);
        }
        rows = new Memory<Memory<float>>(trows);
    }


    public Memory<float> float1D;
    Memory<Memory<float>> rows;

    //float[] _values;
    public float[] Values;//{ get => _values;  }
    public FloatTensor(GGMLTensorEntry entry)
    {
        this.Entry = entry;
    }
    public Span<float> GetSpan()
    {
        return this.float1D.Span;
    }
    public Span<float> GetRow(int rowIndex)
    {
        return rows.Span[rowIndex].Span;
    }

    public Span<float> GetFloatSpan(int offset, int length)
    {
        return float1D.Span.Slice(offset, length);
    }

    //return float1D.Span.Slice(offset, length);
    //Span<float> span = null;
    //if (rank == 1)
    //{
    //    span = float1D.Span;//.Slice(offset, length);// new Span<float>(floats, offset, length);
    //}
    //else
    //{
    //    var row = offset / colCount;
    //    span = rows[row].Span;
    //}
    //var y = offset % colCount;
    //if (y == 0 && length == colCount)
    //    return span;
    //return span.Slice(y,length);

    public abstract float[] GetFloats(int offset, int length);
    public GGMLTensorEntry Entry { get; set; }
    public abstract int Size { get; }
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
    public virtual float Dot(int thisOffset, FloatTensor that, int thatOffset, int size, string callerInfo) => Dot(this, thisOffset, that, thatOffset, size, callerInfo);

    //public static float Dot(FloatTensor a, int thisOffset, FloatTensor b, int thatOffset, int size)
    //{
    //    //return DotCore(a, thisOffset, b, thatOffset, size);
    //    var rst = TensorOperationCache<double>.GetCachedResult(a.float1D.Slice(thisOffset,size), b.float1D.Slice(thatOffset,size), () =>
    //    {
    //        return new float[] { DotCore(a, thisOffset, b, thatOffset, size) };
    //    });
    //    return rst.First();
    //}

    private static readonly TCache<float> dotCache = new TCache<float>();

    public static float Dot(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size, string callerInfo)
    {
        return DotCore(self, thisOffset, that, thatOffset, size, callerInfo);
        //return dotCache.GetOrCompute(self.float1D.Slice(thisOffset,SampleSize), that.float1D.Slice(thatOffset,SampleSize), size, size, () => DotCore(self, thisOffset, that, thatOffset, size, callerInfo));
    }
    public static float[] FastConcatenate(float f1, Span<float> slice1, Span<float> slice2)
    {
        int totalLength = 2 + slice1.Length + slice2.Length;
        float[] rentedArray = ArrayPool<float>.Shared.Rent(totalLength);

        rentedArray[0] = f1;
        rentedArray[1] = f1;
        slice1.CopyTo(rentedArray.AsSpan(2));
        slice2.CopyTo(rentedArray.AsSpan(2 + slice1.Length));

        float[] result = new float[totalLength];
        Array.Copy(rentedArray, result, totalLength);

        ArrayPool<float>.Shared.Return(rentedArray);
        return result;
    }
    public sbyte[] Int8Values { get; private set; }
    public float Int8Scale { get; private set; }

    public Half[] HalfValues { get; private set; }

    // ... 其他现有的字段和方法 ...

    public void ConvertToHalf()
    {
        HalfValues = new Half[Values.Length];
        for (int i = 0; i < Values.Length; i++)
        {
            HalfValues[i] = FloatToHalfWithClamp( Values[i]);
        }
    }
    public static Half FloatToHalfWithClamp(float value)
    {
        if (float.IsNaN(value))
            return Half.NaN;
        else if (value > (float)Half.MaxValue)
            return Half.MaxValue;
        else if (value < (float)Half.MinValue)
            return Half.MinValue;
        else
            return (Half)value;
    }

    static int SByteVectorSize = Vector<sbyte>.Count;

    //static int halfVectorSize = Vector<System.Half>.Count;

    /*public static float DotCore(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size, string callerInfo)
    {
        float sum = 0.0f;

        for (int i = 0; i < size; i++)
        {
            Half a = self.HalfValues[thisOffset + i];
            Half b = that.HalfValues[thatOffset + i];
            sum += (float)(a * b);
        }

        return sum;
    }*/

    public void LoadToGPU() { }

    private static sbyte[] ConvertToInt8(float[] input, int offset, int count, float scale)
    {
        sbyte[] result = new sbyte[count];
        for (int i = 0; i < count; i++)
        {
            result[i] = (sbyte)Math.Clamp(input[offset + i] * scale, sbyte.MinValue, sbyte.MaxValue);
        }
        return result;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DotCore(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size, string callerInfo)
    {
        if (!Avx512F.IsSupported)
        {
            throw new NotSupportedException("AVX-512 is not supported on this hardware.");
        }

        Vector512<float> sumVector = Vector512<float>.Zero;
        int vectorSize = Vector512<float>.Count; // 16 for float

        for (int i = 0; i < size; i += vectorSize)
        {
            Vector512<float> v1 = Vector512.Create(self.Values, thisOffset + i);
            Vector512<float> v2 = Vector512.Create(that.Values, thatOffset + i);
            sumVector = Avx512F.Add(sumVector, Avx512F.Multiply(v1, v2));
        }

        // 使用 AVX-512 指令一次性计算 16 个元素的和
        return Vector512.Sum(sumVector);
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DotCoreAVX(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size, string callerInfo)
    {        
        Vector<float> sumVector = Vector<float>.Zero;

        for (int i = 0; i < size; i += vectorSize)
        {
            Vector<float> v1 = new Vector<float>(self.Values, thisOffset + i);
            Vector<float> v2 = new Vector<float>(that.Values, thatOffset + i);
            sumVector += v1 * v2;
        }

        // 使用 SIMD 指令一次性计算 vectorSize 个元素的和
        return Vector.Sum(sumVector);        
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

    //LogUniqueDimensions(this.Entry.Dimensions, that.Entry.Dimensions, @out.Entry.Dimensions, dim0, size);
    //public void Matmul(FloatTensor that, FloatTensor @out, int dim0, int size) => Parallel.For(0, dim0, i => @out.Values[i] = Dot(i * size, that, 0, size));
    private const int GPU_THRESHOLD = 1_000;

    public delegate float AggregateFunction(float acc, float value);
    public int Argmax(int thisOffset, int size)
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

    public int Argmax() => Argmax(0, Size);

    private static MatmulDelegate matmulMethod;
    public static bool DebugForParallel = true;
    //private static void InitializeComputeMethods()
    //{
    //    if (IsGPUAvailable() && GPU_THRESHOLD > 0)
    //    {
    //        matmulMethod = GPUMatmul;
    //    }
    //    else
    //    {
    //        matmulMethod = CPUMatmul;
    //        cpuDotProduct = Dot;
    //    }
    //}

    #region matmul
    //[MethodImpl(MethodImplOptions.AggressiveInlining)]
    //public void Matmul(FloatTensor that, FloatTensor @out, int rowCounts, int perRowSize) => CPUMatmul(this, that, @out, rowCounts, perRowSize);

    static FloatTensor()
    {
        //InitializeComputeMethods();
    }
    public static bool IsGPUAvailable() => false;

    //public static void CPUMatmul(FloatTensor a, FloatTensor b, FloatTensor @out, int rows, int cols)
    //{
    //    var found = true;
    //    var rst = TensorOperationCache<float>.GetCachedResult(a.float1D , b.float1D, () =>
    //    {
    //        found = false;
    //        CPUMatmulCore(a, b, @out, rows, cols);
    //        var temp = new float[rows];
    //        @out.Values.CopyTo(temp, 0);
    //        return temp;
    //    });
    //    if (found)
    //    {
    //        rst.CopyTo(@out.Values, 0);
    //    }
    //}


    private static readonly CustomConcurrentDictionary monitorInfos = new();

    public const int SampleSize = 10; // 采样的元素数量，可以根据需要调整

    //public static void SaveMonitorInfoToCsv(string filePath)
    //{

    //    using (var writer = new StreamWriter(filePath))
    //    {
    //        writer.WriteLine("CallSite,RowCounts,PerRowSize,SelfSample,ThatSample,Count");

    //        foreach (var info in monitorInfos.Values.Where(i => i.Count > 1))
    //        {
    //            string selfSampleStr = string.Join("|", info.SelfSample);
    //            string thatSampleStr = string.Join("|", info.ThatSample);

    //            writer.WriteLine($"{info.CallSite},{info.RowCounts},{info.PerRowSize},\"{selfSampleStr}\",\"{thatSampleStr}\",{info.Count}");
    //        }
    //    }
    //}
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
        //FloatTensor self,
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

    private static void GPUMatmul(FloatTensor self, FloatTensor that, FloatTensor output, int rowCounts, int perRowSize)
    {
        throw new NotImplementedException();
        //GPU.Instance.Matmul(self, that, output.Values, rowCounts, perRowSize);
    }
    #endregion

    public void RMSNormInPlace(FloatTensor inTensor, FloatTensor weight, int size, float eps)
    {
        FloatTensor outTensor = this;
        int vectorSize = Vector<float>.Count;
        int vectorizedSize = size - (size % vectorSize);

        // Calculate sum of squares
        Vector<float> sumVector = Vector<float>.Zero;
        for (int i = 0; i < vectorizedSize; i += vectorSize)
        {
            Vector<float> vec = new Vector<float>(inTensor.Values, i);
            sumVector += vec * vec;
        }
        float sumOfSquares = Vector.Sum(sumVector);

        // Handle remaining elements
        for (int i = vectorizedSize; i < size; i++)
        {
            float xi = inTensor.Values[i];
            sumOfSquares += xi * xi;
        }

        sumOfSquares /= size;
        sumOfSquares += eps;
        float scale = 1.0f / MathF.Sqrt(sumOfSquares);

        // Normalize and scale
        Vector<float> scaleVector = new Vector<float>(scale);
        Vector<float> outVector, inVector, weightVector;

        for (int i = 0; i < vectorizedSize; i += vectorSize)
        {
            inVector = new Vector<float>(inTensor.Values, i);
            weightVector = new Vector<float>(weight.Values, i);
            outVector = weightVector * (scaleVector * inVector);
            outVector.CopyTo(outTensor.Values, i);
        }

        // Handle remaining elements
        for (int i = vectorizedSize; i < size; i++)
        {
            outTensor.Values[i] = weight.Values[i] * (scale * inTensor.Values[i]);
        }
    }


}

public delegate float DotProductDelegate(FloatTensor self, int thisOffset, FloatTensor that, int thatOffset, int size, string callerInfo);

public delegate void MatmulDelegate(FloatTensor self, FloatTensor that, FloatTensor output, int rowCounts, int perRowSize);
