using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Runtime;
using System.Diagnostics;

public class GPU : IDisposable
{
    public static GPU Instance { get; set; } = new GPU();

    private Context context;
    public Accelerator accelerator;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int> kernel;
    private Dictionary<(int, int), MemoryBuffer1D<float, Stride1D.Dense>> cachedMatrixBuffers;
    private Dictionary<int, MemoryBuffer1D<float, Stride1D.Dense>> cachedVectorBuffers;
    private Dictionary<int, MemoryBuffer1D<float, Stride1D.Dense>> cachedResultBuffers;

    private const int BLOCK_SIZE = 4096; // 可以根据您的 GPU 特性调整

    public GPU(int deviceIndex = 2)
    {
        this.context = Context.Create(builder => builder.Default().EnableAlgorithms());

        var devices = context.Devices;
        Console.WriteLine("Available devices:");
        for (int i = 0; i < devices.Length; i++)
        {
            Console.WriteLine($"{i}: {devices[i].Name}");
        }

        if (deviceIndex >= 0 && deviceIndex < devices.Length)
        {
            this.accelerator = devices[deviceIndex].CreateAccelerator(context);
            Console.WriteLine($"Using device: {devices[deviceIndex].Name}");
        }
        else
        {
            this.accelerator = this.context.GetPreferredDevice(preferCPU: false)
                                          .CreateAccelerator(this.context);
            Console.WriteLine($"Automatically selected device: {this.accelerator.Name}");
        }

        this.kernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>(OptimizedMatrixVectorMultiplyKernel);

        this.dotKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, int, ArrayView<float>, int, ArrayView<float>, int>(DotKernel);

        // 编译内核
        multiHeadAttentionKernel = accelerator.LoadAutoGroupedStreamKernel<Index2D, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int, int, int, int, float>(MultiHeadAttentionKernel);

        this.cachedMatrixBuffers = new Dictionary<(int, int), MemoryBuffer1D<float, Stride1D.Dense>>();
        this.cachedVectorBuffers = new Dictionary<int, MemoryBuffer1D<float, Stride1D.Dense>>();
        this.cachedResultBuffers = new Dictionary<int, MemoryBuffer1D<float, Stride1D.Dense>>();


    }

    public void Dispose()
    {
        foreach (var buffer in cachedMatrixBuffers.Values)
            buffer.Dispose();
        foreach (var buffer in cachedVectorBuffers.Values)
            buffer.Dispose();
        foreach (var buffer in cachedResultBuffers.Values)
            buffer.Dispose();

        accelerator?.Dispose();
        context?.Dispose();
    }

    public void Matmul(FloatTensor self, FloatTensor that, float[] result, int rows, int cols)
    {
        MemoryBuffer1D<float, Stride1D.Dense> matrixBuffer;
        if (self.gpuData != null)
        {
            matrixBuffer = self.gpuData;
        }
        else
        {
            var matrix = self.Values;
            matrixBuffer = GetOrCreateBuffer(cachedMatrixBuffers, (rows, cols), matrix);
            matrixBuffer.CopyFromCPU(matrix);
        }

        MemoryBuffer1D<float, Stride1D.Dense> vectorBuffer;
        if (that.gpuData != null)
        {
            vectorBuffer = that.gpuData;
        }
        else
        {
            vectorBuffer = GetOrCreateBuffer(cachedVectorBuffers, cols, that.Values);
            vectorBuffer.CopyFromCPU(that.Values);
        }
        var resultBuffer = GetOrCreateBuffer(cachedResultBuffers, rows, null);
        Matmul(rows, cols, matrixBuffer, vectorBuffer, resultBuffer);
        resultBuffer.CopyToCPU(result);
    }

    private void Matmul(int rows, int cols, MemoryBuffer1D<float, Stride1D.Dense> matrixBuffer, MemoryBuffer1D<float, Stride1D.Dense> vectorBuffer, MemoryBuffer1D<float, Stride1D.Dense> resultBuffer)
    {
        var sw = Stopwatch.StartNew();
        //accelerator.Synchronize();

        kernel(rows, matrixBuffer.View, vectorBuffer.View, resultBuffer.View, rows, cols);

        //accelerator.Synchronize();
        sw.Stop();
        //Debug.WriteLine($"matmul:{rows},{cols} = {sw.ElapsedMilliseconds}");
    }

    private MemoryBuffer1D<float, Stride1D.Dense> GetOrCreateBuffer<TKey>(
        Dictionary<TKey, MemoryBuffer1D<float, Stride1D.Dense>> cache,
        TKey key,
        float[] data)
    {
        if (!cache.TryGetValue(key, out var buffer))
        {
            int length = key switch
            {
                ValueTuple<int, int> tuple => tuple.Item1 * tuple.Item2,
                int intKey => intKey,
                _ => data?.Length ?? throw new ArgumentException("Invalid key type", nameof(key))
            };

            buffer = accelerator.Allocate1D<float>(length);
            cache[key] = buffer;
        }

        return buffer;
    }

    private static void OptimizedMatrixVectorMultiplyKernel(
        Index1D index,
        ArrayView<float> matrix,
        ArrayView<float> vector,
        ArrayView<float> result,
        int rows,
        int cols)
    {
        int row = index;
        if (row < rows)
        {
            float sum = 0.0f;
            int baseIndex = row * cols;
            for (int col = 0; col < cols; col += BLOCK_SIZE)
            {
                int endCol = Math.Min(col + BLOCK_SIZE, cols);
                for (int i = col; i < endCol; ++i)
                {
                    sum += matrix[baseIndex + i] * vector[i];
                }
            }
            result[row] = sum;
        }
    }

    public virtual float Dot(FloatTensor thisTensor, int thisOffset, FloatTensor that, int thatOffset, int size)
    {
        MemoryBuffer1D<float, Stride1D.Dense> thisBuffer;
        MemoryBuffer1D<float, Stride1D.Dense> thatBuffer;

        // 处理 this 向量
        if (thisTensor.gpuData != null)
        {
            thisBuffer = thisTensor.gpuData;
        }
        else
        {
            thisBuffer = GetOrCreateBuffer(cachedVectorBuffers, thisTensor.Values.Length, thisTensor.Values);
            thisBuffer.CopyFromCPU(thisTensor.Values);
        }

        // 处理 that 向量
        if (that.gpuData != null)
        {
            thatBuffer = that.gpuData;
        }
        else
        {
            thatBuffer = GetOrCreateBuffer(cachedVectorBuffers, that.Values.Length, that.Values);
            thatBuffer.CopyFromCPU(that.Values);
        }

        var resultBuffer = accelerator.Allocate1D<float>(1);

        accelerator.Synchronize();
        var sw = Stopwatch.StartNew();

        dotKernel(size, thisBuffer.View, thisOffset, thatBuffer.View, thatOffset, resultBuffer.View, size);

        accelerator.Synchronize();
        sw.Stop();
        //Debug.WriteLine($"GPU Dot:{size} = {sw.ElapsedMilliseconds}ms");

        float[] result = new float[1];
        resultBuffer.CopyToCPU(result);
        resultBuffer.Dispose();

        return result[0];
    }

    private Action<Index1D, ArrayView<float>, int ,ArrayView<float>,int , ArrayView<float>,int> dotKernel;

    private static void DotKernel(
        Index1D index,
        ArrayView<float> vector1,
        int offset1,
        ArrayView<float> vector2,
        int offset2,
        ArrayView<float> result,
        int size)
    {
        int globalIndex = index.X;

        float sum = 0.0f;
        for (int i = globalIndex; i < size; i += BLOCK_SIZE) // 假设使用32个线程
        {
            int idx1 = offset1 + i;
            int idx2 = offset2 + i;
            if (idx1 < vector1.Length && idx2 < vector2.Length)
            {
                sum += vector1[idx1] * vector2[idx2];
            }
        }

        // 使用原子操作来累加结果
        Atomic.Add(ref result[0], sum);
    }


        public void ComputeMultiHeadAttention(FloatTensor q, FloatTensor keyCache, FloatTensor valueCache, FloatTensor attention, FloatTensor xb, int numHeads, int headSize, int contextLength, int kvDim, int position, float sqrtHeadSize)
        {
            // 准备输入数据
            var qBuffer = accelerator.Allocate1D(q.Values);
            var keyCacheBuffer = accelerator.Allocate1D(keyCache.Values);
            var valueCacheBuffer = accelerator.Allocate1D(valueCache.Values);
            var attentionBuffer = accelerator.Allocate1D(attention.Values);
            var xbBuffer = accelerator.Allocate1D(xb.Values);

            // 执行内核
            multiHeadAttentionKernel(new Index2D(numHeads, position + 1),
                qBuffer.View, keyCacheBuffer.View, valueCacheBuffer.View, attentionBuffer.View, xbBuffer.View,
                headSize, contextLength, kvDim, position, numHeads, sqrtHeadSize);

            // 将结果复制回 CPU
            attentionBuffer.CopyToCPU(attention.Values);
            xbBuffer.CopyToCPU(xb.Values);

            // 释放资源
            qBuffer.Dispose();
            keyCacheBuffer.Dispose();
            valueCacheBuffer.Dispose();
            attentionBuffer.Dispose();
            xbBuffer.Dispose();
        }

    //[GroupShared] private static float[] sharedMemory;

    private enum MapOperation
    {
        Exp,
        // 添加其他操作如果需要
    }

    private static void MultiHeadAttentionKernel(
        Index2D index,
        ArrayView<float> q,
        ArrayView<float> keyCache,
        ArrayView<float> valueCache,
        ArrayView<float> attention,
        ArrayView<float> xb,
        int headSize,
        int contextLength,
        int kvDim,
        int position,
        int numHeads,
        float sqrtHeadSize)
    {
        int h = index.X;  // 头索引
        int t = index.Y;  // 时间步索引

        if (h >= numHeads || t > position) return;

        int qOffset = h * headSize;
        int attOffset = h * contextLength;
        int kvMul = numHeads / (kvDim / headSize);

        // 计算注意力分数
        int keyCacheOffset = t * kvDim + (h / kvMul) * headSize;
        float score = 0;
        for (int i = 0; i < headSize; i++)
        {
            score += q[qOffset + i] * keyCache[keyCacheOffset + i];
        }
        score /= sqrtHeadSize;
        attention[attOffset + t] = score;

        Group.Barrier();

        // 在每个头的第一个时间步执行 Softmax
        if (t == 0)
        {
            SoftmaxInPlace(attention, attOffset, position + 1);
        }

        Group.Barrier();

        // 计算加权值
        int xbOffset = h * headSize;
        int vOffset = t * kvDim + (h / kvMul) * headSize;
        float a = attention[attOffset + t];

        SaxpyInPlace(xb, xbOffset, valueCache, vOffset, headSize, a);
    }

    private static void SaxpyInPlace(ArrayView<float> x, int xOffset, ArrayView<float> y, int yOffset, int size, float a)
    {
        for (int i = 0; i < size; i++)
        {
            Atomic.Add(ref x[xOffset + i], a * y[yOffset + i]);
        }
    }

    private static void SoftmaxInPlace(ArrayView<float> x, int offset, int size)
    {
        float maxVal = Max(x, offset, size);
        MapInPlace(x, offset, size, MapOperation.Exp, maxVal);
        float sum = Sum(x, offset, size);
        if (sum != 0)
        {
            DivideInPlace(x, offset, size, sum);
        }
    }

    private static void MapInPlace(ArrayView<float> x, int offset, int size, MapOperation operation, float param = 0)
    {
        for (int i = 0; i < size; i++)
        {
            switch (operation)
            {
                case MapOperation.Exp:
                    x[offset + i] = XMath.Exp(x[offset + i] - param);
                    break;
                    // 添加其他 case 如果需要
            }
        }
    }

    private static float Max(ArrayView<float> x, int offset, int size)
    {
        float maxVal = float.NegativeInfinity;
        for (int i = 0; i < size; i++)
        {
            maxVal = Math.Max(maxVal, x[offset + i]);
        }
        return maxVal;
    }

    private static float Sum(ArrayView<float> x, int offset, int size)
    {
        float sum = 0;
        for (int i = 0; i < size; i++)
        {
            sum += x[offset + i];
        }
        return sum;
    }

    private static void DivideInPlace(ArrayView<float> x, int offset, int size, float divisor)
    {
        for (int i = 0; i < size; i++)
        {
            x[offset + i] /= divisor;
        }
    }

    // 安全的指数函数实现

    private Action<Index2D, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int, int, int, int, float> multiHeadAttentionKernel;

    





}