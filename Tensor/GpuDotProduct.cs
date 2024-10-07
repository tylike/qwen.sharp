using ILGPU.Runtime;
using ILGPU;

public class GpuDotProduct
{
    private static Accelerator accelerator;
    private static Action<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, long> dotProductKernel;

    public GpuDotProduct(float[] buffer)
    {
        if (aBuffer != null)
        {
            this.aBuffer.Dispose();
            this.aBuffer = null;
        }
        this.aBuffer = accelerator.Allocate1D(buffer);

    }

    static GpuDotProduct()
    {
        // 初始化 ILGPU 上下文和加速器
        Context context = Context.CreateDefault();
        accelerator = context.GetPreferredDevice(preferCPU: false)
                             .CreateAccelerator(context);
        dotProductKernel = accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<float>, ArrayView<float>, ArrayView<float>, long>(DotProductKernel);



    }

    MemoryBuffer1D<float, Stride1D.Dense> aBuffer;
    public float DotProduct(int thisOffset, GpuDotProduct that, int thatOffset, int thatDim)
    {
        //if (this.aBuffer.Length != that.aBuffer.Length)
        //    throw new ArgumentException("Arrays must be of equal length");

        var length = thatDim;
        var inputA = this.aBuffer.View.SubView(thisOffset, thatDim);
        var inputB = that.aBuffer.View.SubView(thatOffset, thatDim);

        // 分配设备内存
        using var deviceResult = accelerator.Allocate1D<float>(1);

        // 加载并运行内核
        dotProductKernel(1, inputA, inputB, deviceResult.View, (int)length);

        // 同步并获取结果
        accelerator.Synchronize();
        return deviceResult.GetAsArray1D()[0];
    }

    private static void DotProductKernel(
        Index1D index,
        ArrayView<float> a,
        ArrayView<float> b,
        ArrayView<float> result,
        long length)
    {
        float sum = 0;
        for (long i = 0; i < length; i++)
        {
            sum += a[i] * b[i];
        }
        result[0] = sum;
    }

    static Action<
            Index2D,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>,
            int, int, int> matVecMulKernel;

    public static void Matmul(FloatTensor tA, FloatTensor tB, FloatTensor tC)
    {
        int M, N, K;
        tA.LoadToGPU();
        tB.LoadToGPU();


        // 确定 M, N, K 的值
        if (tA.Entry.Dimensions[0] == tB.Entry.Dimensions[0])
        {
            // 情况如 [896,128] * [896] -> [128] 或 [K,M] * [K] -> [M]
            M = tA.Entry.Dimensions[1];
            K = tA.Entry.Dimensions[0];
            N = 1;
        }
        else if (tA.Entry.Dimensions[1] == tB.Entry.Dimensions[0])
        {
            // 常规矩阵乘法情况 [M,K] * [K,N] -> [M,N] 或 [M,K] * [K] -> [M]
            M = tA.Entry.Dimensions[0];
            K = tA.Entry.Dimensions[1];
            N = tB.Entry.Dimensions.Length == 1 ? 1 : tB.Entry.Dimensions[1];
        }
        else
        {
            throw new ArgumentException("Matrix dimensions are not compatible for multiplication");
        }

        // 检查输出张量的维度是否正确
        if (tC.Entry.Dimensions[0] != M || (tC.Entry.Dimensions.Length > 1 && tC.Entry.Dimensions[1] != N))
        {
            throw new ArgumentException("Output tensor dimensions are incorrect");
        }

        // 定义块大小
        int BLOCK_SIZE = 16;

        // 计算网格维度
        int gridX = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
        int gridY = (M + BLOCK_SIZE - 1) / BLOCK_SIZE;

        // 确保网格维度不超过最大值
        gridX = Math.Min(gridX, 65535);
        gridY = Math.Min(gridY, 65535);

        var kernel = accelerator.LoadAutoGroupedStreamKernel<
            Index2D,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>,
            ArrayView1D<float, Stride1D.Dense>,
            int, int, int, int, int, byte>(MatmulKernel);

        kernel(new Index2D(gridX, gridY),
               tA.gpu.aBuffer.View,
               tB.gpu.aBuffer.View,
               tC.gpu.aBuffer.View,
               M, N, K, BLOCK_SIZE,
               gridX * BLOCK_SIZE,
               (byte)(tA.Entry.Dimensions[0] == tB.Entry.Dimensions[0] ? 1 : 0));

        accelerator.Synchronize();

        //float[] gpuResult = tC.gpu.aBuffer.GetAsArray1D();
        //Console.WriteLine("GPU buffer content (first 10 elements):");
        //for (int i = 0; i < Math.Min(10, gpuResult.Length); i++)
        //{
        //    Console.WriteLine($"[{i}]: {gpuResult[i]}");
        //}

        // 将结果从 GPU 复制回 CPU
        try
        {
            if (tC.gpu.aBuffer.Length != tC.Size)
            {
                throw new InvalidOperationException($"GPU buffer size ({tC.gpu.aBuffer.Length}) does not match tensor size ({tC.Size})");
            }

            tC.gpu.aBuffer.CopyToCPU(tC.Values);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error copying data from GPU to CPU: {ex.Message}");
            Console.WriteLine($"tC.Size: {tC.Size}, tC.gpu.aBuffer.Length: {tC.gpu.aBuffer.Length}");
            Console.WriteLine($"tC dimensions: {string.Join(", ", tC.Entry.Dimensions)}");
            // 可能需要在这里添加更多的诊断信息
            throw;
        }
    }

    private static void MatmulKernel(
        Index2D index,
        ArrayView1D<float, Stride1D.Dense> a,
        ArrayView1D<float, Stride1D.Dense> b,
        ArrayView1D<float, Stride1D.Dense> c,
        int M, int N, int K,
        int BLOCK_SIZE,
        int width,
        byte isTransposed)
    {
        int row = index.Y * BLOCK_SIZE + index.X / (width / BLOCK_SIZE);
        int col = index.X % (width / BLOCK_SIZE);

        if (row < M && col < N)
        {
            float sum = 0.0f;
            for (int i = 0; i < K; ++i)
            {
                if (isTransposed == 1)
                {
                    // [K,M] * [K] -> [M] 的情况
                    sum += a[i * M + row] * b[i];
                }
                else if (N == 1)
                {
                    // [M,K] * [K] -> [M] 的情况
                    sum += a[row * K + i] * b[i];
                }
                else
                {
                    // 常规矩阵乘法情况 [M,K] * [K,N] -> [M,N]
                    sum += a[row * K + i] * b[i * N + col];
                }
            }
            c[row * N + col] = sum;
        }
    }

    public static void Dispose()
    {
        accelerator?.Dispose();
    }
}