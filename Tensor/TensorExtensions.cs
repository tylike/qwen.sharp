using ILGPU.Runtime;
using ILGPU;

public static class TensorExtensions
{
    private static Accelerator accelerator;
    private static MemoryBuffer2D<float, Stride2D.DenseX> gpuWeights;
    private static MemoryBuffer1D<float, Stride1D.Dense> gpuStateXB;
    private static MemoryBuffer1D<float, Stride1D.Dense> gpuStateQ;

    static TensorExtensions()
    {
        // 初始化ILGPU上下文和加速器
        Context context = Context.Create(builder => builder.Default().AllAccelerators());
        accelerator = context.GetPreferredDevice(preferCPU: false)
                             .CreateAccelerator(context);
    }

    public static void MatrixVectorMultiplyGPU(this FloatTensor weights, FloatTensor stateXB, FloatTensor stateQ)
    {
        int dim = weights.Entry.Dimensions[0];
        if (dim != weights.Entry.Dimensions[1] || dim != stateXB.Entry.Dimensions[0] || dim != stateQ.Entry.Dimensions[0])
        {
            throw new ArgumentException("Incompatible tensor dimensions");
        }

        InitializeGPU(dim);

        float[,] weightsArray = weights.ToArray2D();

        float[] stateXBArray = stateXB.ToArray();
        float[] stateQArray = new float[dim];

        gpuWeights.CopyFromCPU(weightsArray);
        gpuStateXB.CopyFromCPU(stateXBArray);

        int workGroupSize = 256; // 针对2070S优化的工作组大小
        int globalSize = (dim + workGroupSize - 1) / workGroupSize * workGroupSize;

        using (var stream = accelerator.CreateStream())
        {
            gpuKernel(new Index1D(globalSize), gpuWeights.View, gpuStateXB.View, gpuStateQ.View, dim);
            stream.Synchronize();
        }

        gpuStateQ.CopyToCPU(stateQArray);
        for (int i = 0; i < dim; i++)
        {
            stateQ.SetFloat(i, stateQArray[i]);
        }
    }

    private static void InitializeGPU(int dim)
    {
        if (gpuWeights == null || gpuWeights.Extent.X < dim)
        {
            gpuWeights?.Dispose();
            gpuStateXB?.Dispose();
            gpuStateQ?.Dispose();

            gpuWeights = accelerator.Allocate2DDenseX<float>(new Index2D(dim, dim));
            gpuStateXB = accelerator.Allocate1D<float>(dim);
            gpuStateQ = accelerator.Allocate1D<float>(dim);
        }

        if (gpuKernel == null)
        {
            gpuKernel = accelerator.LoadAutoGroupedStreamKernel
                <Index1D, ArrayView2D<float, Stride2D.DenseX>, ArrayView<float>, ArrayView<float>, int>
                (MatrixVectorMultiplyKernel);
        }
    }
    private static Action<Index1D, ArrayView2D<float, Stride2D.DenseX>, ArrayView<float>, ArrayView<float>, int> gpuKernel;

    private static void MatrixVectorMultiplyKernel(
        Index1D index,
        ArrayView2D<float, Stride2D.DenseX> weights,
        ArrayView<float> stateXB,
        ArrayView<float> stateQ,
        int dim)
    {
        int row = index.X;
        if (row < dim)
        {
            float sum = 0.0f;
            for (int col = 0; col < dim; col++)
            {
                sum += weights[row, col] * stateXB[col];
            }
            stateQ[row] = sum;
        }
    }

    // 在应用程序退出时调用此方法来释放资源
    public static void CleanupGPU()
    {
        gpuWeights?.Dispose();
        gpuStateXB?.Dispose();
        gpuStateQ?.Dispose();
        accelerator?.Dispose();
    }
}