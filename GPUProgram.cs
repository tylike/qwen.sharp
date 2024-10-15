using System;
using System.Text;
using TorchSharp;
using static TorchSharp.torch;

class GPUProgram
{
    static int headCount = 4;
    static int contextLength = 8;
    static int headSize = 6;
    static int layerCount = 5;
    static Tensor KeyCache;
    static Tensor indices;
    static Tensor calc(int layerIndex, int position)
    {
        var seqLen = position + 1;
        var K = torch.empty(new long[] { seqLen, headCount, headSize }, dtype: ScalarType.Int32);
        for (int t = 0; t < seqLen; t++)
        {
            var kSlice = KeyCache[layerIndex, t].index_select(0, indices).view(headCount, headSize);
            K[t].copy_(kSlice);
        }
        return K;
    }
    static Tensor calcBatch(int layerIndex, int position)
    {
        var seqLen = position + 1;
        var K = KeyCache[layerIndex].narrow(0, 0, seqLen)
            .index_select(1, indices)
            .view(seqLen, headCount, headSize);
        return K;
    }

    static string[] KeyCacheNames = ["层", "位置", "数据"];
    static string[] IndicesNames = ["头序号", "数据"];
    public static void MainX()
    {
        // 初始化 KeyCache 为可预测的模式
        KeyCache = torch.zeros(new long[] { layerCount, contextLength, headSize * 2 }, dtype: torch.int32);
        for (int l = 1; l <= layerCount; l++)
        {
            for (int c = 1; c <= contextLength; c++)
            {
                for (int h = 1; h <= headSize * 2; h++)
                {
                    KeyCache[l - 1, c - 1, h - 1] = l * 1000 + c * 100 + h;
                }
            }
        }
        Console.WriteLine("KeyCache:=========================================================");
        PrintTensor(KeyCache, "KeyCache", 0, KeyCacheNames);


        Console.WriteLine("Indices:=========================================================");
        // 设置 indices
        int[] id = [
            0,1,2,3,4,5,
            0,1,2,3,4,5,
            6,7,8,9,10,11,
            6,7,8,9,10,11
        ];

        var temp = torch.tensor(id).reshape(4, 6);
        PrintTensor(temp, "索引", 0, IndicesNames);
        indices = temp.view(-1);

        Console.WriteLine("结果:=========================================================");
        var stringCount = 4;
        //headCount, headSize, seqLen
        string[] resultNames = ["字符", "层", "头"];

        var x1 = calc(0, 0);
        PrintTensor(x1, $"K[层=1+++++++", 0, resultNames);
        var x2 = calc(0, 1);
        PrintTensor(x2, $"K[层=1+++++++", 0, resultNames);

        var x3 = calcBatch(0, 0);
        var x4 = calcBatch(0, 1);

        // 检查两个结果是否相等
        void areEqual(Tensor t1, Tensor t2)
        {
            var areEqual = torch.all(t1.eq(t2)).item<bool>();
            Console.WriteLine($"Results are equal: {areEqual}");
        }
        areEqual(x1, x3);
        areEqual(x2, x4);
        Console.WriteLine();
        //for (int p = 0; p < stringCount; p++)
        //{
        //    Console.WriteLine($"处理第{p}个字符--------------");
        //    for (int i = 0; i < layerCount; i++)
        //    {
        //        var x = calc(i, p);
        //        PrintTensor(x, $"K[层={i}/{layerCount}]+++++++", 0, resultNames);
        //    }
        //}
    }
    static void PrintTensor(Tensor tensor, string name, int index, string[] names)
    {
        Console.WriteLine($"{name}形状: {string.Join(", ", tensor.shape)}");
        Console.WriteLine($"{name}内容:");

        switch (tensor.dim())
        {
            case 1:
                PrintTensor1D(tensor);
                break;
            case 2:
                PrintTensor2D(tensor, index, names);
                break;
            case 3:
                PrintTensor3D(tensor, index, names);
                break;
            default:
                Console.WriteLine("张量维度 > 3，打印第一个切片");
                PrintTensor(tensor[0], name + "[0]", index, names);
                break;
        }
        Console.WriteLine();
    }

    static void PrintTensor1D(Tensor tensor, int index = 0)
    {
        for (int i = 0; i < tensor.shape[0]; i++)
        {
            Console.Write($"{tensor[i].item<int>():D3} ");
        }
        Console.WriteLine();
    }

    static void PrintTensor2D(Tensor tensor, int index, string[] names)
    {
        for (int i = 0; i < tensor.shape[0]; i++)
        {
            Console.Write($"{names[index]}-{i + 1}:");
            for (int j = 0; j < tensor.shape[1]; j++)
            {
                Console.Write($"{tensor[i, j].item<int>():D3} ");
            }
            Console.WriteLine();
        }
    }

    static void PrintTensor3D(Tensor tensor, int index, string[] names)
    {
        for (int i = 0; i < tensor.shape[0]; i++)
        {
            Console.WriteLine($"{names[index]} - [{i + 1}]:");
            PrintTensor2D(tensor[i], index + 1, names);
            Console.WriteLine();
        }
    }
}