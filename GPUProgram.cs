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

    static Tensor calc(int layerIndex, int seqLen)
    {
        var K = torch.empty(new long[] { headCount, headSize, seqLen }, dtype: ScalarType.Int32);
        for (int t = 0; t < seqLen; t++)
        {
            var kSlice = KeyCache[layerIndex, t].index_select(0, indices).view(headCount, headSize);
            K.select(2, t).copy_(kSlice);
        }
        return K;
    }
    static void MainX(string[] args)
    {
        // 初始化 KeyCache 为可预测的模式
        KeyCache = torch.zeros(new long[] { layerCount, contextLength, headSize * 2 }, dtype: torch.int32);
        for (int l = 0; l < layerCount; l++)
        {
            for (int c = 0; c < contextLength; c++)
            {
                for (int h = 0; h < headSize * 2; h++)
                {
                    KeyCache[l, c, h] = l * 1000 + c * 100 + h;
                }
            }
        }

        PrintTensor(KeyCache, "KeyCache");

        // 设置 indices
        int[] id = [
            0,1,2,3,4,5,
            0,1,2,3,4,5,
            6,7,8,9,10,11,
            6,7,8,9,10,11
        ];
        var temp = torch.tensor(id).reshape(4, 6);

        PrintTensor(temp, "索引");
        indices = temp.view(-1);

        var stringCount = 4;

        for (int i = 0; i < layerCount; i++)
        {
            var x = calc(i, stringCount);
            PrintTensor(x, $"K[layerIndex={i}]");
        }
    }
    static void PrintTensor(Tensor tensor, string name = "张量")
    {
        Console.WriteLine($"{name}形状: {string.Join(", ", tensor.shape)}");
        Console.WriteLine($"{name}内容:");

        switch (tensor.dim())
        {
            case 1:
                PrintTensor1D(tensor);
                break;
            case 2:
                PrintTensor2D(tensor);
                break;
            case 3:
                PrintTensor3D(tensor);
                break;
            default:
                Console.WriteLine("张量维度 > 3，打印第一个切片");
                PrintTensor(tensor[0], name + "[0]");
                break;
        }
        Console.WriteLine();
    }

    static void PrintTensor1D(Tensor tensor)
    {
        for (int i = 0; i < tensor.shape[0]; i++)
        {
            Console.Write($"{tensor[i].item<int>():D3} ");
        }
        Console.WriteLine();
    }

    static void PrintTensor2D(Tensor tensor)
    {
        for (int i = 0; i < tensor.shape[0]; i++)
        {
            for (int j = 0; j < tensor.shape[1]; j++)
            {
                Console.Write($"{tensor[i, j].item<int>():D3} ");
            }
            Console.WriteLine();
        }
    }

    static void PrintTensor3D(Tensor tensor)
    {

        for (int i = 0; i < tensor.shape[0]; i++)
        {
            //Console.WriteLine($"{name} - [{i}]:");
            PrintTensor2D(tensor[i]);
            Console.WriteLine();
        }
    }
}