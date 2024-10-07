// See https://aka.ms/new-console-template for more information
using System.Text;
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Reflection.PortableExecutable;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using LLama.Native;
using System.Numerics;
//var t = GGUF.LoadModel(@"D:\model\Meta-Llama-3.1-8B-Instruct-Q8_0.gguf");"D:\movie\Meta-Llama-3.1-8B-Instruct-Q8_0.gguf"
var q8 = @"d:\model\qwen2.5-0.5b-instruct-q8_0.gguf";
Console.WriteLine($"vector<int>.count:{Vector<short>.Count}");
//var q8 = @"D:\model\qwen1_5-1_8b-chat-q8_0.gguf";

Vector<float> sum = Vector<float>.Zero;
var t = 0f;
Vector<float> a1 = new Vector<float>(new[]{ 1f,1,1,1,1,1,1,1 });
for (int i = 0; i < 10; i++)
{
    t += Vector.Dot(a1, a1);
}

#region 量化测试
//var ctx = new ggml_context();
//Ggml.quantize_fns[ggml_type.GGML_TYPE_Q8_0].dequantize_row_q()

//var floats = new List<float>();
//for (int i = 0; i < 100; i++)
//{
//    floats.Add((float)i);
//}

//// 计算所需的字节数并分配内存
//int requiredBytes = Q8_0FloatTensor.CalculateRequiredBytes(floats.Count);
//var bytes = new Memory<byte>(new byte[requiredBytes]);

//// 量化数据
//Q8_0FloatTensor.Quantize(floats.ToArray(), bytes);

//var tensor = new Q8_0FloatTensor(100, bytes);
//var tst = tensor.GetAllFloats(); 
#endregion

CheckInstructions();
//TensorOperationCache<float>.KeySizes = 10;
//TensorOperationCache<double>.KeySizes = 20;

FloatTensor.DebugForParallel = true;

Llama3.Main(new[] { "-m", q8 });

//FloatTensor.SaveMonitorInfoToCsv(@"d:\matmul_monitor_info.csv");

Console.WriteLine("完成!");
var x = 0;
for (int i = 0; i < 1000000000; i++)
{
    x = calc(x);
}

[MethodImpl(MethodImplOptions.AggressiveInlining)]
int calc(int i)
{
    return i / 2;
}
static void CheckAndPrint(string instructionSet, bool isSupported)
{
    Console.WriteLine($"{instructionSet}: {(isSupported ? "是" : "否")}");
}

static void CheckInstructions()
{
    Console.WriteLine("AVX指令集支持状态:");

    CheckAndPrint("AVX", Avx.IsSupported);
    CheckAndPrint("AVX2", Avx2.IsSupported);
    CheckAndPrint("AVX-512 Foundation (AVX-512F)", Avx512F.IsSupported);
    CheckAndPrint("AVX-512 Byte and Word Instructions (AVX-512BW)", Avx512BW.IsSupported);
    CheckAndPrint("AVX-512 Conflict Detection Instructions (AVX-512CD)", Avx512CD.IsSupported);
    CheckAndPrint("AVX-512 Doubleword and Quadword Instructions (AVX-512DQ)", Avx512DQ.IsSupported);

    CheckAndPrint("AvxVnni", AvxVnni.IsSupported);
    CheckAndPrint("Avx512Vbmi", Avx512Vbmi.IsSupported);


    //CheckAndPrint("AVX-512 Exponential and Reciprocal Instructions (AVX-512ER)", Avx512ER.IsSupported);

    //CheckAndPrint("AVX-512 Prefetch Instructions (AVX-512PF)", Avx512PF.IsSupported);
    //CheckAndPrint("AVX-512 Vector Byte Manipulation Instructions (AVX-512VBMI)", Avx512VBMI.IsSupported);
    //CheckAndPrint("AVX-512 Vector Length Extensions (AVX-512VL)", Avx512VL.IsSupported);

    // 添加一些较新的AVX-512变体，这些可能在某些系统上不被识别
    //CheckAndPrint("AVX-512 Integer Fused Multiply Add (AVX-512IFMA)", Avx512Ifma.IsSupported);
    //CheckAndPrint("AVX-512 Vector Neural Network Instructions (AVX-512VNNI)", Avx512Vnni.IsSupported);
    //CheckAndPrint("AVX-512 Bit Algorithms (AVX-512BITALG)", Avx512BitAlg.IsSupported);
    //CheckAndPrint("AVX-512 Vector Byte Manipulation Instructions 2 (AVX-512VBMI2)", Avx512Vbmi2.IsSupported);

}