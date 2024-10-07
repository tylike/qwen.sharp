// See https://aka.ms/new-console-template for more information
using System.Diagnostics;
// See https://aka.ms/new-console-template for more information
using System;
using System.Diagnostics;
public enum GGMLTypeOld : uint
{
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    I8 = 16,
    I16 = 17,
    I32 = 18,
    COUNT,
}
public enum GGMLType
{
    F32,
    F16,
    Q4_0,
    Q4_1,
    UNSUPPORTED_Q4_2,
    UNSUPPORTED_Q4_3,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    I8,
    I16,
    I32
}

public static class GGMLTypeHelper
{
    public const int QK_K = 256; // or 64?

    private static readonly int[] TypeSizes = new int[]
    {
        sizeof(float),
        2, // Assuming Float16.BYTES is 2
        2 + 16 * sizeof(byte),
        2 * 2 + 16 * sizeof(byte),
        int.MaxValue,
        int.MaxValue,
        int.MaxValue,
        int.MaxValue,
        2 + 32 * sizeof(byte),
        32 * sizeof(byte) + 2 * sizeof(float),
        int.MaxValue,
        int.MaxValue,
        2 * 2 + ((QK_K / 16) / 8 * 6) + QK_K / 2,
        2 * 2 + ((QK_K / 16) / 8 * 6) + QK_K / 8 + QK_K / 2,
        QK_K / 2 + QK_K / 4 + QK_K / 16 + 2,
        int.MaxValue,
        sizeof(byte),
        sizeof(short),
        sizeof(int)
    };

    private static readonly int[] BlockSizes = new int[]
    {
        1, 1, 32, 32,
        1, 1,
        1, 1, 32, 32, 1, 1, QK_K, QK_K, QK_K, 1, 1, 1, 1
    };

    public static int GetTypeSize(this GGMLType type)
    {
        return TypeSizes[(int)type];
    }

    public static int GetBlockSize(this GGMLType type)
    {
        return BlockSizes[(int)type];
    }

    public static GGMLType FromId(int id)
    {
        if (!Enum.IsDefined(typeof(GGMLType), id))
        {
            throw new ArgumentOutOfRangeException(nameof(id), "Invalid GGMLType id");
        }
        return (GGMLType)id;
    }

    public static long ByteSizeFor(this GGMLType type, int numberOfElements)
    {
        long t = numberOfElements * (long)type.GetTypeSize();
        Debug.Assert(t % type.GetBlockSize() == 0);
        return t / type.GetBlockSize();
    }

    private static bool IsPowerOf2(int n)
    {
        return n > 0 && (n & (n - 1)) == 0;
    }

    static GGMLTypeHelper()
    {
        for (int i = 0; i < BlockSizes.Length; i++)
        {
            Debug.Assert(BlockSizes[i] > 0);
            Debug.Assert(TypeSizes[i] > 0);
            Debug.Assert(IsPowerOf2(BlockSizes[i]));
        }
    }
}