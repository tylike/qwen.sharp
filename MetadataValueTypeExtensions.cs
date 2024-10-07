public static class MetadataValueTypeExtensions
{
    private static readonly int[] ByteSizes = new int[]
    {
        1,  // UINT8
        1,  // INT8
        2,  // UINT16
        2,  // INT16
        4,  // UINT32
        4,  // INT32
        4,  // FLOAT32
        1,  // BOOL
        -8, // STRING
        -8, // ARRAY
        8,  // UINT64
        8,  // INT64
        8   // FLOAT64
    };

    public static int ByteSize(this MetadataValueType type)
    {
        return ByteSizes[(int)type];
    }

    public static MetadataValueType FromIndex(int index)
    {
        if (index < 0 || index >= ByteSizes.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(index), "Invalid MetadataValueType index");
        }
        return (MetadataValueType)index;
    }
}
