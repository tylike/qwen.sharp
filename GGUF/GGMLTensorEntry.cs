public class GGMLTensorEntry
{
    public string Name { get; }
    public GGMLType Type { get; }
    public int[] Dimensions { get; }
    public byte[] Data { get; }
    public GGUFTensorInfo Info { get; set; }
    public int GetSize()
    {
        int size = 1;
        foreach (int dim in Dimensions)
        {
            if (dim == 0)
            {
                // 如果任何一个维度是 0，张量的大小就是 0
                throw new Exception("有0就错了!");
                return 0;
            }
            size *= dim;
        }
        return size;
    }

    public GGMLTensorEntry(string name, GGMLType type, int[] dimensions, byte[] data)
    {
        Name = name;
        Type = type;
        Dimensions = dimensions;
        Data = data;
    }
}
