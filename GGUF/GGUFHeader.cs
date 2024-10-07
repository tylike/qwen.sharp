using System.Text;

public class GGUFHeader
{
    public const uint GGUF_MAGIC = 0x46554747; // "GGUF" in ASCII
    public const int GGUF_VERSION = 3; // 或 3，取决于您的文件版本

    public static int DEFAULT_ALIGNMENT = 32; // must be a power of 2

    public int Alignment { get; set; }

    public uint Magic { get; private set; }
    public uint Version { get; private set; }
    public ulong TensorCount { get; private set; }
    public ulong MetadataKVCount { get; private set; }

    public static GGUFHeader ReadFrom(string filePath)
    {
        using (var fileStream = new FileStream(filePath, FileMode.Open, FileAccess.Read))
        using (var reader = new BinaryReader(fileStream, Encoding.UTF8, leaveOpen: true))
        {
            return ReadFrom(reader);
        }
    }

    public static GGUFHeader ReadFrom(BinaryReader reader)
    {
        var header = new GGUFHeader();

        // 读取魔数
        header.Magic = reader.ReadUInt32();
        Console.WriteLine($"Magic: 0x{header.Magic:X8}");
        if (header.Magic != GGUF_MAGIC)
        {
            throw new InvalidDataException($"Invalid magic number: 0x{header.Magic:X8}, expected: 0x{GGUF_MAGIC:X8}");
        }

        // 读取版本
        header.Version = reader.ReadUInt32();
        Console.WriteLine($"Version: {header.Version}");
        if (header.Version != GGUF_VERSION)
        {
            throw new InvalidDataException($"Unsupported version: {header.Version}, expected: {GGUF_VERSION}");
        }

        // 读取张量数量
        header.TensorCount = (uint)reader.ReadInt64();
        Console.WriteLine($"Tensor Count: {header.TensorCount}");

        //// 读取元数据键值对数量
        header.MetadataKVCount = reader.ReadUInt64();
        Console.WriteLine($"Metadata KV Count: {header.MetadataKVCount}");

        return header;
    }
}
