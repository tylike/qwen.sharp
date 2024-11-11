using System.Diagnostics;
using System.Text;

public class GGUF : IDisposable
{
    public const uint GGUF_MAGIC = 0x46554747; // "GGUF" in ASCII
    public const int GGUF_VERSION = 3;
    public const int DEFAULT_ALIGNMENT = 32; // must be a power of 2

    public int Alignment { get; private set; }
    public uint Magic { get; private set; }
    public uint Version { get; private set; }
    public ulong TensorCount { get; private set; }
    public ulong MetadataKVCount { get; private set; }
    public Metadata Metadata { get; private set; }
    public Dictionary<string, GGUFTensorInfo> TensorInfos { get; } = new();
    public Dictionary<string, GGMLTensorEntry> Tensors { get; private set; }

    private BinaryReader _reader;

    private GGUF() { }

    public static GGUF LoadModel(string filePath)
    {
        var gguf = new GGUF();
        using (var fileStream = new FileStream(filePath, FileMode.Open, FileAccess.Read))
        using (gguf._reader = new BinaryReader(fileStream, Encoding.UTF8, leaveOpen: true))
        {
            gguf.ReadHeader();
            gguf.ReadMetadata();
            gguf.ReadTensorInfos();
            gguf.AlignAndSetTensorDataOffset(fileStream);
            gguf.ReadTensorData(fileStream);
        }
        return gguf;
    }

    private void ReadHeader()
    {
        Magic = _reader.ReadUInt32();
        if (Magic != GGUF_MAGIC)
        {
            throw new InvalidDataException($"Invalid magic number: 0x{Magic:X8}, expected: 0x{GGUF_MAGIC:X8}");
        }

        Version = _reader.ReadUInt32();
        if (Version != GGUF_VERSION)
        {
            throw new InvalidDataException($"Unsupported version: {Version}, expected: {GGUF_VERSION}");
        }

        TensorCount = _reader.ReadUInt64();
        MetadataKVCount = _reader.ReadUInt64();
    }

    private void ReadMetadata()
    {
        Metadata = new Metadata();
        for (ulong i = 0; i < MetadataKVCount; i++)
        {
            string key = ReadString();
            object value = ReadMetadataValue();
            Metadata.Add(key, value);
        }
    }

    private void ReadTensorInfos()
    {
        for (uint i = 0; i < TensorCount; ++i)
        {
            var info = ReadTensorInfo();
            Debug.Assert(!TensorInfos.ContainsKey(info.name));
            TensorInfos.Add(info.name, info);
        }
    }

    private void AlignAndSetTensorDataOffset(FileStream fileStream)
    {
        Alignment = GetAlignment();
        long padding = Alignment - (fileStream.Position % Alignment);
        fileStream.Seek(padding, SeekOrigin.Current);
    }

    private void ReadTensorData(FileStream fileStream)
    {
        long tensorDataOffset = fileStream.Position;
        Tensors = new Dictionary<string, GGMLTensorEntry>(TensorInfos.Count);

        foreach (var entry in TensorInfos)
        {
            var ti = entry.Value;
            int numberOfElements = (int)ti.dimensions.Aggregate(1L, (a, b) => a * b);
            int sizeInBytes = checked((int)ti.ggmlType.ByteSizeFor(numberOfElements));

            byte[] data = new byte[sizeInBytes];
            fileStream.Seek(tensorDataOffset + ti.offset, SeekOrigin.Begin);

            int bytesRead = fileStream.Read(data, 0, sizeInBytes);
            if (bytesRead != sizeInBytes)
            {
                throw new IOException($"Failed to read complete tensor data for {ti.name}. Expected {sizeInBytes} bytes, but read {bytesRead}.");
            }

            Tensors[ti.name] = new GGMLTensorEntry(ti.name, ti.ggmlType, ti.dimensions, data) { Info = ti };

            Console.WriteLine($"Tensor:{ti.name}-{ti.ggmlType}");
        }
    }

    private string ReadString()
    {
        ulong length = _reader.ReadUInt64();
        if (length > int.MaxValue)
        {
            throw new InvalidDataException($"String too long: {length} bytes");
        }
        return Encoding.UTF8.GetString(_reader.ReadBytes((int)length));
    }

    private object ReadMetadataValue()
    {
        MetadataValueType valueType = (MetadataValueType)_reader.ReadUInt32();
        if (!Enum.IsDefined(typeof(MetadataValueType), (int)valueType))
        {
            throw new InvalidDataException($"Invalid metadata value type: {valueType}");
        }
        return ReadMetadataValueOfType(valueType);
    }

    private object[] ReadArray()
    {
        MetadataValueType elementType = (MetadataValueType)_reader.ReadUInt32();
        if (!Enum.IsDefined(typeof(MetadataValueType), (int)elementType))
        {
            throw new InvalidDataException($"Invalid array element type: {elementType}");
        }
        int length = checked((int)_reader.ReadUInt64());
        var array = new object[length];
        for (var i = 0; i < length; i++)
        {
            array[i] = ReadMetadataValueOfType(elementType);
        }
        return array;
    }

    private object ReadMetadataValueOfType(MetadataValueType valueType)
    {
        switch (valueType)
        {
            case MetadataValueType.UINT8: return _reader.ReadByte();
            case MetadataValueType.INT8: return _reader.ReadSByte();
            case MetadataValueType.UINT16: return _reader.ReadUInt16();
            case MetadataValueType.INT16: return _reader.ReadInt16();
            case MetadataValueType.UINT32: return _reader.ReadUInt32();
            case MetadataValueType.INT32: return _reader.ReadInt32();
            case MetadataValueType.FLOAT32: return _reader.ReadSingle();
            case MetadataValueType.BOOL: return _reader.ReadBoolean();
            case MetadataValueType.STRING: return ReadString();
            case MetadataValueType.ARRAY: return ReadArray();
            case MetadataValueType.UINT64: return _reader.ReadUInt64();
            case MetadataValueType.INT64: return _reader.ReadInt64();
            case MetadataValueType.FLOAT64: return _reader.ReadDouble();
            default: throw new InvalidDataException($"Unsupported metadata value type: {valueType}");
        }
    }

    private GGUFTensorInfo ReadTensorInfo()
    {
        string name = ReadString();
        Debug.Assert(name.Length <= 64);

        uint nDimensions = _reader.ReadUInt32();
        Debug.Assert(nDimensions <= 4);

        int[] dimensions = new int[nDimensions];
        for (int i = 0; i < nDimensions; ++i)
        {
            dimensions[i] = checked((int)_reader.ReadUInt64());
        }

        GGMLType ggmlType = GGMLTypeHelper.FromId(_reader.ReadInt32());
        long offset = _reader.ReadInt64();
        //Debug.Assert(offset % Alignment == 0);

        return new GGUFTensorInfo(name, dimensions, ggmlType, offset);
    }

    private int GetAlignment()
    {
        if (Alignment == 0)
        {
            Alignment = Metadata.TryGetValue("general.alignment", out object value)
                ? Convert.ToInt32(value)
                : DEFAULT_ALIGNMENT;
        }

        Debug.Assert(BitCount(Alignment) == 1, "alignment must be a power of two");
        return Alignment;
    }

    private static int BitCount(int i)
    {
        i = i - ((i >> 1) & 0x55555555);
        i = (i & 0x33333333) + ((i >> 2) & 0x33333333);
        i = (i + (i >> 4)) & 0x0f0f0f0f;
        i = i + (i >> 8);
        i = i + (i >> 16);
        return i & 0x3f;
    }

    public void Dispose()
    {
        _reader?.Dispose();
    }
}