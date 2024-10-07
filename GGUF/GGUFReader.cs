using System.Text;
using System.Diagnostics;
using System.IO.MemoryMappedFiles;
public class GGUFReader : IDisposable
{
    private BinaryReader _reader;
    public GGUFHeader Header { get; private set; }

    public GGUFReader(BinaryReader reader)
    {
        //var fileStream = new FileStream(filePath, FileMode.Open, FileAccess.Read);
        _reader = reader;// new BinaryReader(fileStream, Encoding.UTF8, leaveOpen: true);
        Header = GGUFHeader.ReadFrom(_reader);
    }

    public string ReadString()
    {
        ulong length = _reader.ReadUInt64();
        //Console.WriteLine($"String length: {length}");
        if (length > int.MaxValue)
        {
            throw new InvalidDataException($"String too long: {length} bytes");
        }
        byte[] bytes = _reader.ReadBytes((int)length);
        return Encoding.UTF8.GetString(bytes);
    }

    public Dictionary<string, object> ReadMetadata(int MetadataKVCount)
    {
        var metadata = new Dictionary<string, object>();
        for (var i = 0; i < MetadataKVCount; i++)
        {
            string key = ReadString();
            object value = ReadMetadataValue();
            metadata[key] = value;
            Console.WriteLine($"Metadata: {key} = {value}");
        }
        return metadata;
    }

    private object ReadMetadataValue()
    {
        uint typeValue = _reader.ReadUInt32();
        if (!Enum.IsDefined(typeof(MetadataValueType), (int)typeValue))
        {
            throw new InvalidDataException($"Invalid metadata value type: {typeValue}");
        }
        MetadataValueType valueType = (MetadataValueType)typeValue;

        switch (valueType)
        {
            case MetadataValueType.UINT8:
                return _reader.ReadByte();
            case MetadataValueType.INT8:
                return _reader.ReadSByte();
            case MetadataValueType.UINT16:
                return _reader.ReadUInt16();
            case MetadataValueType.INT16:
                return _reader.ReadInt16();
            case MetadataValueType.UINT32:
                return _reader.ReadUInt32();
            case MetadataValueType.INT32:
                return _reader.ReadInt32();
            case MetadataValueType.FLOAT32:
                return _reader.ReadSingle();
            case MetadataValueType.BOOL:
                return _reader.ReadBoolean();
            case MetadataValueType.STRING:
                return ReadString();
            case MetadataValueType.ARRAY:
                return ReadArray();
            case MetadataValueType.UINT64:
                return _reader.ReadUInt64();
            case MetadataValueType.INT64:
                return _reader.ReadInt64();
            case MetadataValueType.FLOAT64:
                return _reader.ReadDouble();
            default:
                throw new InvalidDataException($"Unsupported metadata value type: {valueType}");
        }
    }

    private object[] ReadArray()
    {
        uint elementTypeValue = _reader.ReadUInt32();
        if (!Enum.IsDefined(typeof(MetadataValueType), (int)elementTypeValue))
        {
            throw new InvalidDataException($"Invalid array element type: {elementTypeValue}");
        }
        MetadataValueType elementType = (MetadataValueType)elementTypeValue;

        var length = (int)_reader.ReadUInt64();
        if (length > int.MaxValue)
        {
            throw new InvalidDataException($"Array too long: {length} elements");
        }

        object[] array = new object[length];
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
            case MetadataValueType.UINT8:
                return _reader.ReadByte();
            case MetadataValueType.INT8:
                return _reader.ReadSByte();
            case MetadataValueType.UINT16:
                return _reader.ReadUInt16();
            case MetadataValueType.INT16:
                return _reader.ReadInt16();
            case MetadataValueType.UINT32:
                return _reader.ReadUInt32();
            case MetadataValueType.INT32:
                return _reader.ReadInt32();
            case MetadataValueType.FLOAT32:
                return _reader.ReadSingle();
            case MetadataValueType.BOOL:
                return _reader.ReadBoolean();
            case MetadataValueType.STRING:
                return ReadString();
            case MetadataValueType.ARRAY:
                return ReadArrayOfType(valueType);
            case MetadataValueType.UINT64:
                return _reader.ReadUInt64();
            case MetadataValueType.INT64:
                return _reader.ReadInt64();
            case MetadataValueType.FLOAT64:
                return _reader.ReadDouble();
            default:
                throw new InvalidDataException($"Unsupported metadata value type: {valueType}");
        }
    }

    private object[] ReadArrayOfType(MetadataValueType elementType)
    {
        var length = (int)_reader.ReadUInt64();
        if (length > int.MaxValue)
        {
            throw new InvalidDataException($"Array too long: {length} elements");
        }

        object[] array = new object[length];
        for (int i = 0; i < length; i++)
        {
            array[i] = ReadMetadataValueOfType(elementType);
        }
        return array;
    }

    public void Dispose()
    {
        _reader?.Dispose();
    }

    public GGUFTensorInfo ReadTensorInfo(Metadata metadata)
    {
        // 张量的名称。它是一个标准的GGUF字符串，但长度不能超过64字节。
        string name = ReadString(); // gguf_string_t name;
        Debug.Assert(name.Length <= 64);

        // 张量的维度数量。
        // 目前最多为4，但将来可能会改变。
        var nDimensions = _reader.ReadUInt32();// ReadInt32(); // uint32_t n_dimensions;
        Debug.Assert(nDimensions <= 4);

        // 张量的各个维度。
        int[] dimensions = new int[nDimensions]; // uint64_t dimensions[n_dimensions];
        for (int i = 0; i < nDimensions; ++i)
        {
            dimensions[i] = (int)_reader.ReadUInt64();
        }

        // 张量的类型。
        GGMLType ggmlType = ReadGGMLType(); // ggml_type type;

        // 张量数据在文件中的偏移量（以字节为单位）。
        // 这个偏移量是相对于`tensor_data`的，而不是相对于文件开始的，
        // 这样可以使写入文件更容易。
        // 读取器应考虑将此偏移量暴露为相对于文件开始的偏移量，以便更容易读取数据。
        // 必须是`ALIGNMENT`的倍数。
        long offset = _reader.ReadInt64(); // uint64_t offset;
        Debug.Assert(offset % GetAlignment(metadata) == 0);

        return new GGUFTensorInfo(name, dimensions, ggmlType, offset);
    }
    public int GetAlignment(Metadata metadata)
    {
        if (Header.Alignment != 0)
        {
            return Header.Alignment;
        }

        if (metadata.TryGetValue("general.alignment", out object value))
        {
            Header.Alignment = Convert.ToInt32(value);
        }
        else
        {
            Header.Alignment = GGUFHeader.DEFAULT_ALIGNMENT;
        }

        Debug.Assert(BitCount(Header.Alignment) == 1, "alignment must be a power of two");
        return Header.Alignment;
    }

    public static int BitCount(int i)
    {
        i = i - ((i >> 1) & 0x55555555);
        i = (i & 0x33333333) + ((i >> 2) & 0x33333333);
        i = (i + (i >> 4)) & 0x0f0f0f0f;
        i = i + (i >> 8);
        i = i + (i >> 16);
        return i & 0x3f;
    }
    private GGMLType ReadGGMLType()
    {
        int ggmlTypeId = _reader.ReadInt32(); // ggml_type type;
        return GGMLTypeHelper.FromId(ggmlTypeId);
    }

    //public Dictionary<string, GGMLTensorEntry> ReadTensors(Dictionary<string,GGUFTensorInfo> tensorInfos)
    //{
    //    //var tensors = new Dictionary<string, GGMLTensorEntry>();
    //    //new MemoryMappedFile()
    //    //foreach (var entry in tensorInfos)
    //    //{
    //    //    var ti = entry.Value;
    //    //    int numberOfElements = (int)ti.dimensions.Aggregate(1L, (a, b) => a * b);
    //    //    int sizeInBytes = checked((int)ti.ggmlType.ByteSizeFor(numberOfElements));

    //    //    using (var accessor = mmf.CreateViewAccessor(tensorDataOffset + ti.Offset, sizeInBytes, MemoryMappedFileAccess.Read))
    //    //    {
    //    //        var tensor = new GGMLTensorEntry(ti.name, ti.ggmlType, ti.dimensions, accessor);
    //    //        tensors.Add(ti.name, tensor);
    //    //    }
    //    //}

    //    //for (int i = 0; i < (int)Header.TensorCount; i++)
    //    //{
    //    //    string name = ReadString();
    //    //    Debug.Assert(name.Length <= 64);
    //    //    int dimensionCount = _reader.ReadInt32();
    //    //    Debug.Assert(dimensionCount <= 4);
    //    //    int[] dimensions = new int[dimensionCount];
    //    //    for (int j = 0; j < dimensionCount; j++)
    //    //    {
    //    //        dimensions[j] = (int)_reader.ReadInt64();
    //    //    }

    //    //    int ggmlTypeId = (int)_reader.ReadUInt32();
    //    //    GGMLType ggmlType = (GGMLType)ggmlTypeId;
    //    //    if (!Enum.IsDefined(typeof(GGMLType), ggmlTypeId))
    //    //    {
    //    //        throw new Exception("没有定义的ggml type");
    //    //    }

    //    //    long offset = _reader.ReadInt64();
    //    //    Debug.Assert(offset % Header.Alignment == 0);

    //    //    long length = CalculateTensorLength(ggmlType, dimensions);

    //    //    long currentPosition = _reader.BaseStream.Position;
    //    //    _reader.BaseStream.Seek(offset, SeekOrigin.Begin);
    //    //    byte[] data = _reader.ReadBytes((int)length);
    //    //    _reader.BaseStream.Seek(currentPosition, SeekOrigin.Begin);

    //    //    tensors[name] = new GGMLTensorEntry(name, ggmlType, dimensions, data);
    //    //}

    //    return tensors;
    //}

    private long CalculateTensorLength(GGMLType type, int[] dimensions)
    {
        long elementsCount = dimensions.Aggregate(1L, (acc, dim) => acc * dim);
        return type switch
        {
            GGMLType.F32 => elementsCount * 4,
            GGMLType.F16 => elementsCount * 2,
            GGMLType.Q4_0 or GGMLType.Q4_1 => ((elementsCount + 31) / 32) * (2 + 16), // 每32个元素一个块，每块18字节
            GGMLType.Q8_0 => ((elementsCount + 31) / 32) * (2 + 32), // 每32个元素一个块，每块34字节,
            _ => throw new NotImplementedException($"Unsupported GGML type: {type}")
        };
    }

}
