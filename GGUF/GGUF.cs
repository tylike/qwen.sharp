using Microsoft.VisualBasic.FileIO;
using System.Diagnostics;
using System.IO.MemoryMappedFiles;
using System.Text;

public class GGUF
{
    public GGUFHeader Header { get; private set; }
    public Metadata Metadata { get; private set; }

    public Dictionary<string, GGUFTensorInfo> TensorInfos { get; } = new();
    public Dictionary<string, GGMLTensorEntry> Tensors { get; private set; }

    public static GGUF LoadModel(string filePath)
    {
        using (var fileStream = new FileStream(filePath, FileMode.Open, FileAccess.Read))
        using (var reader = new BinaryReader(fileStream, Encoding.UTF8, leaveOpen: true))
        {
            var gguf = new GGUF();
            var ggufReader = new GGUFReader(reader);
            gguf.Header = ggufReader.Header;
            gguf.Metadata = new Metadata();
            var objs = ggufReader.ReadMetadata((int)gguf.Header.MetadataKVCount);
            foreach (var item in objs)
            {
                gguf.Metadata.Add(item.Key, item.Value);
            }

            for (uint i = 0; i < gguf.Header.TensorCount; ++i)
            {
                var info = ggufReader.ReadTensorInfo(gguf.Metadata);
                Debug.Assert(!gguf.TensorInfos.ContainsKey(info.name));
                gguf.TensorInfos.Add(info.name, info);
            }

            // Padding to the nearest multiple of `ALIGNMENT`.
            // uint8_t _padding[ALIGNMENT - (sizeof(header + tensor_infos) % ALIGNMENT)];
            //long _padding = -fileChannel.position() & (ALIGNMENT - 1);
            var alignment = ggufReader.GetAlignment(gguf.Metadata);
            long _padding = alignment - (fileStream.Position % alignment);
            fileStream.Seek(_padding, SeekOrigin.Current);

            // 记录张量数据的起始位置
            var tensorDataOffset = fileStream.Position;

            // 创建内存映射文件

            var tensorEntries = new Dictionary<string, GGMLTensorEntry>(gguf.TensorInfos.Count);

            foreach (var entry in gguf.TensorInfos)
            {
                var ti = entry.Value;
                int numberOfElements = (int)ti.dimensions.Aggregate(1L, (a, b) => a * b);
                int sizeInBytes = checked((int)ti.ggmlType.ByteSizeFor(numberOfElements));

                byte[] data = new byte[sizeInBytes];
                var pos = tensorDataOffset + ti.offset;
                fileStream.Seek(pos, SeekOrigin.Begin);


                int bytesRead = fileStream.Read(data, 0, sizeInBytes);
                //Debug.WriteLine($"{ti.name} {pos}:{sizeInBytes}-{bytesRead}");

                if (bytesRead != sizeInBytes)
                {
                    throw new IOException($"Failed to read complete tensor data for {ti.name}. Expected {sizeInBytes} bytes, but read {bytesRead}.");
                }
                //if (ti.name.IndexOf("emb") > -1)
                //{
                //    Debug.WriteLine(string.Join(" ", data.Take(1000)));
                //}
                tensorEntries[ti.name] = new GGMLTensorEntry(ti.name, ti.ggmlType, ti.dimensions, data) { Info = ti };
            }
            gguf.Tensors = tensorEntries;
            return gguf;
        }
    }


    public static FloatBuffer ToFloatBuffer(GGMLTensorEntry tensorEntry)
    {
        // 获取张量数据
        byte[] data = tensorEntry.Data;

        // 确保张量类型为 F32（浮点数）
        if (tensorEntry.Type != GGMLType.F32)
        {
            throw new InvalidDataException($"Tensor {tensorEntry.Name} is not of type F32.");
        }

        // 创建一个 float 数组来存储转换后的数据
        int floatCount = data.Length / sizeof(float);
        float[] floatData = new float[floatCount];

        // 将 byte[] 转换为 float[]
        Buffer.BlockCopy(data, 0, floatData, 0, data.Length);

        // 返回包装后的 FloatBuffer
        return FloatBuffer.FromArray(floatData);
    }
    public static FloatTensor LoadQuantized(GGMLTensorEntry entry)
    {
        var shape = entry.Dimensions;
        var ByteBuffer = entry.Data;
        GGMLType ggmlType = entry.Type;
        Debug.Assert(entry.Data.Length == ggmlType.ByteSizeFor(FloatTensor.NumberOfElements(shape)));
        var data = ConvertToLittleEndian(ByteBuffer);
        FloatTensor rst;
        switch (ggmlType)
        {
            case GGMLType.F32: rst = new F32FloatTensor(FloatTensor.NumberOfElements(shape), data, entry); break;
            case GGMLType.Q8_0: rst = new Q8_0FloatTensor(FloatTensor.NumberOfElements(shape), data, entry); break;
            case GGMLType.Q4_0: rst = new Q4_0FloatTensor(FloatTensor.NumberOfElements(shape), data, entry); break;
            default: throw new NotSupportedException($"Quantization format {ggmlType} is not supported.");
        }
        rst.LoadToGPU();
        return rst;
    }

    private static byte[] ConvertToLittleEndian(byte[] buffer)
    {
        if (BitConverter.IsLittleEndian)
        {
            return buffer;
        }
        else
        {
            byte[] littleEndianBuffer = new byte[buffer.Length];
            Buffer.BlockCopy(buffer, 0, littleEndianBuffer, 0, buffer.Length);
            Array.Reverse(littleEndianBuffer);
            return littleEndianBuffer;
        }
    }

    private static float HalfToFloat(ushort half)
    {
        // 将 16 位半精度浮点数转换为 32 位浮点数
        int sign = (half >> 15) & 0x00000001;
        int exponent = (half >> 10) & 0x0000001F;
        int mantissa = half & 0x000003FF;

        if (exponent == 0)
        {
            if (mantissa == 0)
            {
                return BitConverter.ToSingle(BitConverter.GetBytes(sign << 31), 0);
            }
            else
            {
                // Subnormal number
                while ((mantissa & 0x00000400) == 0)
                {
                    mantissa <<= 1;
                    exponent -= 1;
                }
                exponent += 1;
                mantissa &= ~0x00000400;
            }
        }
        else if (exponent == 31)
        {
            if (mantissa == 0)
            {
                return BitConverter.ToSingle(BitConverter.GetBytes((sign << 31) | 0x7F800000), 0);
            }
            else
            {
                return BitConverter.ToSingle(BitConverter.GetBytes((sign << 31) | 0x7F800000 | (mantissa << 13)), 0);
            }
        }

        exponent = exponent + (127 - 15);
        mantissa = mantissa << 13;

        return BitConverter.ToSingle(BitConverter.GetBytes((sign << 31) | (exponent << 23) | mantissa), 0);
    }

}
