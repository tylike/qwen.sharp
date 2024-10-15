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
}
