using System.Buffers.Binary;
using System.Data.Common;
using System.Runtime.InteropServices;

public sealed class F32FloatTensor : FloatTensor
{
    private readonly int size;
    private readonly byte[] buffer;
    private readonly Memory<float> data;
    float[] result;

    //public override float[] Values => result;

    public F32FloatTensor(int size, byte[] buffer, GGMLTensorEntry entry) : base(entry)
    {
        if (buffer.Length < size * sizeof(float))
            throw new ArgumentException("Buffer size is too small for the specified tensor size.");

        this.size = size;
        var t = MemoryMarshal.Cast<byte, float>(buffer).ToArray();
        this.data = new Memory<float>(t);
        //this.result = data.ToArray();
        this.SetValues(data.ToArray());
        //LoadToGPU();
    }
    //public override float[] GetFloats(int offset, int length)
    //{
    //    return data[offset..(offset + length)].ToArray();
    //}
    //public override Span<float> GetFloatSpan(int offset, int length)
    //{
    //    return data.Span.Slice(offset, length);
    //}

    //public override int Size => size;

    public override GGMLType Type => GGMLType.F32;

    public override float GetFloat(int index)
    {
        if ((uint)index >= (uint)size)
            throw new ArgumentOutOfRangeException(nameof(index));
        return data.Span[index];
    }

    public override void SetFloat(int index, float value)
    {
        if ((uint)index >= (uint)size)
            throw new ArgumentOutOfRangeException(nameof(index));

        data.Span[index] = value;
    }
}
