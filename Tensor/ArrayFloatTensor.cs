
using System;
using System.Linq;

sealed class ArrayFloatTensor : FloatTensor
{
    //public Memory<float> floatMemory => Values;
    public ArrayFloatTensor(float[] values, GGMLTensorEntry entry) : base(entry)
    {
        this.SetValues(values);

        //LoadToGPU();
    }
    //public override Span<float> GetFloatSpan(int offset, int length)
    //{
    //    return floatMemory.Span.Slice(offset, length); //new Span<float>(Values, offset, length);
    //}
    public override float[] GetFloats(int offset, int length)
    {
        return Values[offset..(offset + length)];
    }

    public static FloatTensor Allocate(int[] dims, string name)
    {
        int numberOfElements = FloatTensor.NumberOfElements(dims);
        return new ArrayFloatTensor(new float[numberOfElements], new GGMLTensorEntry(name, GGMLType.F32, dims, Array.Empty<byte>()));
    }
    public static FloatTensor Allocate(int dims, string name)
    {
        return new ArrayFloatTensor(new float[dims], new GGMLTensorEntry(name, GGMLType.F32, [dims], Array.Empty<byte>()));
    }

    public override int Size => float1D.Length;

    public override float GetFloat(int index)
    {
        return Values[index];
    }

    public override void SetFloat(int index, float value)
    {
        Values[index] = value;
    }

    public override GGMLType Type => GGMLType.F32;

    public override FloatTensor FillInPlace(int thisOffset, int size, float value)
    {
        Array.Fill(Values, value, thisOffset, size);
        return this;
    }
}
