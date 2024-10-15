
using System;
using System.Linq;

sealed class ArrayFloatTensor : FloatTensor
{
    //public Memory<float> floatMemory => Values;
    public ArrayFloatTensor(float[] values, GGMLTensorEntry entry) : base(entry)
    {
        this.SetValues(values);
    }
    public override GGMLType Type => GGMLType.F32;
}
