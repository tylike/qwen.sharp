using System.Drawing;

public class FloatBuffer
{
    private float[] _data;
    public float Get(int index)
    {
        return _data[index];
    }

    public FloatBuffer(int size)
    {
        _data = new float[size];
    }

    public static FloatBuffer Allocate(int size)
    {
        return new FloatBuffer(size);
    }

    public void Set(int index, float value)
    {
        _data[index] = value;
    }

    public static FloatBuffer FromArray(float[] array)
    {
        var buffer = new FloatBuffer(array.Length);
        Array.Copy(array, buffer._data, array.Length);
        return buffer;
    }
    public float[] GetFloats()
    {
        return _data;
    }
    public int Size => _data.Length;
}
