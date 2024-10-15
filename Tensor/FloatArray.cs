using System;
using System.Numerics;
using TorchSharp;
public static class TensorHelper
{
    public static float[] GetArray(this torch.Tensor tensor, int index, int max = 8)
    {
        var count = Math.Min(max, tensor.shape[0]);
        var sliced = tensor.slice(0, index, index + count, 1);

        // 这个方法会自动处理 CUDA 到 CPU 的转换（如果需要的话）
        return sliced.cpu().data<float>().ToArray();
    }
}
public class FloatArray
{
    public int Size;
    //private float[] values;
    public torch.Tensor tensor;
    public FloatArray(int size) => SetValues(new float[size]);

    public FloatArray(float[] initialValues) => SetValues(initialValues);
    public void Fill(float value, int index, int size)
    {
        //for (int i = index; i < index + size; i++)
        //{
        //    this[i] = value;
        //}
        tensor.narrow(0, index, size).fill_(value);
    }


    public void CopyFromTensor(torch.Tensor t)
    {
        tensor.copy_(t);
        //for (int i = 0; i < t.numel(); i++)
        //{
        //    this[i] = t[i].item<float>();
        //}
    }

    public void CopyFromVector(Vector<float> source, int index)
    {
        var s = index;
        var e = Math.Min(Size, index + FloatTensor.vectorSize);
        for (int i = s; i < e; i++)
        {
            this[i] = source[i - s];
        }
    }

    public Vector<float> CreateVector(int offset)
    {
        return new Vector<float>(tensor.GetArray(offset));// tensor.GetArray(offset));
        //return GetValues(offset, FloatTensor.vectorSize);
    }

    private void SetValues(float[] values)
    {
        //仅在初始化时使用
        //this.values = values;
        this.Size = values.Length;
        //tensor = torch.tensor(values);
    }

    // Indexer
    public float this[int index]
    {
        get
        {
            if (index < 0 || index >= Size)
                throw new IndexOutOfRangeException("Index is out of range.");
            return // tensor.slice(0, 0, 1, 1).item<float>();//
                   tensor[index].item<float>();
        }
        set
        {
            if (index < 0 || index >= Size)
                throw new IndexOutOfRangeException("Index is out of range.");

            //if (!ignoreTensor)
            tensor[index] = value;

            //values[index] = value;
        }
    }

}
