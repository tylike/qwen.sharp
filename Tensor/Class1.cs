using System;
using System.Collections.Generic;
using System.Collections.Concurrent;
using System.Threading.Tasks;

public class CustomConcurrentDictionary
{
    private readonly ConcurrentDictionary<float, ConcurrentDictionary<float[], float>> caches;
    private readonly ConcurrentQueue<(float[] key, float value)> temp;
    private readonly SemaphoreSlim addSemaphore;

    public CustomConcurrentDictionary()
    {
        caches = new ConcurrentDictionary<float, ConcurrentDictionary<float[], float>>();
        temp = new ConcurrentQueue<(float[] key, float value)>();
        addSemaphore = new SemaphoreSlim(1, 1);
    }

    public Task AddAsync(float[] key, float value)
    {
        temp.Enqueue((key, value));
        _ = Task.Run(DoAddAsync);
        return Task.CompletedTask;
    }

    private async Task DoAddAsync()
    {
        if (!await addSemaphore.WaitAsync(0))
        {
            return; // 如果有其他线程正在处理，就直接返回
        }

        try
        {
            while (temp.TryDequeue(out var item))
            {
                var (key, value) = item;
                var innerDict = caches.GetOrAdd(key[0], _ => new ConcurrentDictionary<float[], float>(new FloatArrayEqualityComparer()));
                innerDict.TryAdd(key, value);
                // 如果需要更新现有值，使用：
                // innerDict[key] = value;
            }
        }
        finally
        {
            addSemaphore.Release();
        }
    }

    public bool TryGetValue(float[] key, out float value)
    {
        if (caches.TryGetValue(key[0], out var innerDict))
        {
            return innerDict.TryGetValue(key, out value);
        }
        value = 0;
        return false;
    }

    private static bool QuickEquals(float[] a, float[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
        {
            if (Math.Abs(a[i] - b[i]) > float.Epsilon) return false;
        }
        return true;
    }

    public void Clear()
    {
        caches.Clear();
        while (temp.TryDequeue(out _)) { }
    }

    private class FloatArrayEqualityComparer : IEqualityComparer<float[]>
    {
        public bool Equals(float[] x, float[] y) => QuickEquals(x, y);

        public int GetHashCode(float[] obj)
        {
            unchecked
            {
                int hash = 17;
                foreach (var item in obj)
                {
                    hash = hash * 31 + item.GetHashCode();
                }
                return hash;
            }
        }
    }
}