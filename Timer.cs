using System.Diagnostics;

public class Timer : IDisposable
{
    private readonly Stopwatch _stopwatch;
    private readonly string _label;

    private Timer(string label)
    {
        _label = label;
        _stopwatch = Stopwatch.StartNew();
    }

    public static Timer Log(string label) => new Timer(label);

    public void Dispose()
    {
        _stopwatch.Stop();
        Console.WriteLine($"{_label}: {_stopwatch.ElapsedMilliseconds} ms");
    }
}
