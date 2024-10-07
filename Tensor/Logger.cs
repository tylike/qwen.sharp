using System.Text;
using System.Collections.Concurrent;

public class Logger
{
    private static readonly ConcurrentBag<LogEntry> _logBag = new ConcurrentBag<LogEntry>();
    private static int _callCounter = 0;
    private const string LOG_FILE = "d:\\csharp-softmax.txt";

    private class LogEntry
    {
        public int SequenceNumber { get; set; }
        public string Content { get; set; }
    }

    public void LogToMemory(float[] preSoftmax, float[] postSoftmax, GGMLTensorEntry entry)
    {
        int currentCall = Interlocked.Increment(ref _callCounter);
        string logContent = FormatLogEntry(currentCall, preSoftmax, postSoftmax, entry);
        _logBag.Add(new LogEntry { SequenceNumber = currentCall, Content = logContent });
    }

    public void SaveLogsToFile()
    {
        try
        {
            var sortedLogs = _logBag.OrderBy(entry => entry.SequenceNumber)
                                    .Select(entry => entry.Content)
                                    .ToArray();

            File.AppendAllLines(LOG_FILE, sortedLogs);

            // Clear the bag after successful write
            _logBag.Clear();
        }
        catch (IOException ex)
        {
            Console.WriteLine($"Error writing to log file: {ex.Message}");
        }
    }

    private string FormatLogEntry(int callNumber, float[] preSoftmax, float[] postSoftmax, GGMLTensorEntry entry)
    {
        StringBuilder sb = new StringBuilder();
        sb.AppendLine($"Call #{callNumber:D6}:");
        sb.AppendLine($"Pre-softmax:  [{string.Join(", ", preSoftmax.Select(f => f.ToString("F6")))}]");
        sb.AppendLine($"Post-softmax: [{string.Join(", ", postSoftmax.Select(f => f.ToString("F6")))}]");

        if (entry != null)
        {
            sb.AppendLine("GGMLTensorEntry:");
            sb.AppendLine($"  Name: {entry.Name}");
            sb.AppendLine($"  Dimensions: [{string.Join(", ", entry.Dimensions)}]");
            sb.AppendLine($"  Type: {entry.Type}");
            sb.AppendLine($"  Size: {entry.GetSize()}");
        }

        sb.AppendLine();
        return sb.ToString();
    }
}
