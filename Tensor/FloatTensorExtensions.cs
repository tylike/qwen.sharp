using System.Runtime.CompilerServices;

public static class FloatTensorExtensions
{
    const string fileName = "d:\\csharp.txt";
    public static void Dump(this FloatTensor tensor, int length, string addition = null, [CallerLineNumber] int? caller = null)
    {
        return;
        try
        {
            using (StreamWriter writer = new StreamWriter(fileName, true)) // true for append mode
            {
                writer.WriteLine(new string('-', 40));

                if (addition != null)
                {
                    writer.WriteLine(addition);
                }
                if (caller != null)
                {
                    writer.WriteLine($"Line:{caller}");
                }

                //if (tensor.Entry != null)
                //{
                //    writer.WriteLine($"\n{tensor.Entry.Name}");
                //}

                for (int i = 0; i < length; ++i)
                {
                    writer.WriteLine($"{tensor.GetFloat(i)}");
                }
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error writing to file: {ex.Message}");
        }
    }
}
