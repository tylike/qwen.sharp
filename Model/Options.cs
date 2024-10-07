public class Options
{
    public string ModelPath { get; set; }
    public string Prompt { get; set; }
    public string SystemPrompt { get; set; }
    public bool Interactive { get; set; }
    public float Temperature { get; set; }
    public float TopP { get; set; }
    public long Seed { get; set; }
    public int MaxTokens { get; set; }
    public bool Stream { get; set; }
    public bool Echo { get; set; }
    public bool Wait = false;

    public Options(string modelPath, string prompt, string systemPrompt, bool interactive, float temperature, float topp, long seed, int maxTokens, bool stream, bool echo)
    {
        ModelPath = modelPath ?? throw new ArgumentNullException(nameof(modelPath));
        Prompt = prompt ?? throw new ArgumentNullException(nameof(prompt));
        SystemPrompt = systemPrompt;
        Interactive = interactive;
        Temperature = temperature;
        TopP = topp;
        Seed = seed;
        MaxTokens = maxTokens;
        Stream = stream;
        Echo = echo;

        Validate();
    }

    private void Validate()
    {
        if (Temperature < 0)
            throw new ArgumentException("Invalid argument: --temperature must be non-negative");
        if (TopP < 0 || TopP > 1)
            throw new ArgumentException("Invalid argument: --top-p must be within [0, 1]");
    }

    public static Options ParseOptions(string[] args)
    {
        string prompt = null;
        string systemPrompt = null;
        float temperature = 0.1f;
        float topp = 0.95f;
        string modelPath = null;
        long seed = DateTime.UtcNow.Ticks;
        int maxTokens = 512;
        bool interactive = false;
        bool stream = true;
        bool echo = false;

        for (int i = 0; i < args.Length; i++)
        {
            string optionName = args[i];

            if (optionName.StartsWith("-"))
            {
                string nextArg = i + 1 < args.Length ? args[i + 1] : null;
                switch (optionName)
                {
                    case "--interactive":
                    case "--chat":
                    case "-i":
                        interactive = true;
                        break;
                    case "--instruct":
                        interactive = false;
                        break;
                    case "--prompt":
                    case "-p":
                        prompt = nextArg;
                        i++;
                        break;
                    case "--system-prompt":
                    case "-sp":
                        systemPrompt = nextArg;
                        i++;
                        break;
                    case "--temperature":
                    case "--temp":
                        temperature = float.Parse(nextArg);
                        i++;
                        break;
                    case "--top-p":
                        topp = float.Parse(nextArg);
                        i++;
                        break;
                    case "--model":
                    case "-m":
                        modelPath = nextArg;
                        i++;
                        break;
                    case "--seed":
                    case "-s":
                        seed = long.Parse(nextArg);
                        i++;
                        break;
                    case "--max-tokens":
                    case "-n":
                        maxTokens = int.Parse(nextArg);
                        i++;
                        break;
                    case "--stream":
                        stream = bool.Parse(nextArg);
                        i++;
                        break;
                    case "--echo":
                        echo = bool.Parse(nextArg);
                        i++;
                        break;
                    default:
                        throw new ArgumentException($"Unknown option: {optionName}");
                }
            }
        }

        return new Options(modelPath, prompt, systemPrompt, interactive, temperature, topp, seed, maxTokens, stream, echo);
    }
}
