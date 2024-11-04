using LLama;
using LLama.Common;
using System.Diagnostics;
using System.Text;

public class Llama3
{
    public static string ModelPath;
    //string filePath = "D:\\movie\\Llama3-8b-chinese-Uncensored-Q4_K_M.gguf";
    public static void Main(string[] args)
    {
        try
        {
            Options options = Options.ParseOptions(new[] {
                "-m", args[1],
                "-p","写一个csharp(c#)排序算法"
            });
            options.Temperature = 0f;
            options.MaxTokens = 8192;
            options.TopP = 0.95f;
            options.Seed = 1;
            options.Echo = false;
            options.SystemPrompt = "";// "你是一个实用助手,你的名字是“三哥”,按要求回答用户问题!中文回答用户问题。";
            options.Interactive = false;
            options.Wait = true;
            ModelPath = args[1];
            //var mp = new ModelParams ( options.ModelPath );
            //var weights = LLama.LLamaWeights.LoadFromFile(mp);
            //var ctx = weights.CreateContext(mp);

            Model model = Model.LoadModel(options.ModelPath, options.MaxTokens);
            
            MultiHeadAttention.InitializeCache(model.Configuration, model.Tokenizer);
            //WeightComparator.CompareWeights(model.ModelWeights, "d:\\csharp-qwen2.txt");
            ISampler sampler = SelectSampler(model.Configuration.VocabularySize, options.Temperature, options.TopP, options.Seed);
            //Console.WriteLine("按任意键开始推理.");
            //Console.Read();
            if (options.Interactive)
            {
                RunInteractive(model, sampler, options);
            }
            else
            {
                RunInstructOnce(model, sampler, options);
            }
        }
        catch (IOException e)
        {
            Console.WriteLine($"An IO error occurred: {e.Message}");
        }
    }

    public static ISampler SelectSampler(int vocabularySize, float temperature, float topp, long rngSeed)
    {
        if (temperature == 0.0f)
        {
            // Greedy argmax sampling: take the token with the highest probability
            return ISampler.ARGMAX;
        }
        else
        {
            // Sample from distribution to get the next token
            Random rng = new Random((int)rngSeed);
            ISampler innerSampler;
            if (topp <= 0 || topp >= 1)
            {
                // Simply sample from the predicted probability distribution
                innerSampler = new CategoricalSampler(rng);
            }
            else
            {
                // Top-p (nucleus) sampling, clamping the least likely tokens to zero
                innerSampler = new ToppSampler(vocabularySize, topp, rng);
            }

            return new LambdaSampler(logits =>
            {
                // Apply the temperature to the logits
                logits.div_(temperature);
                // Apply softmax to the logits to get the probabilities for next token
                logits.softmax(logits.numel()); //这里可能是不对的
                return innerSampler.SampleToken(logits);
            });
        }
    }

    public static List<string> Tokens = new();
    public static List<int> allResult;
    public static List<int> generatedTokens;

    public static List<int> GenerateTokens(Model model, State state, int startPosition, List<int> promptTokens, HashSet<int> stopTokens, int maxTokens, ISampler sampler, bool echo, Action<int> onTokenGenerated)
    {
        allResult = new List<int>(promptTokens);
        Console.WriteLine("生成符号");
        var sw = Stopwatch.StartNew();
        if (maxTokens < 0 || model.Configuration.ContextLength < maxTokens)
        {
            maxTokens = model.Configuration.ContextLength;
        }

        generatedTokens = new List<int>(maxTokens);
        int token = state.LatestToken;
        int nextToken;
        int promptIndex = 0;
        var rnd = new Random();

        foreach (int i in promptTokens)
        {
            Tokens.Add($"{model.Tokenizer.Decode(new [] { i })}");
        }

        for (int position = startPosition; position < maxTokens; position++)
        {
            //Model.Forward(model, state, token, position);
            var logits = TransformerForward.Forward(model, token, position);

            if (promptIndex < promptTokens.Count)
            {
                // Force-pick token from prompt
                nextToken = promptTokens[promptIndex++];
                //allResult.Add(nextToken);
                if (echo)
                {
                    ConsoleHelper.UpdateLastLine(model.Tokenizer.Decode(allResult));
                }
            }
            else
            {
                nextToken = (int)logits.argmax().item<long>(); //sampler.SampleToken(state.Logits);
                allResult.Add(nextToken);
                Tokens.Add(model.Tokenizer.Decode(new[] { nextToken }));

                //var (_, topIndices) = state.Logits.topk(2);
                //nextToken = (int)topIndices.data<long>().ToArray()[rnd.Next(0, 1)];
                if (echo)
                {
                    ConsoleHelper.UpdateLastLine(model.Tokenizer.Decode(allResult));
                }
                generatedTokens.Add(nextToken);
                //Console.Write(nextToken);
                onTokenGenerated?.Invoke(nextToken);

                if (stopTokens.Contains(nextToken))
                {
                    break;
                }
            }

            state.LatestToken = token = nextToken;
        }

        sw.Stop();
        int totalTokens = promptIndex + generatedTokens.Count;
        Console.Error.WriteLine($"\n{sw.ElapsedMilliseconds}:{totalTokens / (sw.ElapsedMilliseconds / 1000f)} tokens/s ({totalTokens})");

        return generatedTokens;
    }

    public static void RunInstructOnce(Model model, ISampler sampler, Options options)
    {
        var state = model.CreateNewState();
        var chatFormat = new ChatFormat(model.Tokenizer);
        if (options.Wait)
        {
            Console.WriteLine("wait input key");
            Console.ReadKey();
        }
        var chatSession = new ChatSession(model.Tokenizer);
        chatSession.SystemPrompt.Content = options.SystemPrompt;
        chatSession.Chat(options.Prompt, t =>
        {

            //int tokenType = model.Tokenizer.GetTokenType(t);
            //if (tokenType == 1 || tokenType == 6)
            //{
            //    Console.Write(model.Tokenizer.Decode(new List<int> { t }));
            //}


        });

        var stopTokens = chatFormat.GetStopTokens();
        //var t = new Transformer(model);
        var responseTokens = GenerateTokens(model, state, 0, chatSession.Tokens, stopTokens, options.MaxTokens, sampler, options.Echo, token =>
        {
            if (options.Stream && !model.Tokenizer.IsSpecialToken(token))
            {
                var tokenType = model.Tokenizer.GetTokenType(token);
                //if (tokenType == LLama.Native.LLamaTokenAttr.Normal || tokenType == LLama.Native.LLamaTokenAttr. )
                {
                    Console.Write(model.Tokenizer.Decode(new List<int> { token }));
                }
                //Console.Write(model.Tokenizer.Decode(new List<int> { token }));
            }
        });

        if (responseTokens.Any() && stopTokens.Contains(responseTokens.Last()))
        {
            responseTokens.RemoveAt(responseTokens.Count() - 1);
        }

        if (!options.Stream)
        {
            var responseText = model.Tokenizer.Decode(responseTokens);
            Console.WriteLine(responseText);
        }
    }

    static void RunInteractive(Model model, ISampler sampler, Options options)
    {
        State state = null;
        ChatFormat chatFormat = new ChatFormat(model.Tokenizer);
        List<int> conversationTokens = new List<int>();
        if (options.SystemPrompt != null)
        {
            conversationTokens.AddRange(chatFormat.EncodeMessage(new Message(Role.SYSTEM, options.SystemPrompt)));
        }
        int startPosition = 0;

        while (true)
        {
            Console.Write("> ");
            Console.Out.Flush();
            if (state == null)
            {
                // State allocation can take some time for large context sizes,
                // allocate the model state only after printing the user '>' prompt.
                state = model.CreateNewState();
            }
            string userText = Console.ReadLine();
            if (new List<string> { "quit", "exit" }.Contains(userText))
            {
                break;
            }
            conversationTokens.AddRange(chatFormat.EncodeMessage(new Message(Role.USER, userText)));
            conversationTokens.AddRange(chatFormat.EncodeHeader(new Message(Role.ASSISTANT, "")));
            HashSet<int> stopTokens = chatFormat.GetStopTokens();
            //var t = new Transformer(model);
            List<int> responseTokens = GenerateTokens(model, state, startPosition, conversationTokens.GetRange(startPosition, conversationTokens.Count - startPosition), stopTokens, options.MaxTokens, sampler, options.Echo, token =>
            {
                if (options.Stream)
                {
                    //int tokenType = model.Tokenizer.GetTokenType(token);
                    //if (tokenType == 1 || tokenType == 6)
                    {
                        Console.Write(model.Tokenizer.Decode(new List<int> { token }));
                    }
                }
            });
            // Include stop token in the prompt history, but not in the response displayed to the user.
            conversationTokens.AddRange(responseTokens);
            startPosition = conversationTokens.Count;
            int? stopToken = null;
            if (responseTokens.Any() && stopTokens.Contains(responseTokens.Last()))
            {
                stopToken = responseTokens.Last();
                responseTokens.RemoveAt(responseTokens.Count - 1);
            }
            if (!options.Stream)
            {
                string responseText = model.Tokenizer.Decode(responseTokens);
                Console.WriteLine(responseText);
            }
            if (stopToken == null)
            {
                Console.Error.WriteLine("Ran out of context length...");
                break;
            }
        }
    }
}
public static class ConsoleHelper
{
    private static int lastOutputLength = 0;

    public static void UpdateLastLine(string newText)
    {
        Console.WriteLine(newText);
        return;
        // 将光标移动到上一行的开始
        Console.SetCursorPosition(0, Console.CursorTop - 1);

        // 清除上一行
        Console.Write(new string(' ', Math.Max(lastOutputLength, newText.Length)));
        Console.SetCursorPosition(0, Console.CursorTop);

        // 写入新内容
        Console.WriteLine(newText);

        // 更新最后输出的长度
        lastOutputLength = newText.Length;
    }
}
