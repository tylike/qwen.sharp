using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;

public class ChatFormat
{
    protected readonly Tokenizer tokenizer;
    protected readonly int imStart;
    protected readonly int endOfText;
    protected readonly int imEnd;
    //这三个应该从模型中读取
    public static string IMStart => "<|im_start|>";
    public static string IMEnd => "<|im_end|>";
    public static string EndOfText => "<|endoftext|>";

    public ChatFormat(Tokenizer tokenizer)
    {
        this.tokenizer = tokenizer;
        //var specialTokens = this.tokenizer.SpecialTokens;
        this.imStart = tokenizer.Encode("<|im_start|>", true).First();// specialTokens["<|im_start|>"];
        this.imEnd = tokenizer.Encode("<|im_end|>", true).First(); //specialTokens["<|im_end|>"];
        this.endOfText = tokenizer.Encode("<|endoftext|>", true).First(); //specialTokens["<|endoftext|>"];
    }

    public Tokenizer GetTokenizer()
    {
        return tokenizer;
    }

    public HashSet<int> GetStopTokens()
    {
        return new HashSet<int> { imEnd, endOfText };
    }
    /// <summary>
    /// 只有header那部分，用于 开始让模型生成回复时
    /// </summary>
    /// <param name="message"></param>
    /// <returns></returns>
    public List<int> EncodeHeader(Message message)
    {
        var tokens = new List<int>();
        tokens.Add(imStart);
        tokens.AddRange(this.tokenizer.Encode(message.Role.Name, false));
        tokens.AddRange(this.tokenizer.Encode("\n", false));
        return tokens;
    }

    /// <summary>
    /// 完整的一条消息,用于用户、系统提示，或历史回复
    /// </summary>
    /// <param name="message"></param>
    /// <returns></returns>
    public List<int> EncodeMessage(Message message)
    {
        var tokens = this.EncodeHeader(message);
        tokens.AddRange(this.tokenizer.Encode(message.Content.Trim(), false));
        tokens.Add(imEnd);
        return tokens;
    }

    public List<int> EncodeDialogPrompt(bool appendAssistantTurn, List<Message> dialog)
    {
        var tokens = new List<int>();
        tokens.Add(imStart);
        foreach (var message in dialog)
        {
            tokens.AddRange(this.EncodeMessage(message));
        }
        if (appendAssistantTurn)
        {
            // Add the start of an assistant message for the model to complete.
            tokens.AddRange(this.EncodeHeader(new Message(Role.ASSISTANT, "")));
        }
        return tokens;
    }
}

public static class TokenizerExtensions
{
    public static List<int> EncodeMessage(this Tokenizer self, Message message, bool onlyHeader)
    {
        List<int> tokens = new List<int>();
        tokens.AddRange(self.Encode(ChatFormat.IMStart, true));
        tokens.AddRange(self.Encode(message.Role.Name, false));
        tokens.AddRange(self.Encode(message.Content, true));

        if (!onlyHeader)
        {
            tokens.AddRange(self.Encode(message.Content, false));
            tokens.AddRange(self.Encode(ChatFormat.IMEnd, true));
        }
        return tokens;
    }
}

public class Message(Role Role, string Content)
{
    public Role Role { get; set; } = Role;
    public string Content { get; set; } = Content;
    public bool GeneratedToken { get; set; }
}

public record Role(string Name)
{
    public static readonly Role SYSTEM = new Role("system");
    public static readonly Role USER = new Role("user");
    public static readonly Role ASSISTANT = new Role("assistant");

    public override string ToString()
    {
        return Name;
    }
}
public class SystemPromptMessage() : Message(Role.SYSTEM, "")
{

}
public class ChatSession(Tokenizer tokenizer)
{
    ChatFormat chatFormat = new ChatFormat(tokenizer);
    public Message SystemPrompt { get; set; } = new SystemPromptMessage();

    Tokenizer tokenizer = tokenizer;

    public List<Message> Messages = new List<Message>();
    /// <summary>
    /// 指已经完成的token数量
    /// </summary>
    public List<int> Tokens { get; set; } = new List<int>();

    public string Model = "gpt-3.5-turbo";
    //1.开始时,准备好系统提示:

    int lastMessageId = -1;

    public void Chat(string userPrompt, Action<string> streamResponse)
    {
        if (lastMessageId == -1)
        {
            //第一次对话时:
            if (SystemPrompt != null && !string.IsNullOrEmpty(SystemPrompt.Content))
            {
                Tokens.AddRange(chatFormat.EncodeMessage(new Message(Role.SYSTEM, SystemPrompt.Content)));
            }
        }
        var userMessage = new Message(Role.USER, userPrompt);
        Tokens.AddRange(chatFormat.EncodeMessage(userMessage));
        var ass = new Message(Role.ASSISTANT, "");
        Tokens.AddRange(chatFormat.EncodeHeader(ass));


    }

    public void AddMessage(Message message)
    {
        this.Messages.Add(message);
    }
    public void AddUserMessage(string content)
    {
        this.Messages.Add(new Message(Role.USER, content));
    }
    public void AddAssistantMessage(string content)
    {
        this.Messages.Add(new Message(Role.ASSISTANT, content));
    }

    public void AddAssistantWillAnswer()
    {
        this.Messages.Add(new Message(Role.ASSISTANT, ""));
    }


}