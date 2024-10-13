using LLama;
using System;
using System.Numerics;
using System.Windows.Markup;
/// <summary>
/// java中对应的类名是llama
/// </summary>
public class Model
{
    public Configuration Configuration { get; }
    public Tokenizer Tokenizer { get; }
    public Weights ModelWeights { get; }
    public Metadata Metadata { get; }

    public Model(Configuration configuration, Tokenizer tokenizer, Weights weights, Metadata metadata)
    {
        Configuration = configuration;
        Tokenizer = tokenizer;
        ModelWeights = weights;
        Metadata = metadata;
    }

    public State CreateNewState() => new State(Configuration)
    {
        LatestToken = Tokenizer.SpecialTokens["<|im_start|>"]
        //Tokenizer.SpecialTokens["<|begin_of_text|>"] llama3
    };
   
}
