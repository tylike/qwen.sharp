using System.Diagnostics;
using System.Text;
using System.Text.RegularExpressions;

using System.Diagnostics;
using System.Text;
using System.Text.RegularExpressions;
using LLama;
using LLama.Common;

public class Tokenizer
{
    LLamaWeights encoder;

    #region 构造
    private readonly Regex compiledPattern;
    private readonly Vocabulary vocabulary;
    private readonly Dictionary<(int, int), int> merges;
    private readonly Dictionary<string, int> specialTokens;
    private readonly int[] tokenTypes;

    /// <summary>
    /// 获取特殊令牌字典。
    /// </summary>
    public Dictionary<string, int> SpecialTokens => specialTokens;

    /// <summary>
    /// 检查给定的令牌索引是否为特殊令牌。
    /// </summary>
    /// <param name="tokenIndex">要检查的令牌索引。</param>
    /// <returns>如果是特殊令牌则返回true，否则返回false。</returns>
    public bool IsSpecialToken(int tokenIndex) => encoder.Tokens.IsControl(tokenIndex);// specialTokens.ContainsValue(tokenIndex);

    /// <summary>
    /// 获取给定令牌索引的令牌类型。
    /// </summary>
    /// <param name="tokenIndex">要获取类型的令牌索引。</param>
    /// <returns>令牌的类型。</returns>
    public int GetTokenType(int tokenIndex) => tokenTypes[tokenIndex];

    string modelFilePath;
    /// <summary>
    /// Tokenizer 的构造函数。
    /// </summary>
    /// <param name="vocabulary">词汇表。</param>
    /// <param name="merges">合并规则列表。</param>
    /// <param name="regexPattern">用于分割文本的正则表达式模式。</param>
    /// <param name="specialTokens">特殊令牌字典。</param>
    /// <param name="tokenTypes">令牌类型数组。</param>    
    public Tokenizer(
        Vocabulary vocabulary,
        List<(int, int)> merges, string regexPattern, Dictionary<string, int> specialTokens, int[] tokenTypes,
        string modelFilePath
        )
    {
        this.modelFilePath = modelFilePath;
        var param = new ModelParams(modelFilePath) { VocabOnly = true };
        this.encoder = LLamaWeights.LoadFromFile(param);
        this.decoder = new StreamingTokenDecoder(Encoding.UTF8, encoder);
        this.vocabulary = vocabulary;
        this.compiledPattern = regexPattern != null ? new Regex(regexPattern) : null;
        this.specialTokens = new Dictionary<string, int>(specialTokens);
        this.merges = new Dictionary<(int, int), int>();
        this.tokenTypes = tokenTypes;
        foreach (var pair in merges)
        {
            int firstIndex = pair.Item1;
            int secondIndex = pair.Item2;
            int mergeIndex = vocabulary.GetIndex(vocabulary.Get(firstIndex) + vocabulary.Get(secondIndex)).Value;
            this.merges[pair] = mergeIndex;
        }
    }

    #endregion

    StreamingTokenDecoder decoder;
    #region decode
    /// <summary>
    /// 将令牌索引列表解码为文本，处理UTF-8编码。
    /// </summary>
    /// <param name="tokens">要解码的令牌索引列表。</param>
    /// <returns>解码后的文本。</returns>

    public string Decode(List<int> tokens)
    {

        foreach (var item in tokens)
        {
            decoder.Add(item);
        }
        var rst = decoder.Read();
        return rst;
    }

    #endregion


    public int[] Encode(string text, bool encodeSpecialTokens)
    {
        return encoder.Tokenize(text, false, encodeSpecialTokens, Encoding.UTF8).Select(t => (int)t).ToArray();
    }
}