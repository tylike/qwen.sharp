public class Vocabulary
{
    private readonly Dictionary<string, int> _tokenToIndex;
    private readonly Dictionary<int, string> _indexToToken;
    public string[] tokens;
    public Vocabulary(string[] tokens)
    {
        this.tokens = tokens;
        _tokenToIndex = tokens.Select((token, index) => new { token, index })
                              .ToDictionary(x => x.token, x => x.index);
        _indexToToken = _tokenToIndex.ToDictionary(kv => kv.Value, kv => kv.Key);
    }

    public int Size => _tokenToIndex.Count;

    public string Get(int index) => _indexToToken[index];

    public int? GetIndex(string token)
    {
        if (_tokenToIndex.TryGetValue(token, out var index))
            return index;
        return null;
    }
}
