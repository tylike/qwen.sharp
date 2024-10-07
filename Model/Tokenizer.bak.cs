//using System.Text.RegularExpressions;

//public class Tokenizer
//{
//    private readonly Regex _compiledPattern;
//    private readonly Vocabulary _vocabulary;
//    private readonly Dictionary<Tuple<int, int>, int> _merges;
//    private readonly Dictionary<string, int> _specialTokens;

//    public Tokenizer(Vocabulary vocabulary, List<Tuple<int, int>> merges, string regexPattern, Dictionary<string, int> specialTokens)
//    {
//        _vocabulary = vocabulary;
//        _compiledPattern = new Regex(regexPattern, RegexOptions.Compiled);
//        _specialTokens = new Dictionary<string, int>(specialTokens);
//        _merges = merges.ToDictionary(pair => pair, pair => _vocabulary.GetIndex(_vocabulary.Get(pair.Item1) + _vocabulary.Get(pair.Item2)).Value);
//    }

//    public Dictionary<string, int> SpecialTokens => _specialTokens;

//    public bool IsSpecialToken(int tokenIndex) => _specialTokens.ContainsValue(tokenIndex);

//    public List<int> Encode(string text)
//    {
//        // Split the text into chunks based on the regular expression pattern
//        var textChunks = FindAllMatches(_compiledPattern, text);
//        var ids = new List<int>();

//        foreach (var chunk in textChunks)
//        {
//            var chunkIds = EncodeChunk(chunk);
//            ids.AddRange(chunkIds);
//        }

//        return ids;
//    }

//    private List<int> EncodeChunk(string chunk)
//    {
//        // Encode each byte to its respective token
//        var ids = new List<int>();
//        foreach (char b in chunk)
//        {
//            var tokenIndex = _vocabulary.GetIndex(b.ToString());
//#warning \n这样的没有包含时不加进来
//            if (tokenIndex.HasValue)
//                ids.Add(tokenIndex.Value);
//        }

//        // Apply Byte Pair Encoding (BPE) to merge tokens
//        while (ids.Count >= 2)
//        {
//            var stats = GetStats(ids);
//            var pair = stats.OrderBy(kv => _merges.ContainsKey(kv.Key) ? _merges[kv.Key] : int.MaxValue).First().Key;

//            if (!_merges.ContainsKey(pair))
//                break;

//            ids = Merge(ids, pair, _merges[pair]);
//        }

//        return ids;
//    }

//    private static Dictionary<Tuple<int, int>, int> GetStats(List<int> ids)
//    {
//        var stats = new Dictionary<Tuple<int, int>, int>();

//        for (int i = 0; i < ids.Count - 1; i++)
//        {
//            var key = Tuple.Create(ids[i], ids[i + 1]);
//            if (stats.ContainsKey(key))
//                stats[key]++;
//            else
//                stats[key] = 1;
//        }

//        return stats;
//    }

//    private static List<int> Merge(List<int> ids, Tuple<int, int> pair, int idx)
//    {
//        var newIds = new List<int>();

//        int i = 0;
//        while (i < ids.Count)
//        {
//            if (i < ids.Count - 1 && ids[i] == pair.Item1 && ids[i + 1] == pair.Item2)
//            {
//                newIds.Add(idx);
//                i += 2;
//            }
//            else
//            {
//                newIds.Add(ids[i]);
//                i++;
//            }
//        }

//        return newIds;
//    }

//    public string Decode(List<int> tokens)
//    {
//        var decoded = new List<string>();
//        foreach (var token in tokens)
//        {
//            decoded.Add(_vocabulary.Get(token));
//        }
//        return string.Join("", decoded);
//    }

//    private static List<string> FindAllMatches(Regex pattern, string text)
//    {
//        var matches = pattern.Matches(text);
//        return matches.Select(m => m.Value).ToList();
//    }
//}
