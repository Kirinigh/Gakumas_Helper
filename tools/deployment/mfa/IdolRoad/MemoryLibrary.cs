using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace MFAAvalonia.Helper;

// The master text stays the value sent to Produce. Captions and artwork are presentation only.
internal sealed record MemoryBranch(string Label, int Price);
internal sealed record MemorySwitch(string Left, string Right, int Level);
internal sealed record MemoryRank(string Rank, int Score, int? Lower, int? Upper, int Custom, int Items);
internal sealed record MemoryIdol(string Id, string Role, string Name, string Display, string Song,
    string[] Aliases, int Plan, int Stamina)
{
    internal string Label => $"{Display} · {Aliases.FirstOrDefault() ?? Song}";
}
internal sealed record MemoryForm(string Name, int Grade = 0, string Asset = "", bool Character = false,
    string Description = "", string Origin = "", int? Cost = null, string Owner = "", bool Unique = false,
    int Limit = 0, MemoryBranch[][]? Branches = null, string? Icon = null, bool ItemUpgraded = false);

internal sealed record MemoryChoice(string Title, string Kind, string Stat, int Plan, string Rarity,
    MemoryForm[] Forms, int Count = 0, string Source = "");

internal sealed class MemoryLibrary
{
    private static Task<MemoryLibrary>? _loading;
    private readonly Dictionary<string, string> _roles;
    private readonly Dictionary<(string, string), MemoryChoice> _index = new();
    private readonly List<MemoryChoice> _cards = new(), _ordinary = new(), _hif = new(), _items = new();
    internal MemoryRank[] Ranks { get; }
    internal MemoryIdol[] Idols { get; }
    internal MemorySwitch[] Switches { get; }

    internal IEnumerable<MemoryChoice> For(string group) => group switch
    {
        "ordinary" => _ordinary,
        "hif" => _hif,
        "pitems" => _items,
        "support_items" => _items.Where(c => c.Kind == "support"),
        _ => _cards
    };

    internal string Role(string name) => _roles.GetValueOrDefault(Normalize(name)) ?? "";

    internal string Idol(string name, string song)
    {
        var role = Role(name);
        var matches = Idols.Where(i => i.Role == role && i.Aliases.Append(i.Song)
            .Any(s => Normalize(s) == Normalize(song))).ToArray();
        return matches.Length == 1 ? matches[0].Id : "";
    }

    internal static string Normalize(string name) =>
        string.Concat(name.Normalize(NormalizationForm.FormKC).Where(c => !char.IsWhiteSpace(c)));

    internal MemoryChoice? Find(string group, string name) =>
        _index.GetValueOrDefault((group switch
        {
            "stage" or "arena_stage" or "transition" => "inherited",
            "support_items" => "pitems",
            _ => group
        }, Normalize(name)));

    internal MemoryLibrary(JObject data)
    {
        _roles = data["roles"]!.ToObject<Dictionary<string, string>>()!;
        Ranks = data["ranks"]?.ToObject<MemoryRank[]>() ?? [];
        Idols = data["idols"]?.ToObject<MemoryIdol[]>() ?? [];
        Switches = data["switches"]?.ToObject<MemorySwitch[]>() ?? [];
        var art = data["item_art"]?.ToObject<Dictionary<string, string>>() ?? new();
        foreach (var row in data["pitems"]?.Children<JObject>() ?? [])
        {
            string name = row.Value<string>("name")!, asset = row.Value<string>("asset") ?? "";
            var form = new MemoryForm(name, Asset: asset, Description: row.Value<string>("description") ?? "",
                Owner: row.Value<string>("owner") ?? "", Icon: art.GetValueOrDefault(asset),
                ItemUpgraded: row.Value<bool>("upgraded"));
            var item = new MemoryChoice(name, row.Value<string>("kind")!, "P", row.Value<int>("plan"), "",
                [form], Source: row.Value<string>("source") ?? "");
            _items.Add(item);
            _index.Add(("pitems", name), item);
        }
        foreach (var row in data["cards"]!.Children<JObject>())
        {
            var forms = row["forms"]!.ToObject<MemoryForm[]>()!;
            var card = new MemoryChoice(forms[0].Name, row.Value<string>("kind")!, "",
                row.Value<int>("plan"), row.Value<string>("rarity")!, forms);
            _cards.Add(card);
            foreach (var form in forms) _index.Add(("inherited", form.Name), card);
        }
        foreach (var row in data["ordinary"]!.Children<JObject>())
        {
            var name = row.Value<string>("name")!;
            var choice = new MemoryChoice(name, row.Value<string>("kind")!, row.Value<string>("stat")!,
                row.Value<int>("plan"), "", [new(name)]);
            _ordinary.Add(choice);
            _index.Add(("ordinary", name), choice);
        }
        foreach (var row in data["hif"]!.Children<JObject>())
        {
            var name = row.Value<string>("name")!;
            var trigger = row.Value<string>("card")!;
            var card = Find("inherited", trigger);
            var form = card?.Forms.FirstOrDefault(f => f.Name == trigger);
            var choice = new MemoryChoice(trigger.Length > 0 ? trigger : name, row.Value<string>("kind")!, "",
                card?.Plan ?? 0, card?.Rarity ?? "", [new(name, 0, form?.Asset ?? "", form?.Character ?? false)],
                row.Value<int?>("count") ?? 0);
            _hif.Add(choice);
            _index.Add(("hif", name), choice);
        }
        // A short trigger is accepted only when the rules resolve it uniquely.
        foreach (var group in _hif.GroupBy(item => item.Title).Where(g => g.Count() == 1))
            _index.TryAdd(("hif", group.Key), group.Single());
        if (_cards.Count == 0 || _ordinary.Count == 0 || _hif.Count == 0)
            throw new InvalidDataException("回忆目标目录不完整。");
    }

    // Share only immutable master data. Edits and the current idol belong to a single task.
    internal static Task<MemoryLibrary> Load()
    {
        if (_loading == null || _loading.IsFaulted || _loading.IsCanceled) _loading = Read();
        return _loading;

        static async Task<MemoryLibrary> Read() =>
            new(await Request(new { action = "choices" }).ConfigureAwait(false));
    }

    internal static Task<JObject> ImportDeck(string link, Dictionary<string, string> options, string primary) =>
        Request(new { action = "import_deck", link, options, hif = true, primary });

    internal static async Task Validate(Dictionary<string, string> options, bool hif, string primary = "")
    {
        var result = await Request(new { action = "validate", options, hif, primary });
        if (result.Value<int?>("count") is null) throw new InvalidDataException("未能核对回忆目标。");
    }

    internal static async Task<JObject> Request(object request)
    {
        var root = AppPaths.InstallRoot;
        var python = Path.Combine(root, "python", "python.exe");
        var script = Path.Combine(root, "agent", "route", "memory_choices.py");
        if (!File.Exists(script) || !File.Exists(python)) throw new FileNotFoundException("缺少本机回忆目标目录。");
        var start = new ProcessStartInfo(python)
        {
            WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            StandardInputEncoding = new UTF8Encoding(false), StandardOutputEncoding = Encoding.UTF8,
            ArgumentList = { "-B", "-X", "utf8", script }
        };
        using var worker = Process.Start(start) ?? throw new IOException("无法读取本机回忆目标。");
        using var timer = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        try
        {
            var errors = worker.StandardError.ReadToEndAsync(timer.Token);
            var output = worker.StandardOutput.ReadToEndAsync(timer.Token);
            await worker.StandardInput.WriteLineAsync(JsonConvert.SerializeObject(request, Formatting.None).AsMemory(), timer.Token);
            worker.StandardInput.Close();
            await worker.WaitForExitAsync(timer.Token);
            var diagnostic = await errors;
            if (worker.ExitCode != 0)
            {
                LoggerHelper.Warning(diagnostic);
                throw new IOException("读取本机回忆目标失败。");
            }
            var result = JObject.Parse(await output);
            if (result.Value<string>("error") is { } error) throw new InvalidOperationException(error);
            return result;
        }
        finally
        {
            if (!worker.HasExited) worker.Kill();
        }
    }
}

internal sealed record MemoryGoal(string Group, string Name, int Quantity = 1, string Pin = "", string Levels = "000",
    bool Either = false)
{
    internal static IEnumerable<MemoryGoal> Parse(string group, string text)
    {
        if (string.IsNullOrWhiteSpace(text)) yield break;
        foreach (var raw in text.Split([';', '；']))
        {
            var name = raw.Trim();
            if (group == "arena_stage")
            {
                var slot = Regex.Match(MemoryLibrary.Normalize(name),
                    @"^([^×*@\[\]]+)(?:\[(\d),(\d),(\d)\]|\[(?<either>均可)\])?(?:@([主副]))?(?:[×*]([1-9]\d?))?$");
                if (slot.Success)
                {
                    string levels = slot.Groups[2].Success
                        ? slot.Groups[2].Value + slot.Groups[3].Value + slot.Groups[4].Value : "000";
                    int count = slot.Groups[6].Success ? int.Parse(slot.Groups[6].Value) : 1;
                    for (int n = 0; n < count; n++)
                        yield return new(group, slot.Groups[1].Value, 1, slot.Groups[5].Value, levels, slot.Groups["either"].Success);
                    continue;
                }
            }
            if (group == "stage")
            {
                var m = Regex.Match(MemoryLibrary.Normalize(name), @"^([^×*]+)[×*]([1-9][0-9]?)$");
                if (m.Success)
                {
                    yield return new(group, m.Groups[1].Value, int.Parse(m.Groups[2].Value));
                    continue;
                }
            }
            yield return new(group, name);
        }
    }

    internal string Value => Group == "arena_stage" ? Name + (Either ? "[均可]" : "") +
        (Levels == "000" ? "" : "[" + string.Join(",", Levels.ToCharArray()) + "]") +
        (Pin.Length == 0 ? "" : "@" + Pin) : Group == "stage" && Quantity > 1 ? $"{Name}×{Quantity}" : Name;
}
