using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using Newtonsoft.Json.Serialization;
using static MFAAvalonia.Helper.MemoryView;

namespace MFAAvalonia.Helper;

internal sealed class ArenaLoadout
{
    public int[] Params { get; set; } = new int[4];
    public int[] PItemIds { get; set; } = new int[4];
    public int[][] SkillCardIdGroups { get; set; } = [new int[6], new int[6]];
    public Dictionary<int, int>[][] CustomizationGroups { get; set; } = Enumerable.Range(0, 2)
        .Select(_ => Enumerable.Range(0, 6).Select(_ => new Dictionary<int, int>()).ToArray()).ToArray();
    public bool[][] ExcludedDuplicateGroups { get; set; } = [new bool[6], new bool[6]];

    internal bool ValidShape() => Params?.Length == 4 && PItemIds?.Length == 4
        && SkillCardIdGroups?.Length == 2 && SkillCardIdGroups.All(r => r?.Length == 6)
        && CustomizationGroups?.Length == 2 && CustomizationGroups.All(r => r?.Length == 6 && r.All(g => g != null))
        && ExcludedDuplicateGroups?.Length == 2 && ExcludedDuplicateGroups.All(r => r?.Length == 6);
}

internal sealed class ArenaPlan
{
    public string Name { get; set; } = "";
    public double SupportBonus { get; set; }
    public ArenaLoadout?[][] Stages { get; set; } = [new ArenaLoadout?[3], new ArenaLoadout?[3], new ArenaLoadout?[3]];

    internal bool ValidShape() => Name is { Length: <= 32 } && SupportBonus is >= 0 and <= 1
        && Stages?.Length == 3 && Stages.All(row => row?.Length == 3 && row.All(m => m == null || m.ValidShape()));
}

internal sealed record ArenaChoice(int Id, string Name, string Plan, string Source, string Rarity, int Owner, int Idol,
    string Label, string Asset, string Role, int[] Slots, bool Upgraded, string Description, Dictionary<int, int>[]? Groups,
    int PairId = 0, int[]? Branches = null);
internal sealed record ArenaStage(int Id, string Plan, double[] Criteria, int Turns);
internal sealed record ArenaPeriod(int Number, bool Preview, ArenaStage[] Stages);
internal sealed record ArenaLibrary(string Catalog, ArenaPlan? Archive, int? ArchiveSeason, string Notice, ArenaPeriod[] Seasons,
    ArenaChoice[] Cards, ArenaChoice[] Items, Dictionary<int, string> Effects, Dictionary<string, string> Icons,
    Dictionary<int, int[]>? Prices = null);
internal sealed record ArenaSpread(double Mean, double Q1, double Median, double Q3, int Min, int Max);
internal sealed record ArenaStageScore(int Number, double Mean, double[] Members, int? Wins);
internal sealed record ArenaPlanScore(ArenaSpread Summary, ArenaStageScore[] Stages, int? Wins, int? Ties, bool Same, double[]? Interval);
internal sealed record ArenaComparison(string Engine, string Revision, string Notice, int Samples, int Seed,
    ArenaPlanScore[] Results);

/// <summary>Only a saved worksheet is editable. Capture metadata and simulated samples are never saved here.</summary>
internal sealed record ArenaDraft(int Season, int Reference, List<ArenaPlan> Plans, string Catalog)
{
    internal const int Limit = 6;
    internal static readonly JsonSerializerSettings Json = new()
    {
        ContractResolver = new CamelCasePropertyNamesContractResolver(), MaxDepth = 24
    };
    internal static T Copy<T>(T item) =>
        JsonConvert.DeserializeObject<T>(JsonConvert.SerializeObject(item, Json), Json)!;

    private static string FileName => Path.Combine(AppPaths.InstallRoot, ".local", "arena-win-rate", "planner-v1.json");

    internal static ArenaDraft? Load()
    {
        if (!File.Exists(FileName)) return null;
        var draft = JsonConvert.DeserializeObject<ArenaDraft>(File.ReadAllText(FileName), Json);
        if (draft?.Plans is not { Count: > 0 and <= Limit } || draft.Reference < 0 || draft.Reference >= draft.Plans.Count
            || !draft.Plans.All(p => p != null && p.ValidShape())) throw new InvalidDataException();
        return draft;
    }

    internal void Save()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(FileName)!);
        string temp = FileName + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllText(temp, JsonConvert.SerializeObject(this, Json));
            File.Move(temp, FileName, overwrite: true);
        }
        finally { File.Delete(temp); }
    }

    internal static async Task<T> Request<T>(object input, CancellationToken cancellation)
    {
        string root = AppPaths.InstallRoot;
        string script = Path.Combine(root, "agent", "arena_winrate", "planner.py");
        string python = Path.Combine(root, "python", "python.exe");
        if (!File.Exists(python) || !File.Exists(script))
            throw new IOException(L("缺少本机试算组件。", "缺少本機試算元件。"));
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellation);
        timeout.CancelAfter(TimeSpan.FromSeconds(200));
        var token = timeout.Token;
        var info = new ProcessStartInfo(python)
        {
            WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            StandardInputEncoding = new UTF8Encoding(false), StandardOutputEncoding = Encoding.UTF8,
            ArgumentList = { "-I", "-B", "-X", "utf8", script }
        };
        using var worker = Process.Start(info) ?? throw new IOException("无法启动试算。");
        try
        {
            var output = worker.StandardOutput.ReadToEndAsync(token);
            var errors = worker.StandardError.ReadToEndAsync(token);
            await worker.StandardInput.WriteAsync(JsonConvert.SerializeObject(input, Json).AsMemory(), token);
            worker.StandardInput.Close();
            await worker.WaitForExitAsync(token);
            await errors;
            var data = await output;
            if (worker.ExitCode != 0) throw new IOException("试算程序未正常返回。");
            var message = JsonConvert.DeserializeAnonymousType(data, new { error = "" });
            if (!string.IsNullOrEmpty(message?.error)) throw new InvalidOperationException(message.error);
            return JsonConvert.DeserializeObject<T>(data, Json) ?? throw new InvalidDataException();
        }
        finally
        {
            if (!worker.HasExited) worker.Kill(entireProcessTree: true);
        }
    }
}
