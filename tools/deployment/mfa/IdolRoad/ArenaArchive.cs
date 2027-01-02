using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace MFAAvalonia.Helper;

/// <summary>Read-only display of existing own-score samples. Only the agent decides whether they can be reused.</summary>
internal sealed record ArenaArchive(int Season, int? Grade, bool ManualGrade, double Support,
    ArenaArchive.Result Latest, ArenaArchive.Result? Other)
{
    internal sealed record Stage(long Mean, long?[] Members);
    internal sealed record Result(string Engine, int Count, DateTimeOffset? Saved, Stage[] Stages);
    private static readonly Regex GkRevision = new(
        @"\Agka-v[1-9]\d*:\d+\.\d+\.\d+:[0-9a-f]{40}:[0-9a-f]{64}\z", RegexOptions.CultureInvariant);
    private static readonly Regex RisRevision = new(@"\A[0-9a-f]{40}\z", RegexOptions.CultureInvariant);

    // Older files and historical variants have only the revision. As in own_cache.py,
    // the selected option and the source of the stage schedule do not identify the scores.
    private static string Engine(JsonElement result)
    {
        var revision = result.GetProperty("upstream_commit").GetString() ?? "";
        if (GkRevision.IsMatch(revision)) return "gka";
        if (RisRevision.IsMatch(revision)) return "ris";
        throw new InvalidDataException();
    }

    internal static ArenaArchive Load(string path)
    {
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete);
        if (file.Length > 64L * 1024 * 1024) throw new InvalidDataException();
        using var document = JsonDocument.Parse(file);
        var root = document.RootElement;
        int version = root.GetProperty("schema_version").GetInt32();
        var snapshot = root.GetProperty("own_snapshot");
        int season = snapshot.GetProperty("season").GetInt32();
        var ids = snapshot.GetProperty("stageIds").EnumerateArray().Select(id => id.GetInt32()).ToArray();
        var team = snapshot.GetProperty("own_team");
        var lineup = team.GetProperty("stages");
        if (version is not (1 or 2) || season < 1 || ids.Length != 3 || ids.Distinct().Count() != 3
            || ids.Any(id => id < 1) || lineup.GetArrayLength() != 3) throw new InvalidDataException();
        bool manual = version == 2 && root.TryGetProperty("grade_override", out var value) && value.ValueKind != JsonValueKind.Null;
        int? grade = manual ? root.GetProperty("grade_override").GetInt32()
            : snapshot.TryGetProperty("arena_grade", out var found) ? found.GetInt32() : null;
        if (grade is < 1 or > 7) throw new InvalidDataException();

        Result ReadResult(JsonElement scores)
        {
            int count = scores.GetProperty("simulations").GetInt32();
            var stages = scores.GetProperty("stages");
            if (count < 1 || stages.GetArrayLength() != 3 || scores.GetProperty("season").GetInt32() != season
                || !scores.GetProperty("stageIds").EnumerateArray().Select(id => id.GetInt32()).SequenceEqual(ids))
                throw new InvalidDataException();
            var rows = new Stage[3];
            long Mean(long sum) => checked(sum + count / 2) / count;
            for (int i = 0; i < 3; i++)
            {
                var members = lineup[i].GetProperty("members");
                var samples = stages[i].GetProperty("member_scores");
                if (lineup[i].GetProperty("stageId").GetInt32() != ids[i]
                    || stages[i].GetProperty("stage_id").GetInt32() != ids[i]
                    || stages[i].GetProperty("stage_number").GetInt32() != i + 1
                    || members.GetArrayLength() is < 1 or > 3 || samples.GetArrayLength() != members.GetArrayLength())
                    throw new InvalidDataException();
                long total = 0;
                var averages = new long?[3];
                for (int m = 0; m < members.GetArrayLength(); m++)
                {
                    int slot = members[m].GetProperty("slot").GetInt32() - 1;
                    if (slot is < 0 or > 2 || averages[slot] != null || samples[m].GetArrayLength() != count)
                        throw new InvalidDataException();
                    long sum = 0;
                    foreach (var sample in samples[m].EnumerateArray())
                    {
                        long score = sample.GetInt64();
                        if (score < 0) throw new InvalidDataException();
                        sum = checked(sum + score);
                    }
                    averages[slot] = Mean(sum);
                    total = checked(total + sum);
                }
                rows[i] = new Stage(Mean(total), averages);
            }
            DateTimeOffset? saved = scores.TryGetProperty("saved_at_utc", out var time)
                && time.ValueKind == JsonValueKind.String && time.TryGetDateTimeOffset(out var stamp)
                    ? stamp.ToLocalTime() : null;
            return new Result(Engine(scores), count, saved, rows);
        }

        var active = ReadResult(root);
        Result? other = null;
        if (root.TryGetProperty("score_variants", out var history) && history.ValueKind == JsonValueKind.Array)
        {
            foreach (var variant in history.EnumerateArray().Take(3))
            {
                try
                {
                    if (Engine(variant) == active.Engine) continue;
                    other = ReadResult(variant);
                    break;
                }
                catch (Exception e) when (Unreadable(e)) { /* A damaged alternative cannot invalidate the main view. */ }
            }
        }
        return new ArenaArchive(season, grade, manual, team.GetProperty("supportBonus").GetDouble(), active, other);
    }

    internal static bool Unreadable(Exception e) => e is IOException or UnauthorizedAccessException
        or InvalidDataException or JsonException or InvalidOperationException or KeyNotFoundException
        or FormatException or OverflowException;
}
