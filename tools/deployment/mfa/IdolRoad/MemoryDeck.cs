using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;

namespace MFAAvalonia.Helper;

// The compact task summary and both full editors use the same per-copy
// assignment. Settings is the current draft, never a second set of goals.
internal sealed class MemoryDeck(MemoryLibrary library, Dictionary<string, string> settings, string primaryId)
{
    internal string Mode => settings.GetValueOrDefault("arena", "off");
    internal bool Active => Mode != "off";
    internal bool Pair => Mode is "pair" or "reverse";
    internal MemoryIdol? Primary => library.Idols.FirstOrDefault(i => i.Id == primaryId);
    internal MemoryIdol? Partner => Primary is { } actor ? library.Idols.FirstOrDefault(i =>
        i.Id == settings.GetValueOrDefault("partner") && i.Role == actor.Role && i.Plan == actor.Plan) : null;

    internal MemoryForm? Form(MemoryGoal goal) => library.Find(goal.Group, goal.Name)?.Forms
        .FirstOrDefault(f => goal.Either ? f.Grade == 1 : f.Name == MemoryLibrary.Normalize(goal.Name));
    internal MemoryRank Rank(string side) =>
        library.Ranks.FirstOrDefault(r => r.Rank == settings[side == "主" ? "rank" : "sub_rank"]) ??
        library.Ranks.First(r => r.Rank == "SSS");

    // A small local preview avoids a Python process on each +/- click.
    // Saving always runs the canonical planner, including exact card/grade validation.
    internal (MemoryGoal[] Main, MemoryGoal[] Sub)? LayoutFor(MemoryGoal[] slots, bool editing)
    {
        if (slots.Length > (Pair || !Active ? 12 : 6)) return null;
        var forms = slots.Select(Form).ToArray();
        var main = Rank("主");
        var sub = Rank("副");
        var subOwner = Pair ? Partner?.Id : primaryId;
        bool Fits(int mask, string face, string? owner, MemoryRank rank, out int cost)
        {
            int personal = 0, ordinary = 0, special = 0, custom = 0;
            cost = 0;
            for (int n = 0; n < slots.Length; n++)
            {
                if ((mask & (1 << n)) == 0) continue;
                var form = forms[n];
                var slot = slots[n];
                if (form == null || form.Origin == "other" || slot.Pin != "" && slot.Pin != face) return false;
                if (form.Origin == "idol")
                {
                    personal++;
                    if (!string.IsNullOrEmpty(owner) && form.Owner != owner) return false;
                }
                else
                {
                    ordinary++;
                    if (form.Origin == "support") special++;
                    else if (slot.Levels != "000") custom++;
                }
                if (cost >= 0) cost = form.Cost is int value ? cost + value : -1;
            }
            return personal <= 1 && ordinary <= 5 && special <= 1 && custom <= rank.Custom;
        }
        int all = (1 << slots.Length) - 1, best = -1;
        (int, int, int) score = (int.MaxValue, 0, 0);
        for (int mask = 0; mask <= all; mask++)
        {
            int n = BitOperations.PopCount((uint)mask);
            int first = Mode == "reverse" ? slots.Length - n : n;
            if (!Pair && Active && mask != (Mode == "sub" ? 0 : all)) continue;
            if (!editing && (Pair || !Active) && first * 2 < slots.Length) continue;
            if (!Fits(mask, "主", primaryId, main, out int a) || !Fits(all ^ mask, "副", subOwner, sub, out int b))
                continue;
            int over = Math.Max(0, a - (main.Upper ?? 9999)) + Math.Max(0, b - (sub.Upper ?? 9999));
            var next = (over, Math.Abs(first * 2 - slots.Length), Math.Abs(Math.Max(a, 0) - Math.Max(b, 0)));
            // Resolve ties in the same input order as Python's combinations
            // for the side farmed first, including a sub-first session.
            int difference = (best ^ mask) & -(best ^ mask);
            if (next.CompareTo(score) < 0 || next == score && ((mask & difference) != 0) == (Mode != "reverse"))
                (best, score) = (mask, next);
        }
        if (best == -1) return null;
        return (slots.Where((_, i) => (best & (1 << i)) != 0).ToArray(),
                slots.Where((_, i) => (best & (1 << i)) == 0).ToArray());
    }

    internal IEnumerable<(string Side, MemoryGoal[] Goals)> Rows(MemoryGoal[] main, MemoryGoal[] sub)
    {
        if (Mode == "reverse") yield return ("副", sub);
        if (Mode != "sub" || main.Length > 0) yield return ("主", main);
        if (Mode != "reverse" && (Mode != "main" || sub.Length > 0)) yield return ("副", sub);
    }

    // Keep the same six physical positions in the import preview and the editable deck.
    internal MemoryGoal?[] OrderedSlots(MemoryGoal[] goals)
    {
        var cells = new MemoryGoal?[6];
        cells[0] = goals.SingleOrDefault(g => Form(g)?.Origin == "idol");
        cells[1] = goals.SingleOrDefault(g => Form(g)?.Origin == "support");
        var ordinary = goals.Where(g => Form(g)?.Origin == "ordinary").ToArray();
        Array.Copy(ordinary, 0, cells, ordinary.Length == 5 ? 1 : 2, ordinary.Length);
        return cells;
    }
}
