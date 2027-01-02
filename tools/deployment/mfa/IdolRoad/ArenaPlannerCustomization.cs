using System;
using System.Collections.Generic;
using System.Linq;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal sealed partial class ArenaPlanner
{
    private static bool EqualLevels(Dictionary<int, int> a, Dictionary<int, int> b) =>
        a.Count == b.Count && a.All(step => b.TryGetValue(step.Key, out int n) && n == step.Value);

    private static bool Legal(ArenaChoice form, Dictionary<int, int> levels) =>
        levels.Count == 0 || form.Upgraded && form.Groups?.Any(g => EqualLevels(levels, g)) == true;

    private string EffectLabel(int id)
    {
        string text = _library.Effects.GetValueOrDefault(id, $"#{id}");
        return text switch
        {
            "開始時手札に入る" => L("加入初始手牌", "加入初始手牌"),
            "レッスン中1回の制限削除" => L("移除每场一次限制", "移除每場一次限制"),
            "スキルカード強化追加" => L("追加技能卡强化", "追加技能卡強化"),
            "スキルカード使用数+" => L("技能卡使用次数＋", "技能卡使用次數＋"),
            _ => text.Replace("パラメータ上昇回数", L("参数提升次数", "參數提升次數"))
                .Replace("パラメータ", L("参数", "參數")).Replace("コスト値-", L("费用降低", "費用降低"))
                .Replace("やる気", L("干劲", "幹勁")).Replace("元気", L("元气", "元氣"))
                .Replace("全力値", "全力值").Replace("強気", L("强气", "強氣")).Replace("好調", L("好调", "好調"))
                .Replace("絶", L("绝", "絕")).Replace("消費体力減少", L("降低体力消耗", "降低體力消耗"))
                .Replace("体力消費", L("体力消耗", "體力消耗")).Replace("効果", "效果")
                .Replace("変更", L("变更", "變更")).Replace("成長", L("成长", "成長"))
                .Replace("持続", L("持续", "持續"))
        };
    }

    private void EditCustomizations(StackPanel detail, ArenaChoice form, Dictionary<int, int> levels, Action refresh)
    {
        var groups = form.Groups ?? [];
        if (groups.Length == 0 && levels.Count == 0)
        {
            detail.Children.Add(Short(L("无可选定制", "無可選定制"), 13, muted: true));
            return;
        }
        int cap = groups.Select(g => g.Values.Sum()).DefaultIfEmpty(0).Max();
        int used = levels.Values.Sum();
        int[] Prices(int id) => _library.Prices?.GetValueOrDefault(id) ?? [];
        string cost = levels.All(p => Prices(p.Key).Length >= p.Value)
            ? $"   ·   {levels.Sum(p => Prices(p.Key).Take(p.Value).Sum())} P" : "";
        var clear = Mini("PickReset", "清空定制", () => { levels.Clear(); refresh(); }, used != 0);
        var total = Short($"定制   {used}/{cap}{cost}", 15, true);
        total.Name = "PickBudget";
        detail.Children.Add(Columns("*,Auto", total, clear));
        if (!Legal(form, levels))
            detail.Children.Add(Text(L("原定制超出当前可选范围，请减少或清空。", "原定制超出目前可選範圍，請減少或清空。"), 13));

        string[] palette = ["#E3638A", "#3E91D8", "#DCA028"];
        var branches = form.Branches ?? groups.SelectMany(g => g.Keys).Distinct().ToArray();
        foreach (var (index, id) in branches.Index())
        {
            int count = levels.GetValueOrDefault(id);
            int limit = groups.Select(g => g.GetValueOrDefault(id)).DefaultIfEmpty(0).Max();
            if (limit == 0 && count == 0) continue;
            var prices = Prices(id);
            var label = EffectLabel(id);
            var name = Text(label, 13, true);
            var color = new Border { Width = 4, Background = Brush.Parse(palette[index % palette.Length]),
                CornerRadius = new CornerRadius(2) };
            void SetLevel(int n)
            {
                if (n == 0) levels.Remove(id);
                else levels[id] = n;
                refresh();
            }
            var minus = Small("−", L("减少", "減少") + label, () => SetLevel(count - 1));
            minus.Name = "PickLess" + id;
            minus.IsEnabled = count > 0;
            var plus = Small("＋", L("增加", "增加") + label, () => SetLevel(count + 1));
            plus.Name = "PickMore" + id;
            plus.IsEnabled = Legal(form, new Dictionary<int, int>(levels) { [id] = count + 1 });
            var amount = Short($"{count}/{limit}", 13, true);
            amount.Name = "PickLevel" + id;
            amount.HorizontalAlignment = HorizontalAlignment.Center;
            var next = Short(count >= limit ? "MAX" : count < prices.Length ? $"{prices[count]} P" : "", 12, muted: true);
            var row = Columns("4,*,44,32,30,32", color, name, next, minus, amount, plus);
            row.ColumnSpacing = 7;
            Hover(row, _library.Effects.GetValueOrDefault(id, label) + (prices.Length > 0
                ? "\n" + string.Join("  →  ", prices.Select(p => $"{p} P")) : ""));
            detail.Children.Add(row);
        }
    }
}
