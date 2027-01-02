using System;
using System.Globalization;
using System.Linq;
using System.Collections.Generic;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal sealed partial class ArenaPlanner
{
    private string Scope => _mode switch
    {
        0 => $"舞台 {_stage + 1}  ·  #{_slot + 1}",
        1 => $"舞台 {_stage + 1}  ·  " + L("三人", "三人"),
        _ => L("全队 · 九人", "全隊 · 九人")
    };

    private async Task Calculate()
    {
        if (_work != null) return;
        _scores = null;
        Results();
        DrawEditor();
        var input = new { action = "compare", catalog = _library.Catalog, plans = _plans,
            reference = _reference, mode = Modes[_mode], stage = _stage + 1, slot = _slot + 1,
            season = _period.Number, engine = _engine, samples = Counts[_count] };
        await Run(L("正在试算…", "正在試算…") + "   " + Scope, async token =>
        {
            var result = await Task.Run(() => ArenaDraft.Request<ArenaComparison>(input, token), token);
            if (_closed || token.IsCancellationRequested) return;
            if (result.Results.Length != _plans.Count || result.Samples != Counts[_count]
                || result.Results.Any(v => v.Stages.Length != (_mode == 2 ? 3 : 1)
                    || v.Stages.Where((s, j) => s.Number != (_mode == 2 ? j + 1 : _stage + 1)
                        || s.Members.Length != (_mode == 0 ? 1 : 3)).Any()))
                throw new InvalidOperationException(L("分数不完整，请重新试算。", "分數不完整，請重新試算。"));
            _scores = result;
            _status.Text = result.Notice;
            Refresh();
        });
    }

    private void Results()
    {
        _picking = false;
        _right.Children.Clear();
        var heading = Text(_scores == null ? L("编成一览", "編成一覽") : L("得分对比", "得分對比"), 17, true);
        var head = Columns("*,Auto", heading, Short(Scope, 13, true, muted: true));
        var sheets = new StackPanel { Spacing = 9 };
        if (_scores == null)
        {
            var row = Short(L("点选卡图替换内容，也可以复制方案后只改一张卡。", "點選卡圖替換內容，也可以複製方案後只改一張卡。"), 13, muted: true);
            sheets.Children.Add(row);
            for (int i = 0; i < 3; i++) sheets.Children.Add(Overview(i));
            var hint = Text(L("均分不含第一名加成。两套以上可以比较对战结果。", "均分不含第一名加成。兩套以上可比較對戰結果。"), 12, muted: true);
            _right.Children.Add(Rows("Auto,*,Auto", head, Scroll(sheets), hint));
            return;
        }
        var comparison = _scores;
        var parts = comparison.Revision.Split(':');
        string engine = comparison.Engine == "gka" ? $"GKArenaTool {parts.ElementAtOrDefault(1)}"
            : "RIS " + comparison.Revision[..Math.Min(8, comparison.Revision.Length)];
        var source = Short($"{engine}   ·   {Number(comparison.Samples)} 次 / 人   ·   " +
            L("种子", "種子") + $" {comparison.Seed}", 12, muted: true);
        source.Name = "PlannerSource";
        ToolTip.SetTip(source, comparison.Revision);
        sheets.Children.Add(source);
        foreach (int i in Enumerable.Range(0, _plans.Count).OrderByDescending(i => comparison.Results[i].Summary.Mean))
            sheets.Children.Add(ScorePanel(i, comparison));
        string note = _mode == 0
            ? L("超分率表示单人分数高于对照的比例。", "超分率表示單人分數高於對照的比例。")
            : L("胜率单独计算舞台第一名的 20% 加成。", "勝率另計舞台第一名的 20% 加成。")
              + (_mode == 2 ? L("三局两胜。", "三局兩勝。") : "");
        var footer = Text(L("按原始均分排序。", "依原始均分排序。") + (_plans.Count > 1 ? note : ""), 12, muted: true);
        _right.Children.Add(Rows("Auto,*,Auto", head, Scroll(sheets), footer));
    }

    private Control Overview(int stage)
    {
        var info = _period.Stages[stage];
        var stack = new StackPanel { Spacing = 5 };
        stack.Children.Add(Short($"舞台 {stage + 1}    {TypeLabel(info.Plan)}   ·   {info.Turns}T", 13, true));
        for (int i = 0; i < 3; i++)
        {
            int slot = i;
            var member = Current.Stages[stage][slot];
            var item = _items.GetValueOrDefault(member?.PItemIds[0] ?? 0);
            string label = item?.Label ?? L("待编成", "待編成");
            string stats = member == null ? "—" : string.Join(" / ", member.Params);
            var content = Columns("Auto,Auto,*,Auto", Text($"#{slot + 1}", 11, muted: true), Art(item, true, 28),
                Short(label, 12, true), Short(stats, 11, muted: true));
            content.ColumnSpacing = 5;
            var pick = FittedTile(content, label, () =>
            {
                if ((_mode != 2 && stage != _stage) || (_mode == 0 && slot != _slot)) Changed(false);
                _stage = stage;
                _slot = slot;
                Refresh();
            }, stage == _stage && slot == _slot);
            pick.Padding = new Thickness(7, 3);
            ToolTip.SetTip(pick, label + "\nVo / Da / Vi / " + L("体力", "體力"));
            stack.Children.Add(pick);
        }
        return RoadView.Panel(stack, 9);
    }

    private Control ScorePanel(int i, ArenaComparison comparison)
    {
        var record = comparison.Results[i];
        var summary = record.Summary;
        bool reference = i == _reference;
        string Rate(int n) => ((double)n / comparison.Samples).ToString("P2", CultureInfo.InvariantCulture).Replace(" ", "");
        double delta = summary.Mean - comparison.Results[_reference].Summary.Mean;
        string vs = reference ? L("★ 对照", "★ 對照") : record.Same ? L("相同编成", "相同編成")
            : (delta > 0 ? "+" : "") + Number(delta);
        var title = Short($"{Letter(i)}    {_plans[i].Name}", 14, true);
        var inspect = Mini("ScoreEdit" + i, L("编辑", "編輯"), () => { _plan = i; Refresh(); });
        // Results are sorted by score. Keep the original plan index and the
        // physical seat, even if the editor shows a different plan or member.
        void Send(int stage, int slot)
        {
            if (_work != null || _closed || _scores != comparison) return;
            (_plan, _stage, _slot) = (i, stage, slot);
            Refresh();
            _ = Train();
        }
        var roster = new StackPanel { Spacing = 4, IsVisible = false };
        var train = Mini("ScoreTrain" + i, _mode == 0 ? L("练卡", "練卡") : L("选人练卡", "選人練卡"), () =>
        {
            if (_mode == 0) { Send(_stage, _slot); return; }
            if (roster.Children.Count == 0)
                foreach (var stage in record.Stages)
                foreach (var (slot, mean) in stage.Members.Index())
                {
                    int row = stage.Number - 1;
                    var member = _plans[i].Stages[row][slot]!;
                    var actor = _items[member.PItemIds[0]];
                    var content = Columns("Auto,Auto,*,Auto", Text($"舞台 {stage.Number}  #{slot + 1}", 12),
                        Art(actor, true, 24), Short(actor.Label, 12, true), Text(Number(mean), 12, true));
                    var select = FittedTile(content, actor.Label, () => Send(row, slot), false);
                    select.Name = $"ScoreTrain{i}_{row}_{slot}";
                    roster.Children.Add(select);
                }
            roster.IsVisible = !roster.IsVisible;
        });
        var header = Columns("*,Auto,Auto,Auto", title, Text(vs, 14, true, muted: !reference), inspect, train);
        ToolTip.SetTip(title, _plans[i].Name);
        Control Metric(string label, string value)
        {
            var text = Short(value, 17, true);
            void Color() => text.Foreground = text.ActualThemeVariant == Avalonia.Styling.ThemeVariant.Dark
                ? Brush.Parse("#93C6FF") : Brush.Parse("#1554B5");
            text.ActualThemeVariantChanged += (_, _) => Color();
            Color();
            return new StackPanel { Spacing = 3, Children = { Short(label, 12, muted: true), text } };
        }
        var amount = Metric(L("原始均分", "原始均分"), Number(summary.Mean));
        amount.Name = $"ScoreMean{i}";
        var line = new StackPanel { Spacing = 7, Name = $"PlannerScore{i}", Children = { header, roster } };
        var median = Metric(L("中位数", "中位數"), Number(summary.Median));
        var third = record.Wins is int wins ? Metric(L($"对 {Letter(_reference)} ", $"對 {Letter(_reference)} ") +
            (_mode == 0 ? "超分率" : L("胜率", "勝率")), Rate(wins))
            : Metric(L("最高分", "最高分"), Number(summary.Max));
        if (record.Wins is int winCount)
            ToolTip.SetTip(third, L($"{winCount} 胜  ·  {comparison.Samples - winCount - record.Ties} 负  ·  {record.Ties} 平或未定",
                $"{winCount} 勝  ·  {comparison.Samples - winCount - record.Ties} 負  ·  {record.Ties} 平或未定"));
        line.Children.Add(Equal(amount, median, third));
        var bar = new ProgressBar { Height = 6, Minimum = 0, Maximum = Math.Max(1, comparison.Results.Max(r => r.Summary.Mean)),
            Value = summary.Mean, Foreground = Brush.Parse(reference ? "#568AE3" : "#29AC9D") };
        line.Children.Add(bar);
        var spread = Short(L("中间 50%   ", "中間 50%   ") + $"{Number(summary.Q1)} – {Number(summary.Q3)}", 12, muted: true);
        if (record.Interval is [var lower, var upper])
        {
            var range = Short(L("95% 区间 ", "95% 區間 ") + $"{lower * 100:F1}–{upper * 100:F1}%", 12, muted: true);
            ToolTip.SetTip(range, L("95% 区间仅反映抽样波动，不含模拟与游戏规则的偏差。",
                "95% 區間僅反映抽樣波動，不含模擬與遊戲規則的偏差。"));
            line.Children.Add(Columns("*,Auto", spread, range));
        }
        else line.Children.Add(spread);
        if (_mode != 0)
        {
            foreach (var s in record.Stages)
            {
                string members = string.Join("  /  ", s.Members.Select(Number));
                string text = _mode == 2 ? $"舞台 {s.Number}   {Number(s.Mean)}" : L("三人均分", "三人均分");
                var detail = Columns("Auto,*", Short(text, 12, true), Short(members, 12, muted: true));
                if (s.Wins.HasValue && _mode == 2) line.Children.Add(Columns("*,Auto", detail, Text(Rate(s.Wins.Value), 12, true)));
                else line.Children.Add(detail);
                ToolTip.SetTip(detail, members);
            }
        }
        return RoadView.Panel(line, 12);
    }
}
