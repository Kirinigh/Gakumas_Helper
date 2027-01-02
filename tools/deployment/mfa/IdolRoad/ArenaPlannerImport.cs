using System;
using System.Linq;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Layout;
using SukiUI.Controls;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal sealed partial class ArenaPlanner
{
    private sealed record ImportedMember(int Season, int Stage, int StageId, double SupportBonus,
        ArenaLoadout Member, string Notice);

    private async void OpenLink()
    {
        if (_work != null || _closed) return;
        using var dialog = new SukiWindow
        {
            Title = L("导入竞技场阵容", "匯入競技場陣容"), Width = 822, Height = 666, MinWidth = 665, MinHeight = 485,
            WindowStartupLocation = WindowStartupLocation.CenterOwner
        };
        using var lifetime = new CancellationTokenSource();
        var input = new TextBox
        {
            Name = "LineupAddress", Watermark = L("粘贴 GKTools 或 RIS 模拟器链接", "貼上 GKTools 或 RIS 模擬器連結"),
            VerticalContentAlignment = VerticalAlignment.Center
        };
        var status = Text("", 13);
        status.Name = "LineupNotice";
        var review = new StackPanel { Spacing = 8 };
        var apply = ActionButton("LineupApply", L("导入此成员", "匯入此成員"), () => dialog.Close(true), true);
        Button parse = null!;
        var cancel = ActionButton("LineupCancel", L("取消", "取消"), () => dialog.Close(false));
        ImportedMember? candidate = null;
        int position = _slot;
        bool copy = _plans.Count < ArenaDraft.Limit && Current.Stages.Any(row => row.Any(m => m != null));
        bool useBonus = true;
        parse = ActionButton("LineupPreview", L("预览", "預覽"), Parse, true);
        apply.IsEnabled = parse.IsEnabled = false;

        void Reset()
        {
            candidate = null;
            apply.IsEnabled = false;
            review.Children.Clear();
            status.Text = "";
        }

        input.TextChanged += (_, _) =>
        {
            Reset();
            parse.IsEnabled = input.IsEnabled && !string.IsNullOrWhiteSpace(input.Text);
        };
        async void Parse()
        {
            if (!parse.IsEnabled) return;
            Reset();
            parse.IsEnabled = input.IsEnabled = false;
            string link = input.Text ?? "";
            status.Text = L("正在核对卡组…", "正在核對牌組…");
            try
            {
                var payload = new { action = "import", catalog = _library.Catalog, season = _period.Number, link };
                var result = await Task.Run(() => ArenaDraft.Request<ImportedMember>(payload, lifetime.Token));
                if (!dialog.IsVisible || input.Text != link) return;
                var season = _library.Seasons.FirstOrDefault(s => s.Number == result.Season);
                if (season == null || result.Stage is < 1 or > 3 || season.Stages[result.Stage - 1].Id != result.StageId
                    || !result.Member.ValidShape() || !_items.TryGetValue(result.Member.PItemIds[0], out var actor))
                    throw new InvalidOperationException(L("请重新打开试算，核对赛程和卡池。", "請重新開啟試算，核對賽程與卡池。"));
                var members = Current.Stages[result.Stage - 1];
                var ids = members.Select(m => _items.GetValueOrDefault(m?.PItemIds[0] ?? 0)).ToArray();
                var matches = Enumerable.Range(0, 3).Where(i => ids[i]?.Owner == actor.Owner).ToArray();
                position = matches.Length == 1 ? matches[0] : _slot;
                var target = Select("LineupPosition", ids.Select((item, i) =>
                    $"#{i + 1}   " + (item?.Label ?? L("空位", "空位"))).ToArray(), position, i => position = i);
                var writing = Select("LineupDestination",
                    _plans.Count < ArenaDraft.Limit
                        ? [L("替换当前方案的位置", "取代目前方案的位置"), L("复制为新方案", "複製為新方案")]
                        : [L("替换当前方案的位置", "取代目前方案的位置")], copy ? 1 : 0, i => copy = i == 1);
                string LinkBonus() => L("用链接", "用連結") + $"  {result.SupportBonus * 100:0.####}%";
                var bonus = Select("LineupBonus", Current.SupportBonus < 0 ? [LinkBonus()] :
                    [LinkBonus(), L("沿用原值", "沿用原值") + $"  {Current.SupportBonus * 100:0.####}%"],
                    0, i => useBonus = i == 0);
                useBonus = true;
                review.Children.Add(Columns("Auto,*,Auto", Art(actor, true, 44),
                    Short(actor.Label, 16, true), Text($"第 {result.Season} 期   ·   舞台 {result.Stage}   ·   " +
                        TypeLabel(season.Stages[result.Stage - 1].Plan), 14, true)));
                review.Children.Add(Equal(new[] { "Vo", "Da", "Vi", L("体力", "體力") }
                    .Select((k, i) => Stat(k, Number(result.Member.Params[i]))).ToArray()));
                for (int i = -1; i <= 1; i++)
                {
                    int side = i;
                    string caption = RowTitle(result.Member, i);
                    int[] numbers = i < 0 ? result.Member.PItemIds : result.Member.SkillCardIdGroups[i];
                    var slots = numbers.Select((n, index) =>
                    {
                        var entry = (side < 0 ? _items : _cards).GetValueOrDefault(n);
                        var group = side < 0 ? null : result.Member.CustomizationGroups[side][index];
                        string tuning = group?.Count > 0 ? Effects(group) : "";
                        var text = Short(entry?.Name ?? "—", 12, group?.Count > 0);
                        text.TextAlignment = Avalonia.Media.TextAlignment.Center;
                        var icon = WithUpgrade(Art(entry, side < 0, 43, "—", actor.Role), entry, group?.Values.Sum() ?? 0);
                        icon.Width = 80;
                        var cell = new StackPanel { Spacing = 3, Children = { icon, text } };
                        if (entry != null) ToolTip.SetTip(cell, entry.Name + "\n" + tuning);
                        return cell;
                    }).ToArray();
                    review.Children.Add(Columns("58,*", Text(caption, 13, true), Equal(slots)));
                }
                review.Children.Add(Columns("Auto,*,Auto,183", Text(L("位置", "位置"), 13), target,
                    Text(L("全队支援", "全隊支援"), 13), bonus));
                review.Children.Add(Columns("Auto,*,Auto", Text(L("写入", "寫入"), 13), writing,
                    Short(L("其余成员保留，导入后先比较单人。", "其餘成員保留，匯入後先比較單人。"), 12, muted: true)));
                status.Text = (season.Number == _period.Number ? "" :
                    L($"比较期数将切到第 {season.Number} 期。", $"比較期數將切到第 {season.Number} 期。")) + result.Notice;
                candidate = result;
                apply.IsEnabled = true;
            }
            catch (Exception ex)
            {
                if (dialog.IsVisible) status.Text = ex.Message;
            }
            finally
            {
                if (dialog.IsVisible) parse.IsEnabled = input.IsEnabled = true;
            }
        }

        var layout = Rows("Auto,Auto,*,Auto", Columns("*,Auto", input, parse),
            Text(L("每条链接导入一位成员。保留两排顺序和定制，主回忆按专属道具确定。", "每條連結匯入一位成員。保留兩排順序和定制，主回憶依專屬道具決定。"), 13, muted: true),
            Scroll(review), Columns("*,Auto", status, Row(cancel, apply)));
        layout.Margin = new Thickness(18, 12, 18, 15);
        dialog.Content = layout;
        dialog.Opened += (_, _) => input.Focus();
        dialog.Closed += (_, _) => lifetime.Cancel();
        dialog.KeyDown += (_, e) =>
        {
            if (e.Key == Key.Escape) dialog.Close(false);
            else if (e.Key == Key.Enter && input.IsFocused) Parse();
        };
        if (!await dialog.ShowDialog<bool>(this) || candidate == null || _closed) return;

        var targetPlan = ArenaDraft.Copy(Current);
        if (useBonus) targetPlan.SupportBonus = candidate.SupportBonus;
        targetPlan.Stages[candidate.Stage - 1][position] = candidate.Member;
        if (copy)
        {
            targetPlan.Name = _items[candidate.Member.PItemIds[0]].Label;
            if (targetPlan.Name.Length > 32) targetPlan.Name = L("导入方案 ", "匯入方案 ") + Letter(_plans.Count);
            _plan = _plans.Count;
            _plans.Add(targetPlan);
        }
        else _plans[_plan] = targetPlan;
        _period = _library.Seasons.Single(s => s.Number == candidate.Season);
        (_stage, _slot, _mode) = (candidate.Stage - 1, position, 0);
        Changed();
        _seasonChoice.SelectedIndex = Array.IndexOf(_library.Seasons, _period);
        _modeChoice.SelectedIndex = _mode;
        Refresh();
        _status.Text = L($"已导入方案 {Letter(_plan)} · {Scope}，保存后保留。",
            $"已匯入方案 {Letter(_plan)} · {Scope}，儲存後保留。");
    }
}
