using System;
using System.Linq;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Layout;
using Avalonia.Media;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal sealed partial class MemoryPicker
{
    private MemorySwitch? Pairing(string title) =>
        _library.Switches.FirstOrDefault(p => p.Left == title || p.Right == title);

    private MemoryGoal[] Targets(string title) =>
        Slots.Where(g => _library.Find(g.Group, g.Name)?.Title == title).ToArray();

    private string? SwitchConflict()
    {
        if (!Pair && Fields["mode"] == "any" && Fields["switch_mode"] == "off") return null;
        var p = _library.Switches.FirstOrDefault(p => Targets(p.Left).Length > 0 && Targets(p.Right).Length > 0);
        if (p == null) return null;
        return L($"目标互斥  ·  「{p.Left}」和「{p.Right}」同场只能启用一侧，请移除其中一张。",
                 $"目標互斥  ·  「{p.Left}」和「{p.Right}」同場只能啟用一側，請移除其中一張。");
    }

    private void LocateSwitch(string title)
    {
        _focus = Targets(title).FirstOrDefault();
        Switch("arena_stage");
        _search.Text = title;
        if (_focus != null) FocusSlot();
    }

    private Control SwitchCard(string title, bool conflict)
    {
        var item = _library.Find("arena_stage", title);
        var form = item?.Forms.FirstOrDefault();
        var selected = Targets(title);
        bool bridge = _goals.Any(g => g.Group == "transition" && _library.Find(g.Group, g.Name)?.Title == title);
        var detail = selected.Length > 0
            ? string.Join(" · ", selected.Select(g => g.Pin == "" ? L("目标", "目標") :
                g.Pin + L("面目标", "面目標")).Distinct())
            : bridge ? L("过渡卡", "過渡卡") : form?.Unique == true ? L("仅 1 张", "僅 1 張") : L("可重复", "可重複");
        string state = conflict ? L("目标互斥", "目標互斥") : detail;
        var art = Picture(_art, item, form, _role, 58, title);
        var icon = CardPreview.Marked(art, false, 0, conflict ? "!" :
            selected.Length > 0 ? "✓" : bridge ? L("过渡", "過渡") : "");
        var tile = Tile(icon, title + " · " + state, () => LocateSwitch(title), selected.Length > 0);
        var info = item == null ? title : string.Join("\n\n", item.Forms.Select(f => CardDetails(item, f, f.Name)));
        CardPreview.Details(tile, $"{state}\n{info}");
        if (conflict) tile.BorderBrush = Brush.Parse("#E05641");
        tile.Name = "ArenaSwitchCard";
        tile.Tag = title;
        tile.HorizontalContentAlignment = HorizontalAlignment.Center;
        tile.Padding = new Thickness(3);
        return tile;
    }

    private Control SwitchSettings()
    {
        var area = new StackPanel { Spacing = 8, Margin = new Thickness(2, 0, 8, 8) };
        var mode = Select("ArenaSwitchMode", [L("关闭", "關閉"), L("自动规划并恢复", "自動規劃並恢復")],
            Fields["switch_mode"] == "auto" ? 1 : 0, n =>
            {
                Fields["switch_mode"] = n == 1 ? "auto" : "off";
                Redraw();
            });
        var header = new StackPanel { Spacing = 5 };
        header.Children.Add(Columns("*,184", Text(L("选拔与本战的技能卡切换", "選拔與本戰的技能卡切換"), 15, true), mode));
        header.Children.Add(Text(L("读取当前 PLv。等级仅限切换后卡片。",
            "讀取目前 PLv。等級僅限切換後卡片。"), 12, muted: true));
        area.Children.Add(Panel(header, 12));
        var plan = Primary?.Plan ?? (Pair ? Partner?.Plan : null);
        var pairs = _library.Switches.Where(p => !plan.HasValue || _library.Find("arena_stage", p.Left)?.Plan == plan)
            .OrderByDescending(p => Targets(p.Left).Length + Targets(p.Right).Length > 0)
            .ThenBy(p => p.Level).ToArray();
        var grid = new UniformGrid { Columns = 2, VerticalAlignment = VerticalAlignment.Top };
        grid.SizeChanged += (_, _) => grid.Columns = Math.Max(1, (int)(grid.Bounds.Width / 218));
        foreach (var pair in pairs)
        {
            bool conflict = Targets(pair.Left).Length > 0 && Targets(pair.Right).Length > 0 && SwitchConflict() != null;
            var level = Text($"PLv\n{pair.Level}\n→", 12, true);
            level.TextAlignment = TextAlignment.Center;
            var pairRow = Columns("*,32,*", SwitchCard(pair.Left, conflict), level, SwitchCard(pair.Right, conflict));
            pairRow.ColumnSpacing = 4;
            var box = Panel(pairRow, 6);
            box.Margin = new Thickness(3);
            grid.Children.Add(box);
        }
        area.Children.Add(grid);
        return area;
    }

    private void SwitchNotes()
    {
        bool auto = Fields["switch_mode"] == "auto";
        _selected.Children.Add(Text(auto ? L("本次自动规划", "本次自動規劃")
            : L("保持游戏当前设置", "保持遊戲目前設定"), 15, true));
        var targets = Slots.Select(g => _library.Find(g.Group, g.Name)?.Title)
            .OfType<string>().Distinct().Where(s => Pairing(s) != null).ToArray();
        foreach (var title in targets)
        {
            var pair = Pairing(title)!;
            string side = string.Join(" / ", Targets(title).Select(g => !Pair
                ? Mode == "sub" ? "副" : "主" : g.Pin == "" ? L("任意一面", "任意一面") : g.Pin).Distinct());
            var tag = pair.Right == title ? L($"需要 PLv {pair.Level}", $"需要 PLv {pair.Level}")
                : L("原卡", "原卡");
            _selected.Children.Add(Columns("Auto,*,Auto", Text(side, 12, muted: true),
                Text(title, 13, true), Text(tag, 12)));
        }
        if (!auto) return;
        _selected.Children.Add(Text(L("选拔开放目标，本战前排除可切走的杂卡。", "選拔開放目標，本戰前排除可切走的雜卡。"), 13));
        _selected.Children.Add(Text(L("同名卡一起切换，另一侧需重新获取。", "同名卡一起切換，另一側需重新取得。"), 13));
        _selected.Children.Add(Text(L("临时影响竞技场和偶像之路。每份结束恢复，中断后下次先恢复。",
            "暫時影響競技場和偶像之路。每份結束還原，中斷後下次先還原。"), 12, muted: true));
    }

    private void ShowSwitchConflict(string conflict)
    {
        var message = Text(conflict, 13, true);
        message.Foreground = Brush.Parse("#C84D25");
        message.Name = "ArenaSwitchConflict";
        _selected.Children.Add(message);
    }
}
