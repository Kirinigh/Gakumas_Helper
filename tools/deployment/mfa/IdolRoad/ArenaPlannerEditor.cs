using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using Avalonia.Media.Imaging;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.VisualTree;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal sealed partial class ArenaPlanner
{
    private static string TypeLabel(string plan) => Plan(plan switch { "sense" => 1, "logic" => 2, "anomaly" => 3, _ => 0 });

    private static Grid Equal(params Control[] controls)
    {
        var row = Columns(string.Join(",", Enumerable.Repeat("*", controls.Length)), controls);
        row.ColumnSpacing = 6;
        return row;
    }

    // The themed button presenter measures its content at natural width. Constrain long
    // Japanese titles so the rightmost stat and upgrade count remain inside the tile.
    private static Button FittedTile(Control content, string label, Action click, bool selected)
    {
        var button = Tile(content, label, click, selected);
        button.SizeChanged += (_, _) =>
        {
            double available = button.Bounds.Width - button.Padding.Left - button.Padding.Right - 4;
            if (available > 0) content.Width = Math.Floor(available);
        };
        return button;
    }

    private Button Mini(string name, string title, Action click, bool enabled = true)
    {
        var button = Small(title, title, click);
        button.Name = name;
        button.IsEnabled = enabled;
        return button;
    }

    private Control SheetControls()
    {
        var tabs = Row();
        for (int i = 0; i < _plans.Count; i++)
        {
            int index = i;
            string label = Letter(i) + (i == _reference ? " ★" : "");
            var tab = Tile(Text(label, 14, true), label, () => { _plan = index; Refresh(); }, i == _plan);
            tab.Name = "Plan" + Letter(i);
            ToolTip.SetTip(tab, _plans[i].Name);
            tabs.Children.Add(tab);
        }
        bool room = _plans.Count < ArenaDraft.Limit;
        var add = Row(
            Mini("PlanCopy", L("复制", "複製"), () =>
            {
                var copy = ArenaDraft.Copy(Current);
                copy.Name = L("方案", "方案") + " " + Letter(_plans.Count);
                Add(copy);
            }, room),
            Mini("PlanArchive", L("从己方添加", "從己方新增"), () => Add(ArenaDraft.Copy(_library.Archive!)),
                room && _library.Archive != null),
            Mini("PlanBlank", L("＋ 空白", "＋ 空白"), () => Add(Blank()), room));
        var name = new TextBox { Name = "PlanName", Text = Current.Name, MaxLength = 32, Watermark = L("方案名", "方案名稱") };
        var plan = Current;
        name.TextChanged += (_, _) =>
        {
            if (!name.IsAttachedToVisualTree() || plan.Name == name.Text) return;
            plan.Name = name.Text ?? "";
            _dirty = true;
            _status.Text = L("方案尚未保存。", "方案尚未儲存。");
            if (!_picking) Results();
        };
        var favorite = Mini("PlanBaseline", _reference == _plan ? L("★ 对照", "★ 對照") : L("设为对照", "設為對照"),
            () => { _reference = _plan; Changed(); Refresh(); }, _reference != _plan);
        var delete = Mini("PlanRemove", _confirmDelete ? L("确认移除", "確認移除") : "移除", Remove, _plans.Count > 1);
        return new StackPanel { Spacing = 6, Children = {
            Columns("*,Auto", tabs, add),
            Columns("Auto,*,Auto,Auto", Text(L("方案 ", "方案 ") + Letter(_plan), 13, true), name, favorite, delete)
        } };
    }

    private Control Positions()
    {
        var stages = Equal(_period.Stages.Select((stage, i) =>
        {
            string title = $"舞台 {i + 1}  ·  {TypeLabel(stage.Plan)}";
            var weights = string.Join(" / ", stage.Criteria.Select(n => Number(n * 100)));
            var labels = new StackPanel { Spacing = 2, Children =
            {
                Short(title + $"  {stage.Turns}T", 13, true), Short($"Vo / Da / Vi   {weights}", 11, muted: true)
            } };
            var button = Tile(labels, title, () =>
            {
                if (_stage != i && _mode != 2) Changed(false);
                _stage = i;
                Refresh();
            }, i == _stage);
            button.Name = $"PlannerStage{i + 1}";
            return button;
        }).ToArray());
        var slots = Equal(Current.Stages[_stage].Select((member, i) =>
        {
            int id = member?.PItemIds[0] ?? 0;
            var choice = _items.GetValueOrDefault(id);
            var title = choice?.Label ?? L("待编成", "待編成");
            var value = _scores?.Results[_plan].Stages.FirstOrDefault(s => s.Number == _stage + 1);
            string score = value == null || (_mode == 0 && _slot != i) ? "" : "   " + Number(value.Members[_mode == 0 ? 0 : i]);
            var label = new StackPanel { Children = { Short($"#{i + 1}" + score, 12, true), Short(title, 12, muted: true) } };
            var button = FittedTile(Columns("Auto,*", Art(choice, true, 32), label), title, () =>
            {
                if (_slot != i && _mode == 0) Changed(false);
                _slot = i;
                Refresh();
            }, i == _slot);
            button.Name = $"PlannerSlot{i + 1}";
            ToolTip.SetTip(button, title);
            return button;
        }).ToArray());
        return new StackPanel { Spacing = 6, Children = { stages, slots } };
    }

    private Control Attributes()
    {
        string[] fields = ["Vo", "Da", "Vi", L("体力", "體力"), L("支援 %", "支援 %")];
        return Equal(fields.Select((label, i) =>
        {
            int original = i < 4 ? Member?.Params[i] ?? 0 : 0;
            string initial = i == 4 ? (Current.SupportBonus >= 0 ? (Current.SupportBonus * 100).ToString("0.####", CultureInfo.InvariantCulture) : "")
                : original > 0 ? original.ToString() : "";
            var field = new TextBox { Name = $"ArenaValue{i}", Text = initial, MaxLength = i == 4 ? 8 : 5,
                Watermark = "—", HorizontalContentAlignment = HorizontalAlignment.Center };
            field.TextChanged += (_, _) =>
            {
                if (!field.IsAttachedToVisualTree()) return;
                if (i == 4)
                {
                    bool valid = double.TryParse(field.Text?.Replace(',', '.'), NumberStyles.AllowDecimalPoint,
                        CultureInfo.InvariantCulture, out double n) && n is >= 0 and <= 100;
                    double next = valid ? n / 100 : -1;
                    if (Math.Abs(next - Current.SupportBonus) < 1e-12) return;
                    Current.SupportBonus = next;
                }
                else
                {
                    int next = int.TryParse(field.Text, NumberStyles.None, CultureInfo.InvariantCulture, out var n) ? n : 0;
                    if ((Member?.Params[i] ?? 0) == next) return;
                    Edit().Params[i] = next;
                }
                Changed();
            };
            var header = Short(label, 12, true, muted: i >= 3);
            if (i < 3) header.Foreground = Brush.Parse(new[] { "#DE5082", "#398DE0", "#DB9317" }[i]);
            ToolTip.SetTip(field, i == 4 ? L("支援加成应用于这套方案的全部成员。", "支援加成套用到這套方案的所有成員。") : label);
            return new StackPanel { Spacing = 3, Children = { header, field } };
        }).ToArray());
    }

    private Control Art(ArenaChoice? choice, bool item, int size, string empty = "＋", string? memberRole = null)
    {
        var key = choice?.Asset ?? "";
        Bitmap? image = null;
        if (key.Length > 0)
        {
            if (item && _library.Icons.TryGetValue(key, out var icon)) image = _art.Item(key, icon);
            if (!item)
            {
                var role = memberRole ?? _items.GetValueOrDefault(Member?.PItemIds[0] ?? 0)?.Role;
                image = _art.Get(key) ?? (string.IsNullOrEmpty(role) ? null : _art.Get($"{key}-{role}"));
            }
        }
        if (image != null) return new Image { Source = image, Width = size, Height = size, Stretch = Stretch.Uniform };
        var badge = Text(choice != null ? $"#{choice.Id}" : empty, size < 38 ? 10 : 13, true, true);
        badge.HorizontalAlignment = HorizontalAlignment.Center;
        return new Border { Child = badge, Width = size, Height = size, Background = Brush.Parse("#1788AACC"),
            CornerRadius = new CornerRadius(7), HorizontalAlignment = HorizontalAlignment.Center };
    }

    private string Effects(Dictionary<int, int> group) => string.Join("  ·  ", group.Select(pair =>
        $"{_library.Effects.GetValueOrDefault(pair.Key, $"#{pair.Key}")} ×{pair.Value}"));

    private static Grid WithUpgrade(Control display, ArenaChoice? entry, int levels)
    {
        var content = new Grid { Children = { display } };
        string mark = (entry?.Upgraded == true ? "＋" : "") + (levels > 0 ? $"×{levels}" : "");
        if (mark.Length > 0)
        {
            var text = Text(mark, 11, true);
            text.Foreground = Brushes.White;
            content.Children.Add(new Border { Background = Brush.Parse("#305FC0"), Child = text, CornerRadius = new CornerRadius(5),
                Padding = new Thickness(4, 1), VerticalAlignment = VerticalAlignment.Top, HorizontalAlignment = HorizontalAlignment.Right });
        }
        return content;
    }

    private Control Slot(int row, int col)
    {
        bool item = row < 0;
        int number = item ? Member?.PItemIds[col] ?? 0 : Member?.SkillCardIdGroups[row][col] ?? 0;
        bool off = !item && Member?.ExcludedDuplicateGroups[row][col] == true;
        var entry = (item ? _items : _cards).GetValueOrDefault(number);
        var group = item ? null : Member?.CustomizationGroups[row][col];
        string fallback = off ? "重複" : number > 0 ? $"#{number}" : col == 0 ? (item ? L("专属", "專屬") : "固有") : "＋";
        string label = entry?.Name ?? fallback;
        int levels = group?.Values.Sum() ?? 0;
        var info = new StackPanel { Spacing = 3, Children =
        {
            Art(entry, item, item ? 40 : 50, off ? "—" : "＋"), Short(label == "＋" ? " " : label, 11, muted: entry == null)
        } };
        ((TextBlock)info.Children[1]).TextAlignment = TextAlignment.Center;
        var content = WithUpgrade(info, entry, levels);
        var button = FittedTile(content, label, () => Pick(row, col), _picking && row == _row && col == _col);
        button.Padding = new Thickness(3, 6);
        button.Name = $"ArenaPick{row + 1}_{col}";
        ToolTip.SetTip(button, entry == null ? fallback : $"#{number}  {entry.Name}\n{entry.Description}" +
            (group?.Count > 0 ? "\n" + Effects(group) : ""));
        return button;
    }

    // Preserve simulator row order. The signature item identifies the main
    // memory even when the simulator lists the other costume first.
    private bool CanSwap(ArenaLoadout? member) => member != null
        && _items.TryGetValue(member.PItemIds[0], out var item)
        && _cards.TryGetValue(member.SkillCardIdGroups[0][0], out var top)
        && _cards.TryGetValue(member.SkillCardIdGroups[1][0], out var bottom)
        && top.Owner > 0 && bottom.Owner > 0 && top.Owner != bottom.Owner
        && item.Idol == top.Idol && top.Idol == bottom.Idol && (item.Owner == top.Owner || item.Owner == bottom.Owner)
        && !member.ExcludedDuplicateGroups.Any(row => row[0]);

    private int PrimaryRow(ArenaLoadout? member) => CanSwap(member)
        && _items[member!.PItemIds[0]].Owner == _cards[member.SkillCardIdGroups[1][0]].Owner ? 1 : 0;

    private string RowTitle(ArenaLoadout? member, int row) => row < 0 ? "P 道具"
        : row == PrimaryRow(member) ? L("主回忆", "主回憶") : L("副回忆", "副回憶");

    private void SwapRows()
    {
        if (Member is not { } member || !CanSwap(member)) return;
        Array.Reverse(member.SkillCardIdGroups);
        Array.Reverse(member.CustomizationGroups);
        Array.Reverse(member.ExcludedDuplicateGroups);
        Changed();
        Refresh();
    }

    private void DrawEditor()
    {
        _left.Children.Clear();
        _left.Children.Add(SheetControls());
        _left.Children.Add(Positions());
        _left.Children.Add(Attributes());
        for (int i = -1; i < 2; i++)
        {
            int row = i;
            var tiles = Enumerable.Range(0, row < 0 ? 4 : 6).Select(col => Slot(row, col)).ToArray();
            Control caption = Text(RowTitle(Member, row), 13, true);
            if (row == 0 && CanSwap(Member))
            {
                var swap = Mini("SwapMemories", L("互换两排", "互換兩排"), SwapRows);
                ToolTip.SetTip(swap, L("整排交换，连同定制一起移动。RIS 按首张固有卡决定出牌偏好。",
                    "整排交換，連同定制一起移動。RIS 按首張固有卡決定出牌偏好。"));
                caption = Columns("*,Auto", caption, swap);
            }
            _left.Children.Add(new StackPanel { Spacing = 4, Children = { caption, Equal(tiles) } });
        }
    }
}
