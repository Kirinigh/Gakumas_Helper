using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Threading;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal sealed partial class MemoryPicker
{
    private MemoryGoal[] Slots => _goals.Where(g => g.Group == "arena_stage").ToArray();
    private MemoryForm? Form(MemoryGoal goal) => _library.Find(goal.Group, goal.Name)?.Forms
        .FirstOrDefault(f => goal.Either ? f.Grade == 1 : f.Name == MemoryLibrary.Normalize(goal.Name));
    private MemoryRank Rank(string side) =>
        _library.Ranks.FirstOrDefault(r => r.Rank == Fields[side == "主" ? "rank" : "sub_rank"]) ??
        _library.Ranks.First(r => r.Rank == "SSS");

    private void FocusSlot()
    {
        Dispatcher.UIThread.Post(() =>
        {
            if (_group == "arena_stage" && _selection.ScrollBarMaximum.Y > 0)
                _selection.Offset = new Avalonia.Vector(0, _selection.ScrollBarMaximum.Y);
        }, DispatcherPriority.Background);
    }

    private void AddSlot(MemoryChoice card, MemoryForm form)
    {
        var slots = Slots;
        var existing = Array.Find(slots, g => _library.Find("arena_stage", g.Name) == card);
        if (existing != null && (form.Unique || form.Origin == "idol"))
        {
            _focus = existing;
            Redraw();
            FocusSlot();
            _status.Text = L("这张卡不可重复。已定位到已选卡。", "這張卡不可重複。已定位到已選卡。");
            return;
        }
        var next = NewSlot(form);
        if (!CanPlace(slots.Append(next).ToArray(), form)) return;
        _focus = next;
        _goals.Add(_focus);
        if (_slotSide != "") Switch("arena_stage");
        else Redraw();
        FocusSlot();
    }

    private MemoryGoal NewSlot(MemoryForm form) =>
        new("arena_stage", form.Name, Pin: Pair && form.Origin == "support" ? _slotSide : "");

    private string PositionError(MemoryForm? form) => form?.Origin switch
    {
        "support" => L("每面第 2 格限 1 张支援技能。", "每面第 2 格限 1 張支援技能。"),
        "idol" => L("每面首格限 1 张对应偶像卡的固有。", "每面首格限 1 張對應偶像卡的固有。"),
        _ => L("卡位或定制数已满，请调整归属。", "卡位或定制數已滿，請調整歸屬。")
    };

    private bool CanPlace(MemoryGoal[] slots, MemoryForm? form)
    {
        if (LayoutFor(slots, true) != null) return true;
        _status.Text = PositionError(form);
        return false;
    }

    // A small local preview avoids a Python process on each +/- click.
    // Saving always runs the canonical planner, including exact card/grade validation.
    private (MemoryGoal[] Main, MemoryGoal[] Sub)? LayoutFor(MemoryGoal[] slots, bool editing)
    {
        if (slots.Length > (Pair || !Active ? 12 : 6)) return null;
        var forms = slots.Select(Form).ToArray();
        var main = Rank("主");
        var sub = Rank("副");
        var subOwner = Pair ? Partner?.Id : _primary;
        bool Fits(int mask, string face, string? owner, MemoryRank rank, out int cost)
        {
            int personal = 0, ordinary = 0, special = 0, custom = 0;
            cost = 0;
            for (int n = 0; n < slots.Length; n++)
            {
                if ((mask & (1 << n)) == 0) continue;
                var form = forms[n];
                var slot = slots[n];
                if (form == null || slot.Pin != "" && slot.Pin != face) return false;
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
            if (!Fits(mask, "主", _primary, main, out int a) || !Fits(all ^ mask, "副", subOwner, sub, out int b))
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

    private void RenderArena()
    {
        _warning = "";
        _selected.Children.Clear();
        if (_focus == null || !_goals.Any(g => ReferenceEquals(g, _focus))) _focus = Slots.FirstOrDefault();
        _count.Text = L($"卡组预排  ·  {Slots.Length} 张", $"牌組預排  ·  {Slots.Length} 張");
        var draft = LayoutFor(Slots, false);
        if (draft == null)
        {
            _warning = L("请调整归属、卡位或评级。", "請調整歸屬、卡位或評級。");
            draft = LayoutFor(Slots, true);
        }
        var preview = draft ?? (Main: Array.Empty<MemoryGoal>(), Sub: Array.Empty<MemoryGoal>());
        if (Mode != "sub" || preview.Main.Length > 0) Tray("主", preview.Main);
        if (Mode != "main" || preview.Sub.Length > 0) Tray("副", preview.Sub);
        if (draft == null)
        {
            _selected.Children.Add(Text(L("未能分配，点卡片修改或移除。", "未能分配，點卡片修改或移除。"), 13, true));
            foreach (var goal in Slots)
                _selected.Children.Add(Small(goal.Value, goal.Value, () =>
                {
                    _focus = goal;
                    Switch("arena_stage");
                    FocusSlot();
                }));
        }
        if (Active && SwitchConflict() is { } conflict) ShowSwitchConflict(conflict);
        if (_group == "arena_stage")
        {
            if (_focus != null) EditSlot(_focus);
            else
            {
                _selected.Children.Add(Text(L("点卡图编辑。空位不限。", "點卡圖編輯。空位不限。"), 13));
                if (!string.IsNullOrWhiteSpace(Fields["stage"]))
                {
                    var import = Small(L("从舞台卡组导入强化目标", "由舞台牌組匯入強化目標"), L("保留原卡组", "保留原牌組"), ImportDeck);
                    import.Name = "ArenaImport";
                    _selected.Children.Add(import);
                }
            }
        }
        else if (_group == "requirements")
        {
            _selected.Children.Add(Text(L("每面 1 个固有位、5 个其他位。支援技能只占第 2 格。", "每面 1 個固有位、5 個其他位。支援技能只佔第 2 格。"), 13));
            _selected.Children.Add(Text(L("定制不增加成本。固有、支援定制单独计数。", "定制不增加成本。固有、支援定制單獨計數。"), 12, muted: true));
            if (Pair) _selected.Children.Add(Text(L("主副卡组与属性必须达标。", "主副牌組與屬性必須達標。"), 12, muted: true));
        }
        else if (_group == "switches") SwitchNotes();
        else SideList();
    }

    private void ImportDeck()
    {
        var imported = new List<MemoryGoal>();
        foreach (var goal in MemoryGoal.Parse("stage", Fields["stage"]))
        {
            var item = _library.Find("stage", goal.Name);
            var form = item?.Forms.FirstOrDefault(f => f.Grade == 1);
            if (item == null || form == null || !Eligible(item, form) || imported.Count + goal.Quantity > 12)
            {
                _status.Text = L("原舞台卡组中有不适用的卡或数量超限，未导入。", "原舞台牌組中有不適用的卡或數量超限，未匯入。");
                return;
            }
            for (int i = 0; i < goal.Quantity; i++) imported.Add(new("arena_stage", form.Name));
        }
        if (!CanPlace(imported.ToArray(), null)) return;
        _goals.AddRange(imported);
        Redraw();
    }

    private void Tray(string side, MemoryGoal[] slots)
    {
        var info = Rank(side);
        var forms = slots.Select(Form).ToArray();
        var titles = _library.Ranks.Select(r => r.Rank).ToArray();
        var key = side == "主" ? "rank" : "sub_rank";
        var box = Select("Arena_" + key, titles, Array.IndexOf(titles, info.Rank), n =>
        {
            if (side == "主" && _library.Ranks[n].Items < Math.Max(ItemCount("pitems", "support"), ItemCount("support_items", "support")))
            {
                Redraw();
                _status.Text = L($"{titles[n]} 最多 {_library.Ranks[n].Items} 件支援道具。", $"{titles[n]} 最多 {_library.Ranks[n].Items} 件支援道具。");
                return;
            }
            Fields[key] = titles[n];
            if (IsItem) _tools.Children[1] = RuleBar();
            Redraw();
        });
        box.FontSize = 13;
        box.MinHeight = 29;
        box.Padding = new Thickness(8, 3);
        var current = forms.All(f => f?.Cost != null) ? forms.Sum(f => f!.Cost!.Value).ToString() : "?";
        string band = info.Upper != null ? $"{info.Lower}–{info.Upper}" : L("待核", "待核");
        int count = forms.Count(f => f?.Origin != "idol");
        int custom = slots.Count(s => s.Levels != "000" && Form(s)?.Origin == "ordinary");
        var warning = info.Upper != null && int.TryParse(current, out int cost) && cost > info.Upper;
        var value = Short($"成本 {(slots.Any(s => s.Either) ? "≤" : "")}{current} / {band}", 12, warning);
        if (warning) value.Foreground = Brush.Parse("#D56425");
        var sideTitle = Short(side + L("回忆", "回憶"), 14, true);
        _selected.Children.Add(Columns("Auto,90,*,Auto", sideTitle, box, value,
            Short($"定制 {custom}/{info.Custom}", 12, true)));
        var cells = new UniformGrid { Columns = 6, Margin = new Thickness(0, -2) };
        var personal = slots.SingleOrDefault(g => Form(g)?.Origin == "idol");
        var support = slots.SingleOrDefault(g => Form(g)?.Origin == "support");
        if (personal == null) cells.Children.Add(Empty("固有", 1));
        else ShowSlot(personal);
        if (support != null) ShowSlot(support);
        else if (count < 5) cells.Children.Add(Empty("支援", 2));
        foreach (var goal in slots.Where(g => Form(g)?.Origin == "ordinary")) ShowSlot(goal);

        void ShowSlot(MemoryGoal goal)
        {
            var choice = _library.Find(goal.Group, goal.Name);
            var form = Form(goal);
            var role = side == "副" && Pair ? Partner?.Role ?? "" : _role;
            var icon = Picture(_art, choice, form, role, 46);
            var layer = new Grid { Children = { icon } };
            if (goal.Pin != "")
            {
                var pin = Text(goal.Pin, 10, true);
                pin.Foreground = Brushes.White;
                layer.Children.Add(new Border { Child = pin, Background = Brush.Parse("#EC35425E"),
                    HorizontalAlignment = HorizontalAlignment.Left, VerticalAlignment = VerticalAlignment.Top,
                    Padding = new Thickness(2, 0), CornerRadius = new CornerRadius(3) });
            }
            if (goal.Levels != "000" || goal.Either || form?.Grade == 0)
            {
                var times = goal.Levels.Sum(c => c - '0');
                var badge = times > 0 ? $"定制{times}" : goal.Either ? "均可" : form?.Grade == 0 ? "普通" : "";
                var caption = Text(badge, 10, true);
                caption.Name = "ArenaSlotBadge";
                caption.Foreground = Brushes.White;
                layer.Children.Add(new Border { Child = caption, Background = Brush.Parse("#E124395E"),
                    HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Bottom,
                    Padding = new Thickness(3, 0), CornerRadius = new CornerRadius(4) });
            }
            string detail = SlotSummary(goal, form);
            var button = Tile(layer, detail, () =>
            {
                _focus = goal;
                if (_group != "arena_stage") Switch("arena_stage");
                else Redraw();
                FocusSlot();
            },
                _group == "arena_stage" && ReferenceEquals(_focus, goal));
            button.Name = "ArenaSlot";
            button.Tag = goal.Value;
            button.Padding = new Thickness(3);
            button.Margin = new Thickness(2, 1);
            ToolTip.SetTip(button, detail + "\n" + form?.Description);
            cells.Children.Add(button);
        }
        for (int i = cells.Children.Count; i < 6; i++) cells.Children.Add(Empty("+"));
        _selected.Children.Add(cells);
        var note = $"非固有 {count}/5  ·  支援技能 {(support == null ? 0 : 1)}/1  ·  {info.Score} 分";
        if (side == "主") note += $"  ·  支援道具 ≤{info.Items}";
        _selected.Children.Add(Short(note, 12, muted: true));

        Control Empty(string label, int origin = 0)
        {
            var plus = Tile(Text(label, label == "+" ? 17 : 12, muted: true), L("添加目标卡", "新增目標卡"),
                () => { Switch("arena_stage", origin, origin == 0 ? "" : side); _search.Focus(); });
            plus.Name = "ArenaEmpty";
            plus.Tag = side + label;
            if (origin == 2) ToolTip.SetTip(plus, L("支援技能限第 2 格，也可由普通卡填充。", "支援技能限第 2 格，也可由普通卡填入。"));
            plus.MinHeight = 54;
            plus.Margin = new Thickness(2, 1);
            plus.Padding = new Thickness(0);
            return plus;
        }
    }

    internal static string SlotSummary(MemoryGoal goal, MemoryForm? form)
    {
        var lines = new List<string> { goal.Name + (goal.Either ? " · 均可" : "") };
        var branches = form?.Branches ?? [];
        for (int i = 0; i < Math.Min(3, branches.Length); i++)
        {
            int level = goal.Levels[i] - '0';
            if (level > 0 && level <= branches[i].Length)
                lines.Add($"{BranchTitle(branches[i][level - 1].Label)} × {level}");
        }
        return string.Join("\n", lines);
    }

    private void EditSlot(MemoryGoal slot)
    {
        var card = _library.Find(slot.Group, slot.Name);
        var form = Form(slot);
        int index = _goals.FindIndex(g => ReferenceEquals(g, slot));
        void Replace(MemoryGoal next)
        {
            var proposed = Slots.Select(g => ReferenceEquals(g, slot) ? next : g).ToArray();
            if (LayoutFor(Slots, true) != null && LayoutFor(proposed, true) == null)
            {
                Redraw();
                _status.Text = PositionError(form);
                return;
            }
            _goals[index] = next;
            _focus = next;
            Redraw();
        }
        var remove = Small(L("移除", "移除"), L("移除这张卡", "移除這張卡"), () =>
        {
            _goals.RemoveAt(index);
            _focus = Slots.FirstOrDefault();
            Redraw();
        });
        remove.Name = "ArenaRemove";
        var heading = new StackPanel { Spacing = 2, VerticalAlignment = VerticalAlignment.Center };
        heading.Children.Add(Short(slot.Name + (slot.Either ? " · 均可" : ""), 15, true));
        var price = form?.Cost?.ToString() ?? "?";
        if (slot.Either) price = "≤" + price;
        heading.Children.Add(Short($"成本 {price}  ·  " + (form?.Unique == true ? L("仅 1 张", "僅 1 張") :
            L("可重复", "可重複")), 12, muted: true));
        var add = Small(L("再加 1 张", "再加 1 張"), L("复制含定制的目标", "複製含定制的目標"), () =>
        {
            _focus = slot with { Pin = "" };
            _goals.Add(_focus);
            Redraw();
        });
        add.Name = "ArenaDuplicate";
        add.IsEnabled = form != null && !form.Unique && form.Origin == "ordinary"
            && LayoutFor(Slots.Append(slot with { Pin = "" }).ToArray(), true) != null;
        var icon = Picture(_art, card, form, form != null ? ArtRole(form) : _role, 46);
        var title = Columns("46,*,Auto,Auto", icon, heading, add, remove);
        title.Margin = new Thickness(0, 5, 0, 0);
        ToolTip.SetTip(title, form?.Description ?? slot.Value);
        _selected.Children.Add(title);
        if (form == null || card == null) return;
        if (Pairing(card.Title) is { } link)
        {
            var mate = link.Left == card.Title ? link.Right : link.Left;
            _selected.Children.Add(Text(L($"PLv {link.Level} 可切换  ·  与「{mate}」互斥",
                $"PLv {link.Level} 可切換  ·  與「{mate}」互斥"), 12, muted: true));
        }
        var grade = Select("ArenaCardState", ["普通", L("强化 +", "強化 +"), "均可"], slot.Either ? 2 : form.Grade, n =>
        {
            if (slot.Levels != "000" && n != 1)
            {
                Redraw();
                _status.Text = L("定制仅限强化卡。请先清空定制。", "定制僅限強化卡。請先清空定制。");
                return;
            }
            var target = card.Forms.Single(f => f.Grade == (n == 1 ? 1 : 0));
            Replace(slot with { Name = target.Name, Either = n == 2 });
        });
        var pins = new[] { "", "主", "副" };
        var pin = Select("ArenaPin", [L("任意一面", "任意一面"), L("仅主回忆", "僅主回憶"), L("仅副回忆", "僅副回憶")],
            Array.IndexOf(pins, slot.Pin), n => Replace(slot with { Pin = pins[n] }));
        var state = Text(L("状态", "狀態"), 13);
        _selected.Children.Add(Pair || slot.Pin != ""
            ? Columns("Auto,110,Auto,*", state, grade, Text(L("归属", "歸屬"), 13), pin)
            : Columns("Auto,*", state, grade));
        if (form.Grade == 0 || slot.Either)
        {
            _selected.Children.Add(Text(L("定制仅限强化卡。", "定制僅限強化卡。"), 12, muted: true));
            return;
        }
        var levels = slot.Levels.Select(c => c - '0').ToArray();
        var branches = form.Branches ?? [];
        if (branches.Length == 0 || form.Limit == 0)
        {
            _selected.Children.Add(Text(L("这张卡没有可选定制。", "這張卡沒有可選定制。"), 12, muted: true));
            return;
        }
        int invested = 0;
        for (int i = 0; i < Math.Min(3, branches.Length); i++)
            invested += branches[i].Take(levels[i]).Sum(b => b.Price);
        var clear = Small(L("清空定制", "清空定制"), L("不要求本卡定制", "不要求本卡定制"), () => Replace(slot with { Levels = "000" }));
        clear.Name = "ArenaResetCustom";
        clear.IsEnabled = levels.Sum() > 0;
        _selected.Children.Add(Columns("*,Auto", Short($"定制  {levels.Sum()}/{form.Limit}   ·   {invested} P", 14, true), clear));
        var colors = new[] { "#E3638A", "#3E91D8", "#DCA028" };
        for (int i = 0; i < Math.Min(3, branches.Length); i++)
        {
            int n = i;
            var steps = branches[n];
            if (steps.Length == 0) continue;
            var branch = steps[Math.Min(levels[n], steps.Length - 1)];
            var label = Short(BranchTitle(branch.Label), 13, true);
            var first = new Border { Width = 5, CornerRadius = new CornerRadius(3), Background = Brush.Parse(colors[n]) };
            void Change(int delta)
            {
                levels[n] += delta;
                Replace(slot with { Levels = string.Concat(levels) });
            }
            var minus = Small("−", L("减少", "減少") + label.Text, () => Change(-1));
            var plus = Small("+", L("增加", "增加") + label.Text, () => Change(1));
            minus.Name = "ArenaMinus" + n;
            plus.Name = "ArenaPlus" + n;
            minus.IsEnabled = levels[n] > 0;
            plus.IsEnabled = levels[n] < steps.Length && levels.Sum() < form.Limit;
            var value = Text($"{levels[n]}/{steps.Length}", 13, true);
            value.HorizontalAlignment = HorizontalAlignment.Center;
            var priceTag = Short(levels[n] == steps.Length ? "MAX" : $"{branch.Price} P", 12, muted: true);
            var row = Columns("5,*,45,32,32,32", first, label, priceTag, minus, value, plus);
            ToolTip.SetTip(row, string.Join("  →  ", steps.Select(s => s.Label + " " + s.Price + "P")));
            _selected.Children.Add(row);
        }
        if (levels.Sum() == 3)
            _selected.Children.Add(Text(L("第 3 次定制不保证继承。", "第 3 次定制不保證繼承。"), 12, muted: true));
    }

    private static string BranchTitle(string label) => label
        .Replace("パラメータ上昇回数", L("参数提升次数", "參數提升次數"))
        .Replace("パラメータ", L("参数", "參數")).Replace("スキルカード", "技能卡")
        .Replace("使用数", L("使用次数", "使用次數")).Replace("コスト値", L("费用", "費用"))
        .Replace("消費体力減少", L("体力消耗降低", "體力消耗降低")).Replace("体力消費", L("体力消耗", "體力消耗"))
        .Replace("レッスン中1回の制限削除", L("移除每场限用一次", "移除每場限用一次"))
        .Replace("好調", L("好调", "好調")).Replace("絶", L("绝", "絕"))
        .Replace("やる気", L("干劲", "幹勁")).Replace("元気", L("元气", "元氣"))
        .Replace("全力値", "全力值").Replace("強気", L("强气", "強氣"))
        .Replace("効果", "效果").Replace("変更", L("变更", "變更")).Replace("成長", L("成长", "成長"));

    private void SideList()
    {
        var goals = _goals.Where(g => g.Group == _group).ToArray();
        string heading = _group == "pitems" ? L("最终主回忆 · P 道具", "最終主回憶 · P 道具") : Group(_group);
        string totals = _group == "pitems" ? $"固有 {ItemCount(_group, "idol")}/1  ·  支援 {ItemCount(_group, "support")}/{ItemLimit}"
            : _group == "support_items" ? $"{goals.Length}/{ItemLimit}" : $"{goals.Length}";
        _selected.Children.Add(Text($"{heading}  ·  {totals}", 14, true));
        if (_group == "support_items" && goals.Length > 0)
            _selected.Children.Add(Counter("minimum_items", L("选拔至少取得", "選拔至少取得"), "件"));
        foreach (var goal in goals)
        {
            var choice = _library.Find(goal.Group, goal.Name);
            var form = Form(goal);
            var remove = Small("×", L("移除", "移除") + goal.Name, () => { _goals.Remove(goal); Redraw(); });
            var lines = new StackPanel { Spacing = 2, VerticalAlignment = VerticalAlignment.Center };
            lines.Children.Add(Short(goal.Name, 13, true));
            if (choice?.Source.Length > 0) lines.Children.Add(Short(choice.Source, 12, muted: true));
            var row = Columns("38,*,32", Picture(_art, choice, form, _role, 38), lines, remove);
            ToolTip.SetTip(row, form?.Description ?? goal.Name);
            _selected.Children.Add(row);
        }
        if (goals.Length == 0)
            _selected.Children.Add(Text(L("从左侧点选，未指定时不检查这一项。", "從左側點選，未指定時不檢查這一項。"), 13, muted: true));
    }
}
