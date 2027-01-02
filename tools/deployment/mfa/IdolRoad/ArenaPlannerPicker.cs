using System;
using System.Collections.Generic;
using System.Linq;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Layout;
using Avalonia.Media;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal sealed partial class ArenaPlanner
{
    private Grid? _picker;
    private Action? _applyPending;

    private sealed record CardForms(ArenaChoice[] Forms)
    {
        internal ArenaChoice Default => Forms[^1];
        internal bool Contains(int id) => Forms.Any(f => f.Id == id);
    }

    private void ReturnFromPicker()
    {
        if (_picker == null) return;
        _surface.Children.Remove(_picker);
        _picker = null;
        _applyPending = null;
        _surface.Children[0].IsVisible = true;
        _surface.Children[0].IsEnabled = _confirmation == null;
    }

    private CardForms[] PickerPool(int row, int col, int previous)
    {
        bool item = row < 0;
        bool main = row == PrimaryRow(Member);
        var primary = _items.GetValueOrDefault(Member?.PItemIds[0] ?? 0);
        string allowed = Stage.Plan == "free" && !(item && col == 0) ? primary?.Plan ?? "free" : Stage.Plan;
        // Filter both forms first. A pair must not reintroduce a disallowed slot or character.
        var candidates = (item ? _library.Items : _library.Cards)
            .Where(c => c.Slots.Contains(col) && (allowed == "free" || c.Plan == "free" || c.Plan == allowed))
            .Where(c => item ? (col == 0) == (c.Owner > 0)
                : col == 0 ? c.Owner > 0 && (primary == null || (main ? c.Owner == primary.Owner : c.Idol == primary.Idol))
                : c.Idol == 0 || primary == null || c.Idol == primary.Idol)
            .ToDictionary(c => c.Id);
        return candidates.Values
            .GroupBy(c => candidates.ContainsKey(c.PairId) ? Math.Min(c.Id, c.PairId) : c.Id)
            .Select(g => new CardForms(g.OrderBy(c => c.Upgraded).ToArray()))
            .OrderByDescending(g => g.Contains(previous))
            .ThenByDescending(g => g.Default.Owner != 0 && g.Default.Owner == primary?.Owner)
            .ThenBy(g => g.Default.Source == "pIdol" && col > 0)
            .ThenByDescending(g => g.Default.Id).ToArray();
    }

    private string CardInfo(ArenaChoice choice)
    {
        string title = $"#{choice.Id}   {choice.Name}";
        string origin = choice.Owner > 0 ? choice.Label : choice.Source == "support" ? "支援" : "";
        string meta = $"{choice.Rarity}   {TypeLabel(choice.Plan)}   {origin}".TrimEnd();
        return string.Join("\n", new[] { title, meta, choice.Description }.Where(s => s.Length > 0));
    }

    private static void Hover(Control target, string value) => CardPreview.Details(target, value);

    private void Pick(int row, int col)
    {
        if (_picker != null || _work != null) return;
        bool item = row < 0;
        int previous = item ? Member?.PItemIds[col] ?? 0 : Member?.SkillCardIdGroups[row][col] ?? 0;
        var original = !item && Member != null ? Member.CustomizationGroups[row][col] : new();
        var drafts = new Dictionary<int, Dictionary<int, int>> { [previous] = new(original) };
        var pool = PickerPool(row, col, previous);
        var family = pool.FirstOrDefault(c => c.Contains(previous));
        var selected = family?.Forms.First(c => c.Id == previous);
        var detail = new StackPanel { Spacing = 14 };
        var apply = ActionButton("PickApply", L("选用", "選用"), () =>
        {
            if (_applyPending != null) _applyPending();
            else ReturnFromPicker();
        }, true);

        void Commit(ArenaChoice? form, Dictionary<int, int>? group = null, bool excluded = false)
        {
            ReturnFromPicker();
            var target = Edit();
            if (item) target.PItemIds[col] = form?.Id ?? 0;
            else
            {
                target.SkillCardIdGroups[row][col] = form?.Id ?? 0;
                target.CustomizationGroups[row][col] = group == null ? new() : new(group);
                target.ExcludedDuplicateGroups[row][col] = excluded;
            }
            Changed();
            Refresh();
        }

        void Inspect()
        {
            _applyPending = null;
            apply.IsEnabled = false;
            detail.Children.Clear();
            if (family == null || selected == null)
            {
                detail.Children.Add(Short(item ? L("请选择 P 道具", "請選擇 P 道具") :
                    L("请选择技能卡", "請選擇技能卡"), 15, true, true));
                return;
            }
            var form = selected;
            if (!drafts.TryGetValue(form.Id, out var levels)) drafts[form.Id] = levels = new();
            var forms = family.Forms;
            var grade = Select("PickState", forms.Select(f => f.Upgraded ? L("强化 +", "強化 +") : "普通").ToArray(),
                Array.IndexOf(forms, form), i => { selected = forms[i]; Inspect(); });
            grade.IsEnabled = forms.Length > 1;
            var picture = WithCardState(Art(form, item, 82), form, levels.Values.Sum());
            picture.Width = 88;
            Hover(picture, CardInfo(form));
            var name = Text(form.Name, 16, true);
            name.MaxLines = 2;
            name.TextTrimming = TextTrimming.CharacterEllipsis;
            Hover(name, CardInfo(form));
            var state = Columns("Auto,*", Text(L("状态", "狀態"), 13), grade);
            var identity = new StackPanel { Spacing = 8, VerticalAlignment = VerticalAlignment.Center,
                Children = { name, state } };
            detail.Children.Add(Columns("Auto,*", picture, identity));
            if (!item && form.Upgraded) EditCustomizations(detail, form, levels, Inspect);
            apply.IsEnabled = Legal(form, levels);
            if (apply.IsEnabled && (form.Id != previous || !EqualLevels(levels, original)))
                _applyPending = () => Commit(form, levels);
        }

        var search = new TextBox { Name = "PlannerSearch", MaxLength = 80,
            Watermark = L("搜名称、角色、效果或编号", "搜名稱、角色、效果或編號") };
        var gallery = new UniformGrid { VerticalAlignment = VerticalAlignment.Top, Columns = 7 };
        var scroll = Scroll(gallery);
        scroll.Name = "PickGallery";
        scroll.VerticalScrollBarVisibility = ScrollBarVisibility.Auto;
        scroll.AllowAutoHide = false;
        scroll.SizeChanged += (_, _) => gallery.Columns = CardPreview.GalleryColumns(scroll.Bounds.Width);
        var found = Short("", 13, muted: true);
        var noMatch = Text(L("没有符合条件的卡图", "沒有符合條件的卡圖"), 14, muted: true);
        noMatch.HorizontalAlignment = HorizontalAlignment.Center;
        var marks = new Dictionary<CardForms, Border>();
        var rarities = pool.Select(f => f.Default.Rarity).Distinct().OrderByDescending(s => s).ToArray();
        int tier = 0;
        void ListChoices()
        {
            var text = SearchKey(search.Text ?? "").TrimStart('#');
            bool byId = int.TryParse(text, out int id);
            gallery.Children.Clear();
            marks.Clear();
            foreach (var entry in pool)
            {
                if (tier > 0 && entry.Default.Rarity != rarities[tier - 1]) continue;
                if (byId ? !entry.Contains(id) : text.Length > 0 && !entry.Forms.Any(f =>
                    SearchKey(f.Name + f.Label + f.Description).Contains(text) ||
                    f.Branches?.Any(id => SearchKey(EffectLabel(id)).Contains(text)) == true)) continue;
                var shown = byId ? entry.Forms.Single(f => f.Id == id)
                    : entry.Contains(previous) && !text.EndsWith('+') ? entry.Forms.Single(f => f.Id == previous) : entry.Default;
                var picture = Art(shown, item, CardPreview.Thumbnail);
                var tile = CardPreview.Choice(picture, shown.Name, string.Join("\n\n", entry.Forms.Select(CardInfo)), () =>
                {
                    if (family != null && marks.TryGetValue(family, out var last)) last.Opacity = 0;
                    if (family != entry || byId || text.EndsWith('+')) selected = shown;
                    family = entry;
                    marks[entry].Opacity = 1;
                    Inspect();
                });
                tile.Name = "PickChoice" + shown.Id;
                tile.Tag = shown.Id;
                tile.DoubleTapped += (_, e) =>
                {
                    if (_picker == null || family != entry || !apply.IsEnabled) return;
                    e.Handled = true;
                    if (_applyPending != null) _applyPending();
                    else ReturnFromPicker();
                };
                gallery.Children.Add(CardPreview.Highlight(tile, family == entry, out var outline));
                marks[entry] = outline;
            }
            scroll.Offset = default;
            found.Text = $"{gallery.Children.Count} / {pool.Length}";
            noMatch.IsVisible = gallery.Children.Count == 0;
        }

        var rarity = Select("PickRarity", new[] { "全部稀有度" }.Concat(rarities).ToArray(), 0,
            i => { tier = i; ListChoices(); });
        search.TextChanged += (_, _) => ListChoices();
        var heading = Columns("*,Auto", Text($"{RowTitle(Member, row)} · 第 {col + 1} 格", 17, true),
            Short($"方案 {Letter(_plan)}  /  舞台 {_stage + 1}  /  #{_slot + 1}", 13, muted: true));
        var filter = Columns("*,124,Auto", search, rarity, found);
        var images = new Grid { Children = { scroll, noMatch } };
        var list = Rows("Auto,*", filter, images);
        var commands = Row(Mini("PickEmpty", L("清空此格", "清除此格"), () => Commit(null)));
        if (!item) commands.Children.Add(Mini("PickDuplicate", L("标记重複", "標記重複"),
            () => Commit(null, excluded: true)));
        var edit = Rows("*,Auto", Scroll(detail), commands);
        var back = ActionButton("PickBack", L("取消", "取消"), ReturnFromPicker);
        var actions = Columns("*,Auto,Auto", new Border(), back, apply);
        _picker = Rows("Auto,*,Auto", heading, Columns("*,370", list, Panel(edit, 15)), actions);
        _picker.Margin = new Thickness(18, 12, 18, 14);
        _surface.Children[0].IsVisible = false;
        _surface.Children.Add(_picker);
        Inspect();
        ListChoices();
        search.Focus();
    }
}
