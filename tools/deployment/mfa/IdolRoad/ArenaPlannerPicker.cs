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
    private bool _picking;
    private int _row, _col;
    private bool PickingItem => _row == -1;

    private void Pick(int row, int col)
    {
        (_picking, _row, _col) = (true, row, col);
        DrawEditor();
        bool item = PickingItem;
        int previous = item ? Member?.PItemIds[col] ?? 0 : Member?.SkillCardIdGroups[row][col] ?? 0;
        var title = RowTitle(Member, row);
        bool main = row == PrimaryRow(Member);
        var primary = _items.GetValueOrDefault(Member?.PItemIds[0] ?? 0);
        string allowed = Stage.Plan == "free" && !(item && col == 0) ? primary?.Plan ?? "free" : Stage.Plan;
        var pool = (item ? _library.Items : _library.Cards)
            .Where(c => c.Slots.Contains(col) && (allowed == "free" || c.Plan == "free" || c.Plan == allowed))
            .Where(c => item ? (col == 0) == (c.Owner > 0)
                : col == 0 ? c.Owner > 0 && (primary == null || (main ? c.Owner == primary.Owner : c.Idol == primary.Idol))
                : c.Idol == 0 || primary == null || c.Idol == primary.Idol)
            .OrderByDescending(c => c.Id == previous)
            .ThenByDescending(c => c.Owner != 0 && c.Owner == primary?.Owner)
            .ThenBy(c => c.Source == "pIdol" && col > 0)
            .ThenByDescending(c => c.Upgraded).ThenByDescending(c => c.Id).ToArray();
        var search = new TextBox { Name = "PlannerSearch",
            Watermark = L("名字、角色、效果或编号", "名稱、角色、效果或編號"), MaxLength = 80 };
        var detail = new StackPanel { Spacing = 6 };
        var catalog = new StackPanel { Spacing = 6 };
        var scroll = Scroll(catalog);
        var found = Short("", 12, muted: true);
        var back = Mini("PickBack", L("返回结果", "返回結果"), () => { Results(); DrawEditor(); });
        var heading = Columns("*,Auto", Text($"{title}   /   {col + 1}", 16, true), back);
        var empty = Mini("PickEmpty", L("清空此格", "清除此格"), () => Set(null));
        var actions = Row(empty);
        if (!item) actions.Children.Add(Mini("PickDuplicate", L("标记重複", "標記重複"), () => Set(null, excluded: true)));
        else if (col == 0) actions.Children.Add(Short(L("选择偶像专属道具", "選擇偶像專屬道具"), 12, muted: true));
        int page = 0, tier = 0;
        const int pageSize = 12;
        ArenaChoice? selected = pool.FirstOrDefault(c => c.Id == previous);
        Button prev = null!, more = null!;
        prev = Mini("PickPrev", L("上一页", "上一頁"), () => { page--; ListPage(); });
        more = Mini("PickNext", L("下一页", "下一頁"), () => { page++; ListPage(); });

        void Inspect(ArenaChoice? choice)
        {
            selected = choice;
            detail.Children.Clear();
            if (choice == null)
            {
                detail.Children.Add(Text(L("点选下方卡图后确认。", "點選下方卡圖後確認。"), 13, muted: true));
                return;
            }
            var group = new Dictionary<int, int>();
            var options = new List<Dictionary<int, int>> { group };
            if (!item && choice.Groups != null) options.AddRange(choice.Groups);
            var heading = Short(choice.Name, 15, true);
            ToolTip.SetTip(heading, choice.Name);
            var subtitle = Short($"#{choice.Id}  ·  {choice.Rarity}  {choice.Label}", 12, muted: true);
            var text = Text(choice.Description, 12);
            ToolTip.SetTip(text, choice.Description);
            var explanation = Scroll(text);
            explanation.MaxHeight = 72;
            var apply = ActionButton("PickApply", L("选用", "選用"), () => Set(choice, group), true);
            detail.Children.Add(Columns("Auto,*,Auto", Art(choice, item, 52),
                new StackPanel { Children = { heading, subtitle } }, apply));
            if (choice.Description.Length > 0) detail.Children.Add(explanation);
            if (options.Count > 1)
            {
                var existing = !item && choice.Id == previous ? Member?.CustomizationGroups[row][col] : null;
                int index = existing == null ? 0 : Math.Max(0, options.FindIndex(g =>
                    g.Count == existing.Count && g.All(pair => existing.GetValueOrDefault(pair.Key) == pair.Value)));
                group = new(options[index]);
                var tuning = Select("PickEnhancement",
                    options.Select(g => g.Count == 0 ? L("无强化", "無強化") : Effects(g)).ToArray(),
                    index, i => group = new(options[i]));
                detail.Children.Add(Columns("Auto,*", Text(L("强化", "強化"), 13, true), tuning));
            }
        }

        Button Entry(ArenaChoice choice)
        {
            var label = Short(choice.Name, 13, true);
            var subtitle = Short($"#{choice.Id}   {choice.Rarity}  {choice.Label}", 11, muted: true);
            var content = Columns("Auto,*", Art(choice, item, 40), new StackPanel { Children = { label, subtitle } });
            content.ColumnSpacing = 5;
            var button = FittedTile(content, choice.Name, () => { Inspect(choice); ListPage(false); }, choice == selected);
            button.Name = "PickChoice" + choice.Id;
            button.Padding = new Thickness(6, 5);
            ToolTip.SetTip(button, choice.Name + "   " + choice.Label + "\n" + choice.Description);
            return button;
        }

        void ListPage(bool reset = true)
        {
            if (!_picking || _row != row || _col != col) return;
            string key = SearchKey(search.Text ?? "").TrimStart('#');
            var matches = pool.Where(c => tier == 0 || c.Upgraded == (tier == 2)).Where(c =>
                key.Length == 0 || (int.TryParse(key, out int id) ? c.Id == id :
                    SearchKey(c.Name + c.Label + c.Description).Contains(key))).ToArray();
            int pages = Math.Max(1, (matches.Length + pageSize - 1) / pageSize);
            page = Math.Clamp(page, 0, pages - 1);
            found.Text = $"{matches.Length} " + L("项", "項") + $"    {page + 1} / {pages}";
            prev.IsEnabled = page > 0;
            more.IsEnabled = page + 1 < pages;
            catalog.Children.Clear();
            foreach (var pair in matches.Skip(page * pageSize).Take(pageSize).Chunk(2))
                catalog.Children.Add(Columns("*,*", pair.Select(Entry).ToArray()));
            if (matches.Length == 0)
                catalog.Children.Add(Text(L("当前舞台和槽位下没有匹配项。", "目前舞台和欄位下沒有符合的項目。"), 13, muted: true));
            if (reset) scroll.Offset = default;
        }

        var filter = Select("PlannerForm", [L("全部", "全部"), "普通", "＋"], 0,
            i => { tier = i; page = 0; ListPage(); });
        search.TextChanged += (_, _) => { page = 0; ListPage(); };
        var top = new StackPanel { Spacing = 8, Children = { heading, Columns("*,100", search, filter),
            RoadView.Panel(detail, 10), actions } };
        _right.Children.Clear();
        _right.Children.Add(Rows("Auto,*,Auto", top, scroll, Columns("*,Auto", found, Row(prev, more))));
        Inspect(selected);
        ListPage();
        search.Focus();
    }

    private void Set(ArenaChoice? choice, Dictionary<int, int>? group = null, bool excluded = false)
    {
        var loadout = Edit();
        if (PickingItem) loadout.PItemIds[_col] = choice?.Id ?? 0;
        else
        {
            loadout.SkillCardIdGroups[_row][_col] = choice?.Id ?? 0;
            loadout.CustomizationGroups[_row][_col] = group ?? new();
            loadout.ExcludedDuplicateGroups[_row][_col] = excluded;
        }
        Changed();
        Results();
        DrawEditor();
    }
}
