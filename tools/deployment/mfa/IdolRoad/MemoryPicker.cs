using System;
using System.Collections.Generic;
using System.Linq;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Input;
using Avalonia.Layout;
using Avalonia.Media;
using SukiUI.Controls;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

/// <summary>Edit a private selection until the same preflight used by Produce accepts it.</summary>
internal sealed partial class MemoryPicker : SukiWindow
{
    private bool Gallery => IsCard || IsItem || _group == "hif";
    private int BatchSize => Gallery ? 72 : 18;
    private readonly MemoryLibrary _library;
    private readonly SkillCardArt _art = new();
    private readonly string _role;
    private readonly string[] _groups;
    private readonly List<MemoryGoal> _goals = new();
    private readonly Grid _layout;
    private readonly StackPanel _tools = new() { Spacing = 8 };
    private readonly StackPanel _selected = new() { Spacing = 7 };
    private readonly TextBlock _count = Text("", 16, true);
    private readonly TextBlock _status = Text("", 13, muted: true);
    private readonly TextBlock _pageLabel = Text("", 12, muted: true);
    private readonly TextBox _search = new() { Name = "MemorySearch", MinWidth = 80 };
    private readonly UniformGrid _tabs = new() { Rows = 1 };
    private readonly UniformGrid _tiles = new() { Columns = 3, VerticalAlignment = VerticalAlignment.Top };
    private readonly StackPanel _numbers = new() { Spacing = 6 };
    private readonly List<MemoryChoice> _matches = new();
    private readonly ScrollViewer _results;
    private readonly ScrollViewer _selection;
    private readonly Button _top, _more;
    private string _group;
    private int _tier, _plan, _tag, _numericCount;
    private bool _resetting, _saving, _fromPlanner;
    private bool IsCard => _group is "inherited" or "stage" or "arena_stage" or "transition";
    private bool IsItem => _group is "pitems" or "support_items";
    private bool Single => Fields["mode"] == "all" && _group is "inherited" or "hif";
    internal Dictionary<string, string> Fields { get; }

    internal MemoryPicker(MemoryLibrary library, Dictionary<string, string> fields, string role, string group, string primary = "",
        string? transferAction = null, string? transferNote = null)
    {
        _library = library;
        Fields = new(fields);
        _arena = group == "arena_stage";
        _primary = primary;
        _deck = new MemoryDeck(library, Fields, primary);
        _groups = _arena ? ["arena_stage", "pitems", "support_items", "transition", "switches", "requirements"]
            : fields.ContainsKey("hif") ? (!Active
                ? ["inherited", "ordinary", "hif", "stage", "pitems"] : ["inherited", "ordinary", "hif", "pitems"])
            : ["inherited", "ordinary", "stage", "pitems"];
        _role = role;
        _group = group;
        var corrected = RepairDraft();
        foreach (var key in _groups.Where(k => k is not ("requirements" or "switches"))) _goals.AddRange(MemoryGoal.Parse(key, Fields[key]));
        Title = _arena ? L("竞技场练卡", "競技場練卡") : L("选择回忆目标", "選擇回憶目標");
        Width = _arena ? 1160 : 1080;
        Height = _arena ? 800 : 755;
        MinWidth = _arena ? 940 : 840;
        MinHeight = 555;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        _search.TextChanged += (_, _) =>
        {
            if (_resetting) return;
            if (_tier == 0 && TypedUpgrade())
            {
                _tier = 1;
                _tools.Children[1] = RuleBar();
            }
            RefreshResults();
        };
        _top = Small(L("回到顶部", "回到頂部"), L("回到顶部", "回到頂部"), () => _results!.Offset = default);
        _more = Small(L("加载更多", "載入更多"), L("加载更多", "載入更多"), () => AddCards(BatchSize));
        _more.Name = "MemoryMoreCards";
        _top.Name = "MemoryTop";
        _results = new ScrollViewer { Name = "MemoryResults",
            Content = new StackPanel { Spacing = 6, Children = { _numbers, _tiles } },
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled, AllowAutoHide = false };
        _results.SizeChanged += (_, _) => ResizeTiles();
        _results.ScrollChanged += (_, e) =>
        {
            if (e.OffsetDelta.Y > 0 && _results.ScrollBarMaximum.Y - _results.Offset.Y < 100)
                AddCards(BatchSize);
        };
        var paging = Columns("*,Auto,Auto", _pageLabel, _more, _top);
        _catalog = RoadView.Rows("Auto,*,Auto", _tools, _results, paging);
        var left = RoadView.Rows("Auto,*", _tabs, new Grid { Children = { _catalog, _requirements } });
        _selection = new ScrollViewer { Content = _selected, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled };
        var summary = Text(_arena ? L("点击卡图编辑", "點選卡圖編輯") :
            fields["mode"] == "all" ? L("全部满足", "全部符合") : L("任一满足", "任一符合"), 13, true);
        var right = Panel(RoadView.Rows("Auto,*", Columns("*,Auto", _count, summary), _selection), 12);
        var cancel = RoadView.Button(L("取消", "取消"), () => Close(false));
        cancel.Name = "MemoryCancel";
        var save = RoadView.Button(corrected.Count == 0 ? L("保存目标", "儲存目標") : L("确认修正并保存", "確認修正並儲存"), Save, true);
        save.Name = "MemoryApply";
        _fromPlanner = transferAction != null;
        if (_fromPlanner)
        {
            save.Content = transferAction;
            Avalonia.Automation.AutomationProperties.SetName(save, transferAction);
        }
        var body = Columns(_arena ? "*,410" : "*,304", left, right);
        var content = _arena ? RoadView.Rows("Auto,*", _setup, body) : body;
        if (!string.IsNullOrWhiteSpace(transferNote))
            content = RoadView.Rows("Auto,*", Text(transferNote, 13), content);
        if (corrected.Count > 0)
        {
            var groups = string.Join("、", corrected);
            var note = Text(L($"旧设置中的临时强化已在草稿中改为 +（{groups}）。保存后生效，取消可保留原设置。",
                $"舊設定中的臨時強化已在草稿中改為 +（{groups}）。儲存後生效，取消可保留原設定。"), 13, true);
            note.Name = "MemoryGradeRepair";
            content = RoadView.Rows("Auto,*", Panel(note, 9), content);
        }
        _layout = RoadView.Rows("*,Auto", content, Columns("*,Auto", _status, Row(cancel, save)));
        _layout.Margin = new Thickness(17, 10, 17, 14);
        Content = _layout;
        KeyDown += (_, e) =>
        {
            if (_saving) return;
            if (e.Key == Key.Escape) Close(false);
            if (e.Key == Key.F && e.KeyModifiers == KeyModifiers.Control && _catalog.IsVisible)
            { _search.Focus(); _search.SelectAll(); }
        };
        Closing += (_, e) => { if (_saving) e.Cancel = true; };
        Closed += (_, _) => _art.Dispose();
        if (_arena) SetupArena();
        Switch(group);
    }

    private void Switch(string group, int origin = 0, string side = "")
    {
        _resetting = true;
        _group = group;
        _origin = origin;
        _slotSide = side;
        _tier = group == "arena_stage" ? 1 : 0;
        _plan = _tag = 0;
        _catalog.IsVisible = group is not ("requirements" or "switches");
        _requirements.IsVisible = !_catalog.IsVisible;
        _tools.Children.Clear();
        _search.Text = "";
        _search.Watermark = IsCard ? L("搜卡名或效果，如 轨道修正、集中", "搜尋卡名或效果，如 軌道修正、集中")
            : IsItem ? L("搜道具名、支援卡或效果", "搜尋道具名、支援卡或效果")
            : group == "hif" ? L("搜触发卡名或效果", "搜尋觸發卡名或效果")
            : L("搜声乐、体力、好印象、百分比…", "搜尋聲樂、體力、好印象、百分比…");
        // The search box was in the previous filter row. A control may have only one parent.
        if (_search.Parent is Grid old) old.Children.Remove(_search);
        var plan = Select("MemoryPlan", [L("全部类型", "全部類型"), Plan(1), Plan(2), Plan(3), Plan(0)], 0,
            n => { _plan = n; RefreshResults(); });
        var filters = IsCard ? new[] { L("全部稀有度", "全部稀有度"), "SSR", "SR", "R", "N", "LEGEND" }
            : new[] { IsItem ? L("全部来源", "全部來源") : L("全部效果", "全部效果") }.Concat(Tags().Select(Header)).ToArray();
        var tag = Select("MemoryTag", filters, 0, n => { _tag = n; RefreshResults(); });
        _tools.Children.Add(Columns("*,119,125", _search, plan, tag));
        _tools.Children.Add(RuleBar());
        _resetting = false;
        _results.Offset = default;
        _selection.Offset = default;
        if (_requirements.IsVisible)
        {
            _requirements.Offset = default;
            _requirements.Content = group == "switches" ? SwitchSettings() : Requirements();
        }
        Redraw(reset: true);
    }

    private string[] Tags() => _group switch
    {
        "pitems" => Active ? ["support", "idol"] : ["support", "idol", "scenario"],
        "support_items" => ["support"],
        "ordinary" => ["initial", "bonus", "lesson", "exam"],
        _ => ["extra", "draw", "exclude"]
    };

    // The two editors share one validation request. Repair only known card names
    // in the private draft, never an effect, a customization level or a rank.
    private List<string> RepairDraft()
    {
        var corrected = new List<string>();
        foreach (var key in new[] { "inherited", "stage", "arena_stage", "transition" })
        {
            if (!Fields.TryGetValue(key, out var raw) || !MemoryLibrary.Normalize(raw).Contains("++")) continue;
            var goals = MemoryGoal.Parse(key, raw).ToArray();
            bool changed = false;
            for (int i = 0; i < goals.Length; i++)
            {
                var name = MemoryLibrary.Normalize(goals[i].Name);
                int count = name.Length - name.TrimEnd('+').Length;
                if (count is not (2 or 3)) continue;
                var upgraded = name.TrimEnd('+') + "+";
                if (_library.Find(key, upgraded) == null) continue;
                goals[i] = goals[i] with { Name = upgraded };
                changed = true;
            }
            if (!changed) continue;
            corrected.Add(Group(key));
            Fields[key] = string.Join("；", goals.Select(g => g.Value));
        }
        return corrected;
    }

    // A '+' inside an effect is just search text.
    private bool TypedUpgrade()
    {
        if (_group is not ("inherited" or "stage")) return false;
        var key = SearchKey(_search.Text ?? "");
        return key.EndsWith('+') && _library.For(_group).Any(c => SearchKey(c.Title) == key[..^1]);
    }

    private Control RuleBar()
    {
        ComboBox Rule(string key)
        {
            var box = Select("MemoryRule_" + key, [L("精确", "精確"), "至少"], Fields[key] == "minimum" ? 1 : 0, n =>
            {
                Fields[key] = n == 1 ? "minimum" : "exact";
                Redraw();
            });
            box.Width = 82;
            ToolTip.SetTip(box, key switch
            {
                "grade" => L("精确区分普通和 +。选「至少」时，普通目标也接受同名的 + 卡。", "精確區分普通和 +。選「至少」時，普通目標也接受同名的 + 卡。"),
                "value" when _groups.Contains("hif") => L("普通词条与 HIF 能力共用数值匹配规则", "普通詞條與 HIF 能力共用數值比對規則"),
                "value" => L("普通词条的数值匹配规则", "普通詞條的數值比對規則"),
                _ => L("舞台卡组中每种卡的张数", "舞台牌組中每種卡的張數")
            });
            return box;
        }
        if (IsItem) return ItemRules();
        if (_group == "arena_stage")
        {
            var origin = Select("ArenaOrigin", [L("全部来源", "全部來源"), "固有", L("支援技能", "支援技能"), "普通"], _origin,
                n => { _origin = n; _slotSide = ""; RefreshResults(); });
            origin.Width = 118;
            var load = Small(L("导入链接", "匯入連結"), L("导入 GKTools 卡组", "匯入 GKTools 牌組"), OpenLink);
            load.Name = "ArenaImportLink";
            return Columns("*,Auto", Row(origin, Text(L("张数", "張數"), 13, true), Rule("quantity")), load);
        }
        if (_group == "transition")
            return Text(L("同名普通卡和 + 卡都不算杂卡。基础卡、固有卡和麻烦卡自动豁免。", "同名普通卡和 + 卡都不算雜卡。基礎卡、固有卡和麻煩卡自動豁免。"), 13);
        if (!IsCard)
        {
            var info = _group == "ordinary" ? L("含触发概率与效果数值", "含觸發機率與效果數值")
                : L("按触发卡、每场次数和效果核对", "依觸發卡、每場次數和效果核對");
            return Columns("Auto,85,*", Text(L("数值", "數值"), 13, true), Rule("value"), Short(info, 12, muted: true));
        }
        var grade = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 3 };
        void Levels()
        {
            grade.Children.Clear();
            foreach (int n in new[] { 0, 1 })
            {
                string value = n == 0 ? "普通" : "+";
                var button = Tile(Text(value, 13, n == _tier), L("强化", "強化") + value, () =>
                {
                    if (TypedUpgrade())
                        _search.Text = _search.Text!.TrimEnd(' ', '+', '＋');
                    _tier = n;
                    Levels();
                    RefreshResults();
                }, n == _tier);
                button.Name = "MemoryGrade" + n;
                button.Padding = new Thickness(7, 5);
                button.MinWidth = 31;
                grade.Children.Add(button);
            }
        }
        Levels();
        var row = Row(Text(L("强化", "強化"), 13, true), grade, Rule("grade"));
        if (_group == "stage")
        {
            row.Children.Add(Text(L("张数", "張數"), 13, true));
            row.Children.Add(Rule("quantity"));
        }
        return row;
    }

    private void Redraw(bool reset = false)
    {
        _tabs.Children.Clear();
        foreach (var key in _groups)
        {
            if (_arena && Mode == "sub" && key is "pitems" or "support_items") continue;
            int n = _goals.Count(g => g.Group == key);
            var caption = key == "pitems" && _arena ? L("主面道具", "主面道具") : Group(key);
            var label = Text(caption + (n > 0 ? $"  {n}" : ""), _arena ? 13 : 14, _group == key);
            label.HorizontalAlignment = HorizontalAlignment.Center;
            var tab = Tile(label, Group(key), () => Switch(key), key == _group);
            tab.Padding = new Thickness(4, 7);
            tab.Name = "MemoryTab_" + key;
            tab.Margin = new Thickness(2, 0);
            _tabs.Children.Add(tab);
        }
        if (_arena) RenderArena();
        else RenderSelection();
        if (_catalog.IsVisible) RenderResults(reset);
        if (_arena)
        {
            _status.Text = ArenaHint();
            return;
        }
        _status.Text = _group == "stage" ? L("再次点同一张卡可增加数量，右侧可减回。", "再次點同一張卡可增加數量，右側可減回。")
            : Single ? L("本项单选。点另一张可替换，再点已选项可取消。", "本項單選。點另一張可替換，再點已選項可取消。")
            : L("点击添加，再点取消。悬停可核对日文原文。", "點選新增，再點取消。懸停可核對日文原文。");
        if (IsCard) _status.Text += L("  可获得的卡以本局为准。", "  可取得的卡以本局為準。");
    }

    private void ResizeTiles()
    {
        _tiles.Columns = Gallery ? CardPreview.GalleryColumns(_results.Bounds.Width) : 2;
    }

    private void RefreshResults()
    {
        if (_resetting || !_catalog.IsVisible) return;
        RenderResults(reset: true);
    }

    private void RenderResults(bool reset = false)
    {
        var offset = _results.Offset;
        ResizeTiles();
        var text = SearchKey(_search.Text ?? "");
        bool Match(MemoryChoice c)
        {
            if (_plan != 0 && c.Plan != _plan % 4) return false;
            if (_tag != 0 && (IsCard ? c.Rarity != new[] { "", "SSR", "SR", "R", "N", "LEGEND" }[_tag]
                    : c.Kind != Tags()[_tag - 1])) return false;
            if (c.Forms.All(f => f.Grade != _tier)) return false;
            var form = c.Forms.First(f => f.Grade == _tier);
            if ((_arena || IsItem && Active) && !Eligible(c, form)) return false;
            if (text == "") return true;
            var extra = IsCard || IsItem ? form.Description + " " + c.Source :
                _group == "hif" ? Hif(c) : Ordinary(c).ToString();
            return SearchKey($"{form.Name} {extra} {c.Stat} {Plan(c.Plan)} {Header(c.Kind)} {c.Rarity}").Contains(text);
        }
        int batch = reset ? BatchSize : Math.Max(_tiles.Children.Count, BatchSize);
        _matches.Clear();
        _numbers.Children.Clear();
        _numericCount = 0;
        _tiles.Children.Clear();
        var matches = _library.For(_group).Where(Match).ToList();
        if (_group == "arena_stage") matches = matches.OrderByDescending(c => c.Forms[0].Origin == "idol").ToList();
        if (_group == "ordinary")
        {
            foreach (var kind in new[] { "initial", "bonus" })
                foreach (var stat in new[] { "Vo", "Da", "Vi", "P" })
                    NumberRow(matches.Where(c => c.Kind == kind && c.Stat == stat).ToArray());
            _matches.AddRange(matches.Where(c => c.Kind is not ("initial" or "bonus")));
        }
        else _matches.AddRange(matches);
        AddCards(batch);
        if (matches.Count == 0)
        {
            var empty = Text(IsCard && text.EndsWith("++")
                ? L("培育卡只能永久强化一次，请用卡名或「卡名+」搜索。", "培育卡只能永久強化一次，請用卡名或「卡名+」搜尋。")
                : L("未找到匹配项，试试缩短关键词或更换筛选条件。", "找不到符合項目，請縮短關鍵字或更換篩選條件。"), 14, muted: true);
            empty.Margin = new Thickness(12);
            _numbers.Children.Add(empty);
        }
        _results.Offset = reset ? default : offset;
    }

    private void NumberRow(MemoryChoice[] values)
    {
        if (values.Length == 0) return;
        var first = values[0];
        _numericCount += values.Length;
        var title = Ordinary(first).Title.Split('+')[0].Trim();
        var row = new UniformGrid { Columns = 4 };
        foreach (var value in values)
        {
            var form = value.Forms[0];
            var amount = Text("+" + value.Title.Split('+').Last(), 14, true);
            amount.HorizontalAlignment = HorizontalAlignment.Center;
            bool chosen = Find(value, form) != null;
            if (chosen) amount.Text = "✓ " + amount.Text;
            var button = Tile(amount, Ordinary(value).Title, () => Choose(value, form), chosen);
            button.Name = "MemoryChoice";
            button.Tag = form.Name;
            button.Margin = new Thickness(3, 1);
            button.Padding = new Thickness(4, 6);
            ToolTip.SetTip(button, form.Name);
            row.Children.Add(button);
        }
        _numbers.Children.Add(Columns("36,90,*", Picture(_art, first, null, _role, 36), Text(title, 13, true), row));
    }

    private Button GalleryTile(MemoryChoice choice, MemoryForm form, MemoryGoal? selected)
    {
        var art = Picture(_art, choice, form, ArtRole(form), CardPreview.Thumbnail, choice.Title);
        var targets = _group == "arena_stage" ? Targets(choice.Title) : [];
        int count = _group == "stage" ? selected?.Quantity ?? 0 : targets.Length;
        var picture = count > 1 ? CardPreview.Marked(art, false, 0, $"×{count}") :
            form.ItemUpgraded ? CardPreview.Marked(art, true, 0) : art;
        var title = _group == "hif" ? choice.Title : form.Name;
        string details;
        if (_group == "hif") details = $"{choice.Title}\n{Hif(choice)}\n{form.Name}";
        else if (_group is "arena_stage" or "transition")
            details = string.Join("\n\n", choice.Forms.Select(f => CardDetails(choice, f, f.Name)));
        else details = CardDetails(choice, form, title);
        if (targets.Length > 0)
            details += "\n\n" + string.Join("\n", targets.Select(g =>
                (g.Pin == "" ? L("已选", "已選") : g.Pin + L("回忆", "回憶")) + " · " + SlotSummary(g, Form(g))));
        if (count > 1) details += L($"\n已选 {count} 张", $"\n已選 {count} 張");
        string? blocked = null;
        if (selected == null && _group == "arena_stage" && form.Origin is "idol" or "support"
            && LayoutFor(Slots.Append(NewSlot(form)).ToArray(), true) == null)
            blocked = PositionError(form);
        else if (selected == null && AtItemLimit(choice))
            blocked = L($"支援道具最多 {ItemLimit} 件。", $"支援道具最多 {ItemLimit} 件。");
        if (blocked != null) details = blocked + "\n" + details;
        var button = CardPreview.Choice(picture, title, details, () => Choose(choice, form));
        button.IsEnabled = blocked == null;
        return button;
    }

    private Button EffectTile(MemoryChoice choice, MemoryForm form, bool selected)
    {
        var (title, detail) = Ordinary(choice);
        var head = Text((selected ? "✓  " : "") + title, 14, true);
        head.MaxLines = 2;
        head.TextTrimming = TextTrimming.CharacterEllipsis;
        var body = Text(detail, 12, muted: true);
        body.MaxLines = 3;
        body.TextTrimming = TextTrimming.CharacterEllipsis;
        var lines = new StackPanel { Spacing = 4, VerticalAlignment = VerticalAlignment.Center, Children = { head, body } };
        var card = Tile(Columns("43,*", Picture(_art, choice, form, _role, 43), lines),
            title + "  " + detail, () => Choose(choice, form), selected);
        card.MinHeight = 98;
        CardPreview.Details(card, form.Name);
        return card;
    }

    private void AddCards(int count)
    {
        foreach (var c in _matches.Skip(_tiles.Children.Count).Take(count))
        {
            var form = c.Forms.First(f => f.Grade == _tier);
            var selected = Find(c, form);
            var card = Gallery ? GalleryTile(c, form, selected) : EffectTile(c, form, selected != null);
            card.Name = "MemoryChoice";
            card.Tag = form.Name;
            if (!Gallery) card.Margin = new Thickness(3);
            _tiles.Children.Add(Gallery ? CardPreview.Highlight(card, selected != null, out _) : card);
        }
        _more.IsVisible = _tiles.Children.Count < _matches.Count;
        _top.IsVisible = _tiles.Children.Count > BatchSize;
        _pageLabel.Text = $"{_numericCount + _tiles.Children.Count} / {_numericCount + _matches.Count}";
    }

    private MemoryGoal? Find(MemoryChoice item, MemoryForm form) => _goals.FirstOrDefault(g =>
        g.Group == _group && (_group is "hif" or "arena_stage" or "transition" ? _library.Find(_group, g.Name) == item
            : MemoryLibrary.Normalize(g.Name) == form.Name));

    private void Choose(MemoryChoice item, MemoryForm form)
    {
        if (_group == "arena_stage")
        {
            AddSlot(item, form);
            return;
        }
        var current = Find(item, form);
        if (current != null)
        {
            if (_group == "stage") Change(current, 1);
            else { _goals.Remove(current); Redraw(); }
            return;
        }
        if (Single) _goals.RemoveAll(g => g.Group == _group);
        if (AtItemLimit(item)) return;
        if ((_arena || Active) && _group == "pitems" && item.Kind == "idol")
            _goals.RemoveAll(g => g.Group == _group && _library.Find(_group, g.Name)?.Kind == "idol");
        _goals.Add(new(_group, form.Name));
        Redraw();
    }

    private void Change(MemoryGoal goal, int delta)
    {
        int index = _goals.IndexOf(goal);
        int value = goal.Quantity + delta;
        if (index < 0 || value is < 1 or > 99) return;
        _goals[index] = goal with { Quantity = value };
        Redraw();
    }

    private Control SelectedIcons(IEnumerable<MemoryGoal> items)
    {
        var icons = new WrapPanel();
        foreach (var goal in items)
        {
            var choice = _library.Find(goal.Group, goal.Name);
            var form = choice?.Forms.FirstOrDefault(f => f.Name == MemoryLibrary.Normalize(goal.Name)) ?? choice?.Forms[0];
            var remove = Small("×", L("移除", "移除") + goal.Name, () => { _goals.Remove(goal); Redraw(); });
            remove.Name = "MemoryRemove";
            remove.Tag = goal.Value;
            remove.HorizontalAlignment = HorizontalAlignment.Right;
            remove.VerticalAlignment = VerticalAlignment.Top;
            remove.Width = remove.Height = remove.MinHeight = remove.MinWidth = 21;
            remove.Padding = new Thickness(0);
            var art = TargetIcon(_art, choice, form, _role, goal, 52);
            art.Margin = new Thickness(0, 7, 17, 0);
            var tile = new Grid { Margin = new Thickness(2), Children = { art, remove } };
            CardPreview.Details(tile, CardDetails(choice, form, goal.Name));
            icons.Children.Add(tile);
        }
        return icons;
    }

    private void RenderSelection()
    {
        _count.Text = $"{L("已选", "已選")}  {_goals.Count} " + L("项", "項");
        _selected.Children.Clear();
        foreach (var key in _groups)
        {
            var items = _goals.Where(g => g.Group == key).ToList();
            if (items.Count == 0) continue;
            var comparison = Fields[key is "stage" or "inherited" ? "grade" : "value"] == "minimum" ? "至少" : L("精确", "精確");
            var caption = key is "stage" or "inherited" ? L("强化", "強化") : L("数值", "數值");
            if (key == "stage") comparison += "  ·  " + L("张数", "張數") + (Fields["quantity"] == "minimum" ? "至少" : L("精确", "精確"));
            _selected.Children.Add(Columns("Auto,*", Text(Group(key), 13, true),
                Short(key == "pitems" ? "" : caption + comparison, 11, muted: true)));
            if (key == "pitems")
            {
                _selected.Children.Add(SelectedIcons(items));
                continue;
            }
            foreach (var goal in items)
            {
                var choice = _library.Find(key, goal.Name);
                var form = choice?.Forms.FirstOrDefault(f => f.Name == MemoryLibrary.Normalize(goal.Name)) ?? choice?.Forms[0];
                var title = goal.Name;
                var sub = "";
                if (choice != null && key == "ordinary") (title, sub) = Ordinary(choice);
                if (choice != null && key == "hif") (title, sub) = (choice.Title, Hif(choice));
                var lines = new StackPanel { Spacing = 3, VerticalAlignment = VerticalAlignment.Center };
                if (choice?.Forms.Length > 1 && form != null)
                {
                    var grades = Select("MemorySelectedForm", choice.Forms.Select(f => f.Name).ToArray(),
                        Array.IndexOf(choice.Forms, form), index =>
                        {
                            int position = _goals.IndexOf(goal);
                            if (position < 0) return;
                            _goals[position] = goal with { Name = choice.Forms[index].Name };
                            Redraw();
                        });
                    grades.Tag = key + ":" + goal.Name;
                    grades.FontSize = 13;
                    ToolTip.SetTip(grades, title + " · " + L("更改强化等级", "更改強化等級"));
                    lines.Children.Add(grades);
                }
                else lines.Children.Add(Text(title.Length == 0 ? L("空白目标", "空白目標") : title, 13, true));
                if (sub != "") lines.Children.Add(Text(sub, 11, muted: true));
                if (key == "stage")
                {
                    var minus = Small("−", L("减少", "減少") + title, () => Change(goal, -1));
                    var plus = Small("+", "增加" + title, () => Change(goal, 1));
                    minus.IsEnabled = goal.Quantity > 1;
                    plus.IsEnabled = goal.Quantity < 99;
                    minus.Name = "MemoryDecrement";
                    plus.Name = "MemoryIncrement";
                    lines.Children.Add(Row(minus, Text($"× {goal.Quantity}", 13, true), plus));
                }
                var remove = Small("×", L("移除", "移除") + title, () => { _goals.Remove(goal); Redraw(); });
                remove.Name = "MemoryRemove";
                var picture = key is "inherited" or "stage"
                    ? TargetIcon(_art, choice, form, _role, goal, 38, minimum: Fields["quantity"] == "minimum")
                    : Picture(_art, choice, form, _role, 38);
                var line = Columns("42,*,32", picture, lines, remove);
                CardPreview.Details(line, key is "inherited" or "stage"
                    ? CardDetails(choice, form, goal.Name, goal) : goal.Value);
                _selected.Children.Add(line);
            }
        }
        if (_goals.Count == 0)
            _selected.Children.Add(Text(L("从左侧选择目标，未填写的类别会忽略。", "從左側選擇目標，未填寫的類別會略過。"), 13, muted: true));
    }

    private async void Save()
    {
        if (_saving) return;
        if (_fromPlanner && !Active)
        {
            _status.Text = L("请选择练卡方式，或取消返回试算。", "請選擇練卡方式，或取消返回試算。");
            return;
        }
        _saving = true;
        _layout.IsEnabled = false;
        _status.Text = L("正在核对目标…", "正在核對目標…");
        try
        {
            foreach (var key in _groups.Where(k => k is not ("requirements" or "switches")))
                Fields[key] = string.Join("；", _goals.Where(g => g.Group == key).Select(g => g.Value));
            await MemoryLibrary.Validate(Fields, Fields.ContainsKey("hif"), _primary);
            _saving = false;
            Close(true);
        }
        catch (Exception error)
        {
            _status.Text = _arena && error.Message.Contains("互斥") && SwitchConflict() is { } conflict
                ? conflict : error.Message.Contains("范围重叠")
                ? L("目标有重叠。请移除重复项，或把对应的「至少」改为「精确」。", "目標範圍重疊。請移除重複項目，或將對應的「至少」改為「精確」。")
                : error.Message;
            _status.Opacity = 1;
            _saving = false;
            _layout.IsEnabled = true;
        }
    }
}
