using System;
using System.Collections.Generic;
using System.Linq;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Input;
using Avalonia.Layout;
using Avalonia.Media;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper.ValueType;
using SukiUI.Controls;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;

namespace MFAAvalonia.Helper;

/// <summary>Edits only the active custom branch. The queue still serializes the ordinary Maa options.</summary>
internal sealed class CultivationControls : StackPanel
{
    internal const string Settings = "HIF 培育策略";
    private const string CardRule = "HIF 选牌依据";

    internal static bool ShowOption(string? name, DragItemViewModel? source)
    {
        if (name != "再挑战前手动接管") return true;
        var difficulty = source?.InterfaceItem?.Option?.FirstOrDefault(o => o.Name == "培育难度");
        var mode = MaaProcessor.Interface?.Option?.GetValueOrDefault("培育难度")?.Cases?.ElementAtOrDefault(difficulty?.Index ?? 0)?.Name;
        return mode is not ("初" or "初 LEGEND");
    }

    // Saved queues keep inactive branches too. Move the old choices before
    // TaskLoader expands the active menu, so changing modes preserves the other ones.
    private static void UpgradeMenu(Option parent)
    {
        if (parent.SubOptions is not { Count: > 0 } items) return;
        foreach (var field in items)
        {
            if (field.Name == "Hiro 培育演出")
            {
                field.Name = "培育演出方式";
                field.Index = field.Index is >= 1 and <= 5 ? field.Index - 1 : 0;
            }
            else if (field.Name == "HIF 选拔出牌策略")
            {
                field.Name = parent.Name == "HIF 全程方案" ? "HIF 全程选拔出牌策略" : "HIF 仅选拔出牌策略";
                field.Index = field.Index > 0 ? field.Index - 1 : null;
            }
            else if (field.Name == "导入编成方案" && parent.Name == "HIF 编成方式")
            {
                var plan = field.Data?.GetValueOrDefault("blueprint");
                field.Name = "高级编成设置";
                field.Index = string.IsNullOrEmpty(plan) ? 0 : 1;
                field.SubOptions = [new Option { Name = "导入编成方案", Data = field.Data }];
                field.Data = null;
            }
            UpgradeCount(field);
            UpgradeMenu(field);
        }
    }

    private static void UpgradeCount(Option field)
    {
        if (field.Index is not int index || field.Data is { Count: > 0 }) return;
        string key, value;
        switch (field.Name)
        {
            case "培育次数":
            case "整局培育次数":
                key = "produce_times";
                var entered = field.SubOptions?.Find(c => c.Name == "手动输入培育次数")?.Data?.GetValueOrDefault(key);
                value = index switch
                {
                    >= 0 and <= 5 => (index + 1).ToString(),
                    6 => "0", // Only the former infinity choice may start unlimited runs.
                    7 when uint.TryParse(entered, out var n) && n > 0 => n.ToString(),
                    _ => "1"
                };
                break;
            case "普通租借刷新次数":
                key = "rental_refreshes";
                value = index switch { 0 => "10", 2 => "0", _ => "3" };
                break;
            case "每场再挑战上限":
                key = "exam_retries";
                value = index is >= 0 and <= 3 ? (3 - index).ToString() : "3";
                break;
            default:
                return;
        }
        field.Index = null;
        field.SubOptions = null;
        field.Data = new() { [key] = value };
    }

    // Maa stores numeric indices, including inactive children. The renamed card
    // field distinguishes a saved custom preset from the old fourth choice.
    internal static void Migrate(Option option)
    {
        if (option.Name == "培育难度") UpgradeMenu(option);
        if (option.Name == "Hiro 自动选择回忆" && option.SubOptions is { Count: > 0 } children
            && !children.Any(c => c.Name == "回忆扫描方式"))
        {
            var grouped = children.FindAll(c => c.Name is "Hiro 回忆库存读取" or "Hiro 开局前补扫回忆" or "扫描中断后继续");
            if (grouped.Count > 0)
            {
                children.RemoveAll(grouped.Contains);
                children.Add(new Option { Name = "回忆扫描方式", Index = 0, SubOptions = grouped });
            }
        }
        if (option.Name != Settings || option.SubOptions?.Any(o => o.Name is CardRule or "HIF 联网微调") == true) return;
        if (option.Index == 3) option.Index = 0;
        else if (option.Index == 4) option.Index = 3;
        if (option.SubOptions?.Find(o => o.Name == "HIF 牌组偏好") is { } saved)
        {
            saved.Name = CardRule;
            saved.Index = saved.Index == 2 ? 1 : 0;
        }
    }

    private readonly Option _parent;
    private readonly DragItemViewModel? _source;
    private readonly Action _save;
    private readonly TextBlock _message = Text("", 12, muted: true);
    private bool _attached;
    private Option Field(string name) => _parent.SubOptions!.First(item => item.Name == name);

    internal CultivationControls(Option parent, DragItemViewModel? source, Action save)
    {
        _parent = parent;
        _source = source;
        _save = save;
        Name = "HifStrategyControls";
        Spacing = 8;
        Margin = new Thickness(3, 6, 3, 4);
        AttachedToVisualTree += (_, _) => _attached = true;
        DetachedFromVisualTree += (_, _) => _attached = false;
        Render();
    }

    private string Input(string name, string key) => Field(name).Data?.GetValueOrDefault(key) ?? "";

    private void Render()
    {
        Children.Clear();
        if (_parent.Index == 4 && _parent.SubOptions?.Find(o => o.Name == "HIF 联网微调") is { } online)
        {
            Children.Add(new CultivationGuide(online, _source, _save));
            return;
        }
        if (_parent.SubOptions?.Any(o => o.Name == "HIF 日程优先") != true) return;
        var route = CultivationPicker.Read(Input("HIF 日程优先", "route_order"));
        var cards = CultivationPicker.Read(Input("HIF 优先卡名", "card_order"));
        void EditRow(string label, List<string> items, string empty, bool card)
        {
            string title = items.Count == 0 ? empty : string.Join(" › ", items.Take(3)
                .Select(s => card ? s : CultivationPicker.Label(s))) + (items.Count > 3 ? $"  +{items.Count - 3}" : "");
            var edit = Tile(Columns("Auto,*,Auto", Text(label, 14, true), Short(title, 13, muted: true),
                Text(L("编辑  ›", "編輯  ›"), 13)), label, () => Open(card));
            edit.Name = card ? "StrategyCards" : "StrategyRoute";
            ToolTip.SetTip(edit, title);
            Children.Add(edit);
        }
        EditRow(L("日程顺序", "日程順序"), route, L("按日程策略选择", "按日程策略選擇"), false);
        EditRow(L("优先卡牌", "優先卡牌"), cards, L("按牌表选择", "按牌表選擇"), true);
        void Rule(string name, string title, string[] labels)
        {
            var field = Field(name);
            Children.Add(Columns("100,*", Text(title, 14), Select("Strategy" + name, labels,
                field.Index ?? 0, index => { field.Index = index; _save(); })));
        }
        Rule("HIF 日程来源", L("日程来源", "日程來源"),
            [L("优先本地模板", "優先本機範本"), L("仅用内置模板", "僅用內建範本")]);
        Rule(CardRule, L("选牌依据", "選牌依據"),
            [L("按流派，有本地攻略时参考", "按流派，有本機攻略時參考"),
             L("按流派，仅用内置规则", "按流派，僅用內建規則")]);
        Rule("HIF 培育估值", L("培育估值", "培育估值"),
            [L("模拟与规则", "模擬與規則"), L("仅用规则", "僅用規則"),
             L("模拟，允许估算首场增益", "模擬，允許估算首場增益")]);
        Rule("HIF 轮间偏好", L("本战轮间", "本戰輪間"),
            [L("均衡补牌", "均衡補牌"), L("优先回体力", "優先回體力"), L("只补核心卡", "只補核心卡")]);
        Children.Add(_message);
        _message.Text = L("攻略不会自动下载。没有匹配项时用内置规则。练卡目标优先。", "攻略不會自動下載。沒有相符項目時用內建規則。練卡目標優先。");
    }

    private async void Open(bool cards)
    {
        if (TopLevel.GetTopLevel(this) is not Window owner || !IsEffectivelyEnabled || !IsHitTestVisible) return;
        IsHitTestVisible = false;
        try
        {
            var name = cards ? "HIF 优先卡名" : "HIF 日程优先";
            var key = cards ? "card_order" : "route_order";
            if (cards) _message.Text = L("正在读取本机卡片…", "正在讀取本機卡片…");
            var library = cards ? await MemoryLibrary.Load() : null;
            if (!_attached || !IsEffectivelyEnabled || !Instances.RootViewModel.Idle) return;
            var draft = new CultivationPicker(Input(name, key), library, MemoryControls.ActiveRole(library, _source),
                Field("HIF 考后外出").Index != 1);
            if (await draft.ShowDialog<bool>(owner) && _attached && IsEffectivelyEnabled && Instances.RootViewModel.Idle)
            {
                (Field(name).Data ??= new())[key] = draft.Value;
                if (!cards) Field("HIF 考后外出").Index = draft.PostExamOuting ? 0 : 1;
                _save();
            }
            if (_attached) Render();
        }
        catch (Exception ex) { _message.Text = ex.Message; }
        finally { IsHitTestVisible = true; }
    }
}

internal sealed class CultivationPicker : SukiWindow
{
    private static readonly (string Name, string Traditional, string Help, string Hint)[] Activities =
    [
        ("训练", "訓練", "同类训练仍比较属性与 SP", "同類訓練仍比較屬性與 SP"),
        ("授业", "授業", "沿用课程中的选项判断", "沿用課程中的選項判斷"),
        ("咨询", "諮詢", "用 P 点购买、强化或删卡", "用 P 點購買、強化或刪卡"),
        ("外出", "外出", "选择外出事件", "選擇外出事件"),
        ("差入", "差入", "领取卡牌或饮料奖励", "領取卡牌或飲料獎勵"),
        ("特别指导", "特別指導", "使用已有的卡牌定制策略", "使用已有的卡牌定製策略"),
        ("休息", "休息", "恢复体力", "恢復體力")
    ];

    private readonly MemoryLibrary? _library;
    private readonly SkillCardArt _art = new();
    private readonly string _role;
    private readonly List<string> _order;
    private readonly UniformGrid _choices = new() { Columns = 2, VerticalAlignment = VerticalAlignment.Top };
    private readonly StackPanel _selected = new() { Spacing = 7 };
    private readonly TextBox _search = new() { Name = "StrategySearch", MinWidth = 90 };
    private readonly TextBlock _count = Text("", 16, true);
    private readonly TextBlock _summary = Text("", 12, muted: true);
    private readonly ScrollViewer _list, _catalog;
    private readonly Button _more;
    private int _plan, _limit = 18;
    private const string Separator = "；";

    internal static List<string> Read(string input)
    {
        char[] split = input.Contains(Separator) ? ['；'] : [',', '，', '、', '>', '＞'];
        return input.Split(split, StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
            .Select(s => s.TrimEnd('+', '＋')).Where(s => s.Length > 0).Distinct().ToList();
    }

    internal string Value => _order.Count == 0 ? "" : string.Join(Separator, _order) + Separator;

    internal static string Label(string value)
    {
        foreach (var a in Activities)
            if (a.Name == value || a.Traditional == value) return L(a.Name, a.Traditional);
        return value;
    }

    private readonly ToggleSwitch _outing = new() { Name = "StrategyPostExamOuting", OnContent = "", OffContent = "" };
    internal bool PostExamOuting => _outing.IsChecked == true;

    internal CultivationPicker(string value, MemoryLibrary? library, string role, bool postExamOuting)
    {
        _library = library;
        _role = role;
        _order = Read(value);
        bool cards = library != null;
        Name = "StrategyPicker";
        Title = cards ? L("优先卡牌", "優先卡牌") : L("日程顺序", "日程順序");
        Width = cards ? 1100 : 940;
        Height = cards ? 745 : 620;
        MinWidth = 800;
        MinHeight = 510;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        var tools = new StackPanel { Spacing = 9 };
        if (cards)
        {
            _search.Watermark = L("搜索卡名、效果或关键词", "搜尋卡名、效果或關鍵字");
            _search.TextChanged += (_, _) => Refresh(true);
            var plan = Select("StrategyPlan", [L("全部类型", "全部類型"), Plan(1), Plan(2), Plan(3), Plan(0)], 0,
                index => { _plan = index; Refresh(true); });
            tools.Children.Add(Columns("*,130", _search, plan));
        }
        else
        {
            _outing.IsChecked = postExamOuting;
            var rule = new StackPanel { Spacing = 3 };
            rule.Children.Add(Text(L("考后低体力优先外出", "考後低體力優先外出"), 15, true));
            rule.Children.Add(Text(L("选拔第 8、14 天体力低于 21 时，外出排在手动顺序之前。",
                "選拔第 8、14 天體力低於 21 時，外出排在手動順序之前。"), 12, muted: true));
            tools.Children.Add(Panel(Columns("*,Auto", rule, _outing), 10));
            tools.Children.Add(Text(L("可选日程", "可選日程"), 16, true));
        }
        _catalog = new ScrollViewer { Content = _choices, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled };
        _list = new ScrollViewer { Content = _selected, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled };
        _more = Small(L("加载更多", "載入更多"), L("加载更多", "載入更多"), () => { _limit += 18; Refresh(); });
        _more.Name = "StrategyMore";
        var left = RoadView.Rows("Auto,*,Auto", tools, _catalog, Columns("*,Auto", _summary, _more));
        var clear = Small(L("清空", "清空"), L("清空优先顺序", "清空優先順序"), () => { _order.Clear(); Refresh(); });
        clear.Name = "StrategyClear";
        var header = Columns("*,Auto", _count, clear);
        var right = Panel(RoadView.Rows("Auto,*,Auto", header, _list,
            Text(L("拖动序号或点箭头调整，越靠上越优先。", "拖動序號或點箭頭調整，越靠上越優先。"), 12, muted: true)), 13);
        var hint = cards ? L("普通版和强化版共用顺序。未命中时按所选牌表判断。", "普通版和強化版共用順序。未命中時按所選牌表判斷。")
                         : L("按顺序取当天可选的行动。没有命中时按日程策略选择。", "按順序取當天可選的行動。沒有符合時按日程策略選擇。");
        var cancel = RoadView.Button(L("取消", "取消"), () => Close(false));
        cancel.Name = "StrategyCancel";
        var save = RoadView.Button(L("保存顺序", "儲存順序"), () => Close(true), true);
        save.Name = "StrategySave";
        var layout = RoadView.Rows("*,Auto", Columns("*,350", left, right),
            Columns("*,Auto", Text(hint, 13), Row(cancel, save)));
        layout.Margin = new Thickness(18, 10, 18, 15);
        Content = layout;
        KeyDown += (_, e) =>
        {
            if (e.Key == Key.Escape) Close(false);
            if (cards && e.Key == Key.F && e.KeyModifiers == KeyModifiers.Control) { _search.Focus(); _search.SelectAll(); }
        };
        Closed += (_, _) => _art.Dispose();
        Refresh(true);
    }

    private void Refresh(bool reset = false)
    {
        if (reset) { _limit = 18; _catalog.Offset = default; }
        _choices.Children.Clear();
        _selected.Children.Clear();
        _count.Text = L($"优先顺序  ·  {_order.Count}", $"優先順序  ·  {_order.Count}");
        _more.IsVisible = false;
        if (_library == null)
        {
            foreach (var a in Activities)
                AddChoice(a.Name, L(a.Name, a.Traditional), L(a.Help, a.Hint), null);
            _summary.Text = L("点击左侧行动加入或移除。", "點選左側行動加入或移除。");
        }
        else
        {
            string query = SearchKey(_search.Text ?? "").TrimEnd('+');
            var matches = _library.For("inherited")
                .Where(c => _plan == 0 || c.Plan == _plan % 4)
                .Where(c => query.Length == 0 || SearchKey($"{c.Title} {Plan(c.Plan)} {c.Rarity} " +
                    string.Join(' ', c.Forms.Select(f => f.Description))).Contains(query)).ToList();
            foreach (var item in matches.Take(_limit))
                AddChoice(item.Title, item.Title, Plan(item.Plan) + "  ·  " + item.Rarity, item);
            _more.IsVisible = matches.Count > _limit;
            _summary.Text = L($"已显示 {Math.Min(_limit, matches.Count)} / {matches.Count} 张",
                $"已顯示 {Math.Min(_limit, matches.Count)} / {matches.Count} 張");
            if (matches.Count == 0) _choices.Children.Add(Text(L("未找到卡牌，试试其他关键词。", "未找到卡牌，試試其他關鍵字。"), 14));
        }
        if (_order.Count == 0)
        {
            var empty = Text(_library == null ? L("从左侧添加行动，留空按日程策略选择。", "從左側加入行動，留空按日程策略選擇。")
                : L("从左侧选牌，留空按牌表判断。", "從左側選牌，留空按牌表判斷。"), 14, muted: true);
            empty.Margin = new Thickness(6, 24);
            _selected.Children.Add(empty);
        }
        for (int i = 0; i < _order.Count; i++) AddRow(i);
    }

    private void AddChoice(string id, string title, string detail, MemoryChoice? item)
    {
        int rank = _order.IndexOf(id);
        var lines = new StackPanel { Spacing = 4, VerticalAlignment = VerticalAlignment.Center };
        var heading = Text(title, 14, true);
        heading.MaxLines = 2;
        heading.TextTrimming = TextTrimming.CharacterEllipsis;
        lines.Children.Add(heading);
        lines.Children.Add(Text(detail, 12, muted: true));
        var mark = Text(rank < 0 ? "+" : $"#{rank + 1}", 15, true);
        var body = item == null ? Columns("*,Auto", lines, mark)
            : Columns("54,*,Auto", Picture(_art, item, item.Forms[0], _role, 54), lines, mark);
        var button = Tile(body, title, () =>
        {
            if (rank >= 0) _order.RemoveAt(rank);
            else _order.Add(id);
            Refresh();
            if (rank < 0) _list.ScrollToEnd();
        }, rank >= 0);
        button.Name = "StrategyChoice";
        button.Tag = id;
        button.Margin = new Thickness(3);
        button.MinHeight = item == null ? 78 : 86;
        if (item != null)
            ToolTip.SetTip(button, Text(item.Title + "\n" + item.Forms[0].Description, 14));
        _choices.Children.Add(button);
    }

    private void Move(int from, int to)
    {
        if (from == to || to < 0 || to >= _order.Count) return;
        var value = _order[from];
        _order.RemoveAt(from);
        _order.Insert(to, value);
        Refresh();
        _selected.Children[to].BringIntoView();
    }

    private void AddRow(int index)
    {
        var id = _order[index];
        var grip = Text($"{index + 1:00}", 14, true);
        grip.Name = "StrategyGrip";
        grip.Tag = id;
        grip.Cursor = new Cursor(StandardCursorType.SizeAll);
        grip.Padding = new Thickness(2, 9);
        var up = Small("↑", L("上移", "上移"), () => Move(index, index - 1));
        var down = Small("↓", L("下移", "下移"), () => Move(index, index + 1));
        var remove = Small("×", L("移除", "移除"), () => { _order.RemoveAt(index); Refresh(); });
        up.Name = "StrategyUp";
        down.Name = "StrategyDown";
        remove.Name = "StrategyRemove";
        up.Tag = down.Tag = remove.Tag = id;
        up.IsEnabled = index > 0;
        down.IsEnabled = index + 1 < _order.Count;
        var actions = Row(up, down, remove);
        actions.Spacing = 3;
        var name = Text(Label(id), 13, true);
        var item = _library?.Find("inherited", id);
        Control label = item == null ? name : Columns("36,*", Picture(_art, item, item.Forms[0], _role, 36), name);
        var row = Panel(Columns("23,*,Auto", grip, label, actions), 7);
        row.Tag = id;
        row.Name = "StrategySelected";
        _selected.Children.Add(row);
        int Destination(PointerEventArgs args)
        {
            double y = args.GetPosition(_selected).Y;
            int i = 0;
            while (i + 1 < _selected.Children.Count && y >= _selected.Children[i].Bounds.Bottom) i++;
            return i;
        }
        void Reset()
        {
            foreach (var child in _selected.Children) child.Opacity = 1;
        }
        grip.PointerPressed += (_, e) =>
        {
            if (!e.GetCurrentPoint(grip).Properties.IsLeftButtonPressed) return;
            e.Pointer.Capture(grip);
            e.Handled = true;
        };
        grip.PointerMoved += (_, e) =>
        {
            if (e.Pointer.Captured != grip) return;
            Reset();
            _selected.Children[Destination(e)].Opacity = .55;
        };
        grip.PointerCaptureLost += (_, _) => Reset();
        grip.PointerReleased += (_, e) =>
        {
            if (e.Pointer.Captured != grip) return;
            int target = Destination(e);
            e.Pointer.Capture(null);
            Move(index, target);
            e.Handled = true;
        };
    }
}
