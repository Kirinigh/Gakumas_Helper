using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper.ValueType;
using Newtonsoft.Json.Linq;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;

namespace MFAAvalonia.Helper;

/// <summary>One view of the existing Produce sub-options, with a text fallback for older saved goals.</summary>
internal sealed class MemoryControls : StackPanel
{
    private static readonly Dictionary<string, string> Inputs = new()
    {
        ["inherited"] = "回忆继承卡", ["ordinary"] = "回忆普通词条",
        ["hif"] = "回忆专用能力", ["stage"] = "回忆舞台卡组",
        ["pitems"] = "回忆舞台道具",
        ["attempts"] = "回忆再生成额度", ["tickets"] = "回忆再生成额度"
    };
    private const string ArenaOption = "竞技场练卡设置";
    private static readonly Dictionary<string, string> ArenaDefaults = new()
    {
        ["arena"] = "off", ["partner"] = "", ["rank"] = "SSS", ["sub_rank"] = "SSS",
        ["arena_stage"] = "", ["support_items"] = "", ["minimum_items"] = "2", ["minimum_cards"] = "0",
        ["maximum_junk"] = "", ["transition"] = "", ["switch_mode"] = "off", ["retries"] = "0", ["main_vo"] = "",
        ["main_da"] = "", ["main_vi"] = "", ["main_hp"] = "", ["sub_vo"] = "",
        ["sub_da"] = "", ["sub_vi"] = "", ["sub_hp"] = "", ["vo"] = "",
        ["da"] = "", ["vi"] = "", ["hp"] = ""
    };
    private static readonly Dictionary<string, string> Rules = new()
    {
        ["grade"] = "回忆强化匹配", ["value"] = "回忆词条数值", ["quantity"] = "回忆舞台数量", ["keep"] = "回忆选留"
    };
    internal static bool Supports(string? name) => name is "回忆结算" or "HIF 回忆结算";

    private readonly Option _parent;
    private readonly DragItemViewModel? _source;
    private readonly Action _save;
    private readonly Action<StackPanel> _plain;
    private readonly SkillCardArt _art = new();
    private readonly StackPanel _cards = new() { Spacing = 5 };
    private readonly TextBlock _hint = Text("", 12);
    private bool _attached, _manual;
    private string _role = "";
    private string _primary = "";
    private MemoryLibrary? _library;
    private bool Hif => _parent.Name == "HIF 回忆结算";

    internal MemoryControls(Option parent, DragItemViewModel? source, Action save, Action<StackPanel> plain)
    {
        _parent = parent;
        _source = source;
        _save = save;
        _plain = plain;
        Name = "ProduceMemoryControls";
        Spacing = 10;
        Margin = new Thickness(3, 6, 3, 4);
        AttachedToVisualTree += (_, _) =>
        {
            _attached = true;
            Refresh();
        };
        DetachedFromVisualTree += (_, _) =>
        {
            _attached = false;
            _art.Dispose();
        };
        PointerEntered += (_, _) =>
        {
            if (!_manual && _library != null && (_role != Role() || _primary != Role(true))) RenderCards();
        };
    }

    private Option Sub(string name) => _parent.SubOptions!.First(s => s.Name == name);

    private Dictionary<string, string> Read() => ReadFields(_parent);

    internal static Dictionary<string, string> ReadFields(Option parent)
    {
        bool hif = parent.Name == "HIF 回忆结算";
        Option Sub(string name) => parent.SubOptions!.First(s => s.Name == name);
        var fields = new Dictionary<string, string> { ["mode"] = parent.Index == 2 ? "any" : "all" };
        foreach (var (key, name) in Inputs)
            if (key != "hif" || hif)
                fields[key] = Sub(name).Data?.GetValueOrDefault("memory_" + key) ?? (key is "attempts" or "tickets" ? "0" : "");
        foreach (var (key, name) in Rules)
            fields[key] = key == "keep" ? (Sub(name).Index == 1 ? "best" : "manual")
                : (Sub(name).Index == 1 ? "minimum" : "exact");
        if (hif)
            foreach (var (key, fallback) in ArenaDefaults)
                fields[key] = Sub(ArenaOption).Data?.GetValueOrDefault("memory_" + key) ?? fallback;
        return fields;
    }

    private void SetInput(string key, string value) =>
        (Sub(Inputs[key]).Data ??= new())["memory_" + key] = value;

    // Only the chosen branch of the Produce task can supply character-specific art.
    private string Role(bool card = false) => ActiveRole(_library, _source, card);

    internal static string ActiveRole(MemoryLibrary? library, DragItemViewModel? source, bool card = false)
    {
        if (library == null || source?.InterfaceItem?.Option is not { } roots ||
            MaaProcessor.Interface?.Option is not { } definitions) return "";
        var ids = new HashSet<string>();
        void Visit(Option option)
        {
            if (option.Name == null || !definitions.TryGetValue(option.Name, out var def)
                || def.Cases?.ElementAtOrDefault(option.Index ?? 0) is not { } selected) return;
            var param = selected.PipelineOverride?.GetValueOrDefault("ProduceChooseIdol")?["custom_recognition_param"];
            if (param is Newtonsoft.Json.Linq.JObject value && value.Value<string>("idol_name") is { } idol)
                ids.Add(card ? library.Idol(idol, value.Value<string>("song_name") ?? "") : library.Role(idol));
            if (selected.Option != null && option.SubOptions != null)
                foreach (var child in option.SubOptions.Where(o => selected.Option.Contains(o.Name!))) Visit(child);
        }
        foreach (var root in roots) Visit(root);
        return ids.Count == 1 ? ids.Single() : "";
    }

    private void Refresh()
    {
        if (_hint.Parent is StackPanel old) old.Children.Remove(_hint);
        Children.Clear();
        _cards.Children.Clear();
        var switchView = Small(_manual ? L("返回图选", "返回圖選") : L("文字填写", "文字填寫"),
            L("切换目标编辑方式", "切換目標編輯方式"), () => { _manual = !_manual; Refresh(); });
        switchView.Name = "MemoryTextMode";
        if (_manual)
        {
            Children.Add(Columns("*,Auto", Text(L("按游戏原文填写", "依遊戲原文填寫"), 14, true), switchView));
            if (Training(Read()))
                Children.Add(Text(L("正在练卡。舞台卡组使用图选里的练卡目标，下面的普通舞台目标会保留。", "正在練卡。舞台牌組使用圖選中的練卡目標，以下的一般舞台目標會保留。"), 12));
            _plain(this);
            return;
        }

        var edit = RoadView.Button(L("选择目标", "選擇目標"), () => Open("inherited"), true);
        edit.Name = "MemoryEdit";
        Children.Add(Columns("Auto,*,Auto", edit, new Border(), switchView));
        Children.Add(_cards);
        var fields = Read();
        if (Training(fields) && fields["arena"] == "sub")
            edit.Content = L("编辑练卡目标", "編輯練卡目標");
        var limits = new StackPanel { Spacing = 5 };
        limits.Children.Add(Limit("attempts", L("每局最多重抽", "每局最多重抽"), "次"));
        limits.Children.Add(Limit("tickets", L("每局最多用券", "每局最多用券"), L("张", "張")));
        var keep = Select("MemoryKeep", [L("人工选留", "手動選留"), L("命中数最多", "符合項目最多")],
            fields["keep"] == "best" ? 1 : 0, n => { Sub(Rules["keep"]).Index = n; UpdateHint(); _save(); });
        limits.Children.Add(Columns("*,155", Text(L("重抽后保留", "重抽後保留"), 13), keep));
        limits.Children.Add(_hint);
        Children.Add(Panel(limits, 11));
        UpdateHint();
        RenderCards();
        if (_library == null && (Training(fields) || fields.Any(p => Inputs.ContainsKey(p.Key) &&
                p.Key is not ("attempts" or "tickets") && !string.IsNullOrWhiteSpace(p.Value)))) _ = LoadPreview();
    }

    private Control Limit(string field, string title, string unit)
    {
        var number = Short(Read()[field], 15, true);
        number.HorizontalAlignment = HorizontalAlignment.Center;
        number.Width = 32;
        var minus = Small("−", L("减少", "減少") + title, () => Change(-1));
        var plus = Small("+", L("增加", "增加") + title, () => Change(1));
        minus.Name = "MemoryLess_" + field;
        plus.Name = "MemoryMore_" + field;
        void Change(int by)
        {
            if (!int.TryParse(number.Text, out int n) || n is < 0 or > 99)
            {
                _manual = true;
                Refresh();
                return;
            }
            number.Text = Math.Clamp(n + by, 0, 99).ToString();
            SetInput(field, number.Text);
            UpdateHint();
            _save();
        }
        var row = Row(minus, number, plus, Text(unit, 13));
        row.HorizontalAlignment = HorizontalAlignment.Right;
        return Columns("*,Auto", Text(title, 13), row);
    }

    private void UpdateHint()
    {
        var fields = Read();
        bool active = fields["attempts"] != "0" && fields["tickets"] != "0";
        bool hasGoals = Training(fields) || Groups().Any(g => !string.IsNullOrWhiteSpace(fields[g]));
        _hint.Text = !hasGoals ? L("未选择目标，沿用原结算。", "未選擇目標，沿用原結算。")
            : !active ? L("只检查，不用券。两项上限都大于 0 才能重抽。", "只檢查，不用券。兩項上限都大於 0 才能重抽。")
            : L("未命中时仅用已有券。", "未符合時僅用現有券。") +
                (fields["keep"] == "best" ? L("同分优先保留原结果。", "同分優先保留原結果。")
                    : L("重抽后等你在游戏中选留。", "重抽後等你在遊戲中選留。"));
        _hint.FontWeight = active && hasGoals ? FontWeight.SemiBold : FontWeight.Normal;
        _hint.Opacity = active && hasGoals ? 1 : .76;
    }

    private string[] Groups() => Hif ? ["inherited", "ordinary", "hif", "stage", "pitems"]
        : ["inherited", "ordinary", "stage", "pitems"];

    private bool Training(Dictionary<string, string> fields) => Hif && fields["arena"] != "off";

    private Control SummaryIcon(MemoryGoal goal, bool minimum, int size = 36)
    {
        var choice = _library?.Find(goal.Group, goal.Name);
        var form = choice?.Forms.FirstOrDefault(f => goal.Either ? f.Grade == 1 :
            f.Name == MemoryLibrary.Normalize(goal.Name)) ?? choice?.Forms[0];
        var role = _library?.Idols.FirstOrDefault(i => i.Id == form?.Owner)?.Role ?? _role;
        var icon = TargetIcon(_art, choice, form, role, goal, size, minimum: minimum);
        icon.Margin = new Thickness(2);
        icon.Name = "MemorySummaryIcon";
        icon.Tag = goal.Value;
        var details = goal.Group == "hif" && choice != null ? $"{choice.Title}\n{MemoryView.Hif(choice)}\n{goal.Name}"
            : CardDetails(choice, form, goal.Name, goal);
        if (goal.Group == "stage") details += "\n" + (minimum ? "≥ " : "× ") + goal.Quantity;
        CardPreview.Details(icon, details);
        return icon;
    }

    private Control SummaryIcons(IEnumerable<MemoryGoal> goals, bool minimum = false)
    {
        var icons = new WrapPanel();
        foreach (var goal in goals) icons.Children.Add(SummaryIcon(goal, minimum));
        return icons;
    }

    private Control ArenaSummary(Dictionary<string, string> fields)
    {
        var on = Training(fields);
        var body = new StackPanel { Spacing = 5 };
        var count = MemoryGoal.Parse("arena_stage", fields["arena_stage"]).ToArray();
        var title = Columns("*,Auto", Short(L("竞技场练卡", "競技場練卡"), 14, true),
            Short(MemoryPicker.ModeLabel(fields["arena"]) + "  ›", 13, on, !on));
        body.Children.Add(title);
        if (on)
        {
            if (_library != null)
            {
                var deck = new MemoryDeck(_library, fields, _primary);
                if (fields["arena"] != "sub")
                {
                    var selected = MemoryGoal.Parse("support_items", fields["support_items"]).ToArray();
                    if (selected.Length > 0)
                        body.Children.Add(Columns("Auto,*",
                            Text(L("选拔", "選拔") + " ≥" + fields["minimum_items"], 12, true), SummaryIcons(selected)));
                }
                if (count.Length > 0 && deck.LayoutFor(count, editing: false) is { } plan)
                {
                    foreach (var (side, goals) in deck.Rows(plan.Main, plan.Sub))
                    {
                        var cells = deck.OrderedSlots(goals).Select(goal =>
                        {
                            if (goal != null) return SummaryIcon(goal, false, 34);
                            var empty = Text("—", 12, muted: true);
                            empty.Width = 38;
                            empty.TextAlignment = TextAlignment.Center;
                            empty.HorizontalAlignment = HorizontalAlignment.Center;
                            return (Control)empty;
                        }).ToArray();
                        body.Children.Add(CardPreview.Strip(side + L("回忆", "回憶"), cells));
                    }
                }
                else if (count.Length > 0)
                    body.Children.Add(Columns("Auto,*", Text(L("待核对", "待核對"), 12), SummaryIcons(count)));
            }
            var partner = _library?.Idols.FirstOrDefault(i => i.Id == fields["partner"]);
            if (partner != null && fields["arena"] is "pair" or "reverse")
                body.Children.Add(Short(L("副回忆  ", "副回憶  ") + partner.Label, 13));
            var retry = fields["retries"];
            body.Children.Add(Text(L($"共 {count.Length} 张目标卡  ·  选拔最多重打 {retry} 次",
                $"共 {count.Length} 張目標卡  ·  選拔最多重打 {retry} 次"), 12, muted: true));
            if (fields["switch_mode"] == "auto")
                body.Children.Add(Text(L("Switch 自动规划  ·  按 PLv 解锁，结束后恢复", "Switch 自動規劃  ·  依 PLv 解鎖，結束後恢復"), 12, true));
            body.Children.Add(Text(L("请关闭 HIF 辅助模式。", "請關閉 HIF 輔助模式。"), 12, muted: true));
        }
        else body.Children.Add(Text(L("配置主副回忆、定制和选拔门槛", "設定主副回憶、定制和選拔門檻"), 12, muted: true));
        var button = Tile(body, L("竞技场练卡设置", "競技場練卡設定"), () => Open("arena_stage"), on);
        button.Name = "ArenaEdit";
        return button;
    }

    private async Task LoadPreview()
    {
        try
        {
            _library = await MemoryLibrary.Load();
            if (_attached && !_manual) RenderCards();
        }
        catch (Exception error) { ShowError(error); }
    }

    private void ShowError(Exception error)
    {
        LoggerHelper.Warning(error.Message);
        if (!_attached || _manual) return;
        RenderCards();
        _cards.Children.Insert(0, Text(L("暂时无法读取图库，可切换到文字填写。", "暫時無法讀取圖庫，可切換到文字填寫。"), 13));
    }

    private void RenderCards()
    {
        _role = Role();
        _primary = Role(true);
        _cards.Children.Clear();
        var fields = Read();
        if (Hif) _cards.Children.Add(ArenaSummary(fields));
        foreach (var group in Groups())
        {
            if (Training(fields) && (group == "stage" || fields["arena"] == "sub")) continue;
            var goals = MemoryGoal.Parse(group, fields[group]).ToList();
            var content = new StackPanel { Spacing = 3 };
            if (goals.Count == 0) content.Children.Add(Text(L("添加", "新增") + "  +", 13, muted: true));
            else if (group != "ordinary")
                content.Children.Add(SummaryIcons(goals, fields["quantity"] == "minimum"));
            else
            {
                foreach (var goal in goals.Take(3))
                {
                    var choice = _library?.Find(group, goal.Name);
                    var (title, detail) = choice != null ? Ordinary(choice) : (goal.Name, "");
                    var lines = new StackPanel { Spacing = 1, Children = { Short(title, 13, true) } };
                    if (detail.Length > 0) lines.Children.Add(Short(detail, 11, muted: true));
                    var item = Columns("34,*", Picture(_art, choice, choice?.Forms[0], _role, 34), lines);
                    ToolTip.SetTip(item, goal.Value);
                    content.Children.Add(item);
                }
                if (goals.Count > 3) content.Children.Add(Text($"+ {goals.Count - 3} " + L("项", "項"), 12, muted: true));
            }
            var titleBlock = new StackPanel { Spacing = 2, VerticalAlignment = VerticalAlignment.Center };
            titleBlock.Children.Add(Text(Group(group), 13, true));
            var comparison = group is "inherited" or "stage" ? fields["grade"] : fields["value"];
            if (goals.Count > 0 && group != "pitems")
                titleBlock.Children.Add(Text(comparison == "minimum" ? "至少" : L("精确", "精確"), 11, muted: true));
            var row = Tile(Columns("60,*", titleBlock, content), Group(group), () => Open(group));
            row.Name = "MemorySummary_" + group;
            _cards.Children.Add(row);
        }
    }

    internal static void ApplyTargets(Option parent, Dictionary<string, string> fields)
    {
        bool hif = parent.Name == "HIF 回忆结算";
        Option Sub(string name) => parent.SubOptions!.First(s => s.Name == name);
        foreach (var (key, name) in Inputs)
            if (key is not ("attempts" or "tickets") && (hif || key != "hif"))
                (Sub(name).Data ??= new())["memory_" + key] = fields[key];
        if (hif)
            foreach (var key in ArenaDefaults.Keys)
                (Sub(ArenaOption).Data ??= new())["memory_" + key] = fields[key];
        foreach (var key in new[] { "grade", "value", "quantity" })
            Sub(Rules[key]).Index = fields[key] == "minimum" ? 1 : 0;
    }

    private async void Open(string group)
    {
        if (TopLevel.GetTopLevel(this) is not Window owner || !IsEffectivelyEnabled || !IsHitTestVisible) return;
        IsHitTestVisible = false;
        try
        {
            _hint.Text = L("正在读取本机卡片和词条…", "正在讀取本機卡片和詞條…");
            _library = await MemoryLibrary.Load();
            if (!_attached || !IsEnabled || !Instances.RootViewModel.Idle) return;
            var fields = Read();
            if (Training(fields) && fields["arena"] == "sub") group = "arena_stage";
            var editor = new MemoryPicker(_library, fields, Role(), group, Role(true));
            if (await editor.ShowDialog<bool>(owner) && _attached && IsEnabled && Instances.RootViewModel.Idle)
            {
                ApplyTargets(_parent, editor.Fields);
                _save();
            }
            if (_attached) RenderCards();
        }
        catch (Exception error) { ShowError(error); }
        finally { IsHitTestVisible = true; UpdateHint(); }
    }
}
