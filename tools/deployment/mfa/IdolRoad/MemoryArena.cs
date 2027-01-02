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

// The arena draft and the ordinary single-memory deck have independent values.
// The existing picker owns searching, artwork, keyboard access and atomic save.
internal sealed partial class MemoryPicker
{
    private readonly bool _arena;
    private readonly string _primary;
    private readonly StackPanel _setup = new() { Spacing = 6 };
    private readonly Grid _catalog;
    private readonly ScrollViewer _requirements = new() { IsVisible = false,
        HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled };
    private int _origin;
    private string _slotSide = "";
    private static readonly string[] Modes = ["off", "main", "sub", "pair", "reverse"];
    private string Mode => Fields.GetValueOrDefault("arena", "off");
    private bool Active => Mode != "off";
    private bool Pair => Mode is "pair" or "reverse";
    private MemoryIdol? Primary => _library.Idols.FirstOrDefault(i => i.Id == _primary);
    private MemoryIdol? Partner => Primary is { } actor ? _library.Idols.FirstOrDefault(i =>
        i.Id == Fields.GetValueOrDefault("partner") && i.Role == actor.Role && i.Plan == actor.Plan) : null;
    private MemoryGoal? _focus;
    private string _warning = "";

    internal static string ModeLabel(string key) => key switch
    {
        "main" => L("只刷主回忆", "只刷主回憶"),
        "sub" => L("只刷副回忆", "只刷副回憶"),
        "pair" => L("先主 → 再副", "先主 → 再副"),
        "reverse" => L("先副 → 再主", "先副 → 再主"),
        _ => L("关闭练卡", "關閉練卡")
    };

    private void SetupArena()
    {
        _setup.Children.Clear();
        var mode = Select("ArenaMode", Modes.Select(ModeLabel).ToArray(), Math.Max(0, Array.IndexOf(Modes, Mode)), n =>
        {
            Fields["arena"] = Modes[n];
            if (Pair && Fields["partner"] == "" && Primary != null) Fields["partner"] = _primary;
            SetupArena();
            Switch(Mode == "sub" && _group is "pitems" or "support_items" ? "arena_stage" : _group);
        });
        var actor = Primary;
        var title = actor == null ? L("沿用「开始培育」的偶像卡", "沿用「開始培育」的偶像卡") : actor.Label;
        var caption = (Mode == "sub" ? "副" : "主") + L("回忆  ·  ", "回憶  ·  ") +
            (actor == null ? L("在培育设置选择", "在培育設定選擇") :
            $"{Plan(actor.Plan)}  ·  {L("初始体力", "初始體力")} {actor.Stamina}");
        var main = new StackPanel { Spacing = 3, VerticalAlignment = VerticalAlignment.Center,
            Children = { Short(caption, 12, muted: true), Short(title, 15, true) } };
        ToolTip.SetTip(main, actor?.Song ?? title);
        Control other;
        if (Pair)
        {
            var cards = _library.Idols.Where(i => actor != null && i.Role == actor.Role && i.Plan == actor.Plan).ToArray();
            var labels = new[] { L("选择同方案偶像卡", "選擇同方案偶像卡") }.Concat(cards.Select(c =>
                $"{c.Aliases.FirstOrDefault() ?? c.Song}  ·  {L("体力", "體力")} {c.Stamina}")).ToArray();
            var song = Select("ArenaPartner", labels, Array.FindIndex(cards, i => i.Id == Fields["partner"]) + 1, n =>
            {
                Fields["partner"] = n == 0 ? "" : cards[n - 1].Id;
                Switch(_group);
            });
            song.IsEnabled = actor != null;
            ToolTip.SetTip(song, actor == null ? L("先在开始培育中选择偶像卡", "先在開始培育中選擇偶像卡")
                : L("同一偶像、同一方案，按登场时间从新到旧排列", "同一偶像、同一方案，依登場時間從新到舊排列"));
            other = Columns("Auto,*", Text(L("副回忆", "副回憶"), 13, true), song);
        }
        else
        {
            other = Text(!Active ? L("使用普通舞台卡组", "使用一般舞台牌組")
                : Mode == "sub" ? L("副面不继承 P 道具", "副面不繼承 P 道具")
                : L("主面可指定继承道具", "主面可指定繼承道具"), 13, muted: true);
        }
        _setup.Children.Add(Panel(Columns("164,*,1.55*", mode, main, other), 10));
    }

    private bool Eligible(MemoryChoice choice, MemoryForm form)
    {
        if (Primary is { } idol && choice.Plan != 0 && choice.Plan != idol.Plan) return false;
        if (IsItem) return choice.Kind == "support" || choice.Kind == "idol" &&
            (_primary.Length == 0 || form.Owner == _primary);
        if (_group == "transition") return form.Origin is "ordinary" or "support";
        if (form.Origin == "other") return false;
        if (_origin > 0 && form.Origin != (_origin switch { 1 => "idol", 2 => "support", _ => "ordinary" })) return false;
        if (form.Origin != "idol") return true;
        if (Pair && _slotSide != "") return form.Owner == (_slotSide == "主" ? Primary?.Id : Partner?.Id);
        return form.Owner == Primary?.Id || Pair && form.Owner == Partner?.Id;
    }

    private string ArtRole(MemoryForm form) =>
        Pair && form.Owner != "" && form.Owner == Partner?.Id ? Partner.Role : _role;

    private int ItemLimit => Rank("主").Items;

    private int ItemCount(string group, string kind) =>
        _goals.Count(g => g.Group == group && _library.Find(group, g.Name)?.Kind == kind);

    private bool AtItemLimit(MemoryChoice option) =>
        IsItem && (_arena || Active) && option.Kind == "support" && ItemCount(_group, "support") >= ItemLimit;

    private Control ItemRules()
    {
        if (_group != "support_items")
            return Text(_arena || Active ? L($"主回忆 · 固有 1 件，支援最多 {ItemLimit} 件", $"主回憶 · 固有 1 件，支援最多 {ItemLimit} 件")
                : L("舞台 P 道具", "舞台 P 道具"), 13, muted: true);
        var copy = Small(L("从主面添加", "從主面新增"), L("添加主面指定的支援道具", "新增主面指定的支援道具"), () =>
        {
            var names = _goals.Where(g => g.Group == "pitems" && _library.Find("pitems", g.Name)?.Kind == "support")
                .Select(g => g.Name).Except(_goals.Where(g => g.Group == "support_items").Select(g => g.Name)).ToArray();
            if (names.Length + ItemCount("support_items", "support") > ItemLimit)
            {
                _status.Text = L($"支援道具最多 {ItemLimit} 件。", $"支援道具最多 {ItemLimit} 件。");
                return;
            }
            foreach (var name in names) _goals.Add(new("support_items", name));
            Redraw();
        });
        copy.Name = "ArenaCopyItems";
        return Columns("*,Auto", Text(L($"选拔支援道具 · 最多 {ItemLimit} 件", $"選拔支援道具 · 最多 {ItemLimit} 件"), 13), copy);
    }

    private string ArenaHint()
    {
        if (!Active) return L("练卡关闭，保留草稿。", "練卡關閉，保留草稿。");
        if (SwitchConflict() is { } conflict) return conflict;
        if (_warning.Length > 0) return _warning;
        if (Primary == null) return L("请在「开始培育」选好偶像卡。", "請在「開始培育」選好偶像卡。");
        if (Pair && Partner == null) return L("请选择同一偶像、同一方案的副回忆卡。", "請選擇同一偶像、同一方案的副回憶卡。");
        if (_group == "switches")
            return L("仅扣除标有「制限」的卡。", "僅扣除標有「制限」的卡。");
        if (Pair)
        {
            var need = (Slots.Length + 1) / 2;
            return need == 0 ? "" : L($"首份至少 {need} 张，第二份补齐。", $"首份至少 {need} 張，第二份補齊。");
        }
        return "";
    }

    private Control Counter(string key, string name, string suffix, bool optional = false)
    {
        var number = Short("", 14, true);
        number.Width = 34;
        number.TextAlignment = TextAlignment.Center;
        void Change(int delta)
        {
            int value = int.TryParse(Fields[key], out int n) ? n : -1;
            if (delta != 0)
            {
                value = Math.Clamp(value + delta, optional ? -1 : 0, key == "minimum_items" ? ItemLimit : 99);
                Fields[key] = value < 0 ? "" : value.ToString();
            }
            number.Text = value < 0 ? L("不限", "不限") : value.ToString();
        }
        Change(0);
        var less = Small("−", L("减少", "減少") + name, () => Change(-1));
        var more = Small("+", L("增加", "增加") + name, () => Change(1));
        less.Name = "ArenaLess_" + key;
        more.Name = "ArenaMore_" + key;
        return Columns("*,Auto", Text(name, 13), Row(less, number, more, Text(suffix, 13)));
    }

    private Control Requirements()
    {
        var area = new StackPanel { Spacing = 9, Margin = new Thickness(2, 0, 8, 6) };
        var stats = new StackPanel { Spacing = 7 };
        var labels = new[] { "Vo", "Da", "Vi", L("最大体力", "最大體力") };
        var axes = new[] { "vo", "da", "vi", "hp" };
        var output = new TextBlock[4];
        var limits = new Dictionary<string, TextBox>();
        void Update()
        {
            if (!Pair) return;
            int Read(string key) => int.TryParse(Fields[key], out int n) ? n : 0;
            for (int i = 0; i < axes.Length; i++)
            {
                var key = axes[i];
                int main = Read("main_" + key), sub = Read("sub_" + key), total = Read(key);
                int raw = main + sub / 5, final = i < 3 ? Math.Min(3360, raw) : raw;
                var suggested = (total * 5 + 5) / 6;
                int a = Math.Max(0, Math.Min(suggested, total - sub / 5));
                int b = Math.Max(0, total - Math.Max(suggested, main)) * 5;
                if (limits.TryGetValue("main_" + key, out var m)) m.Watermark = a > 0 ? L($"约 {a}", $"約 {a}") : "—";
                if (limits.TryGetValue("sub_" + key, out var s)) s.Watermark = b > 0 ? L($"约 {b}", $"約 {b}") : "—";
                output[i].Text = main + sub == 0 ? "—" : final.ToString() + (raw > final ? " ↑" : "");
                ToolTip.SetTip(output[i], $"{main} + ⌊{sub} ÷ 5⌋ = {raw}" +
                    (total > final ? L($"，下限合计还差 {total - final}", $"，下限合計還差 {total - final}") : ""));
            }
        }
        Control Number(string key)
        {
            var box = new TextBox { Name = "ArenaStat_" + key, Text = Fields[key], Watermark = "—",
                MinWidth = 40, MaxLength = 4, FontSize = 14, Padding = new Thickness(7, 5),
                HorizontalAlignment = HorizontalAlignment.Stretch, HorizontalContentAlignment = HorizontalAlignment.Center };
            limits[key] = box;
            box.TextChanged += (_, _) => { Fields[key] = (box.Text ?? "").Trim(); Update(); };
            return box;
        }
        const string spec = "90,*,*,*,*";
        stats.Children.Add(Text(L("最终回忆 · 最低要求", "最終回憶 · 最低要求"), 15, true));
        var heads = new List<Control> { Text(L("留空不限", "留空不限"), 12, muted: true) };
        for (int i = 0; i < 4; i++)
        {
            var label = Text(labels[i], 13, true);
            label.HorizontalAlignment = HorizontalAlignment.Center;
            heads.Add(new Border { Background = Brush.Parse(new[] { "#26FC7596", "#292F9CF6", "#36FEB722", "#2E7BB363" }[i]),
                CornerRadius = new CornerRadius(6), Padding = new Thickness(3, 5), Child = label });
            output[i] = Short("—", 13, true);
            output[i].HorizontalAlignment = HorizontalAlignment.Center;
        }
        stats.Children.Add(Columns(spec, heads.ToArray()));
        void StatsRow(string prefix, string title)
        {
            var cells = new List<Control> { Text(title, 13, true) };
            cells.AddRange(axes.Select(a => Number(prefix + a)));
            stats.Children.Add(Columns(spec, cells.ToArray()));
        }
        if (Mode != "sub") StatsRow("main_", L("主回忆", "主回憶"));
        if (Pair || Mode == "sub") StatsRow("sub_", L("副回忆", "副回憶"));
        if (Pair)
        {
            StatsRow("", L("合计目标", "合計目標"));
            stats.Children.Add(Columns(spec, new Control[] { Text(L("下限折算", "下限折算"), 12, muted: true) }.Concat(output).ToArray()));
            Update();
            stats.Children.Add(Text(L("主面 + 副面 20%（向下取整），单项属性上限 3360。",
                "主面 + 副面 20%（無條件捨去），單項屬性上限 3360。"), 12, muted: true));
        }
        area.Children.Add(Panel(stats, 12));
        var check = new StackPanel { Spacing = 6 };
        check.Children.Add(Text(L("选拔结束 · 通过条件", "選拔結束 · 通過條件"), 15, true));
        if (Mode != "sub")
        {
            int total = _goals.Count(g => g.Group == "support_items");
            check.Children.Add(Counter("minimum_items", L($"目标支援道具至少（已选 {total} 件）", $"目標支援道具至少（已選 {total} 件）"), "件"));
            if (total == 0) check.Children.Add(Text(L("未选道具时忽略。", "未選道具時略過。"), 12, muted: true));
        }
        check.Children.Add(Counter("minimum_cards", L("目标卡至少", "目標卡至少"), L("张", "張")));
        check.Children.Add(Counter("maximum_junk", L("杂卡最多", "雜卡最多"), L("张", "張"), true));
        check.Children.Add(Counter("retries", L("每份最多重打选拔", "每份最多重打選拔"), "次"));
        check.Children.Add(Text(L("基础、固有、麻烦、过渡卡不算杂卡。重打消耗 AP，0 次即关闭。",
            "基礎、固有、麻煩、過渡卡不算雜卡。重打消耗 AP，0 次即關閉。"), 12, muted: true));
        area.Children.Add(Panel(check, 12));
        area.Children.Add(Text(L("自动编成优先目标支援。手动只核对。", "自動編成優先目標支援。手動只核對。"), 13));
        return area;
    }
}
