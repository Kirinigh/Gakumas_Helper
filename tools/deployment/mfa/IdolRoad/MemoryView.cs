using System;
using System.Collections.Generic;
using System.Linq;
using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Markup.Xaml.MarkupExtensions;
using MFAAvalonia.Extensions.MaaFW;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal static class MemoryView
{
    internal static string L(string simplified, string traditional) =>
        LanguageHelper.CurrentLanguage == "zh-Hant" ||
        (MaaProcessor.Interface?.Option?.GetValueOrDefault("回忆结算")?.Label?.Contains('憶') ?? false)
            ? traditional : simplified;

    internal static string Group(string group) => group switch
    {
        "inherited" => L("继承卡", "繼承卡"),
        "ordinary" => L("普通词条", "普通詞條"),
        "hif" => "HIF 能力",
        "pitems" => "P 道具",
        "arena_stage" => L("目标卡组", "目標牌組"),
        "support_items" => L("选拔道具", "選拔道具"),
        "transition" => L("过渡卡", "過渡卡"),
        "switches" => "Switch",
        "requirements" => L("练卡要求", "練卡要求"),
        _ => L("舞台卡组", "舞台牌組")
    };

    internal static string Plan(int plan) => plan switch
    {
        1 => "感性", 2 => "理性", 3 => "非凡", _ => "通用"
    };

    internal static string Header(string kind) => kind switch
    {
        "initial" => L("初始属性", "初始屬性"), "bonus" => L("属性加成", "屬性加成"),
        "exam" => L("试镜", "試鏡"), "lesson" => L("课程", "課程"),
        "extra" => "追加出牌", "draw" => L("出牌并抽卡", "出牌並抽卡"),
        "exclude" => L("移除困意", "移除睏意"),
        "support" => "支援", "idol" => "固有", "scenario" => L("剧本", "劇本"),
        "ActiveSkill" => L("主动", "主動"), "MentalSkill" => "精神", "Trouble" => L("麻烦", "麻煩"),
        _ => "其他"
    };

    internal static string StatName(string code) => code switch
    {
        "Vo" => L("声乐", "聲樂"), "Da" => "舞蹈", "Vi" => L("视觉", "視覺"), "P" => L("P 点", "P 點"), _ => L("试镜", "試鏡")
    };

    internal static string Hif(MemoryChoice choice)
    {
        var effect = choice.Kind switch
        {
            "extra" => L("出牌次数 +1", "出牌次數 +1"),
            "draw" => L("出牌次数 +1 并抽卡", "出牌次數 +1 並抽卡"),
            "exclude" => L("随机移除牌堆或弃牌中的「眠気」", "隨機移除牌堆或棄牌中的「眠気」"),
            _ => ""
        };
        return effect == "" ? choice.Forms[0].Name : $"{effect}  ·  {L("每场最多", "每場最多")} {choice.Count} 次";
    }

    internal static (string Title, string Detail) Ordinary(MemoryChoice choice)
    {
        var text = choice.Title.Split('】').Last();
        string stat = StatName(choice.Stat);
        string amount = text.Split('+').Last();
        if (choice.Kind is "initial" or "bonus")
        {
            string name = choice.Kind == "initial" ? "初始" + stat : stat + "加成";
            return ($"{name}  +{amount}", Header(choice.Kind));
        }
        if (!text.Contains('、')) return (text, "");
        var parts = text.Split('、', 2);
        var when = parts[0].Replace("1次", "第一次").Replace("2次", "第二次")
            .Replace("ボーカル", L("声乐", "聲樂")).Replace("ダンス", "舞蹈")
            .Replace("ビジュアル", L("视觉", "視覺")).Replace("オーディション", L("试镜", "試鏡"))
            .Replace("レッスン", L("课", "課")).Replace("終了時", L("结束时", "結束時"))
            .Replace("開始時", L("开始时", "開始時")).Replace("最終", L("最终", "最終"));
        var effect = parts[1].Replace("の確率で", L(" 概率", " 機率") + " · ")
            .Replace("すべてのスキルカードのパラメータ値増加", L("全体技能卡参数 ", "全體技能卡參數 "))
            .Replace("消費体力減少", L("体力消耗降低 ", "體力消耗降低 ")).Replace("ターン", " 回合")
            .Replace("体力回復", L("回复体力 ", "回復體力 ")).Replace("全力値", "全力值")
            .Replace("温存に変更", L("切换至温存", "切換至溫存")).Replace("やる気", L("干劲", "幹勁"))
            .Replace("元気", L("元气", "元氣")).Replace("好調", L("好调", "好調"));
        return (effect, when + (choice.Plan == 0 ? "" : " · " + Plan(choice.Plan)));
    }

    internal static string SearchKey(string value) =>
        MemoryLibrary.Normalize(value).Replace("軌", "轨").Replace("轉", "转").Replace("調", "调")
            .Replace("樂", "乐").Replace("聲", "声").Replace("視", "视").Replace("覺", "觉")
            .Replace("値", "值").Replace("気", "气").Replace("氣", "气").Replace("動", "动")
            .Replace("集中力", "集中").Replace("溫存", "温存").Replace("即興", "即兴").Replace("形象", "视觉")
            .Replace("幹勁", "干劲").Replace("體力", "体力").Replace("試鏡", "试镜")
            .Replace("回復", "回复").Replace("恢復", "回复").Replace("恢复", "回复")
            .Replace("アイドル", "偶像").Replace("アドリブ", "即兴").Replace("やる气", "干劲")
            .Replace("百分比", "%").Replace("機率", "概率").Replace("几率", "概率").Replace("機會", "概率")
            .Replace("初期", "初始").Replace("ボーカル", "声乐").Replace("ダンス", "舞蹈")
            .Replace("ビジュアル", "视觉").Replace("參數", "参数").Replace("ターン", "回合")
            .Replace("パラメータ", "参数").ToUpperInvariant();

    internal static Control Picture(SkillCardArt art, MemoryChoice? item, MemoryForm? form, string role, int size,
        string? fallback = null)
    {
        if (form?.Asset is { Length: > 0 } asset && (!form.Character || role.Length != 0))
        {
            var image = form.Icon != null ? art.Item(asset, form.Icon)
                : item?.Stat == "P" ? null : art.Get(form.Character ? asset + "-" + role : asset);
            if (image != null)
                return new Image { Source = image, Width = size, Height = size, Stretch = Stretch.Uniform };
        }
        var stat = item?.Stat ?? "";
        var tint = stat switch
        {
            "Vo" => "#36F8648F", "Da" => "#402F9CF6", "Vi" => "#44FFB224", "P" => "#3484C774", _ => "#268095BC"
        };
        var tag = stat.Length > 0 ? stat : item?.Rarity is { Length: > 0 } rarity ? rarity
            : item?.Kind == "exam" ? "考" : "?";
        var label = Text(fallback ?? tag, fallback != null ? 11 : tag.Length > 4 ? 10 : 14, true);
        label.TextAlignment = TextAlignment.Center;
        label.MaxLines = size < 40 ? 2 : 3;
        label.TextTrimming = TextTrimming.CharacterEllipsis;
        label.HorizontalAlignment = HorizontalAlignment.Center;
        return new Border { Width = size, Height = size, CornerRadius = new CornerRadius(8),
            HorizontalAlignment = HorizontalAlignment.Center, Background = Brush.Parse(tint), Child = label };
    }

    internal static string CardDetails(MemoryChoice? card, MemoryForm? form, string name, MemoryGoal? goal = null)
    {
        if (card == null || form == null) return goal?.Value ?? name;
        bool item = card.Stat == "P";
        var lines = new List<string> { goal == null ? name : MemoryPicker.SlotSummary(goal, form) };
        var origin = item ? card.Kind : form.Origin;
        var notes = new[] { card.Rarity, Plan(card.Plan), Header(card.Kind),
            origin is "support" or "idol" && !item ? Header(origin) : "", card.Source };
        lines.Add(string.Join("  ·  ", notes.Where(n => n.Length > 0)));
        if (!item && form.Cost != null)
        {
            string limit = form.Limit > 0 ? $"  ·  定制 ≤{form.Limit}" : "";
            lines.Add($"成本 {form.Cost}{limit}" + (form.Unique ? L("  ·  限 1 张", "  ·  限 1 張") : ""));
        }
        if (goal is { Pin.Length: > 0 }) lines.Add(L($"仅{goal.Pin}回忆", $"僅{goal.Pin}回憶"));
        if (!string.IsNullOrWhiteSpace(form.Description)) lines.Add(form.Description);
        return string.Join("\n", lines);
    }

    internal static Grid TargetIcon(SkillCardArt art, MemoryChoice? choice, MemoryForm? form, string role,
        MemoryGoal goal, int size, bool editor = false, bool minimum = false)
    {
        var picture = Picture(art, choice, form, role, size, goal.Name);
        var times = goal.Levels.Sum(c => c - '0');
        string flag = goal.Group == "stage" ? (minimum ? "≥" : "×") + goal.Quantity : goal.Pin;
        return CardPreview.Marked(picture, form?.Grade == 1 || form?.ItemUpgraded == true, times, goal.Either ? "均可" : null,
            flag, editor ? "ArenaSlotBadge" : null);
    }

    internal static Button Tile(Control content, string label, Action choose, bool selected = false)
    {
        var tile = new Button
        {
            Content = content, HorizontalAlignment = HorizontalAlignment.Stretch,
            HorizontalContentAlignment = content is TextBlock ? HorizontalAlignment.Center : HorizontalAlignment.Stretch,
            VerticalContentAlignment = VerticalAlignment.Center,
            Padding = new Thickness(9, 7), CornerRadius = new CornerRadius(9), BorderThickness = new Thickness(1)
        };
        tile.Bind(Avalonia.Controls.Button.BorderBrushProperty, new DynamicResourceExtension(selected ? "SukiPrimaryColor" : "SukiBorderBrush"));
        if (selected) tile.Background = Brush.Parse("#224E94FF");
        else tile.Bind(Avalonia.Controls.Button.BackgroundProperty, new DynamicResourceExtension("SukiCardBackground"));
        AutomationProperties.SetName(tile, label);
        tile.Click += (_, _) => choose();
        return tile;
    }

    internal static Button Small(string content, string label, Action click)
    {
        var button = RoadView.Button(content, click);
        // The Basic link style uses the same dark blue on both themes.
        button.Classes.Remove("Basic");
        button.Padding = new Thickness(6, 3);
        button.MinWidth = 30;
        button.MinHeight = 28;
        AutomationProperties.SetName(button, label);
        return button;
    }

    internal static ComboBox Select(string name, string[] items, int index, Action<int> change)
    {
        var box = new ComboBox { Name = name, ItemsSource = items, SelectedIndex = index,
            HorizontalAlignment = HorizontalAlignment.Stretch, MinWidth = 80 };
        box.SelectionChanged += (_, _) =>
        {
            if (box.SelectedIndex >= 0 && box.SelectedIndex != index)
            {
                index = box.SelectedIndex;
                change(index);
            }
        };
        return box;
    }

    internal static TextBlock Short(string text, double size = 14, bool bold = false, bool muted = false)
    {
        var block = Text(text, size, bold, muted);
        block.TextWrapping = TextWrapping.NoWrap;
        block.TextTrimming = TextTrimming.CharacterEllipsis;
        return block;
    }
}
