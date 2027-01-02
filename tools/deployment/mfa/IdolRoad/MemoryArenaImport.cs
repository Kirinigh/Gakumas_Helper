using System;
using System.Collections.Generic;
using System.Linq;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Input;
using Avalonia.Layout;
using Newtonsoft.Json.Linq;
using SukiUI.Controls;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal sealed partial class MemoryPicker
{
    private Control ImportPreview(JObject plan, MemoryGoal[] cards, JObject result)
    {
        var review = new StackPanel { Spacing = 13 };
        var first = cards.FirstOrDefault(g => Form(g)?.Origin == "idol");
        var actor = first == null ? Primary : _library.Idols.FirstOrDefault(i => i.Id == Form(first)?.Owner);
        if (actor != null)
        {
            var title = Short(actor.Label, 16, true);
            CardPreview.Details(title, $"{actor.Name} · {actor.Song}");
            var planType = Text(Plan(actor.Plan), 14, true);
            if (first != null)
            {
                var face = Form(first);
                var art = Picture(_art, _library.Find(first.Group, first.Name), face, actor.Role, 44, first.Name);
                CardPreview.Details(art, first.Name);
                review.Children.Add(Columns("Auto,*,Auto", art, title, planType));
            }
            else review.Children.Add(Columns("*,Auto", title, planType));
        }
        var stats = new List<Control>
        {
            Stat(L("目标卡", "目標卡"), cards.Length.ToString()),
            Stat("定制卡", result["custom_cards"]!.ToString()),
            Stat(L("定制次数", "定制次數"), result["steps"]!.ToString())
        };
        var sides = (Mode == "reverse" ? new[] { "sub", "main" } : new[] { "main", "sub" })
            .Where(k => plan[k] is JObject).ToArray();
        foreach (var side in sides)
        {
            var face = (JObject)plan[side]!;
            var label = side == "main" ? "主" : "副";
            stats.Add(Stat($"{label} · {face["rank"]} 成本", face.Value<int?>("cost")?.ToString() ?? "—"));
        }
        review.Children.Add(CardPreview.Equal(stats.ToArray()));
        foreach (var side in sides)
        {
            var goals = MemoryGoal.Parse("arena_stage", (string?)plan[side]!["cards"] ?? "").ToArray();
            var cells = _deck.OrderedSlots(goals).Select((goal, index) =>
            {
                if (goal == null)
                {
                    var placeholder = Text("—", 15, muted: true);
                    placeholder.HorizontalAlignment = HorizontalAlignment.Center;
                    string title = index == 0 ? "固有" : index == 1 ? "支援" : L("空位", "空位");
                    return CardPreview.Cell(new Grid { Height = CardPreview.ImportSize, Children = { placeholder } },
                        title, title);
                }
                var card = _library.Find(goal.Group, goal.Name);
                var form = Form(goal);
                var role = _library.Idols.FirstOrDefault(i => i.Id == form?.Owner)?.Role ?? actor?.Role ?? _role;
                var icon = TargetIcon(_art, card, form, role, goal, CardPreview.ImportSize);
                icon.Name = "ImportSkill";
                icon.Tag = goal.Value;
                return CardPreview.Cell(icon, goal.Name, CardDetails(card, form, goal.Name, goal));
            }).ToArray();
            review.Children.Add(CardPreview.Strip((side == "main" ? "主" : "副") + L("回忆", "回憶"), cells));
        }
        return review;
    }

    private async void OpenLink()
    {
        if (_saving) return;
        using var dialog = new SukiWindow
        {
            Title = L("导入目标卡组", "匯入目標牌組"), Width = 822, Height = 505,
            MinWidth = 650, MinHeight = 455, WindowStartupLocation = WindowStartupLocation.CenterOwner
        };
        var input = new TextBox
        {
            Name = "ImportAddress", Watermark = L("粘贴 GKTools 模拟器链接", "貼上 GKTools 模擬器連結"),
            MinWidth = 90, VerticalContentAlignment = VerticalAlignment.Center
        };
        var status = Text("", 13, true);
        status.Name = "ImportStatus";
        var preview = new ScrollViewer { HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled };
        var cancel = RoadView.Button(L("取消", "取消"), () => dialog.Close(false));
        cancel.Name = "ImportCancel";
        var apply = RoadView.Button(L("替换卡组草稿", "取代牌組草稿"), () => dialog.Close(true), true);
        apply.Name = "ImportApply";
        apply.IsEnabled = false;
        MemoryGoal[]? draft = null;
        Button parse = null!;
        parse = RoadView.Button(L("预览", "預覽"), ReadLink, true);
        parse.Name = "ImportPreview";
        parse.IsEnabled = false;
        input.TextChanged += (_, _) =>
        {
            draft = null;
            apply.IsEnabled = false;
            parse.IsEnabled = input.IsEnabled && !string.IsNullOrWhiteSpace(input.Text);
            status.Text = "";
            preview.Content = null;
        };

        async void ReadLink()
        {
            if (!parse.IsEnabled) return;
            parse.IsEnabled = input.IsEnabled = apply.IsEnabled = false;
            var address = input.Text ?? "";
            draft = null;
            preview.Content = null;
            status.Text = L("解析中…", "解析中…");
            try
            {
                var result = await MemoryLibrary.ImportDeck(address, Fields, _primary);
                if (!dialog.IsVisible || address != input.Text) return;
                var cards = MemoryGoal.Parse("arena_stage", result.Value<string>("arena_stage") ?? "").ToArray();
                if (cards.Length == 0 || cards.Length != result.Value<int>("count") || cards.Any(g => Form(g) == null))
                    throw new InvalidOperationException(L("卡组不完整，未导入。", "牌組不完整，未匯入。"));
                var plan = (JObject)result["recommend"]!;
                preview.Content = ImportPreview(plan, cards, result);
                preview.Offset = default;
                if (result.Value<string>("blocked") is { Length: > 0 } reason)
                {
                    status.Text = reason;
                    return;
                }
                draft = cards;
                status.Text = L("替换草稿后，保存目标才会生效。", "取代草稿後，儲存目標才會生效。");
                apply.IsEnabled = true;
            }
            catch (Exception error)
            {
                if (dialog.IsVisible) status.Text = error.Message;
            }
            finally
            {
                if (dialog.IsVisible)
                {
                    input.IsEnabled = true;
                    parse.IsEnabled = !string.IsNullOrWhiteSpace(input.Text);
                }
            }
        }

        var hint = Text(L("只导入技能卡和定制。主副合并后重新分配。", "僅匯入技能卡和定制。主副合併後重新分配。"), 13, muted: true);
        var layout = RoadView.Rows("Auto,Auto,*,Auto", Columns("*,Auto", input, parse), hint, preview,
            Columns("*,Auto", status, Row(cancel, apply)));
        layout.Margin = new Thickness(18, 12, 18, 16);
        dialog.Content = layout;
        dialog.Opened += (_, _) => input.Focus();
        dialog.KeyDown += (_, e) =>
        {
            if (e.Key == Key.Escape) dialog.Close(false);
            else if (e.Key == Key.Enter && input.IsFocused) ReadLink();
        };
        if (!await dialog.ShowDialog<bool>(this) || draft == null) return;
        _goals.RemoveAll(g => g.Group == "arena_stage");
        _goals.AddRange(draft);
        _focus = draft.FirstOrDefault(g => g.Levels != "000") ?? draft[0];
        Switch("arena_stage");
        _status.Text = L("卡组已载入草稿，保存后生效。", "牌組已載入草稿，儲存後生效。");
    }
}
