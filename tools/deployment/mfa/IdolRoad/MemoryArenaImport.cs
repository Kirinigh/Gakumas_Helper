using System;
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
    private Control ImportSide(string side, JObject plan)
    {
        var stack = new StackPanel { Spacing = 7 };
        var goals = MemoryGoal.Parse("arena_stage", plan.Value<string>("cards") ?? "")
            .OrderBy(g => Form(g)?.Origin switch { "idol" => 0, "support" => 1, _ => 2 }).ToArray();
        stack.Children.Add(Columns("*,Auto", Text(side + L("回忆", "回憶") + $"  ·  {goals.Length}", 15, true),
            Short($"{plan["rank"]}   ·   {L("成本", "成本")} {plan["cost"]}", 13, muted: true)));
        foreach (var goal in goals)
        {
            var card = _library.Find(goal.Group, goal.Name);
            var form = Form(goal);
            var role = _library.Idols.FirstOrDefault(i => i.Id == form?.Owner)?.Role ?? _role;
            var rows = new StackPanel { Spacing = 2, VerticalAlignment = VerticalAlignment.Center };
            var title = goal.Name;
            if (form?.Origin == "idol") title = "固有  ·  " + title;
            if (form?.Origin == "support") title = "支援  ·  " + title;
            var line = Short(title, 13, true);
            line.Name = "ImportSkill";
            line.Tag = goal.Value;
            rows.Children.Add(line);
            var effects = SlotSummary(goal, form).Split('\n').Skip(1).ToArray();
            if (effects.Length > 0) rows.Children.Add(Text(string.Join("  ·  ", effects), 12, muted: true));
            var entry = Columns("44,*", Picture(_art, card, form, role, 40), rows);
            ToolTip.SetTip(entry, SlotSummary(goal, form) + "\n" + form?.Description);
            stack.Children.Add(entry);
        }
        return Panel(stack, 12);
    }

    private async void OpenLink()
    {
        if (_saving) return;
        var dialog = new SukiWindow
        {
            Title = L("导入 GKTools 卡组", "匯入 GKTools 牌組"), Width = 805, Height = 618,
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
                var sides = new[] { "main", "sub" }.Where(k => plan[k] is JObject)
                    .Select(k => ImportSide(k == "main" ? "主" : "副", (JObject)plan[k]!)).ToArray();
                preview.Content = sides.Length == 1 ? sides[0] : Columns("*,*", sides);
                if (result.Value<string>("blocked") is { Length: > 0 } reason)
                {
                    status.Text = reason;
                    return;
                }
                draft = cards;
                status.Text = $"{cards.Length} {L("张", "張")}  ·  {result["custom_cards"]} {L("张定制", "張定制")}  ·  {result["steps"]} 次";
                apply.IsEnabled = true;
            }
            catch (Exception error)
            {
                if (dialog.IsVisible) status.Text = error.Message;
            }
            finally
            {
                input.IsEnabled = true;
                parse.IsEnabled = !string.IsNullOrWhiteSpace(input.Text);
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
