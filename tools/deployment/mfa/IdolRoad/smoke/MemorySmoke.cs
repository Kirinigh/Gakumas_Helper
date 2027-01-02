using System.Reflection;
using System.Runtime.CompilerServices;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Interactivity;
using Avalonia.Media.Imaging;
using Avalonia.VisualTree;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper.Converters;
using MFAAvalonia.Helper.ValueType;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using SukiUI.Controls;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;

internal static partial class Program
{
    // No queue, Start button or device. Use a disposable package as the test host's base directory.
    private static void RunMemory(string client, string language)
    {
        AppBuilder.Configure<TestApplication>().UseSkia()
            .UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false }).SetupWithoutStarting();
        FormationArtTests.Run();
        var defs = Definitions(client, language, produce: true);
        foreach (var pair in defs.Option!) pair.Value.Name = pair.Key;
        var mode = new Option { Name = "HIF 回忆结算", Index = 0 };
        var idol = "花海咲季卡片-zh_CN";
        var index = defs.Option[idol].Cases!.FindIndex(c => c.Name == "花海咲季(荆棘之路)");
        if (index < 0) throw new InvalidOperationException(idol);
        var source = (DragItemViewModel)RuntimeHelpers.GetUninitializedObject(typeof(DragItemViewModel));
        var person = new Option { Name = "培育偶像-zh_CN", Index = 0, SubOptions = [new() { Name = idol, Index = index }] };
        typeof(DragItemViewModel).GetField("_interfaceItem", PrivateMember)!.SetValue(source,
            new MaaInterface.MaaInterfaceTask { Entry = "Produce", Option = [mode, person] });
        var panel = CreatePanel(defs, mode, source);
        using var main = new SukiWindow { Title = "开始培育", Width = 500, Height = 780,
            Content = new ScrollViewer { Content = panel, Margin = new Thickness(12) } };
        main.Show();
        Pump(150);
        void Check(bool value, string reason)
        {
            if (!value) throw new InvalidOperationException(reason);
        }
        T Find<T>(Window window, string name) where T : Control =>
            Controls<T>(window).Single(item => item.Name == name);
        void Tap(Window window, string name, string? card = null)
        {
            var btn = Controls<Button>(window).Single(b => b.Name == name && (card == null || b.Tag as string == card));
            Check(btn.IsEffectivelyEnabled, name);
            btn.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
            Pump(90);
        }
        void Capture(Window window, string name)
        {
            Pump(240);
            using var image = window.CaptureRenderedFrame() ?? throw new InvalidOperationException(name);
            image.Save($"memory-{language}-{name}.png");
        }
        void Hover(Window window, Control target, string expected, string kind)
        {
            var point = target.TranslatePoint(new Point(target.Bounds.Width / 2, target.Bounds.Height / 2), window)!.Value;
            window.MouseMove(point);
            // RunJobs alone only drains ready work. Hover uses a dispatcher timer.
            using (var elapsed = new CancellationTokenSource(650))
                Avalonia.Threading.Dispatcher.UIThread.MainLoop(elapsed.Token);
            Pump(85);
            var info = (TextBlock)ToolTip.GetTip(target)!;
            Check(ToolTip.GetIsOpen(target) && info.Text!.Contains(expected) && info.Text.Contains('\n'),
                $"{kind} hover over={target.IsPointerOver}, open={ToolTip.GetIsOpen(target)}, tag={target.Tag}, tip={info.Text}");
            Capture(window, kind + "-hover");
            window.MouseMove(new Point(2, 2));
            Pump(100);
        }
        void CheckGallery(Window window, string kind, bool hover = false)
        {
            var buttons = Controls<Button>(window).Where(b => b.Name == "MemoryChoice").ToArray();
            var images = buttons.Where(b => b.GetVisualDescendants().OfType<Image>().Any()).ToArray();
            Check(images.Length > 0 && images.All(b => !b.GetVisualDescendants().OfType<TextBlock>().Any(t =>
                !string.IsNullOrEmpty(t.Text) && t.Text != "＋" && !t.Text.StartsWith('×'))), kind + " image-only choices");
            Check(buttons.All(b => ToolTip.GetTip(b) is TextBlock tip && !string.IsNullOrWhiteSpace(tip.Text)
                && ToolTip.GetShowOnDisabled(b)), kind + " missing details");
            if (hover) Hover(window, images[0], (string)images[0].Tag!, kind);
        }
        Window Open(string name)
        {
            Tap(main, name);
            WaitFor(() => main.OwnedWindows.Count > 0, "Memory editor");
            return main.OwnedWindows.Single();
        }
        void Search(Window win, string query)
        {
            Find<TextBox>(win, "MemorySearch").Text = query;
            Pump(150);
        }
        void Set(Window win, string name, int value)
        {
            Find<ComboBox>(win, name).SelectedIndex = value;
            Pump(100);
        }
        void ChangeGrade(Window win, string key, string form)
        {
            var box = Controls<ComboBox>(win).Single(c => c.Name == "MemorySelectedForm" && c.Tag as string == key);
            Check(box.Items.Count == 2 && !box.Items.Cast<object>().Any(item => item.ToString()!.Contains("++")),
                "Only the plain card and its permanent upgrade can be selected");
            box.SelectedItem = form;
            Pump(120);
        }
        void Apply(Window win)
        {
            Tap(win, "MemoryApply");
            WaitFor(() => main.OwnedWindows.Count == 0, "Validate and save memory goals");
        }
        var selector = Controls<ComboBox>(main).Single();
        Check(selector.SelectedIndex == 0 && !Controls<Button>(main).Any(b => b.Name == "MemoryEdit"), "Default off");
        selector.SelectedIndex = 1;
        Pump(150);
        var limit = mode.SubOptions!.Single(o => o.Name == "回忆再生成额度").Data!;
        Check(limit["memory_tickets"] == "0" && limit["memory_attempts"] == "0", "Initial budgets");
        var editor = Open("MemoryEdit");
        Capture(editor, "catalog");
        CheckGallery(editor, "skill", true);
        Check(Controls<Image>(editor).Count() >= 12, "Visible gallery");
        Check(Controls<Button>(editor).Count(b => b.Name?.StartsWith("MemoryGrade") == true) == 2,
            "Two permanent grades in the inherited card picker");
        Search(editor, "軌道修正＋＋＋");
        Check(!Controls<Button>(editor).Any(b => b.Name == "MemoryChoice"), "Do not offer lesson upgrades on paste");
        Search(editor, "轨道修正＋");
        Check(Controls<Button>(editor).Single(b => b.Name == "MemoryChoice").Tag as string == "軌道修正+",
            "A pasted name with a full-width plus selects the matching upgrade");
        Tap(editor, "MemoryGrade0");
        Check(Controls<Button>(editor).Single(b => b.Name == "MemoryChoice").Tag as string == "軌道修正",
            "Manual grade should supersede a pasted plus");
        Tap(editor, "MemoryGrade1");
        Search(editor, "轨道修正");
        Tap(editor, "MemoryChoice", "軌道修正+");
        Tap(editor, "MemoryTab_pitems");
        Search(editor, "すべてを賭けた輝き");
        var forms = Controls<Button>(editor).Where(b => b.Name == "MemoryChoice").ToArray();
        Check(forms.Length == 2 && forms.All(b => b.GetVisualDescendants().OfType<Image>().Any())
            && forms.All(b => b.GetVisualDescendants().OfType<TextBlock>().Any(t => t.Text == "＋") ==
                ((string)b.Tag!).EndsWith('+')), "Item twins must be distinguishable by their permanent upgrade");
        Tap(editor, "MemoryChoice", "すべてを賭けた輝き+");
        Capture(editor, "item-pair");
        Tap(editor, "MemoryRemove", "すべてを賭けた輝き+");
        Search(editor, "なにかが変わる予感");
        CheckGallery(editor, "item-art");
        Search(editor, "零れ落ちるメロディ");
        CheckGallery(editor, "reference-item");
        Check(Controls<Button>(editor).Count(b => b.Name == "MemoryChoice"
            && b.GetVisualDescendants().OfType<Image>().Any()) == 2, "Both forms need the local reference picture");
        Capture(editor, "reference-item");
        Tap(editor, "MemoryTab_ordinary");
        Search(editor, "百分比");
        Check(Controls<Button>(editor).Count(b => b.Name == "MemoryChoice" && b.Tag is string s && s.Contains("ボーナス")) == 12,
            "Chinese percent search");
        Search(editor, "");
        Tap(editor, "MemoryChoice", "初期ボーカル上昇+15");
        Set(editor, "MemoryRule_value", 1);
        Capture(editor, "abilities");
        Tap(editor, "MemoryTab_hif");
        Search(editor, "即兴");
        Tap(editor, "MemoryChoice");
        Search(editor, "");
        CheckGallery(editor, "hif");
        Capture(editor, "hif");
        Tap(editor, "MemoryTab_stage");
        Check(!Controls<Button>(editor).Any(b => b.Name is "MemoryGrade2" or "MemoryGrade3"),
            "No temporary upgrades in the stage picker");
        Set(editor, "MemoryRule_quantity", 1);
        Set(editor, "MemoryRule_grade", 1);
        Search(editor, "アドリブ");
        Tap(editor, "MemoryChoice", "アドリブ");
        Tap(editor, "MemoryChoice", "アドリブ");
        Tap(editor, "MemoryDecrement");
        Tap(editor, "MemoryIncrement");
        ChangeGrade(editor, "stage:アドリブ", "アドリブ+");
        Check(Controls<TextBlock>(editor).Any(t => t.Text == "× 2"), "Retain count while editing the stage grade");
        ChangeGrade(editor, "stage:アドリブ+", "アドリブ");
        Search(editor, "前途洋々");
        Tap(editor, "MemoryChoice", "前途洋々");
        Search(editor, "");
        Capture(editor, "stage");
        Apply(editor);
        Tap(main, "MemoryMore_attempts");
        Tap(main, "MemoryMore_attempts");
        Tap(main, "MemoryMore_tickets");
        Set(main, "MemoryKeep", 1);
        Check(Controls<TextBlock>(main).Any(t => t.Text?.Contains("同分") == true), "Tell users how ties are handled");
        Capture(main, "summary");

        var converter = new MaaInterfaceSelectOptionConverter(false);
        string Serialize() => JsonConvert.SerializeObject(new List<Option> { mode }, converter);
        var saved = Serialize();
        editor = Open("MemorySummary_stage");
        CheckGallery(editor, "stage");
        int firstBatch = Controls<Button>(editor).Count(b => b.Name == "MemoryChoice");
        Check(firstBatch >= 36, "The dense gallery must fill the viewport");
        Tap(editor, "MemoryMoreCards");
        Check(Controls<Button>(editor).Count(b => b.Name == "MemoryChoice") == firstBatch * 2, "Load another group of cards");
        var grid = Find<ScrollViewer>(editor, "MemoryResults");
        grid.Offset = new Vector(0, grid.ScrollBarMaximum.Y);
        Pump(180);
        Check(Controls<Button>(editor).Count(b => b.Name == "MemoryChoice") > firstBatch * 2, "Load on scroll");
        double y = grid.Offset.Y;
        Tap(editor, "MemoryChoice", "コール＆レスポンス".Normalize(System.Text.NormalizationForm.FormKC));
        Check(Math.Abs(y - grid.Offset.Y) < 2, "Keep the scroll position when picking");
        Tap(editor, "MemoryGrade1");
        Search(editor, "アドリブ");
        Tap(editor, "MemoryChoice", "アドリブ+");
        Tap(editor, "MemoryApply");
        WaitFor(() => Controls<TextBlock>(editor).Any(t => t.Text?.Contains("重叠") == true || t.Text?.Contains("重疊") == true),
            "Overlapping minimum grades should be reported");
        Check(Serialize() == saved, "A rejected draft must not replace saved options");
        Tap(editor, "MemoryCancel");
        Check(Serialize() == saved, "Cancel must not write the draft");
        selector.SelectedIndex = 0;
        Pump(100);
        Check(!Controls<Button>(main).Any(b => b.Name == "MemoryEdit"), "Disabled controls");

        var restored = JsonConvert.DeserializeObject<List<Option>>(saved, converter)!;
        main.Content = CreatePanel(defs, restored.Single(), source);
        WaitFor(() => Controls<Image>(main).Count() >= 4, "Restored summary and character art");
        Tap(main, "MemoryTextMode");
        Check(Controls<TextBox>(main).Count() == 7, "Original editable fields plus final P items");
        Tap(main, "MemoryTextMode");
        var type = typeof(MaaProcessor);
        var processor = RuntimeHelpers.GetUninitializedObject(type);
        type.GetField("<InstanceId>k__BackingField", PrivateMember)!.SetValue(processor, "memory-local");
        object?[] args = [new MaaToken(), restored, null, null];
        type.GetMethod("ProcessOptions", PrivateMember)!.Invoke(processor, args);
        var patches = JArray.Parse(args[0]!.ToString()!);
        var values = new JObject();
        foreach (var patch in patches)
            values.Merge(patch["ProduceMemorySettlementSettings"]?["attach"]);
        Check((string?)values["mode"] == "all" && (string?)values["inherited"] == "軌道修正+"
            && (string?)values["ordinary"] == "初期ボーカル上昇+15" && values["hif"]!.ToString().Contains("アドリブ使用後")
            && (string?)values["stage"] == "アドリブ×2；前途洋々"
            && (string?)values["tickets"] == "1" && (string?)values["attempts"] == "2"
            && (string?)values["keep"] == "best" && new[] { "grade", "value", "quantity" }.All(k => (string?)values[k] == "minimum"),
            $"Saved goal mismatch: {values}");
        File.WriteAllText($"memory-{language}-overrides.json", patches.ToString());
        // A pre-picker setting may contain short HIF triggers and typed thresholds not present verbatim in the list.
        var legacy = restored.Single();
        var typed = legacy.SubOptions!.Single(o => o.Name == "回忆普通词条").Data!;
        legacy.SubOptions!.Single(o => o.Name == "回忆专用能力").Data!["memory_hif"] = "アドリブ";
        main.Content = CreatePanel(defs, legacy, source);
        Pump(180);
        Tap(main, "MemoryTextMode");
        Controls<TextBox>(main).Single(t => t.Text == "初期ボーカル上昇+15").Text = "初期ボーカル上昇+14";
        Pump(110);
        Tap(main, "MemoryTextMode");
        Check(Controls<TextBlock>(main).Any(t => t.Text == "初期ボーカル上昇+14"), "Show manual edits in visual summary");
        editor = Open("MemorySummary_ordinary");
        Check(Controls<TextBlock>(editor).Any(t => t.Text == "初期ボーカル上昇+14"), "Typed threshold missing");
        Apply(editor);
        Check(typed["memory_ordinary"] == "初期ボーカル上昇+14", "Preserve typed threshold");
        var oldSkill = legacy.SubOptions!.Single(o => o.Name == "回忆继承卡").Data!;
        var oldDeck = legacy.SubOptions!.Single(o => o.Name == "回忆舞台卡组").Data!;
        oldSkill["memory_inherited"] = "軌道修正＋＋";
        oldDeck["memory_stage"] = "アドリブ+++×2";
        editor = Open("MemoryEdit");
        Check(Find<TextBlock>(editor, "MemoryGradeRepair").Text!.Contains("+"), "Explain legacy upgrade correction");
        Capture(editor, "grade-repair");
        Tap(editor, "MemoryCancel");
        Check(oldSkill["memory_inherited"] == "軌道修正＋＋" && oldDeck["memory_stage"] == "アドリブ+++×2",
            "Cancel preserves the original settings");
        editor = Open("MemoryEdit");
        Apply(editor);
        Check(oldSkill["memory_inherited"] == "軌道修正+" && oldDeck["memory_stage"] == "アドリブ+×2"
            && typed["memory_ordinary"] == "初期ボーカル上昇+14", "Repair only card grades, keep counts and effects");
        var arenaMode = new Option { Name = "HIF 回忆结算", Index = 1 };
        main.Content = CreatePanel(defs, arenaMode, source);
        Pump(180);
        editor = Open("ArenaEdit");
        Check(Find<ComboBox>(editor, "ArenaMode").SelectedIndex == 0, "The feature is opt-in");
        Set(editor, "ArenaMode", 3);
        Check(!Controls<ComboBox>(editor).Any(c => c.Name == "ArenaPerson")
            && Find<ComboBox>(editor, "ArenaPartner").Items.Count == 4, "Only Saki's three Anomaly cards");
        Set(editor, "ArenaPartner", 1);
        Set(editor, "Arena_rank", 5);
        Set(editor, "Arena_sub_rank", 3);
        Tap(editor, "ArenaEmpty", "主固有");
        Check(Controls<Button>(editor).Count(b => b.Name == "MemoryChoice") == 2, "Both inherent skills of Garbage Road");
        Tap(editor, "MemoryChoice", "手を伸ばした先に+");
        Tap(editor, "ArenaEmpty", "副固有");
        Tap(editor, "MemoryChoice", "わたしの人生を込めて+");
        Check(Controls<Button>(editor).Count(b => b.Name == "ArenaSlot") == 2, "One inherent slot on either memory");
        Tap(editor, "ArenaEmpty", "主支援");
        Search(editor, "お姉ちゃんだもの");
        Tap(editor, "MemoryChoice", "お姉ちゃんだもの!+");
        Tap(editor, "ArenaEmpty", "副支援");
        Search(editor, "おアツイ視線");
        Tap(editor, "MemoryChoice", "おアツイ視線+");
        Search(editor, "ご指導ご鞭撻");
        Check(!Find<Button>(editor, "MemoryChoice").IsEnabled, "Third support skill is blocked at selection");
        var slots = Controls<Button>(editor).Where(b => b.Name == "ArenaSlot").Select(b => b.Tag as string).ToArray();
        Check(slots.Length == 4 && slots[1] == "お姉ちゃんだもの!+@主" && slots[3] == "おアツイ視線+@副",
            "Reserve the second position on both sides");
        Capture(editor, "arena-origins");
        Tap(editor, "ArenaSlot", "おアツイ視線+@副");
        Set(editor, "ArenaCardState", 0);
        Check(Controls<Button>(editor).Any(b => b.Name == "ArenaSlot" && b.Tag as string == "おアツイ視線@副"),
            "Keep allocation when changing to plain");
        Tap(editor, "ArenaSlot", "お姉ちゃんだもの!+@主");
        Set(editor, "ArenaCardState", 2);
        Check(!Controls<Button>(editor).Any(b => b.Name == "ArenaPlus0"), "Flexible grade cannot demand a customization");
        Capture(editor, "arena-grades");
        Apply(editor);
        editor = Open("ArenaEdit");
        Tap(editor, "ArenaSlot", "お姉ちゃんだもの![均可]@主");
        Check(Find<ComboBox>(editor, "ArenaCardState").SelectedIndex == 2, "Flexible grade retained");
        Tap(editor, "ArenaSlot", "おアツイ視線@副");
        Check(Find<ComboBox>(editor, "ArenaCardState").SelectedIndex == 0, "Plain grade retained");
        Tap(editor, "MemoryCancel");
        arenaMode = new Option { Name = "HIF 回忆结算", Index = 1 };
        main.Content = CreatePanel(defs, arenaMode, source);
        Pump(180);
        editor = Open("ArenaEdit");
        Set(editor, "ArenaMode", 3);
        Set(editor, "Arena_rank", 5);
        Set(editor, "Arena_sub_rank", 3);
        Check(!Controls<Button>(editor).Any(b => b.Name?.StartsWith("MemoryGrade") == true)
            && !Controls<ComboBox>(editor).Any(c => c.Name == "MemoryRule_grade")
            && Find<ComboBox>(editor, "MemoryRule_quantity").IsEnabled, "Only '+' targets, quantity independently editable");
        foreach (string name in new[] { "始まりの笑顔", "スターライト", "理想のテンポ", "精一杯", "一歩", "積み重ね" })
        {
            Search(editor, name);
            Tap(editor, "MemoryChoice", name + "+");
        }
        Tap(editor, "ArenaPlus0");
        Tap(editor, "ArenaPlus1");
        Tap(editor, "ArenaPlus1");
        Check(!Find<Button>(editor, "ArenaPlus2").IsEnabled, "Respect total customize limit");
        Check(Controls<TextBlock>(editor).Any(t => t.Name == "ArenaSlotBadge" && t.Text == "定制3"),
            "The card badge shows the total, not a raw branch tuple");
        Set(editor, "ArenaCardState", 0);
        Check(Find<ComboBox>(editor, "ArenaCardState").SelectedIndex == 1, "Do not silently delete branches");
        Set(editor, "ArenaPin", 1);
        const string custom = "積み重ね+[1,2,0]@主";
        Check(Controls<Button>(editor).Any(b => b.Name == "ArenaSlot" && b.Tag as string == custom),
            "Keep all three branch counts on one physical copy");
        Tap(editor, "ArenaDuplicate");
        Tap(editor, "ArenaResetCustom");
        Check(Controls<Button>(editor).Count(b => b.Name == "ArenaSlot") == 7, "Copies can have distinct branches");
        Tap(editor, "ArenaRemove");
        Tap(editor, "ArenaSlot", custom);
        Search(editor, "");
        Check(!Controls<ComboBox>(editor).Any(c => c.Name == "ArenaGrade")
            && Controls<Button>(editor).Where(b => b.Name == "MemoryChoice")
                .All(b => b.Tag is string s && s.EndsWith('+') && !s.EndsWith("++")),
            "No per-copy temporary grades in the arena gallery");
        Capture(editor, "arena-deck");
        Tap(editor, "MemoryTab_switches");
        Check(Find<ComboBox>(editor, "ArenaSwitchMode").SelectedIndex == 0, "Switch is opt-in");
        Check(Controls<Button>(editor).Count(b => b.Name == "ArenaSwitchCard") == 18,
            "Nine Anomaly pairs with both card illustrations");
        Set(editor, "ArenaSwitchMode", 1);
        Capture(editor, "arena-switch");
        Tap(editor, "ArenaSwitchCard", "形勢逆転");
        Tap(editor, "MemoryChoice", "形勢逆転+");
        Check(Controls<TextBlock>(editor).Any(t => t.Name == "ArenaSwitchConflict" && t.Text?.Contains("互斥") == true &&
            t.Text.Contains("一歩") && t.Text.Contains("形勢逆転")), "Show both sides of a conflicting pair");
        Tap(editor, "MemoryApply");
        WaitFor(() => main.OwnedWindows.Count == 1 && Find<Button>(editor, "MemoryApply").IsEffectivelyEnabled,
            "Conflict rejected by the shared planner");
        Check(Controls<TextBlock>(editor).Any(t => t.Text?.Contains("互斥") == true &&
            t.Text.Contains("一歩") && t.Text.Contains("形勢逆転")), "Keep the conflicting names after validation");
        Capture(editor, "arena-conflict");
        Tap(editor, "ArenaRemove");
        Tap(editor, "MemoryTab_pitems");
        foreach (string name in new[] { "天川ラーメン巡り", "星のリトルプリンス" })
        {
            Search(editor, name);
            Tap(editor, "MemoryChoice", name);
        }
        Search(editor, "");
        Check(Controls<Image>(editor).Count() >= 16, "Actual support P-item artwork");
        CheckGallery(editor, "pitem", true);
        Capture(editor, "arena-items");
        Tap(editor, "MemoryTab_support_items");
        Tap(editor, "ArenaCopyItems");
        Search(editor, "今日は見学");
        Tap(editor, "MemoryChoice", "おさぼりタオル");
        Search(editor, "悔しさの象徴");
        Check(!Find<Button>(editor, "MemoryChoice").IsEnabled, "No fourth support P-item in qualification");
        Check(ToolTip.GetTip(Find<Button>(editor, "MemoryChoice")) is TextBlock detail
            && detail.Text!.Contains("悔しさの象徴") && detail.Text.Contains("3"), "Capacity and disabled item details");
        CheckGallery(editor, "disabled", true);
        Search(editor, "");
        CheckGallery(editor, "qualifier");
        Capture(editor, "arena-qualifier");
        Tap(editor, "MemoryTab_transition");
        CheckGallery(editor, "transition");
        Search(editor, "前途洋々");
        Tap(editor, "MemoryChoice", "前途洋々");
        Capture(editor, "transition");
        Tap(editor, "MemoryTab_arena_stage");
        Check(Controls<Button>(editor).Count(b => b.Name == "ArenaItemPreview") == 5, "Show both sets of items");
        Capture(editor, "arena-all");
        Tap(editor, "ArenaItemPreview", "support_items:おさぼりタオル");
        Check(Controls<Button>(editor).Any(b => b.Name == "ArenaCopyItems"), "Open qualification from preview");
        Tap(editor, "MemoryTab_requirements");
        foreach (var (key, value) in new Dictionary<string, string> { ["vo"] = "3360", ["main_vo"] = "2900",
                     ["sub_vo"] = "2300", ["main_hp"] = "46", ["sub_hp"] = "45", ["hp"] = "55" })
            Find<TextBox>(editor, "ArenaStat_" + key).Text = value;
        Tap(editor, "ArenaMore_minimum_cards");
        Tap(editor, "ArenaMore_minimum_cards");
        Tap(editor, "ArenaMore_retries");
        Tap(editor, "ArenaMore_maximum_junk");
        Tap(editor, "ArenaMore_maximum_junk");
        Check(Controls<TextBlock>(editor).Any(t => t.Text == "3360") &&
              Controls<TextBlock>(editor).Any(t => t.Text == "55"), "Live combined stats");
        Capture(editor, "arena-stats");
        Apply(editor);
        Capture(main, "arena-summary");
        var arenaSaved = JsonConvert.SerializeObject(new List<Option> { arenaMode }, converter);
        restored = JsonConvert.DeserializeObject<List<Option>>(arenaSaved, converter)!;
        main.Content = CreatePanel(defs, restored.Single(), source);
        WaitFor(() => Controls<Image>(main).Count() >= 8, "Restored arena art");
        args = [new MaaToken(), restored, null, null];
        type.GetMethod("ProcessOptions", PrivateMember)!.Invoke(processor, args);
        patches = JArray.Parse(args[0]!.ToString()!);
        values = new JObject();
        foreach (var patch in patches)
            values.Merge(patch["ProduceMemorySettlementSettings"]?["attach"]);
        Check((string?)values["arena"] == "pair" && (string?)values["partner"] == "i_card-hski-3-018"
            && (string?)values["rank"] == "SSS+" && (string?)values["sub_rank"] == "SS+"
            && (string?)values["pitems"] == "天川ラーメン巡り；星のリトルプリンス"
            && (string?)values["support_items"] == "天川ラーメン巡り；星のリトルプリンス；おさぼりタオル"
            && (string?)values["transition"] == "前途洋々" && (string?)values["minimum_items"] == "2"
            && (string?)values["retries"] == "1" && (string?)values["maximum_junk"] == "1"
            && (string?)values["switch_mode"] == "auto"
            && (string?)values["minimum_cards"] == "2" && (string?)values["vo"] == "3360"
            && (string?)values["sub_hp"] == "45" && (string?)values["hp"] == "55"
            && values["arena_stage"]!.ToString().Split('；').Last() == custom && (string?)values["stage"] == "",
            $"Saved arena mismatch: {values}");
        File.WriteAllText($"memory-{language}-arena-overrides.json", patches.ToString());
        var oldArena = restored.Single().SubOptions!.Single(o => o.Name == "竞技场练卡设置").Data!;
        var originalDeck = oldArena["memory_arena_stage"] ?? throw new InvalidOperationException("Missing saved arena deck");
        oldArena["memory_arena_stage"] = originalDeck.Replace("積み重ね+", "積み重ね+++");
        editor = Open("ArenaEdit");
        Check(Find<TextBlock>(editor, "MemoryGradeRepair").IsVisible, "Honor legacy pinned goals in the draft");
        Tap(editor, "ArenaSlot", custom);
        Apply(editor);
        Check(oldArena["memory_arena_stage"] == originalDeck && oldArena["memory_rank"] == "SSS+",
            "Repair the grade without losing pin, three branch levels or rank");
        editor = Open("ArenaEdit");
        Tap(editor, "ArenaSlot", custom);
        Check(!Find<Button>(editor, "ArenaPlus2").IsEnabled, "Restored the combined customization limit");
        editor.Width = 940;
        editor.Height = 565;
        Pump(150);
        Tap(editor, "MemoryTab_switches");
        Check(Find<ComboBox>(editor, "ArenaSwitchMode").SelectedIndex == 1, "Retain auto Switch after reloading");
        Capture(editor, "arena-switch-small");
        Tap(editor, "ArenaSlot", custom);
        Capture(editor, "arena-small");
        Set(editor, "ArenaMode", 2);
        Check(!Controls<Button>(editor).Any(b => b.Name is "MemoryTab_pitems" or "MemoryTab_support_items"),
            "No P-item requirements on sub only");
        Tap(editor, "MemoryCancel");
        editor = Open("ArenaEdit");
        Check(Find<ComboBox>(editor, "ArenaMode").SelectedIndex == 3, "Cancel leaves both idols unchanged");
        Set(editor, "ArenaMode", 0);
        Apply(editor);
        Check(Controls<Button>(main).Any(b => b.Name == "MemorySummary_stage"), "Restore regular stage controls");
        // Only link imports need the simulator tables. Stage them in the same
        // disposable test host as idols_cards.json, without changing the client.
        foreach (var name in new[] { "skill_cards.csv", "customizations.json" })
        {
            var path = Path.Combine("data", name);
            var target = Path.Combine(AppContext.BaseDirectory, path);
            if (!File.Exists(target)) File.Copy(Path.Combine(client, path), target);
        }
        // The example also includes unrelated parameters and P-items.
        const string address = "https://gktools.unoeins.org/zh-Hans/simulator?stage=221&support_bonus=0.05&params=1800-2400-1200-50&items=442-73-363-141&cards=816-709-87-752-99-163_818-864-117-752-762-599&customizations=---3x1e54x1--_-14x1e18x1-31x1-3x1e54x1-17x1-";
        const string actorKey = "筱泽广卡片-zh_CN";
        person.Index = defs.Option["培育偶像-zh_CN"].Cases!.FindIndex(c => c.Name == "筱泽广");
        person.SubOptions = [new() { Name = actorKey,
            Index = defs.Option[actorKey].Cases!.FindIndex(c => c.Name == "筱泽广(荆棘之路)") }];
        var imported = new Option { Name = "HIF 回忆结算", Index = 1 };
        main.Content = CreatePanel(defs, imported, source);
        Pump(180);
        var importData = imported.SubOptions!.Single(o => o.Name == "竞技场练卡设置").Data!;
        var itemData = imported.SubOptions!.Single(o => o.Name == "回忆舞台道具").Data!;
        itemData["memory_pitems"] = "天川ラーメン巡り";
        importData["memory_hp"] = "48";
        importData["memory_minimum_cards"] = "1";
        importData["memory_arena_stage"] = "軌道修正+";
        editor = Open("ArenaEdit");
        Set(editor, "ArenaMode", 3);
        Window Import()
        {
            Tap(editor, "ArenaImportLink");
            WaitFor(() => editor.OwnedWindows.Count > 0, "Import window");
            var win = editor.OwnedWindows.Single();
            Find<TextBox>(win, "ImportAddress").Text = address;
            Pump(120);
            Tap(win, "ImportPreview");
            WaitFor(() => Find<TextBox>(win, "ImportAddress").IsEnabled, "Local deck preview");
            Check(Find<Button>(win, "ImportApply").IsEnabled, "Blocked: " + Find<TextBlock>(win, "ImportStatus").Text);
            var pictures = Controls<Grid>(win).Where(t => t.Name == "ImportSkill").ToArray();
            Check(pictures.Length == 12 && pictures.All(g => g.GetVisualDescendants().OfType<Image>().Any()
                && ToolTip.GetTip(g) is TextBlock tip && tip.Text!.Contains(((string)g.Tag!).Split('[')[0])),
                "All twelve preview cells need the matching picture and tooltip");
            var rows = pictures.GroupBy(t => Math.Round(t.TranslatePoint(default, win)!.Value.Y)).ToArray();
            Check(rows.Length == 2 && rows.All(row => row.Count() == 6), "Two horizontal six-card preview rows");
            Check(Controls<TextBlock>(win).Count(t => t.Text is "定制1" or "定制2") == 5,
                "Customized cards show the same upgrade badge as simulation");
            return win;
        }
        var review = Import();
        Capture(review, "arena-import");
        var customized = Controls<Grid>(review).Single(g => g.Name == "ImportSkill" && g.Tag as string == "脚光+[0,1,0]");
        Hover(review, customized, "集中+ × 1", "import");
        Find<TextBox>(review, "ImportAddress").Text = "changed";
        Pump(120);
        Check(!Find<Button>(review, "ImportApply").IsEnabled, "Editing the address invalidates a preview");
        Tap(review, "ImportCancel");
        Check(Find<Button>(editor, "ArenaSlot").Tag as string == "軌道修正+", "Preview cancel preserves old goals");
        review = Import();
        var pending = Controls<Grid>(review).Where(t => t.Name == "ImportSkill").Select(t => t.Tag as string).ToArray();
        Tap(review, "ImportApply");
        WaitFor(() => editor.OwnedWindows.Count == 0, "Use draft");
        var applied = Controls<Button>(editor).Where(b => b.Name == "ArenaSlot").Select(b => b.Tag as string).ToArray();
        Check(applied.SequenceEqual(pending), "Applied allocation equals the preview: " + string.Join(";", applied));
        Check(applied.Length == 12 && applied.Count(v => v == "精神統一+[1,1,0]") == 2 &&
              applied[7] == "のんびりすやすや+[0,1,1]", "Copies, branches and second-position support survive import");
        Check(importData["memory_arena_stage"] == "軌道修正+", "Import only changes the private draft");
        Capture(editor, "arena-imported");
        SukiUI.SukiTheme.GetInstance().ChangeBaseTheme(Avalonia.Styling.ThemeVariant.Dark);
        Application.Current!.RequestedThemeVariant = Avalonia.Styling.ThemeVariant.Dark;
        Pump(450);
        Capture(editor, "arena-imported-dark");
        editor.Width = 940;
        editor.Height = 565;
        Pump(180);
        Tap(editor, "ArenaSlot", "脚光+[0,1,0]");
        Check(Controls<TextBlock>(editor).Any(t => t.Name == "ArenaSlotBadge" && t.Text == "定制1"),
            "The second branch at level one has a readable badge");
        Capture(editor, "arena-branch-dark");
        SukiUI.SukiTheme.GetInstance().ChangeBaseTheme(Avalonia.Styling.ThemeVariant.Light);
        Application.Current!.RequestedThemeVariant = Avalonia.Styling.ThemeVariant.Light;
        Apply(editor);
        var summaryTags = Controls<Grid>(main).Where(c => c.Name == "MemorySummaryIcon" && c.Tag as string != "天川ラーメン巡り")
            .Select(c => c.Tag as string).ToArray();
        Check(summaryTags.SequenceEqual(applied), "Six-card rows change between preview, draft and summary");
        Capture(main, "import-summary");
        editor = Open("ArenaEdit");
        Set(editor, "ArenaMode", 4);
        review = Import();
        var reverse = Controls<Grid>(review).Where(t => t.Name == "ImportSkill").Select(t => t.Tag as string).ToArray();
        Tap(review, "ImportApply");
        WaitFor(() => editor.OwnedWindows.Count == 0, "Use sub-first draft");
        Check(Controls<Button>(editor).Where(b => b.Name == "ArenaSlot").Select(b => b.Tag as string).SequenceEqual(reverse)
            && Controls<ComboBox>(editor).First(b => b.Name?.StartsWith("Arena_") == true).Name == "Arena_sub_rank",
            "Sub-first display order must match the preview");
        Tap(editor, "MemoryCancel");
        Check(importData["memory_arena"] == "pair", "Cancel leaves the saved order unchanged");
        Check(importData["memory_hp"] == "48" && importData["memory_vo"] == "" && importData["memory_minimum_cards"] == "1"
            && importData["memory_partner"] == "i_card-shro-3-018" && itemData["memory_pitems"] == "天川ラーメン巡り"
            && imported.SubOptions!.Single(o => o.Name == "回忆再生成额度").Data!["memory_tickets"] == "0",
            "An import is limited to the cards and their customizations");
        args = [new MaaToken(), new List<Option> { imported }, null, null];
        type.GetMethod("ProcessOptions", PrivateMember)!.Invoke(processor, args);
        File.WriteAllText($"memory-{language}-import-overrides.json", JArray.Parse(args[0]!.ToString()!).ToString());
        var regular = new Option { Name = "回忆结算", Index = 2 };
        main.Width = 400;
        main.Content = CreatePanel(defs, regular, source);
        Pump(180);
        editor = Open("MemoryEdit");
        Check(!Controls<Button>(editor).Any(b => b.Name == "MemoryTab_hif"), "No HIF option for regular Produce");
        editor.Width = 840;
        editor.Height = 565;
        Set(editor, "MemoryPlan", 1);
        Set(editor, "MemoryTag", 2);
        Capture(editor, "compact");
        Search(editor, "アドリブ");
        Tap(editor, "MemoryChoice", "アドリブ");
        Set(editor, "MemoryTag", 0);
        Search(editor, "軌道修正");
        Tap(editor, "MemoryChoice", "軌道修正");
        Apply(editor);
        Check(regular.SubOptions!.Single(o => o.Name == "回忆继承卡").Data!["memory_inherited"] == "アドリブ；軌道修正",
            "Any mode must preserve multiple alternatives");
        Capture(main, "regular");
        main.Close();
        Console.WriteLine($"PASS {language} · selection, art, cancel, reload and pipeline.");
    }
}
