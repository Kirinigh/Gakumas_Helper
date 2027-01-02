using System.Runtime.CompilerServices;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.VisualTree;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper;
using MFAAvalonia.Helper.Converters;
using MFAAvalonia.Helper.ValueType;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using SukiUI.Controls;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;

internal static partial class Program
{
    private static void RunStrategy(string client, string language)
    {
        AppBuilder.Configure<TestApplication>().UseSkia()
            .UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false }).SetupWithoutStarting();
        var defs = Definitions(client, language, produce: true);
        foreach (var pair in defs.Option!) pair.Value.Name = pair.Key;
        var option = new Option { Name = "HIF 培育策略", Index = 0 };
        var idol = "十王星南卡片-zh_CN";
        int index = defs.Option[idol].Cases!.FindIndex(item => item.Name == "十王星南(荆棘之路)");
        if (index < 0) throw new InvalidOperationException(idol);
        var source = (DragItemViewModel)RuntimeHelpers.GetUninitializedObject(typeof(DragItemViewModel));
        int owner = defs.Option["培育偶像-zh_CN"].Cases!.FindIndex(c => c.Option?.Contains(idol) == true);
        if (owner < 0) throw new InvalidOperationException("No selector for " + idol);
        var person = new Option { Name = "培育偶像-zh_CN", Index = owner, SubOptions = [new() { Name = idol, Index = index }] };
        typeof(DragItemViewModel).GetField("_interfaceItem", PrivateMember)!.SetValue(source,
            new MaaInterface.MaaInterfaceTask { Entry = "Produce", Option = [option, person] });
        var view = CreatePanel(defs, option, source);
        using var window = new SukiWindow { Width = 500, Height = 565, Title = "H.I.F.",
            Content = new ScrollViewer { Content = view, Margin = new Thickness(14) } };
        window.Show();
        Pump(180);
        void Require(bool valid, string message)
        {
            if (!valid) throw new InvalidOperationException(message);
        }
        T ControlOf<T>(Window win, string name, string? tag = null) where T : Control =>
            Controls<T>(win).Single(c => c.Name == name && (tag == null || c.Tag as string == tag));
        void Click(Window win, string name, string? tag = null)
        {
            var button = ControlOf<Button>(win, name, tag);
            Require(button.IsEffectivelyEnabled, name);
            button.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
            Pump(90);
        }
        void Capture(Window win, string name)
        {
            Pump(240);
            using var image = win.CaptureRenderedFrame() ?? throw new InvalidOperationException(name);
            image.Save($"strategy-{language}-{name}.png");
        }
        Window Edit(string key)
        {
            Click(window, key);
            WaitFor(() => window.OwnedWindows.Count > 0, "Open " + key);
            return window.OwnedWindows.Single();
        }
        var selector = Controls<ComboBox>(window).Single();
        Require(selector.SelectedIndex == 0 && selector.ItemCount == 5, "Expected five presets, auto first");
        var retired = new Option { Name = option.Name, Index = 3 };
        TaskLoader.SetDefaultOptionValue(defs, retired);
        Require(retired.Index == 0, "Retired preset must use automatic flow");
        foreach (var (oldPreset, oldRule, expectedPreset, expectedRule) in new[]
                 { (3, 2, 0, 1), (4, 0, 3, 0), (4, 1, 3, 0), (4, 2, 3, 1), (1, 1, 1, 0) })
        {
            var legacy = new Option { Name = option.Name, Index = oldPreset, SubOptions =
                [new() { Name = "HIF 牌组偏好", Index = oldRule },
                 new() { Name = "HIF 优先卡名", Data = new() { ["card_order"] = "輝くキミへ；" } }] };
            for (int pass = 0; pass < 2; pass++)
            {
                TaskLoader.SetDefaultOptionValue(defs, legacy);
                Require(legacy.Index == expectedPreset
                        && legacy.SubOptions!.Single(c => c.Name == "HIF 选牌依据").Index == expectedRule
                        && legacy.SubOptions!.Single(c => c.Name == "HIF 优先卡名").Data!["card_order"] == "輝くキミへ；",
                    "Saved priorities must survive the preset and card-rule migration");
            }
        }
        selector.SelectedIndex = defs.Option[option.Name].Cases!.FindIndex(c => c.Name == "custom");
        Pump(100);
        var order = Edit("StrategyRoute");
        var outing = ControlOf<ToggleSwitch>(order, "StrategyPostExamOuting");
        Require(outing.IsChecked == true, "Post-exam outing defaults to on");
        foreach (var name in new[] { "授业", "训练", "咨询" }) Click(order, "StrategyChoice", name);
        Point Grip(string name) => ControlOf<TextBlock>(order, "StrategyGrip", name)
            .TranslatePoint(new Point(6, 14), order)!.Value;
        var start = Grip("训练");
        var end = Grip("授业");
        order.MouseMove(start);
        order.MouseDown(start, MouseButton.Left);
        order.MouseMove(end, RawInputModifiers.LeftMouseButton);
        order.MouseUp(end, MouseButton.Left);
        Pump(180);
        Require(Controls<Border>(order).First(c => c.Name == "StrategySelected").Tag as string == "训练", "Drag to first");
        Capture(order, "route");
        outing.IsChecked = false;
        Click(order, "StrategySave");
        order = Edit("StrategyRoute");
        outing = ControlOf<ToggleSwitch>(order, "StrategyPostExamOuting");
        Require(outing.IsChecked == false, "Saved opt-out");
        outing.IsChecked = true;
        Click(order, "StrategyCancel");
        var picker = Edit("StrategyCards");
        var search = ControlOf<TextBox>(picker, "StrategySearch");
        void Pick(string title)
        {
            search.Text = title;
            Pump(120);
            Click(picker, "StrategyChoice", title);
        }
        Pick("星屑センセーション");
        Pick("輝くキミへ");
        Pick("オトメゴコロ");
        Click(picker, "StrategyUp", "輝くキミへ");
        search.Text = "好印象";
        ControlOf<ComboBox>(picker, "StrategyPlan").SelectedIndex = 2;
        Pump(200);
        Capture(picker, "cards");
        Require(Controls<Image>(picker).Count() >= 3, "Expected local card art");
        SukiUI.SukiTheme.GetInstance().ChangeBaseTheme(Avalonia.Styling.ThemeVariant.Dark);
        Application.Current!.RequestedThemeVariant = Avalonia.Styling.ThemeVariant.Dark;
        Pump(400);
        Capture(picker, "dark");
        Click(picker, "StrategySave");
        var cardRule = ControlOf<ComboBox>(window, "StrategyHIF 选牌依据");
        Require(cardRule.SelectedIndex == 0 && cardRule.ItemCount == 2, "Two flow options, optional guides first");
        ControlOf<ComboBox>(window, "StrategyHIF 日程来源").SelectedIndex = 1;
        cardRule.SelectedIndex = 1;
        ControlOf<ComboBox>(window, "StrategyHIF 培育估值").SelectedIndex = 2;
        ControlOf<ComboBox>(window, "StrategyHIF 轮间偏好").SelectedIndex = 1;
        Pump(120);
        var converter = new MaaInterfaceSelectOptionConverter(false);
        string Serialize() => JsonConvert.SerializeObject(new List<Option> { option }, converter);
        var saved = Serialize();
        var editing = Edit("StrategyCards");
        Click(editing, "StrategyRemove", "星屑センセーション");
        Click(editing, "StrategyClear");
        Click(editing, "StrategyCancel");
        Require(Serialize() == saved, "Cancel must leave the saved task unchanged");
        var restored = JsonConvert.DeserializeObject<List<Option>>(saved, converter)!;
        TaskLoader.SetDefaultOptionValue(defs, restored.Single());
        Require(restored.Single().Index == 3, "New custom preset must remain custom");
        window.Content = new ScrollViewer { Content = CreatePanel(defs, restored.Single(), source), Margin = new Thickness(14) };
        Pump(160);
        Capture(window, "settings");
        var type = typeof(MaaProcessor);
        var processor = RuntimeHelpers.GetUninitializedObject(type);
        type.GetField("<InstanceId>k__BackingField", PrivateMember)!.SetValue(processor, "strategy-local");
        object?[] args = [new MaaToken(), restored, null, null];
        type.GetMethod("ProcessOptions", PrivateMember)!.Invoke(processor, args);
        var patches = JArray.Parse(args[0]!.ToString()!);
        string? Value(string node, string key) => patches.Select(p => (string?)p[node]?["attach"]?[key])
            .LastOrDefault(v => v != null);
        File.WriteAllText($"strategy-{language}-settings.json", patches.ToString());
        Require(Value("ProduceHiroRewardSettings", "preset") == "custom"
                && string.Equals(Value("ProduceHifPostExamOuting", "enabled"), "false", StringComparison.OrdinalIgnoreCase)
                && Value("ProduceHifRouteOrder", "route_order") == "训练；授业；咨询；"
                && Value("ProduceHifCardOrder", "card_order") == "輝くキミへ；星屑センセーション；オトメゴコロ；"
                && Value("ProduceHifCardRule", "cards") == "flow_builtin"
                && Value("ProduceHifScheduleSource", "schedule") == "builtin"
                && Value("ProduceHifValuation", "valuation") == "estimate"
                && Value("ProduceHifIntervalRule", "resources") == "recover",
            "Check the real task overrides after save and reload");
        var liveSelector = Controls<ComboBox>(window).First();
        liveSelector.SelectedIndex = 4;
        WaitFor(() => Controls<Button>(window).Any(c => c.Name == "GuideTab0"), "Load guide index");
        var packFile = Path.Combine(Environment.CurrentDirectory, ".local", "runtime-data", "guides", "hif.json");
        var original = File.ReadAllText(packFile);
        var baseVersion = (string)JObject.Parse(original)["pack"]!["version"]!;
        Require(!string.IsNullOrEmpty(baseVersion) && ControlOf<TextBlock>(window, "GuideVersion").Text!.Contains(baseVersion),
            "Version from local snapshot");
        Capture(window, "online");
        var onlineEditor = Edit("GuideTab0");
        var toggle = ControlOf<ToggleSwitch>(onlineEditor, "GuideTune");
        Require(toggle.IsChecked == false && toggle.IsEffectivelyEnabled &&
                !ControlOf<ComboBox>(onlineEditor, "GuideDay_produce-007/1").IsEffectivelyEnabled, "Locked until opted in");
        Capture(onlineEditor, "route-locked");
        Click(onlineEditor, "GuidePage3");
        Require(Controls<TextBlock>(onlineEditor).Any(t => t.Text == "78%"), "Published primary attribute");
        Capture(onlineEditor, "publication");
        Click(onlineEditor, "GuidePage1");
        Require(!Controls<NumericUpDown>(onlineEditor).First().IsEffectivelyEnabled, "Unmodified card rules are read-only");
        toggle.IsChecked = true;
        var weight = ControlOf<NumericUpDown>(onlineEditor, "GuideWeight", "p_card-02-act-3_050");
        Require(weight.IsEffectivelyEnabled, "Changing weight requires a matching flow profile");
        var originalWeight = ((Grid)weight.Parent!).Children.OfType<TextBlock>().Single(t => Grid.GetColumn(t) == 3);
        Require(int.TryParse(originalWeight.Text, out var effective) && weight.Value == effective,
            "Start editing at the effective base value");
        weight.Value = 96;
        Capture(onlineEditor, "weights");
        Click(onlineEditor, "GuidePage0");
        ControlOf<ComboBox>(onlineEditor, "GuideDay_produce-007/1").SelectedIndex = 1;
        Click(onlineEditor, "GuidePage2");
        ControlOf<ComboBox>(onlineEditor, "GuideRule_resources").SelectedIndex = 1;
        Click(onlineEditor, "GuideSave");
        var savedGuide = JsonConvert.SerializeObject(restored, converter);
        var loadedGuide = JsonConvert.DeserializeObject<List<Option>>(savedGuide, converter)!;
        TaskLoader.SetDefaultOptionValue(defs, loadedGuide.Single());
        Require(loadedGuide.Single().Index == 4, "New guide preset must not be mistaken for old custom index");
        args = [new MaaToken(), loadedGuide, null, null];
        type.GetMethod("ProcessOptions", PrivateMember)!.Invoke(processor, args);
        patches = JArray.Parse(args[0]!.ToString()!);
        Require(Value("ProduceHiroRewardSettings", "preset") == "online"
            && !string.IsNullOrEmpty(Value("ProduceHifOnlineSettings", "tuning"))
            && Value("ProduceHifCardOrder", "card_order") == null, "Online override and no stale custom settings");
        var draft = JObject.Parse(System.Text.Encoding.UTF8.GetString(
            Convert.FromBase64String(Value("ProduceHifOnlineSettings", "tuning")!)))["i_card-jsna-3-017"]!;
        Require(draft["weights"]!.Count() == 1 && draft.Value<string>("version") == baseVersion, "Only one edited weight");
        File.WriteAllText($"strategy-{language}-online.json", patches.ToString());
        window.Content = new ScrollViewer { Content = CreatePanel(defs, loadedGuide.Single(), source), Margin = new Thickness(14) };
        WaitFor(() => Controls<Button>(window).Any(c => c.Name == "GuideTab1"), "Restore guide index");
        Capture(window, "online-edited");
        var checkGuide = Edit("GuideTab1");
        Require(ControlOf<NumericUpDown>(checkGuide, "GuideWeight", "p_card-02-act-3_050").Value == 96, "Saved weight");
        Click(checkGuide, "GuidePage0");
        Require(ControlOf<ComboBox>(checkGuide, "GuideDay_produce-007/1").SelectedIndex == 1, "Saved route");
        ControlOf<ToggleSwitch>(checkGuide, "GuideTune").IsChecked = false;
        Require(ControlOf<ComboBox>(checkGuide, "GuideDay_produce-007/1").SelectedIndex == 0, "Disabled tuning restores base");
        Click(checkGuide, "GuideSave");
        var disabled = Edit("GuideTab1");
        Require(ControlOf<ToggleSwitch>(disabled, "GuideTune").IsChecked == false, "Disabled state saved");
        ControlOf<ToggleSwitch>(disabled, "GuideTune").IsChecked = true;
        Require(ControlOf<NumericUpDown>(disabled, "GuideWeight", "p_card-02-act-3_050").Value == 96, "Disabled draft retained");
        Click(disabled, "GuideReset");
        Click(disabled, "GuideSave");
        Require(loadedGuide.Single().SubOptions!.Single(c => c.Name == "HIF 联网微调").Data!["tuning"] == "", "Explicit reset");
        Require(File.ReadAllText(packFile) == original, "Editing a task never changes its published base");
        // Render the standard Maa options too. A hidden saved child must not reach the next task.
        var difficulty = new Option { Name = "培育难度" };
        source.InterfaceItem!.Option!.Add(difficulty);
        void Mode(string name)
        {
            difficulty.Index = defs.Option[difficulty.Name].Cases!.FindIndex(c => c.Name == name);
            Require(difficulty.Index >= 0, name);
        }
        Mode("HIF Hiro 全流程");
        var performance = new Option { Name = "培育演出方式" };
        var advanced = new Option { Name = "培育高级偏好" };
        foreach (var setting in new[] { performance, advanced }) TaskLoader.SetDefaultOptionValue(defs, setting);
        var generator = new TaskOptionGenerator(null!, () => { });
        var add = typeof(TaskOptionGenerator).GetMethod("AddSubOption", PrivateMember)!;
        void Display(IEnumerable<Option> settings)
        {
            var content = new StackPanel();
            foreach (var field in settings) add.Invoke(generator, [content, field, source]);
            window.Content = new ScrollViewer { Content = content, Margin = new Thickness(14) };
            Pump(180);
        }
        JArray Overrides(List<Option> settings)
        {
            object?[] values = [new MaaToken(), settings, null, null];
            type.GetMethod("ProcessOptions", PrivateMember)!.Invoke(processor, values);
            return JArray.Parse(values[0]!.ToString()!);
        }
        // Load old indices twice, including inactive settings, through the real task loader.
        foreach (var (oldIndex, expected) in new[] { (0, "1"), (2, "3"), (5, "6"), (6, "0"), (7, "17") })
        {
            var savedMode = new Option { Name = "培育难度", Index = difficulty.Index, SubOptions = [
                new() { Name = "整局培育次数", Index = oldIndex, SubOptions = [
                    new() { Name = "手动输入培育次数", Data = new() { ["produce_times"] = "17" } }] },
                new() { Name = "Hiro 培育演出", Index = 3 },
                new() { Name = "HIF 全程方案", Index = 0, SubOptions = [new() { Name = "HIF 选拔出牌策略", Index = 2 }] },
                new() { Name = "HIF 选拔出牌策略", Index = 0 },
                new() { Name = "培育高级偏好", Index = 1, SubOptions = [new() { Name = "每场再挑战上限", Index = 3 }] },
                new() { Name = "HIF 编成方式", Index = 1, SubOptions = [
                    new() { Name = "导入编成方案", Data = new() { ["blueprint"] = "e30=" } },
                    new() { Name = "Hiro 自动选择支援卡", Index = 0,
                        SubOptions = [new() { Name = "普通租借刷新次数", Index = 0 }] }] }
            ] };
            for (int pass = 0; pass < 2; pass++)
            {
                TaskLoader.SetDefaultOptionValue(defs, savedMode);
                patches = Overrides([savedMode]);
                Require(Value("ProduceCampaignCountSettings", "runs") == expected
                        && Value("ProduceTaskPreferences", "retries") == "0"
                        && Value("ProduceFormationPreferences", "refreshes") == "10"
                        && Value("ProduceHiroLiveSettings", "mode") == "play_pick"
                        && Value("ProduceHifQualifierBattleSettings", "algorithm") == "uinet-1.1"
                        && Value("ProduceHifPlanImport", "blueprint") == "e30=", "Saved choices shifted");
                var json = JsonConvert.SerializeObject(new List<Option> { savedMode }, converter);
                savedMode = JsonConvert.DeserializeObject<List<Option>>(json, converter)!.Single();
            }
            savedMode.Index = defs.Option["培育难度"].Cases!.FindIndex(c => c.Name == "HIF 選抜試験自动");
            TaskLoader.SetDefaultOptionValue(defs, savedMode);
            patches = Overrides([savedMode]);
            Require(Value("ProduceHifQualifierBattleSettings", "algorithm") == "recommended", "Standalone default");
        }
        var counters = new[] { "整局培育次数", "普通租借刷新次数", "每场再挑战上限" }
            .Select(name => new Option { Name = name }).ToList();
        foreach (var field in counters) TaskLoader.SetDefaultOptionValue(defs, field);
        var originalSize = (window.Width, window.Height);
        window.Width = 620;
        window.Height = 256;
        Display(counters);
        Require(Controls<TextBox>(window).Count(c => c.Text == "3") == 3
            && !Controls<ComboBox>(window).Any(), "Three editable counters starting at 3");
        Capture(window, "counts");
        (window.Width, window.Height) = originalSize;
        var presets = JObject.Parse(File.ReadAllText(Path.Combine(client, "tasks", "preset.json")));
        var quick = presets["preset"]!.Single(item => (string?)item["name"] == "一键培育");
        foreach (var preset in quick["task"]!)
        {
            var values = preset["option"]!["培育次数"]!.ToObject<Dictionary<string, string?>>();
            patches = Overrides([new Option { Name = "培育次数", Data = values }]);
            Require(Value("ProduceCampaignCountSettings", "runs") == "3"
                && patches.Any(p => (int?)p["ProduceLoop"]?["max_hit"] == 3)
                && (string?)preset["option"]!["使用体力药"] == "No", "One-click preset count and AP settings");
        }
        foreach (string name in new[] { "培育次数", "整局培育次数" })
        {
            var runs = new Option { Name = name };
            TaskLoader.SetDefaultOptionValue(defs, runs);
            Display([runs]);
            var number = Controls<TextBox>(window).Single(c => c.Text == "3");
            foreach (string text in new[] { "0", "17", "3" })
            {
                number.Text = text;
                Pump(60);
                patches = Overrides([runs]);
                var hit = patches.Select(p => (string?)p["ProduceLoop"]?["max_hit"]).FirstOrDefault(v => v != null);
                Require(Value("ProduceCampaignCountSettings", "runs") == text
                        && hit == (name == "培育次数" && text != "0" ? text : null), "Loop budget " + name + text);
            }
        }
        Display([performance, advanced]);
        var enable = Controls<ToggleSwitch>(window).Single(t => t.Tag as string == advanced.Name);
        Require(enable.IsChecked == false && Controls<ComboBox>(window).Single().SelectedIndex == 0, "Initial preferences");
        enable.IsChecked = true;
        Pump(140);
        var combos = Controls<ComboBox>(window).ToList();
        Require(combos.Count == 6, "Performance, story, wait, gap, deck review and drinks");
        var handoff = Controls<ToggleSwitch>(window).Single(t => t.Tag as string == "再挑战前手动接管");
        Require(handoff.IsChecked == false, "No manual retry by default");
        handoff.IsChecked = true;
        combos[0].SelectedIndex = 2;
        combos[1].SelectedIndex = 1;
        combos[2].SelectedIndex = 3;
        Controls<TextBox>(window).Single(c => c.Text == "3").Text = "1";
        combos[3].SelectedIndex = 1;
        combos[4].SelectedIndex = 1;
        Pump(80);
        Controls<ToggleSwitch>(window).Single(t => t.Tag as string == "额外读取审查日程").IsChecked = true;
        Controls<ToggleSwitch>(window).Single(t => t.Tag as string == "使用已知回合属性").IsChecked = false;
        Pump(150);
        var payload = JsonConvert.SerializeObject(new List<Option> { performance, advanced }, converter);
        var settings = JsonConvert.DeserializeObject<List<Option>>(payload, converter)!;
        Display(settings);
        window.Height = 750;
        Capture(window, "preferences");
        patches = Overrides(settings);
        const string prefs = "ProduceTaskPreferences";
        Require(Value("ProduceHiroLiveSettings", "mode") == "play_pick" && Value(prefs, "story") == "stop"
                && Value(prefs, "wait") == "180" && Value(prefs, "retries") == "1" && Value(prefs, "gap") == "20"
                && Value(prefs, "review") == "first" && Value(prefs, "drink") == "auto"
                && string.Equals(Value(prefs, "handoff"), "true", StringComparison.OrdinalIgnoreCase)
                && string.Equals(Value(prefs, "probe"), "true", StringComparison.OrdinalIgnoreCase)
                && string.Equals(Value(prefs, "known_turns"), "false", StringComparison.OrdinalIgnoreCase),
            "Saved preferences reach the Maa task");
        File.WriteAllText($"strategy-{language}-preferences.json", patches.ToString());
        foreach (string name in new[] { "初", "初 LEGEND", "NIA", "HIF 選抜試験自动" })
        {
            Mode(name);
            var common = new Option { Name = "通用培育高级偏好" };
            TaskLoader.SetDefaultOptionValue(defs, common);
            Display([common]);
            Controls<ToggleSwitch>(window).Single(t => t.Tag as string == common.Name).IsChecked = true;
            Pump(120);
            Require(Controls<ToggleSwitch>(window).Any(t => t.Tag as string == "再挑战前手动接管") == !name.StartsWith("初"),
                name + " manual retry visibility");
        }
        Mode("HIF Hiro 全流程");
        Display(settings);
        Controls<ToggleSwitch>(window).Single(t => t.Tag as string == advanced.Name).IsChecked = false;
        Pump(100);
        patches = Overrides(settings);
        Require(Controls<ComboBox>(window).Count() == 1 && Value(prefs, "retries") == null && Value(prefs, "handoff") == null
                && string.Equals(Value(prefs, "custom"), "false", StringComparison.OrdinalIgnoreCase),
            "Saved preferences stay hidden when off");
        var formation = new Option { Name = "HIF 编成方式", Index = 1 };
        var debug = new Option { Name = "高级调试设置", Index = 1 };
        foreach (var item in new[] { formation, debug }) TaskLoader.SetDefaultOptionValue(defs, item);
        Display([formation, debug]);
        void Toggle(string key, bool value)
        {
            var control = Controls<ToggleSwitch>(window).Single(t => t.Tag as string == key);
            Require(control.IsChecked != value, "Unexpected initial value " + key);
            control.IsChecked = value;
        }
        Toggle("按类型筛选支援卡", true);
        Toggle("按头像筛选偶像", true);
        Toggle("普通租借允许替代", false);
        Toggle("扫描中断后继续", false);
        Toggle("详细识别核对", true);
        void Choose(string key, string choice)
        {
            var options = defs.Option[key].Cases!;
            var item = Controls<ComboBox>(window).Single(c => ReferenceEquals(options.First(), c.Items[0]));
            item.SelectedIndex = options.FindIndex(c => c.Name == choice);
        }
        Choose("编成排序依据", "value");
        Require(!Controls<StackPanel>(window).Any(c => c.Name == "CultivationImport"), "Import starts collapsed");
        var refresh = Controls<TextBox>(window).Single(c => c.Text == "3");
        refresh.Text = "7";
        Pump(100);
        patches = Overrides([formation]);
        Require(Value("ProduceFormationPreferences", "refreshes") == "7", "Free-form rental refresh limit");
        refresh.Text = "0";
        Pump(100);
        var current = JsonConvert.SerializeObject(new List<Option> { formation, debug }, converter);
        settings = JsonConvert.DeserializeObject<List<Option>>(current, converter)!;
        window.Width = 640;
        window.Height = 1140;
        Display(settings);
        Capture(window, "formation");
        patches = Overrides(settings);
        const string make = "ProduceFormationPreferences";
        Require(Value(make, "formation") == "value" && Value(make, "refreshes") == "0"
                && string.Equals(Value(make, "filter_support"), "true", StringComparison.OrdinalIgnoreCase)
                && string.Equals(Value(make, "filter_idol"), "true", StringComparison.OrdinalIgnoreCase)
                && string.Equals(Value(make, "fallback"), "false", StringComparison.OrdinalIgnoreCase)
                && string.Equals(Value(make, "scan_resume"), "false", StringComparison.OrdinalIgnoreCase)
                && string.Equals(Value("ProduceRecognitionChecks", "details"), "true", StringComparison.OrdinalIgnoreCase)
                && Value("ProduceHifAutoFormationSettings", "refresh_memory") == "cache"
                && patches.Any(p => (string?)p["LocalDataConfigureProduce"]?["custom_action_param"]?["capture_mode"] == "off"),
            "Formation and debug settings preserve cache and capture defaults");
        File.WriteAllText($"strategy-{language}-formation.json", patches.ToString());
        Choose("回忆扫描方式", "whole");
        Pump(120);
        patches = Overrides(settings);
        Require(Value(make, "memory_scan") == "whole"
                && Value(make, "scan_resume") == null
                && Value("ProduceHifAutoFormationSettings", "scan_before_start") == null
                && Value("ProduceHifAutoFormationSettings", "refresh_memory") == "cache",
            "Whole inventory mode must not apply grouped-only switches");
        var storedMemory = new Option { Name = "Hiro 自动选择回忆", Index = 0, SubOptions =
            [new() { Name = "Hiro 回忆库存读取", Index = 1 }, new() { Name = "扫描中断后继续", Index = 1 }] };
        TaskLoader.SetDefaultOptionValue(defs, storedMemory);
        var collected = storedMemory.SubOptions!.Single(x => x.Name == "回忆扫描方式");
        Require(collected.Index == 0 && collected.SubOptions!.Single(x => x.Name == "Hiro 回忆库存读取").Index == 1,
            "Previous refresh preferences migrate into the grouped selection");
        Toggle("高级编成设置", true);
        Pump(100);
        var imported = ControlOf<StackPanel>(window, "CultivationImport");
        var local = new { mode = "produce-007", version = 2, idol = new { idol_card_id = "i_card-jsna-3-017" }, main_attr = "Vi",
            written = true, account = "must-not-cross", memory = new { set = 9, cards = new[] { "p_card-02-act-3_050" } } };
        var loadPlan = (System.Threading.Tasks.Task)imported.GetType().GetMethod("Preview", PrivateMember)!
            .Invoke(imported, [JsonConvert.SerializeObject(local)])!;
        WaitFor(() => loadPlan.IsCompleted, "Read a local plan");
        loadPlan.GetAwaiter().GetResult();
        Require(string.IsNullOrEmpty(Value("ProduceHifPlanImport", "blueprint")), "Preview is not a saved plan");
        ControlOf<Button>(window, "FormationApply").BringIntoView();
        Capture(window, "import-preview");
        Click(window, "FormationApply");
        settings = JsonConvert.DeserializeObject<List<Option>>(JsonConvert.SerializeObject(settings, converter), converter)!;
        patches = Overrides(settings);
        var blueprint = Value("ProduceHifPlanImport", "blueprint");
        Require(!string.IsNullOrEmpty(blueprint), "Imported choices not applied");
        var clean = JObject.Parse(System.Text.Encoding.UTF8.GetString(Convert.FromBase64String(blueprint!)));
        Require(clean["account"] == null && clean["written"] == null
                && (string?)clean["memory"]?[0]?["card_id"] == "p_card-02-act-3_050",
            "Keep intended cards only");
        File.WriteAllText($"strategy-{language}-import.json", patches.ToString());
        Display(settings);
        Toggle("高级编成设置", false);
        Pump(100);
        patches = Overrides(settings);
        Require(Value("ProduceHifPlanImport", "blueprint") == null && !Controls<Button>(window).Any(c => c.Name == "FormationFile"),
            "A hidden import must not reach the task");
        Toggle("高级编成设置", true);
        Pump(100);
        patches = Overrides(settings);
        Require(Value("ProduceHifPlanImport", "blueprint") == blueprint, "Reopening retains the imported targets");
        Click(window, "FormationForget");
        patches = Overrides(settings);
        Require(string.IsNullOrEmpty(Value("ProduceHifPlanImport", "blueprint")), "Remove imported data");
        window.Close();
        Console.WriteLine($"PASS {language} · HIF strategy, formation, preferences, save, reload and task overrides");
    }
}
