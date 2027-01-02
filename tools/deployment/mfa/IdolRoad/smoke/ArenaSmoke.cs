using System.Reflection;
using System.Runtime.CompilerServices;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Headless;
using Avalonia.Interactivity;
using Avalonia.Input;
using Avalonia.Media.Imaging;
using Avalonia.Styling;
using Avalonia.VisualTree;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper;
using MFAAvalonia.Helper.ValueType;
using Newtonsoft.Json.Linq;
using SukiUI;
using SukiUI.Controls;
using MFAAvalonia.ViewModels.Pages;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;

internal static partial class Program
{
    // Use only the temporary headless process directory. No queue, controller, production files or credentials.
    private static void RunArena(string client, string language)
    {
        AppBuilder.Configure<TestApplication>().UseSkia()
            .UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false }).SetupWithoutStarting();
        var defs = Definitions(client, language);
        foreach (var pair in defs.Option!) pair.Value.Name = pair.Key;
        var data = JObject.Parse(File.ReadAllText(Path.Combine(client, "interface.json")));
        var root = Path.Combine(AppContext.BaseDirectory, ".local", "arena-win-rate");
        var path = Path.Combine(root, "own-score-cache-v1.json");
        if (!File.Exists(Path.Combine(AppContext.BaseDirectory, "arena-smoke-only")) || File.Exists(path))
            throw new InvalidOperationException("Expected an empty, isolated test folder.");
        LanguageHelper.LoadLanguagesFromInterface(data["languages"]!.ToObject<Dictionary<string, string>>(), client);
        LanguageHelper.ChangeLanguage(language);
        var daily = new Option { Name = "挑战模式", Index = 0 };
        TaskLoader.SetDefaultOptionValue(defs, daily);
        var source = (DragItemViewModel)RuntimeHelpers.GetUninitializedObject(typeof(DragItemViewModel));
        var task = new MaaInterface.MaaInterfaceTask { Entry = "Challenge", Option = [daily] };
        typeof(DragItemViewModel).GetField("_interfaceItem", PrivateMember)!.SetValue(source, task);
        var panel = CreatePanel(defs, daily, source);
        using var window = new SukiWindow { Title = language == "zh-CN" ? "每日挑战" : "每日挑戰",
            Width = 474, Height = 820, Content = new ScrollViewer { Content = panel, Margin = new Thickness(10) } };
        window.Show();
        void Check(bool condition, string step)
        {
            if (!condition) throw new InvalidOperationException(step);
        }
        T Find<T>(string name) where T : Control => Controls<T>(window).Single(x => x.Name == name);
        var tooltip = typeof(MFAAvalonia.Views.Pages.TaskQueueView).GetMethod("GetTooltipText",
            BindingFlags.Static | BindingFlags.NonPublic)!;
        string summary = (string)data["task"]!.Single(t => (string?)t["name"] == "每日挑战")["description"]!;
        var intro = (string?)tooltip.Invoke(null, [summary, new List<string> { "$每日挑战说明" }]);
        Check(intro == LanguageHelper.GetLocalizedString("$每日挑战说明"), "Duplicate daily report");
        Check(tooltip.Invoke(null, [summary, null]) == null, "Duplicate recalculation report");
        string Hint() => window.GetVisualDescendants().OfType<TextBlock>().Single(t => t.Name == "ArenaEngineHint").Text ?? "";
        string Shown() => Find<TextBlock>("ArenaSavedEngine").Text ?? "";
        void Capture(string step)
        {
            Pump(220);
            using var frame = window.CaptureRenderedFrame() ?? throw new InvalidOperationException(step);
            frame.Save($"arena-{language}-{step}.png");
        }
        void Tap(string name)
        {
            var button = Find<Button>(name);
            Check(button.IsEffectivelyEnabled, name);
            button.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
            Pump(100);
        }
        void Reload()
        {
            var control = Find<StackPanel>("ArenaEngine");
            control.SetCurrentValue(InputElement.IsEnabledProperty, false);
            control.SetCurrentValue(InputElement.IsEnabledProperty, true);
            Pump(320);
        }
        JObject Pipeline()
        {
            var type = typeof(MaaProcessor);
            var processor = RuntimeHelpers.GetUninitializedObject(type);
            type.GetField("<InstanceId>k__BackingField", PrivateMember)!.SetValue(processor, "arena-offline");
            object?[] args = [new MaaToken(), task.Option, null];
            type.GetMethod("UpdateTaskDictionary", PrivateMember)!.Invoke(processor, args);
            var fragments = JArray.Parse(args[0]!.ToString()!);
            Check(fragments.Count(f => f["ChallengeEngineConfig"] != null) <= 1, "Duplicate engine overrides");
            var applied = new JObject();
            foreach (var fragment in fragments) applied.Merge(fragment);
            return applied;
        }
        void CheckOptions(string engine, string? policy)
        {
            var applied = Pipeline();
            Check((string?)applied.SelectToken("ChallengeEngineConfig.attach.engine") == engine, "Engine override");
            Check((string?)applied.SelectToken("ChallengeRatingStrategyConfig.attach.rating_strategy") == policy, "Strategy override");
            var settings = applied.SelectToken((policy == null ? "ArenaOwnScoreRun" : "ChallengeStrategyConfig") + ".attach");
            Check((int?)settings?["simulations"] == 2000 && (int?)settings?["timeout_seconds"] == 300, "Numeric options");
            Check((settings?["threshold_percent"] != null) == (policy != null && policy != "expected_pt"), "Active thresholds");
        }
        Option Sub(string name) => daily.SubOptions!.Single(x => x.Name == name);
        WaitFor(() => Hint().Length > 0, "Empty archive");
        Check(!File.Exists(path) && !Find<Expander>("ArenaParameters").IsExpanded, "Opening changed task or cache");
        CheckOptions("gka", "first_qualified");
        Capture("empty");

        int[] ids = [221, 222, 223];
        const string prefix = "gka-v1:1.0.52:";
        string gk = prefix + new string('a', 40) + ":" + new string('b', 64);
        string ris = new('c', 40);
        JObject Scores(string version, int value) => JObject.FromObject(new
        {
            season = 58, stageIds = ids, seed = 400, simulations = 1000, upstream_commit = version,
            saved_at_utc = "2026-12-28T04:50:00Z",
            stages = ids.Select((id,i) => new
            {
                stage_id = id, stage_number = i + 1,
                member_scores = Enumerable.Range(1, 3).Select(j => Enumerable.Repeat(value + 15761 * j + 13709 * i, 1000))
            })
        });
        var record = Scores(ris, 83000);
        record["schema_version"] = 2;
        record["own_snapshot"] = JObject.FromObject(new
        {
            season = 58, stageIds = ids, arena_grade = 7, own_team = new
            {
                supportBonus = .0515,
                stages = ids.Select((id,i) => new { stageId = id, stage_number = i + 1,
                    members = Enumerable.Range(1, 3).Select(slot => new { slot }) })
            }
        });
        Directory.CreateDirectory(root);
        try
        {
            File.WriteAllText(path, record.ToString());
            Reload();
            Check(Shown() == "RIS" && Hint().Contains("沿用"), "Legacy RIS archive under GK selection");
            Check(Find<Button>("ArenaPlannerOpen").IsEffectivelyEnabled, "Offline lineup entry");
            Capture("other");
            record["engine"] = "ris";
            record["score_variants"] = new JArray(Scores(gk, 95000));
            var original = record.ToString();
            File.WriteAllText(path, original);
            Reload();
            Check(Shown() == "GKArenaTool" && Hint() == "", "Selected engine history");
            Check(Controls<TextBlock>(window).Any(x => x.Text == "379,566"), "Stage mean");
            Capture("daily");
            Tap("ArenaPlannerOpen");
            var calculator = window.OwnedWindows.Single(w => w.GetType().Name == "ArenaPlanner");
            WaitFor(() => Controls<Button>(calculator).Any(x => x.Name == "PlannerRetry"), "Local planner without package");
            calculator.Close();
            Pump(240);
            Check(File.ReadAllText(path) == original && Find<Button>("ArenaPlannerOpen").IsEffectivelyEnabled,
                "Closing the offline dialog must leave the archive and task usable");
            Tap("ArenaShowMembers");
            Check(Find<StackPanel>("ArenaMembers").IsVisible, "Member disclosure");
            Capture("members");
            Tap("Arena_ris");
            Check(Shown() == "RIS" && Sub("竞技场模拟引擎").Index == 1, "RIS selection");
            Check(Controls<TextBlock>(window).Any(x => x.Text == "343,566"), "RIS mean");
            Tap("Arena_gka");
            Check(Shown() == "GKArenaTool" && Sub("竞技场模拟引擎").Index == 0, "GK selection");
            Tap("ArenaShowMembers");
            CheckOptions("gka", "first_qualified");
            Tap("Arena_pt_after_three");
            CheckOptions("gka", "pt_after_three");
            Check(Sub("竞技场选敌策略").Index == 1, "Quick Pt selection");
            Tap("Arena_expected_pt");
            CheckOptions("gka", "expected_pt");
            Check(Sub("竞技场选敌策略").Index == 2, "Expected Pt selection");
            Find<Expander>("ArenaParameters").IsExpanded = true;
            Capture("parameters");
            var iterations = Controls<TextBox>(window).Single(x => x.Text == "2000");
            iterations.Text = "2500";
            Pump(140);
            Check((int?)Pipeline().SelectToken("ChallengeStrategyConfig.attach.simulations") == 2500, "Edited sample count");
            iterations.Text = "2000";
            Pump(140);
            Check(Controls<TextBox>(window).Count(x => x.IsEffectivelyVisible) == 2, "Expected Pt parameters");
            Tap("Arena_first_qualified");
            var refresh = Controls<ToggleSwitch>(window).Single();
            refresh.IsChecked = true;
            Pump(150);
            Check((bool?)Pipeline().SelectToken("ChallengeAutoRecalculateConfig.attach.auto_recalculate_own") == true,
                "Manual refresh override");
            Check(Hint().Contains("本次") && Sub("每日挑战自动重算己方数据").Index == 0, "Fresh read enabled");
            refresh.IsChecked = false;
            Pump(100);
            Check(Hint() == "", "Fresh read disabled");
            var season = Controls<ComboBox>(window).Single(x => x.ItemCount > 8);
            season.SelectedItem = defs.Option["竞技场期数"].Cases!.Single(c => c.Name == "season-57");
            Pump(150);
            Check(Hint().Contains("不同"), "Season change");
            Check((int?)Pipeline().SelectToken("ChallengeSeasonConfig.attach.season") == 57, "Season override");
            var originalArchive = File.ReadAllText(path);
            var enginePanel = Find<StackPanel>("ArenaEngine");
            enginePanel.SetCurrentValue(InputElement.IsEnabledProperty, false);
            Pump(60);
            Check(!Find<Button>("Arena_ris").IsEffectivelyEnabled, "Busy task controls");
            enginePanel.SetCurrentValue(InputElement.IsEnabledProperty, true);
            Pump(180);
            Check(File.ReadAllText(path) == originalArchive, "Idle transition modified the archive");
            window.Width = 352;
            Capture("narrow");
            SukiTheme.GetInstance().ChangeBaseTheme(ThemeVariant.Dark);
            Capture("dark");
            SukiTheme.GetInstance().ChangeBaseTheme(ThemeVariant.Light);
            Check(File.ReadAllText(path) == original, "Switching changed the archive");
            var mode = Controls<ComboBox>(window).First();
            mode.SelectedIndex = 2;
            Pump(120);
            Check(!Controls<StackPanel>(window).Any(x => x.Name == "ArenaEngine"), "Simple mode must hide simulation");
            Check(Pipeline().SelectToken("ChallengeEngineConfig") == null, "No residual engine option");

            foreach (var entry in new[] { "arena_win_rate_manual_challenge", "arena_recalculate_own_score" })
            {
                var spec = data["task"]!.Single(t => (string?)t["name"] == entry);
                task.Entry = (string)spec["entry"]!;
                task.Option = spec["option"]!.Select(v => new Option { Name = (string)v! }).ToList();
                foreach (var option in task.Option) TaskLoader.SetDefaultOptionValue(defs, option);
                var common = new StackPanel();
                var model = (TaskQueueViewModel)RuntimeHelpers.GetUninitializedObject(typeof(TaskQueueViewModel));
                var generator = new TaskOptionGenerator(model, () => { });
                generator.GenerateCommonPanelContent(common, source);
                window.RequestedThemeVariant = ThemeVariant.Light;
                window.Width = 450;
                window.Title = LanguageHelper.GetLocalizedString((string)spec["label"]!);
                window.Content = new ScrollViewer { Content = common, Margin = new Thickness(10) };
                WaitFor(() => Controls<TextBlock>(window).Any(x => x.Name == "ArenaSavedEngine"), entry);
                Check(Shown() == "GKArenaTool", entry + " default");
                Tap("Arena_ris");
                Check(Shown() == "RIS" && task.Option.Single(x => x.Name == "竞技场模拟引擎").Index == 1, entry + " RIS");
                Check(Find<Button>("ArenaPlannerOpen").IsEffectivelyEnabled, "Offline lineup entry");
                CheckOptions("ris", task.Entry == "ArenaOwnScore" ? null : "first_qualified");
                Capture(task.Entry == "ArenaOwnScore" ? "recalculate" : "single");
            }
            record["score_variants"] = new JArray(new JObject { ["upstream_commit"] = gk });
            File.WriteAllText(path, record.ToString());
            Reload();
            Check(Shown() == "RIS", "Bad history must not hide a valid main record");
            File.WriteAllText(path, "{broken");
            Reload();
            Check(!Controls<TextBlock>(window).Any(x => x.Name == "ArenaSavedEngine") && Hint().Contains("重算"), "Bad archive");
            Tap("Arena_gka");
            Check(Hint().Contains("重算") && File.ReadAllText(path) == "{broken", "Preserve invalid archive");
        }
        finally { File.Delete(path); }
        Console.WriteLine($"Arena controls passed {language}");
    }
}
