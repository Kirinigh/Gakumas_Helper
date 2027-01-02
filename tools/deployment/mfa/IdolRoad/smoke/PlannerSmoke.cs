using System.Reflection;
using System.Runtime.CompilerServices;
using System.Collections.ObjectModel;
using MFAAvalonia.Configuration;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper.ValueType;
using MFAAvalonia.ViewModels.Pages;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Interactivity;
using Avalonia.Styling;
using Avalonia.VisualTree;
using MFAAvalonia.Helper;
using Newtonsoft.Json.Linq;
using SukiUI.Controls;

internal static partial class Program
{
    private static void RunPlanner(string client, string language)
    {
        AppBuilder.Configure<TestApplication>().UseSkia()
            .UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false }).SetupWithoutStarting();
        var root = Path.Combine(AppContext.BaseDirectory, ".local", "arena-win-rate");
        string archive = Path.Combine(root, "own-score-cache-v1.json");
        string draft = Path.Combine(root, "planner-v1.json");
        if (!File.Exists(Path.Combine(AppContext.BaseDirectory, "planner-smoke-only")) || File.Exists(archive) || File.Exists(draft))
            throw new InvalidOperationException("Only run the planner in the isolated smoke directory");
        var data = JObject.Parse(File.ReadAllText(Path.Combine(client, "interface.json")));
        LanguageHelper.LoadLanguagesFromInterface(data["languages"]!.ToObject<Dictionary<string, string>>(), client);
        LanguageHelper.ChangeLanguage(language);
        var type = typeof(TaskOptionGenerator).Assembly.GetType("MFAAvalonia.Helper.ArenaPlanner")!;
        SukiWindow Open() => (SukiWindow)Activator.CreateInstance(type, PrivateMember, null, ["gka", 58], null)!;
        using var window = Open();
        window.Show();
        T Find<T>(string name) where T : Control => Controls<T>(window).Single(x => x.Name == name);
        bool Has(string name) => Controls<Control>(window).Any(c => c.Name == name);
        string Status() => Find<TextBlock>("PlannerStatus").Text ?? "";
        void Check(bool ok, string step)
        {
            if (!ok) throw new InvalidOperationException(step + " " + Status());
        }
        void Capture(string step)
        {
            Pump(220);
            using var image = window.CaptureRenderedFrame() ?? throw new InvalidOperationException(step);
            image.Save($"planner-{language}-{step}.png");
        }
        void Tap(string name)
        {
            var button = Find<Button>(name);
            Check(button.IsEffectivelyEnabled, name);
            button.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
            Pump(140);
        }
        void Set(string name, string value)
        {
            Find<TextBox>(name).Text = value;
            Pump(120);
        }
        void Choose(string slot, int id)
        {
            Tap(slot);
            Set("PlannerSearch", id.ToString());
            Tap("PickChoice" + id);
            Tap("PickApply");
        }
        void Run(string engine)
        {
            Tap("PlannerRun");
            WaitFor(() => Has("PlannerRun"), "planner worker");
            Check(Has("PlannerSource") && Find<TextBlock>("PlannerSource").Text!.Contains(engine), engine);
        }
        WaitFor(() => Has("PlannerRun") || Has("PlannerRetry"), "load planner");
        Check(Has("PlannerRun"), "catalog");
        Capture("start");
        Check(!Find<Button>("PlanArchive").IsEnabled && Find<ComboBox>("PlannerMode").SelectedIndex == 0, "blank");
        Tap("PlannerRun");
        WaitFor(() => Has("PlannerRun"), "reject blank");
        Check(!Has("PlannerSource") && Status().Contains("舞台"), "incomplete selection");
        foreach (var (i, value) in new[] { "2300", "1300", "2200", "60", "5.43" }.Index())
            Set("ArenaValue" + i, value);
        Choose("ArenaPick0_0", 424);
        Choose("ArenaPick1_0", 812);
        Choose("ArenaPick1_1", 87);
        Tap("ArenaPick1_1");
        Find<ComboBox>("PickEnhancement").SelectedIndex = 1;
        Pump(120);
        Capture("picker");
        Tap("PickApply");
        Tap("PlanCopy");
        Set("ArenaValue0", "2500");
        Find<ComboBox>("PlannerSamples").SelectedIndex = 0;
        Pump(120);
        Run("GKArenaTool");
        Check(Has("ScoreMean0") && Has("ScoreMean1"), "both scores");
        Capture("scores");
        Tap("PlannerSave");
        var sheet = JObject.Parse(File.ReadAllText(draft));
        Check((int?)sheet.SelectToken("plans[0].stages[0][0].params[0]") == 2300
            && (int?)sheet.SelectToken("plans[1].stages[0][0].params[0]") == 2500
            && !File.Exists(archive), "isolated draft");
        Find<ComboBox>("PlannerEngine").SelectedIndex = 1;
        Pump(120);
        Check(!Has("ScoreMean0"), "engine invalidation");
        Run("RIS");
        Application.Current!.RequestedThemeVariant = ThemeVariant.Dark;
        window.Width = 960;
        window.Height = 610;
        Capture("compact");
        Set("ArenaValue0", "2200");
        Check(!Has("ScoreMean1"), "edit invalidation");
        Tap("PlannerRun");
        Tap("PlannerCancel");
        WaitFor(() => Has("PlannerRun"), "cancel");
        Check(!Has("ScoreMean0"), "canceled results");
        TestPlannerTransfer(client, language, window, Tap, Check, Status);
        Check(!File.Exists(archive) && JObject.DeepEquals(sheet, JObject.Parse(File.ReadAllText(draft))),
            "handoff does not save or overwrite a draft");
        window.Close();
        Pump(120);
        Tap("PlannerDiscard");
        using var next = Open();
        next.Show();
        WaitFor(() => Controls<Button>(next).Any(c => c.Name == "PlanB"), "restored copy");
        if (Controls<TextBox>(next).Single(c => c.Name == "ArenaValue0").Text != "2300" || File.Exists(archive))
            throw new InvalidOperationException("Reloaded the wrong draft");
        next.Close();
        File.Delete(draft);
        Console.WriteLine("Planner controls passed " + language);
    }

    private static void TestPlannerTransfer(string client, string language, Window window, Action<string> tap,
        Action<bool, string> check, Func<string> status)
    {
        const string address = "https://gktools.unoeins.org/zh-Hans/simulator?stage=221&support_bonus=0.05"
            + "&params=1800-2400-1200-50&items=442-73-363-141&cards=816-709-117-752-99-163_818-864-87-752-762-599"
            + "&customizations=--31x1-3x1e54x1--_-14x1e18x1--3x1e54x1-17x1-";
        T Find<T>(Window w, string name) where T : Control => Controls<T>(w).Single(c => c.Name == name);
        bool Ready() => Controls<Button>(window).Any(c => c.Name == "PlannerRun");
        void Press(Window w, string name)
        {
            var button = Find<Button>(w, name);
            check(button.IsEffectivelyEnabled, name);
            button.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
            Pump(200);
        }
        void Capture(Window w, string step)
        {
            Pump(260);
            using var image = w.CaptureRenderedFrame() ?? throw new InvalidOperationException(step);
            image.Save($"planner-{language}-{step}.png");
        }
        tap("PlannerImport");
        var link = window.OwnedWindows.Single();
        var input = Find<TextBox>(link, "LineupAddress");
        void Preview()
        {
            input.Text = address;
            Pump(140);
            Press(link, "LineupPreview");
            WaitFor(() => input.IsEnabled, "preview");
            check(Find<Button>(link, "LineupApply").IsEnabled, Find<TextBlock>(link, "LineupNotice").Text ?? "");
        }
        Preview();
        Capture(link, "link");
        input.Text = address + "&stage=222";
        Pump(120);
        check(!Find<Button>(link, "LineupApply").IsEnabled, "edited link kept old approval");
        Press(link, "LineupPreview");
        WaitFor(() => input.IsEnabled, "invalid link");
        check(!Find<Button>(link, "LineupApply").IsEnabled, "accepted a duplicate stage");
        Press(link, "LineupCancel");
        check(!Controls<Button>(window).Any(b => b.Name == "PlanC"), "cancel changed plan count");
        tap("PlannerImport");
        link = window.OwnedWindows.Single();
        input = Find<TextBox>(link, "LineupAddress");
        Preview();
        Press(link, "LineupApply");
        check(Find<TextBox>(window, "ArenaValue0").Text == "1800" && Find<TextBox>(window, "ArenaValue4").Text == "5",
            "incorrect imported stats");
        Find<ComboBox>(window, "PlannerEngine").SelectedIndex = 0;
        Pump(180);
        tap("PlannerRun");
        WaitFor(Ready, "score link");
        check(Controls<Button>(window).Any(b => b.Name == "ScoreTrain2"), status());
        tap("PlanA");
        Capture(window, "scored-link");

        Window Editor()
        {
            tap("ScoreTrain2");
            WaitFor(() => window.OwnedWindows.Count != 0 || Ready(), "waiting for the actual training editor");
            check(window.OwnedWindows.Count == 1, status());
            var editor = window.OwnedWindows.Single();
            WaitFor(() => Controls<Button>(editor).Any(b => b.Name == "MemoryApply" && b.IsEffectivelyEnabled),
                "validate training draft");
            return editor;
        }
        string files = Path.Combine(AppContext.BaseDirectory, "练卡任务");
        int Count() => Directory.Exists(files) ? Directory.GetFiles(files, "*.txt").Length : 0;
        int before = Count();
        var edit = Editor();
        Capture(edit, "training");
        Press(edit, "MemoryCancel");
        WaitFor(Ready, "cancel training");
        check(Count() == before && Find<TextBox>(window, "ArenaValue0").Text == "1800", "wrong plan or cancel wrote file");
        Press(Editor(), "MemoryApply");
        WaitFor(Ready, "save training");
        check(Count() == before + 1, status());
        var file = new DirectoryInfo(files).GetFiles("*.txt").MaxBy(f => f.LastWriteTimeUtc)!;
        var parsed = InstanceConfigShareService.ParseImportText("MaaGakumasu", File.ReadAllText(file.FullName));
        var exported = parsed.Payload.Tasks.Single();
        check(exported.Check == false && exported.Entry == "Produce", "unsafe export");
        TestQueue(client, language, window, check, exported, Editor, Press, Ready);
        check(Count() == before + 1, "integrated editor must not export");
    }

    // A throwaway, constructor-free queue with a real instance serializer. No Maa task, controller or worker is started.
    private static void TestQueue(string client, string language, Window window, Action<bool, string> check,
        MaaInterface.MaaInterfaceTask exported, Func<Window> editor, Action<Window, string> press, Func<bool> ready)
    {
        var type = window.GetType().Assembly.GetType("MFAAvalonia.Helper.ArenaTraining")!;
        var defs = (MaaInterface)type.GetMethod("OfflineDefinitions", BindingFlags.Static | BindingFlags.NonPublic)!
            .Invoke(null, null)!;
        defs.Option = Definitions(client, language, produce: true).Option;
        foreach (var entry in defs.Option!) entry.Value.Name = entry.Key;
        typeof(MaaProcessor).GetProperty("Interface")!.SetValue(null, defs);
        string id = "planner-" + language;
        var config = new InstanceConfiguration(id);
        string path = config.GetConfigFilePath();
        if (!Path.GetFullPath(path).StartsWith(AppContext.BaseDirectory, StringComparison.OrdinalIgnoreCase) || File.Exists(path))
            throw new InvalidOperationException("Expected a private configuration directory");
        var processor = (MaaProcessor)RuntimeHelpers.GetUninitializedObject(typeof(MaaProcessor));
        var queue = (TaskQueueViewModel)RuntimeHelpers.GetUninitializedObject(typeof(TaskQueueViewModel));
        void Field(object target, string name, object value) =>
            target.GetType().GetField(name, PrivateMember)!.SetValue(target, value);
        Field(processor, "<InstanceId>k__BackingField", id);
        Field(processor, "<InstanceConfiguration>k__BackingField", config);
        Field(queue, "_processorField", processor);
        Field(queue, "_currentResource", "DMM");
        Field(queue, "_savedControllerName", "PC");
        var source = new DragItemViewModel(new MaaInterface.MaaInterfaceTask
            { Name = "每日挑战", Entry = "Challenge", Check = true }) { OwnerViewModel = queue };
        var list = new ObservableCollection<DragItemViewModel> { source };
        Field(queue, "_taskItemViewModels", list);
        window.GetType().GetProperty("Source", PrivateMember)!.SetValue(window, source);
        var enqueue = type.GetMethod("Enqueue", BindingFlags.Static | BindingFlags.NonPublic)!;
        Field(queue, "_isRunning", true);
        try
        {
            enqueue.Invoke(null, [source, defs, exported]);
            throw new InvalidOperationException("running queue changed");
        }
        catch (TargetInvocationException e) when (e.InnerException is InvalidOperationException) { }
        check(list.Count == 1 && !File.Exists(path), "persisted into running queue");
        Field(queue, "_isRunning", false);
        press(editor(), "MemoryApply");
        WaitFor(ready, "queue commit");
        check(list.Count == 2 && list[0] == source && source.IsChecked && !list[1].IsChecked && File.Exists(path),
            "queue additions");
        var loaded = new InstanceConfiguration(id).GetValue(ConfigurationKeys.TaskItems, new List<MaaInterface.MaaInterfaceTask>());
        check(loaded.Count == 2 && loaded[0].Entry == "Challenge" && loaded[0].Check == true
              && loaded[1].Check == false && loaded[1].Entry == "Produce", "queue reload");
        var job = loaded[1];
        check(JToken.DeepEquals(JToken.Parse(job.ToString())["option"], JToken.Parse(exported.ToString())["option"]),
            "standalone and integrated targets differ");
        object?[] args = [new MaaToken(), job.Option, null];
        typeof(MaaProcessor).GetMethod("UpdateTaskDictionary", PrivateMember)!.Invoke(processor, args);
        var data = new JObject();
        foreach (var fragment in JArray.Parse(args[0]!.ToString()!)) data.Merge(fragment);
        File.WriteAllText($"planner-{language}-handoff.json", data.ToString());
        var values = data.SelectToken("ProduceMemorySettlementSettings.attach")!;
        string targets = (string?)values["arena_stage"] ?? "";
        check((string?)data.SelectToken("ProduceChooseIdol.custom_recognition_param.idol_name") == "篠澤広"
            && (string?)values["arena"] == "pair" && (string?)values["partner"] == "i_card-shro-3-018"
            && targets.Split('；').Count(s => s.EndsWith("@主")) == 6
            && targets.Split('；').Count(s => s.EndsWith("@副")) == 6
            && targets.Contains("のんびりすやすや+[0,1,1]@副")
            && values["pitems"]?.ToString().Split('；').Length == 4
            && values["tickets"]?.ToString() == "0" && values["retries"]?.ToString() == "0"
            && job.Option![1].SubOptions!.Single(t => t.Name == "使用体力药").Index == 1, "queued training options");
    }
}
