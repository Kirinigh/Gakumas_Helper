using System.Collections.Concurrent;
using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.RegularExpressions;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Styling;
using Avalonia.Themes.Fluent;
using Avalonia.Threading;
using Avalonia.VisualTree;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper;
using MFAAvalonia.ViewModels.Windows;
using Newtonsoft.Json.Linq;
using SukiUI;
using SukiUI.Controls;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;

internal sealed class TestApplication : Application
{
    public override void Initialize()
    {
        Styles.Add(new FluentTheme());
        Styles.Add(new SukiTheme { ThemeColor = SukiUI.Enums.SukiColor.Blue });
        RequestedThemeVariant = ThemeVariant.Light;
    }
}

internal static partial class Program
{
    private const string Mode = "偶像之路运行模式";
    private const string Operation = "偶像之路高分操作";
    private const string Relock = "偶像之路重新锁种";
    private const BindingFlags PrivateMember = BindingFlags.NonPublic | BindingFlags.Instance;

    public static void Main(string[] args)
    {
        AssemblyLoadContext.Default.Resolving += (context, name) =>
        {
            var path = Path.Combine(args[0], "libs", name.Name + ".dll");
            return File.Exists(path) ? context.LoadFromAssemblyPath(path) : null;
        };
        if (args.Length == 3 && args[1] == "--arena") RunArena(args[0], args[2]);
        else if (args.Length == 3 && args[1] == "--planner") RunPlanner(args[0], args[2]);
        else if (args.Length == 3 && args[1] == "--memory") RunMemory(args[0], args[2]);
        else if (args.Length == 3 && args[1] == "--strategy") RunStrategy(args[0], args[2]);
        else Run(args[0]);
    }

    private static void Pump(int milliseconds)
    {
        var timer = Stopwatch.StartNew();
        while (timer.ElapsedMilliseconds < milliseconds)
        {
            Dispatcher.UIThread.RunJobs();
            AvaloniaHeadlessPlatform.ForceRenderTimerTick();
            Thread.Sleep(20);
        }
    }

    private static void WaitFor(Func<bool> ready, string step)
    {
        var timer = Stopwatch.StartNew();
        while (!ready())
        {
            if (timer.Elapsed.TotalSeconds > 30) throw new TimeoutException(step);
            Pump(90);
        }
        Pump(200);
    }

    private static void CheckRender(Window window, string name)
    {
        Pump(350);
        using var frame = window.CaptureRenderedFrame() ?? throw new InvalidOperationException(name);
        if (frame.PixelSize.Width <= 0 || frame.PixelSize.Height <= 0) throw new InvalidOperationException(name);
    }

    private static IEnumerable<T> Controls<T>(Window window) where T : Control =>
        window.GetVisualDescendants().OfType<T>().Where(item => item.IsEffectivelyVisible);

    private static void Click(Window window, string title)
    {
        var button = Controls<Button>(window).Single(item => item.Content as string == title);
        if (!button.IsEffectivelyEnabled) throw new InvalidOperationException($"Disabled button {title}");
        button.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Pump(250);
    }

    private static MaaInterface Definitions(string client, string language = "zh-CN", bool produce = false)
    {
        var data = JObject.Parse(File.ReadAllText(Path.Combine(client, "interface.json")));
        if (produce)
        {
            foreach (var file in new[] { "produce.json", "produce_cn.json" })
            {
                var task = JObject.Parse(File.ReadAllText(Path.Combine(client, "tasks", file)));
                foreach (var definition in ((JObject)task["option"]!).Properties())
                    data["option"]![definition.Name] = definition.Value;
            }
        }
        var labels = JObject.Parse(File.ReadAllText(Path.Combine(client, "lang", language + ".json")));
        foreach (var token in data.Descendants().OfType<JValue>())
        {
            if (token.Value is string key && key.StartsWith('$') && labels[key[1..]] is { } text)
                token.Value = text.ToString();
        }
        return new JObject { ["option"] = data["option"] }.ToObject<MaaInterface>()!;
    }

    private static void TestMigration(MaaInterface definitions)
    {
        foreach (var old in new[] { 1, 2, 3, 4, 5 })
        {
            var legacy = new Option { Name = Mode, Index = old, SubOptions = [new Option { Name = Relock, Index = 0 }] };
            TaskLoader.SetDefaultOptionValue(definitions, legacy);
            var operation = legacy.SubOptions.Single(item => item.Name == Operation);
            var toggle = operation.SubOptions!.Single(item => item.Name == Relock);
            if (legacy.Index != 1 || operation.Index != 0 || toggle.Index != 1)
                throw new InvalidOperationException($"Unexpected migration of {old}");
        }
    }

    private static Control CreatePanel(MaaInterface definitions, Option mode,
        MFAAvalonia.Helper.ValueType.DragItemViewModel? source = null)
    {
        // Only the idle binding and the save callback are stubbed. Avoid
        // booting the real queue, instance manager or device controllers.
        var root = RuntimeHelpers.GetUninitializedObject(typeof(RootViewModel));
        typeof(RootViewModel).GetField("_idle", PrivateMember)!.SetValue(root, true);
        var field = typeof(Instances).GetField("ServiceCache", BindingFlags.Static | BindingFlags.NonPublic)!;
        var cache = (ConcurrentDictionary<Type, Lazy<object>>)field.GetValue(null)!;
        cache[typeof(RootViewModel)] = new Lazy<object>(() => root);
        if (!ReferenceEquals(MaaProcessor.Interface, definitions))
            typeof(MaaProcessor).GetProperty("Interface")!.SetValue(null, definitions);
        var generator = new TaskOptionGenerator(null!, () => { });
        var render = typeof(TaskOptionGenerator).GetMethod("CreateComboBoxControl", PrivateMember)!;
        return (Control)render.Invoke(generator, [mode, definitions.Option![mode.Name!], source])!;
    }

    private static void Run(string client)
    {
        AppBuilder.Configure<TestApplication>().UseSkia()
            .UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false }).SetupWithoutStarting();
        var definitions = Definitions(client);
        TestMigration(definitions);
        var mode = new Option { Name = Mode, Index = 1 };
        TaskLoader.SetDefaultOptionValue(definitions, mode);
        var options = mode.SubOptions!;
        var settings = options.Single(item => item.Name == "偶像之路搜索设置");
        var operation = options.Single(item => item.Name == Operation);
        var panel = CreatePanel(definitions, mode);
        using var main = new SukiWindow
        {
            Title = "偶像之路", Width = 420, Height = 670,
            Content = new ScrollViewer { Content = panel, Margin = new Thickness(10) }
        };
        main.Show();
        var layers = Controls<ComboBox>(main).Single(box => box.Name == "RoadLayer");
        var decks = Controls<ComboBox>(main).Single(box => box.Name == "RoadDeck");
        var advanced = Controls<Expander>(main).Single(item => item.Name == "RoadAdvanced");
        if (advanced.IsExpanded || definitions.Option![Mode].Cases!.Count != 2)
            throw new InvalidOperationException("Expected two run modes and a collapsed profile selector");
        WaitFor(() => layers.ItemCount == 28 && decks.ItemCount == 2, "Load dropdowns");
        layers.SelectedIndex = 1;
        if (settings.Data!["road_layer"] != "1") throw new InvalidOperationException("Missing first layer");
        layers.SelectedIndex = 27;
        decks.SelectedIndex = 1;
        Pump(180);
        if (settings.Data!["road_layer"] != "27" || settings.Data["road_deck"] != "1")
            throw new InvalidOperationException("Layer or deck selection not written to task");
        layers.SelectedIndex = 0;
        CheckRender(main, "settings");
        layers.IsDropDownOpen = true;
        Pump(200);
        layers.IsDropDownOpen = false;
        decks.IsDropDownOpen = true;
        Pump(200);
        decks.IsDropDownOpen = false;
        advanced.IsExpanded = true;
        Pump(550);
        var opening = Controls<ComboBox>(main).Single(item => item.Name == "RoadOpening");
        if (opening.SelectedIndex != 0 || settings.Data["road_opening"] != "deep")
            throw new InvalidOperationException("Default opening must use depth four");
        opening.SelectedIndex = 2;
        if (settings.Data["road_opening"] != "legacy" || opening.SelectedItem?.ToString() != "二、三层混合（3∶1）")
            throw new InvalidOperationException("The two/three-layer ratio must keep the original search key");
        opening.SelectedIndex = 1;
        if (settings.Data["road_opening"] != "mixed" || settings.Data["road_deck"] != "1")
            throw new InvalidOperationException("Opening choice changed the deck or failed to save");
        var profile = Controls<NumericUpDown>(main).Single(item => item.Name == "RoadProfile");
        profile.Value = 2;
        WaitFor(() => settings.Data["road_profile"] == "2" && settings.Data["road_deck"] == "0"
            && decks.ItemCount == 1, "Reset deck when switching profile");
        // Allow the debounce to elapse before checking the empty profile.
        Pump(500);
        WaitFor(() => !Controls<TextBlock>(main).Any(t => t.Text == "正在读取编成…"), "Read empty profile");
        var scroll = (ScrollViewer)main.Content!;
        scroll.ScrollToEnd();
        CheckRender(main, "advanced");
        profile.Value = 1;
        advanced.IsExpanded = false;
        scroll.ScrollToHome();
        WaitFor(() => decks.ItemCount == 2, "Restore original profile");
        decks.SelectedIndex = 1;
        TestScan(mode, settings);
        if (operation.Index != 0 || Controls<ToggleSwitch>(main).Single().IsChecked != false)
            throw new InvalidOperationException("Expected search only without forced sampling");
        Click(main, "仅搜索");
        CheckOfflineMode(mode, expected: true);
        var pipeline = SearchPipeline(mode, settings);
        if (!pipeline.Contains("mixed"))
            throw new InvalidOperationException("Opening choice did not reach the offline pipeline");
        TestOfflineSearch(pipeline);
        Controls<ToggleSwitch>(main).Single().IsChecked = true;
        CheckOfflineMode(mode, expected: false);
        if (operation.Index != 0 || operation.SubOptions!.Single(o => o.Name == Relock).Index != 0)
            throw new InvalidOperationException("Expected search with sampling");
        CheckRender(main, "search");
        Click(main, "仅重放");
        CheckOfflineMode(mode, expected: false);
        advanced.IsExpanded = true;
        Pump(400);
        if (opening.IsEffectivelyVisible)
            throw new InvalidOperationException("Replay exposed search presets");
        advanced.IsExpanded = false;
        if (operation.Index != 1 || Controls<ToggleSwitch>(main).Single().IsChecked != false
            || Controls<TextBox>(main).Any(box => box.Text == "300"))
            throw new InvalidOperationException("Replay must reset relock and hide search settings");
        CheckRender(main, "replay");
        Click(main, "搜索 + 重放");
        CheckOfflineMode(mode, expected: false);
        advanced.IsExpanded = true;
        Pump(400);
        if (!opening.IsEffectivelyVisible || opening.SelectedIndex != 1)
            throw new InvalidOperationException("Opening choice did not survive a mode change");
        advanced.IsExpanded = false;
        if (!Controls<TextBox>(main).Any(box => box.Text == "300"))
            throw new InvalidOperationException("Search budget was lost");
        main.Width = 320;
        CheckRender(main, "narrow");
        main.Width = 420;
        Pump(250);
        Click(main, "编成管理");
        var manager = (Window)main.OwnedWindows.Single();
        WaitFor(() => Controls<Button>(manager).Any(b => b.Content as string == "编辑"), "Open archive");
        TestLibrary(manager);
        WaitFor(() => settings.Data!["road_deck"] == "2", "Backfill selected deck");
        WaitFor(() => decks.ItemCount == 3 && decks.SelectedIndex == 1, "Refresh renumbered deck after sorting");
        string label = decks.SelectedItem?.ToString() ?? "";
        if (main.OwnedWindows.Count != 0 || !label.StartsWith("#1 ") || !label.Contains("牌序调整"))
            throw new InvalidOperationException("The main task did not receive the selected number");
        CheckRender(main, "selected");
        main.Close();
        FormationArtTests.Run();
    }

    private static Type OfflineSearch => typeof(TaskOptionGenerator).Assembly.GetType("MFAAvalonia.Helper.RoadOfflineSearch")!;

    private static void CheckOfflineMode(Option mode, bool expected)
    {
        var task = new MaaInterface.MaaInterfaceTask { Entry = "IdolRoad", Option = [mode] };
        var isLocal = OfflineSearch.GetMethod("IsLocal", BindingFlags.Static | BindingFlags.NonPublic)!;
        if ((bool)isLocal.Invoke(null, [task])! != expected)
            throw new InvalidOperationException("Incorrect controller requirement for the selected operation");
        var onlyLocal = OfflineSearch.GetMethod("OnlyLocal", BindingFlags.Static | BindingFlags.NonPublic)!;
        bool Offline(params MaaInterface.MaaInterfaceTask[] jobs) => (bool)onlyLocal.Invoke(null, [jobs])!;
        var arena = new MaaInterface.MaaInterfaceTask { Entry = "Challenge", Option = [mode] };
        if (Offline() || Offline(arena) || Offline(arena, task) || Offline(task, arena)
            || Offline(task, task) != expected)
            throw new InvalidOperationException("Empty, mixed and arena queues must retain device checks");
        if (expected)
        {
            var invalid = new MaaInterface.MaaInterfaceTask { Entry = "IdolRoad", Option = [mode, mode] };
            var climb = new MaaInterface.MaaInterfaceTask { Entry = "IdolRoad", Option = [new Option { Name = Mode, Index = 0 }] };
            if (Offline(invalid) || Offline(climb) || Offline(climb, task))
                throw new InvalidOperationException("Ambiguous modes and ordinary tower runs need a controller");
        }
        task.Entry = "IdolRoadScanFormation";
        if ((bool)isLocal.Invoke(null, [task])!)
            throw new InvalidOperationException("A scan must still require a device");
    }

    // Exercise the pinned MFA serializer and queue builder without registering a
    // real processor. The queued script, connection and benchmark never run.
    private static string SearchPipeline(Option mode, Option settings)
    {
        var type = typeof(MaaProcessor);
        var processor = RuntimeHelpers.GetUninitializedObject(type);
        type.GetField("<InstanceId>k__BackingField", PrivateMember)!.SetValue(processor, "offline-test");
        var queue = type.GetField("<TaskQueue>k__BackingField", PrivateMember)!;
        var initialize = type.GetMethod("InitializeConnectionTasksAsync", PrivateMember)!;
        var local = OfflineSearch.GetMethod("OnlyLocal", BindingFlags.Static | BindingFlags.NonPublic)!;
        void CheckQueue(int expected, params MaaInterface.MaaInterfaceTask[] jobs)
        {
            var pending = Activator.CreateInstance(queue.FieldType)!;
            queue.SetValue(processor, pending);
            var offline = (bool)local.Invoke(null, [jobs])!;
            initialize.Invoke(processor, [CancellationToken.None, offline]);
            var count = (int)queue.FieldType.GetProperty("Count")!.GetValue(pending)!;
            if (count != expected)
                throw new InvalidOperationException($"Expected {expected} initialization jobs, got {count}");
        }

        var search = new MaaInterface.MaaInterfaceTask { Entry = "IdolRoad", Option = [mode] };
        var arena = new MaaInterface.MaaInterfaceTask { Entry = "Challenge" };
        CheckQueue(3, arena);
        CheckQueue(3, arena, search);
        CheckQueue(3, search, arena);
        CheckQueue(1, search);
        CheckQueue(1, search, search);

        var fields = settings.Data!;
        var seconds = fields["road_seconds"];
        var threads = fields["road_threads"];
        try
        {
            fields["road_seconds"] = fields["road_threads"] = "1";
            object?[] args = [new MaaToken(), search.Option, null];
            type.GetMethod("UpdateTaskDictionary", PrivateMember)!.Invoke(processor, args);
            return args[0]!.ToString()!;
        }
        finally
        {
            fields["road_seconds"] = seconds;
            fields["road_threads"] = threads;
        }
    }

    private static void TestOfflineSearch(string pipeline)
    {
        var run = OfflineSearch.GetMethod("RunAsync", BindingFlags.Static | BindingFlags.NonPublic)!;
        var messages = new List<string>();
        Action<string> log = messages.Add;
        var search = (Task<bool>)run.Invoke(null, [pipeline, log, log, CancellationToken.None])!;
        WaitFor(() => search.IsCompleted, "Offline search");
        // The 24F fixture can legitimately finish after the first stage. In
        // either terminal message the reported score must match the last replay.
        var replay = messages.Select(line => Regex.Match(line, @"已复演最高分 ([0-9,]+)，预计 [0-3] 星"))
            .LastOrDefault(match => match.Success);
        var last = messages.LastOrDefault() ?? "";
        var result = Regex.Match(last, @"^本次完成 [0-9,]+ 次推演，本次最佳模拟分 ([0-9,]+)。$");
        if (!result.Success)
            result = Regex.Match(last, @"^咲季第 24 层首阶段未找到.+按低分种子提前结束。本次完成 [0-9,]+ 次推演。已保留 ([0-9,]+) 分路线。$");
        if (!search.GetAwaiter().GetResult()
            || !messages.Any(line => line.Contains("整局主搜采用三、四层各半"))
            || replay == null || !result.Success || result.Groups[1].Value != replay.Groups[1].Value)
            throw new InvalidOperationException(string.Join(Environment.NewLine, messages));
    }

    private static void TestScan(Option mode, Option settings)
    {
        var task = new MaaInterface.MaaInterfaceTask { Entry = "IdolRoad", RepeatCount = 4, Option = [mode] };
        var controls = typeof(TaskOptionGenerator).Assembly.GetType("MFAAvalonia.Helper.RoadControls")!;
        var create = controls.GetMethod("CreateScanTask", BindingFlags.Static | BindingFlags.NonPublic)!;
        var scan = (MaaInterface.MaaInterfaceTask)create.Invoke(null, [task])!;
        if (scan.Entry != "IdolRoadScanFormation" || scan.RepeatCount != 1 || scan.Option!.Count != 1
            || scan.Option.Single().Data!["road_deck"] != "0" || task.RepeatCount != 4 || settings.Data!["road_deck"] != "1")
            throw new InvalidOperationException("Scan task is not isolated from the saved configuration");
    }

    private static Point StartPoint(Window manager, Control control)
    {
        var center = new Point(control.Bounds.Width / 2, control.Bounds.Height / 2);
        return control.TranslatePoint(center, manager)
            ?? throw new InvalidOperationException("Formation control not visible");
    }

    private static void DragRow(Window manager, ListBox library, int from, int to, bool cancel = false)
    {
        var source = (ListBoxItem)library.Items[from]!;
        var number = source.GetVisualDescendants().OfType<TextBlock>().Single(t => t.Name == "FormationNumber");
        var card = source.GetVisualDescendants().OfType<Border>().Single(b => b.Name == "FormationCard");
        var grip = card.GetVisualDescendants().OfType<Border>().Single(b => b.Name == "FormationGrip");
        var overlay = Controls<Canvas>(manager).Single(c => c.Name == "FormationDragLayer");
        var numbers = library.GetVisualDescendants().OfType<TextBlock>()
            .Where(t => t.Name == "FormationNumber").ToArray();
        var fixedPositions = numbers.Select(n => StartPoint(manager, n)).ToArray();
        var start = StartPoint(manager, grip);
        var target = (ListBoxItem)library.Items[to]!;
        var neighbour = target.GetVisualDescendants().OfType<Border>().Single(b => b.Name == "FormationCard");
        var end = new Point(start.X + 9, StartPoint(manager, target).Y);
        var moved = ((JObject)source.Tag!).Value<int>("id");
        if (number.Text != ((JObject)source.Tag!)["number"]!.ToString() || number.FontSize >= 17
            || StartPoint(manager, number).X >= card.TranslatePoint(default, manager)!.Value.X
            || start.X <= StartPoint(manager, card).X)
            throw new InvalidOperationException("Expected fixed left number and right handle");
        manager.MouseMove(start);
        manager.MouseDown(start, MouseButton.Left);
        manager.MouseMove(start + new Vector(0, 10), RawInputModifiers.LeftMouseButton);
        Pump(90);
        manager.MouseMove(end, RawInputModifiers.LeftMouseButton);
        Pump(195);
        var tracked = StartPoint(manager, grip);
        if (overlay.Children.SingleOrDefault() != card || Math.Abs(tracked.Y - end.Y) > 1
            || Math.Abs(tracked.X - end.X) > 1 || !fixedPositions.SequenceEqual(numbers.Select(n => StartPoint(manager, n)))
            || library.Items[from] != source)
            throw new InvalidOperationException("Dragging must move only cards, not slots or saved order");
        var nextSlot = (ListBoxItem)library.Items[to + Math.Sign(from - to)]!;
        if (target.ClipToBounds || Math.Abs(StartPoint(manager, neighbour).Y - StartPoint(manager, nextSlot).Y) > 1)
            throw new InvalidOperationException("The neighbouring card did not slide into its visible slot");
        if (cancel)
        {
            manager.KeyPressQwerty(PhysicalKey.Escape, RawInputModifiers.None);
            manager.KeyReleaseQwerty(PhysicalKey.Escape, RawInputModifiers.None);
        }
        manager.MouseUp(end, MouseButton.Left);
        if (cancel)
        {
            Pump(200);
            if (library.Items[from] != source || overlay.Children.Count != 0 || !source.GetVisualDescendants().Contains(card))
                throw new InvalidOperationException("Cancel did not restore the original row");
            return;
        }
        WaitFor(() => ((JObject)((ListBoxItem)library.Items[to]!).Tag!).Value<int>("id") == moved,
            $"Drag {from} to {to}");
        if (library.SelectedIndex != to || overlay.Children.Count != 0)
            throw new InvalidOperationException("Lost selection or retained a floating card on drop");
    }

    private static void TestLibrary(Window manager)
    {
        if (!Controls<Button>(manager).Any(button => button.Content as string == "识别新编成"))
            throw new InvalidOperationException("Scan entry missing");
        var library = Controls<ListBox>(manager).Single(box => box.Name == "FormationList");
        if (library.ItemCount != 1) throw new InvalidOperationException("Expected an isolated fixture");
        var thumbnails = Controls<Image>(manager).Count(image =>
            image is { Width: 36, Height: 36, Source: Avalonia.Media.Imaging.Bitmap });
        Click(manager, "编辑");
        var editor = (Window)manager.OwnedWindows.Single();
        var cards = Controls<ListBox>(editor).Single(box => box.ItemCount > 1);
        if (thumbnails != cards.ItemCount)
            throw new InvalidOperationException($"Packaged formation thumbnails: {thumbnails}/{cards.ItemCount}");
        Console.WriteLine($"Packaged formation thumbnails: {thumbnails}/{cards.ItemCount}");
        cards.SelectedIndex = 1;
        CheckRender(editor, "editor");
        Click(editor, "取消");

        Click(manager, "另存为");
        var copy = (Window)manager.OwnedWindows.Single();
        Controls<TextBox>(copy).Single(box => box.MaxLength == 96).Text = "牌序调整";
        var ordered = Controls<ListBox>(copy).Single(box => box.ItemCount > 1);
        var count = ordered.ItemCount;
        Click(copy, "复制卡");
        Click(copy, "下移");
        if (ordered.ItemCount != count + 1 || ordered.SelectedIndex != 2)
            throw new InvalidOperationException("Failed to duplicate and reorder a skill card");
        Click(copy, "另存为");
        WaitFor(() => manager.OwnedWindows.Count == 0 && library.ItemCount == 2, "Save copy");
        if (library.SelectedIndex != 1) throw new InvalidOperationException("Expected focus on new copy");
        var filter = Controls<TextBox>(manager).Single(box => box.Name == "FormationFilter");
        filter.Text = "牌序调整";
        WaitFor(() => library.ItemCount == 1, "Filter library");
        filter.Text = "";
        WaitFor(() => library.ItemCount == 2, "Clear filter");
        CheckRender(manager, "manager");

        Click(manager, "另存为");
        var disposable = (Window)manager.OwnedWindows.Single();
        Click(disposable, "另存为");
        WaitFor(() => manager.OwnedWindows.Count == 0 && library.ItemCount == 3, "Create disposable deck");
        Click(manager, "删除");
        Click((Window)manager.OwnedWindows.Single(), "删除");
        WaitFor(() => library.ItemCount == 2, "Delete disposable deck");
        Click(manager, "另存为");
        var another = (Window)manager.OwnedWindows.Single();
        Controls<TextBox>(another).Single(box => box.MaxLength == 96).Text = "牌序备选";
        Click(another, "另存为");
        WaitFor(() => library.ItemCount == 3, "Recreate deleted deck");
        var replacement = (JObject)((ListBoxItem)library.Items[2]!).Tag!;
        if (replacement.Value<int>("number") != 3 || replacement.Value<int>("id") == 3)
            throw new InvalidOperationException("Expected number 3 with a fresh internal ID");
        filter.Text = "牌序";
        WaitFor(() => library.ItemCount == 2, "Filter two editable copies");
        DragRow(manager, library, 1, 0);
        filter.Text = "";
        WaitFor(() => library.ItemCount == 3, "Show all after reorder");
        if (((JObject)((ListBoxItem)library.Items[0]!).Tag!).Value<int>("id") != 1
            || library.SelectedIndex != 1)
            throw new InvalidOperationException("Filtered reorder changed a hidden slot or lost focus");
        Click(manager, "删除");
        Click((Window)manager.OwnedWindows.Single(), "删除");
        WaitFor(() => library.ItemCount == 2, "Delete replacement");
        DragRow(manager, library, 1, 0, cancel: true);
        Pump(400);
        DragRow(manager, library, 1, 0);
        DragRow(manager, library, 0, 1);
        DragRow(manager, library, 1, 0);
        Click(manager, "刷新");
        WaitFor(() => Controls<TextBlock>(manager).Any(text => text.Text == "选用中  #2"), "Refresh active number");
        var numbers = Controls<TextBlock>(manager).Where(t => t.Name == "FormationNumber").Select(t => t.Text);
        if (!numbers.SequenceEqual(new[] { "1", "2" }))
            throw new InvalidOperationException("Displayed formation numbers did not follow the new order");
        Application.Current!.RequestedThemeVariant = ThemeVariant.Dark;
        Pump(550);
        CheckRender(manager, "dark");
        manager.Width = 820;
        manager.Height = 562;
        CheckRender(manager, "compact");
        library.SelectedIndex = 0;
        Pump(200);
        Click(manager, "选用此编成");
    }
}
