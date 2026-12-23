// Build-time probe only. Load the packaged DLL, never a second compilation of FormationWindow.
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Media.Imaging;
using Avalonia.Themes.Fluent;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Newtonsoft.Json.Linq;
using SukiUI;

internal sealed class ArtApp : Application
{
    public override void Initialize()
    {
        Styles.Add(new FluentTheme());
        Styles.Add(new SukiTheme { ThemeColor = SukiUI.Enums.SukiColor.Blue });
    }
}

internal static class Program
{
    const BindingFlags Instance = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;

    static void Main(string[] args)
    {
        if (args.Length != 4)
            throw new ArgumentException("Expected package root, Avalonia.Headless DLL, catalog and output frame.");
        var root = Path.GetFullPath(args[0]);
        if (Path.Exists(Path.Combine(root, ".local")))
            throw new InvalidOperationException("A clean package without personal files is required.");
        AppContext.SetData("APP_CONTEXT_BASE_DIRECTORY", root + Path.DirectorySeparatorChar);
        AssemblyLoadContext.Default.Resolving += (ctx, name) =>
        {
            var path = name.Name == "Avalonia.Headless" ? args[1] : Path.Combine(root, "libs", name.Name + ".dll");
            return File.Exists(path) ? ctx.LoadFromAssemblyPath(path) : null;
        };
        Check(root, args[2], args[3]);
    }

    // Do not resolve Avalonia until the package-only resolver has been installed.
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Check(string root, string catalog, string frame)
    {
        AppBuilder.Configure<ArtApp>().UseSkia()
            .UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false }).SetupWithoutStarting();
        var path = Path.Combine(root, "libs", "MFAAvalonia.Core.dll");
        var assembly = AssemblyLoadContext.Default.LoadFromAssemblyPath(path);
        if (!Path.TrimEndingDirectorySeparator(AppContext.BaseDirectory).Equals(root, StringComparison.OrdinalIgnoreCase)
            || !assembly.Location.Equals(path, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Unexpected application or component location.");
        var type = assembly.GetType("MFAAvalonia.Helper.FormationWindow", true)!;
        var art = type.GetMethod("Art", Instance) ?? throw new MissingMethodException("FormationWindow.Art");
        var input = JObject.Parse(File.ReadAllText(catalog));
        var cards = input["cards"]!.Children<JObject>().ToDictionary(CardKey);
        var names = input["physical"]!.ToObject<Dictionary<string, string>>()!;
        var roles = input["towers"]!.Values<string>().ToList();
        var decoded = new Dictionary<Bitmap, string>(ReferenceEqualityComparer.Instance);
        var covered = new HashSet<string>();
        // Opening the window runs the archive worker. Build the same detail panel
        // using the production view and controls without ever firing Opened.
        var window = (Window)Activator.CreateInstance(type, Instance, null, [1, 1, false], null)!;
        type.GetProperty("Cards", Instance)!.SetValue(window, cards);
        int slots = 0, displayed = 0;
        var regions = new JArray();
        foreach (var tower in roles)
        {
            var deck = Sample(tower!, cards.Values, names);
            string Name(JObject c) => c.Value<string>("asset")! +
                (c.Value<bool>("character") ? "-" + tower!.Split('-').Last() : "");

            void Verify(Control control, JObject definition)
            {
                var key = Name(definition);
                if (control is not Image { Source: Bitmap bitmap, IsVisible: true, Width: 36, Height: 36 })
                    throw new InvalidDataException($"Missing thumbnail for {tower} / {CardKey(definition)} / {key}");
                var expected = names[key];
                if (decoded.TryGetValue(bitmap, out var previous))
                {
                    if (previous != expected)
                        throw new InvalidDataException($"Wrong cached thumbnail for {key}: {previous}");
                }
                else
                {
                    using var file = File.OpenRead(Path.Combine(root, "data", "idol_road", "card-art", expected + ".png"));
                    using var reference = Bitmap.DecodeToWidth(file, 72);
                    using var actual = new MemoryStream();
                    using var wanted = new MemoryStream();
                    bitmap.Save(actual);
                    reference.Save(wanted);
                    if (bitmap.PixelSize != new PixelSize(72, 72) ||
                        !actual.ToArray().AsSpan().SequenceEqual(wanted.ToArray()))
                        throw new InvalidDataException($"Wrong image for {key} / {expected}");
                    decoded.Add(bitmap, expected);
                }
                covered.Add(key);
            }

            foreach (var card in cards.Values)
            {
                Verify((Control)art.Invoke(window, [card, deck])!, card);
                slots++;
            }
            type.GetField("_decks", Instance)!.SetValue(window, new List<JObject> { deck });
            type.GetMethod("Filter", Instance)!.Invoke(window, [1]);
            var detail = (ContentControl)type.GetField("_detail", Instance)!.GetValue(window)!;
            var content = (Control?)detail.Content ?? throw new InvalidDataException("No formation detail");
            detail.Content = null;
            var host = new Window { Width = 800, Height = 780, Content = content };
            host.Show();
            for (int i = 0; i < 3; i++)
            {
                Dispatcher.UIThread.RunJobs();
                AvaloniaHeadlessPlatform.ForceRenderTimerTick();
            }
            using var rendered = host.CaptureRenderedFrame() ?? throw new InvalidDataException("No rendered frame");
            var shot = frame + "." + regions.Count + ".png";
            rendered.Save(shot);
            var crops = new JArray();
            var rows = content.GetVisualDescendants().OfType<Grid>()
                .Where(g => g.Children.Count == 4 && g.Children[1] is Image { Width: 36, Height: 36 }).ToList();
            var picks = deck["document"]!["produce_cards"]!.Children<JObject>().ToList();
            if (rows.Count != picks.Count) throw new InvalidDataException($"Incomplete visible rows for {tower}");
            for (int i = 0; i < rows.Count; i++)
            {
                var image = rows[i].Children[1];
                var definition = cards[CardKey(picks[i])];
                var origin = image.TranslatePoint(default, host);
                if (rows[i].Children[2] is not TextBlock title || title.Text != definition.Value<string>("name")
                    || !image.IsEffectivelyVisible || image.Bounds.Width <= 0 || image.Bounds.Height <= 0
                    || origin is not Point p || p.X < 0 || p.Y < 0
                    || p.X + image.Bounds.Width > host.Bounds.Width || p.Y + image.Bounds.Height > host.Bounds.Height)
                    throw new InvalidDataException($"Card name or thumbnail layout mismatch for {tower}, row {i + 1}");
                Verify(image, definition);
                crops.Add(new JObject { ["x"] = (int)Math.Round(p.X), ["y"] = (int)Math.Round(p.Y),
                    ["asset"] = names[Name(definition)] });
                displayed++;
            }
            regions.Add(crops);
            host.Close();
        }
        if (!covered.SetEquals(names.Keys) || slots == 0 || displayed == 0)
            throw new InvalidDataException("Not all required cards were checked");
        File.WriteAllText(frame, regions.ToString());
        Console.WriteLine($"ART_OK {roles.Count} {cards.Count} {slots} {covered.Count} {displayed} {assembly.ManifestModule.ModuleVersionId}");
    }

    static string CardKey(JObject card) => card.Value<string>("id") + ":" +
        (card.Value<int?>("grade") ?? card.Value<int>("upgrade_count"));

    static JObject Sample(string tower, IEnumerable<JObject> cards, Dictionary<string, string> names)
    {
        var picks = new JArray();
        // Include shared and character-specific art, different grades and aliases when present.
        foreach (var card in cards.GroupBy(c =>
        {
            var key = c.Value<string>("asset")! + (c.Value<bool>("character") ? "-" + tower.Split('-').Last() : "");
            return (c.Value<bool>("character"), names[key] != key);
        }).Select(group => group.First()).Concat(cards.GroupBy(c => c.Value<int>("grade")).Select(g => g.First()))
              .DistinctBy(CardKey).Take(6))
            picks.Add(new JObject { ["id"] = card["id"], ["upgrade_count"] = card["grade"] });
        return new JObject {
            ["id"] = 1, ["number"] = 1, ["name"] = tower, ["idol"] = tower, ["title"] = "Preview", ["basics"] = 0,
            ["document"] = new JObject {
                ["tower_id"] = tower, ["layer"] = 1, ["mechanic"] = "exam_review",
                ["max_stamina"] = 40, ["starting_stamina"] = 40,
                ["score_bonus_permils"] = new JObject { ["1"] = 1000, ["2"] = 1000, ["3"] = 1000 },
                ["produce_cards"] = picks, ["produce_item_ids"] = new JArray()
            }
        };
    }
}
