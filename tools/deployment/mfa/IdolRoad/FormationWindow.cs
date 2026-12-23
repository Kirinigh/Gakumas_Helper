using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Platform.Storage;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Newtonsoft.Json.Linq;
using SukiUI.Controls;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal sealed partial class FormationWindow : SukiWindow
{
    private readonly FormationClient _client;
    private readonly ListBox _list = new() { Name = "FormationList" };
    private readonly ContentControl _detail = new() { HorizontalContentAlignment = HorizontalAlignment.Stretch, VerticalContentAlignment = VerticalAlignment.Stretch };
    private readonly TextBlock _status = Text("", 13);
    private readonly TextBlock _active = Text("", 13, muted: true);
    private readonly TextBox _filter = new() { Watermark = "查找编成、偶像或楼层", Name = "FormationFilter" };
    private readonly Dictionary<string, Bitmap> _pictures = new();
    private readonly DispatcherTimer _timer = new() { Interval = TimeSpan.FromMinutes(1) };
    private readonly int _pinned;
    private JObject _state = new();
    private bool _busy;
    private bool _closed;
    private readonly string _art;
    private readonly string _bundledArt = Path.Combine(AppPaths.InstallRoot, "data", "idol_road", "card-art");
    private Dictionary<string, string>? _artAliases;
    private readonly Grid _layout;
    private List<JObject> _decks = new();
    internal Dictionary<string, JObject> Cards { get; private set; } = new();
    internal Dictionary<string, JObject> Items { get; private set; } = new();
    internal int? Target { get; private set; }
    internal bool PrepareScan { get; private set; }

    private int Active => _state.Value<int?>("active") ?? 0;
    private JObject? Selected => (_list.SelectedItem as ListBoxItem)?.Tag as JObject;
    private int VisibleId => Selected?.Value<int>("id") ?? 0;

    internal FormationWindow(int profile, int pinned, bool canScan)
    {
        Title = "编成管理";
        Width = 1080;
        Height = 796;
        MinWidth = 820;
        MinHeight = 562;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        _pinned = pinned;
        _client = new FormationClient(profile);
        _art = Path.Combine(AppPaths.InstallRoot, ".local", "card-art");
        var pictures = Path.Combine(AppPaths.InstallRoot, ".local", "card-art.txt");
        try
        {
            if (File.Exists(pictures))
            {
                var path = File.ReadAllText(pictures).Trim();
                if (Path.IsPathFullyQualified(path) && !path.StartsWith(@"\\") && Directory.Exists(path)) _art = path;
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            LoggerHelper.Warning($"无法读取本地卡图配置，使用默认目录。{error.Message}");
        }
        var scan = Button("识别新编成", () =>
        {
            PrepareScan = true;
            Close();
        });
        scan.IsVisible = canScan;
        ToolTip.SetTip(scan, "关闭管理窗口，并单独运行一次编成识别。不会开始挑战。");
        var top = Columns("*,Auto",
            Row(Text("偶像之路", 22, true), Text($"档案 {profile}", 14, muted: true)),
            Row(Button("导入编成", () => _ = Import()), Button("刷新", () => _ = Reload()), scan));
        var clear = Button("取消选用", () => _ = ClearSelection());
        clear.Padding = new Thickness(6);
        var heading = Columns("*,Auto", Text("我的编成", 16, true), Text("拖动排序", 12, muted: true));
        var left = Panel(Rows("Auto,Auto,*,Auto", heading, _filter, _list,
            Columns("*,Auto", _active, clear)));
        _layout = Rows("Auto,*,Auto", top, Columns("248,*", left, _detail),
            Columns("*,Auto", _status, Button("返回助手", Close)));
        _layout.Margin = new Thickness(20, 10, 20, 16);
        Content = new Grid { Children = { _layout, _dragLayer } };
        EnableReorder();
        _list.SelectionChanged += (_, _) => ShowDetails();
        _list.DoubleTapped += (_, args) =>
        {
            if (!_dragging && args.Source is Control child && child.FindAncestorOfType<ListBoxItem>() is not null)
                _ = SelectDeck();
        };
        _filter.TextChanged += (_, _) => Filter(VisibleId);
        KeyDown += (_, args) =>
        {
            if (args.Key != Key.Escape || _busy) return;
            if (_dragging) ResetDrag();
            else Close();
        };
        Opened += async (_, _) =>
        {
            await Reload();
            if (!_closed) _timer.Start();
        };
        _timer.Tick += (_, _) =>
        {
            var day = DateTime.UtcNow.AddHours(4).ToString("yyyy-MM-dd");
            if (!_busy && day != _state.Value<string>("day")) _ = Reload();
        };
        Closed += (_, _) =>
        {
            _closed = true;
            ResetDrag();
            _timer.Stop();
            _client.Dispose();
            foreach (var picture in _pictures.Values) picture.Dispose();
        };
    }

    private async Task<bool> Reload(string action = "refresh", JObject? deck = null, string? name = null,
        JObject? document = null, string? path = null, int[]? ordered = null)
    {
        if (_busy || _closed) return false;
        _busy = true;
        _layout.IsEnabled = false;
        _status.Text = "正在读取本地编成…";
        int focus = VisibleId;
        try
        {
            bool opening = Cards.Count == 0;
            var previous = ordered == null ? null : _decks.Select(item => item.Value<int>("id")).ToArray();
            var state = await _client.Request(opening ? "open" : action, deck, name, document, path, previous, ordered);
            if (_closed) return false;
            if (opening)
            {
                Cards = state["cards"]!.Children<JObject>().ToDictionary(CardKey);
                Items = state["items"]!.Children<JObject>().ToDictionary(row => row.Value<string>("id")!);
            }
            _state = state;
            _decks = state["decks"]!.Children<JObject>().ToList();
            if (action == "select") Target = Active;
            if (action == "unselect" || (action == "delete" && deck?.Value<int>("id") == (Target ?? _pinned)))
                Target = 0;
            if (action == "copy" || action == "import") _filter.Text = "";
            if (opening || focus == 0) focus = _pinned > 0 ? _pinned : Active;
            Filter(state.Value<int?>("focus") ?? focus);
            if (ordered != null && _list.SelectedIndex >= 0) _list.ScrollIntoView(_list.SelectedIndex);
            _status.Text = $"{_decks.Count} 份编成    ·    游戏日 {state["day"]}    ·    北京时间 04:00 更新";
            if (action is "select" or "unselect") Close();
            return true;
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or System.ComponentModel.Win32Exception
                                     or Newtonsoft.Json.JsonException or OperationCanceledException or ArgumentException)
        {
            if (_closed) return false;
            _status.Text = error is OperationCanceledException ? "读取编成超时，请刷新重试。" : error.Message;
            if (error is not InvalidOperationException) _client.Dispose();
            return false;
        }
        finally
        {
            _busy = false;
            if (!_closed) _layout.IsEnabled = true;
        }
    }

    private void Filter(int focus)
    {
        ResetDrag();
        var query = _filter.Text?.Trim() ?? "";
        var rows = new List<ListBoxItem>();
        foreach (var deck in _decks)
        {
            var id = deck.Value<int>("id");
            var doc = deck["document"]!;
            int number = deck.Value<int>("number");
            var subtitle = $"{deck["idol"]} · {doc["layer"]} 层";
            var searchable = $"#{number} {deck["name"]} {subtitle}";
            if (!searchable.Contains(query, StringComparison.OrdinalIgnoreCase)) continue;
            var title = Text((id == Active ? "✓  " : "") + deck.Value<string>("name"), 14, true);
            title.TextTrimming = TextTrimming.CharacterEllipsis;
            title.MaxLines = 2;
            rows.Add(new FormationRow(deck, title, subtitle));
        }
        var active = _decks.FirstOrDefault(deck => deck.Value<int>("id") == Active);
        _active.Text = active == null ? "未选用" : $"选用中  #{active["number"]}";
        _list.ItemsSource = rows;
        _list.SelectedItem = rows.FirstOrDefault(item => ((JObject)item.Tag!).Value<int>("id") == focus) ?? rows.FirstOrDefault();
        ShowDetails();
    }

    private Dictionary<string, string> ReadArtAliases()
    {
        var path = Path.Combine(_bundledArt, "aliases.json");
        try
        {
            if (File.Exists(path))
                return Newtonsoft.Json.JsonConvert.DeserializeObject<Dictionary<string, string>>(File.ReadAllText(path)) ?? new();
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or Newtonsoft.Json.JsonException)
        {
            LoggerHelper.Warning($"无法读取随包卡图别名，仍可使用同名图片。{error.Message}");
        }
        return new();
    }

    private Bitmap? ReadPicture(string folder, string asset)
    {
        if (string.IsNullOrEmpty(asset) || asset.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0) return null;
        var path = Path.Combine(folder, asset + ".png");
        if (_pictures.TryGetValue(path, out var picture)) return picture;
        if (!File.Exists(path)) return null;
        try
        {
            using var file = File.OpenRead(path);
            return _pictures[path] = Bitmap.DecodeToWidth(file, 72);
        }
        // Avalonia.Skia 11.3.12 can throw NullReferenceException in DecodeToWidth on an empty or unreadable file.
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or ArgumentException
                                      or InvalidOperationException or NullReferenceException)
        {
            LoggerHelper.Warning($"无法读取卡图 {asset}。{error.Message}");
            return null;
        }
    }

    private Control Art(JObject? def, JObject deck)
    {
        var asset = def?.Value<string>("asset");
        if (asset != null)
        {
            if (def!.Value<bool>("character"))
                asset += "-" + deck["document"]!["tower_id"]!.ToString().Split('-').Last();
            // Personal artwork is keyed by the requested card, even when two bundled images are identical.
            var bitmap = ReadPicture(_art, asset) ?? ReadPicture(_bundledArt, asset);
            if (bitmap == null && (_artAliases ??= ReadArtAliases()).TryGetValue(asset, out var alias))
                bitmap = ReadPicture(_bundledArt, alias);
            if (bitmap != null)
                return new Image { Width = 36, Height = 36, Source = bitmap, Stretch = Stretch.UniformToFill };
        }
        var mental = def?.Value<string>("category") == "MentalSkill";
        var badge = Text(def?.Value<string>("rarity") ?? "—", 11, true);
        badge.HorizontalAlignment = HorizontalAlignment.Center;
        return new Border { Child = badge, Width = 36, Height = 34, CornerRadius = new CornerRadius(6),
            Background = Brush.Parse(mental ? "#24498ADD" : "#28F28B44") };
    }

    private void ShowDetails()
    {
        if (Selected is not { } deck)
        {
            var empty = new StackPanel { Spacing = 10, HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Center };
            empty.Children.Add(Text(_decks.Count == 0 ? "暂无编成" : "没有匹配的编成", 19, true));
            empty.Children.Add(Text(_decks.Count == 0 ? "请先识别新编成，或导入本地编成文件。" : "试试其他名称或楼层。", muted: true));
            _detail.Content = Panel(empty);
            return;
        }
        var doc = (JObject)deck["document"]!;
        var cards = (JArray)doc["produce_cards"]!;
        var bonuses = doc["score_bonus_permils"]!;
        var title = Text(deck.Value<string>("name")!, 19, true);
        title.MaxLines = 2;
        title.TextTrimming = TextTrimming.CharacterEllipsis;
        var sub = Text($"{deck["idol"]}  ·  {deck["title"]}  ·  第 {doc["layer"]} 层  ·  {Mechanic(doc.Value<string>("mechanic"))}", muted: true);
        string Bonus(string key) => $"{bonuses.Value<int>(key) / 10m:0.#}%";
        var stats = Columns("*,*,*,*", Stat("Vo  声乐", Bonus("1")), Stat("Da  舞蹈", Bonus("2")),
            Stat("Vi  视觉", Bonus("3")), Stat("体力", $"{doc["starting_stamina"]} / {doc["max_stamina"]}"));
        string ItemsFor(bool stage) => string.Join("  ·  ", doc["produce_item_ids"]!.Values<string>()
            .Where(id => id!.StartsWith("pitem_tower_", StringComparison.Ordinal) == stage)
            .Select(id => Items.GetValueOrDefault(id!)?.Value<string>("name") ?? id));
        var info = new StackPanel { Spacing = 4, Children =
        {
            Text("P 道具     " + ItemsFor(false), 13),
            Text("关卡道具   " + ItemsFor(true), 13, muted: true)
        }};
        var list = new StackPanel { Spacing = 2 };
        int count = 0;
        var index = 0;
        foreach (var card in cards)
        {
            index++;
            var def = Cards.GetValueOrDefault(CardKey(card));
            var choices = new List<string>();
            foreach (var custom in card["customizes"] ?? new JArray())
            {
                var entry = def?["choices"]?.FirstOrDefault(x => (string?)x["id"] == (string?)custom["id"]);
                choices.Add($"{entry?["name"] ?? custom["id"]} ×{custom["customize_count"]}");
            }
            if (choices.Count > 0) count++;
            var description = index > cards.Count - deck.Value<int>("basics") ? "基础卡" : string.Join("  ·  ", choices);
            var row = Columns("24,38,5*,6*", Text(index.ToString("00"), 12, muted: true), Art(def, deck),
                Text(def?.Value<string>("name") ?? card["id"]!.ToString(), 14, true), Text(description, 13, muted: true));
            row.Margin = new Thickness(0, 3);
            list.Children.Add(row);
        }
        string Result(string goal)
        {
            var best = deck["records"]?[goal];
            return best == null ? "—" : $"{best.Value<int>("score"):N0}  ·  {best["stars"]}★";
        }
        var daily = Panel(Columns("*,*,*", Stat("今日种子", deck.Value<string>("seed") ?? "未锁定"),
            Stat("最高分", Result("score")), Stat("三星优先", Result("stars"))), 12);
        var commands = Columns("Auto,*,Auto", Row(
            Button("编辑", () => _ = Edit(deck, false)),
            Button("另存为", () => _ = Edit(deck, true)),
            Button("删除", () => _ = Delete(deck))), new Border(),
            Button("选用此编成", () => _ = SelectDeck(), true));
        var header = new StackPanel { Spacing = 6, Children = { title, sub } };
        var heading = Columns("*,Auto", Text($"技能卡  ·  {cards.Count} 张", 15, true), Text($"牌序  /  {count} 张定制", 12, muted: true));
        var scrollable = new StackPanel { Spacing = 12, Children = { stats, info, heading, list } };
        var content = Rows("Auto,*,Auto,Auto", header, new ScrollViewer { Content = scrollable }, daily, commands);
        _detail.Content = Panel(content, 18);
    }

    private async Task SelectDeck()
    {
        if (Selected is not { } deck) return;
        await Reload("select", deck);
    }

    private async Task ClearSelection()
    {
        if (_decks.FirstOrDefault(deck => deck.Value<int>("id") == Active) is { } active)
            await Reload("unselect", active);
        else
        {
            Target = 0;
            Close();
        }
    }

    private async Task Edit(JObject deck, bool copy)
    {
        var usedNames = _decks.Where(other => copy || other != deck)
            .Select(other => other.Value<string>("name")!).ToHashSet(StringComparer.Ordinal);
        async Task<string?> Submit(string name, JObject document)
        {
            var saved = await Reload(copy ? "copy" : "save", deck, name, document);
            return saved ? null : _status.Text ?? "保存编成失败，请刷新后重试。";
        }
        using var editor = new FormationEditor(deck, Cards, Items, copy, usedNames, Submit);
        await editor.ShowDialog<bool>(this);
    }

    private async Task Delete(JObject deck)
    {
        if (await FormationEditor.Confirm(this, $"删除「{deck["name"]}」及其全部纪录？", "删除"))
            await Reload("delete", deck);
    }

    private async Task Import()
    {
        var files = await StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
        {
            Title = "导入编成", AllowMultiple = false,
            FileTypeFilter = new[] { new FilePickerFileType("编成文件") { Patterns = new[] { "*.json", "*.sqlite3" } } }
        });
        if (files.FirstOrDefault()?.TryGetLocalPath() is { } path) await Reload("import", path: path);
    }
}
