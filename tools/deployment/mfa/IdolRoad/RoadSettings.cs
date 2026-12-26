using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Templates;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.VisualTree;
using MFAAvalonia.Extensions.MaaFW;
using Newtonsoft.Json.Linq;
using static MFAAvalonia.Helper.RoadView;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;
using Input = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceOptionInput;

namespace MFAAvalonia.Helper;

/// <summary>Preserve Maa's numeric task values while displaying the current local library.</summary>
internal sealed class RoadSettings : StackPanel
{
    private sealed record Entry(int Id, string Label, int Layer = 0)
    {
        public override string ToString() => Label;
    }

    private readonly ComboBox _layers = Picker("RoadLayer");
    private readonly ComboBox _decks = Picker("RoadDeck");
    private readonly TextBlock _message = Text("", 12, muted: true);
    private readonly Action _save;
    private readonly Dictionary<string, string?> _values;
    private int _refresh;
    private bool _settingItems;
    internal Expander Advanced { get; }
    internal List<Control> SearchFields { get; } = new();

    public RoadSettings(Option option, MaaInterface.MaaInterfaceOption definition, Control header,
        Func<Input, string, Control> inputRow, Action save, Action<Control> bind)
    {
        _save = save;
        _values = option.Data!;
        var inputs = definition.Inputs!.ToDictionary(i => i.Name!);
        foreach (var (key, input) in inputs)
        {
            if (_values.GetValueOrDefault(key) == null) _values[key] = input.Default;
        }
        Margin = new Thickness(10, 3);
        Spacing = 6;
        Children.Add(header);
        bind(_layers);
        bind(_decks);
        _message.IsVisible = false;
        var manage = Button("编成管理", () => _ = Manage());
        manage.Name = "RoadManage";
        manage.Padding = new Thickness(10, 6);
        bind(manage);
        Children.Add(Columns("Auto,*", Text("指定楼层"), _layers));
        Children.Add(Columns("*,Auto", Text("编成编号"), manage));
        Children.Add(_decks);
        Children.Add(_message);
        foreach (var key in new[] { "road_seconds", "road_threads" })
        {
            var row = inputRow(inputs[key], _values[key]!);
            SearchFields.Add(row);
            Children.Add(row);
        }
        var profile = new NumericUpDown
        {
            Name = "RoadProfile", Minimum = 1, Maximum = 999999, Increment = 1, FormatString = "0",
            Value = Number("road_profile"), HorizontalAlignment = HorizontalAlignment.Stretch
        };
        bind(profile);
        var opening = OpeningSettings(bind);
        SearchFields.Add(opening);
        Advanced = new Expander
        {
            Name = "RoadAdvanced", Header = "高级设置", IsExpanded = false,
            Margin = new Thickness(10, 3), HorizontalAlignment = HorizontalAlignment.Stretch,
            HorizontalContentAlignment = HorizontalAlignment.Stretch,
            Content = new StackPanel
            {
                Spacing = 6, Margin = new Thickness(8),
                Children =
                {
                    opening,
                    Columns("Auto,*", Text("本地档案编号", 13), profile),
                    Text("同一账号使用同一编号。切换档案会重置编成选择。", 12, muted: true)
                }
            }
        };
        RefreshHeader();
        Advanced.PropertyChanged += async (_, args) =>
        {
            if (args.Property != Expander.IsExpandedProperty || !Advanced.IsExpanded) return;
            await Task.Delay(300);
            if (Advanced.IsExpanded && profile.IsAttachedToVisualTree()) profile.BringIntoView();
        };
        profile.ValueChanged += async (_, _) =>
        {
            if (profile.Value is not decimal value || value != decimal.Truncate(value)
                || value < 1 || value > 999999 || (int)value == Number("road_profile")) return;
            SetNumber("road_profile", (int)value);
            SetNumber("road_deck", 0);
            _save();
            RefreshHeader();
            SetItems(_decks, [new Entry(0, "自动匹配")], 0);
            await Reload(debounce: true);
        };
        _layers.SelectionChanged += (_, _) => Select(_layers, "road_layer");
        _decks.SelectionChanged += (_, _) => Select(_decks, "road_deck");
        SetItems(_layers, [new Entry(0, "当前楼层")], Number("road_layer"));
        SetItems(_decks, [new Entry(0, "自动匹配")], Number("road_deck"));
        AttachedToVisualTree += async (_, _) => await Reload();
        DetachedFromVisualTree += (_, _) => _refresh++;
        // A scan can add a deck while the task panel is disabled.
        _decks.PropertyChanged += async (_, args) =>
        {
            if (args.Property == IsEnabledProperty && _decks.IsEnabled && this.IsAttachedToVisualTree())
                await Reload();
        };
    }

    private Control OpeningSettings(Action<Control> bind)
    {
        const string field = "road_opening";
        (string Key, string Label, string Hint)[] choices =
        [
            ("deep", "四层搜索（推荐）", "更充分地学习高分走法，不同起点可能找到相似的路线。"),
            ("mixed", "三、四层各半", "多次搜索得到相似路线时可试。走法可能更多，同样时间内最高分也可能降低。"),
            ("legacy", "沿用旧版", "每四个任务中一个用三层，三个用二层。只恢复整局搜索配比，不保证重现旧分数。")
        ];
        var picker = new ComboBox
        {
            Name = "RoadOpening",
            ItemsSource = choices.Select(choice => choice.Label).ToArray(),
            SelectedIndex = Array.FindIndex(choices, choice => choice.Key == _values.GetValueOrDefault(field)),
            HorizontalAlignment = HorizontalAlignment.Stretch
        };
        bind(picker);
        var hint = Text("", 12, muted: true);
        void Refresh() => hint.Text = picker.SelectedIndex < 0
            ? "请选择主搜方式。" : choices[picker.SelectedIndex].Hint;
        Refresh();
        picker.SelectionChanged += (_, _) =>
        {
            if (picker.SelectedIndex < 0) return;
            Refresh();
            var key = choices[picker.SelectedIndex].Key;
            if (key == _values.GetValueOrDefault(field)) return;
            _values[field] = key;
            _save();
        };
        return new StackPanel
        {
            Spacing = 5,
            Children =
            {
                Text("主搜方式", 13), picker, hint,
                Text("只影响整局搜索。切换方式无需重新锁种，同一目标下保留今日高分。", 12, muted: true)
            }
        };
    }

    private void RefreshHeader()
    {
        int profile = Number("road_profile");
        Advanced.Header = profile == 1 ? "高级设置" : $"高级设置   ·   档案 {profile}";
    }

    private static ComboBox Picker(string name) => new()
    {
        Name = name,
        HorizontalAlignment = HorizontalAlignment.Stretch,
        HorizontalContentAlignment = HorizontalAlignment.Stretch,
        MaxDropDownHeight = 330,
        ItemTemplate = new FuncDataTemplate<Entry>((entry, _) =>
        {
            // Avalonia clears SelectedItem before replacing the archive list.
            if (entry == null) return new TextBlock();
            var label = new TextBlock { Text = entry.Label, TextTrimming = TextTrimming.CharacterEllipsis };
            ToolTip.SetTip(label, entry.Label);
            return label;
        }),
        Margin = new Thickness(0, 2, 0, 2)
    };

    private int Number(string key) => int.TryParse(_values[key], out var number) ? number : 0;

    private void SetNumber(string key, int value) => _values[key] = value.ToString(CultureInfo.InvariantCulture);

    private void SetItems(ComboBox picker, List<Entry> options, int selected)
    {
        _settingItems = true;
        try
        {
            if (options.All(item => item.Id != selected))
            {
                var missing = picker == _decks ? "指定编成未载入" : $"第 {selected} 层";
                options.Add(new Entry(selected, missing));
            }
            picker.ItemsSource = options;
            picker.SelectedItem = options.Single(item => item.Id == selected);
        }
        finally
        {
            _settingItems = false;
        }
    }

    private void Select(ComboBox picker, string key)
    {
        if (_settingItems || picker.SelectedItem is not Entry entry || Number(key) == entry.Id) return;
        SetNumber(key, entry.Id);
        _save();
        CheckLayer();
    }

    private void CheckLayer()
    {
        int layer = Number("road_layer");
        var deck = _decks.SelectedItem as Entry;
        if (deck is { Id: > 0, Layer: 0 })
            Message("指定编成不在当前档案中，请重新选择。");
        else if (deck is { Layer: > 0 } && layer != 0 && layer != deck.Layer)
            Message($"此编成用于第 {deck.Layer} 层，请核对指定楼层。");
        else
            Message("");
    }

    private void Message(string text)
    {
        _message.Text = text;
        _message.IsVisible = !string.IsNullOrEmpty(text);
    }

    private async Task Reload(bool debounce = false)
    {
        int version = ++_refresh;
        int profile = Number("road_profile");
        if (debounce)
        {
            await Task.Delay(350);
            if (version != _refresh) return;
        }
        try
        {
            Message("正在读取编成…");
            var data = await Task.Run(async () =>
            {
                using var client = new FormationClient(profile);
                return await client.Request("choices");
            });
            if (version != _refresh) return;
            var levels = new List<Entry> { new(0, "当前楼层") };
            levels.AddRange(data["layers"]!.Values<int>().Select(layer => new Entry(layer, $"第 {layer} 层")));
            var rows = data["decks"]!.Children<JObject>().ToList();
            var activeId = data.Value<int?>("active");
            var selected = rows.FirstOrDefault(row => row.Value<int>("id") == activeId);
            var automatic = selected == null ? "自动匹配" : $"自动匹配   ·   已选 #{selected["number"]}";
            var decks = new List<Entry> { new(0, automatic) };
            foreach (var row in rows)
            {
                int id = row.Value<int>("id");
                int layer = row.Value<int>("layer");
                var name = row.Value<string>("name")!;
                var label = name.EndsWith($"{layer}F", StringComparison.Ordinal) ? name : $"{layer} 层   ·   {name}";
                decks.Add(new Entry(id, $"#{row["number"]}   {label}", layer));
            }
            SetItems(_layers, levels, Number("road_layer"));
            SetItems(_decks, decks, Number("road_deck"));
            CheckLayer();
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or System.ComponentModel.Win32Exception
                                      or Newtonsoft.Json.JsonException or OperationCanceledException or ArgumentException)
        {
            if (version == _refresh) Message($"读取编成失败，{error.Message}");
        }
    }

    private async Task Manage()
    {
        if (TopLevel.GetTopLevel(this) is not Window owner) return;
        var scan = this.GetVisualAncestors().OfType<StackPanel>()
            .Select(parent => parent.Tag).OfType<RoadControls.ScanRequest>().FirstOrDefault();
        using var window = new FormationWindow(Number("road_profile"), Number("road_deck"), scan != null);
        await window.ShowDialog(owner);
        if (window.Target is int id)
        {
            SetNumber("road_deck", id);
            _save();
        }
        if (window.PrepareScan && scan != null)
        {
            SetNumber("road_deck", 0);
            _save();
            scan.Run();
        }
        await Reload();
    }
}
