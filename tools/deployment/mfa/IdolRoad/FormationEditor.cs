using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Newtonsoft.Json.Linq;
using SukiUI.Controls;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal sealed class FormationEditor : SukiWindow
{
    private readonly bool _copy;
    private readonly Func<string, JObject, Task<string?>> _submit;
    private readonly HashSet<string> _usedNames;
    private readonly JObject _original;
    private readonly TextBox _name = new() { MaxLength = 96 };
    private readonly TextBlock _error = Text("", 13);
    private readonly ListBox _list = new();
    private readonly StackPanel _details = new() { Spacing = 10 };
    private readonly Dictionary<string, JObject> _catalog;
    private readonly List<JObject> _forms;
    private readonly JArray _cards;
    private readonly int _basics;
    private readonly List<ComboBox> _items = new();
    private readonly List<NumericUpDown> _numbers = new();
    private readonly Dictionary<string, JObject> _itemsById;
    private string DeckName => _name.Text?.Trim() ?? "";
    private JObject Document { get; }
    private int Editable => _cards.Count - _basics;

    public FormationEditor(JObject deck, Dictionary<string, JObject> cards, Dictionary<string, JObject> items, bool copy,
        HashSet<string> usedNames, Func<string, JObject, Task<string?>> submit)
    {
        _copy = copy;
        _submit = submit;
        _usedNames = usedNames;
        _original = (JObject)deck["document"]!;
        Document = (JObject)_original.DeepClone();
        _cards = (JArray)Document["produce_cards"]!;
        _catalog = cards;
        _itemsById = items;
        _basics = deck.Value<int>("basics");
        Title = copy ? "另存为新编成" : "编辑编成";
        Width = 950;
        Height = 725;
        MinWidth = 800;
        MinHeight = 560;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        var sourceName = deck.Value<string>("name")!;
        var suggested = copy ? sourceName + " 副本" : sourceName;
        for (int suffix = 2; usedNames.Contains(suggested); suffix++)
            suggested = $"{sourceName} 副本 {suffix}";
        _name.Text = suggested;
        bool Eligible(JObject row) => !row.Value<bool>("hidden")
            && (row.Value<string>("plan") == "ProducePlanType_Common" || row.Value<string>("plan") == deck.Value<string>("plan"));
        _forms = cards.Values.Where(row => Eligible(row) || _cards.Any(c => CardKey(c) == CardKey(row)))
            .OrderBy(row => row.Value<string>("name")).ToList();
        var bonus = Document["score_bonus_permils"]!;
        var fields = Columns("*,*,*,*,*",
            Number("Vo  %", bonus.Value<int>("1") / 10m, true),
            Number("Da  %", bonus.Value<int>("2") / 10m, true),
            Number("Vi  %", bonus.Value<int>("3") / 10m, true),
            Number("初始体力", Document.Value<int>("starting_stamina"), false),
            Number("体力上限", Document.Value<int>("max_stamina"), false));
        var itemPanel = new StackPanel { Spacing = 6 };
        var available = items.Values.Where(row => !row.Value<string>("id")!.StartsWith("pitem_tower_")
            && (Eligible(row) || Document["produce_item_ids"]!.Values<string>().Contains(row.Value<string>("id"))))
            .OrderBy(row => row.Value<string>("name")).ToList();
        var keys = Document["produce_item_ids"]!.Values<string>().Where(id => !id!.StartsWith("pitem_tower_")).ToList();
        for (int i = 0; i < Math.Max(4, keys.Count); i++)
        {
            var item = new ComboBox { HorizontalAlignment = HorizontalAlignment.Stretch };
            var values = new List<ComboBoxItem> { new() { Content = "未设置" } };
            values.AddRange(available.Select(row => new ComboBoxItem
            {
                Content = row.Value<string>("name"), Tag = row.Value<string>("id")
            }));
            item.ItemsSource = values;
            item.SelectedIndex = i < keys.Count ? values.FindIndex(v => (string?)v.Tag == keys[i]) : 0;
            _items.Add(item);
            itemPanel.Children.Add(Columns("70,*", Text($"P 道具 {i + 1}", 13), item));
        }
        _list.SelectionChanged += (_, _) => ShowCard();
        var controls = Row(Button("上移", () => Move(-1)), Button("下移", () => Move(1)),
            Button("复制卡", Duplicate), Button("移除", Remove));
        var left = Panel(Rows("Auto,*,Auto", Text("技能卡与牌序", 15, true), _list, controls));
        var right = Panel(new ScrollViewer { Content = Rows("Auto,Auto,Auto", _details,
            Text("回忆道具", 15, true), itemPanel) });
        var save = Button(copy ? "另存为" : "保存修改", () => _ = Save(), true);
        var footer = Columns("*,Auto", _error, Row(Button("取消", () => Close(false)), save));
        var layout = Rows("Auto,Auto,*,Auto", Columns("72,*", Text("编成名称"), _name), fields,
            Columns("350,*", left, right), footer);
        layout.Margin = new Thickness(20, 12, 20, 16);
        Content = layout;
        Closing += (_, args) =>
        {
            if (!IsEnabled) args.Cancel = true;
        };
        Fill(0);
    }

    private Control Number(string label, decimal value, bool percent)
    {
        var box = new NumericUpDown
        {
            Minimum = percent ? 0.1m : 1, Maximum = percent ? 99999 : 999,
            Increment = percent ? .1m : 1, Value = value, FormatString = percent ? "0.#" : "0",
            HorizontalAlignment = HorizontalAlignment.Stretch
        };
        _numbers.Add(box);
        return new StackPanel { Spacing = 3, Children = { Text(label, 12, muted: true), box } };
    }

    private void Fill(int selected)
    {
        _list.ItemsSource = _cards.Select((row, i) =>
        {
            var name = _catalog[CardKey(row)].Value<string>("name");
            var tag = i >= Editable ? "   ·   基础卡" : "";
            return $"{i + 1:00}    {name}{tag}";
        }).ToList();
        _list.SelectedIndex = selected;
        _list.ScrollIntoView(selected);
        ShowCard();
    }

    private void Move(int offset)
    {
        int index = _list.SelectedIndex;
        int next = index + offset;
        if (index < 0 || index >= Editable || next < 0 || next >= Editable) return;
        var token = _cards[index];
        _cards.RemoveAt(index);
        _cards.Insert(next, token);
        Fill(next);
    }

    private void Remove()
    {
        int index = _list.SelectedIndex;
        if (index < 0 || index >= Editable || Editable <= 1) return;
        _cards.RemoveAt(index);
        Fill(Math.Min(index, Editable - 1));
    }

    private void Duplicate()
    {
        int index = _list.SelectedIndex;
        if (index < 0 || index >= Editable || _cards.Count >= 64) return;
        _cards.Insert(index + 1, _cards[index].DeepClone());
        Fill(index + 1);
    }

    private void ShowCard()
    {
        _details.Children.Clear();
        int index = _list.SelectedIndex;
        if (index < 0 || index >= _cards.Count) return;
        var card = (JObject)_cards[index];
        var definition = _catalog[CardKey(card)];
        _details.Children.Add(Text($"第 {index + 1} 张  ·  技能卡与强化", 15, true));
        if (index >= Editable)
        {
            _details.Children.Add(Text("基础卡由主回忆确定，不能在此修改。", muted: true));
            return;
        }
        var picker = new ComboBox
        {
            ItemsSource = _forms.Select(row => row.Value<string>("name")).ToList(),
            SelectedIndex = _forms.IndexOf(definition),
            HorizontalAlignment = HorizontalAlignment.Stretch
        };
        picker.SelectionChanged += (_, _) =>
        {
            if (picker.SelectedIndex < 0) return;
            var target = _forms[picker.SelectedIndex];
            if (CardKey(target) == CardKey(card)) return;
            _cards[index] = new JObject { ["id"] = target["id"], ["upgrade_count"] = target["grade"] };
            Fill(index);
        };
        _details.Children.Add(picker);
        _details.Children.Add(Text("定制等级  ·  0 表示不启用", 13, muted: true));
        var choices = definition["choices"]!.Children<JObject>().ToList();
        if (choices.Count == 0) _details.Children.Add(Text("此卡没有定制分支", 13, muted: true));
        foreach (var choice in choices)
        {
            var id = choice.Value<string>("id");
            var current = card["customizes"]?.FirstOrDefault(entry => entry.Value<string>("id") == id);
            var level = new NumericUpDown
            {
                Minimum = 0, Maximum = choice.Value<int>("maximum"), Increment = 1, FormatString = "0",
                Value = current?.Value<int>("customize_count") ?? 0
            };
            level.ValueChanged += (_, _) =>
            {
                var values = (JArray?)card["customizes"] ?? new JArray();
                var old = values.FirstOrDefault(entry => entry.Value<string>("id") == id);
                old?.Remove();
                if (level.Value is decimal value && value > 0)
                    values.Add(new JObject { ["id"] = id, ["customize_count"] = (int)value });
                if (values.Count > 0) card["customizes"] = values;
                else card.Remove("customizes");
            };
            _details.Children.Add(Columns("*,125", Text(choice.Value<string>("name")!), level));
        }
    }

    private async Task Save()
    {
        if (_usedNames.Contains(DeckName))
        {
            _error.Text = "名称已存在，请更换名称。";
            return;
        }
        if (string.IsNullOrWhiteSpace(DeckName) || _numbers.Any(n => !n.Value.HasValue) || _items.Any(item => item.SelectedIndex < 0))
        {
            _error.Text = "请检查编成名、属性和 P 道具。";
            return;
        }
        var numbers = _numbers.Select(n => n.Value!.Value).ToArray();
        if (numbers[3] > numbers[4] || numbers.Skip(3).Any(value => value != decimal.Truncate(value)))
        {
            _error.Text = "体力必须为整数，初始体力不能超过上限。";
            return;
        }
        for (int i = 0; i < 3; i++) Document["score_bonus_permils"]![(i + 1).ToString()] = (int)decimal.Round(numbers[i] * 10);
        Document["starting_stamina"] = (int)numbers[3];
        Document["max_stamina"] = (int)numbers[4];
        var newItems = _items.Select(item => ((ComboBoxItem)item.SelectedItem!).Tag as string)
            .Where(id => id != null && _itemsById.ContainsKey(id)).ToList();
        var originalItems = _original["produce_item_ids"]!.Values<string>().ToList();
        var memories = originalItems.Where(id => !id!.StartsWith("pitem_tower_"));
        // Imported decks can interleave fixed and memory items. A rename must
        // not change the order used in their fingerprint.
        Document["produce_item_ids"] = memories.SequenceEqual(newItems)
            ? _original["produce_item_ids"]!.DeepClone()
            : JArray.FromObject(newItems.Concat(originalItems.Where(id => id!.StartsWith("pitem_tower_"))));
        if (!_copy && !JToken.DeepEquals(Document, _original)
            && !await Confirm(this, "修改编成内容后，原种子和最高分纪录将失效。是否保存？", "保存修改")) return;
        _error.Text = "正在校验并保存编成…";
        IsEnabled = false;
        string? error;
        try
        {
            error = await _submit(DeckName, Document);
        }
        finally
        {
            IsEnabled = true;
        }
        if (error == null) Close(true);
        else _error.Text = error;
    }

    internal static async Task<bool> Confirm(Window owner, string message, string action)
    {
        using var dialog = new SukiWindow
        {
            Title = "确认操作", Width = 430, Height = 220, CanResize = false,
            WindowStartupLocation = WindowStartupLocation.CenterOwner
        };
        var content = Rows("*,Auto", Text(message, 15, true), Row(
            Button("取消", () => dialog.Close(false)), Button(action, () => dialog.Close(true), true)));
        content.Margin = new Thickness(22);
        dialog.Content = content;
        return await dialog.ShowDialog<bool>(owner);
    }
}
