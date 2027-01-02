using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Interactivity;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Styling;
using Avalonia.VisualTree;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper.ValueType;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;
using Definition = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceOption;

namespace MFAAvalonia.Helper;

/// <summary>Use the same task options as the stock controls. Viewing an archive never starts a task.</summary>
internal sealed class ArenaControls : StackPanel
{
    private const string Engine = "竞技场模拟引擎";
    private const string Strategy = "竞技场选敌策略";
    private readonly Option _option;
    private readonly Definition _definition;
    private readonly DragItemViewModel _source;
    private readonly Action<int> _update;
    private readonly Action _save;
    private readonly ContentControl _buttons = new() { HorizontalContentAlignment = HorizontalAlignment.Stretch };
    private readonly TextBlock _hint = Text("", 12, muted: true);
    private readonly StackPanel _preview = new() { Spacing = 6 };
    private Panel? _siblings;
    private ArenaArchive? _archive;
    private string? _error;
    private int _request;
    private bool _expanded;

    internal static bool ReplacesSummary(string? description) =>
        description == ".local/arena-win-rate/own-score-cache-summary.md"
        && MaaProcessor.Interface?.Option?.TryGetValue(Engine, out var engine) == true
        && Supports(new Option { Name = Engine }, engine);

    internal static bool Supports(Option option, Definition definition)
    {
        string[] keys = option.Name switch
        {
            Engine => ["gka", "ris"],
            Strategy => ["first_qualified", "pt_after_three", "expected_pt"],
            _ => []
        };
        return keys.Length > 0 && (option.Index ?? 0) >= 0 && (option.Index ?? 0) < keys.Length
            && definition.Cases != null && definition.Cases.Select(c => c.Name).Order().SequenceEqual(keys.Order());
    }

    internal ArenaControls(Option option, Definition definition, DragItemViewModel source, Control header,
        StackPanel subOptions, Action<int> update, Action save)
    {
        (_option, _definition, _source, _update, _save) = (option, definition, source, update, save);
        Name = option.Name == Engine ? "ArenaEngine" : "ArenaStrategy";
        Margin = new Thickness(10, 5);
        Spacing = 6;
        Children.Add(header);
        Children.Add(_buttons);
        Children.Add(_preview);
        _hint.Name = Name + "Hint";
        Children.Add(_hint);
        Children.Add(subOptions);
        DrawChoices();
        if (option.Name != Engine) return;

        var planner = RoadView.Button(L("阵容试算", "陣容試算"), OpenPlanner);
        planner.Name = "ArenaPlannerOpen";
        planner.HorizontalAlignment = HorizontalAlignment.Stretch;
        Children.Insert(2, planner);

        AttachedToVisualTree += (_, _) =>
        {
            _siblings = Parent as Panel;
            _siblings?.AddHandler(SelectingItemsControl.SelectionChangedEvent, SelectionChanged, handledEventsToo: true);
            _siblings?.AddHandler(ToggleButton.IsCheckedChangedEvent, SelectionChanged, handledEventsToo: true);
            _ = Reload();
        };
        DetachedFromVisualTree += (_, _) =>
        {
            _siblings?.RemoveHandler(SelectingItemsControl.SelectionChangedEvent, SelectionChanged);
            _siblings?.RemoveHandler(ToggleButton.IsCheckedChangedEvent, SelectionChanged);
            _siblings = null;
            _request++;
        };
        PropertyChanged += (_, change) =>
        {
            if (change.Property == IsEnabledProperty && IsEnabled && this.IsAttachedToVisualTree()) _ = Reload();
        };
    }

    private async void OpenPlanner()
    {
        if (TopLevel.GetTopLevel(this) is not Window owner || !IsEffectivelyEnabled || !IsHitTestVisible) return;
        var period = Case("竞技场期数");
        int? season = period?.StartsWith("season-", StringComparison.Ordinal) == true
            && int.TryParse(period.AsSpan(7), out var number) ? number : null;
        IsHitTestVisible = false;
        try
        {
            using var editor = new ArenaPlanner(Selected, season) { Source = _source };
            await editor.ShowDialog(owner);
        }
        finally { IsHitTestVisible = true; }
    }

    private string Selected => _definition.Cases![_option.Index ?? 0].Name!;

    private void DrawChoices()
    {
        Control MakeButton(MaaInterface.MaaInterfaceOptionCase item, int index)
        {
            bool current = Selected == item.Name;
            string label = item.Name == "ris" ? "RIS" : item.DisplayName;
            var text = Text(label, 14, bold: current);
            text.HorizontalAlignment = HorizontalAlignment.Center;
            var button = Tile(text, label + (current ? L(" 已选", " 已選") : ""), () =>
            {
                if (_option.Index == index || !IsEffectivelyEnabled) return;
                _option.Index = index;
                _update(index);
                _save();
                DrawChoices();
                if (_option.Name == Engine) DrawArchive();
            }, current);
            button.Name = "Arena_" + item.Name;
            return button;
        }

        var buttons = _definition.Cases!.Select(MakeButton).ToArray();
        var row = Columns(buttons.Length == 2 ? "*,*" : "*,*,*", buttons);
        row.ColumnSpacing = 5;
        _buttons.Content = row;
        if (_option.Name == Strategy)
            _hint.Text = Selected switch
            {
                "expected_pt" => L("选预期积分最高的对手。缺少积分数据时按胜率选。", "選預期積分最高的對手。缺少積分資料時依勝率選。"),
                "pt_after_three" => L("前两人中有人达标就选，算满三人再比预期积分。", "前兩人中有人達標就選，算滿三人再比預期積分。"),
                _ => L("依次选首个达标的对手。全未达标时选胜率最高者。", "依序選首個達標的對手。全未達標時選勝率最高者。")
            };
    }

    private async Task Reload()
    {
        int request = ++_request;
        var path = Path.Combine(AppPaths.InstallRoot, ".local", "arena-win-rate", "own-score-cache-v1.json");
        ArenaArchive? saved = null;
        string? error = null;
        try { saved = await Task.Run(() => ArenaArchive.Load(path)); }
        catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException) { }
        catch (Exception e) when (ArenaArchive.Unreadable(e))
        {
            error = L("存档暂时无法显示，请检查或重算己方总分。", "存檔暫時無法顯示，請檢查或重算己方總分。");
        }
        if (request != _request) return;
        _archive = saved;
        _error = error;
        DrawArchive();
    }

    private string? Case(string name)
    {
        var options = _source?.InterfaceItem?.Option;
        var siblings = options?.FirstOrDefault(o => o.Name == "挑战模式")?.SubOptions ?? options;
        var selection = siblings?.FirstOrDefault(o => o.Name == name);
        if (selection?.Index is not int index || index < 0
            || MaaProcessor.Interface?.Option?.TryGetValue(name, out var definition) != true) return null;
        var item = definition.Cases?.ElementAtOrDefault(index);
        return item?.ReplacementCase ?? item?.Name;
    }

    private void SelectionChanged(object? sender, RoutedEventArgs e) => UpdateHint();

    private void UpdateHint()
    {
        var period = Case("竞技场期数");
        bool different = period?.StartsWith("season-", StringComparison.Ordinal) == true
            && int.TryParse(period.AsSpan(7), out var season) && season != _archive?.Season;
        _hint.Text = _error ?? ((_source?.InterfaceItem?.Entry, _archive) switch
        {
            ("ArenaOwnScore", _) => L("重读三个舞台并保存分数，不消耗挑战次数。", "重讀三個舞台並儲存分數，不消耗挑戰次數。"),
            (_, null) => L("暂无己方存档，首次挑战时自动读取。", "尚無己方存檔，首次挑戰時自動讀取。"),
            _ when Case("每日挑战自动重算己方数据") == "Yes" => L("本次任务会重新读取己方编成和等级。", "本次任務會重新讀取己方編成和等級。"),
            _ when different => L("挑战期数与存档不同时，会重读己方编成。", "挑戰期數與存檔不同時，會重讀己方編成。"),
            _ when _archive.Latest.Engine != Selected && _archive.Other == null =>
                L("沿用当期编成，挑战前用所选引擎重新算分。", "沿用當期編成，挑戰前用所選引擎重新計分。"),
            _ => ""
        });
        _hint.IsVisible = !string.IsNullOrEmpty(_hint.Text);
    }

    private void DrawArchive()
    {
        _preview.Children.Clear();
        UpdateHint();
        if (_archive == null) return;
        var saved = _archive;
        var result = saved.Other?.Engine == Selected ? saved.Other : saved.Latest;
        var name = result.Engine == "gka" ? "GKArenaTool" : "RIS";
        var label = Text(L($"己方存档  ·  第 {saved.Season} 期", $"己方存檔  ·  第 {saved.Season} 期"), 14, true);
        var engine = Text(name, 13, true);
        engine.Name = "ArenaSavedEngine";
        var header = Columns("*,Auto", label, engine);
        var scores = Columns("*,*,*", result.Stages.Select((stage, i) =>
        {
            var amount = Text(Number(stage.Mean), 18, bold: true);
            void UpdateColor() => amount.Foreground = amount.ActualThemeVariant == ThemeVariant.Dark
                ? Brush.Parse("#97C3FF") : Brush.Parse("#1358CC");
            amount.ActualThemeVariantChanged += (_, _) => UpdateColor();
            UpdateColor();
            return new StackPanel
            {
                Spacing = 4,
                Children = { Text($"舞台 {i + 1} 均分", 12, muted: true), Fit(amount) }
            };
        }).ToArray());
        scores.ColumnSpacing = 5;
        var details = new StackPanel { Name = "ArenaMembers", Spacing = 6, IsVisible = _expanded };
        for (int slot = 0; slot < 3; slot++)
        {
            var cells = result.Stages.Select(stage => Fit(Row(
                Text($"#{slot + 1}", 12, muted: true), Text(stage.Members[slot] is long n ? Number(n) : "—", 13)))).ToArray();
            var row = Columns("*,*,*", cells);
            row.ColumnSpacing = 5;
            details.Children.Add(row);
        }
        string grade = saved.Grade?.ToString() ?? "—";
        if (saved.ManualGrade) grade += L("（手动）", "（手動）");
        string time = result.Saved?.ToString("yyyy/MM/dd HH:mm") ?? "";
        details.Children.Add(Text(L($"支援 +{saved.Support * 100:F2}%    存档模拟 {Number(result.Count)} 次",
            $"支援 +{saved.Support * 100:F2}%    存檔模擬 {Number(result.Count)} 次"), 12, muted: true));
        details.Children.Add(Text(L("均分不含第一名加成。", "均分不含第一名加成。"), 12, muted: true));
        string Caption() => _expanded ? L("收起", "收合") : L("成员均分", "成員均分");
        var toggle = new Button
        {
            Name = "ArenaShowMembers", Content = Caption(), Padding = new Thickness(8, 4),
            MinHeight = 28, FontSize = 13, CornerRadius = new CornerRadius(6)
        };
        toggle.Click += (_, _) =>
        {
            details.IsVisible = _expanded = !_expanded;
            toggle.Content = Caption();
        };
        _preview.Children.Add(RoadView.Panel(new StackPanel
        {
            Spacing = 8,
            Children = { header, scores, Columns("*,Auto", Text($"Grade {grade}    {time}", 12, muted: true), toggle), details }
        }, 12));
    }

    private static Control Fit(Control child) => new Viewbox
    {
        HorizontalAlignment = HorizontalAlignment.Left, Stretch = Stretch.Uniform,
        StretchDirection = StretchDirection.DownOnly, Child = child
    };

    private static string Number(long n) => n.ToString("N0", CultureInfo.InvariantCulture);

    internal static Control Parameters(Option option, StackPanel fields)
    {
        var header = fields.Children[0];
        fields.Children.RemoveAt(0);
        var summary = Text("", 12, muted: true);
        void Update()
        {
            var data = option.Data!;
            string? Value(string suffix) => data.FirstOrDefault(p => p.Key.EndsWith(suffix, StringComparison.Ordinal)).Value;
            var rate = data.TryGetValue("arena_win_rate_threshold_percent", out var threshold) ? threshold : null;
            string prefix = rate == null ? "" : $"{rate}%  ·  ";
            summary.Text = prefix + Value("_simulations") + " 次  ·  " + Value("_timeout_seconds") + " 秒";
        }
        fields.AddHandler(TextBox.TextChangedEvent, (_, _) => Update(), handledEventsToo: true);
        Update();
        return new Expander
        {
            Name = "ArenaParameters", Header = Columns("Auto,*", header, summary), Content = fields,
            Margin = new Thickness(10, 3), HorizontalAlignment = HorizontalAlignment.Stretch,
            HorizontalContentAlignment = HorizontalAlignment.Stretch
        };
    }
}
