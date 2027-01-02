using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Input;
using Avalonia.Layout;
using Avalonia.Media;
using Newtonsoft.Json;
using SukiUI.Controls;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

/// <summary>A private what-if worksheet. Changing it never changes task parameters or the lineup cache.</summary>
internal sealed partial class ArenaPlanner : SukiWindow
{
    private static readonly int[] Counts = [1000, 2000, 5000];
    private static readonly string[] Modes = ["member", "stage", "team"];
    private readonly SkillCardArt _art = new();
    private readonly Grid _body = new();
    private ComboBox _seasonChoice = null!, _modeChoice = null!;
    private readonly StackPanel _left = new() { Spacing = 10 };
    private readonly Grid _right = new();
    private readonly TextBlock _status = Text("", 13, muted: true);
    private readonly StackPanel _actions = Row();
    private readonly List<ArenaPlan> _plans = new();
    private readonly Dictionary<int, ArenaChoice> _cards = new(), _items = new();
    private readonly int? _initialSeason;
    private ArenaLibrary _library = null!;
    private ArenaPeriod _period = null!;
    private ArenaComparison? _scores;
    private string _engine;
    private int _plan, _reference, _stage, _slot, _count = 1, _mode = 2;
    private bool _closed, _dirty, _confirmDelete;
    private readonly Grid _surface = new();
    private Border? _confirmation;
    private CancellationTokenSource? _work;

    private ArenaPlan Current => _plans[_plan];
    private ArenaLoadout? Member => Current.Stages[_stage][_slot];
    private ArenaLoadout Edit() => Current.Stages[_stage][_slot] ??= new ArenaLoadout();
    private ArenaStage Stage => _period.Stages[_stage];
    private static string Letter(int i) => ((char)('A' + i)).ToString();
    private static string Number(double n) => Math.Round(n, MidpointRounding.AwayFromZero)
        .ToString("N0", CultureInfo.InvariantCulture);

    private static Button ActionButton(string name, string title, Action action, bool primary = false)
    {
        var button = RoadView.Button(title, action, primary);
        button.Name = name;
        return button;
    }

    private static ScrollViewer Scroll(Control body) =>
        new() { Content = body, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled };

    internal ArenaPlanner(string engine, int? season)
    {
        (_engine, _initialSeason) = (engine, season);
        Title = L("竞技场 · 阵容试算", "競技場 · 陣容試算");
        Width = 1180;
        Height = 834;
        MinWidth = 960;
        MinHeight = 570;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        _status.Name = "PlannerStatus";
        var page = Rows("*,Auto", _body, Columns("*,Auto", _status, _actions));
        page.Margin = new Thickness(18, 10, 18, 14);
        _surface.Children.Add(page);
        Content = _surface;
        Opened += (_, _) => _ = LoadLocal();
        Closed += (_, _) =>
        {
            _closed = true;
            _work?.Cancel();
            _art.Dispose();
        };
        Closing += (_, e) =>
        {
            if (_closed || !_dirty && _applyPending == null) return;
            e.Cancel = true;
            if (_confirmation != null) { ContinueEditing(); return; }
            _work?.Cancel();
            ConfirmClose();
        };
        KeyDown += (_, e) =>
        {
            if (e.Key != Key.Escape) return;
            e.Handled = true;
            if (_confirmation != null) ContinueEditing();
            else if (_work != null) _work.Cancel();
            else if (_picker != null) ReturnFromPicker();
            else Close();
        };
    }

    private async Task LoadLocal()
    {
        await Run(L("正在读取本机卡池…", "正在讀取本機卡池…"), async token =>
        {
            var library = await Task.Run(() => ArenaDraft.Request<ArenaLibrary>(new { action = "choices" }, token), token);
            if (_closed || token.IsCancellationRequested) return;
            if (library.Seasons.Length == 0 || library.Items.Length == 0 || library.Cards.Length == 0)
                throw new InvalidDataException();
            ArenaDraft? draft = null;
            string message = library.Notice;
            try { draft = ArenaDraft.Load(); }
            catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException or InvalidDataException)
            {
                message = L("上次方案无法读取，未覆盖原文件。", "上次方案無法讀取，未覆蓋原檔。");
            }
            _library = library;
            foreach (var c in library.Cards) _cards[c.Id] = c;
            foreach (var p in library.Items) _items[p.Id] = p;
            if (library.Archive != null) library.Archive.Name = L("己方副本", "己方副本") + $" · {library.ArchiveSeason}";
            if (draft != null)
            {
                _plans.AddRange(draft.Plans);
                _reference = draft.Reference;
                if (draft.Catalog != library.Catalog)
                    message = L("本地卡池已更新，请核对方案。", "本機卡池已更新，請核對方案。");
            }
            else _plans.Add(library.Archive != null ? ArenaDraft.Copy(library.Archive) : Blank());
            int? number = draft?.Season ?? _initialSeason ?? library.ArchiveSeason;
            _period = library.Seasons.FirstOrDefault(s => s.Number == number) ??
                library.Seasons.FirstOrDefault(s => !s.Preview) ?? library.Seasons[0];
            if (number.HasValue && _period.Number != number)
                message = L($"本机没有第 {number} 期，当前为第 {_period.Number} 期。",
                    $"本機沒有第 {number} 期，目前為第 {_period.Number} 期。");
            if (_plans.Any(p => p.Stages.Any(row => row.Any(m => m == null)))) _mode = 0;
            DrawPage();
            _status.Text = message;
        });
    }

    private async Task Run(string message, Func<CancellationToken, Task> action)
    {
        if (_work != null || _closed) return;
        using var work = _work = new CancellationTokenSource();
        _status.Text = message;
        _body.IsEnabled = false;
        Footer();
        try { await action(work.Token); }
        catch (OperationCanceledException)
        {
            _status.Text = work.IsCancellationRequested ? L("已取消", "已取消") : L("试算超时，请减少次数。", "試算逾時，請減少次數。");
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidOperationException
            or JsonException or InvalidDataException or KeyNotFoundException or System.ComponentModel.Win32Exception)
        {
            _status.Text = ex is InvalidOperationException ? ex.Message :
                L("本机试算组件不可用，请检查安装。", "本機試算元件不可用，請檢查安裝。");
        }
        finally
        {
            _work = null;
            if (!_closed) { _body.IsEnabled = true; Footer(); }
        }
    }

    private void Footer()
    {
        _actions.Children.Clear();
        var buttons = _actions.Children;
        if (_work != null)
        {
            buttons.Add(ActionButton("PlannerCancel", L("取消", "取消"), () => _work?.Cancel()));
            return;
        }
        if (_library == null)
        {
            buttons.Add(ActionButton("PlannerRetry", L("重试", "重試"), () => _ = LoadLocal()));
            return;
        }
        if (string.IsNullOrEmpty(_status.Text))
            _status.Text = L("试算方案独立保存，日常挑战仍用己方存档。", "試算方案獨立儲存，日常挑戰仍用己方存檔。");
        var train = ActionButton("PlannerTrain", L("送去练卡", "送去練卡"), () => _ = Train());
        train.IsEnabled = Member != null;
        ToolTip.SetTip(train, L($"将方案 {Letter(_plan)} 的舞台 {_stage + 1} 第 {_slot + 1} 位送至练卡编辑器",
            $"將方案 {Letter(_plan)} 的舞台 {_stage + 1} 第 {_slot + 1} 位送到練卡編輯器"));
        buttons.Add(train);
        buttons.Add(ActionButton("PlannerSave", L("保存方案", "儲存方案"), () => Save()));
        buttons.Add(ActionButton("PlannerRun", L($"试算 {_plans.Count} 套", $"試算 {_plans.Count} 套"), () => _ = Calculate(), true));
    }

    private void ContinueEditing()
    {
        if (_confirmation == null) return;
        _surface.Children.Remove(_confirmation);
        _confirmation = null;
        _surface.Children[^1].IsEnabled = true;
    }

    private void ConfirmClose()
    {
        var keep = ActionButton("PlannerContinue", L("继续编辑", "繼續編輯"), ContinueEditing, true);
        var discard = ActionButton("PlannerDiscard", L("放弃改动", "放棄變更"), () =>
        {
            _dirty = false;
            _applyPending = null;
            Close();
        });
        var message = Text(_applyPending != null
            ? L("保存时将选用当前卡片，并保存全部方案。", "儲存時將選用目前卡片，並儲存所有方案。")
            : L("关闭前保存所有方案的改动吗？", "關閉前儲存所有方案的變更嗎？"), 14);
        var save = ActionButton("PlannerSaveClose", L("保存并关闭", "儲存並關閉"), () =>
        {
            _applyPending?.Invoke();
            if (Save()) Close();
            else message.Text = _status.Text;
        }, true);
        discard.Classes.Remove("Basic");
        discard.Foreground = Brush.Parse(ActualThemeVariant == Avalonia.Styling.ThemeVariant.Dark ? "#FFADAB" : "#AC2E2A");
        save.Background = Brush.Parse("#235CC6");
        save.Foreground = Brushes.White;
        var buttons = Columns("Auto,*,Auto,Auto", keep, new Border(), discard, save);
        var heading = Columns("*,Auto", Text(L("方案尚未保存", "方案尚未儲存"), 19, true),
            Mini("DismissClose", "×", ContinueEditing));
        var content = Rows("Auto,Auto,Auto", heading, message, buttons);
        content.RowSpacing = 19;
        var card = Panel(content, 22);
        card.HorizontalAlignment = HorizontalAlignment.Center;
        card.VerticalAlignment = VerticalAlignment.Center;
        card.Width = 458;
        _surface.Children[^1].IsEnabled = false;
        _confirmation = new Border { Name = "PlannerUnsaved", Background = Brush.Parse("#80081224"), Child = card };
        _surface.Children.Add(_confirmation);
        keep.Focus();
    }

    private bool Save()
    {
        if (_plans.Any(p => !p.ValidShape()))
        {
            _status.Text = L("请检查各方案的支援百分比，范围为 0 到 100。", "請檢查各方案的支援百分比，範圍為 0 到 100。");
            return false;
        }
        try
        {
            var draft = new ArenaDraft(_period.Number, _reference, _plans, _library.Catalog);
            draft.Save();
            _dirty = false;
            _status.Text = L("已保存全部方案。", "已儲存全部方案。");
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            _status.Text = L("无法保存，请检查本地目录写入权限。", "無法儲存，請檢查本機目錄寫入權限。");
            return false;
        }
    }

    private void DrawPage()
    {
        var period = _seasonChoice = Select("PlannerSeason",
            _library.Seasons.Select(s => $"第 {s.Number} 期" + (s.Preview ? L(" · 预览", " · 預覽") : "")).ToArray(),
            Array.IndexOf(_library.Seasons, _period), i =>
            {
                _period = _library.Seasons[i];
                Changed();
                Refresh();
            });
        var engine = Select("PlannerEngine", ["GKArenaTool", "RIS"], _engine == "ris" ? 1 : 0, i =>
        { _engine = i == 0 ? "gka" : "ris"; Changed(false); });
        var counts = Select("PlannerSamples", Counts.Select(n => Number(n) + " 次").ToArray(), _count, i =>
        { _count = i; Changed(false); });
        var mode = _modeChoice = Select("PlannerMode", [L("单人", "單人"), L("当前舞台", "目前舞台"), L("全队 · 三舞台", "全隊 · 三舞台")],
            _mode, i => { _mode = i; Changed(false); });
        var title = Columns("*,Auto", Short(L("阵容试算", "陣容試算"), 19, true),
            ActionButton("PlannerImport", L("导入链接", "匯入連結"), OpenLink));
        var settings = Columns("*,Auto,123,Auto,152,Auto,118,Auto,144", title,
            Text(L("赛季", "賽季"), 13, muted: true), period, Text("引擎", 13, muted: true), engine,
            Text(L("每人", "每人"), 13, muted: true), counts, Text(L("范围", "範圍"), 13, muted: true), mode);
        _body.Children.Clear();
        _body.Children.Add(Rows("Auto,*", settings, Columns("1.27*,*", Scroll(_left), Panel(_right, 12))));
        Refresh();
    }

    private void Changed(bool draft = true)
    {
        _dirty |= draft;
        _confirmDelete = false;
        bool hadScores = _scores != null;
        _scores = null;
        if (hadScores && _left.Children.Count > 1) _left.Children[1] = Positions();
        _status.Text = draft ? L("方案尚未保存。", "方案尚未儲存。") : "";
        Results();
        Footer();
    }

    private void Refresh()
    {
        _confirmDelete = false;
        DrawEditor();
        Results();
        Footer();
    }

    private ArenaPlan Blank() => new() { Name = L("新方案", "新方案") + " " + Letter(_plans.Count) };

    private void Add(ArenaPlan plan)
    {
        if (_plans.Count >= ArenaDraft.Limit) return;
        _plans.Add(plan);
        _plan = _plans.Count - 1;
        Changed();
        Refresh();
    }

    private void Remove()
    {
        if (_plans.Count <= 1) return;
        if (!_confirmDelete) { _confirmDelete = true; DrawEditor(); return; }
        _plans.RemoveAt(_plan);
        if (_reference == _plan) _reference = 0;
        else if (_reference > _plan) _reference--;
        _plan = Math.Min(_plan, _plans.Count - 1);
        Changed();
        Refresh();
    }
}
