using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Layout;
using Avalonia.Threading;
using MFAAvalonia.Helper.ValueType;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using SukiUI.Controls;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;

namespace MFAAvalonia.Helper;

// Models are stored with this task, keyed by the actual idol card, never in the publisher's cache.
internal static class CultivationData
{
    internal static JObject Read(Option option, string key)
    {
        try
        {
            if (option.Data?.GetValueOrDefault(key) is { Length: > 0 } value)
                return JObject.Parse(Encoding.UTF8.GetString(Convert.FromBase64String(value)));
        }
        catch (Exception e) when (e is FormatException or JsonException)
        {
            LoggerHelper.Warning(e.Message);
        }
        return new JObject();
    }

    internal static void Write(Option option, string key, JObject obj)
    {
        (option.Data ??= new())[key] = obj.HasValues
            ? Convert.ToBase64String(Encoding.UTF8.GetBytes(obj.ToString(Formatting.None))) : "";
    }
}

internal sealed class CultivationGuide : StackPanel
{
    private readonly Option _option;
    private readonly DragItemViewModel? _source;
    private readonly Action _save;
    private readonly Button _update;
    private readonly TextBlock _version = Text("", 16, true);
    private readonly TextBlock _date = Text("", 12, muted: true);
    private readonly TextBlock _summary = Text("", 13);
    private readonly TextBlock _status = Text("", 12, muted: true);
    private readonly StackPanel _links = new() { Spacing = 7 };
    private MemoryLibrary? _library;
    private JObject? _base;
    private string _idol = "";
    private int _epoch;
    private TopLevel? _host;
    private string _requested = "";

    internal CultivationGuide(Option option, DragItemViewModel? source, Action save)
    {
        _option = option;
        _source = source;
        _save = save;
        Name = "HifOnlineGuide";
        Spacing = 9;
        _version.Name = "GuideVersion";
        _status.Name = "GuideStatus";
        _update = Small(L("手动更新", "手動更新"), L("立即检查联网攻略", "立即檢查連線攻略"), () => _ = Load(true));
        _update.Name = "GuideUpdate";
        Children.Add(Columns("*,Auto", _version, _update));
        Children.Add(_date);
        Children.Add(_summary);
        Children.Add(_links);
        Children.Add(_status);
        AttachedToVisualTree += (_, _) =>
        {
            _host = TopLevel.GetTopLevel(this);
            _host?.AddHandler(SelectingItemsControl.SelectionChangedEvent, SelectionChanged, handledEventsToo: true);
            _ = Load(false);
        };
        DetachedFromVisualTree += (_, _) =>
        {
            _host?.RemoveHandler(SelectingItemsControl.SelectionChangedEvent, SelectionChanged);
            _host = null;
            ++_epoch;
        };
    }

    private void SelectionChanged(object? sender, SelectionChangedEventArgs e)
    {
        // Maa writes its selected index in the same event. Read it after that
        // handler, and only refresh if the actual idol changed in this task.
        Dispatcher.UIThread.Post(() =>
        {
            if (_host != null && _library != null && Active() != _requested) _ = Load(false);
        }, DispatcherPriority.Background);
    }

    private string Active() => MemoryControls.ActiveRole(_library, _source, true).Replace("i_card-skin-", "i_card-");
    private JObject? Draft() => CultivationData.Read(_option, "tuning")[_idol] as JObject;
    private static string Time(JToken? value) => value?.Value<long>() is > 0 and var time
        ? DateTimeOffset.FromUnixTimeSeconds(time).LocalDateTime.ToString("yyyy-MM-dd HH:mm") : "—";

    private async Task Load(bool manual)
    {
        int epoch = ++_epoch;
        _update.IsEnabled = false;
        _status.Text = manual ? L("正在检查更新…", "正在檢查更新…") : L("正在读取策略…", "正在讀取策略…");
        try
        {
            _library ??= await MemoryLibrary.Load();
            if (epoch != _epoch) return;
            var idol = _requested = Active();
            var edits = CultivationData.Read(_option, "tuning")[idol]?["weights"] as JObject;
            var edited = edits?.Properties().Select(item => item.Name).ToArray();
            async Task<JObject> Read(bool check) =>
                await MemoryLibrary.Request(new { action = "hif_guides", idol, manual, check, edited });
            var data = await Read(false);
            if (epoch != _epoch) return;
            _idol = idol;
            _base = data;
            Render();
            if (!manual && data["meta"]!.Value<bool>("stale"))
            {
                _status.Text = L("正在后台检查更新，可继续培育。", "正在背景檢查更新，可繼續培育。");
                data = await Read(true);
                if (epoch != _epoch) return;
                _base = data;
                Render();
            }
        }
        catch (Exception ex)
        {
            if (epoch == _epoch)
            {
                _status.Text = L("暂时无法更新，仍可继续培育。", "暫時無法更新，仍可繼續培育。");
                LoggerHelper.Warning(ex.Message);
            }
        }
        finally { if (epoch == _epoch) _update.IsEnabled = true; }
    }

    private void Render()
    {
        var meta = _base!["meta"]!;
        var version = meta.Value<string>("version");
        bool cached = !string.IsNullOrEmpty(version);
        var published = meta["published"]?.ToString();
        _version.Text = cached ? L("攻略版本  ", "攻略版本  ") + version : L("使用内置规则", "使用內建規則");
        string released = DateTimeOffset.TryParse(published, out var date) ? date.ToLocalTime().ToString("yyyy-MM-dd") : "—";
        _date.Text = L("数据发布  ", "資料發布  ") + released + "    " + L("本机更新  ", "本機更新  ") + Time(meta["updated"]) +
            "\n" + L("最近检查  ", "最近檢查  ") + Time(meta["checked"]) + "    " + L("每 24 小时自动检查", "每 24 小時自動檢查");
        var title = _library!.Idols.FirstOrDefault(i => i.Id == _idol)?.Display;
        var profile = meta.Value<string>("flow") switch
        {
            "review_smile" => L("好印象", "好印象"),
            "sense_spotlight" => L("感性", "感性"),
            "anomaly_tsuyoki" => L("异常", "異常"),
            "yaruki" => L("干劲专用规则", "幹勁專用規則"),
            _ => L("原有规则", "原有規則")
        };
        var draft = Draft();
        bool tuned = draft?.Value<bool>("active") == true;
        _summary.Text = string.IsNullOrEmpty(_idol) ? L("选择培育偶像后可查看对应牌表。", "選擇培育偶像後可查看對應牌表。") :
            $"{title} · {profile}    " + (tuned ? L("临时方案", "臨時方案") : L("原版 · 已锁定", "原版 · 已鎖定"));
        _links.Children.Clear();
        void Link(string label, string desc, int tab)
        {
            var b = Tile(Columns("Auto,*,Auto", Text(label, 14, true), Short(desc, 13, muted: true),
                Text("›", 16, true)), label, () => Edit(tab));
            b.Name = "GuideTab" + tab;
            _links.Children.Add(b);
        }
        Link(L("日程路线", "日程路線"), L("选拔 20 天 · 本战 9 天", "選拔 20 天 · 本戰 9 天"), 0);
        int count = meta.Value<int>("matches");
        Link(L("选牌优先级", "選牌優先級"), count > 0 ? L($"攻略匹配 {count} 张", $"攻略相符 {count} 張") :
            L("使用内置规则", "使用內建規則"), 1);
        Link(L("自定义微调", "自訂微調"), tuned ? L("已启用 · 管理方案", "已啟用 · 管理方案") :
            draft == null ? L("关闭 · 查看原版", "關閉 · 查看原版") : L("已停用 · 保留临时方案", "已停用 · 保留臨時方案"), 2);
        if (_base["publication"]?.HasValues == true)
            Link(L("攻略明细", "攻略明細"), L("编成、强化、删卡等原始统计", "編成、強化、刪卡等原始統計"), 3);
        _status.Text = meta.Value<string>("result") switch
        {
            "failed" => cached ? L("更新失败，继续使用上次的攻略。", "更新失敗，繼續使用上次的攻略。") :
                L("更新失败，继续使用内置规则。", "更新失敗，繼續使用內建規則。"),
            "updated" => L("已更新，下一局生效。", "已更新，下一局生效。"),
            "unchanged" => L("已是最新版本。", "已是最新版本。"),
            _ => L("无匹配时沿用内置规则。更新不会改变进行中的培育。", "無相符資料時沿用內建規則。更新不會改變進行中的培育。")
        };
    }

    private async void Edit(int tab)
    {
        if (_base == null || _library == null || TopLevel.GetTopLevel(this) is not Window owner) return;
        try
        {
            if (Active() != _idol) await Load(false);
            if (_base == null || Active() != _idol || !IsEffectivelyEnabled) return;
            var idol = _idol;
            var editor = new GuideEditor(_base, Draft(), _library, idol, tab);
            if (await editor.ShowDialog<bool>(owner) && IsEffectivelyEnabled && Instances.RootViewModel.Idle
                && idol == Active() && !string.IsNullOrEmpty(idol))
            {
                var drafts = CultivationData.Read(_option, "tuning");
                if (editor.Value == null) drafts.Remove(idol);
                else drafts[idol] = editor.Value;
                CultivationData.Write(_option, "tuning", drafts);
                _save();
                Render();
            }
        }
        catch (Exception ex) { _status.Text = ex.Message; }
    }
}

internal sealed class GuideEditor : SukiWindow
{
    private readonly JObject _data, _draft;
    private readonly MemoryLibrary _library;
    private readonly string _idol, _version;
    private readonly ToggleSwitch _tune = new() { Name = "GuideTune", OnContent = "", OffContent = "" };
    private readonly TextBlock _state = Text("", 13, muted: true);
    private readonly StackPanel _body = new() { Spacing = 7 };
    private readonly ScrollViewer _scroll;
    private readonly Button _save, _clear;
    private readonly Button[] _tabs;
    private readonly bool _stored;
    private int _tab;
    private bool _discard;
    private bool Editable => _tune.IsChecked == true;
    internal JObject? Value { get; private set; }

    internal GuideEditor(JObject data, JObject? draft, MemoryLibrary library, string idol, int tab)
    {
        _data = data;
        _version = data["meta"]!.Value<string>("version") ?? "";
        _stored = draft != null;
        _draft = draft?.DeepClone() as JObject ?? new JObject();
        _library = library;
        _idol = idol;
        _tab = tab;
        Name = "GuideEditor";
        Title = L("联网攻略 · 原版与微调", "連線攻略 · 原版與微調");
        Width = 880; Height = 700; MinWidth = 720; MinHeight = 480;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        _tune.IsChecked = draft?.Value<bool>("active") == true;
        _tune.IsEnabled = idol.Length > 0;
        _tune.IsCheckedChanged += (_, _) => Render();
        var profile = library.Idols.FirstOrDefault(i => i.Id == idol);
        string name = profile?.Label ?? L("未选择偶像", "未選擇偶像");
        var header = Columns("*,Auto,Auto", Short(name + "    " + _version, 17, true),
            Text(L("自定义微调", "自訂微調"), 14, true), _tune);
        var tabs = new List<string> { L("日程路线", "日程路線"), L("选牌优先级", "選牌優先級"), L("其他优先级", "其他優先級") };
        if (data["publication"]?.HasValues == true) tabs.Add(L("攻略明细", "攻略明細"));
        _tabs = tabs.Select((label, index) => {
                var b = RoadView.Button(label, () => { _tab = index; Render(); });
                b.Name = "GuidePage" + index;
                return b;
            }).ToArray();
        _scroll = new ScrollViewer { Content = _body, HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled };
        var cancel = RoadView.Button(L("关闭", "關閉"), () => Close(false));
        cancel.Name = "GuideCancel";
        _clear = Small(L("恢复原版", "恢復原版"), L("清除本任务当前偶像的微调", "清除本任務目前偶像的微調"), () =>
        {
            _draft.RemoveAll();
            _discard = true;
            _tune.IsChecked = false;
            Render();
        });
        _clear.Name = "GuideReset";
        _save = RoadView.Button("", Save, true);
        _save.Name = "GuideSave";
        var panel = RoadView.Rows("Auto,Auto,Auto,*,Auto", header, Row(_tabs), _state, _scroll,
            Columns("Auto,*,Auto,Auto", _clear, new Border(), cancel, _save));
        panel.Margin = new Thickness(22, 12, 22, 18);
        Content = panel;
        Render();
    }

    private void Save()
    {
        if (!_discard || Editable)
        {
            _draft["active"] = Editable;
            if (Editable) _draft["version"] = _version;
            Value = _draft;
        }
        Close(true);
    }

    private void Render()
    {
        _body.Children.Clear();
        _scroll.Offset = default;
        for (int i = 0; i < _tabs.Length; i++)
        {
            _tabs[i].Classes.Set("Basic", _tab != i);
            _tabs[i].Classes.Set("Primary", _tab == i);
        }
        _state.Text = _idol.Length == 0 ? L("选择偶像后可保存微调。", "選擇偶像後可儲存微調。") :
            Editable ? L("只保存本任务当前偶像改过的项目。其余项目跟随攻略更新。", "只儲存本任務目前偶像改過的項目。其餘項目跟隨攻略更新。") :
            _discard ? L("保存后清除这份临时方案。关闭窗口可取消。", "儲存後清除這份臨時方案。關閉視窗可取消。") :
            L("原版已锁定。开启微调后可以编辑，不会改动原攻略。", "原版已鎖定。開啟微調後可以編輯，不會更動原攻略。");
        if (Editable && _draft.Value<string>("version") is { Length: > 0 } saved && saved != _version)
            _state.Text = L($"上次编辑于 {saved}，已保留改动。未改部分使用当前原版。", $"上次編輯於 {saved}，已保留改動。未改部分使用目前原版。");
        _save.Content = Editable ? L("保存临时方案", "儲存臨時方案") :
            _discard ? L("确认恢复", "確認恢復") : L("停用并保留", "停用並保留");
        _save.IsEnabled = _idol.Length > 0 && (Editable || _discard || _stored && _draft.Value<bool>("active"));
        _clear.IsEnabled = _stored && !_discard || Editable;
        if (_tab == 0) Routes();
        if (_tab == 1) Cards();
        if (_tab == 2) Settings();
        if (_tab == 3) Publication();
    }

    private static string Activity(string raw)
    {
        var parts = raw.Split(':');
        var label = parts[0] switch
        {
            "training" => L("训练", "訓練"), "class" => L("授业", "授業"),
            "outing" => "外出", "shop" => L("咨询", "諮詢"), "rest" => "休息",
            "gift" => "差入", "special_guidance" => L("特别指导", "特別指導"),
            "exam" => L("选拔考试", "選拔考試"), "round1" => L("本战第一轮", "本戰第一輪"),
            "interval" => L("轮间", "輪間"), "round2" => L("本战第二轮", "本戰第二輪"),
            _ => raw
        };
        return string.Join(" ", new[] { label }.Concat(parts.Skip(1).Select(c => c == "main" ? L("主属性", "主屬性") : c)));
    }

    private static string Explain(JToken? node) => node switch
    {
        JObject condition => $"{condition["when"]} → {Explain(condition["yes"])}" + L("，否则", "，否則") + Explain(condition["no"]),
        JArray { Count: > 0 } list => string.Join(" › ", list.Values<string>().Select(s => Activity(s!))),
        _ => L("按当日规则", "依當日規則")
    };

    private JObject Edits(string key) => _draft[key] as JObject ?? (JObject)(_draft[key] = new JObject());

    private void Routes()
    {
        _body.Children.Add(Text(L("攻略包没有逐日路线，以下为客户端日程。可改每天的首选，行动不可选时仍按原日程。", "攻略包沒有逐日路線，以下為用戶端日程。可改每天的首選，行動不可選時仍依原日程。"), 13));
        var days = Edits("days");
        foreach (var phase in new[] { "qualify", "main" })
        {
            _body.Children.Add(Text(phase == "qualify" ? L("选拔试验", "選拔試驗") : L("本战", "本戰"), 16, true));
            foreach (var row in _data[phase]!.Children<JObject>())
            {
                var key = row.Value<string>("key")!;
                var options = row["options"]!.Values<string>().OfType<string>().ToList();
                var locked = options.All(i => i is "exam" or "round1" or "round2" or "interval");
                var text = locked ? Activity(options.FirstOrDefault() ?? "") : Explain(row["base"]);
                if (!row.Value<bool>("builtin")) text += L(" · 自选模板", " · 自選範本");
                Control pick = Text(L("固定环节", "固定環節"), 12, muted: true);
                if (!locked)
                {
                    if (!options.Contains("rest")) options.Add("rest");
                    var items = new[] { L("按攻略选择", "按攻略選擇") }.Concat(options.Select(Activity)).ToArray();
                    string? changed = Editable ? days.Value<string>(key) : null;
                    var combo = Select("GuideDay_" + key, items, changed == null ? 0 : options.IndexOf(changed) + 1, index =>
                    {
                        if (index == 0) days.Remove(key);
                        else days[key] = options[index - 1];
                    });
                    combo.IsEnabled = Editable;
                    pick = combo;
                }
                _body.Children.Add(Columns("65,*,175", Text($"第 {row["step"]} 天", 13, muted: true), Text(text), pick));
            }
        }
    }

    private void Cards()
    {
        bool weightsEnabled = _data["meta"]!.Value<bool>("adaptive");
        var priority = Editable ? CultivationPicker.Read(_draft.Value<string>("card_order") ?? "") : [];
        var pins = RoadView.Button(L("编辑优先卡", "編輯優先卡"), OpenCards);
        pins.IsEnabled = Editable;
        pins.Name = "GuidePins";
        _body.Children.Add(Columns("*,Auto", Text(priority.Count == 0 ? L("未指定必选顺序。按当前流派和候选条件判断。", "未指定必選順序。依目前流派和候選條件判斷。") :
            string.Join(" › ", priority)), pins));
        _body.Children.Add(Text(weightsEnabled ?
            L("权重是取舍依据之一。循环件、已持有数量和冲突仍参与判断。留空沿用原权重。", "權重是取捨依據之一。循環件、已持有數量和衝突仍參與判斷。留空沿用原權重。") :
            L("当前使用专用规则。表内权重仅作参考，可用优先卡调整选择。", "目前使用專用規則。表內權重僅供參考，可用優先卡調整選擇。"), 12, muted: true));
        var weights = Edits("weights");
        const string cols = "*,70,70,70,140";
        _body.Children.Add(Columns(cols, Text(L("技能卡", "技能卡"), 13, true), Text(L("内置", "內建"), 13, true),
            Text("攻略", 13, true), Text("原版", 13, true), Text(L("微调  0–100", "微調  0–100"), 13, true)));
        foreach (var row in _data["cards"]!.Children<JObject>())
        {
            var cid = row.Value<string>("id")!;
            bool previous = row.Value<bool>("edited_only");
            if (previous && (!Editable || weights[cid] == null)) continue;
            string title = row.Value<string>("name")!;
            if (previous) title += L(" · 旧版微调", " · 舊版微調");
            if (row.Value<bool>("loop")) title += L(" · 循环", " · 循環");
            if (row.Value<bool>("avoid")) title += L(" · 回避", " · 迴避");
            var value = new NumericUpDown { Name = "GuideWeight", Tag = cid, Minimum = 0, Maximum = 100,
                Increment = 1, FormatString = "0", IsEnabled = Editable && weightsEnabled,
                Value = Editable && weightsEnabled ? weights.Value<int?>(cid) ?? row.Value<int?>("value") : null,
                HorizontalAlignment = HorizontalAlignment.Stretch };
            value.ValueChanged += (_, _) =>
            {
                if (value.Value is decimal changed && (int)changed != row.Value<int?>("value"))
                    weights[cid] = (int)changed;
                else weights.Remove(cid);
            };
            string V(string key) => row.Value<int?>(key)?.ToString() ?? "—";
            _body.Children.Add(Columns(cols, Short(title, 14), Text(V("local"), 13), Text(V("online"), 13),
                Text(V("value"), 14, true), value));
        }
    }

    private async void OpenCards()
    {
        var role = _library.Idols.FirstOrDefault(i => i.Id == _idol)?.Role ?? "";
        var dialog = new CultivationPicker(_draft.Value<string>("card_order") ?? "", _library, role, true);
        if (await dialog.ShowDialog<bool>(this))
        {
            _draft["card_order"] = dialog.Value;
            Render();
        }
    }

    private void Publication()
    {
        var sections = (JObject)_data["publication"]!;
        _body.Children.Add(Text(L(
            "以下为该偶像卡的原始统计。编成还会考虑实际库存、主属性及排序设置。强化和删卡按当前流派、持牌和可选目标决定。",
            "以下為該偶像卡的原始統計。編成還會考慮實際庫存、主屬性及排序設定。強化和刪卡依目前流派、持牌和可選目標決定。"), 13));
        void Group(string key, string title, string metric)
        {
            if (sections[key] is not JArray { Count: > 0 } rows) return;
            _body.Children.Add(Columns("*,160", Text(title, 15, true), Text(metric, 13, muted: true)));
            foreach (var row in rows.Children<JObject>())
            {
                var name = row.Value<string>("name")!;
                if (key == "card_remove") name += row.Value<string>("side") == "prefer" ?
                    L(" · 保留", " · 保留") : L(" · 删卡候选", " · 刪卡候選");
                _body.Children.Add(Columns("*,160", Short(name, 14), Text(row.Value<string>("value")!, 14)));
            }
        }
        var share = L("样本占比", "樣本占比");
        Group("formation.main_attr", L("编成主属性", "編成主屬性"), share);
        Group("formation.support", L("支援卡", "支援卡"), share);
        Group("formation.memory", L("回忆卡", "回憶卡"), share);
        Group("card_upgrade", L("强化候选", "強化候選"), share);
        Group("card_remove", L("删卡倾向", "刪卡傾向"), L("保留比例", "保留比例"));
        Group("formation.pitem", L("P 道具 · 仅供参考", "P 道具 · 僅供參考"), share);
        Group("params_target", L("最终属性 · 仅供参考", "最終屬性 · 僅供參考"), L("样本中位数", "樣本中位數"));
    }

    private void Settings()
    {
        void Rule(string key, string label, string[] keys, string[] labels)
        {
            int idx = Editable ? Math.Max(0, Array.IndexOf(keys, _draft.Value<string>(key))) : 0;
            var control = Select("GuideRule_" + key, labels, idx, i =>
            {
                if (i == 0) _draft.Remove(key);
                else _draft[key] = keys[i];
            });
            control.IsEnabled = Editable;
            _body.Children.Add(Columns("170,*", Text(label, 14), control));
        }
        Rule("resources", L("本战轮间", "本戰輪間"), ["balanced", "recover", "core"],
            [L("均衡补牌", "均衡補牌"), L("优先回体力", "優先回體力"), L("只补核心卡", "只補核心卡")]);
        Rule("valuation", L("培育估值", "培育估值"), ["simulate", "rules", "estimate"],
            [L("模拟与规则", "模擬與規則"), L("仅用规则", "僅用規則"), L("模拟，允许估算首场增益", "模擬，允許估算首場增益")]);
        var outing = new ToggleSwitch { Name = "GuideOuting", OnContent = "", OffContent = "", IsEnabled = Editable,
            IsChecked = !Editable || _draft.Value<bool?>("post_exam_outing") != false };
        outing.IsCheckedChanged += (_, _) =>
        {
            if (outing.IsChecked == true) _draft.Remove("post_exam_outing");
            else _draft["post_exam_outing"] = false;
        };
        _body.Children.Add(Columns("170,*", Text(L("考后低体力优先外出", "考後低體力優先外出")), outing));
        _body.Children.Add(Text(L("第 8、14 天手动指定的行动优先。未指定时依原有体力条件；关闭后优先差入。", "第 8、14 天手動指定的行動優先。未指定時依原有體力條件；關閉後優先差入。"), 13, muted: true));
    }
}
