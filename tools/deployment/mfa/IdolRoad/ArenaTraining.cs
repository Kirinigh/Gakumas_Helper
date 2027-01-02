using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using MFAAvalonia.Configuration;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper.ValueType;
using MFAAvalonia.Helper.Converters;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using static MFAAvalonia.Helper.MemoryView;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;
using ProduceTask = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceTask;

namespace MFAAvalonia.Helper;

internal sealed partial class ArenaPlanner
{
    internal DragItemViewModel? Source { get; init; }
    private sealed record TrainingOffer(string Primary, Dictionary<string, string> Options, string Notice);

    private async Task Train()
    {
        if (_work != null || Member == null || _closed) return;
        var request = new { action = "training", season = _period.Number, stage = _stage + 1,
            member = ArenaDraft.Copy(Member), catalog = _library.Catalog };
        await Run(L("正在核对练卡分支与容量…", "正在核對練卡分支與容量…"), async token =>
        {
            var offer = await Task.Run(() => ArenaDraft.Request<TrainingOffer>(request, token), token);
            token.ThrowIfCancellationRequested();
            var library = await MemoryLibrary.Load().WaitAsync(token);
            if (_closed || token.IsCancellationRequested) return;
            var primary = library.Idols.SingleOrDefault(i => i.Id == offer.Primary)
                ?? throw new InvalidOperationException(L("练卡目录没有对应的偶像卡。", "練卡目錄沒有對應的偶像卡。"));
            var definitions = Source == null ? ArenaTraining.OfflineDefinitions() : MaaProcessor.Interface;
            var training = new ArenaTraining(definitions, library, primary);
            var fields = training.Fields();
            foreach (var (key, value) in offer.Options) fields[key] = value;
            var caption = Source == null ? L("生成练卡任务文件", "產生練卡任務檔") :
                L("添加未勾选的练卡任务", "新增未勾選的練卡任務");
            string note = $"方案 {Letter(_plan)} · 舞台 {_stage + 1} 第 {_slot + 1} 位";
            if (!string.IsNullOrEmpty(fields["support_items"]))
                note += L($" · 选拔默认至少 {fields["minimum_items"]} 件", $" · 選拔預設至少 {fields["minimum_items"]} 件");
            note += "\n" + offer.Notice + (Source == null
                ? L("用 Maa「导入实例配置」打开文件，勾选前核对支援和回忆套组。", "用 Maa「匯入實例設定」開啟檔案，勾選前核對支援和回憶套組。")
                : L("新任务默认未勾选，请先核对支援和回忆套组。", "新任務預設未勾選，請先核對支援和回憶套組。"));
            using var editor = new MemoryPicker(library, fields, primary.Role, "arena_stage", primary.Id, caption, note);
            if (!await editor.ShowDialog<bool>(this) || token.IsCancellationRequested || _closed)
            {
                _status.Text = L("已取消送练。", "已取消送練。");
                return;
            }
            var task = training.Finish(editor.Fields);
            if (Source == null)
            {
                var name = ArenaTraining.Export(definitions!, task);
                _status.Text = L($"已保存到「练卡任务」文件夹的 {name}", $"已儲存到「練卡任務」資料夾的 {name}");
            }
            else
            {
                ArenaTraining.Enqueue(Source, definitions!, task);
                _status.Text = L($"已添加「{task.Remark}」。请在队列检查编成后勾选。", $"已新增「{task.Remark}」。請在佇列核對編成後勾選。");
            }
        });
    }
}

/// <summary>Build a new unchecked Produce task. The existing queue is not touched until the user accepts the editor.</summary>
internal sealed class ArenaTraining
{
    private readonly ProduceTask _task;
    private readonly Option _memory;
    private readonly MaaInterface _definitions;

    internal ArenaTraining(MaaInterface? definitions, MemoryLibrary library, MemoryIdol primary)
    {
        if (definitions?.Option == null) throw Unavailable();
        _definitions = definitions;
        var template = definitions.Task?.SingleOrDefault(t => t.Entry == "Produce" && t.Name == "开始培育")
            ?? throw Unavailable();
        _task = template.Clone();
        _task.Option = template.Option?.Select(o => new Option { Name = o.Name }).ToList() ?? throw Unavailable();
        _task.Check = false;
        _task.Remark = L("练卡 · ", "練卡 · ") + primary.Label;
        var idol = _task.Option.Single(o => o.Name == "培育偶像");
        var versions = new List<(string actor, string group, string card)>();
        foreach (var actor in definitions.Option.GetValueOrDefault("培育偶像")?.Cases ?? throw Unavailable())
        foreach (var group in actor.Option ?? [])
        {
            if (!definitions.Option.TryGetValue(group, out var cards)) continue;
            foreach (var card in cards.Cases ?? [])
            {
                var data = card.PipelineOverride?.GetValueOrDefault("ProduceChooseIdol")?["custom_recognition_param"];
                if (data is JObject param && library.Idol(param.Value<string>("idol_name") ?? "",
                    param.Value<string>("song_name") ?? "") == primary.Id)
                    versions.Add((actor.Name!, group, card.Name!));
            }
        }
        if (versions.Count != 1)
            throw new InvalidOperationException(L("培育列表没有唯一对应的偶像卡。", "培育清單沒有唯一對應的偶像卡。"));
        var version = versions.Single();
        Set(idol, version.actor);
        Set(Child(idol, version.group), version.card);
        var route = _task.Option.Single(o => o.Name == "培育难度");
        Set(route, "HIF Hiro 全流程");
        Set(Child(route, "Hiro 开局方式"), "new");
        Child(route, "整局培育次数").Data!["produce_times"] = "1";
        Set(Child(route, "使用体力药"), "No");
        Child(route, "使用道具").SelectedCases = [];
        _memory = Child(route, "HIF 回忆结算");
        Set(_memory, "all");
    }

    private static InvalidOperationException Unavailable() =>
        new(L("找不到匹配的 HIF 全流程任务，请检查本机版本。", "找不到相符的 HIF 全流程任務，請檢查本機版本。"));

    private static Option Child(Option parent, string name) =>
        parent.SubOptions?.SingleOrDefault(c => c.Name == name) ?? throw Unavailable();

    private void Set(Option target, string choice)
    {
        var index = _definitions.Option!.GetValueOrDefault(target.Name!)?.Cases?.FindIndex(c => c.Name == choice) ?? -1;
        if (index < 0) throw Unavailable();
        target.Index = index;
        target.SubOptions = [];
        TaskLoader.SetDefaultOptionValue(_definitions, target);
    }

    internal Dictionary<string, string> Fields() => MemoryControls.ReadFields(_memory);

    internal ProduceTask Finish(Dictionary<string, string> fields)
    {
        if (fields["arena"] is not ("main" or "sub" or "pair" or "reverse")) throw Unavailable();
        MemoryControls.ApplyTargets(_memory, fields);
        return _task;
    }

    internal static void Enqueue(DragItemViewModel source, MaaInterface definitions, ProduceTask task)
    {
        var queue = source.OwnerViewModel;
        if (queue == null || !queue.TaskItemViewModels.Contains(source) || !ReferenceEquals(definitions, MaaProcessor.Interface)
            || !queue.Idle || ConfigurationManager.IsSwitching || task.Check != false)
            throw new InvalidOperationException(L("队列已切换或正在运行，未添加任务。", "佇列已切換或正在執行，未新增任務。"));
        var item = new DragItemViewModel(task) { OwnerViewModel = queue };
        queue.RefreshTaskSupportForCurrentContext(item);
        if (item.IsCheckedWithNull != false || !item.IsTaskSupported) throw Unavailable();
        var tasks = queue.TaskItemViewModels;
        tasks.Add(item);
        try
        {
            queue.Processor.InstanceConfiguration.SaveArenaTaskItems(
                tasks.Where(m => !m.IsResourceOptionItem).Select(m => m.InterfaceItem).ToList());
        }
        catch
        {
            tasks.Remove(item);
            throw;
        }
    }

    // A standalone offline preview has no running client or queue. Read only the local
    // Produce template, and use the client's own single-instance file format.
    internal static MaaInterface OfflineDefinitions()
    {
        var path = AppPaths.InstallRoot;
        var data = JObject.Parse(File.ReadAllText(Path.Combine(path, "tasks", "produce.json")));
        data["name"] = JObject.Parse(File.ReadAllText(Path.Combine(path, "interface.json")))["name"];
        var serializer = JsonSerializer.Create(new JsonSerializerSettings
        {
            Converters = { new MaaInterfaceSelectOptionConverter(false) }
        });
        return data.ToObject<MaaInterface>(serializer) ?? throw Unavailable();
    }

    internal static string Export(MaaInterface definitions, ProduceTask task)
    {
        var payload = new InstanceConfigSharePayload
        {
            ControllerType = "Win32", ControllerName = "PC", ResourceName = "DMM", Tasks = [task]
        };
        string text = InstanceConfigShareService.BuildExportText(definitions.Name!, task.Remark!, payload);
        string folder = Path.Combine(AppPaths.InstallRoot, "练卡任务");
        Directory.CreateDirectory(folder);
        string title = InstanceConfigShareService.SanitizeFileName(task.Remark!);
        string file = $"{title}-{DateTime.Now:yyyyMMdd-HHmmss-fff}.txt";
        using var writer = new StreamWriter(new FileStream(Path.Combine(folder, file), FileMode.CreateNew, FileAccess.Write));
        writer.Write(text);
        return file;
    }
}
