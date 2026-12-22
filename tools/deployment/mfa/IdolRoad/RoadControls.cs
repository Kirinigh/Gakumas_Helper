using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper.ValueType;
using MFAAvalonia.ViewModels.Pages;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;

namespace MFAAvalonia.Helper;

internal static class RoadControls
{
    internal const string TaskMode = "偶像之路运行模式";
    internal const string Operation = "偶像之路高分操作";
    internal const string Settings = "偶像之路搜索设置";
    internal const string Relock = "偶像之路重新锁种";

    private sealed class OperationPanel : StackPanel
    {
        public List<Control> SearchFields { get; } = new();
        public bool IncludesSearch { get; set; }

        public void RefreshFields()
        {
            foreach (var field in SearchFields) field.IsVisible = IncludesSearch;
        }
    }

    internal static void LinkSearchFields(StackPanel options)
    {
        var operation = options.Children.OfType<OperationPanel>().SingleOrDefault();
        var settings = options.Children.OfType<RoadSettings>().SingleOrDefault();
        if (settings == null || operation == null) return;
        operation.SearchFields.AddRange(settings.SearchFields);
        operation.RefreshFields();
        options.Children.Add(settings.Advanced);
    }

    // A scan only inherits the target and the formation settings. It must
    // never submit any other tasks, start a battle or switch the current mode.
    internal static MaaInterface.MaaInterfaceTask CreateScanTask(MaaInterface.MaaInterfaceTask source)
    {
        var task = source.Clone();
        var mode = task.Option!.Single(item => item.Name == TaskMode);
        var settings = mode.SubOptions!.Single(item => item.Name == Settings);
        settings.Data!["road_deck"] = "0";
        task.Option.Remove(mode);
        task.Option.Add(settings);
        task.Entry = "IdolRoadScanFormation";
        task.RepeatCount = 1;
        return task;
    }

    internal sealed record ScanRequest(TaskQueueViewModel Owner, DragItemViewModel Source)
    {
        public void Run()
        {
            if (!Instances.RootViewModel.Idle || Source.InterfaceItem?.Entry != "IdolRoad") return;
            var task = CreateScanTask(Source.InterfaceItem);
            var scan = new DragItemViewModel(task) { OwnerViewModel = Owner };
            Owner.Processor.Start([scan], ignoreCheckedState: true);
        }
    }

    private const string Retry = "偶像之路失败重试次数";
    private static readonly string[] ClimbKeys =
        ["偶像之路自动回忆", "偶像之路出牌策略", "偶像之路必须三星", Retry];

    internal static bool IsClimbOption(Option option) => ClimbKeys.Contains(option.Name);

    // TaskLoader only retains top-level names present in the new task. Work on
    // its deep copy so a bad definition cannot partially rewrite a saved task.
    internal static List<Option> MigrateClimb(MaaInterface? definitions, List<Option> saved)
    {
        var options = definitions?.Option;
        if (options == null || !options.TryGetValue(TaskMode, out var modeDefinition)
            || modeDefinition.DefaultCase != "climb" || modeDefinition.Cases?.FirstOrDefault()?.Name != "climb"
            || modeDefinition.Cases[0].Option is not { } keys)
            throw new InvalidDataException("偶像之路缺少默认爬塔选项，无法迁移旧设置。");

        static Option? Find(List<Option> values, string name)
        {
            var matches = values.Where(item => item.Name == name).Take(2).ToArray();
            if (matches.Length > 1)
                throw new InvalidDataException($"偶像之路设置重复，无法确定要保留的值（{name}）。");
            return matches.FirstOrDefault();
        }

        var mode = Find(saved, TaskMode);
        if (mode == null)
        {
            mode = new Option { Name = TaskMode, Index = 0 };
            saved.Add(mode);
        }
        mode.SubOptions ??= new List<Option>();
        foreach (string key in ClimbKeys)
        {
            if (keys.Count(name => name == key) != 1 || !options.TryGetValue(key, out var definition))
                throw new InvalidDataException($"爬塔选项定义不完整（{key}），无法迁移旧设置。");
            var existing = Find(mode.SubOptions, key);
            var old = Find(saved, key);
            var value = existing ?? old;
            if (value == null) continue; // TaskLoader fills missing defaults after migration.
            if (key == Retry)
            {
                const string field = "idol_road_retry_times";
                if (definition.Inputs?.Count(input => input.Name == field) != 1)
                    throw new InvalidDataException("偶像之路重试次数的输入字段不匹配。");
                if (old?.Data?.TryGetValue(field, out var original) == true)
                {
                    value.Data ??= new();
                    value.Data.TryAdd(field, original);
                }
                if (value.Data?.TryGetValue(field, out var text) == true
                    && (string.IsNullOrEmpty(text) || !definition.ValidateInput(field, text).IsValid))
                    throw new InvalidDataException("旧版偶像之路重试次数无效，无法迁移。");
            }
            else
            {
                value.Index ??= old?.Index;
                if (definition.Cases is not { Count: > 0 } cases
                    || value.Index is int index && (index < 0 || index >= cases.Count))
                    throw new InvalidDataException($"爬塔选项索引无效（{key}），无法迁移旧设置。");
            }
            if (existing == null) mode.SubOptions.Add(value);
        }
        saved.RemoveAll(IsClimbOption);
        return saved;
    }

    // A legacy mode without an explicit operation must never opt into live
    // replay or a new sampling battle. Keep its archive and search preferences.
    internal static void Migrate(Option option, MaaInterface.MaaInterfaceOption definition)
    {
        if (option.Name != TaskMode || definition.Cases?.Count != 2 || option.Index is null or 0)
            return;
        if (option.Index is < 0 or > 5)
            throw new InvalidDataException("无法识别旧版偶像之路运行模式。");
        option.SubOptions ??= new List<Option>();
        if (option.Index == 1 && option.SubOptions.Any(o => o.Name == Operation)) return;
        option.SubOptions.RemoveAll(item => item.Name is Operation or Relock);
        option.Index = 1;
        option.SubOptions.Add(new Option { Name = Operation, Index = 0 });
    }

    internal static Control Actions(Option option, MaaInterface.MaaInterfaceOption definition,
        Control header, StackPanel children, Action<int> rebuild, Action save, Action<Control> bind)
    {
        var root = new OperationPanel { Margin = new Thickness(10, 4), Spacing = 6 };
        root.Children.Add(header);
        var bar = new WrapPanel { Orientation = Orientation.Horizontal };
        var buttons = new List<Button>();
        void Paint()
        {
            var selected = definition.Cases!.ElementAtOrDefault(option.Index ?? 0);
            root.IncludesSearch = selected?.Name is "search" or "auto";
            root.RefreshFields();
            for (var i = 0; i < buttons.Count; i++)
            {
                buttons[i].Classes.Set("Primary", option.Index == i);
                buttons[i].Classes.Set("Basic", option.Index != i);
            }
        }
        foreach (var entry in definition.Cases!)
        {
            int index = buttons.Count;
            var button = new Button
            {
                Content = entry.DisplayName,
                Padding = new Thickness(12, 7),
                Margin = new Thickness(0, 0, 5, 4),
                HorizontalContentAlignment = HorizontalAlignment.Center
            };
            bind(button);
            button.Click += (_, _) =>
            {
                if (option.Index == index) return;
                option.Index = index;
                if (entry.Name == "play")
                {
                    // On entry, replay always starts without re-sampling. The user
                    // may still enable it explicitly for this playback.
                    option.SubOptions?.RemoveAll(child => child.Name == Relock);
                }
                rebuild(index);
                Paint();
                save();
            };
            buttons.Add(button);
            bar.Children.Add(button);
        }
        root.Children.Add(bar);
        root.Children.Add(children);
        Paint();
        return root;
    }
}
