using System;
using System.Collections.Generic;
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

    // Persisted indices 2 and 3 were read-only or sampling-only tasks.
    // Do not silently promote them to automatic gameplay on upgrade.
    internal static void Migrate(Option option, MaaInterface.MaaInterfaceOption definition)
    {
        if (option.Name != TaskMode || definition.Cases?.Count != 2 || option.Index is not (1 or 2 or 3 or 4 or 5))
            return;
        option.SubOptions ??= new List<Option>();
        if (option.Index == 1 && option.SubOptions.Any(o => o.Name == Operation)) return;
        var index = option.Index switch { 1 => 2, 5 => 1, _ => 0 };
        var previous = option.SubOptions.FirstOrDefault(o => o.Name == Relock);
        option.SubOptions.RemoveAll(item => item.Name is Operation or Relock);
        var operation = new Option { Name = Operation, Index = index, SubOptions = new List<Option>() };
        if (previous != null && index == 2) operation.SubOptions.Add(previous);
        option.Index = 1;
        option.SubOptions.Add(operation);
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
