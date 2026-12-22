using System;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Markup.Xaml.MarkupExtensions;
using Avalonia.Automation;
using Newtonsoft.Json.Linq;

namespace MFAAvalonia.Helper;

internal static class RoadView
{
    internal static TextBlock Text(string value, double size = 14, bool bold = false, bool muted = false) =>
        new()
        {
            Text = value,
            FontSize = size,
            FontWeight = bold ? FontWeight.SemiBold : FontWeight.Normal,
            Opacity = muted ? 0.72 : 1,
            VerticalAlignment = VerticalAlignment.Center,
            TextWrapping = TextWrapping.Wrap
        };

    internal static Button Button(string title, Action onClick, bool primary = false)
    {
        var button = new Button
        {
            Content = title,
            Padding = new Thickness(13, 8),
            HorizontalContentAlignment = HorizontalAlignment.Center,
            VerticalAlignment = VerticalAlignment.Center
        };
        AutomationProperties.SetName(button, title);
        button.Classes.Add(primary ? "Primary" : "Basic");
        button.Click += (_, _) => onClick();
        return button;
    }

    internal static StackPanel Row(params Control[] controls)
    {
        var row = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        foreach (var child in controls) row.Children.Add(child);
        return row;
    }

    internal static Grid Columns(string widths, params Control[] controls)
    {
        var grid = new Grid { ColumnDefinitions = new ColumnDefinitions(widths), ColumnSpacing = 10 };
        for (int i = 0; i < controls.Length; i++)
        {
            Grid.SetColumn(controls[i], i);
            grid.Children.Add(controls[i]);
        }
        return grid;
    }

    internal static Grid Rows(string heights, params Control[] controls)
    {
        var grid = new Grid { RowDefinitions = new RowDefinitions(heights), RowSpacing = 12 };
        for (int i = 0; i < controls.Length; i++)
        {
            Grid.SetRow(controls[i], i);
            grid.Children.Add(controls[i]);
        }
        return grid;
    }

    internal static Border Panel(Control child, int padding = 14)
    {
        var border = new Border
        {
            Child = child,
            Padding = new Thickness(padding),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(10)
        };
        border.Bind(Border.BackgroundProperty, new DynamicResourceExtension("SukiCardBackground"));
        border.Bind(Border.BorderBrushProperty, new DynamicResourceExtension("SukiBorderBrush"));
        return border;
    }

    internal static Control Stat(string label, string value)
    {
        var amount = Text(value, 18, true);
        amount.Bind(TextBlock.ForegroundProperty, new DynamicResourceExtension("SukiPrimaryColor"));
        return new StackPanel { Spacing = 4, Children = { Text(label, 12, muted: true), amount } };
    }

    internal static string CardKey(JToken card) =>
        card.Value<string>("id") + ":" + (card.Value<int?>("grade") ?? card.Value<int>("upgrade_count"));

    internal static string Mechanic(string? key) => key switch
    {
        "exam_review" => "好印象",
        "exam_lesson_buff" => "集中",
        "exam_card_play_aggressive" => "干劲",
        "exam_parameter_buff" => "好调",
        "exam_concentration" => "强气",
        "exam_full_power" => "全力",
        _ => key ?? ""
    };
}
