using System;
using System.Linq;
using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

// Both editors render their own data. An import preview never decides which
// fields are copied, or which row is the main memory.
internal static class CardPreview
{
    internal const int Thumbnail = 66;
    internal const int ImportSize = 58;

    internal static int GalleryColumns(double width) => Math.Max(1, (int)((width - 16) / (Thumbnail + 14)));

    internal static Button Choice(Control picture, string title, string details, Action pick)
    {
        var button = Tile(picture, title, pick);
        button.Padding = new Thickness(3);
        button.HorizontalContentAlignment = HorizontalAlignment.Center;
        AutomationProperties.SetHelpText(button, details);
        Details(button, details);
        return button;
    }

    internal static Grid Highlight(Button button, bool selected, out Border outline)
    {
        outline = new Border { BorderThickness = new Thickness(2), CornerRadius = new CornerRadius(9),
            BorderBrush = Brush.Parse("#4387FF"), Opacity = selected ? 1 : 0, IsHitTestVisible = false };
        return new Grid { Margin = new Thickness(3), Children = { button, outline } };
    }

    internal static Grid Equal(params Control[] cells)
    {
        var row = Columns(string.Join(",", Enumerable.Repeat("*", cells.Length)), cells);
        row.ColumnSpacing = 6;
        return row;
    }

    internal static Grid Strip(string label, params Control[] cells) =>
        Columns("58,*", Text(label, 13, true), Equal(cells));

    internal static void Details(Control control, string text)
    {
        var tip = Text(text.Trim(), 14);
        tip.MaxWidth = 346;
        ToolTip.SetTip(control, tip);
        ToolTip.SetShowDelay(control, 220);
        ToolTip.SetShowOnDisabled(control, true);
    }

    internal static Grid Marked(Control display, bool upgraded, int levels, string? state = null, string pin = "", string? badge = null)
    {
        var content = new Grid { Children = { display } };
        void Mark(string mark, string color, VerticalAlignment edge, string? label = null)
        {
            var text = Text(mark, 11, true);
            text.Name = label;
            text.Foreground = Brushes.White;
            content.Children.Add(new Border { Background = Brush.Parse(color), Child = text, CornerRadius = new CornerRadius(5),
                Padding = new Thickness(4, 1), VerticalAlignment = edge, HorizontalAlignment = HorizontalAlignment.Right });
        }
        if (!string.IsNullOrEmpty(state)) Mark(state, "#305FC0", VerticalAlignment.Top);
        else if (upgraded) Mark("＋", "#305FC0", VerticalAlignment.Top);
        if (levels > 0) Mark($"定制{levels}", "#E529405D", VerticalAlignment.Bottom, badge);
        if (pin.Length > 0)
        {
            var text = Text(pin, 10, true);
            text.Foreground = Brushes.White;
            content.Children.Add(new Border { Child = text, Background = Brush.Parse("#EC35425E"), CornerRadius = new CornerRadius(4),
                Padding = new Thickness(3, 0), VerticalAlignment = levels > 0 ? VerticalAlignment.Top : VerticalAlignment.Bottom,
                HorizontalAlignment = HorizontalAlignment.Left });
        }
        return content;
    }

    internal static Grid Cell(Grid icon, string title, string? details)
    {
        icon.MaxWidth = 84;
        icon.Background = Brushes.Transparent;
        AutomationProperties.SetName(icon, title);
        if (!string.IsNullOrWhiteSpace(details)) Details(icon, details);
        return icon;
    }
}
