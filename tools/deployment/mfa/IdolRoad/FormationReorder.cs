using System;
using System.Linq;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Animation;
using Avalonia.Controls;
using Avalonia.Controls.Templates;
using Avalonia.Layout;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Markup.Xaml.MarkupExtensions;
using Avalonia.Media;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Newtonsoft.Json.Linq;
using static MFAAvalonia.Helper.RoadView;

namespace MFAAvalonia.Helper;

internal sealed partial class FormationWindow
{
    private const double RowHeight = 82;
    private static readonly Cursor GripCursor = new(StandardCursorType.SizeAll);
    private readonly DispatcherTimer _autoScroll = new() { Interval = TimeSpan.FromMilliseconds(60) };
    private readonly Canvas _dragLayer = new() { IsHitTestVisible = false, Name = "FormationDragLayer" };
    private FormationRow? _source;
    private Point _pointerPosition;
    private Point _grabOffset;
    private double _leftEdge;
    private IPointer? _pointer;
    private int _destination = -1;
    private bool _dragging;

    // The slot owns its number. Only the card leaves the slot during a drag.
    private sealed class FormationRow : ListBoxItem
    {
        private readonly Border _slot = new() { Margin = new Thickness(0, 3, 0, 3), ClipToBounds = false };
        private readonly Border _highlight = new() { CornerRadius = new CornerRadius(8) };
        private readonly TranslateTransform _shift = new();
        public Border Card { get; } = new()
        {
            Name = "FormationCard", CornerRadius = new CornerRadius(9), BorderThickness = new Thickness(1)
        };

        public FormationRow(JObject deck, TextBlock title, string subtitle)
        {
            Tag = deck;
            Height = RowHeight;
            Margin = new Thickness(0);
            Padding = new Thickness(0);
            // Neighbour cards slide by one slot. Only the list viewport clips them.
            ClipToBounds = false;
            HorizontalContentAlignment = HorizontalAlignment.Stretch;
            var number = Text(deck["number"]!.ToString(), 14, bold: true, muted: true);
            number.Name = "FormationNumber";
            number.TextAlignment = TextAlignment.Center;
            number.TextWrapping = TextWrapping.NoWrap;
            number.IsHitTestVisible = false;

            var handle = new Border
            {
                Name = "FormationGrip", Width = 26, Background = Brushes.Transparent, Cursor = GripCursor,
                Child = new PathIcon
                {
                    Data = Geometry.Parse("M0 0h2v2H0Z M5 0h2v2H5Z M0 5h2v2H0Z M5 5h2v2H5Z M0 10h2v2H0Z M5 10h2v2H5Z"),
                    Width = 9, Height = 15, Opacity = .65, IsHitTestVisible = false
                }
            };
            ToolTip.SetTip(handle, "拖动排序，也可以按 Alt + ↑ / ↓");
            var labels = new StackPanel
            {
                Spacing = 4, Margin = new Thickness(10, 0, 0, 0),
                VerticalAlignment = VerticalAlignment.Center,
                Children = { title, Text(subtitle, 12, muted: true) }
            };
            var content = Columns("*,Auto", labels, handle);
            content.ColumnSpacing = 2;
            _highlight.Bind(Border.BackgroundProperty, new DynamicResourceExtension("SukiPrimaryColor"));
            Card.Bind(Border.BackgroundProperty, new DynamicResourceExtension("SukiCardBackground"));
            Card.Bind(Border.BorderBrushProperty, new DynamicResourceExtension("SukiBorderBrush"));
            Card.Child = new Grid { Children = { _highlight, content } };
            Card.RenderTransform = _shift;
            _shift.Transitions = new Transitions
            {
                new DoubleTransition { Property = TranslateTransform.YProperty, Duration = TimeSpan.FromMilliseconds(125) }
            };
            _slot.Child = Card;
            var row = Columns("22,*", number, _slot);
            row.ClipToBounds = false;
            row.ColumnSpacing = 4;
            Template = new FuncControlTemplate<ListBoxItem>((_, _) => row);
            PropertyChanged += (_, args) =>
            {
                if (args.Property == IsSelectedProperty || args.Property == IsPointerOverProperty)
                    UpdateHighlight();
            };
            UpdateHighlight();
        }

        private void UpdateHighlight()
        {
            _highlight.Opacity = IsSelected ? .12 : 0;
            if (!IsSelected && IsPointerOver) _highlight.Opacity = .055;
        }

        public void Shift(double offset) => _shift.Y = offset;

        public void Lift(Canvas layer)
        {
            Card.Width = Card.Bounds.Width;
            Card.Height = Card.Bounds.Height;
            Card.BoxShadow = BoxShadows.Parse("0 5 14 0 #38000000");
            _slot.Child = null;
            layer.Children.Add(Card);
        }

        public void Restore(Canvas layer)
        {
            layer.Children.Remove(Card);
            Card.Width = double.NaN;
            Card.Height = double.NaN;
            Card.BoxShadow = default;
            _slot.Child = Card;
        }
    }

    private void EnableReorder()
    {
        _list.AddHandler(InputElement.PointerPressedEvent, BeginDrag, RoutingStrategies.Tunnel);
        _list.AddHandler(InputElement.PointerMovedEvent, MoveDrag, RoutingStrategies.Tunnel);
        _list.AddHandler(InputElement.PointerReleasedEvent, EndDrag, RoutingStrategies.Tunnel);
        _list.PointerCaptureLost += (_, args) =>
        {
            if (args.Source == _list && _dragging) ResetDrag();
        };
        _list.KeyDown += async (_, args) =>
        {
            if (_busy || _dragging || args.KeyModifiers != KeyModifiers.Alt || _list.SelectedIndex < 0) return;
            if (args.Key is not (Key.Up or Key.Down)) return;
            args.Handled = true;
            int index = _list.SelectedIndex;
            await MoveRow(index, args.Key == Key.Up ? index - 1 : index + 1);
        };
        _autoScroll.Tick += (_, _) =>
        {
            var y = _pointerPosition.Y;
            if (y >= 26 && y <= _list.Bounds.Height - 26) return;
            var scroll = _list.GetVisualDescendants().OfType<ScrollViewer>().FirstOrDefault();
            if (scroll == null) return;
            scroll.Offset = new Vector(scroll.Offset.X, scroll.Offset.Y + (y < 26 ? -16 : 16));
            ShowDropPosition();
        };
    }

    private void BeginDrag(object? sender, PointerPressedEventArgs args)
    {
        if (_busy || _list.ItemCount < 2 || args.ClickCount != 1 || args.Source is not Visual child
            || !args.GetCurrentPoint(_list).Properties.IsLeftButtonPressed) return;
        var item = child.FindAncestorOfType<FormationRow>();
        if (item == null || (child != item.Card && !child.GetVisualAncestors().Contains(item.Card))) return;
        _source = item;
        _pointer = args.Pointer;
        _pointerPosition = args.GetPosition(_list);
        _grabOffset = args.GetPosition(item.Card);
    }

    private void MoveDrag(object? sender, PointerEventArgs args)
    {
        if (_source == null || args.Pointer != _pointer) return;
        if (_busy || !args.GetCurrentPoint(_list).Properties.IsLeftButtonPressed)
        {
            ResetDrag();
            return;
        }
        Point position = args.GetPosition(_list);
        if (!_dragging)
        {
            if (Math.Abs(position.Y - _pointerPosition.Y) < 6 && Math.Abs(position.X - _pointerPosition.X) < 6) return;
            _leftEdge = position.X - args.GetPosition(_source.Card).X;
            _list.SelectedItem = _source;
            args.Pointer.Capture(_list);
            _dragging = true;
            _source.Lift(_dragLayer);
            _autoScroll.Start();
        }
        args.Handled = true;
        _pointerPosition = position;
        var pointer = args.GetPosition(_dragLayer);
        var origin = _list.TranslatePoint(default, _dragLayer) ?? default;
        Canvas.SetLeft(_source.Card, Math.Max(origin.X + _leftEdge, pointer.X - _grabOffset.X));
        Canvas.SetTop(_source.Card, pointer.Y - _grabOffset.Y);
        ShowDropPosition();
    }

    private void ShowDropPosition()
    {
        if (_source == null) return;
        var point = _pointerPosition;
        int target = -1;
        if (point.X <= _list.Bounds.Width && point.X >= 0 && point.Y >= 0 && point.Y <= _list.Bounds.Height)
        {
            // Scroll offsets change during a drag. Always measure the fixed slots,
            // never the translated cards that make room for the moving item.
            for (int i = 0; i < _list.ItemCount; i++)
            {
                if (_list.Items[i] is not FormationRow row) continue;
                if (row.TranslatePoint(default, _list) is not Point offset) continue;
                target = i;
                if (point.Y < offset.Y + row.Bounds.Height) break;
            }
        }
        if (_destination == target) return;
        _destination = target;
        int source = _list.Items.IndexOf(_source);
        for (int i = 0; i < _list.ItemCount; i++)
        {
            if (_list.Items[i] is not FormationRow row) continue;
            double shift = 0;
            if (target >= 0 && i >= target && i < source) shift = RowHeight;
            if (i > source && i <= target) shift = -RowHeight;
            row.Shift(shift);
        }
    }

    private void ResetDrag()
    {
        var pointer = _pointer;
        _autoScroll.Stop();
        if (_dragging)
        {
            _source?.Restore(_dragLayer);
            foreach (var row in _list.Items.OfType<FormationRow>()) row.Shift(0);
        }
        _source = null;
        _pointer = null;
        _destination = -1;
        _dragging = false;
        if (pointer?.Captured == _list) pointer.Capture(null);
    }

    private async void EndDrag(object? sender, PointerReleasedEventArgs args)
    {
        if (_source == null || args.Pointer != _pointer) return;
        if (!_dragging)
        {
            ResetDrag();
            return;
        }
        args.Handled = true;
        _pointerPosition = args.GetPosition(_list);
        ShowDropPosition();
        int index = _list.Items.IndexOf(_source);
        int destination = _destination;
        _autoScroll.Stop();
        try
        {
            await MoveRow(index, destination);
        }
        finally
        {
            ResetDrag();
        }
    }

    private async Task MoveRow(int index, int destination)
    {
        if (_busy || index < 0 || destination < 0 || destination >= _list.ItemCount || index == destination) return;
        var visible = _list.Items.Cast<ListBoxItem>().Select(row => ((JObject)row.Tag!).Value<int>("id")).ToList();
        int moved = visible[index];
        visible.RemoveAt(index);
        visible.Insert(destination, moved);
        // Filtered-out formations keep their slots. Task settings keep their immutable IDs.
        var shown = visible.ToHashSet();
        var order = _decks.Select(deck => deck.Value<int>("id")).ToArray();
        int next = 0;
        for (int i = 0; i < order.Length; i++)
        {
            if (!shown.Contains(order[i])) continue;
            order[i] = visible[next];
            next++;
        }
        await Reload("reorder", ordered: order);
    }
}
