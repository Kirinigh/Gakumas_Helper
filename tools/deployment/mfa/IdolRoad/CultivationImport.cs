using System;
using System.IO;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Platform.Storage;
using Newtonsoft.Json.Linq;
using static MFAAvalonia.Helper.MemoryView;
using static MFAAvalonia.Helper.RoadView;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;

namespace MFAAvalonia.Helper;

internal sealed class CultivationImport : StackPanel
{
    private readonly Option _option;
    private readonly Action _save;
    private readonly TextBlock _message = Text("", 12, muted: true);
    private readonly StackPanel _preview = new() { Spacing = 6 };
    private readonly Button _open;
    private bool _attached;

    internal CultivationImport(Option option, Action save)
    {
        _option = option;
        _save = save;
        Name = "CultivationImport";
        Margin = new Thickness(8, 4);
        Spacing = 6;
        (option.Data ??= new()).TryAdd("blueprint", "");
        AttachedToVisualTree += (_, _) => _attached = true;
        DetachedFromVisualTree += (_, _) => _attached = false;
        _open = Small(L("选择文件…", "選擇檔案…"), L("导入编成方案", "匯入編成方案"), Pick);
        _open.Name = "FormationFile";
        Children.Add(Columns("*,Auto", Text(L("导入编成方案", "匯入編成方案"), 14, true), _open));
        Children.Add(_preview);
        Children.Add(_message);
        ShowSaved();
    }

    private void ShowSaved()
    {
        _preview.Children.Clear();
        var saved = CultivationData.Read(_option, "blueprint");
        if (saved.HasValues)
        {
            var clear = Small(L("移除", "移除"), L("移除已导入方案", "移除已匯入方案"), () =>
            {
                CultivationData.Write(_option, "blueprint", new JObject());
                _save();
                ShowSaved();
            });
            clear.Name = "FormationForget";
            _preview.Children.Add(Columns("*,Auto", Text(saved.Value<string>("summary") ?? "", 13), clear));
        }
        _message.Text = L("仅用于匹配的自动编成。手选、专用策略和练卡按原设置。", "只用於相符的自動編成。手選、專用策略及練卡依原設定。");
    }

    private async void Pick()
    {
        if (TopLevel.GetTopLevel(this) is not Window owner) return;
        try
        {
            var files = await owner.StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions
            {
                Title = L("选择编成方案", "選擇編成方案"),
                AllowMultiple = false,
                FileTypeFilter = [new FilePickerFileType("JSON") { Patterns = ["*.json"] }]
            });
            if (files.Count == 0) return;
            await using var stream = await files[0].OpenReadAsync();
            using var reader = new StreamReader(stream);
            await Preview(await reader.ReadToEndAsync());
        }
        catch (Exception ex) { _message.Text = ex.Message; }
    }

    internal async Task Preview(string json)
    {
        _open.IsEnabled = false;
        ShowSaved();
        try
        {
            var result = await MemoryLibrary.Request(new { action = "formation_preview", document = JObject.Parse(json) });
            if (!_attached || !IsEffectivelyEnabled || !Instances.RootViewModel.Idle) return;
            var target = (JObject)result["targets"]!;
            var data = (JObject)result["names"]!;
            string mode = target.Value<string>("mode") switch
            {
                "produce-007" or "hif" => L("H.I.F. 选拔", "H.I.F. 選拔"),
                "produce-004" or "produce-005" or "nia" => "N.I.A.",
                "produce-008" => L("H.I.F. 本战", "H.I.F. 本戰"),
                _ => "初"
            };
            var lines = $"{result["title"]} · {mode}  {target["main_attr"]}";
            foreach (var side in new[] { "support", "memory" })
            {
                if (data[side] is not JArray cards) continue;
                string part = side == "support" ? "支援" : L("回忆", "回憶");
                if (result["sets"]?[side] is { } set) part += L($"（原 {set} 号）", $"（原 {set} 號）");
                lines += "\n" + part + "  " + string.Join("、", cards.Values<string>());
            }
            var confirm = RoadView.Button(L("确认使用", "確認使用"), () =>
            {
                if (!_attached || !Instances.RootViewModel.Idle) return;
                target["summary"] = lines;
                CultivationData.Write(_option, "blueprint", target);
                _save();
                ShowSaved();
            }, true);
            confirm.Name = "FormationApply";
            _preview.Children.Clear();
            _preview.Children.Add(Text(lines, 13));
            _preview.Children.Add(Row(confirm, RoadView.Button(L("取消", "取消"), ShowSaved)));
            _message.Text = L("原套组号只供参考。按当前库存匹配，缺卡的一侧沿用自动方案。写入位置和授权仍按本任务设置。",
                              "原套組號僅供參考。依目前庫存比對，缺卡的一側沿用自動方案。寫入位置和授權仍依本任務設定。");
        }
        catch (Exception ex) { _message.Text = ex.Message; }
        finally { _open.IsEnabled = true; }
    }
}
