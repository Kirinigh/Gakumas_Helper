using System;
using System.IO;
using System.Diagnostics;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace MFAAvalonia.Helper;

/// <summary>One local, non-interactive archive worker owned by the management window.</summary>
internal sealed class FormationClient(int profile) : IDisposable
{
    private Process? _worker;

    private Process Start()
    {
        if (profile is < 1 or > 999999)
            throw new InvalidOperationException("请先在任务设置里填写有效的档案编号。");
        var folder = AppPaths.InstallRoot;
        var start = new ProcessStartInfo(Path.Combine(folder, "python", "python.exe"))
        {
            WorkingDirectory = folder,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardInputEncoding = new UTF8Encoding(false),
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        foreach (var arg in new[] { "-B", "-X", "utf8", Path.Combine(folder, "tools", "idol_road", "library_bridge.py") })
            start.ArgumentList.Add(arg);
        var worker = Process.Start(start) ?? throw new IOException("无法启动编成管理。");
        worker.ErrorDataReceived += (_, e) =>
        {
            if (!string.IsNullOrWhiteSpace(e.Data)) LoggerHelper.Warning(e.Data);
        };
        worker.BeginErrorReadLine();
        return worker;
    }

    public async Task<JObject> Request(string action, JObject? deck = null, string? name = null,
        JObject? document = null, string? path = null, int[]? previous = null, int[]? ordered = null)
    {
        var worker = _worker ??= Start();
        var request = new
        {
            profile, action, name, document, path, previous, ordered,
            id = deck?.Value<int>("id"),
            original_name = deck?.Value<string>("name"),
            fingerprint = deck?.Value<string>("fingerprint")
        };
        using var timer = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        var line = JsonConvert.SerializeObject(request, Formatting.None);
        await worker.StandardInput.WriteLineAsync(line.AsMemory(), timer.Token);
        var response = await worker.StandardOutput.ReadLineAsync(timer.Token);
        if (string.IsNullOrEmpty(response))
            throw new IOException("编成库进程已退出。请检查开发版文件是否完整。");
        var result = JObject.Parse(response);
        if (result.Value<string>("error") is string error)
            throw new InvalidOperationException(error);
        return result;
    }

    public void Dispose()
    {
        if (_worker is not { } worker) return;
        _worker = null;
        worker.StandardInput.Dispose();
        if (!worker.WaitForExit(500)) worker.Kill();
        worker.Dispose();
    }
}
