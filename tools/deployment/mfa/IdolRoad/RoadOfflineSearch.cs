using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using MFAAvalonia.Extensions.MaaFW;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;

namespace MFAAvalonia.Helper;

internal static class RoadOfflineSearch
{
    private static string? Selected(List<Option>? options, string name, out Option? option)
    {
        option = null;
        if (options == null || MaaProcessor.Interface?.Option?.TryGetValue(name, out var definition) != true)
            return null;
        foreach (var candidate in options)
        {
            if (candidate.Name != name) continue;
            if (option != null) return null;
            option = candidate;
        }
        if (option?.Index is not int index || index < 0) return null;
        return definition.Cases?.ElementAtOrDefault(index)?.Name;
    }

    // Inspect the requested queue without changing resource or controller support flags.
    internal static bool OnlyLocal(IEnumerable<MaaInterface.MaaInterfaceTask?> tasks)
    {
        var found = false;
        foreach (var task in tasks)
        {
            if (!IsLocal(task)) return false;
            found = true;
        }
        return found;
    }

    internal static bool IsLocal(MaaInterface.MaaInterfaceTask? task)
    {
        if (task?.Entry != "IdolRoad") return false;
        if (Selected(task.Option, RoadControls.TaskMode, out var mode) != "auto") return false;
        if (Selected(mode?.SubOptions, RoadControls.Operation, out var operation) != "search") return false;
        return Selected(operation?.SubOptions, RoadControls.Relock, out _) == "No";
    }

    // MFA serializes the input fields, switches and search goal as separate
    // pipeline overrides. Pass only this task's nodes to the local worker.
    private static string SearchNodes(string pipeline)
    {
        var nodes = new JObject();
        var settings = new JsonMergeSettings { MergeArrayHandling = MergeArrayHandling.Replace };
        foreach (var part in JArray.Parse(pipeline).OfType<JObject>())
        {
            foreach (var field in part.Properties())
            {
                if (field.Name is not ("IdolRoad" or "IdolRoadSearch" or "IdolRoadSearchSettings" or "IdolRoadNavigate"))
                    continue;
                if (nodes[field.Name] is JObject current)
                    current.Merge(field.Value, settings);
                else
                    nodes[field.Name] = field.Value;
            }
        }
        return nodes.ToString(Formatting.None);
    }

    internal static async Task<bool> RunAsync(string pipeline, Action<string> report,
        Action<string> error, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        var input = SearchNodes(pipeline);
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
        foreach (var arg in new[] { "-B", "-u", "-X", "utf8", "tools/idol_road/manage.py", "--task-search" })
            start.ArgumentList.Add(arg);

        using var worker = Process.Start(start) ?? throw new IOException("无法启动偶像之路离线搜索。");
        try
        {
            var errors = worker.StandardError.ReadToEndAsync(token);
            await worker.StandardInput.WriteAsync(input.AsMemory(), token);
            worker.StandardInput.Close();
            while (await worker.StandardOutput.ReadLineAsync(token) is { } line)
                report(line);
            await worker.WaitForExitAsync(token);
            var detail = (await errors).Trim();
            if (worker.ExitCode == 0) return true;
            error(detail.Length > 0 ? detail : $"离线搜索进程退出，退出码 {worker.ExitCode}");
            return false;
        }
        finally
        {
            // A stopped search must also release the Rust worker and its threads.
            if (!worker.HasExited)
            {
                try { worker.Kill(entireProcessTree: true); }
                catch (InvalidOperationException) when (worker.HasExited) { }
                await worker.WaitForExitAsync(CancellationToken.None);
            }
        }
    }
}
