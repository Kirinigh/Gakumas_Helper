using System;
using System.IO;
using System.Collections.Generic;
using Avalonia.Media.Imaging;

namespace MFAAvalonia.Helper;

/// <summary>The tower and memory picker resolve the same per-idol thumbnails and aliases.</summary>
internal sealed class SkillCardArt : IDisposable
{
    private readonly Dictionary<string, Bitmap> _pictures = new();
    private readonly string _art;
    private readonly string _bundledArt = Path.Combine(AppPaths.InstallRoot, "data", "idol_road", "card-art");
    private Dictionary<string, string>? _artAliases;

    internal SkillCardArt()
    {
        _art = Path.Combine(AppPaths.InstallRoot, ".local", "card-art");
        var pictures = Path.Combine(AppPaths.InstallRoot, ".local", "card-art.txt");
        try
        {
            if (File.Exists(pictures))
            {
                var path = File.ReadAllText(pictures).Trim();
                if (Path.IsPathFullyQualified(path) && !path.StartsWith(@"\\") && Directory.Exists(path)) _art = path;
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            LoggerHelper.Warning($"无法读取本地卡图配置，使用默认目录。{error.Message}");
        }
    }

    private Dictionary<string, string> ReadArtAliases()
    {
        var path = Path.Combine(_bundledArt, "aliases.json");
        try
        {
            if (File.Exists(path))
                return Newtonsoft.Json.JsonConvert.DeserializeObject<Dictionary<string, string>>(File.ReadAllText(path)) ?? new();
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or Newtonsoft.Json.JsonException)
        {
            LoggerHelper.Warning($"无法读取随包卡图别名，仍可使用同名图片。{error.Message}");
        }
        return new();
    }

    private Bitmap? ReadPicture(string folder, string asset)
    {
        if (string.IsNullOrEmpty(asset) || asset.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0) return null;
        var path = Path.Combine(folder, asset + ".png");
        if (_pictures.TryGetValue(path, out var picture)) return picture;
        if (!File.Exists(path)) return null;
        try
        {
            using var file = File.OpenRead(path);
            return _pictures[path] = Bitmap.DecodeToWidth(file, 72);
        }
        // Avalonia.Skia 11.3.12 can throw NullReferenceException in DecodeToWidth on an empty or unreadable file.
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or ArgumentException
                                      or InvalidOperationException or NullReferenceException)
        {
            LoggerHelper.Warning($"无法读取卡图 {asset}。{error.Message}");
            return null;
        }
    }

    internal Bitmap? Get(string asset)
    {
        // Personal artwork is keyed by the requested card, even when two bundled images are identical.
        var bitmap = ReadPicture(_art, asset) ?? ReadPicture(_bundledArt, asset);
        if (bitmap == null && (_artAliases ??= ReadArtAliases()).TryGetValue(asset, out var alias))
            bitmap = ReadPicture(_bundledArt, alias);
        return bitmap;
    }

    internal Bitmap? Item(string asset, string data)
    {
        string key = "pitem:" + asset;
        if (_pictures.TryGetValue(key, out var cached)) return cached;
        try
        {
            using var bytes = new MemoryStream(Convert.FromBase64String(data));
            return _pictures[key] = new Bitmap(bytes);
        }
        catch (Exception error) when (error is IOException or ArgumentException or FormatException
                                      or InvalidOperationException or NullReferenceException)
        {
            LoggerHelper.Warning($"无法读取 P 道具图标 {asset}。{error.Message}");
            return null;
        }
    }

    public void Dispose()
    {
        foreach (var picture in _pictures.Values) picture.Dispose();
        _pictures.Clear();
    }
}
