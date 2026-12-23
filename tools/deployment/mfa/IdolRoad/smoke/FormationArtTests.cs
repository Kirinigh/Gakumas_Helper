using System.Reflection;
using Avalonia.Controls;
using Newtonsoft.Json.Linq;
using SkiaSharp;
using SukiUI.Controls;

// Exercise the actual component without opening the manager or starting its archive worker.
internal static class FormationArtTests
{
    public static void Run()
    {
        var install = AppContext.BaseDirectory;
        var temp = Directory.CreateTempSubdirectory("formation-art-");
        try
        {
            AppContext.SetData("APP_CONTEXT_BASE_DIRECTORY", temp.FullName + Path.DirectorySeparatorChar);
            Check(temp.FullName);
        }
        finally
        {
            AppContext.SetData("APP_CONTEXT_BASE_DIRECTORY", install);
            temp.Delete(recursive: true);
        }
    }

    private static void Check(string root)
    {
        var gallery = Directory.CreateDirectory(Path.Combine(root, "data", "idol_road", "card-art")).FullName;
        var local = Path.Combine(root, ".local", "card-art");
        using var pixels = new SKBitmap(72, 72);
        pixels.Erase(SKColors.Blue);
        using var png = pixels.Encode(SKEncodedImageFormat.Png, 100);
        File.WriteAllBytes(Path.Combine(gallery, "card.png"), png.ToArray());
        File.WriteAllBytes(Path.Combine(root, "outside.png"), png.ToArray());
        var aliases = Path.Combine(gallery, "aliases.json");
        File.WriteAllText(aliases, """{"role-hski":"card","escape":"../../../outside","chain":"role-hski"}""");

        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic;
        var type = typeof(MFAAvalonia.Helper.AppPaths).Assembly.GetType("MFAAvalonia.Helper.FormationWindow", true)!;
        using var window = (SukiWindow)Activator.CreateInstance(type, flags, null, [1, 0, false], null)!;
        var art = type.GetMethod("Art", flags)!;
        var deck = new JObject { ["document"] = new JObject { ["tower_id"] = "tower_001-hski" } };
        Control Read(string name)
        {
            var card = new JObject { ["asset"] = name, ["character"] = name == "role" };
            return (Control)art.Invoke(window, [card, deck])!;
        }

        var original = (Image)Read("card");
        if (original.Source == null || !ReferenceEquals(((Image)Read("role")).Source, original.Source))
            throw new Exception("The bundled role alias should reuse the decoded artwork.");
        if (Read("unknown") is not Border || Read("escape") is not Border || Read("chain") is not Border)
            throw new Exception("An unresolved image must fall back to its rarity.");

        Directory.CreateDirectory(local);
        File.WriteAllBytes(Path.Combine(local, "role-hski.png"), []);
        if (!ReferenceEquals(((Image)Read("role")).Source, original.Source))
            throw new Exception("An invalid personal image should not hide the bundled one.");
        File.WriteAllBytes(Path.Combine(local, "role-hski.png"), png.ToArray());
        if (((Image)Read("role")).Source is not { } custom || ReferenceEquals(custom, original.Source)
            || !ReferenceEquals(((Image)Read("card")).Source, original.Source))
            throw new Exception("A personal override must apply only to the requested asset.");
    }
}
