using System.Text.Json;
using Sdcb.SimdPaddleOCR;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Small;
#if GKH_OCR_MEDIUM
using Sdcb.SimdPaddleOCR.Models.ChineseV6Medium;
#endif

if (args.Length is < 2 or > 3)
    throw new ArgumentException("Expected backend, model and an optional Maa model directory.");

var backend = args[0] switch
{
    "cpu" => OcrBackend.Cpu,
    "vulkan" => OcrBackend.Vulkan,
    "auto" => OcrBackend.Auto,
    _ => throw new ArgumentException("Unknown OCR backend."),
};
var recognizerOptions = new PaddleOcrRecognizerOptions { Backend = backend };
var options = new PaddleOcrOptions
{
    Detector = new() { Backend = backend },
    Recognizer = recognizerOptions,
    UseDirectionClassification = false,
    DetIntraOpThreads = 4,
    LineWorkerCount = 2,
};

using var models = args[1] switch
{
    "small" => PaddleOcrModelSet.Load(ChineseV6SmallModels.Default),
#if GKH_OCR_MEDIUM
    "medium" => PaddleOcrModelSet.Load(ChineseV6MediumModels.Default),
#endif
    "maa" when args.Length == 3 => PaddleOcrModelSet.Load(Path.Combine(args[2], "det.onnx"), null,
        Path.Combine(args[2], "rec.onnx"), Path.Combine(args[2], "keys.txt")),
    _ => throw new ArgumentException("Unknown OCR model."),
};
using var all = new PaddleOcrAll(models.DetectionModel, null, models.RecognitionModel,
    models.DictionaryUtf8.Span, options);
using var recognizer = new PaddleOcrRecognizer(models.RecognitionModel, models.DictionaryUtf8.Span, recognizerOptions);

Console.WriteLine("{\"ready\":true,\"gray8\":true,\"raw8\":true}");
using var input = Console.OpenStandardInput();
var requests = new RequestReader(input);
while (requests.ReadLine() is { } message)
{
    bool binary = false;
    try
    {
        using var request = JsonDocument.Parse(message);
        var root = request.RootElement;
        binary = root.TryGetProperty("raw8", out var raw);
        int width = root.GetProperty("width").GetInt32(), height = root.GetProperty("height").GetInt32();
        if (width is < 1 or > 2048 || height is < 1 or > 2048)
            throw new ArgumentException("Invalid image size.");
        bool grayscale = root.TryGetProperty("gray8", out var gray) && gray.GetBoolean();
        byte[] pixels;
        if (binary)
        {
            if (!raw.GetBoolean() || !grayscale || root.TryGetProperty("pixels", out _))
                throw new ArgumentException("Invalid raw8 request.");
            pixels = requests.ReadPlane(width * height);
        }
        else
            pixels = root.GetProperty("pixels").GetBytesFromBase64();
        if (grayscale)
        {
            if (pixels.Length != width * height)
                throw new ArgumentException("Invalid grayscale image size.");
            var bgr = new byte[pixels.Length * 3];
            for (int src = 0, dst = 0; src < pixels.Length; src++, dst += 3)
                bgr[dst] = bgr[dst + 1] = bgr[dst + 2] = pixels[src];
            pixels = bgr;
        }
        else if (pixels.Length != width * height * 3)
            throw new ArgumentException("Invalid BGR image size.");

        if (root.GetProperty("only_rec").GetBoolean())
        {
            var result = recognizer.Recognize(pixels, width, height);
            Console.WriteLine(JsonSerializer.Serialize(new { lines = new[] { new Line(result.Text, result.Score, 0, 0, width, height) } }));
            continue;
        }

        var lines = all.Run(pixels, width, height).Lines.Select(line =>
        {
            var box = line.Box;
            return new Line(line.Text, line.RecognitionScore,
                Math.Min(Math.Min(box.X1, box.X2), Math.Min(box.X3, box.X4)),
                Math.Min(Math.Min(box.Y1, box.Y2), Math.Min(box.Y3, box.Y4)),
                Math.Max(Math.Max(box.X1, box.X2), Math.Max(box.X3, box.X4)),
                Math.Max(Math.Max(box.Y1, box.Y2), Math.Max(box.Y3, box.Y4)));
        });
        Console.WriteLine(JsonSerializer.Serialize(new { lines }));
    }
    catch (Exception error)
    {
        Console.WriteLine(JsonSerializer.Serialize(new { error = error.Message }));
        // Never interpret the tail of a failed binary frame as a new request.
        if (binary)
            break;
    }
}

// Both formats share stdin. A single read can contain a JSON header, a plane
// with embedded newlines and even the next request. Keep the read-ahead bytes.
sealed class RequestReader(Stream input)
{
    readonly byte[] buffer = new byte[65536];
    int start, end;
    bool skipLF;

    bool Fill()
    {
        if (start < end)
            return true;
        start = 0;
        end = input.Read(buffer);
        return end != 0;
    }

    public ReadOnlyMemory<byte>? ReadLine()
    {
        using var line = new MemoryStream();
        while (Fill())
        {
            if (skipLF)
            {
                skipLF = false;
                if (buffer[start] == '\n')
                    start++;
            }
            var available = buffer.AsSpan(start, end - start);
            int newline = available.IndexOfAny((byte)'\n', (byte)'\r');
            if (newline < 0)
            {
                line.Write(available);
                start = end;
                continue;
            }
            line.Write(available[..newline]);
            skipLF = available[newline] == '\r';
            start += newline + 1;
            return line.GetBuffer().AsMemory(0, (int)line.Length);
        }
        if (line.Length == 0)
            return null;
        return line.GetBuffer().AsMemory(0, (int)line.Length);
    }

    public byte[] ReadPlane(int size)
    {
        // The binary sender writes a literal LF, never a text-mode CRLF.
        if (skipLF)
            throw new ArgumentException("Expected LF after raw8 header.");
        var plane = new byte[size];
        int prefix = Math.Min(size, end - start);
        buffer.AsSpan(start, prefix).CopyTo(plane);
        start += prefix;
        input.ReadExactly(plane.AsSpan(prefix));
        return plane;
    }
}

record Line(string Text, float Score, float Left, float Top, float Right, float Bottom);
