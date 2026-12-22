// Load the same task definitions as MFA. No GUI, processor, controller or queue is started.
using System.Reflection;
using System.Runtime.CompilerServices;
using MFAAvalonia.Extensions.MaaFW;
using MFAAvalonia.Helper.Converters;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Job = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceTask;
using Option = MFAAvalonia.Extensions.MaaFW.MaaInterface.MaaInterfaceSelectOption;

internal static class LoaderCheck
{
    private const string Target = "偶像之路目标偶像", Mode = "偶像之路运行模式";
    private const string Memory = "偶像之路自动回忆", Strategy = "偶像之路出牌策略";
    private const string Stars = "偶像之路必须三星", Retry = "偶像之路失败重试次数";
    private const string Count = "idol_road_retry_times", Operation = "偶像之路高分操作";
    private const string Relock = "偶像之路重新锁种", Settings = "偶像之路搜索设置";
    private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;
    private static readonly MethodInfo Update = typeof(TaskLoader).GetMethod("UpdateOptions", Private)!;
    private static readonly Type Drag = Update.GetParameters()[0].ParameterType;
    private static readonly FieldInfo Item = Drag.GetFields(Private | BindingFlags.Public)
        .Single(f => f.FieldType == typeof(Job));

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }

    private static (MaaInterface ui, Job task) Read(string path)
    {
        var doc = JObject.Parse(File.ReadAllText(path));
        var serializer = new JsonSerializer();
        serializer.Converters.Add(new MaaInterfaceSelectOptionConverter(false));
        var ui = new JObject { ["option"] = doc["option"] }.ToObject<MaaInterface>(serializer)!;
        var task = doc["task"]!.Single(x => x.Value<string>("entry") == "IdolRoad").ToObject<Job>(serializer)!;
        return (ui, task);
    }

    private static void Load((MaaInterface ui, Job task) target, Job saved)
    {
        // Only the view model's backing field is needed. Constructors would connect to a live instance.
        var drag = RuntimeHelpers.GetUninitializedObject(Drag);
        Item.SetValue(drag, saved);
        Update.Invoke(new TaskLoader(target.ui, null!), [drag, target.task]);
    }

    private static Option Child(IEnumerable<Option> options, string name) => options.Single(x => x.Name == name);
    private static Option ModeOf(Job job) => Child(job.Option!, Mode);
    private static Option RetryValue(string value) => new() { Name = Retry, Data = new() { [Count] = value } };
    private static Job Legacy() => new()
    {
        Name = "偶像之路", Entry = "IdolRoad", Check = false, RepeatCount = 4,
        Option = [new() { Name = Target, Index = 3 }, new() { Name = Memory, Index = 1 },
                  new() { Name = Strategy, Index = 3 }, new() { Name = Stars, Index = 1 }, RetryValue("7")]
    };

    private static void Verify(Job task, int memory = 1, int strategy = 3, int stars = 1, string retry = "7")
    {
        var all = task.Option!;
        var mode = ModeOf(task);
        var sub = mode.SubOptions!;
        Require(all.Count == 2 && Child(all, Target).Index == 3 && mode.Index == 0, "target or default mode");
        Require(task.Check == false && task.RepeatCount == 4, "queue state changed");
        Require(Child(sub, Memory).Index == memory && Child(sub, Strategy).Index == strategy
            && Child(sub, Stars).Index == stars && Child(sub, Retry).Data![Count] == retry, "climb values");
    }

    private static void Reject((MaaInterface ui, Job task) target, Job saved, string cause)
    {
        string before = JsonConvert.SerializeObject(saved);
        try { Load(target, saved); }
        catch (TargetInvocationException e) when (e.InnerException is InvalidDataException failure)
        {
            Require(failure.Message.Contains(cause) && JsonConvert.SerializeObject(saved) == before,
                $"unclear or non-atomic failure for {cause}");
            return;
        }
        throw new InvalidOperationException($"migration silently accepted {cause}");
    }

    public static void Main(string[] args)
    {
        if (args.Length is not (2 or 3) || args.Length == 3 && args[2] != "--v105-control")
            throw new ArgumentException("Expected old-interface new-interface [--v105-control]");
        var old = Read(args[0]);
        var current = Read(args[1]);
        Require(old.task.Option!.Select(o => o.Name).SequenceEqual([Target, Memory, Strategy, Stars, Retry]),
            "wrong base");
        Require(current.ui.Option![Mode].DefaultCase == "climb"
            && current.ui.Option[Mode].Cases![0].Name == "climb", "default mode must remain climb");
        Require(current.ui.Option[Strategy].Cases![3].Name == "Rust GNRPA", "strategy order changed");
        var legacy = Legacy();
        Load(old, legacy);
        Require(legacy.Option!.Count == 5 && Child(legacy.Option, Strategy).Index == 3
            && Child(legacy.Option, Retry).Data![Count] == "7", "unchanged old interface");
        Load(current, legacy);
        if (args.Length == 3)
        {
            Verify(legacy, 0, 0, 0, "2");
            Console.WriteLine("CONTROL v1.0.5 reproduced all four lost settings");
            return;
        }
        Verify(legacy);
        var saved = legacy.Clone();
        Load(current, saved);
        Load(current, saved);
        Verify(saved);
        var sub = ModeOf(saved).SubOptions!;
        Require(sub.Count == 4, "duplicated child or automatic high score");
        var inputs = Child(sub, Retry).Data!.ToDictionary(pair => pair.Key, pair => pair.Value!);
        var retryNode = JObject.Parse(current.ui.Option[Retry].GenerateProcessedPipeline(inputs));
        Require((int?)retryNode["IdolRoadRetryConfirm"]?["max_hit"] == 7, "retry limit was not applied");
        var policy = current.ui.Option[Strategy].Cases![Child(sub, Strategy).Index!.Value];
        Require((string?)policy.PipelineOverride!["IdolRoadStart"]["action"]?["param"]?
            ["custom_action_param"]?["algorithm"] == "rust-gnrpa", "strategy was not applied");
        var emptyChild = Legacy();
        emptyChild.Option!.Add(new() { Name = Mode, Index = 0, SubOptions = [
            new() { Name = Strategy }, new() { Name = Retry, Data = new() }] });
        Load(current, emptyChild);
        Verify(emptyChild);
        var partial = Legacy();
        partial.Option!.RemoveAll(o => o.Name == Stars || o.Name == Memory);
        Load(current, partial);
        Verify(partial, 0, 3, 0);
        var mixed = Legacy();
        mixed.Option!.Add(new() { Name = Mode, Index = 0, SubOptions = [
            new() { Name = Strategy, Index = 2 }, RetryValue("11"), new() { Name = Settings,
            Data = new() { ["road_profile"] = "42" } }] });
        var other = new Job { Entry = "IdolRoad", Check = false, RepeatCount = 4, Option = mixed.Option };
        Load(current, mixed);
        Verify(mixed, strategy: 2, retry: "11");
        Require(Child(ModeOf(mixed).SubOptions!, Settings).Data!["road_profile"] == "42", "archive profile lost");
        Child(ModeOf(mixed).SubOptions!, Retry).Data![Count] = "9";
        Load(current, other);
        Verify(other, strategy: 2, retry: "11");
        Verify(mixed, strategy: 2, retry: "9");
        Require(!ReferenceEquals(ModeOf(mixed), ModeOf(other)), "shared instance");
        var explicitMode = Legacy();
        explicitMode.Option!.Add(new() { Name = Mode, Index = 1, SubOptions = [
            new() { Name = Settings, Data = new() { ["road_profile"] = "14", ["road_deck"] = "17" } },
            new() { Name = Operation, Index = 0 }] });
        Load(current, explicitMode);
        var nested = ModeOf(explicitMode);
        Require(nested.Index == 1 && Child(nested.SubOptions!, Settings).Data!["road_deck"] == "17",
            "explicit archive choice lost");
        nested.Index = 0;
        Load(current, explicitMode);
        Verify(explicitMode);
        var foreign = Read(args[1]);
        foreign.task.Entry = "Other";
        var unrelated = Legacy();
        unrelated.Entry = "Other";
        Load(foreign, unrelated);
        Verify(unrelated, 0, 0, 0, "2");
        foreach (int i in new[] { 1, 2, 3, 4, 5 })
        {
            var previous = new Option { Name = Mode, Index = i,
                SubOptions = [new() { Name = Relock, Index = 0 }] };
            TaskLoader.SetDefaultOptionValue(current.ui, previous);
            var op = Child(previous.SubOptions!, Operation);
            Require(op.Index == 0 && current.ui.Option[Operation].Cases![0].Name == "search"
                && Child(op.SubOptions!, Relock).Index == 1, "legacy live action enabled");
        }
        var bad = Legacy();
        bad.Option!.Add(new() { Name = Mode, Index = 42 });
        Reject(current, bad, "运行模式");
        bad = Legacy();
        Child(bad.Option!, Strategy).Index = 123;
        Reject(current, bad, Strategy);
        bad = Legacy();
        Child(bad.Option!, Retry).Data![Count] = "0";
        Reject(current, bad, "重试次数");
        bad = Legacy();
        bad.Option!.Add(RetryValue("3"));
        Reject(current, bad, Retry);
        bad = Legacy();
        bad.Option!.Add(new() { Name = Mode, Index = 0, SubOptions = [RetryValue("7"), RetryValue("8")] });
        Reject(current, bad, Retry);
        var broken = Read(args[1]);
        broken.ui.Option![Mode].Cases![0].Option!.Remove(Stars);
        Reject(broken, Legacy(), Stars);
        broken = Read(args[1]);
        broken.ui.Option![Mode].DefaultCases = ["auto"];
        Reject(broken, Legacy(), "默认爬塔");
        Console.WriteLine("PASS old, defaults, clone/reload, pipeline, empty child, partial, mixed, profile isolation, unrelated task, 5 legacy modes, 7 rejections");
    }
}
