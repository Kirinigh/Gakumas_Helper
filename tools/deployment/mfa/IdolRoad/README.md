# 偶像之路本地 GUI 补丁

该补丁用于 Helper v1.0.5 的独立 Windows x64 开发包。正式 GUI 的来源与构建约定见[上级说明](../README.md)。本目录只保留新增源码和差分。第三方源码、编译输出、个人编成和卡图均留在本地。

## 构建

在 Helper 仓库根目录执行。使用 MFAAvalonia v2.15.2 源码 ZIP、.NET SDK 10.0.400、Git、Windows Rust 工具链以及固定版本的发行包和种子扫描器源码。构建程序会校验源码与原始补丁的 SHA-256，先应用 Helper 补丁，再应用 `integration.patch`，最后复制本目录的 C# 文件到构建工作区。每次提供全新的工作目录和客户端目录。

```powershell
python tools/idol_road/build_ui.py $mfaZip $dotnet $work $gui
python tools/idol_road/build_engine.py $engineRepo $worker --offline
python tools/idol_road/package.py $releaseZip $engineRepo $client --gui $gui --worker $worker
```

可为构建命令加 `--source $localNuget` 来使用备好的离线 NuGet 源。打包时会复核源码指纹和 DLL 哈希。输出标记为本地开发版本，保留原发行目录。

## 自动检查

```powershell
python tools/deployment/mfa/IdolRoad/smoke/run.py $client $dotnet $loadoutJson
```

可以加 `--nuget-config $nugetConfig` 指定离线 NuGet 配置。提供一份能被当前 gakumas-engine 读取、含至少两张非基础卡且可再复制一张卡的本地编成 JSON。测试工具将客户端运行文件复制到临时目录，在新档案中只导入这一份编成。测试结束后清理临时目录，不保留编成或界面截图。

测试使用 Avalonia Headless 和实际的 `TaskOptionGenerator`、`TaskLoader`、SukiUI、编成管理窗口与随包 Python。测试替代空闲状态绑定和配置保存回调，不启动队列、游戏或设备。覆盖首层和末层、编成下拉菜单、切换高级设置档案、独立识别任务副本、旧选项迁移、三个操作按钮、切换到仅重放后关闭锁种、预算显隐、编成的筛选、复制与调序、另存、删除、选用、编号写回及深浅主题。

## 代码入口

- `RoadControls.cs` 处理任务选项、编成管理入口、旧选项迁移，以及单独运行一次识别的任务副本。
- `RoadSettings.cs` 按主数据列出楼层，按档案列出编成，管理搜索参数和折叠的高级设置。
- `FormationWindow.cs` 和 `FormationEditor.cs` 提供管理与编辑窗口。`RoadView.cs` 复用 SukiUI 资源。
- `FormationClient.cs` 通过子进程的标准输入输出调用 [library_bridge.py](../../../idol_road/library_bridge.py)，使用与任务相同的本地档案。窗口关闭时释放子进程和卡图。
