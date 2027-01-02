# 偶像之路界面补丁与离线验证

本目录沿用 [NanoAstral 的 PR #5](https://github.com/NanoAstral/Gakumas_Helper/tree/60ee95041fa485f34fcabffc00ea6c158b1b3c73/tools/deployment/mfa/IdolRoad)，适配已有爬塔任务和编成管理。界面组件单独构建，保留原更新流程、用户配置与默认自动爬塔。编成管理通过本机 Python 子进程读写指定编号的档案。加载设置和打开管理窗口不提交挑战。

## 离线构建界面组件

使用 MFAAvalonia v2.15.2 固定源码归档（`6065fe33`，GPL-3.0-only）、Windows x64 .NET 10 SDK（主版本 10、次版本 0、补丁版本 400）、Git 及本地 NuGet 依赖目录。开发树可能缺少 [GKH v1.0.5 的基础补丁](https://github.com/Kirinigh/Gakumas_Helper/blob/6c9530aff7be86aaf53cdb6216366701041738e7/tools/deployment/mfa/MFAAvalonia-v2.15.2-resource-update-github-fallback.patch)。通过 `--base-patch` 指向只读原件。未传此参数时只查本仓同名文件，两种来源均核对固定 SHA-256。

在仓库根目录运行。下例中的 `$mfaZip`、`$dotnet`、`$localNuget` 和 `$v105Public` 分别指向本机已有的源码归档、SDK 可执行文件、离线依赖目录和公开源码根目录。每次构建用新工作目录和空输出目录。

```powershell
$basePatch = Join-Path $v105Public 'tools/deployment/mfa/MFAAvalonia-v2.15.2-resource-update-github-fallback.patch'
$area = Join-Path (Get-Location) '.local/road-ui-check'
python tools/idol_road/build_ui.py $mfaZip $dotnet "$area/work" "$area/gui" --source $localNuget --base-patch $basePatch
```

脚本依次应用原有基础补丁、`integration.patch`，再复制本目录顶层的 C# 源码。传入 `--source` 时只使用指定的本地源，包缓存与临时文件隔离在工作目录中。输出限于 `MFAAvalonia.Core.dll` 和 `build.json`。正式发行另需对应源码、许可、正式构建清单及更新验证。此处无需原开发打包脚本、Rust 编译器或运行中的客户端。

## 配置迁移回归

`TaskLoader.UpdateOptions` 在重建顶层列表前将自动回忆、出牌策略、必须三星和失败重试次数移入自动爬塔子项。按名称匹配，有效子项优先，空值才从旧项补入，双方都没有的项由 MFA 填默认值。目标偶像保留在顶层。旧开发模式缺少明确的操作时选择仅搜索，不继承旧的重新锁种开关。异常定义、重复值和越界索引会报告错误并保留原选项。

`$v105` 指向已解压的原版 v1.0.5 只读验证目录。测试仅使用其中的依赖和界面定义，新旧组件在不同进程中加载。无需 Avalonia.Headless、设备或运行中的实例。

```powershell
$tests = 'tools/deployment/mfa/IdolRoad/loader-check'
$libs = Join-Path $v105 'libs'
$oldInterface = Join-Path $v105 'interface.json'
python -m pytest -q "$tests/test_build_ui.py"
& $dotnet build "$tests/LoaderCheck.csproj" --artifacts-path "$area/control-obj" -o "$area/control" "-p:CorePath=$libs/MFAAvalonia.Core.dll" "-p:LibDir=$libs"
& $dotnet "$area/control/LoaderCheck.dll" $oldInterface assets/interface.json --v105-control
& $dotnet build "$tests/LoaderCheck.csproj" --artifacts-path "$area/check-obj" -o "$area/check" "-p:CorePath=$area/gui/MFAAvalonia.Core.dll" "-p:LibDir=$libs"
& $dotnet "$area/check/LoaderCheck.dll" $oldInterface assets/interface.json
```

对照组断言原版在新层级下丢失四项旧值。修复组验证原始加载器、序列化重载、跨实例隔离、已有子项优先、部分配置、任务节点参数和异常输入。旧定义用原版进行同结构加载，确保该流程仍正常。

## 竞技场设置

`ArenaControls.cs` 使用原有任务参数。三个入口都能切换算分引擎，胜率挑战还可点选选敌策略。`ArenaArchive.cs` 只读同一份己方存档，按实际引擎版本显示对应的舞台和成员均分。分数是否可复用仍由任务启动后的 Python 校验决定。旧客户端继续读取原 Markdown 摘要。

在隔离测试包上运行下列检查。使用已有的 `Avalonia.Headless.dll` 和与本次构建配套的客户端组件，测试数据仅写入临时目录。覆盖简繁中文、深色、窄窗口、参数序列化以及缺失和损坏的存档。不会启动队列或连接设备。

```powershell
$env:GKH_AVALONIA_HEADLESS = $headless
python tools/deployment/mfa/IdolRoad/smoke/run.py $client $dotnet --arena --frames "$area/arena-frames"
```

### 试算、导入和练卡

点击方案里的卡槽或 P 道具打开连续滚动的图选页。悬停可看普通、强化两种状态的名称、编号与效果。输入编号可直达对应状态。用「状态」切换普通和强化，强化卡可逐项增减定制。切回普通时暂存本次定制，确认选用普通卡后清除。点「选用」或双击卡图确认，Esc 取消选卡。有未保存的改动时，关闭窗口会居中询问是否保存。

在「阵容试算」点「导入链接」，粘贴 GKTools 或 RIS 普通竞技场的单人模拟链接。预览会标出期数、舞台、偶像、属性、四件道具和两排卡。已有阵容时默认复制一份，选好替换位置再确认。用链接中的支援加成会影响新方案全队，也可以沿用原值。

链接只在本机解析。专属道具配套的固有卡在下排时，下排为主回忆，试算保留原顺序。RIS 按第一张固有卡决定出牌偏好。比较两种顺序可先复制方案再点「互换两排」。试算和送练都不会写入每日挑战使用的己方存档。

单人得分旁点「练卡」，三人和九人结果点「选人练卡」。编辑中的成员也能直接点「送去练卡」。送练时，主面保留专属及支援 P 道具，选拔同时带入其中的支援道具。主面选拔默认要求至少取得 2 件，只有 1 件时要求 1 件，没有目标或正在练副面时不检查这一项。确认后，新任务会加入当前空闲队列，默认未勾选。练卡默认用 SSS 预排，属性下限可另设。开局前请检查支援和回忆套组。独立试用窗口通过「生成练卡任务文件」导出一份未勾选任务，右键 Maa 实例标签，选「导入实例配置 → 从文件导入」即可载入到新实例。

在含本地双引擎和练卡资料的隔离测试包运行以下检查，覆盖得分、导入、编辑器、临时队列读回和实例文件。只用测试目录内的虚构任务，不连接设备。

```powershell
python tools/deployment/mfa/IdolRoad/smoke/run.py $client $dotnet --planner --frames "$area/planner-frames"
```

## 编成管理

- `RoadControls.cs` 与 `RoadSettings.cs` 管理模式、楼层、档案和编成编号。独立识别只通过用户明确选择的按钮请求，测试不运行队列。
- `FormationWindow.cs`、`FormationReorder.cs`、`FormationEditor.cs` 和 `RoadView.cs` 提供编成管理、排序、编辑与主题资源。缺原图时使用稀有度标记。
- `FormationClient.cs` 调用随包的 `python/python.exe` 和 [library_bridge.py](../../../idol_road/library_bridge.py)，同目录还需 `manage.py`、`route_import.py`。档案使用 `.local/runtime-data/idol-road-search/<档案编号>/formations.sqlite3`。不同档案独立，显示序号变化不改变内部编成 ID。

完整界面测试使用与组件一致的 Avalonia.Skia、客户端 libs 下的 Newtonsoft.Json.dll，以及仅供测试的 Avalonia.Headless 11.3.12。将已核验的 [Headless 测试依赖](https://www.nuget.org/packages/Avalonia.Headless/11.3.12) 与构建用本地源一同写入临时 NuGet 配置，清除默认联网源。另需含新版界面、完整塔引擎和配套 Hiro 数据的隔离测试目录，以及能离线验证并含两张可编辑技能卡的测试编成文件。用本地依赖配置运行 `python tools/deployment/mfa/IdolRoad/smoke/run.py $client $dotnet $loadoutJson --nuget-config $nugetConfig`。该测试在临时目录操作档案，检查模式切换、预算显隐、识别任务副本、编辑和拖动排序。加载器回归无法代替这些界面交互检查。

完整界面测试仅从测试包的 `data/idol_road/card-art` 读取缩略图和 `aliases.json`。测试不会复制个人图库或 `.local/card-art.txt`。打开编成后，详情面板显示的卡图数必须与编辑器中的技能卡数相等，稀有度标签不计为卡图。

## 无游戏窗口时仅搜索

在偶像之路高分模式下选择「仅搜索」，关闭「重新锁种」。本地搜索读取已保存的编成和今日种子，将结果保存到对应档案。缺少今日种子时会停止并提示先锁种，不会自行进入挑战。普通爬塔仍为默认模式。

只有队列中的任务全部明确满足上述条件时，才跳过连接设备和截图测速。已配置的启动前脚本仍会运行。混合队列、竞技场、识别编成、重新锁种和重放都保留既有设备检查。停止离线搜索时会终止本次搜索及其子进程。

无窗口测试在临时档案中写入测试种子，用当前界面选项生成实际任务参数并调用 Python 和 Rust 搜索，检查最高分写入。测试同时核对纯搜索、竞技场和两种混排顺序生成的初始化任务数，不执行启动脚本、设备连接或截图测速。
