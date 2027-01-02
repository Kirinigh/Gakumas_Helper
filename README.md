<!-- markdownlint-disable MD033 MD041 -->

<div align="center">

<img src="https://raw.githubusercontent.com/SuperWaterGod/MaaGakumasu/90cc001778cd265d1bd0158e44f8c51ea5c756fa/logo.png" alt="MaaGakumasu 标志" width="112" height="112">

# Gakumas Helper

**《学园偶像大师》（学マス）非官方自动化助手**

收日常、跑初／NIA／H.I.F. 培育、为偶像之路搜索高分路线，或按胜率和期望积分挑选竞技场对手。

[![Latest](https://img.shields.io/github/v/release/Kirinigh/Gakumas_Helper?display_name=tag&label=Latest&color=ec4899)](https://github.com/Kirinigh/Gakumas_Helper/releases/latest) [![Windows x86_64](https://img.shields.io/badge/Windows-x86__64-0078D4)](#compatibility) [![AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue)](LICENSE)

**[下载 Windows 完整包](https://github.com/Kirinigh/Gakumas_Helper/releases/latest)** · **[使用手册](https://github.com/Kirinigh/Gakumas_Helper/blob/main/guides/README.md)** · **[更新记录](https://github.com/Kirinigh/Gakumas_Helper/releases)** · **[反馈问题](https://github.com/Kirinigh/Gakumas_Helper/issues/new/choose)**

</div>

> [!WARNING]
> 自动化操作可能消耗体力、道具、货币和挑战次数，也有账号受限的风险。请先阅读[免责声明](#disclaimer)，第一次运行时留意游戏画面。

<a id="features"></a>

## 从哪里开始

Gakumas Helper 基于 [MaaGakumasu](https://github.com/SuperWaterGod/MaaGakumasu)。在同一个客户端里，按目标选择任务即可。

| 我想做什么 | 客户端入口 | 第一次使用 |
| --- | --- | --- |
| [收日常、安排工作](#daily) | 一键日常 | 先只勾选「收取活动费」，确认连接正常 |
| [自动培育](#produce) | 一键培育 → 开始培育 → 培育模式 | 先选剧本，再核对编成、次数和体力药 |
| [爬塔或冲高分](#tower) | 实用工具 → 偶像之路 | 自动爬塔优先补星，高分挑战可指定已解锁楼层 |
| [按胜率或积分选敌](#arena) | 一键日常 → 添加任务 | 可先运行「重算竞技场己方总分」，不消耗挑战次数 |

[安装与连接](#install) · [更新与迁移](#updates) · [主分支与下载版](#source) · [排障与反馈](#docs) · [鸣谢](#credits)

<a id="install"></a>

## 安装与连接

1. 打开 [最新正式版](https://github.com/Kirinigh/Gakumas_Helper/releases/latest)，在附件中下载 **`MaaGakumasu-win-x86_64-vXXX.zip`**。`vXXX` 代表版本号。首次安装只需这个完整包，源码包、增量包和修复包都不能单独运行。
2. 完整解压到一个新目录，不要与旧版本混放。包里已有 Python。在解压目录中运行 **`deployment\Start-MaaGakumasu-Admin.cmd`**，按系统提示以管理员身份启动。
3. 手动登录游戏。使用 DMM 版时，在 Maa 里选择 **PC** 控制器和 **DMM** 资源，连接游戏窗口。确认任务列表里只有想运行的项目被勾选，再点开始。

<a id="compatibility"></a>

主要测试环境为 **Windows 11、DMM PC 版、日文游戏界面**。建议使用 9∶16 竖屏，游戏画面 **720×1280 或更大**。540×960 下只验证过部分读取，完整流程仍有局限。运行中请勿同时点击游戏、遮挡画面或调整窗口大小。连接有问题时请看[首次使用](https://github.com/Kirinigh/Gakumas_Helper/blob/main/guides/GETTING_STARTED.md)。

<a id="daily"></a>

## 日常与兑换

一键日常可收取活动费、邮箱礼物和任务奖励，安排工作、参与社团活动、领取每周免费初星包。**默认预设还勾选了每日挑战、扭蛋兑换和每日兑换**。如果只想领奖，先取消这些任务。需要兑换时，检查所选商店、物品和可用货币。

<a id="produce"></a>

## 自动培育

| 培育模式 | 可以怎么用 |
| --- | --- |
| 初 | 支持 REGULAR、PRO、MASTER，另有独立的初 LEGEND 入口。开启培育失败重试后，初的全流程、常规开局搭配 UINet 和初 LEGEND 可将最终试镜目标设为过线或第 1 名 |
| NIA | 支持 PRO、MASTER，可设置试镜降难或手动接管 |
| H.I.F. | 可只准备编成、只跑选拔领取回忆、用已有选拔回忆进入本战，或从选拔一路跑到本战 |

不同模式可选的出牌策略有差别。可按界面选择游戏推荐、UINet 1.1 或 UINet 2.1。H.I.F. 还可分开设置选卡、选拔与本战策略。「高分参考」是面向感性（Sense）的试验选项，设置目标不保证取得相应名次。

**已有 H.I.F. 进度时**，还在选拔可从全流程续跑。已经进入本战，请选 **仅本战 → 本战运行方式 → 继续存档（沿用原策略）**，避免重复开局。仅本战默认「不运行」，需要主动选择运行方式。

**只想整理队伍时**，选「编成准备（不开局）」。开启自动编成后可能写入空套组或你允许覆盖的套组。选拔和本战分别消耗体力（AP）。正式开始前，请再核对重试、道具和覆盖范围。

<a id="tower"></a>

## 偶像之路

- **自动爬塔**是默认模式。可从主页指定目标偶像，也可从已打开的楼层总览或编成页继续。优先挑战未满三星的楼层，支持游戏推荐回忆、出牌策略、每层重试上限和「必须三星」。
- **高分挑战**适用于日文 DMM。先在编成管理中保存编成，指定已解锁楼层和本地档案，再选择「最高分优先」或「三星优先，同星级比较得分」。已获三星的楼层也能重打。

| 高分执行方式 | 什么时候选 |
| --- | --- |
| 仅搜索（默认） | 已保存编成和今日种子，想先在本机计算路线 |
| 仅重放 | 已有当天的路线，想在游戏中执行 |
| 搜索 + 重放 | 需要时先入场取得种子，再搜索并执行路线 |

> [!IMPORTANT]
> 种子决定了当天这套编成的随机序列。**勾选「重新锁种」后，即使选择「仅搜索」也会进场、跳过若干回合并再挑战。** 如果只想离线计算，请先确认已有今日种子，并关闭「重新锁种」。

<a id="arena"></a>

## 竞技场

在支持「阵容试算」的版本中，打开 **每日挑战 → 胜率选敌 → 阵容试算**，可导入 GKTools 或 RIS 链接，比较单人、三人或九人阵容。链接在本机解析。试算不会消耗挑战次数，也不会覆盖日常挑战的己方存档。确认「送去练卡」后，新任务默认未勾选。

1. **首次使用或换期**时会自动读取己方。同一期调整编成或支援后，请运行「重算竞技场己方总分」，或临时开启「每次任务重读己方」。
2. 在「己方存档」核对期数、算分引擎和三个舞台的均分。运行 **竞技场挑战（单次）** 会选一名对手并消耗 1 次挑战。
3. 要连续挑战，使用 **每日挑战 → 胜率选敌**。在「选敌策略」里选择偏好。

| 策略 | 选敌方式 |
| --- | --- |
| 胜率优先（默认） | 按顺序选首个胜率保守下限达标的对手。三人都算完仍未达标时，选预测胜率最高者 |
| 快速期望 | 前两位有达标对手时可提前选定。算满三人时比较期望积分（Pt） |
| 最高期望 | 优先比较胜负两种结果下的期望 Pt，积分信息不足时按胜率选择 |

**默认 70% 是优先选择的门槛，未达标仍可能挑战。** 使用前两种策略时，若前两位的胜率下限都不超过默认的 20%，程序可直接选第三位。默认每队模拟 2,000 次，本轮模拟累计上限 300 秒，读屏另计。模拟结果不能保证实际胜负。详见[竞技场指南](https://github.com/Kirinigh/Gakumas_Helper/blob/main/guides/ARENA_WIN_RATE.md)。

<a id="updates"></a>

## 更新与迁移

保留默认 **Stable** 通道，在客户端检查更新。更新器会按本机文件状态选择增量包或完整包。更新前先结束正在运行的任务，保留配置、编成档案和对局记录。

从旧 `vMAJOR.MINOR.PATCH+gkh.*` 组合版本迁移时，请手动下载完整包并独立解压，参照[更新与回滚](https://github.com/Kirinigh/Gakumas_Helper/blob/main/guides/UPDATE_AND_ROLLBACK.md)迁移资料。不要切换到 Beta 或 Alpha 寻找新版。本项目使用自己的 GitHub Releases 更新，暂不支持 Mirror 酱。

<a id="source"></a>

### 主分支与下载版

本页跟随主分支（`main`）更新。**已安装版本包含哪些功能，请以[对应版本的更新记录](https://github.com/Kirinigh/Gakumas_Helper/releases)为准。** 下面这些功能已进入源码，较早的安装包可能没有相应选项。

- **算分引擎**可选 GKArenaTool 或 RIS。切换时沿用当期编成，两种引擎的分数分别保存。
- **H.I.F.** 仅选拔与全流程的分项设置支持[编成预览、手选偶像和指定借卡](https://github.com/Kirinigh/Gakumas_Helper/blob/main/guides/HIF_FORMATION.md)。按卡名选支援，可选填最低等级。

<a id="docs"></a>

## 文档与反馈

[使用手册](https://github.com/Kirinigh/Gakumas_Helper/blob/main/guides/README.md) · [与上游的区别](https://github.com/Kirinigh/Gakumas_Helper/blob/main/guides/UPSTREAM_DIFFERENCES.md) · [故障排查](https://github.com/Kirinigh/Gakumas_Helper/blob/main/guides/TROUBLESHOOTING.md) · [隐私与安全](https://github.com/Kirinigh/Gakumas_Helper/blob/main/guides/PRIVACY_AND_SAFETY.md)

<a id="contributing"></a>

遇到问题，先记下提示和停止位置，避免反复重试。搜索[已有问题](https://github.com/Kirinigh/Gakumas_Helper/issues)后，可按[反馈指南](https://github.com/Kirinigh/Gakumas_Helper/blob/main/SUPPORT.md)提交版本、窗口大小、任务名和复现步骤。**请勿公开上传完整配置、日志包、档案、缓存或原始截图。** 欢迎阅读[贡献说明](https://github.com/Kirinigh/Gakumas_Helper/blob/main/CONTRIBUTING.md)并参与改进。

<a id="disclaimer"></a>

## 免责声明

**下载和运行前，请确认你能接受以下风险。**

### 非官方项目

Gakumas Helper 是免费开源的第三方工具，与《学园偶像大师》的开发商、发行商及运营方没有隶属或合作关系，也不代表获得了官方认可。

### 账号与操作风险

使用自动化工具可能违反游戏的使用条款，导致警告、限制、封禁或数据回滚。请自行阅读并遵守游戏规则。本项目不承诺账号安全。

识别错误、网络异常、游戏更新或配置不当，都可能让程序点错按钮、停止运行，或消耗体力、货币、道具和挑战次数。竞技场模拟也不能保证实际胜负。请先了解所选任务，再自行判断是否使用。

### 无担保与责任说明

软件按“现状”提供，不保证稳定性、准确性或持续可用性。无担保及责任限制以 [AGPL-3.0 第 15—17 条](https://www.gnu.org/licenses/agpl-3.0.html#section15)及适用法律为准。

### 游戏资源与版权

游戏图片、文字、音频、商标等内容的权利归原权利人所有。本项目的开源许可证不改变这些资源的权利归属，也不授予额外的游戏素材使用许可。

## 开源协议

本项目代码使用 [AGPL-3.0](LICENSE) 许可证。第三方代码、模型与其他资源分别遵守各自的许可证和使用条件，详见[来源说明](ASSET_PROVENANCE.md)与包内 `THIRD_PARTY_NOTICES`。

<a id="credits"></a>

## 鸣谢

- [MaaGakumasu](https://github.com/SuperWaterGod/MaaGakumasu) 提供项目基础、日常与培育流程及本页标志。[MaaFramework](https://github.com/MaaXYZ/MaaFramework) 和 [MFAAvalonia](https://github.com/MaaXYZ/MFAAvalonia) 提供自动化框架和客户端界面。
- [Hiro](https://github.com/matto49/hiro-gakumas-hero) 与 [gakumas-engine](https://github.com/huochai67/gakumas-engine) 为培育、考试与偶像之路提供了重要参考和组件。
- [gakumas-tools](https://github.com/gakumas-tools/gakumas-tools) 和 [GKArenaTool](https://github.com/BriAutumn/GKArenaTool) 支持竞技场模拟。
- 感谢 NanoAstral 改进[竞技场](https://github.com/Kirinigh/Gakumas_Helper/pull/3)和[偶像之路](https://github.com/Kirinigh/Gakumas_Helper/pull/5)，感谢 SionPro 完善 [H.I.F. 自动化](https://github.com/Kirinigh/Gakumas_Helper/pull/9)。也感谢[所有贡献者](https://github.com/Kirinigh/Gakumas_Helper/graphs/contributors)和提供复现信息的玩家。
- 本页结构参考 [MaaGakumasu](https://github.com/SuperWaterGod/MaaGakumasu) 和 [琴音小助手](https://github.com/XcantloadX/kotones-auto-assistant)。其他依赖与素材见[来源说明](ASSET_PROVENANCE.md)。
