# 公开制品来源与权利边界

本表用于区分可公开构建输入、最终运行制品和禁止进入公开包的本机材料。它记录技术来源和项目发布边界，不构成对第三方知识产权的额外授权或法律保证。

### 竞技场本地算分

[GKArenaTool v1.0.52](https://github.com/BriAutumn/GKArenaTool/releases/tag/v1.0.52) 的 Windows x64 用户包提供独立计算器、规则和配套数据。来源文件 `GKArenaTool-1.0.52-user-Windows-x64.zip` 的 SHA-256 为 `257abcd0eafe9d778e7066f1d33349eafc51a0092c91bfa72801ee88795bb6ee`。构建工具 `tools/deployment/gka_build_input.py` 只提取算分所需文件及原包的 `THIRD_PARTY.md` 和 `licenses/GKTools.txt`。工作台、游戏插件和窗口操作组件均不参与运行。

正式构建通过 `--gka-archive` 指定上述离线包，也可设置 `GKH_GKA_ARCHIVE` 或将原文件放在 RIS 构建输入目录旁。打包时校验计算器与数据版本，并用内置 Python 完成一组本地算分。RIS 的独立更新仍只管理自己的资源。

### 偶像之路编成卡图

`GKH-formation-thumbnails-72-v1` 是项目确认随软件提供的编成预览图库。实际供图的 12 批《学园偶像大师》技能卡素材均来自 v1.0.5 技能卡分类表已记录的来源。`tools/card-embedding/build_formation_card_art.py` 按编成主表和角色后缀生成 1,885 张 72×72 透明缩略图，另用 289 个单层别名复用相同图像。`data/idol_road/card-art/` 只用于编成预览，图形权利归原权利人。构建记录中的 `formation_art.sources` 列出实际供图清单的 SHA-256。

`GKH-formation-thumbnails-72-v2` 对应 [0ba551c6 主表](https://github.com/vertesan/gakumasu-diff/tree/0ba551c6c3f80abbc17ff046393c5a7461cf4167)。14 名偶像共有 2,328 个图名，复用 2,039 张 72×72 透明缩略图和 289 个单层别名。相较上一版新增 154 张缩略图，原有文件与别名未变。15 份分类资料中有 14 份为本版提供 2,177 个图名，其中新增的三个公用图名为 `ido-3_295`、`ido-3_296` 和 `ido-3_297`。

另有 151 张仅用于编成展示的缩略图，取自 [KAA 同版技能卡资料](https://github.com/kotonebot/kaa-game-data/releases/tag/data-0ba551c6c3f80abbc17ff046393c5a7461cf4167)，包括 141 个 `-hkne` 角色变体和 10 张隐藏精炼图。来源清单 SHA-256 为 `21aec019ac0a8518c37baf8d4fcbca41c125ca9d2c8cc554d9dfe62f9e34da53`，`skill_cards.zip` 为 `b6a4d9d8cae0916e20904c8626864f39e1c3f757a602e6412af1f40271a045d3`。项目只收录摘要为 `041fce017123d012a5285dcb5672668e127349ed2318cffac36d7b8303a3619f` 的缩略图与别名集合。展示补图不参加识别，不取自 Hiro 的识别图库。游戏素材权利归原权利人，KAA 的代码许可不作为游戏图像的授权依据。原始图片、来源压缩包及个人资料均不随包分发。

`GKH-formation-thumbnails-72-v3` 沿用上版全部图片和别名，从现有分类资料新增 5 张公用缩略图。共 2,333 个图名，含 2,044 张缩略图和 289 个别名，集合摘要为 `3c07d511436bae1826fbf5bbad064bd49ee8f7d565c9cf3c140db88c0722a0fa`。主表以 `0ba551c6` 为基础，复用随包 [GKArenaTool v1.0.52](https://github.com/BriAutumn/GKArenaTool/releases/tag/v1.0.52) 的规则数据 `7397eae0e054f6c21415c4f248b0c62a57fd7a5d3212c9e600df1f812b0aca86`，按已绑定卡牌及其战斗依赖补入 20 条卡牌定义和 37 条关联记录。普通挑战、编成预览及高分推演使用同一份修订结果。

塔主表的说明文字沿用已核对的 [游戏主数据提取表 41a909ee](https://github.com/vertesan/gakumasu-diff/tree/41a909eeb117262a7b768d7c94dadc653a22cac1)。`tools/deployment/tower_card_text.json` 只保存与原固定主表相比新增或变化的文字片段。本次涉及 20 条技能卡、12 条考试效果、7 条附加状态和 4 条关联道具。构建程序核对编号、强化等级和规则字段后还原原有结构，客户端只读取组装后的主表。游戏内文字和数据的权利归各自权利人。

原始训练集的本地用途标记保留。此项确认仅涵盖指定版本的缩略图及别名，不包含原始数据集、个人图库、路径设置、截图或用户档案，也不更改原素材的许可。

小窗口饮料占位模板 `hif_live_drink_1_480.png` 至 `hif_live_drink_3_480.png` 分别来自 v0.8.1 公开提交 `834fc57b8bfd5355500982277392d31bc5d7ac24` 的 `produce/drink_1.png` 至 `produce/drink_3.png`。生成时对非绿色掩码作一次 3×3 矩形腐蚀，保留中心像素，移除的像素填为纯绿。逐像素复核三张模板均可由已发布模板复现。它们仅用于 480×853 布局的物理占位匹配，权利说明沿用原模板。

来源术语更正（2026-09-05）：游戏官方清单／原画与第三方整理的完整 UI 图分别记录。`gakumas-tools`／`gakumas-images` 的成功部署证明该第三方版本已部署，不证明其中图标由游戏官方发布；历史 P 道具来源字段 `official_rendered_source` 保留兼容含义，不能据其名称扩大来源或授权。新批次公开 UI 裁图按实际发布者和原图记录，不继承目录代码的 BSD-3-Clause 许可证；游戏图形权利仍由原权利人保留。

| 制品 | 固定来源／生成方式 | 公开内容 | 禁止公开内容 | 权利／通知 |
| --- | --- | --- | --- | --- |
| MaaFramework 与 Python 配套运行时 | `MaaXYZ/MaaFramework` 官方 `v5.13.0`（提交 `2bcfa85c66a2eac6ca3e5937f175495275ee0643`）Windows x86_64 ZIP，SHA-256 `179B51B6211FC74317C8DC06F10FAE4724ACA370DF7D1BF694CD00D06FF38EFE`；PyPI 官方 `maafw-5.13.0-py3-none-win_amd64.whl`，SHA-256 `105C22431183446D350864B946FB9448F47FD9D73A20E4B46E276EA2A22067E5`。构建同步更新宿主已有框架库与 Python 包，核验双方共有库和实际版本；MFA 应用与下述 Core 补丁保持各自固定来源 | 官方框架运行库、已有设备工具的对应更新、Python 绑定及许可证；精确覆盖范围写入构建和发布清单 | SDK 调试符号、示例工程、下载缓存、私有配置或临时通信文件 | MaaFramework 按 LGPL-3.0 提供，保留官方 `LICENSE.md`；Python 包保留其许可证目录，其他组件按各自通知提供 |
| MaaGakumasu 应用、Agent、任务资源和基础模板 | `SuperWaterGod/MaaGakumasu` 的官方 `v1.4.9`（提交 `f520438c168e3d911b5775cc9b24297c19182e2e`）Windows x86_64 Release；ZIP SHA-256 `AA90F2BC6CE47F8B78B6CABD5937F96A19D2024ECC253C8BE13DE83680275D2F`，构建时重新核对后替换本项目已提交树 | 本项目清洁修改及固定上游二进制包 | 上游账号、CI 密钥、用户配置与运行日志 | 根目录 `LICENSE`（AGPL-3.0）；不表示项目获得游戏商标或图形所有权 |
| HIF 满体力回合跳过按钮 | [miyu1019/MaaGakumasu@8a8d6541](https://github.com/miyu1019/MaaGakumasu/commit/8a8d6541a7c3498a91cd01179395ae9e12c9eba4)，SHA-256 f11afd50e6c005b19016d6ad3bdc72ead952cd50912393ae3bda576ff26844ea | 上游原字节 resource/base/image/produce/skip_round_3.png | 本机回归截图 | AGPL-3.0，见根目录 LICENSE |
| 竞技场独立卡位定位 v1 | 复用 MaaGakumasu v1.4.9 / f520438c168e3d911b5775cc9b24297c19182e2e 已固定权重，Git blob c443c4e14c96309a296e4b269484b34d6c0fcf51；原始 SHA-256 44F0AF9247DF55B423CEC41999BAA8A655E67E86F590F28F0E852C1FEF62F0F7，10,606,101字节。原字节保存为 resource/base/model/detect/arena_cards_v1.onnx，由 ArenaRecognitionCards 独立加载；上游 ProduceRecognitionCards / cards.onnx 继续随培育同步，不替换此专用版本。升级专用版本须先通过竞技场冻结原图的 CPU / DirectML 定位、双排坐标及既有三帧/内容回归 | 已固定 ONNX 权重、独立识别节点与来源说明 | 真实竞技场截图、用户日志、训练数据、检查点及未验证的移动上游权重 | 沿用上游 AGPL-3.0 / 根 LICENSE；没有重新训练，不声称训练集和训练过程可复现 |
| MFA Core 更新、日志导出与期数选项补丁 | `MaaXYZ/MFAAvalonia` 官方 `v2.15.2` 提交 `6065fe33798b72906c5079fa6f210646801d9a5c`；源码 ZIP SHA-256 `76DD02AFE4B1529B1D4F6416B3442E1BD7E64F13B72D8A3B428F955B5E26F67A`，原始 `VersionChecker.cs` Git blob `6e6d1118fa414ba21c7efa4f15a58ad95dd08bd7`。仓库补丁 `tools/deployment/mfa/MFAAvalonia-v2.15.2-resource-update-github-fallback.patch` 在资源检查与资源更新中令 RID 为空时回落 `interface.json.github`，并对下载失败返回值与异常执行有界重试、只在下载成功后继续更新；任务初始化不再清理共享的 `temp_res`，下载失败时仅删除本次已创建的半包，避免并行任务互相删除。同一补丁还补齐日志导出中的后台记录与失败证据，并让竞技场期数列表读取更新后的目录；兼容旧选择并移除重复的“最新”显示项。构建期另将 Sentry 源码根稳定映射到 `/_/MFAAvalonia/`，不把本机目录写入 DLL。构建方式见 `tools/deployment/mfa/README.md`，固定 .NET SDK 版本组件为 `10 / 0 / 400`，ZIP SHA-512 `9B8B88590E4DA131BFD0DA7AA089D0FC04D5418D5F8607EC13D55DC5A17B4399AFD54D496C12657FA05C6C6546DC5EAB930F26AC6C50F2D3A7712C0FB378C366` | 发布包只覆盖补丁后重建的 MFA Core DLL；对应源码由固定官方源码、仓库内补丁和构建说明共同提供 | 未修改的完整 MFA 应用包、构建缓存、用户配置、日志或本机路径 | MFAAvalonia 与该补丁对应源码按 GPL-3.0 提供；发布必须保留上游版权和许可证通知 |
| 技能卡 embedding 基线 | 875／876批次固定官方PC清单`705100:0054`与`gakumas-tools@0d0a85145258f700dbbab66d31acf87361297a37`，追加两张官方原画对应向量；模型不变，旧4174行原字节继承至4176行，覆盖876个业务ID、450个视觉组。完整UI分别来自[Game8 875](https://game8.jp/gakuen-idolmaster/815155)、[Game8 876](https://game8.jp/gakuen-idolmaster/815156)，仅用于既有诊断与强化标记流程 | ONNX 参数、128维数值向量、小型强化标记参考张量、类表及生成／评估／晋级脚本 | 原始卡图、提取图标、数据集manifest、检查点、增强图、实机截图、私有样本指纹 | 项目代码与自产参数按根许可证发布；目录数据保留BSD-3-Clause通知；第三方公开UI图不继承该许可证，游戏图形权利仍由原权利人保留 |
| 竞技场技能卡 embedding | 使用前述875／876的两张官方原画及公开UI参考，沿用原竞技场模型和阈值；旧4174行原字节继承至4176行，与基础图库同为876个业务ID、450个视觉组。具体离线结果与待验范围保留在manifest及评估中 | ONNX参数、数值向量、小型强化标记参考张量、类表、确定性增量工具 | 真实用户截图、ROI、私有正样本字节及其可链接指纹 | 与技能卡基线相同；新卡真实槽位校准仍为PENDING，离线通过不等于实机通过 |
| 竞技场卡面粗参考 | 继承原3407行及既有529修正，按875／876的Game8完整UI来源重放裁剪与缩放，追加两行至3409行；原五个数组按reference_name逐项保留，绑定本批竞技场manifest，粗参考仍为8×16 BGR及掩膜 | 固定数值／掩膜NPZ、公开安全聚合评估、manifest及生成／评估脚本 | 原始卡图、实机截图、ROI、私有manifest、路径／槽位、私有样本字节及其可链接指纹 | 原目录与代码通知按实际来源保留；公开UI发布者和原图记录不构成额外再许可，游戏图形权利仍由原权利人保留 |
| 竞技场卡面费用参考 | 本项目脚本从冻结 `gakumas-tools@3e9e8ebdc929dedd32cdd8d8911e5d8a905f76b6` 目录、历史徽标图库和固定图标源确定性重建；manifest 的 `source.catalog_file_set_sha256` 只绑定构建期 `skill_cards.json + customizations.json` 字节，`source_set_sha256` 绑定完整构建输入。晋级时再运行固定 descriptor 回放；发布时由 engine manifest 分别绑定当前包内两份 RIS 文件字节，并用 `ArenaEntityCatalog` 对完整 generic ID、descriptor、hypotheses 与费用 NPZ 做双向语义精确比对，不要求当前 RIS 组合散列等于历史 source hash | `card_cost_reference.npz`、manifest、公开安全的 `production_handoff_evaluation.json` 三件套，以及确定性 builder／promoter／Release 复验脚本和去标识 descriptor fixture | 原始卡图、实机截图、ROI、本机路径、私有逐样本证据及其可链接指纹 | `gakumas-tools` 部分保留 BSD-3-Clause 通知；数值／掩膜制品和去标识 descriptor 不表示获得原始游戏图形的再许可，相关权利仍由原权利人保留 |
| P 道具参考 | 完整普通／`+`参考分别匹配业务ID。2026-09-20 保留434项原PNG字节，追加488／489到436项。488来自[ミーク公开录像31:13](https://www.youtube.com/watch?v=dcF5m8NRrWk&t=1873s)的初始状态预览，489来自[Game8](https://game8.jp/gakuen-idolmaster/816967)强化态图。目录固定`gakumas-tools@41153f09d3ca9e88dbbefd9c533f51b48dcaaa3c`及成功production 6540432420；第三方公开UI来源分别冻结，不冒充官方直出。独立证据`tools/p-item-embedding/evidence/p_item_production_source_published_ui_20260920.json`规范SHA-256为`A79D20EDA9C57B1527E5200B285BD80B4BF84C7CC72E618B32CDDEE3F466C562`，构建与晋级实际重放裁图及旧图库继承 | 436项去元数据图标NPZ、manifest、公开安全production_handoff_evaluation.json及构建／晋级／Release复验脚本。READY_WITH_REAL_SAMPLES_PENDING，新两项真实JJC为PENDING；488源图标约51×52像素，130×130转换不代表原始高清 | 原始资源包、数据集、实机截图、公开面板原图及436张builder源图；487为培育专用支援道具，仅分类、不纳入竞技场图库 | 目录代码／数据保留BSD-3-Clause通知；第三方图片不继承该许可证，游戏图形权利由原权利人保留 |
| 培育 Live P 道具图标 | 固定官方 DMM PC 705100-0036 图标及官方 3-340 补图，身份映射固定到 `gakumas-tools@390494eb85c83755dade47264afc32c5f7108a59`。来源及生成散列见 `data/hif_item_icons/manifest.json` | 264×264 透明 WebP 参考图、业务身份映射和清单 | 原始分辨率纹理、资源包、源截图及日志 | `gakumas-tools` 可许可部分保留 BSD-3-Clause 通知。游戏图形仍归原权利人，项目 AGPL 不授予游戏图形权利 |
| 培育 Live 四槽饮料图标 | 固定 [hiro-gakumas-hero 素材目录](https://github.com/matto49/hiro-gakumas-hero/tree/85e22b4e8a9769bea16522d1a72c915d04ce658d/assets/pack/icons/drink)，业务身份映射和逐图 SHA-256 在 `data/hif_drink_icons/manifest.json` | 经确认随应用包交付的 28 张常规饮料图、活动青汁 X 图及清单 | 素材独立包、其他图形、源截图及日志 | 保留 [上游素材声明](https://github.com/matto49/hiro-gakumas-hero/blob/85e22b4e8a9769bea16522d1a72c915d04ce658d/assets/pack/README.md)。游戏图形权利归原权利人，项目 AGPL 和上游代码许可不授予游戏图形权利 |
| 培育和偶像之路的技能卡与定制 | 使用 `gakumas-tools@0046231d5d2acd8775c9e1b55dd95eac901bd593` 的 111 条定制定义和技能卡目录，按识别图库、随包 GKArenaTool v1.0.52 和官方编号与强化等级核对 951 个已绑定编号。定制代码和消耗以原生规则为准，按主表逐级核价。旧模拟器保留 860 条卡的编译范围，以及只支持通用消耗成长的旧语法。 | `data/skill_cards.csv`、`data/customizations.json`。`metadataOnly` 为 `TRUE` 的 91 条记录只供卡牌身份、定制和原生主表使用。 | 个人定制结果、实机截图和运行记录 | 目录数据随现有 BSD-3-Clause 通知交付 |
| P 道具详情文字 | 固定 `vertesan/gakumasu-diff@5b8969e363ae60cd1d9bf64560783b4b445f7da6` 六份主数据的日文分段与 Audition 替换规则投影，覆盖355项；逐项绑定 `gakumas-tools@6c3d00648c32ea72a05086a18c63ab62e0d0c7e5` 的活动身份与效果。六份来源文件名称、Git blob和SHA-256保留在文字资产的source字段 | 游戏条目文字与规则投影 `assets/data/p_item_detail_text.json`，用于已经打开详情后的文字比较 | 第三方解码器或工具实现、完整源归档、实机截图、玩家数据和运行记录 | 来源仓库未提供单独许可声明；原游戏内容权利归原权利人，不纳入本项目AGPL授权，也不因绑定RIS目录而继承目录代码的许可证 |
| 竞技场模拟引擎 | 固定 `surisuririsu/gakumas-tools` 成功 production revision 与源码归档；engine／data／许可证负载由归档重建，`node.exe`、Node.js 许可证、runner、scoring、calibration-cache 共5项由已验证宿主基线复用或生成。本次目录为68项RIS来源加5项宿主来源。晋级器核对源码 tree、canonical manifest、成功 production deployment、严格首父回滚 deployment、runner 协议和实际期数／舞台目录后才生成正式 sibling 输出 | Release 包内固定 JavaScript、数据、Node.js 运行时及完整许可证；精确版本、来源分区与逐文件散列写入 Release manifest 和包内 `assets/arena-winrate/manifest.json` | 任意移动 `latest`、无清单额外文件、只手写 `READY` 或无法由固定归档复算的引擎目录 | BSD-3-Clause 与 Node.js 许可证随二进制包保留 |

本批RIS目录固定为`0d0a85145258f700dbbab66d31acf87361297a37`，与新增卡牌身份配套。既有P道具和费用参考保留各自历史来源绑定，由发布检查验证与当前运行目录的覆盖和语义一致性；目录包含条目不表示所有新卡效果均已完成实机验证。

发布硬门：公开源码按允许清单生成独立、连续的公开提交；完整包只从已验证的公开提交、固定上游 Release、固定引擎和固定 Python 依赖构建。三套技能卡识别集合必须与包内 RIS 技能目录逐项相等，P 道具图库必须完整覆盖竞技场目录。卡面实机增量必须携带 NPZ、manifest、`hard_negative_evaluation.json` 三件套并重放累积硬负门。费用与 P 道具静态参考必须各自携带 NPZ、manifest、`production_handoff_evaluation.json` 三件套并通过 Release 重算；费用还必须以 engine manifest 绑定当前包内 `skill_cards.json + customizations.json` 字节，并通过 `ArenaEntityCatalog` 语义双向精确门；P 道具还必须从发布源码树实际加载固定 SHA-256 的独立生产来源证据，并将 manifest 的来源投影与其精确比对。引擎还必须核对 canonical source、固定归档、68+4 来源分区、成功 production deployment、首父回滚、runner 协议和实际舞台目录。任何用户配置、日志、缓存、截图、阵容、对局记录、凭据、本机路径、私有训练语料或无许可证参考项目内容均失败关闭。

2026-09-20 技能卡批次11：固定目录`41153f09d3ca9e88dbbefd9c533f51b48dcaaa3c`，官方PC历史清单705100:0062；追加877～880，基础／竞技场各4180行、880个ID，粗参考3413行。旧4176／3409行及两编码器不变。877完整UI来自玩家Exl_2002公开截图，878／879来自Game8；880经用户明确授权暂时共用879图片，manifest的`provisional_shared_from`保留此事实，并非独立强化图。新卡面资产要求配套`task095-provisional-shared-identity-v1`读取器，将879／880作为两个候选交给既有详情兜底；不得仅投放资产给旧读取器。原始图片继续排除于公开包。本轮未公开发布或完成实机验证。

### Arena complete-UI reference augmentation (2026-09-21)

The arena-only gallery includes 4176 complete-UI reference vectors from the five
previously frozen dataset manifests. Their manifest hashes are
recorded in the gallery build metadata; every source image hash was checked by the
exporter. No screenshot from the evaluation transactions is used as a reference.
No raw source image or new encoder is distributed. Existing source rights and
redistribution qualifications remain unchanged. User-authorized enablement precedes
pending real-negative, full-flow latency and opponent acceptance; it must
not be described as successful real-device acceptance. The base gallery is unchanged.

### Cost reference extension for catalog 2c575a46 (2026-09-25)

The 54th cost entry (880, green cost 3 with legal values 3/1) derives its base
mask and symbol descriptor directly from the previously promoted cost-3 template.
It is not an independent screenshot of card 880. All 53 previous base rows and
all 12 templates remain unchanged. The borrowed normal-state identity image,
which displays cost 4, is excluded from this cost build. Provenance binds the
previous three-file handoff and the new fixed catalog; the builder and release
validator verify the exact derivation. Independent live validation remains PENDING.

### Gallery batch 12 (2026-10-01)

The frozen catalog is `surisuririsu/gakumas-tools@9a305390a172cf927f168e63cafa8149b24b9448`
(successful production deployment 6763530892). Skill IDs 881–886 and P-item IDs
491–494 are appended. The decoded Japanese master mirror is still at its previous
revision. New identity records therefore explicitly use a joint source: catalog
labels, public internal IDs from `pinisok/GakumasTranslationDataKor@6f1282f6739dc704047236135363119b9ce8f119`,
official PC manifest 705100:0067 and actual complete UI references. These labels
are not represented as decoded official master fields or imported translations.

Skills 882/884/886 and items 492/494 use Game8 images; skill 885 uses the public
kirin_mets_Xeno post 2105128331121471932. Normal skills 881/883 and items 491/493
use user-authorized local Maa captures with Null input. Full screenshots and their
fingerprints remain local; release provenance binds only the isolated card/item
source crops. The native 64×64 item crops are resized to 130×130 without claiming
additional detail. Public images retain UNKNOWN capture provenance, and local
sources retain USER_AUTHORIZED_LOCAL_MAA. Neither becomes independent live
acceptance evidence. No original screenshots or source crops are distributed.

The base gallery contains 4,186 references; the arena gallery contains 8,362,
including the unchanged 4,176 previously enabled full-UI references. Badge
references total 3,419. All previous numerical references and both encoders are
preserved. P-item references increase from 436 to 440 with all prior PNG bytes
preserved. The P-item independent source evidence is
`tools/p-item-embedding/evidence/p_item_production_source_mixed_ui_20261001.json`,
SHA-256 `5252BF4596C18038F77FEBDE20E1E42416CD150F88D11189DA566DD03A35638D`.
Classification covers 886 skills and 494 items; item 495 is precollected locally
only. Source rights, release exclusions, runtime thresholds, the existing 880
provisional identity treatment and pending live/latency acceptance remain unchanged.

### Gallery batch 13 and inactive catalog placeholders (2026-10-10)

The frozen catalog is `gakumas-tools/gakumas-tools@6f138bd7eb4300935a473b3529bd82a1eb6661c6`
(successful production deployment 6961164205). P-item classification covers
499 IDs. Arena references append 496/497 to reach 442 references; all previous
440 PNG payloads, IDs and offsets remain unchanged. Item 495 and new items
498/499 are non-inheritable produce support items and have no arena reference.
The two new UI sources are the Game8 normal-state image and the actual
upgraded-state game image published at
`https://skypenguin.net/2026/10/09/post-170050/`. Capture provenance remains
UNKNOWN. The independently replayable evidence is
`tools/p-item-embedding/evidence/p_item_production_source_published_ui_20261009.json`,
SHA-256 `1A306AF34A0A3BD5B618419E2C4781063B1C38DC46B52A3B27AD566D88F9A3F2`.
The P gallery SHA-256 is
`9B37C597E8B5CCD4D4A9347461B58678B1595C3FBC38694C40FD946484AA8981`.
Source self-queries and offline replay do not establish independent live
recognition or complete-flow latency acceptance. Original screenshots and
builder crops remain excluded; third-party publication does not confer a new
image license, and game graphic rights remain with their original owners.

Skill classification and all three gallery inventories cover 908 IDs, while
only the previous 886 IDs have enabled image references. IDs 887–908 each add
one explicitly disabled neutral placeholder per component. Base reference
rows total 4,208, arena rows 8,384 and coarse card-face rows 3,441; their enabled
prefixes remain 4,186, 8,362 and 3,419 respectively. Both encoders and every
old numeric row are unchanged. The previous 4,176 arena full-UI references are
unchanged. This is catalog coverage, not recognition of 22 new cards.

The included `temporary-card.png` is locally generated neutral artwork marked
TEMPORARY / NO GAME ART, with no game image or user screenshot. Its SHA-256 is
`5F3F4AA46A01B9E23728B657467C3D03524AFE0E899654F713E7FB1B496A644C`.
Schema 2 consumers require `reference_enabled=false` for all placeholder rows
and exclude them from identity search, visual families, upgrade templates,
coarse matching and return-page reference protection. Assets and consumers
must be delivered together; old consumers reject these schema 2 assets.
887/888 retain the decoded official identity from the frozen master mirror;
889–908 retain UNKNOWN_PENDING official identity fields and preview catalog
labels, without invented asset/internal IDs or certified ordinary-state
effects. No actual card artwork or new image training is claimed for this
extension. Replacing it requires verified real sources and fresh validation.

Release validation binds each enabled prefix to a preserved schema 1 base,
retains the existing source and badge qualification gates, verifies the
classification and catalog bindings, and rejects any enabled placeholder.
The handoff stays
`USER_AUTHORIZED_TEMPORARY_PLACEHOLDERS_REAL_SAMPLES_PENDING`; no READY or
independent live PASS is manufactured. Existing rights, runtime thresholds,
necessary detail fallback and outstanding live/latency acceptance remain.

### Upstream card detector update (2026-10-10)

`resource/base/model/detect/cards.onnx` is the exact 10,605,695-byte model from
`SuperWaterGod/MaaGakumasu@3f3d37995ab612a9c725fc86cba4cacef09ed335`
(upstream v1.5.2; model introduced by commit `7fed4d0`). SHA-256 is
`5E9903521E9940296A088C9108EAE369CE622DD7DD27D05620D614DED6E1221C`.
The upstream repository and model metadata declare AGPL-3.0; the model
metadata identifies Ultralytics 8.4.66 and classes cards/recommend/useless.
Keep the upstream copyright and root AGPL license with this redistributed
model. This provenance entry does not certify packaged model loading or
synthetic inference; those remain release verification requirements. Real
game accuracy and complete produce-flow acceptance remain unverified.


### 二十项正式参考及同编号界面更新（2026-10-15／16）

本批纳入技能卡 889～908 的正式身份和真实来源参考，撤销这二十项禁用占位；三个正式组件恢复 schema 1，并保持 `READY_WITH_REAL_SAMPLES_PENDING`。基础图库 4354 行、竞技场图库 8530 行、卡面粗参考 3587 行，均覆盖并启用 908 个业务 ID；P 道具仍为 442 项参考／499 项分类。原 1～888 的分类对象、已启用数组、既有 4176 行完整界面尾集和两套编码器保持；卡面参考名称存储从 U10 扩到 U12，旧名称值及回转旧类型后的字节保持，不放宽身份或候选保护。

10 月 16 日的二十张普通／强化完整界面参考固定来自 `gakumas-tools/gakumas-tools@4d1b68d64bb825e564ad45442df25c3fe51f273b` 的 `packages/gakumas-images/images/skillCards/icons/889.png` 至 `908.png`；逐项 URL、原始大小、SHA-256、裁框和重采样方式保留在卡面 manifest。它们是第三方公开的原生 130×130 界面图，`capture_provenance=UNKNOWN`，不称为官方成品截图或独立实机证据。官方身份／原画与完整界面分别绑定；透明原画只用于其声明的向量参考，不作为完整界面替代。本次未重训或更换任何 ONNX 权重，后续同编号界面替换复用全部既有嵌入向量。

公开内容仅为现有允许范围内的数值图库、小型参考张量、类表、manifest 和公开安全汇总评估；不分发原始卡图、游戏资源包、私有训练集、玩家截图或逐样本私有回执。第三方目录代码的 BSD-3-Clause 不为游戏图形提供额外再许可，原游戏图形权利仍由原权利人保留。离线来源、继承、A/B 和固定回放门已通过；真实 DMM 独立样本、未知／截断／错误槽位拒识和完整读取节拍仍为 PENDING，不能将来源自查询视为完整竞技场实机验收。


### 正式参考增补与缺图披露（2026-10-22）

本批补充技能卡 909／910 的正式参考，以及 P 道具 500／501 的正式身份、图片参考和依据固定正式源编译的正文。三个技能组件的正式基底启用 910 个业务 ID，基础、竞技场、卡面图库分别为 4356、8532、3589 行；在此基础上仅追加 911～922 的十二条禁用占位，完整图库分别为 4368、8544、3601 行。旧数组的名称、类型、顺序和内容保持；完整界面旧尾集保留，ONNX 权重均未更换。P 参考组件仍仅含 444 条真实参考，既有 503 项分类保持后再声明 504～509。

当前缺失技能卡 911～922：「結果としての今」「ファンが望むこと」「なにかを続ける尊さ」「わずかずつの歩み」「ありのままのわたし」「認めてくれるひと」的普通／强化两态；以及 P 道具 504～509：「ヒーローの輝き」「夢見る輝き」「星々を統べる輝き」的普通／强化两态。强化图的预收集不代表普通图、正式绑定和识别验收已经完成。这十八项在本版不提供识别支持；分类缺项与发布清单明确记录，不能把它们视为已覆盖。

新增 `p_item_missing-reference.png` 为本地生成的纯白 64×64 RGB 展示占位，位于 P 参考组件之外，不进入向量库或任何启用识别参考。发布门仅对经完整目录字段、未启用状态和展示占位验证的六项 P 缺图兼容，其余图片、正文、身份及来源要求保持。技能占位继续排除在身份搜索、候选和返页参考保护之外。空白不构成新的游戏图形来源，也不提供游戏图形的额外许可。

上游目录在固定生产修订 `93f5d49a8b24667dfc4aacb335b6ea487930f801` 改用 CSV，构建及正常更新均使用同修订的官方转换器派生 JSON，并验证真实源码、转换器及派生结果。此格式兼容不替代卡牌身份和参考继承检查。正式910基底与922目录的兼容只接受完整922条内容、字段类型及数组顺序一致的转换结果。

上述来源、旧数据继承和禁用状态须由本批离线发布检查复核；真实 DMM 独立样本、完整竞技场读取和节拍验收仍待完成，不将来源自查询或保存样本回放称为实机通过。既有来源和权利声明继续适用。

### v1.0.1 新卡与偶像图库

- 技能卡 936–939 和 P 道具 526–529 的身份和强化关系由固定的正式目录与原生主表复核。技能参考使用 PC 清单 `705100:0097` 的两份发行方原画及固定的社区普通／强化界面图，P 道具参考和正文使用 [gakumas-tools 固定部署 b5b62dde](https://github.com/gakumas-tools/gakumas-tools/tree/b5b62dde3b522d6eb5e4f08f7de2207fb5292f84) 中的公开图标和详情。随包提供数值参考、强化标记及结构化数据。目录数据和项目代码各按原许可证发布，游戏图形权利仍归权利人。 [P 道具来源与逐项摘要](tools/p-item-embedding/evidence/p_item_production_source_published_ui_20261208.json)
- 固定 Hiro 的偶像头像识别图库从 504 张补到 551 张。新增 47 张来自 [KAA 固定数据包](https://github.com/kotonebot/kaa-game-data/releases/tag/data-edc305aac3ac0204806c96164ce36fb795ba81e1)，源档 SHA-256 为 `46d66cbe64198443573c251587221cc35615e54b5c4a724846cfd0c19212bca7`，按运行清单逐张绑定。游戏图像随识别资料提供，其权利仍归原权利人。

配套竞技场模拟组件固定 [gakumas-tools 生产修订 8827b07f](https://github.com/gakumas-tools/gakumas-tools/tree/8827b07f5aefa0b67c873723551ddf0e6b245873)。首次构建固定源树及依赖，技能、P 道具、费用参考与正文按随包清单校验。配套 MFA Core 源自 [MFAAvalonia v2.15.2](https://github.com/MaaXYZ/MFAAvalonia/tree/6065fe33798b72906c5079fa6f210646801d9a5c)，使用 [.NET 10 SDK（主版本 10、次版本 0、补丁版本 400）](https://dotnet.microsoft.com/en-us/download/dotnet/10.0) 的确定性构建。对应补丁与原有构建方式见 [MFA Core 补丁](tools/deployment/mfa/MFAAvalonia-v2.15.2-resource-update-github-fallback.patch)。Hiro、Rust 和 SIMD OCR 对应源码与 v1.0.0 的固定运行时相同。

### Hiro runtime in v1.0.2

The bundled Hiro runtime is fixed to [matto49/hiro-gakumas-hero](https://github.com/matto49/hiro-gakumas-hero/tree/204f5d8859d88cd3ad31ed817155c517cf32de16) and the [master-data snapshot](https://github.com/vertesan/gakumasu-diff/tree/928da0de728506cac1e90deeffd4e0f9aa56fa27) at `928da0de728506cac1e90deeffd4e0f9aa56fa27`. The pinned input manifest SHA-256 is `9fddd3f900f22f8f3a5846b417f214889f0bd0bb2f0597b5d308cdf7b539aa4e`. The bundled manifest SHA-256 is `efb8aa2f7108da7d9b9c0ca28e0fccfd448a85dde5408a92e41111fe3dda0266`. The paired SQLite catalog SHA-256 is `25166a6955374377475e89d8be3689e98867a4735c432fc9465c68fda782cc9a`.

The runtime uses both the pinned recognition pack and the KAA game-image references loaded by Hiro. Its 551-image idol gallery already includes the 47 references shipped in the preceding release. The fixture and font notices retain the provenance and rights of the game assets. Hiro's source licenses apply to its software, and the GakumasHelper license applies to its adapter. Additional source and license details are in `THIRD_PARTY_NOTICES/HIRO-RUST-OCR.md`.

The build recompresses the PNG pixel streams in the two pinned skill-card directories (4,163 files). File names and non-pixel PNG chunks are retained, and Pillow and OpenCV both decode each transformed image to identical pixels. An additional 21 UI templates retain the same decoded pixels after removal of EXIF metadata.

### v1.0.2 compact repack

The compact repack derives all four recognition indexes from the pinned v1.0.2 galleries. The shipped Hiro Python files contain the indexed loaders and retain the detailed deck review and existing desktop integration. The project source revision and pinned Hiro and master revisions are preserved. See the runtime manifest for exact artifact bindings.

The original runtime manifest is `efb8aa2f7108da7d9b9c0ca28e0fccfd448a85dde5408a92e41111fe3dda0266`. The compact runtime manifest is `fe1e53435c67bf5b305923b5099911ced03daca3497f73a0f1ff9851df8eabde`. It removes 4,206 stock card PNG paths after inventory verification. The corresponding-source archive contains the actual indexed reader source.

### v1.0.3 updater proxy repair

The MFA Core patch `E466B4437C7DCB8B9394ED9EA6F2ACC34DAF2CC9A773D425EBDE88527D71F44A` rebuilds the updater as `DA27DF68AFE2AE054E6FF4EFE7B7E7CC64ECF1E13164DC4A0A3463C5BBE6C7A7` from the pinned v2.15.2 source. The corresponding-source archive includes that source, the exact patch and build manifest. The compressed Hiro runtime and all recognition assets retain the compact v1.0.2 bytes.

### v1.0.4 arena, recognition and cultivation

The production snapshot for season 57 is [gakumas-tools/gakumas-tools at e186e903](https://github.com/gakumas-tools/gakumas-tools/tree/e186e9036362f913dc592f9628fcdb94b17bdb5f). The engine retains the historical project URL in its component manifest. Its 83-file source archive and the upstream BSD-3-Clause license accompany this release. Game data and artwork retain their respective rights. The engine code license does not grant rights to the game's content.

The skill and arena galleries share the existing table of 3,445 upgrade markers. All 939 previously enabled skill IDs retain their recognition data. IDs 940 and 941 and P-item IDs 530 and 531 are catalog entries only. Their placeholder images are disabled for recognition. The 464 P-item references and the existing HIF masks are retained. Card 47 now has a typed stamina cost and is no longer in the generic cost set. The other 53 generic references are unchanged.

The bundled text recognition helper is rebuilt from the SIMD OCR helper source under tools/task275/simd_ocr in this release. The pinned Hiro runtime, its corresponding source, and the v1.0.3 MFA Core patch are unchanged. The cultivation and arena changes reside in this project's host code.

### v1.0.5 portable resources and updater

The pinned Hiro revision and master commit are unchanged. `tools/deployment/compact_runtime.py` derives idol histograms, the two distinct support matrices, and per-reader item templates from the verified v1.0.4 stock inputs. Drinks use the existing source-file map. The additional nine item images remain available for formation matching. The original game assets and all of these derived representations retain the same attribution and rights boundaries. The original game images are not relicensed under the source code licenses.

The bundled master tables use the original table codec and reconstruct the same SQLite database under the protected runtime data directory. The modified Hiro readers are supplied as `tools/deployment/hiro/portable-stock.patch` and as complete source in the corresponding source archive. The client-side cache builder follows the database schema of the pinned gakumas-player source included in that archive.

The MFAAvalonia patch `12A06B292E142AB6514956C7D5E831F753E7D69C7A393A16FF924AFF457321F9` produces `MFAAvalonia.Core.dll` with SHA-256 `16958A4829D03C1D89D687B8FF1634182A1195AA9C1EC2CB27FD4C7F5F954239`. The upstream source, compiler and offline dependency pins remain unchanged. The updated code handles selective file repair, rotated logs, verified staging cleanup and background file compression.

### 识别资料与可选策略的源码更新（2026-12-22）

- 技能卡「海底のゆりかご」原版和强化版（940、941）已接入手牌、竞技场、强化标记和 HIF 遮罩索引。「零れ落ちるメロディ」两种状态（530、531）已接入 P 道具图库和正文 v15。可核对[道具来源](tools/p-item-embedding/evidence/p_item_production_source_published_ui_20261216.json)和[正文编译记录](assets/data/p_item_detail_text.json)。正文的源数据修订为 `146d0c031b582da049c3b1ef6d7bf48aadcffaa0`，目录修订为 `59bc132a514675c8010f5ba91fee9476cdc937f5`。图鉴名称、文字和图像权利归原权利方。
- 技能卡 942–951 和 P 道具 532–535 只登记目录身份。临时图不参与识别，缺少正文时不从相近名称推断。各图库保留原有验证记录和启用掩码。
- HIF 的可选千奈路线提供 GKH 适配代码和本地准备工具。外部 ChinAI 77 求解器及菜单模型、Sora 的 V2 开局模型均须另行取得授权，仓库不提供这些文件。使用者需自备与校验值相符、来源可信的文件。配置保留原有自定义方案，缺少依赖时不能使用相应策略。配有固定 Hiro 运行环境时，可以用 `python -m pytest -q tools/task275/tests` 运行适配层离线测试。
- 偶像之路的编成、搜索和重放功能改编自 [NanoAstral 的 PR #5](https://github.com/Kirinigh/Gakumas_Helper/pull/5)。普通爬塔可选的对局引擎和独立扫描器均使用 gakumas-engine 0.6.0。固定来源、MIT 许可、规划器归属及界面构建说明见[组件声明](THIRD_PARTY_NOTICES/IDOL-ROAD-SEEDLOCK.md)。源码更新不包含编成档案、运行日志、生成的主表或编译后的程序。

### v1.0.6 编成预览、对局引擎与识别资料

- [NanoAstral 的 PR #5](https://github.com/Kirinigh/Gakumas_Helper/pull/5) 提供编成、锁种、搜索及重放。保留原作者对早期本地 tower-assistant 规划器的署名。本版交付的是贡献到本项目的实现与后续适配，不含独立的 tower-assistant 程序。见 [组件声明](THIRD_PARTY_NOTICES/IDOL-ROAD-SEEDLOCK.md) 及 [Rust 依赖声明](THIRD_PARTY_NOTICES/IDOL-ROAD-RUST.txt)。
- 选用 [gakumas-engine 0.6.0](https://github.com/huochai67/gakumas-engine/tree/b9d8a91a6326a56b91e7497f2e20f805179469fa)。扫描器和对局引擎各自附带 MIT 许可。塔主表从固定 Hiro `204f5d88` 及其主表 `928da0de` 派生。MFAAvalonia 2.15.2 沿用 v1.0.5 基础补丁，再应用编成界面补丁。成品所用的界面与引擎源码、补丁、构建记录及说明见本版对应源码附件。引擎许可不改变游戏素材及主表的权利归属。
- 竞技场使用 [gakumas-tools 的正式部署](https://github.com/gakumas-tools/gakumas-tools/tree/0b83e4870bce88284ac43909a8269c892615b07f)。技能卡目录截至 959，启用 941 项。942–959 与 P 道具 532–539 仅保留身份，缺图占位不进入候选。P 道具图库 466 项，正文 v15 在当前 397 项中覆盖 389 项，其他 8 项停用。
- 千奈 HIF8 菜单、V3 考试与旧版策略均为自备资料的可选适配。源码中的准备和检查工具不附带作者模型、求解器、联调包或个人档案。HIF11 只提供数据检查，不提供推理接管。共享局面跟踪器限离线评估，不打入客户端。

### v1.0.7 竞技场与偶像之路

- [第 58 期开赛公告](https://x.com/gkmas_official/status/2135571345945878630)与[赛季配置](https://github.com/vertesan/gakumasu-diff/blob/0ba551c6c3f80abbc17ff046393c5a7461cf4167/PvpRateConfig.yaml#L2969-L3024)用于核对已开放期数、计分权重、回合总数和舞台道具。客户端按规则编写本地三场定义，不附原始主表。游戏规则、名称及素材权利归原权利人。
- [unoeins 的舞台表](https://github.com/unoeins/gakumas-tools/blob/master/packages/gakumas-data/csv/stages.csv)用于对照模拟中的属性回合分配和起始属性。这两项为模拟假设。客户端在需要下一期时可按数据读取并核对完整性，不加载外部可执行代码。本地赛季定义与下载的资料均独立于 RIS 的发布标识，优先采用 RIS 的正式舞台。
- 高分塔使用上版固定的 0.6.0 上游、主表与锁种程序。本版重新构建搜索适配器和引擎补丁，配套输入及许可证随对应源码附件提供。

### v1.0.8 竞技场与偶像之路

- [RIS 正式部署 f55a751b](https://github.com/gakumas-tools/gakumas-tools/commit/f55a751b178bc5aa43a6160e30619dbcf2e7e982)沿用原许可证。保留原始表，在已核对的 [stages.csv](https://github.com/gakumas-tools/gakumas-tools/blob/f55a751b178bc5aa43a6160e30619dbcf2e7e982/packages/gakumas-data/csv/stages.csv) 中仅对解析器的输入恢复 220 和 221 之间的换行。随包组件和独立更新使用同一转换，组件清单标明转换方式。
- 上述表的第 58 期仍为预览。客户端沿用上版正式三场定义，保留历史期数和 RIS 正式数据优先规则。牌面 933、934 使用该部署中的技能效果修正。
- 高分塔使用原有 0.6.0 引擎、主表和锁种程序。相邻回合重排在本项目的搜索适配器中完成，构建输入随对应源码提供。

### v1.0.9 竞技场与考试诊断

- 竞技场使用 [RIS 正式部署 6b4d4ae5](https://github.com/gakumas-tools/gakumas-tools/commit/6b4d4ae5f004ca26f39856b4468b34f5baf5b25c) 的引擎与数据。在安装候选前，按同一提交的文件清单核对每个复用或下载的文件。原始上游文件和许可证见对应源码附件。
- 塔与 HIF 的后台复演程序使用同一份 [gakumas-engine 0.6.0](https://github.com/huochai67/gakumas-engine/tree/b9d8a91a6326a56b91e7497f2e20f805179469fa) 的 Rust 代码。上游使用 MIT 许可证。适配源码见 `tools/task275/engine_tracker`，第三方许可见 `data/idol_road/LICENSE.gakumas-engine` 与 `THIRD_PARTY_NOTICES/IDOL-ROAD-RUST.txt`。
- 塔复用已有的 `tower-master.gkmp`。HIF 以同版主数据 `928da0de728506cac1e90deeffd4e0f9aa56fa27` 生成 `hif.gkmp`，不应用爬塔专用的开场计时修正。资料归属和适用范围沿用本清单的游戏数据说明。个人牌组、游戏记录和用户自备的千奈模型不随包提供。
- 技能卡 950、951 的身份和界面素材来自已核对的正式目录与 PC 清单 `705100:0112`。本版只追加手牌、竞技场和徽标的数值参考、两个强化标记与七组 HIF 遮挡视图的索引。旧卡特征保留，未附训练原图。固定塔主表及其编成缩略图范围保持不变。
- P 道具 534 至 537 的正文取自同版公开详情，按道具、角色和强化关系核对。正文 v16 保留既有 389 项，增加 4 项。编号 532、533、538、539 暂无已核对的正文。图像、文字和主数据的权利归各自权利人。
- 高分搜索在同一上游版本上使用本版 `tower.patch` 和搜索适配代码。主表与锁种程序保持原版本。界面使用已固定的 MFAAvalonia 2.15.2、原始发行补丁和本版的偶像之路控件重建。该组件对应的输入和构建记录见源码附件。

### Hiro 与考试主表更新（2026-12-26）

客户端固定 [Hiro 7451f1c7](https://github.com/matto49/hiro-gakumas-hero/tree/7451f1c74f23562e1ea4796bd17c2a0318a6eb90) 和 [游戏主表 0ba551c6](https://github.com/vertesan/gakumasu-diff/tree/0ba551c6c3f80abbc17ff046393c5a7461cf4167)。主表同时提供培育日程依赖、原生考试数据、塔及 H.I.F. 后台复演数据。五补丁版原始运行清单的 SHA-256 为 `c83304fdf96a0d7dc29c8a09f1240fa3ff8fce534e8989b87fba40ca671f086c`，精简后的清单为 `38a4348bac3eca97b9d51d36ba9ee5b02d76e94ef782dc67d5eeb9fa158e9014`。

技能卡与库存读取分别使用 `card-readers.patch` 和 `portable-stock.patch`。原生考试引擎在原五份补丁后依次应用 `hiro-tower-pool-cost.patch` 和 `hiro-tower-move-shortage.patch`，共七份补丁。重新构建的引擎区分免费和付费出牌，按手牌缺额补牌时只移动不足的张数。相对上述精简版，运行目录只替换 `src/gakumas_exam_rs.pyd` 和 `runtime-manifest.json`，新清单的 SHA-256 为 `3399c2a8f7938136a24f7e45b4e8cf67fb100c60bca69be391ac54a6e264dee2`。识别索引沿用已有游戏图像来源，游戏资料的权利归原权利人。软件来源与许可见 `THIRD_PARTY_NOTICES/HIRO-RUST-OCR.md`。

### Hiro 随机卡池与培育流程（2026-12-27）

本版采用 [Hiro df0d2ae9](https://github.com/matto49/hiro-gakumas-hero/tree/df0d2ae9d50f2898c8ef196311a0a6a3b349ae19)，继续使用[主表 0ba551c6](https://github.com/vertesan/gakumasu-diff/tree/0ba551c6c3f80abbc17ff046393c5a7461cf4167)。原生主表按该版导出器重新生成，文件名带 `-c7a32ed6` 后缀，新增 `ProduceCardPool`。技能卡与库存读取沿用上批两份补丁。七份原生补丁按原次序应用，第七份改用上游已有的目标数量字段计算手牌缺额。

完整运行清单的 SHA-256 为 `85238aaaf4316e542a845442c7f51ef4b3ced30593a0b563b00ef19e42480807`。沿用原有识别素材，按 `df0d2ae9` 重建 `assets/pack/card-index-v1/features.npz`，将 2,290 张牌面归为 2,014 组。配套精简运行清单的 SHA-256 为 `89e92029039ef815102508c4dbac04d040b629a853b918d62843462e4af9d4eb`。引擎源码、构建产物及许可见 `THIRD_PARTY_NOTICES/HIRO-RUST-OCR.md`。

### 自研培育和考试的独立运行目录（2026-12-28）

沿用上节的精简清单作为构建输入，保留固定主表、塔绑定、识别资源、规则库与原有许可。应用层由本项目的 `agent/production` 和共用考试内核承担。同一份七补丁原生扩展经构建路径重映射后写入独立目录。本地候选的运行清单 SHA-256 为 `b9d5609283c299d4741d4ae435e89f0a667f2bf5461140854836efed2053a4eb`，其中 `src/gakumas_exam_rs.pyd` 的 SHA-256 为 `cb8a0d86ef1b27d724ba73c9fd40eb2069c3c25de8b1db38d673e41aa142c619`。旧输入单独保存供重建与回退。两版沿用相同的上游素材来源和授权范围。

## 技能卡强化标记补充

- 152 和 153「届いて！」按 [gakumas-tools #952](https://github.com/gakumas-tools/gakumas-tools/pull/952) 及 [gk-img #55](https://github.com/gakumas-tools/gk-img/pull/55) 的角色图更新普通、强化各 13 份标记参考。两种等级共用原生技能卡编号。
- 950 和 951「皆さんを夢中に（輝）」保留 [原图配对](https://github.com/gakumas-tools/gakumas-tools/pull/926)，追加 [新参考](https://github.com/gakumas-tools/gakumas-tools/pull/970)，普通与强化各一份。两组均关联原有业务编号。仅更新识别用数值参考和对应清单，未添加原始截图、模型权重或新的业务编号。游戏图像及其内容的权利归各自权利人所有。
