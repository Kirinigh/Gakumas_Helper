# 偶像之路对局引擎

普通自动爬塔和高分挑战共用本地 Rust 引擎与塔主表。两条路径的输入、决策和恢复方式各自独立。Maa 负责截图、输入和动作回执。

## 普通自动爬塔

在「偶像之路 → 出牌策略」选择「gakumas-engine（本机搜索）」。默认仍为「游戏推荐出牌」，UINet 和 Hiro · Rust GNRPA 也可继续选用。新选项需要项目固定的 Hiro 原生模块、带本补丁的对局引擎和配套主表，不需要 UINet 权重。

- 发起挑战前确认引擎支持公开局面搜索，核对楼层、偶像、两页编成、逐卡定制和道具。缺少楼层绑定或卡图、同卡同等级的不同定制无法区分时停止。续战只接受能与当前游戏日、编成和画面对应的已确认记录。该策略对局尚未结束时，其余策略（含游戏推荐出牌）不会接管续战、重试或结算。
- Hiro 根据实读手牌和回执维护当前状态。[策略适配器](../../../agent/live_decision/high_score/tower_gakumas_engine.py)只提交公开信息。只剩一个合法动作时直接沿用该动作。其余情况由[普通塔搜索](src/public.rs)在 800 毫秒搜索预算内抽取 8 组可能的未知牌序和回合属性，每组先比较终局星数，再比较分数。复演后按首选票数、星数合计、分数合计依次比较。进程启动、主表加载及画面操作另计。
- 每次只返回当前动作。二次选择和新生成的牌仍按现场核对。并列、超时、动作失效或回执不明时停止。普通策略不会发起锁种、额外采样挑战或读取高分路线。

## 从源码构建

[build_engine.py](../build_engine.py) 从本地 gakumas-engine 仓库导出固定提交到临时目录，校验并应用 [tower.patch](tower.patch)，再把本目录放到源码旁边编译。Cargo.toml 中的相对依赖路径针对这个临时目录。原仓库保持不变。Cargo 使用随适配器保存的锁文件。离线构建需要本机已有所需 Rust 依赖。

在 Helper 根目录执行。把 `$engineRepo` 指向包含提交 [0.6.0 固定提交 `b9d8a91a6326a56b91e7497f2e20f805179469fa`](https://github.com/huochai67/gakumas-engine/commit/b9d8a91a6326a56b91e7497f2e20f805179469fa) 的本地 gakumas-engine 仓库。使用项目已配置的 Python、Rust 和固定版 Hiro 主表。输出仅放在开发树 `.local/idol-road/bin`，不要写入正在使用的客户端。

```powershell
$bin = ".local/idol-road/bin"
python tools/idol_road/build.py $engineRepo
python tools/idol_road/build_engine.py $engineRepo $bin --offline
python tools/idol_road/pack_master.py "$bin/idol-road-engine.exe" "$bin/tower-master.gkmp"
python -m pytest -q tools/idol_road/tests/test_engine_rules.py tools/idol_road/tests/test_stages.py tools/idol_road/tests/test_offline.py
python -m pytest -q tests/test_idol_road_engine.py tests/test_idol_road_search.py tools/idol_road/tests/test_idol_road_recorded_dispatch.py tools/idol_road/tests/test_idol_road_recorded_host.py
python -m pytest -q tools/idol_road/tests/test_tower_gakumas_engine.py tools/idol_road/tests/test_idol_road_engine_host.py
```

上述 `pack_master.py` 只导出当前开发环境的主表。组装客户端时，[编成构建工具](../../deployment/formation_art.py)从已验证的考试规则包和随包竞技场资料生成普通挑战与高分挑战共用的卡牌数据，并以当前编译的引擎重新生成 `tower-master.gkmp`。组装时不复制开发环境的旧卡包。

更新竞技场目录时，用 [卡表同步工具](../../sync_skill_card_catalog.py) 同时生成两张待审表，示例中的 `bundle` 指已核验的候选目录，`review` 是空的本地输出目录。

```powershell
python tools/sync_skill_card_catalog.py bundle/assets/arena-winrate/node_modules/gakumas-data/json review/skill_cards.csv --node bundle/assets/arena-gka/data/runtime/node --options-output review/customizations.json
```

以图库的官方编号和强化等级连接两个目录，采用原生规则的费用、次数和定制分支，逐级复核定制价格。定制详情的文字与动作格式来自 `gakumas-data`，正文为空时由原生卡表补足。旧的定制顺序只有在读屏和编成管理器能映射回相同分支时才保留。共用表和两个原生引擎保留普通消耗与直接消耗两项成长。旧版 Python 模拟器仅支持普通消耗成长，同向同值的成对变更在该模拟器编译时沿用原有的普通消耗处理。

审查后将两张表同步到 `assets/data`。[主表构建工具](../../deployment/tower_card_master.py) 在组装目录中用相同来源复算。编成管理器的新增卡图来自识别图库，沿用原版展示补图范围。复测时让主进程和所有子进程使用同一份组装目录。

### 主表正文与关联规则

GKA 原生数据省略了本地化说明。更新主表时，从同一批已验证的 `source-snapshot.json`、`effect-snapshot.json` 和对应的 `*.yaml.verified.gz` 生成差异。以下 `catalog.tables` 使用组装前的 Hiro 固定输入，`verified` 指向该批核验资料。

```powershell
python tools/deployment/tower_card_text.py catalog.tables bundle/assets/arena-gka/data/runtime/node verified review/tower_card_text.json
```

生成时对照技能卡、考试效果、附加状态和关联道具的全部既有记录。旧说明有改动时，只改原位置的文字字段。核对差异后更新 `tools/deployment/tower_card_text.json`，重建并复核运行目录和高分卡包。原生输入与旧主表的战斗值有冲突时，按报出的表名、编号、等级和字段核查两边来源，不能直接用新文字覆盖旧规则。

组装会沿每个已绑定编号检查全部强化等级、各级定制、触发条件和随机卡池。隐藏精炼的 0 级和 1 级、只提供普通版的卡、没有官方编号和卡图的占位各按自身资料处理。构建用的说明差异不单独安装。

## 高分挑战的离线试算与路线预览

有一份编成 JSON 即可试算。以下命令读取指定文件，使用假设的开局种子。试算不会打开编成库或游戏控制器，也不会生成当日种子或实机成绩。

```powershell
python tools/idol_road/manage.py --formation $formationJson --simulate 8765432 --seconds 5 --threads 2
```

使用已有档案时，运行 `python tools/idol_road/manage.py --list`，按列表里的显示编号选择编成。命令行 `--deck` 采用当前显示编号，界面持久化使用内部 ID。以下命令假设选用档案 1 的第 2 份编成。

```powershell
python tools/idol_road/manage.py --profile 1 --deck 2 --simulate 8765432 --seconds 5
python tools/idol_road/manage.py --profile 1 --deck 2 --search 30 --objective stars
python tools/idol_road/manage.py --profile 1 --deck 2 --preview --objective stars
```

- `--simulate` 仅试算。输出的手牌位置对应模拟时的顺序，不能当作实机坐标。
- `--search` 和 `--preview` 要求已核实的当日种子。种子和路线按编成、游戏日和规则版本区分，星级优先与分数优先分开保存。档案切换前请确认游戏账号和对应档案。
- 不带操作参数可打开交互式管理器。遇到已中断的进度，先停止原任务，核对游戏中的实际状态。只有确认可以放弃时才使用“核对未确认操作”。该操作不会退回游戏资源或重置重试额度。
- 高分模式默认「仅搜索」并关闭「重新锁种」，使用当前编成已保存的今日种子。「仅重放」还需要今日路线。「搜索 + 重放」会启动正式挑战，当前编成没有今日种子时会先自动锁种。开启「重新锁种」会强制重新采样，包括「仅搜索」。采样会进场、跳过多个回合，使用免费再挑战。「仅搜索」随后返回编成页。seedlock-fast 只参与开局候选筛选。规则版本更新后，旧种子和路线不再自动使用。
- 主表已明确绑定的楼层会核对战斗配置和机关。没有预先绑定时，编成页可根据回合、三维、倍率、机关和固定道具唯一确定配置。高分挑战在进入编成时读取两页，正式挑战前沿用本次编成。只有普通塔的本机搜索策略会在规划后再次读取整套编成。

界面构建与旧配置迁移见 [图形界面补丁说明](../../deployment/mfa/IdolRoad/README.md)。本次未采用原拉取请求中的开发包制作脚本，保留项目原有安装与更新流程。

## 协议与兼容性

- [setup.py](../../../agent/idol_road_search/setup.py) 从编成、主数据和楼层配置构造输入，保留技能卡的物理顺序和定制成长。Rust 负责日程抽取、对手随机数消耗、洗牌、发牌和状态推进。
- 工作进程以主数据包路径为参数，从标准输入读取一份 UTF-8 JSON。每次执行一个命令。普通塔用 `capabilities` 检查引擎能否加载主表并支持公开搜索，`public` 只接收当前局面、楼层配置、合法动作和搜索预算。高分挑战确认候选使用 `confirm`，逐步复演使用 `replay`，全跳过采样局使用 `skip`，高分搜索使用 `search`。搜索输出多行 JSON，每次发现可复演的新纪录就发送 `route`，正常结束发送 `complete`。停止任务时 Helper 结束本次子进程，保留已写入的纪录。
- [search.rs](src/search.rs) 和 [branches.rs](src/branches.rs) 移植原 tower-assistant 的整局 GNRPA、完整回合枚举、显式二次选牌、前缀再搜索和限时尾局枚举。
- 高分求解时，每个工作线程只在本次求解的同一起点内复用已计算的出牌前缀，最多保留 512 个局面。再次遇到相同前缀时仍根据当前策略和随机数重新选择。超出容量、牌区使用扩展存储或规则表发生独立变化时，继续按完整规则推演。普通爬塔沿用原入口。
- 续搜同一游戏日、同编成、同种子和同目标的已复演路线时，先从这条路线的不同位置试算后续出牌。最多用一次分支优化的时长（5.1 秒），同时不超过整局阶段预算的三分之一。其余时间照常尝试全新开局。没有可用路线时直接从头搜索。
- 逐回合优化会保留一部分从第一步就改变走法的候选，也会尝试在已有连招中途换牌或换选牌目标。只有本回合新出现的选牌菜单才单独参与分支优化名额的分配。等价局面去重时，同一出牌动作优先保留已复演的具体选牌目标。
- 尾局搜索只为还要继续推演的分支保留完整局面。已结束的分支保留动作、选牌、排序依据及按当前目标计算的排名。大菜单同分时沿用原有排序，保留同分路线的访问次序。
- 最高分优先的整局搜索会从已核对的编成读取流派。普通爬塔、星级优先、仅重放和旧版未传流派的请求保持原有流程。流派与计划类型不匹配时沿用原主搜。
- [流派引导搜索](src/search/beam.rs)采用束搜索 (Beam Search)。每轮保留一批当前最有希望的局面。好印象牌组具备每回合自动按比例增长的效果时，每批独立起点均按用户选择的深度运行，单项上限 11 秒。时间充足时保留完整的独立搜索时长，时间紧张时平均分配至少八成时间给各起点。其余至多两成时间集中用于从第一回合另找新路线，兼顾剩余复制机会、增长持续时间和结算时机。先小规模试搜，再按实际速度调整保留数量。
- 其他编成每三个独立起点保留一个完整搜索，其余起点在各自时限内最多用五分之一、上限半秒，从自己的完整路线继续试牌。单任务不足 150 毫秒时不拆分。好调保留实际层数和绝好调覆盖时间，集中考虑可用攻击段数，好印象考虑消耗返还，干劲和元气分开看转分机会，强气考虑本回合释放收益，全力区分当前值与累计值。上述估值只参与候选保留。日志中出现“流派引导搜索”表示该分支已通过完整复演并刷新纪录。
- 整局搜索占设定时长的 40%，分支优化占 50%。开局回合数决定尾局起点，每轮按耗时和节点增长估算能否再向前一回合。最后 10% 由尾局精算、剩余分支和[全局改牌](src/search/edits.rs)共用。全局改牌最多占总时长 3%，上限 5 秒，逐步尝试至多 5 处插入、删除或替换。新局面重新生成合法操作和选牌菜单。
- [相邻回合重排](src/replay/reorder.rs)给已发布最佳路线及最多三条不同候选合计追加至多 1 秒。每次只调整相邻两回合内的已有动作，后续仍按原回合和原顺序出牌。手牌和复制目标换位时，按实例重新找槽，核对强化、定制、成长与生成来源。每组最多尝试 4,096 次出牌或结束回合，超过 32 步的组合跳过。无改进就提前结束，完整复演和读写另计。
- 流派引导、全局改牌和相邻重排的提分路线分别按选择槽位和目标实例复演。分数优先只要求终分更高，星级优先还要求星数不降。无法确认、未完成或同分时保留原纪录。
- 星级优先时，在搜索和复演中都核对对手分数与附加条件。第 26 层检查终局负面状态数，第 27 层检查已除外的 SSR 数。分数优先时仍按原始得分搜索。搜索受时间、分支数量和去重表大小限制，结果是预算内最佳有效路线。
- [replay.rs](src/replay.rs) 通过同一引擎的观察器与选牌接口导出候选、目标和每步状态。保存时将选牌槽位换成实例标识，读取时由当步候选反查槽位。旧版记录使用相同的开局卡牌编号和生成顺序。得分、星数或目标不一致时停止。只有完整通过同一引擎复演的路线才能执行。

## 更新主数据时的检查

开考触发的延迟效果从 T0 计时。打包脚本只给这类触发器生成校正后的效果副本，保留普通出牌和跳过触发器的延迟。0.6.0 已提供恐慌随机费用、已结束回合数门槛和条件检索。塔补丁负责开局效果与减抽、固定体力消耗、状态费用、眠气与元气减益、终局负面状态及已除外 SSR 计数。续战时还原上一张牌、累计出牌数和状态生效时点。当前塔机关中的卡牌搜索条件全部对应已除外 SSR。如果出现其他搜索条件，打包会停止并提示适配。

塔内向牌堆随机插牌时，剩余 N 张牌共有 N+1 个插入位置，包括最后一张之后。普通塔和高分塔共用引擎的插牌逻辑，其他托管考试的规则不变。[当前主表](https://github.com/vertesan/gakumasu-diff/blob/0ba551c6c3f80abbc17ff046393c5a7461cf4167/ExamSetting.yaml)已显式启用 `fixMoveCardDeckRandomPositionEnable`。仅在旧主表缺少该字段时，塔沿用 [12 月 15 日的设置](https://github.com/vertesan/gakumasu-diff/blob/146d0c031b582da049c3b1ef6d7bf48aadcffaa0/ExamSetting.yaml#L81)。

规则版本 `tower-4` 沿用原有的存档失效机制。首次打开档案会清除旧规则的种子、路线和断点，保留编成及结算记录。请在本局结束后升级，重新锁种和搜索，再使用重放。

更换上游版本时需要重新核对随机数顺序、效果来源、复制实例编号、额外回合属性和特殊选牌。对未绑定楼层的合成测试仅验证引擎及控制流程。实机仍需核对编成和机关。
