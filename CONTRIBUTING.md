# 贡献说明

感谢参与。请先阅读[问题反馈与分流](SUPPORT.md)、[与上游的区别](guides/UPSTREAM_DIFFERENCES.md)和[隐私与安全](guides/PRIVACY_AND_SAFETY.md)。

## 先开 Issue

公开 `main` 保留连续的源码历史，可以按实际功能、修复和文档变化多次提交，不要求每次提交都升级版本或发布下载包。`main` 可以领先最近的发布版本；需要安装的用户请使用 Release 下载包。已发布的标签与下载文件不会被覆盖。开始较大修改前请先开 Issue 讨论范围；维护者会把确认采用的修改同步到开发源码，再以经过核验的公开源码提交更新 `main`。

小型、可复现且不涉及私人样本的修复可以直接提交 Pull Request (PR)，但仍须解释根因、行为变化和验证范围。

## 提交说明

每个提交对应一项真实、可说明的逻辑变化，标题直接写清修改内容，必要时用正文解释根因和验证结果。例如：

- `fix(arena): 结果页就绪后再计入识别次数`
- `docs(support): 补充反馈所需的日志信息`

普通功能、修复或文档提交使用相应的 `feat`、`fix`、`docs` 等摘要，不写成发布版本的公告。多个独立变化可以分成多个提交，同一版本号可以保留在这些普通提交中。只有发布新版本（包括预览版）时才提高版本号、整理发布说明、构建下载包并创建标签和 Release；该次发布的标签、源码提交和下载包来源必须一致。

## 变更要求

- 修复根因并保留失败关闭；不得用降低阈值、无限重试、猜测身份或跳过字段验证制造表面通过。
- 真实挑战链优先禁止胜率虚高；不得把综合力或不完整队伍替代为模拟输入。
- 只改问题所需范围，不混入无关格式化、重构或依赖升级。
- Python 改动运行相关测试与 Ruff；JSON/YAML 改动至少完成解析和相关测试。
- 新增外部代码、模型、数据或图库时，必须说明来源 revision、生成方式、许可证/再分发状态和兼容版本。
- 不引入来源不明二进制，不要求关闭 Defender/UAC，不使用游戏注入或内存读取。

## 培育与出牌策略接入规范

新算法用稳定标识登记到 [策略工厂 (strategy factory)](agent/live_decision/high_score/policy_factory.py)。沿用同一份登记生成客户端选项、选择运行模式和恢复原局。在工厂文件末尾按下例登记。正式算法可从独立文件导入。Maa 和离线工具有两种导入名称，先查共享登记，以便任一种先加载时都能找到算法。示例仅演示接法，不改变默认策略。

```python
if not registered_profile('example-first'):
    class FirstLegal:
        def __init__(self, opening):
            self.plan = opening.plan_type

        def choose(self, request, legal):
            return legal[0]

    register_policy(
        'example-first', shared=FirstLegal, label='示例策略', label_hant='範例策略',
        modes={'hajime', 'nia', 'legend', 'qualify', 'main', 'tower'},
    )
```

### 一次登记，按能力选择接法

| 选择 | 实现要求 |
| --- | --- |
| 通用策略 `shared` | 传入 `builder(opening)`，每场构造独立对象。`choose(request, legal)` 返回给定集合中的动作，或包含该动作和可选估分的 `DecisionIntent`。 |
| 同协议权重 `model_loader` | 传入 `loader(exam)`，返回带 `decide(view)` 的模型，声明 `version=1` 或 `2`。塔的 `exam` 可为 `None`。同一加载器会交给现有 Python 离线模型转换器，仍需该转换器所需的主表、考试与历史字段。结果 `action` 为合法列表中概率最大的动作，平局取首个。`probs` 与本次 `legal` 等长同序、值有限且和为 1。 |
| 特殊原生适配 `native` | 传入 `builder(profile, *, model, exam)`，返回 `NativePolicy`。只有需要不同观测编码或原生搜索时用这条路径。与 Python 规则核联调时可另传 `python` 构造器。 |
| 作用域 | `hajime` 为初，`legend` 为初 LEGEND，`nia` 为 NIA，`qualify` 和 `main` 分别为选拔和本战，`tower` 为普通塔。只声明实际支持的模式。省略 `label` 的内部策略不生成界面。简繁名称可分别传 `label` 和 `label_hant`，同名可只传前者。 |
| 资源与回退 | `preflight()` 核验本地制品。`full_deck`、`requires_stage` 和 `raw_engine` 仅按真实需求声明。`advisor`、`screen_resume`、`stage_fallback` 与 `fallback(request, legal, error)` 显式选择。故障回退仅用于未派发的提案，仍须通过合法动作绑定。 |

### 一场考试的约定

- **观测 (observation)**　原生通用策略从 `request.facts` 读模式、场次、楼层、倍率来源、牌实例的定制和成长、附魔及剩余次数等。`observed_types` 按实际回合从第一个格子排列，未知为 `None`。`forecast` 从当前回合开始。`label` 表示实际场次，`step` 是模型编码。例如本战第二轮为 `r2`，按末场主表读取，模型编码沿用 `AUDITION_MID2`。`request.state` 持有规则状态与牌区。牌库只保留已知牌顶的顺序。离线资料未提供的字段保持未知。详见[字段定义](agent/live_decision/live_core/strategy_view.py)。
- **动作 (action)**　保留原 `card_instance_id` 和物理槽 `source_slot`。序号从零开始。不得按同名、同图或压缩后的瓶子次序重建目标。唯一合法动作、强制跳过和外部顾问可能由宿主直接绑定。策略不得截屏、点击、操作用户资源或按模型输出提前推进游戏状态。
- **多段选择 (secondary choice)**　可实现 `select_cards(menu)`，返回满足范围的具体实例标识列表。返回 `None` 委托现有规则。`on_choice(receipt)` 只接收已核实的实际槽位。保留重放指定的目标和进行中的选择进度。
- **状态和恢复 (checkpoint)**　有跨步记忆时成对实现 `save_state()` 与 `restore_state(state)`。只保存本算法重建需要的小型 JSON 数据，禁止存运行对象、原图、已有整段历史或大小随重试无限增长的搜索树。恢复会先核对属于同局的派发记录，首个回调可能是已有动作的后态。`observe_transition(before, action, step)` 仅在规则确认后收到一次。不得在恢复和通知中重新提交动作。
- **结算 (settlement)**　`on_event(event)` 可接收开始、恢复、提案、派发、目标回执、核销、重读、结果、轮间、停止及关闭事件。`on_final_score(score)` 只接收已读游戏分数。估分可留空。已确认不合格但没有可读分数时发送 `unscored`，不传零分。首轮 `interval` 按顺序提供已核饮料、三属性倍率和最大体力。无证据处保留未知。`close()` 用于释放资源。详见[事件和存档](agent/live_decision/live_core/strategy_session.py)。

### 培育与考试共用登记

培育菜单和考试共用[策略登记表 (policy registry)](agent/strategy_registry.py)，同名策略在两个范围内分别登记。菜单负责路线、选牌偏好和资源取舍，考试策略从当前合法动作中选择。整局状态、物理槽位、派发回执和实分都由宿主管理。

为 HIF 增加非战斗预设时，在[培育策略工厂](agent/production/brain/cultivation_policy.py)末尾登记，或从该处导入登记模块。下面的示例把咨询和训练排在前面。

```python
from agent.production.brain import cultivation_policy as menus

if menus.describe_policy('example-shop') is None:
    def build_menu(options):
        return menus.CultivationPolicy('example-shop', route=('shop', 'training'))

    menus.register_policy('example-shop', menu=build_menu, label='优先咨询', label_hant='優先諮詢')
```

- `menu(options)` 接收本局设置和当前偶像、竞技场练卡标记，返回不可变的 `CultivationPolicy`。宿主写回真实身份。提供 `label` 后，选项生成工具会将预设列入「HIF 培育策略」。
- 资源预检 (preflight) 可用 `preflight()` 检查本地制品。需要在选拔和本战之间共享资源时，用 `activation(policy)` 返回上下文管理器 (context manager)。整局退出或异常时释放资源。登记与生成选项时不加载模型。
- 千奈 77 通过专属整局方案配对培育和考试，继续校验偶像、场次和原局策略。普通菜单预设不能单独启用这项能力。
- 测试可用 `with register_policy(...)` 临时登记策略。用例需验证设置到实际决策、选拔转本战、恢复、异常退出及下一局互不影响。菜单用例以 `tests/test_cultivation_policy_<标识>.py` 命名。

### 提交前离线验收

在含 `tools/task275/policy_check.py`、`live_core_package.py` 与所列测试的完整开发树根目录运行。检查依赖本地模型、主表及原生规则。精简源码和安装包可能不带这些离线工具。添加有界面选项的登记后先生成选项。检查命令本身只读界面资源，不更新安装，也不连接游戏。

```powershell
python -m tools.task275.policy_options --write
python -m tools.task275.policy_check
```

检查会在两个全新进程核对导入顺序，检查双语选项、模式限制、实际回执边界，再对登记的算法按适用模式运行模拟考试。每个场景核对两步动作和最后的显示分数。声明存档时还会重建一笔已确认待核销动作，检查恢复时不会再派发。由备用策略代打或收到通知异常时，离线检查判为未通过。可重复添加 `--profile <标识>` 附带验证本地原生策略，`--options-only` 仅检查登记、菜单和基本回执。千奈 77、画面推荐和高分重放保留各自的专用入口。新策略须添加自己的回归用例，覆盖其实际支持的计划、合法与非法动作、回执恢复和失败情况。文件按 `tests/test_battle_policy_<算法名>.py` 命名，检查命令会自动收录。提交时列明适用模式、缺失字段、权重与主表来源、恢复行为和验证范围。合成画面与模拟作业回执不能代替实机验收。

## 禁止提交的内容

- 账号、邮箱、Cookie、令牌、密钥、凭据、本机路径或设备标识；
- 完整配置、日志包、缓存、对局记录、截图、ROI、崩溃转储；
- 原始用户游戏截图、私人训练数据或其可链接指纹；
- 未经许可的第三方资源、游戏素材搬运或来源不清的模型；
- 内部任务卡、会话记录、开发仓库历史或未清理的临时文件。

如果识别修复需要私人图像，请先开不含图像的 Issue。未建立合适的非公开传输和清理流程前，不要把样本提交到公开仓库。

## PR 说明

PR 至少写明：

1. 可复现的根因；
2. 为什么现有安全门不足；
3. 修改后的唯一生产路线；
4. 运行过的验证及结果；
5. 未验证环境和回滚方式；
6. 来源/许可证变化（没有则明确写“无”）。

公共 PR 不应修改发布版本、更新仓库、许可证或 Release 资产，除非对应 Issue 已明确批准该发布范围。
