# 本机外部出牌建议

外部算法可以从当前画面的合法动作中选一项，例如打出第 2 格的牌。GKH 保留对应的原始牌实例，核对最新画面后通过原 Maa 会话执行。外部程序不能通过这个协议指定坐标、改写分数或补发动作。

这是开发者接口（API）。它和 [HIF 规则 91](HIF_EXAM_PROVIDER.md) 的本机策略包分别使用独立的协议。此接口没有新增客户端菜单、插件发现或自动下载。现有策略仍是缺省路径。只对自己审核过的脚本使用本机进程，独立进程与 Python 隔离参数不提供操作系统级沙箱。

## 绑定一段考试

在创建考试会话的同一个任务上下文中绑定客户端。下面的 `run_existing` 代表宿主本来就会调用的考试入口。保留原有策略选项，`modes` 列出允许提供建议的模式。宿主仍处理开局、恢复、输入和结算。

```python
from agent.live_decision.high_score.policy_factory import use_exam_advisor
from agent.production.advisor_rpc import LocalAdvisorClient


def run_with_advice(run_existing, trusted_script):
    with LocalAdvisorClient(trusted_script) as client:
        with use_exam_advisor(client, modes={"tower", "hif"}):
            return run_existing()
```

- 模式值包括 `tower`（偶像之路）、`hif`（HIF）、`hajime`（初）和 `nia`（NIA）。未选中的模式保留原路径。每个独立任务使用自己的客户端，生命周期由调用方管理。
- 适用于共用考试循环的原生网络策略、原生塔搜索、游戏推荐与基于画面的规则策略。ChinAI、单独登记的求解器和既定动作重放仍由各自的宿主管理。不要把这个接口用于接管已派发未核销的动作。
- 也可以注入实现 `call(method, params, timeout_s)`、`notify(method, params)` 的可信本地客户。阻塞的读写超时由客户处理。自带的 `LocalAdvisorClient` 接受显式提供的 Python 脚本，使用独立进程和标准输入输出。不要从游戏文本、存档、模型回复或普通任务参数读取启动命令。
- 这个接口只管首个出牌、饮料或跳过意图。选牌后出现的移牌、保留、复制与其他选择面板仍沿用已有流程。

## 请求与回复

使用每行一条 UTF-8 JSON 的远程过程调用（JSON-RPC 2.0），对照 [Hiro 固定版的考试接口](https://github.com/matto49/hiro-gakumas-hero/blob/df0d2ae9d50f2898c8ef196311a0a6a3b349ae19/src/hiro/plugins_external_proxies.py)。回复必须原样带回请求的整数 `id`，每行立即刷新。没有 `id` 的消息是通知，无须回复。

| 方法 | 外部算法要做什么 |
| --- | --- |
| `initialize` | 收到 `role=advisor`、`contracts=1.3`、`host=GKH`。回复 `{"ok":true,"notify":["exam.executed","exam.not_executed"]}` 作为 result。只发送已订阅的通知。 |
| `exam.round_start` | 第一条可咨询的画面到达后开始。读取 `context.mode` 和 `context.exam` 区分场次。HIF 第二轮的 `round_no` 为 2，其余按 Hiro 缺省值 1。可以回复 null。 |
| `exam.decide` | 读取 `state` 和 `legal`。回复 `{"pick":0}` 表示选择本次列表第一个动作，或回 null 交给原策略。 |
| `exam.executed` | 宿主已核对游戏后态，收到对应的 `pick`。只在这里记为已用。 |
| `exam.not_executed` | 目标已变、宿主撤销了未派发意图或确认没有生效。不要自行重试。 |
| `exam.round_end` | `result.score` 只取宿主交回的实分。无分数结束时 `result` 为 null。结算请求可以回复 null。 |
| `shutdown` | 回复 null 后退出。 |

`legal` 按当前候选顺序排列，`pick` 从 0 开始。每项为既有 1.3 动作。下面的 0 选中物理第 4 瓶，因为第一个候选的 `slot` 为 3。不得将 `pick` 直接当作槽号，不得按名称合并候选。

```json
{"jsonrpc":"2.0","id":7,"method":"exam.decide","params":{"state":{"exam":"r2","remaining_turns":1,"hp":20,"score":0,"hand":[],"drinks":[{"slot":3,"drink_id":"example","available":true}]},"memory":null,"previews":null,"legal":[{"kind":"UseDrink","args":{"slot":3},"version":"1.3"},{"kind":"Skip","args":{},"version":"1.3"}]}}
{"jsonrpc":"2.0","id":7,"result":{"pick":0}}
```

`PlayCard` 和 `UseDrink` 都用从 0 开始的物理槽位。`Skip` 没有槽位。动作是否可选以当次 `legal` 为准。主机可能在返回后发现画面已变化，因此提议和点击回执都不足以证明效果已发生。

## 能看到的信息

- 只传当前读数，包括剩余回合、当前属性、千分比倍率、体力、元气和本人分数。部分宿主还提供当前状态、架势和额外回合。读取未知时保留 null，0 代表确实读到零。
- 手牌按物理顺序列出 `slot`、`card_id`、`upgrade` 和 `available`。看不清强化时可传基础卡号，强化值留空。相同卡号的两个物理位置仍然可以独立选择。
- 饮料按实际瓶位列出。某个槽看不清时不拿上一帧的身份填补。没有整列读数时整列可为 null。
- 不发送原始截图、文件名、用户目录、引擎快照、策略私有记忆、牌库顺序、种子或预测日程。`memory` 与 `previews` 留空。不要依赖 Hiro 的完整状态序列化。

## 失败、恢复和停机

正常弃权、无效索引、声明使用隐藏信息、异常或超时都交回原策略。原策略失败时继续沿用原有停止条件。自带客户端沿用 Hiro 的初始化 10 秒、单步默认 30 秒及通知写入 5 秒，设置 `timeout_s` 只影响选用的外部建议。超时不会重发同一次决策。开场回调失败后当场停用外部建议。

未确认动作跨任务恢复时，宿主先读取实际后态。强制跳过、旧局动作以及其他宿主主动发起的动作不会记为新插件的建议。无法判定结果的中断不伪造成功或失败。通知写入失败不能触发再次点击。
