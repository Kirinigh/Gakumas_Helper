# Gakumas Helper 使用手册

第一次使用，请先看[安装与连接](GETTING_STARTED.md)。日常、培育、偶像之路和竞技场可以分别使用。只想跑培育或爬塔时，无需先重算竞技场。

## 按任务查找

| 目标 | 从哪开始 | 运行前确认 |
| --- | --- | --- |
| [日常与兑换](../README.md#daily) | 一键日常 | 取消不需要的挑战、购买与兑换 |
| [初、NIA、H.I.F.](../README.md#produce) | 一键培育 → 开始培育 | 核对培育模式、套组、次数与体力药。已有 H.I.F. 本战进度时，从「仅本战」续跑 |
| [爬塔与高分挑战](../README.md#tower) | 实用工具 → 偶像之路 | 选择目标偶像与楼层。仅做离线搜索时，需有已存编成、今日种子，且关闭「重新锁种」 |
| [竞技场](ARENA_WIN_RATE.md) | 一键日常 → 添加任务 | 先单独重算己方，确认编成后再挑战。单次和每日挑战都会用掉次数 |

## 版本、排障与反馈

- [与上游的区别](UPSTREAM_DIFFERENCES.md)介绍本项目保留和扩展的功能。主分支文档可能先于安装包更新，具体入口请对照[你所用版本的公告](https://github.com/Kirinigh/Gakumas_Helper/releases)。
- [更新与回滚](UPDATE_AND_ROLLBACK.md)说明完整包、增量更新与竞技场组件的区别，以及如何迁移和恢复。
- 遇到读数不全、目标不唯一或上次操作结果不明时，先看[故障排查](TROUBLESHOOTING.md)。保留现场和记录，不要反复点击开始或删除待决记录。
- 反馈前阅读[隐私与安全](PRIVACY_AND_SAFETY.md)和[问题反馈与分流](../SUPPORT.md)，只提供脱敏后的最小复现信息。

## 进阶功能与开发

- [H.I.F. 本机策略包](HIF_PACKAGES.md)和[考试进程接入](HIF_EXAM_PROVIDER.md)适用于有配套模型与规则的用户。普通培育无需先配置外部进程。
- [本机外部出牌建议](EXAM_ADVISOR.md)面向算法开发者。宿主负责执行动作和核对结果。
- [贡献说明](../CONTRIBUTING.md)列出代码、测试、素材与来源要求。

## 从源码运行离线评测

在公开源码根目录使用项目的 Python 环境运行。示例使用合成局面和固定种子，无需客户端、账号或第三方数据。

```powershell
python -m tools.task280_gkbench_smoke --local-seed 280
python -m tools.task285_seed_bench --worlds 4 --planning-worlds 4 --output benchmark.json.gz
python -m tools.task280_local_unclipped --arm draw-first --output local-episode.json.gz
python -m tools.task285_seed_bench --continuation prior --two-round --output two-round.json.gz
```

第一个示例校验公开动作绑定与规则回放。第二个示例在相同裁判种子上比较即时得分策略、独立采样规划和首步诊断组，并在报告中分别记录终局分数、非法动作和配对差值。诊断组只用于分析模拟中的随机状态影响。

单局耗时诊断记录超过 5 秒及 6050 毫秒的决策。局面使用独立的整局时限，`--arm prior` 可运行同一局面的对照策略。两轮评测按首轮体力缺口和剩余的实体瓶位构建第二轮局面，使用独立于首轮的裁判种子，按首轮登记分加第二轮原分计算配对结果。两个命令均需指定新的输出文件，报告中的得分用于核对合成规则和评测过程。

离线整局运行器也可接入 `tools.task280_decision_box.open_decision_box()`。`uinet-1.1` 和 `uinet-2.1` 接收调用方提供的模型、考试上下文及已确认的出牌历史，`strong` 接收调用方提供的策略工厂。二次取牌可显式配置策略工厂。三档测试均使用合成替身，覆盖公开观测投影、合法动作绑定和实际离线规则回执。
