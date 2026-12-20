# 偶像之路高分引擎

高分挑战只调用一个 Rust 对局引擎。seedlock-fast 只筛选开局种子。Helper 继续使用共享的主数据、图像识别和游戏控制层。自动爬塔有自己的策略入口。

## 从源码构建

[build_engine.py](../build_engine.py) 从本地 gakumas-engine 仓库导出固定提交到临时目录，校验并应用 [tower.patch](tower.patch)，再把本目录放到源码旁边编译。Cargo.toml 中的相对依赖路径针对这个临时目录。原仓库保持不变。Cargo 使用随适配器保存的锁文件。离线构建需要本机已有所需 Rust 依赖。

在 Helper 根目录运行以下命令。已配置项目固定主数据的开发环境可以直接生成本地测试用数据包。生成客户端时 [package.py](../package.py) 会使用随包 Python 和客户端主数据单独生成该包。

```powershell
$bin = ".local/idol-road/bin"
python tools/idol_road/build.py $engineRepo
python tools/idol_road/build_engine.py $engineRepo $bin --offline
python tools/idol_road/pack_master.py "$bin/idol-road-engine.exe" "$bin/tower-master.gkmp"
python -m pytest -q tools/idol_road/tests/test_stages.py
```

完整的 Maa 开发版构建和界面测试见 [GUI 补丁说明](../../deployment/mfa/IdolRoad/README.md)。

## 协议与兼容性

- [setup.py](../../../agent/idol_road_search/setup.py) 从编成、主数据和楼层配置构造输入，保留技能卡的物理顺序和定制成长。Rust 负责日程抽取、对手随机数消耗、洗牌、发牌和状态推进。
- 工作进程以主数据包路径为参数，从标准输入读取一份 UTF-8 JSON。每次执行一个命令。确认候选使用 `confirm`，逐步复演使用 `replay`，全跳过采样局使用 `skip`，高分搜索使用 `search`。搜索输出多行 JSON，每次发现可复演的新纪录就发送 `route`，正常结束发送 `complete`。停止任务时 Helper 结束本次子进程，保留已写入的纪录。
- [search.rs](src/search.rs) 和 [branches.rs](src/branches.rs) 移植原 tower-assistant 的整局 GNRPA、完整回合枚举、显式二次选牌、前缀再搜索和限时尾局枚举。按关卡回合数决定尾段长度，独立评分时校验关卡附加星级条件。搜索受时间、分支数量和去重表大小限制，结果是预算内最佳有效路线。
- [replay.rs](src/replay.rs) 通过同一引擎的观察器与选牌接口导出候选、目标和每步状态。保存时将选牌槽位换成实例标识，读取时由当步候选反查槽位。旧版记录使用相同的开局卡牌编号和生成顺序。得分、星数或目标不一致时停止。只有完整通过同一引擎复演的路线才能执行。

## 更新主数据时的检查

开考触发的延迟效果从 T0 计时。打包脚本只给这类触发器生成校正后的效果副本，保留普通出牌和跳过触发器的延迟。构建补丁实现恐慌造成的当回合随机体力费用、眠气导致的元气减少、终局负面状态计数和已除外 SSR 计数。当前塔机关中的卡牌搜索条件全部对应已除外 SSR。如果出现其他搜索条件，打包会停止并提示适配。

更换上游版本时需要重新核对随机数顺序、效果来源、复制实例编号、额外回合属性和特殊选牌。对未绑定楼层的合成测试仅验证引擎及控制流程。实机仍需核对编成和机关。
