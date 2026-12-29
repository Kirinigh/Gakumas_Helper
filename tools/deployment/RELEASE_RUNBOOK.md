# Gakumas Helper 版本更新与公开发布运行手册

本文是维护者执行上游同步、普通公开源码提交、公开发布快照、完整包和 GitHub Release 的稳定操作契约。它只描述长期不变的步骤、停止条件和核对关系，不记录当前任务状态、某次发布进度或移动中的版本号。

本文不授予联网取得、远端写入、Release 发布、本机安装或切换活动版本的权限。每个发布批次仍须取得对应授权。

## 1. 当前适用范围

- 发布器支持 `arena_preview` 公开预览版与 `arena_release` 正式版；本批次使用哪一种必须与用户授权一致。正式发布表示进入 Stable 通道，不表示竞技场全部稳定性目标已验收；未完成的实机验证仍写入 manifest 的 `known_gates` 和发布说明。
- 公开版本使用独立 GKH 语义化版本 (Semantic Versioning, SemVer) `vMAJOR.MINOR.PATCH`；本批次固定的上游 Maa 标签作为独立来源字段记录，不拼入 GKH 版本。
- `arena_preview` 的 manifest 通道为 `beta`，GitHub Release 必须是 prerelease；`arena_release` 的通道为 `stable`，Release 必须是非 prerelease，并设为 GitHub Latest。不得只修改远端开关而保留不同资格的包。普通客户端更新固定复用 MFAAvalonia 内置 GitHub 资源更新及其文件事务回滚；本文的候选、散列、Defender 和公开历史门只服务构建／发布，不构成第二套客户端更新协议。
- 公开发布与本机安装是两个独立批次。发布流程不得覆盖现有安装，也不得自动切换 `current`。
- 普通源码更新使用 `--source-update`，在已验证的公开 `main` 上追加单父的功能、修复或文档提交，保持父提交的版本号，不生成本次发布公告、不打包、不创建 tag 或 Release。可以逐次推送，也可以积累多个已验证提交后一次普通快进 (fast-forward) 推送；每次推送仍须核对相应授权和明确提交清单。

启动公告与 GitHub 发布说明 (Release notes) 是独立产物。启动公告从 `tools/deployment/public/STARTUP_ANNOUNCEMENT.md` 生成到 `assets/resource/announcement/01_更新公告.md`，只保留面向用户的更新摘要、使用方法与提醒；不得附加逐提交日志或制品校验元数据。GitHub 页面由 `generate_release_notes.py` 调用固定 git-cliff，使用 `tools/deployment/git-cliff.toml` 对两版之间全部公开提交分类，列出作者、提交链接、完整版本比较及制品来源。不得再把启动公告正文直接作为 GitHub 发布说明，也不得要求两处正文相等。新快照不再携带旧 `assets/resource/Changelog.md`。普通源码更新与完整历史检查均优先采用新路径，仅在新路径不存在时兼容旧路径；迁移和后续源码更新必须保留已发布正文的原始字节。

## 2. 完成定义与硬对齐门

一次发布只有在完成复核时下列关系全部成立才算完成：

```text
远端 main SHA
= 新版本 tag 指向的 SHA
= GitHub Release 的 tag 目标 SHA
= 公开源码快照 SHA
= GAKUMAS_HELPER_BUILD.json 的 source.revision
= Release manifest 的 application.source_revision
```

同时必须满足：

| 对象 | 必须成立的关系 |
| --- | --- |
| `README.md`、`assets/interface.json`、`pyproject.toml` | README 使用通用版本结构，机器元数据声明本次 GKH 版本和公开仓库 |
| 候选包 `interface.json`、构建清单、Release manifest | 版本、仓库、上游标签和源码 SHA 一致 |
| 完整 ZIP、Release manifest、checksums | 本地文件名、大小和 SHA-256 互相一致 |
| GitHub Release 资产 | 数量、文件名、大小、`uploaded` 状态和 digest 与本地一致 |
| Release 状态 | 资产复核前保持 draft；发布后非 draft，预览版为 prerelease，正式版为非 prerelease 且 Latest |

任一关系不成立时必须停止，不得用发布说明、手工页面编辑或“稍后补齐”代替硬对齐。

上述 `main` 对齐是该次发布完成时的检查。发布后允许通过普通源码提交继续推进 `main`，领先最近 Release；已发布 tag、该次发布源码 SHA 与制品来源仍保持一致，不随 `main` 移动。普通源码更新只核对本次提交及公开历史，不承担新版本、下载资产或 Release 完成门。

## 3. 发布状态机

版本发布批次只允许按以下顺序前进：

```text
PREPARE
  -> SOURCE_VERIFIED
  -> PUBLIC_SNAPSHOT_VERIFIED
  -> CANDIDATE_VERIFIED
  -> ASSETS_VERIFIED
  -> REMOTE_PREFLIGHT_PASSED
  -> REFS_ALIGNED
  -> DRAFT_VERIFIED
  -> PUBLISHED
```

- 当前状态的全部门未通过时，不得进入下一状态。
- 任何输入、版本、源码提交或资产字节变化都会使后续状态失效，必须从受影响的最早状态重新执行。
- 每次本地尝试使用独立 `<UTC>-<sourceSHA7>-aNN` build/run ID 目录；输出一经生成不得覆盖，但本地失败不消耗目标 SemVer，也不得为此重复复制未变化的大型输入。
- 不得从已运行或被更新器混写的安装目录构建候选。
- 不得从含未提交改动的共享工作树构建公开包。

普通源码更新按第 7 节生成并验证公开提交，按第 10 节核对适用的远端预检项，然后只快进推送 `main`。它不进入候选构建、资产、tag、草稿或 Release 阶段。

## 4. 版本语义

1. 版本发布批次必须分别固定 GKH 版本、上游 Maa 标签和上一通道版本，并把后者传给 `--previous-channel-version`；上游标签只能写入独立 provenance／manifest 字段。普通源码更新沿用父版，不运行需要此通道参数的候选构建器。
2. GKH 版本只允许 `vMAJOR.MINOR.PATCH`。没有特殊要求的公开发布默认将上一独立公开版本的 `MINOR` 加 1、`PATCH` 归零；需要安装或分发的内部调试版本在当前基础版本上递增 `PATCH`。用户显式指定版本时优先使用指定值，仍须满足发版版本的唯一性和严格递增要求。普通源码提交保持父公开提交版本，不为每个提交升版。项目处于 `0.x` 时，`MINOR` 表示基础大更新，`PATCH` 表示该基础上的内部迭代；只有项目正式完工才把 `MAJOR` 升至 `1`，正式 Release 身份本身不触发升 `MAJOR`。
3. 已进入独立命名空间后，版本发布目标必须按 SemVer 严格高于父公开提交版本、上一独立公开版本及目标通道的有效独立候选。仅本地生成的快照、候选、资产或冒烟失败不消耗版本，同一目标 SemVer 在新 build/run ID 目录重建；旧输出不得覆盖或复用。新的发布版本身份首次进入规范安装目录，或通过远端 `main`／tag、draft／Release、任一版本化资产或分发副本首次写到隔离区之外时才视为已消耗，后续需要发版的修复使用新的版本号。保持父版本的普通源码提交不消耗新版本，也不改变该版本已有下载包；公开发布继续遵守上述默认 MINOR 规则或用户显式要求。
4. 旧 `vMAJOR.MINOR.PATCH+gkh.*` 组合版本到独立 GKH SemVer 只允许一次人工安装迁移。构建清单必须把这次迁移标记为 `requires_manual_bootstrap=true`；此后不得回退到旧命名空间。
5. README、指南和 Issue 示例使用 `vXXX` 或结构占位符，不冻结当前精确版本；`interface.json`、构建清单、Release Notes、来源／散列证据和历史任务记录必须保留实际版本。
6. `update_contract.requires_manual_bootstrap=true` 时发布说明必须要求手动安装；否则说明应引导用户使用 MFAAvalonia 内置 GitHub 资源更新，不得再用自定义“全故障矩阵未完成”阻止正常升级。
7. 独立 GKH SemVer 不重置 MFA 对同一仓库全部 Release 的版本比较。远端仍存在数值更高的旧组合 Release 时，必须逐通道模拟 MFA 的筛选与 SemVer 排序；任何声明为自动更新入口的通道会把旧版选为候选时，不得宣称该通道自动升级已恢复。旧组合版本全为 prerelease 时，Stable 会过滤它们，允许发布新的正式版并单独核验 Stable 自动更新；Beta／Alpha 仍可能选中旧版，须保留为不受支持。纯手动迁移 prerelease 发布须说明 Stable 看不到 prerelease。
8. 首次向空的目标通道发布时，`--previous-channel-version` 使用上一已公开独立 GKH 版本作为版本递增基线；它不表示该通道曾发布过此版本。批次证据必须分别记录目标通道为空、选用的独立版本基线，以及其他通道的实际最高候选。不得因 Stable 为空而改用只在 Beta／Alpha 出现的旧组合版本，也不得据此重复标记首次人工命名空间迁移。

## 5. PREPARE：冻结批次输入

每个版本发布批次在修改前固定并记录：

- 官方上游仓库、标签、完整提交 SHA；
- 官方 Windows x86_64 Release 文件名、大小、SHA-256；
- 发布资格、目标通道、各通道实际最高候选、上一独立公开版本和本次派生版本；目标通道为空时明确记录递增基线来源；
- 公开仓库 URL；
- 本地开发基线提交和隔离工作树；
- 本地 build/run ID；它只进入 `.local` 目录名和任务证据，不进入产品版本、`interface.json` 或公开 manifest；
- 竞技场引擎、Python 依赖、模型、图库和数据的固定 revision/schema；
- MFAAvalonia Core 正式 bundle、固定上游 `v2.15.2` 来源、manifest/DLL 散列及许可证通知；
- 单独升级 MaaFramework 时，固定官方平台 ZIP、版本与 SHA-256，以及同版 Python wheel 的官方来源与 SHA-256；不能只升级 Python 包而保留旧宿主框架；
- 许可证、再分发状态和所需人工复核；
- 本批次允许的联网、远端写入、发布和本机安装边界。

官方 Release digest、官方 checksums 和本地 SHA-256 必须一致。取得的二进制执行 Defender 扫描。远端标签、资产或来源无法唯一确认时停止。

所有命令在执行前还必须绑定为 PowerShell 变量，不在命令行中直接使用未加引号的占位符：

```powershell
$ReleaseWorktree = (Resolve-Path -LiteralPath '<VERIFIED_RELEASE_WORKTREE>').Path
$Python = (Resolve-Path -LiteralPath '<VERIFIED_PYTHON_EXE>').Path
$DevelopmentWorktree = (Resolve-Path -LiteralPath '<DEVELOPMENT_WORKTREE>').Path
$MfaCoreBundle = (Resolve-Path -LiteralPath '<VERIFIED_MFA_CORE_BUNDLE>').Path
$Repository = 'https://github.com/Kirinigh/Gakumas_Helper'
$Version = '<VERSION>'
$PreviousVersion = '<PREVIOUS_MFA_CHANNEL_VERSION_OR_EMPTY_CHANNEL_INDEPENDENT_BASELINE>'
$Qualification = '<arena_preview_OR_arena_release>'
$ReleaseChannel = switch ($Qualification) {
  'arena_preview' { 'beta' }
  'arena_release' { 'stable' }
  default { throw 'Unsupported release qualification' }
}
$ReleaseDate = '<YYYY-MM-DD>'
$ExpectedRemoteMainSha = '<40_HEX_REMOTE_MAIN_SHA>'
$PublicParentDirectory = [System.IO.Path]::GetFullPath('<NEW_VERIFIED_PUBLIC_PARENT_DIRECTORY>')
```

- `$ReleaseWorktree` 必须是本批次已经验证的隔离发布工作树；三个发布脚本一律从该绝对路径调用，不依赖当前目录。
- `$PreviousVersion` 来自目标 MFA 通道实际可枚举 Release 的最高候选；目标通道为空时使用第 4 节规定的独立公开版本基线。通道实际状态、基线来源和公开 `main` 版本必须分别记录。
- `$Qualification` 只能为 `arena_preview` 或 `arena_release`，并与本批次授权及后续 manifest、GitHub Release 标志一致。`$ReleaseChannel` 按上述映射传给候选构建器；其默认值 `beta` 仅保留旧预览命令兼容，正式发布必须显式传 `stable`。
- `$Python` 必须是已经验证的虚拟环境解释器绝对路径。执行 `& $Python --version` 并记录版本；不得在命令失败时退回 PATH 中的 `python`。
- 所有已有输入路径用 `Resolve-Path -LiteralPath` 固定为绝对路径；尚不存在的输出目录用 `[System.IO.Path]::GetFullPath(...)` 固定，并确认其父目录正确且目标不存在。
- 其余尖括号值也先绑定为变量。PowerShell 变量作为独立参数传入，确保含空格的路径或标题不会被拆分。

普通源码更新只需固定开发基线、已验证脚本与解释器、公开仓库、预期远端 `main`、选定公开父提交、提交说明、提交日期、输出目录和本次明确提交清单。沿用以上绝对路径和授权要求，按实际改动复核来源、许可证和相关验证，不要求准备与本次源码变化无关的完整包输入。提交清单记入已有批次证据，按父子顺序记录 SHA 与实际变化，不另建平行状态台账。

上游同步任务交付的每一笔产品提交，在公开导出时必须同时使用 `--source-update --upstream-sync`。批次来源清单用于确认其属于上游同步，不按作者、标题中的“同步”字样或目录猜测；本地独立改动不得混进同一笔上游提交。导出器保留原中文标题与正文，自动追加标准提交尾注 `Upstream-Sync: true`；公开消息不写内部任务编号。已有手工尾注与该开关同时出现时停止，避免重复或冲突。

派生 git-cliff 配置优先识别这一尾注，统一放入 **🔄 上游同步**，优先于 feat/fix/docs/perf 等类型；本地提交仍按原类型分类。提交尾注只用于生成分类，不显示在公告正文；具体改动、链接与作者保留。新批次接收上游任务时必须逐项核对来源清单、导出开关、公开提交尾注和最终分类，避免遗漏标记。不得因本规则回写既有提交或旧版公告。普通快照导出的历史校验继续接受并保留这些尾注，启动公告不受影响。


## 6. SOURCE_VERIFIED：隔离同步与源码验证

1. 从已提交基线创建独立工作树和发布分支；共享脏工作树只读保护。
2. 用一次性上游 URL 查询和取得固定标签，不给开发仓库配置持久 remote。
3. 先比较上游版本差异和本地修改重叠，再合并固定上游标签。
4. 对发现的问题分别记录为上游原生、本地派生、混合或正常行为；正常行为只补必要说明，不伪装为代码缺陷。
5. 更新所有受影响的源码、资源、任务、数据、依赖、版本元数据、来源和用户说明。
6. 运行相关测试、全量 pytest、相关 Ruff、JSON/YAML 解析和 `git diff --check`。同一冻结输入已有通过记录时直接引用；后续变化只重跑受影响检查，不因输出目录变化重复全仓测试。最终公开快照测试仍按第 7.4 节执行。
7. 仅在仓库已存在可离线复用的 Node/npm 与 `maa-tools` 时运行其检查；不得为单次发布临时下载工具链。
8. 将发布输入固定为一个完整、已验证的开发提交 SHA。

## 7. PUBLIC_SNAPSHOT_VERIFIED：生成公开源码快照

### 7.1 固定公开父历史

首次准备本次提交链时实时读取远端 `main`，并把它完整取得到一个不带 remote 的独立父仓库。禁止使用浅克隆、开发仓库或开发仓库的 linked worktree 充当公开父仓库：

```powershell
$RemoteMain = @(git ls-remote --exit-code $Repository 'refs/heads/main')
if ($LASTEXITCODE -ne 0 -or $RemoteMain.Count -ne 1) {
  throw 'Cannot uniquely verify public main'
}
$LiveRemoteMainSha, $RemoteRef = $RemoteMain[0] -split '\s+', 2
if ($LiveRemoteMainSha -notmatch '^[0-9a-f]{40}$' -or
    $RemoteRef -ne 'refs/heads/main' -or
    $LiveRemoteMainSha -ne $ExpectedRemoteMainSha) {
  throw 'Public main does not match the frozen parent'
}

git init -q -b main $PublicParentDirectory
git -C $PublicParentDirectory fetch --no-tags --no-recurse-submodules `
  --no-write-fetch-head $Repository $ExpectedRemoteMainSha
if ($LASTEXITCODE -ne 0) { throw 'Full public-parent fetch failed' }
git -C $PublicParentDirectory update-ref refs/heads/main `
  $ExpectedRemoteMainSha ('0' * 40)
git -C $PublicParentDirectory checkout -q -f main
$PublicParentSha = $ExpectedRemoteMainSha
```

如果保留了构建器生成的独立公开快照，也可直接复用。其 `HEAD`、`refs/heads/main` 必须同时等于选定的 `$PublicParentSha`，且仍须通过构建器的完整父历史验证。父快照可以等于已冻结的远端 `main`，也可以包含本次尚未推送的已验证普通提交；后一种情况须证明 `$ExpectedRemoteMainSha` 是其祖先，并把新增提交按顺序列入本次明确提交清单。远端发生变化时停止重新核对，不静默替换已冻结基线。

### 7.2 普通源码提交

每次先固定一个只包含本项逻辑变化的开发提交与新的输出目录，再准备无字节顺序标记 (Byte Order Mark, BOM) 的 UTF-8 提交说明文件。首行为 `type(scope): summary` 格式的具体标题，`scope` 可省略；可以空一行后写正文说明根因、行为和验证范围。例如标题 `fix(arena): 结果页就绪后再计入识别次数` 或 `docs(support): 补充反馈所需的日志信息`；只有确实包含对应变化时才使用这些说明。普通提交不得使用冒充发版的消息，`release` scope 保留给发版。`--message-file` 必须与 `--source-update` 同用。

将说明文件绝对路径绑定为 `$CommitMessageFile`，父公开提交的版本绑定为 `$CurrentPublicVersion`，日期绑定为 `$CommitDate`，再执行：

```powershell
& $Python (Join-Path $ReleaseWorktree 'tools\deployment\build_public_source_snapshot.py') `
  --source-root $DevelopmentWorktree `
  --source-revision $DevelopmentSha `
  --output $PublicSnapshotDirectory `
  --version $CurrentPublicVersion `
  --source-update `
  --message-file $CommitMessageFile `
  --commit-date $CommitDate `
  --repository $Repository `
  --public-parent-root $PublicParentDirectory `
  --public-parent-revision $PublicParentSha
```

`--source-update` 必须有已验证公开父提交，不能创建初始根。版本必须等于父版；不会生成本次发布公告。`--commit-date` 是 `--release-date` 的同义参数，日期仍为 `YYYY-MM-DD`，不能用自由格式时间。一次生成只增加一个真实逻辑提交；下一项变化可以把已生成快照作为父仓库再次生成，依次更新 `$PublicParentDirectory`、`$PublicParentSha`、开发提交、说明文件和独立输出目录。后续提交标题描述和正文使用中文，保留既有类型/范围前缀，不重写已公开历史。

### 精简完整包的运行库布局

显式固定 SDK 覆盖后，打包器将逐字节相同的 Python 原生库与宿主 `runtimes/win-x64/native` 合并，在既有构建清单的 `framework.native_layout` 记录 `shared`。必须配套包含共享加载入口的 `agent/main.py`，不能只从旧包删除 DLL。Python 使用官方 `MAAFW_BINARY_PATH` 入口；原 wheel 的 `RECORD` 保留，覆盖恢复用其原摘要核对共享宿主文件，忽略旧包遗留的同名 Python DLL。正常匹配安装与覆盖整理不应触发 pip 重装。旧包覆盖会保留新 ZIP 未包含的旧文件，因此下载体积收益不等于已安装目录立即减少同样大小。

裁剪仅限 NumPy/Colorama 的测试用例目录、与 `libs/MaaAgentBinary` 相同的旧根目录工具，以及已验证 OpenCV 5.0.0.93 的 `opencv_videoio_ffmpeg500_64.dll` 视频插件。保留 `numpy.testing`、头文件、元数据、许可证、Node、必要模型、两套不同图库与 Python 默认的 MaaAgentBinary 工具。实际产品处理静态图片，后续若新增视频文件读写功能，必须重新引入并验证相应后端；不要据此扩大到删除其它 OpenCV DLL。

发布前验证仍包含：实际宿主与 AgentServer 库加载、首次依赖检查、旧包覆盖且旧版本记录残留时的恢复、图片编解码和模型推理、隔离 GUI 首启以及实际 ZIP 逐文件核对和扫描。离线模拟器默认路径及工具字节检查不等于模拟器实机验收。本地体积候选可以复用未变 Core；正式包仍须满足源码补丁与 Core bundle 绑定，不能把待构建的其它 Core 修复声明为已包含。

同批多笔提交可在一个 Python 进程中调用现有导出函数，共享内存中的历史检查结果：

```python
history_cache = PublicHistoryValidationCache()
for options in frozen_commits:
    result = build_public_snapshot(**options, history_cache=history_cache)
```

每笔仍使用明确的源提交、父仓库、父提交和独立输出目录，按实际结果承接下一笔。仅复用同一完整路径与 Git blob 的成功文件检查；新路径、新内容和版本、公告、配置元数据照常读取。所有历史的 Git 对象、路径、提交关系与最终 HEAD 完整扫描保持执行。缓存只活在本次进程内，不保存为文件；耗时和返回的 `history_validation` 计数记入既有批次记录。

普通提交完成下文共用核对和相关测试后，可以按第 10 节的源码推送预检逐次或成批推送：

```powershell
git -C $PublicSnapshotDirectory push --dry-run $Repository HEAD:refs/heads/main
git -C $PublicSnapshotDirectory push $Repository HEAD:refs/heads/main
```

dry-run 必须通过；正式推送前再次确认远端预期 SHA。成功后读取远端 `main` 并确认等于此次最后一个公开提交。推送失败或连接中断时先查询远端再决定后续动作；不创建 tag、不运行候选或资产构建、不创建 Release。

### 7.3 版本发布提交

版本发布才使用更高 SemVer、生成版本公告，并继续第 8—13 节的构建和发布流程。以下命令使用第 5 节固定的批次变量和上文选定的公开父提交：

```powershell
& $Python (Join-Path $ReleaseWorktree 'tools\deployment\build_public_source_snapshot.py') `
  --source-root $DevelopmentWorktree `
  --source-revision $DevelopmentSha `
  --output $PublicSnapshotDirectory `
  --version $Version `
  --release-date $ReleaseDate `
  --repository $Repository `
  --public-parent-root $PublicParentDirectory `
  --public-parent-revision $PublicParentSha
```

### 7.4 每次生成的共用核对

生成后必须确认：

- 独立 Git 仓库、仅有 `refs/heads/main`、无 remote，`HEAD` 的唯一父提交精确等于本次生成选定的 `$PublicParentSha`；
- `$PublicParentSha..HEAD` 恰好一个提交，完整可达历史只有一个根，历史合并只接受已核实的公开对象，开发提交对象不得出现在输出库中；远端基线到 `HEAD` 可以有多笔新增提交，数量、顺序和 SHA 必须与本次明确提交清单完全一致；
- 工作树干净，`git fsck --full --strict --no-reflogs` 通过且无不可达对象；
- 每个可达提交的原始 Git tree 路径与 blob 都通过公开允许清单和隐私扫描；空树、Windows 设备名、路径大小写碰撞、路径个人标识、伪装或嵌套 ZIP，以及归档成员路径、内容、comment/extra 元数据均失败关闭；不能以 `.gitattributes` 的 `export-ignore` 或 `export-subst` 隐藏内容；
- 无本机运行态、用户数据、凭据、链接/重解析点、内部任务标识或开发历史；
- 新公开提交的作者及提交者固定为 `Kirinigh <293894750+Kirinigh@users.noreply.github.com>`，使用GitHub账号关联的隐私邮箱与显式日期；历史同时接受原 `Gakumas Helper Release <noreply@gakumas-helper.invalid>` 成对身份，其余身份、签名或附加提交头只限已逐对象核对的历史拉取请求，不得沿用到新提交。普通提交保留经核验的 UTF-8 具体标题及可选正文，版本保持父版；发版提交使用发布消息并提高版本。既有历史消息原样验证和保留，不因采用普通提交流程而更名或重写历史；
- `README.md`、`assets/interface.json`、`pyproject.toml` 的版本、仓库和许可证元数据正确；
- 普通源码提交运行与实际变化相关的现有测试和检查；版本发布使用已冻结解释器在公开快照内执行测试并返回 0：

```powershell
Push-Location -LiteralPath $PublicSnapshotDirectory
try {
  & $Python -m pytest -q -p no:cacheprovider
  if ($LASTEXITCODE -ne 0) { throw "Public snapshot pytest failed: $LASTEXITCODE" }
}
finally {
  Pop-Location
}
```

记录生成的公开提交 SHA，并追加到本次明确提交清单。版本发布的后续候选必须从最终发版公开提交构建，不能再从开发提交或可变工作树构建。

塔运行时和主表就绪后，从同一公开快照执行 `& $Python -B -m pytest -q -p no:cacheprovider tools/idol_road/tests/test_stages.py`，确认五项实际运行。舞台回归默认按逻辑处理器数量的一半并行，最少一个进程，最多六个。每例的种子、搜索线程和时限、跳过与复演检查保持不变。排查资源争用时可临时设置 `GKH_STAGE_TEST_PROCESSES=1` 串行复查，排查后移除变量。此设置仅控制离线测试。

## 8. CANDIDATE_VERIFIED：从公开提交构建候选

### 带偶像之路编成窗口的构建

含 `road_profile`、`road_deck` 的版本必须同时提供同一提交的编成界面、塔运行时和项目确认随包提供的编成缩略图。没有编成页的历史版本如 v1.0.5 沿用旧 Core，在下面的候选命令中省略两项 `--idol-road-` 参数和 `"@$GalleryArguments"`。不得移除界面字段、启用个人图库或用历史 Core 来跳过校验。

1. 在 Windows 上从本批公开提交的干净导出目录执行下列构建。固定工具链、行尾和补丁字节，使用与构建器相同的 Git 导出设置。`$MfaCoreBundle` 仅应有 `MFAAvalonia.Core.dll` 和 `build.json`。`$MfaWork` 为空，`$NugetFeed` 仅含已核验的离线依赖。将 `$env:DOTNET_ROOT` 指向同一固定 SDK 目录，将 `$env:GKH_AVALONIA_HEADLESS` 指向通过 `formation_probe.py` 摘要验证的 Avalonia.Headless 11.3.12 程序集。后者只在验图时加载，禁止打入成品。
2. `$EngineRepo` 提供锁定的本地引擎源码。`$TowerInput` 单独准备，含两份程序、两份许可证、引擎 `build.json`、`tower-master.gkmp` 和已核验的 `rust_gnrpa/df0d2ae9d50f2898c8ef196311a0a6a3b349ae19` 紧凑运行时。`pack_master.py` 在提供同版紧凑主表和依赖的隔离目录运行。两个程序需完成路径隐私检查、来源与离线回归核对。将通过核对的引擎 SHA-256 独立记为 `$VerifiedEngineHash`，不可临时读取待验程序给自己放行。

```powershell
& $Python tools/idol_road/build_ui.py $MfaArchive $Dotnet $MfaWork $MfaCoreBundle --source $NugetFeed
& $Python tools/idol_road/build.py $EngineRepo --output $TowerInput --portable
& $Python tools/idol_road/build_engine.py $EngineRepo $TowerInput --offline --portable
& $Python tools/idol_road/pack_master.py (Join-Path $TowerInput 'idol-road-engine.exe') (Join-Path $TowerInput 'tower-master.gkmp')
```

3. `$GalleryArguments` 指向本批参数文件。按 `skill_card_classification.json` 中来源顺序，每组两行，首行为 `--formation-art-dataset`，下一行是冻结数据集根目录，不加引号。构建器从公开提交运行 `tools/card-embedding/build_formation_card_art.py`，基于成品主表与分类生成缩略图。禁止提供个人图库或开发缓存代替。`GKH-formation-thumbnails-72-v1` 已按现有图库随包范围确认。先核对全部输入，再按实际供图来源、生成图片和别名摘要、`ASSET_PROVENANCE.md` 出处核对成品，匹配后复制到 `data/idol_road/card-art/`。新增零供图批次仍须匹配分类表，不改变已确认的图库。其余来源按原规则逐项审查。不得改写训练清单来改变用途标记。
4. 候选构建和正式成品检查都会使用包内 Python 桥、冷启动主表、实际 Core 和空用户目录离线核对全部角色及卡片，并比较窗口内实际渲染像素。复查干净目录时可单独运行下面的诊断命令。`$FreshEvidence` 是候选目录外尚不存在的 PNG。诊断结果不能代替发行准入或作为更新清单。

诊断输出的 `source_usage` 表示原始训练输入的用途，`gallery_release.approved` 表示当前成品缩略图与随包记录是否匹配。旧训练集的 `LOCAL_VALIDATION_ONLY` 与确认过的缩略图可同时成立。

```powershell
& $Python tools/deployment/formation_art.py $CleanCandidate "@$GalleryArguments" --frame $FreshEvidence
```

### 候选构建输入与命令

冻结构建输入前，先在本机现用版本完成依赖和 RIS 竞技场组件检查／更新，并确认启动日志无依赖安装或资源同步失败。本机经常使用发布包，必须以 `current` 实际指向目录的构建清单和当前包元数据为参照，不能从目录名推断版本。此步骤只检查程序启动与资源，不运行游戏任务。

`$InstalledReference` 指向这份已更新的本地安装；发行输入仍从已核验来源单独准备，不复制其中的用户配置、日志和缓存。依赖使用干净的 `$PythonSitePackages` 输入，逐包版本应与参照一致；若需要升级，先更新并验证本地参照，再冻结发行输入。RIS 使用最新成功 production deployment 的不可变提交，按 `tools/promote_ris_engine_bundle.py` 重新生成 READY 交接；不得直接复用旧 engine-ready，也不得直接打包运行缓存。构建器联网核对当前 production 提交，要求本地活动组件和待打包引擎均一致；查询失败或任一不一致即停止。期数名称及“正式／预览”从这份新目录生成，不按历史公告硬编码。构建清单中的 `release_reference` 保存版本核对结果，不保存本机路径。

只有用户明确要求本批沿用上一版已经配套验证的不可变 RIS 输入时，才可在 API 传入 `production_commit`，或在下列命令追加 `--production-commit $ProductionCommit`；变量必须绑定为该已验证输入的完整小写 40 位 SHA。此显式模式允许复用与该 SHA 完全一致的 READY 和本地隔离参照，构建器仍在线核对同一官方仓库该提交的 production 部署与历史成功状态（各最多 100 条）；之后变为 inactive 的旧部署仍须保留真实 success 记录。输入与参照不配对、API 无法确认、响应格式错误或没有成功记录时停止。不能与关闭 Python 运行验证或上游试用通道合用，依赖、字节来源及候选实际运行验证保持；`release_reference` 明确记录固定选择和部署／成功状态证据，不宣称它是当前最新生产版本。不传该参数时仍执行上述最新成功生产门，也不改变客户端正常更新行为。

发布前还须用现装版本的隔离副本验证更新：保留它正常运行产生的期数和依赖变化，检查更新方案、真实下载进度、应用与重启后的版本。不得只用干净上一版候选验证增量；不得把真实安装作为差分资产基底。

已完成双构建、来源核对和扫描的 MFA Core READY，在固定源码、补丁、SDK 与依赖输入均未变化时直接复用，保留原证据；项目版本或打包目录变化不要求重建 Core。最终发布包仍须从本批最终公开提交组装并核对。

本批单独升级框架时，先将已核验的官方 ZIP、散列与版本绑定为 `$FrameworkArchive`、`$FrameworkSha256`、`$FrameworkVersion`，在下列构建命令追加 `--framework-archive $FrameworkArchive --framework-sha256 $FrameworkSha256 --framework-version $FrameworkVersion`。`requirements.txt`、Python 依赖输入与宿主实际加载的框架版本必须一致；MFA 应用与 Core 仍使用各自固定输入。

```powershell
& $Python (Join-Path $ReleaseWorktree 'tools\deployment\build_derived_package.py') `
  --source-root $PublicSnapshotDirectory `
  --source-revision $PublicSha `
  --upstream-archive $UpstreamArchive `
  --upstream-sha256 $UpstreamSha256 `
  --upstream-tag $UpstreamTag `
  --engine-bundle $EngineBundle `
  --mfa-core-bundle $MfaCoreBundle `
  --idol-road-runtime $TowerInput `
  --idol-road-engine-sha256 $VerifiedEngineHash `
  "@$GalleryArguments" `
  --python-site-packages $PythonSitePackages `
  --installed-reference $InstalledReference `
  --output $CandidateDirectory `
  --update-repository $Repository `
  --derived-version $Version `
  --previous-channel-version $PreviousVersion `
  --release-channel $ReleaseChannel
```

必须复核：

- `GAKUMAS_HELPER_BUILD.json`、`interface.json` 和关键文件散列；
- 候选 `update_contract.release_channel` 必须等于 `$ReleaseChannel`，且与后续发布 manifest 的 `release.channel` 一致；资产构建器按 `arena_preview → beta`、`arena_release → stable` 校验，两向错配均拒绝打包，不能只改外层资格或远端标志；
- 上游标签/ZIP、公开源码 SHA、引擎、Python 包和更新契约；
- MFA Core bundle 仅含 `manifest.json` 与 `MFAAvalonia.Core.dll`，固定来源、补丁、稳定 Sentry／编译器路径映射、构建输入、DLL 和 `THIRD_PARTY_NOTICES/MFAAvalonia-LICENSE` 均与候选清单及实算散列一致；
- 候选 `interface.json` 不含 `mirrorchyan_rid` 或 `mirrorchyan_multiplatform`；pip 依赖更新及 RIS engine/data 独立组件更新契约保持不变；
- 构建器的内嵌 Python 冒烟使用隔离工作目录，且候选完整文件树在运行前后无新增、删除或内容变化；
- 内嵌 Python 与生产模块可导入；
- 单独升级框架时，构建清单记录官方 ZIP 来源与实际覆盖文件；宿主与 Python 共有的框架库逐字节一致，并以实际加载结果核验版本。客户端与 Python Agent 的真实通信必须通过，不以包版本声明或单端构造成功代替。此验证无需创建游戏控制器或执行游戏任务；
- 正式候选不得直接用于图形界面启动冒烟；本阶段如需验证窗口行为，只能启动候选的可丢弃完整副本，完成后再次确认原候选文件树散列未变化；
- 候选目录 Defender 扫描无目标检测；
- 冒烟只验证启动/退出，不执行游戏任务或发送游戏输入；
- 不安装候选，不切换活动版本。

### 离线核对组件清单 (component inventory)

在受信任的发布工具和对应的本地 Python 环境中，对准备好的程序目录或正式包的解压副本运行以下命令。目录应直接包含 `resource/`、`data/`、`agent/` 和 `assets/arena-winrate/`。检查会读取成品的 P 道具正文模块，只用于可信的本地构建。成功时向标准输出写出完整 JSON，失败时返回非零退出码。命令不修改候选，不安装或生成包。

```powershell
& $Python -B -X utf8 (Join-Path $ReleaseWorktree 'tools\deployment\validate_component_inventory.py') `
  --candidate $CandidateDirectory `
  --source-assets $ApprovedAssets `
  --gallery-baseline $PreviousGalleryRoot
if ($LASTEXITCODE -ne 0) { throw '组件清单核对失败' }
```

- `--source-assets` 默认取工具所在仓库的 `assets/`。使用导出树时，指向本批已核准、与成品逐字节对应的源资产目录。它须独立于候选，包含分类、正文、手牌遮挡图库、继承清单及竞技场的 `preserved_base/` 历史文件。紧凑包不携带该历史目录。导出引起的换行变化也可能导致摘要不符，应选回对应批次的输入。
- 当构建记录有 `retained_classification_sha256` 时，基线 (baseline) 是**本次占位启用前**的图库根目录，直接含 `data/skill_card_classification.json` 和 `resource/base/model/`。可用匹配的旧版程序目录或原始图库。省略 `--gallery-baseline` 时，只查本地 Git 首父历史最近两次分类变更，按声明的摘要选择。导出树、浅克隆或前版缺共享表而无法精确还原时须显式提供匹配输入。只在末尾追加占位的版次省略此参数。
- 已有相同批次的核准清单时，加 `--expected-inventory $VerifiedInventory` 比对全部字段，包括六个组件、启用行数、临时缺图和正文缺项。预览、封包、安装留样各自从实物重算。正式构建入口 `build_release_asset.py` 也接受上述两个源目录参数，共用同一套组件检查。该检查只覆盖组件，其他发布验收仍按下文执行。

手牌与竞技场须使用相同格式版本 (schema version)。版本 3 通过同一强化标记表还原两套原始图库，核对原始摘要、启用前缀、非替换行、七种遮挡配置和标记图库的继承证据。标记图库保持版本 2。版本 2 内嵌标记仍按相应历史契约或保留占位证据检查。缺少父代资料、两库混用版本、占位被启用、目录或来源不符时不得跳过检查。报告中的 `PASS_COMPACT_…` 或 `PASS_INLINE_…` 根据实物计算，版本号和业务编号不作为豁免条件。

## 9. ASSETS_VERIFIED：生成不可变发布资产

编成页成品在生成完整包前再次核对显示、来源和受管清单。封包后重新读取 ZIP 成员及绑定，增量包从上一版受管清单重建完整目标清单，覆盖新增、替换、删除和别名变化。旧源包可没有编成页。分别演练全量和增量，核对 `.local/card-art`、`.local/card-art.txt`、编成存档与用户配置保持，个人图优先、缺失时使用包内图。确认损坏、缺图、错误别名均拒绝，更新失败能回退。不得把个人目录加入更新库存。

```powershell
# 存在前一正式版时，将 PreviousCandidate 设为其已核验的解压目录。首次发布设为 $null。
$PreviousArgs = @()
if ($PreviousCandidate) { $PreviousArgs = @('--previous-candidate', $PreviousCandidate) }
& $Python (Join-Path $ReleaseWorktree 'tools\deployment\build_release_asset.py') `
  --candidate $CandidateDirectory `
  --output-dir $ReleaseDirectory `
  --release-version $Version `
  --release-repository $Repository `
  --qualification $Qualification @PreviousArgs
```

每次发布保留以下三个完整包资产；启用文件增量且存在兼容的前一正式版本时，另生成一个相邻增量资产：

1. `MaaGakumasu-win-x86_64-<VERSION>.zip`
2. `GakumasHelper-release-<VERSION>.json`
3. `GakumasHelper-checksums-<VERSION>.txt`
4. 可选 `GakumasHelper-delta-<PREVIOUS>-to-<VERSION>.gkhdelta`

制作相邻增量时额外传入 `--previous-candidate <前一正式版本完整包的已核验解压目录>`，其版本必须等于本批 `previous_channel_version`，不可使用改过的本机安装目录。运行库、框架或布局不兼容时自动完整更新；维护者也可传 `--require-full` 明确取消该相邻增量。首次支持新更新器时前版没有文件库存，必须只提供完整包交付新更新器。每次只制作上一正式版本至本版的差分，旧 Release 和链上资产持续保留，不能为补链重写旧发布。

默认复用上一正式版中未改变的压缩内容，无需额外开关。以 `--previous-candidate` 指向的目录为基准，在其上一级读取 `verified-publication.json` 或 `publication/verified-publication.json`，使用配套的 `assets`。仓库、版本、源码引用、更新清单和重用附件必须与已验证的发布记录一致。记录缺失时仍可从普通解压目录按原方式生成。记录有歧义、内容不符或配套文件损坏时停止，核实来源后重建。

仅在 CPython 3.12 和兼容的 ZIP64 布局下复用逐文件核对过的压缩流，重新生成目录和文件头。变更项或不兼容的成员重新压缩。修复分组仅在成员名单和内容均一致时复用。最终仍重新打开完整包比对成品、验证编成显示，并由增量包重建目标清单。`--require-full` 关闭复用和增量生成。此优化不改变客户端更新格式。

相邻更新沿用文件清单协议。旧版 `runtime_refresh=true` 会传输整套可变依赖。精简版保留兼容字段 `compatibility.runtime_refresh=1`，在目标状态中将 `runtime_refresh` 设为 `false`，增量只携带新增和改变的程序文件。旧客户端执行严格基底核验，已改动的 Python 依赖或期数可能需要取完整包。完整修复使用下载包的更新进程，清理过期依赖和空发行记录。首次启动也会检查过渡版本留下的空记录，仅移除清单外、无文件且无链接的 `.dist-info` 目录树。

当相邻两版均支持精简模式时，构建工具同时输出 `GakumasHelper-repair-<VERSION>-<GROUP>.gkhrepair`。这些可选补件与清单、校验文件同时发布。更新器逐个核对未变的依赖，按需请求含缺件的组，只写入缺少或不匹配的文件。若补件不完整、校验不符或超过下载预算，则取完整包。多步更新逐步核验目标，后续步骤直接复用上一步已验证的状态。首次从旧版迁移时无需发布旧客户端无法读取的补件。

精简图库构建使用上一版已核验的完整素材和相同版本的包内 Python。`tools/deployment/compact_runtime.py <SOURCE> <OUTPUT>` 只生成替代输入，组装时从原库存中排除 `replaced_files` 返回的路径，并将输出按原相对路径合入。从固定版 Hiro `df0d2ae9` 的干净源码应用 `tools/deployment/hiro/portable-stock.patch` 和 `tools/deployment/hiro/card-readers.patch`，分别接入库存和技能卡读取。连同同版原生引擎、主表、日程及索引重新生成运行清单、发布库存和对应源码。不得仅删除原图。本版由 `HIRO_NATIVE_MASTER` 指定原生主表文件 `master-0ba551c6c3f80abbc17ff046393c5a7461cf4167-c7a32ed6.json`，其中含 `ProduceCardPool`。需要用本版导出器和七补丁引擎配套构建，旧版同主表无后缀的缓存不适用。每次换图库时逐项复核两路支援、道具模板与掩码、偶像卡描述和饮料映射。主库首次使用时按固定表顺序在 `.local/runtime-data/hiro-master` 还原，使用原指针校验数据库后复用。

`file_update` 清单说明完整目标库存与可选相邻差分；客户端根据来源和目标主/次版本、整条相邻链兼容性、实际本地基底及总下载体积选择路径，最多32步且至少节省20%。当前正式单目录安装支持增量；其它渠道/布局继续原完整更新。首版复用 `changes.json` 文件增删改和 MFA 的事务，不使用二进制差分、断点续传或跨次下载缓存。

必须验证：

- ZIP 路径安全、无重复项、无链接、CRC 和逐成员 SHA-256 正确；
- 候选目录与 ZIP 成员清单、大小和内容完全一致；
- Release manifest 通过严格 schema，且源码 SHA、版本和组件关系正确；
- 完整序列化 manifest 和最终资产通过隐私/内部标识门；
- checksums 只引用本次完整 ZIP、manifest 和可选相邻增量，散列与本地文件一致；
- 有增量时校验其全部成员、增删改清单、基底/目标库存，并用历史客户端真实选包算法证明完整 ZIP 始终优先；随机调整资产顺序仍须通过；
- 最终 ZIP Defender 扫描无目标检测；
- 将最终 ZIP 解压到新的可丢弃目录，先运行版本内 `deployment\Start-MaaGakumasu-Admin.cmd --check`，再经对应授权用同一版本入口执行无游戏输入的启动／退出冒烟并核对窗口标题；不得运行或修改正式候选；
- Release Notes 根据实际 `update_contract` 描述版本优先级、MFA 内置更新入口、RIS engine/data 窄例外和人工首次安装边界。

### 9.1 独立生成并冻结 GitHub 详细更新记录

维护者固定使用 **git-cliff 2.14.1**，不使用上游 `.github/cliff.toml`（其中仍有上游仓库和渠道信息），不启用上游自动打包流水线。该工具仅用于发布维护，不进入安装包或运行时依赖。

官方来源：https://github.com/orhun/git-cliff/releases/tag/v2.14.1 。Windows x64 输入为 `git-cliff-2.14.1-x86_64-pc-windows-msvc.zip`，SHA-256 `791aa263079aa7894e24d4e2f8e978aa6214e9dd9dbf04f79ae5f3565758f1a1`，许可证 MIT / Apache-2.0。工具缓存放在批准的本地构建目录，首次取得后核对摘要并执行 Defender 扫描；保留包内许可证。缺少固定版本时停止，不在生成步骤隐式下载，也不回退成人工摘要。

在最终公开源码与 manifest 已冻结后生成；`$PreviousVersion` 是本渠道上一次已发布版本，必须先通过只读远端检查，并把其标签取到公开快照。不得用远端当前 main 或工作树 HEAD^ 代替上版边界；本地上版标签必须与远端对应标签一致。`$PublicSha` 必须匹配 manifest 的来源，生成器还会检查干净完整的公开历史、第一父链及既有目标标签。

```powershell
$ReleaseNotesDirectory = Join-Path $BatchDirectory 'release-notes'
$NotesArguments = @(
  '-B', '-X', 'utf8', 'tools/deployment/generate_release_notes.py',
  '--source', $PublicSnapshotDirectory, '--previous-tag', $PreviousVersion,
  '--version', $Version, '--revision', $PublicSha,
  '--manifest', $ReleaseManifest, '--git-cliff', $GitCliffExecutable,
  '--output', $ReleaseNotesDirectory)
& $Python @NotesArguments
if ($LASTEXITCODE -ne 0) { throw 'Release notes generation failed' }
$ReleaseNotes = Join-Path $ReleaseNotesDirectory 'notes.md'
```

`notes.md` 是唯一上传正文；`notes.json` 记录准确提交范围、贡献者与已有说明冻结所需的摘要，只留在原发布批次目录，不作为附件上传。范围内每项提交必须出现且有独立链接，未知类型归“其他变化”，不丢弃普通提交、维护或文档提交。命令完全离线，忽略会过滤提交的 git-cliff 环境覆盖，并禁止配置执行外部命令；私有开发历史不得作为输入。

贡献者取公开提交作者并去重，不显示邮箱、不凭作者姓名伪造 `@账号`。新公开提交使用已确认的Kirinigh个人署名；旧公开提交使用统一发行作者时，该名称只代表公开记录，不代表还原了真实个人贡献者；不得自动标为“首次贡献”。需要个人署名时先取得明确、可公开的归属证据。历史归一化作者不因公告生成而重写。

上传草稿前必须运行同一参数加 `--verify`，它重新从同一范围生成并逐字节比较；提交遗漏、配置变化、manifest变化或正文手工修改均停止。只校验旧说明的哈希不足以代替这一步。旧批次脚本仅作历史证据；新批次不得沿用从 RELEASE_NOTES.md 截取正文、或强制启动公告与发布正文相等的旧逻辑。生成失败保留旧目录，使用新的批次子目录，不覆盖旧输出。

在 `ASSETS_VERIFIED` 完成前，还必须冻结本次 Release 标题和说明文件。它们不是下载资产，但属于公开发布输入：

- 标题、说明中的版本、公开源码 SHA、包 SHA-256 和安装/更新语义与最终产物一致；
- 标题和说明通过与公开快照相同的本机路径、个人信息、凭据和内部任务标识扫描；
- 说明文件保存为 UTF-8，记录其 SHA-256；标题文本和说明文件路径绑定为 `$ReleaseTitle`、`$ReleaseNotes`；
- 后续任何标题、说明或说明文件字节变化都会使 `ASSETS_VERIFIED` 失效。

本次资产中的任一字节变化都会使 `ASSETS_VERIFIED` 失效。

## 10. REMOTE_PREFLIGHT_PASSED：远端写入前检查

普通源码推送与版本发布都必须实时确认：

- 当前默认分支仍为 `main`；
- 远端 `main` 精确 SHA 与本批次记录的预期值一致；
- GitHub 登录身份和仓库权限正确；
- 本地公开快照工作树干净，`HEAD` 等于 `<PUBLIC_SHA>`；
- 预期远端 `main` 是本地 `HEAD` 的祖先，`git merge-base --is-ancestor` 返回 0；
- `$ExpectedRemoteMainSha..HEAD` 的新增链为线性，`git rev-list --count` 的结果等于本次明确提交清单的条数，使用 `git rev-list --reverse` 按父子顺序列出的每个 SHA 和提交内容也与清单一致；该链可以包含多笔普通提交，以及版本发布批次末尾的发版提交；不得把 `HEAD^ == 远端 main` 当成通用条件。

版本发布还必须确认：

- 目标 tag 不存在；
- 同版本 Release（包括 draft）不存在；
- 未认证 `/releases` 与认证维护者视角均已枚举；按安装态 MFA 的 Stable／Beta／Alpha 过滤与 SemVer 规则计算候选，并模拟加入本次 Release 后的结果。正式版支持的 Stable 必须选中新版本；旧组合 prerelease 仍占优的 Beta／Alpha 在说明中明确不受支持。纯手动迁移 prerelease 则必须证明默认 Stable 会过滤全部 prerelease；GitHub Latest 标志不代替 MFA 通道排序核验；
- 全部本地资产（三个或四个）的最终大小和 SHA-256 已记录。
- `$ReleaseTitle` 和 `$ReleaseNotes` 仍等于已冻结值，说明文件 SHA-256 未变化；git-cliff `--verify` 通过，上版标签仍匹配远端，上传正文必须是生成的 `notes.md`。

“查询失败”不等于“不存在”。认证、网络、限流或 API 错误必须单独处理，不能据此继续发布。

## 11. REFS_ALIGNED：原子同步 `main` 与 tag

版本发布的公开快照已经通过远端祖先关系与本次提交清单核对，末尾发版提交对应本次制品；中间可以包含尚未推送的普通提交。只允许普通快进，并把 `main` 与新 tag 放进同一个原子 push：

```powershell
git -C $PublicSnapshotDirectory push --dry-run --atomic `
  $Repository `
  HEAD:refs/heads/main `
  "HEAD:refs/tags/$Version"

git -C $PublicSnapshotDirectory push --atomic `
  $Repository `
  HEAD:refs/heads/main `
  "HEAD:refs/tags/$Version"
```

要求：

- dry-run 必须先通过；正式 push 前再次读取远端 `main` 和目标 tag；
- 禁止任何 `--force*`、`+` refspec、`--mirror` 或隐式 tag push；远端漂移时让普通 non-fast-forward 检查直接拒绝；
- 不拆成两个独立 push；
- 若远端不支持 `--atomic`，命令必须失败，不得自动降级为部分写入；
- push 返回非零或连接中断后，先重新查询远端引用，再决定是否重试；不得根据“看起来已上传”猜测结果；
- 成功后立即确认远端 `main` 与新 tag 都等于 `<PUBLIC_SHA>`。
- 新版本原子 push 首次成功即为本流程的版本消费点；此后即使 draft 或资产阶段失败，同一版本也不得重新发版。日常源码更新可以继续使用父版本号，不能借此覆盖该版本的 tag 或资产。

旧版本 tag 和 Release 不移动、不删除。线性规则启用后创建的新 tag 必须指向 `main` 上对应的公开提交；迁移前已存在且不在 `main` 祖先链上的不可变 tag/Release 作为历史例外保留，不得为对齐新规则而重写。

## 12. DRAFT_VERIFIED：草稿上传和远端资产核对

引用对齐后创建草稿 Release：

```powershell
& $Python @NotesArguments --verify
if ($LASTEXITCODE -ne 0) { throw 'Release notes verification failed' }

$DraftArguments = @('release', 'create', $Version,
  '--repo', 'Kirinigh/Gakumas_Helper', '--verify-tag',
  '--title', $ReleaseTitle, '--notes-file', $ReleaseNotes, '--draft')
if ($Qualification -eq 'arena_preview') { $DraftArguments += '--prerelease' }
gh @DraftArguments

$ReleaseAssets = @($PackageZip, $ReleaseManifest, $Checksums)
$ManifestValue = Get-Content -LiteralPath $ReleaseManifest -Raw | ConvertFrom-Json
if ($ManifestValue.file_update.delta) {
  $ReleaseAssets += Join-Path (Split-Path $ReleaseManifest) $ManifestValue.file_update.delta.asset
}
gh release upload $Version @ReleaseAssets --repo 'Kirinigh/Gakumas_Helper'
```

上传完成后查询 Release API/CLI 并逐项比较：

- 草稿与最终公开页面的 `body` 均与冻结 `notes.md` 逐字节一致，贡献者、全部提交链接和比较链接完整；启动公告不参与这一正文相等检查。

- `isDraft=true`；`isPrerelease` 在预览版为 `true`，正式版为 `false`；
- tag 名称和目标 SHA 正确；
- 资产集合精确等于本批清单：三个完整包资产，加清单中声明的可选相邻增量；
- 文件名、大小、`uploaded` 状态和 GitHub digest 与本地一致；
- 远端标题和说明与冻结文本一致，且本地说明文件 SHA-256 未变化；
- Release Notes 中的版本、源码 SHA 和资产 SHA-256 与最终文件一致；
- 远端 `main == tag == PUBLIC_SHA` 仍成立。

任何一项不一致时保持 draft，不得公开。

## 13. PUBLISHED：发布和公开复核

```powershell
if ($Qualification -eq 'arena_release') {
  gh release edit $Version --repo 'Kirinigh/Gakumas_Helper' `
    --draft=false --prerelease=false --latest=true
} else {
  gh release edit $Version --repo 'Kirinigh/Gakumas_Helper' `
    --draft=false --prerelease=true --latest=false
}
```

发布后同时用认证查询和未认证公开 API 复核：

- Release 为非 draft，且 `published_at` 非空；prerelease 标志与资格一致；正式版还须查询 `/releases/latest` 并确认其 tag 为本次版本；
- 远端 `main`、tag、Release tag 目标和两个 manifest 的源码 SHA 一致；
- GitHub 首页 `README.md` 显示独立 GKH 版本结构与通用 `vXXX` 资产示例，不冻结本次精确版本；
- `main` 和 tag 下的 `pyproject.toml`、`assets/interface.json` 均为本次版本，README 保持通用占位符；
- 本次全部资产仍为 `uploaded`，大小和 digest 不变；
- 旧 tag 和旧 Release 仍可用于公开版本回滚；本机旧安装目录的保留与核对属于独立安装批次，不作为本次公开发布完成门。

只有这些检查全部通过后才能宣布发布完成。之后普通源码提交可以让 `main` 前进；复查旧 Release 时以该版本不可变 tag、发布源码 SHA 和资产来源为准，不要求移动中的 `main` 永远停在旧发布提交。

## 14. 失败与回滚边界

| 失败位置 | 必须采取的动作 |
| --- | --- |
| 源码、快照、候选或资产验证失败 | 仅当全部输出仍停留在当前 build/run ID 的本地隔离目录时，目标 SemVer 不消耗；不得覆盖该输出、写远端、复制到分发位置或切换安装，修复后以新 run ID 重建 |
| 远端预检发现 SHA 漂移、tag/Release 已存在 | 停止并重新审计，不覆盖现有状态 |
| 原子 push 失败或连接中断 | 查询远端两个引用；在状态明确前不得重试或进入 Release |
| 引用已对齐但创建/上传草稿失败 | 不公开；保留现场并选择继续草稿或经单独授权回退引用，不自动删除/强推 |
| 草稿资产大小或 digest 不匹配 | 保持 draft；重新构建并重新验证，不用发布说明掩盖差异 |
| 发布后发现问题 | 不移动已发布 tag，不覆盖或替换同名资产，不复用版本号；发布新的修正版 |

任何删除 draft、删除未发布 tag、回退远端 `main` 或切换本机安装都属于新的修改动作，必须重新核对精确目标和授权。

### 本机同版本源码维护

用户明确要求应用源码补丁且保持当前版本号时，先从冻结源码和已验证依赖生成完整候选，再使用现有安装器的显式维护选项：

```powershell
& $Installer -CandidatePath $VerifiedCandidate -SameVersionSourceUpdate
```

该选项要求当前清单、界面配置、根版本记录与候选版本一致，候选必须有不同的完整源码提交号。安装目录使用`版本--源码提交号前12位`，沿用原暂存、配置迁移、关键文件核对、Defender扫描、最后切换`current`及回退流程；不覆盖旧版本目录，默认安装行为不变。维护方式和源码身份写入既有`DEPLOYMENT.md`及安装结果，不另建版本台账。

安装后核对候选全部文件、保留的用户配置和本地记录、原版本目录及固定启动入口。这是本机维护，不重新发布同版本tag或替换下载资产；后续正式发版仍使用新版本号和完整发布流程。

## 15. 当前已知自动化缺口

执行下一批次前必须逐项检查；未关闭时不得依赖默认值：

1. `tools/deployment/public/ASSET_PROVENANCE.md` 当前固定记录一个上游版本、提交和 ZIP 散列；升级上游时必须同步并复核。
2. `tools/deployment/public/STARTUP_ANNOUNCEMENT.md` 保存使用者需要的安装/更新语义；每次根据实际 `update_contract` 更新。GitHub 详细记录链接该版公告和手册，不复用公告作为记录模板。
3. `arena_release` 表示正式发布通道，不表示竞技场稳定性满分。每批必须复核生成 manifest 的 `known_gates` 与实际未完成验证，不能沿用已过时的开放或完成结论。
4. 当前没有统一的 GitHub 发布编排器；`main`、tag、draft、资产核对和最终发布仍须按本文逐项人工执行。
5. 后续较高 SemVer Release 仍应完成一次 MFA 内置完整包更新冒烟；这只验证资产命名和原生入口接线，不新增项目下载器、客户端候选目录、逐组件散列、Defender 或独立回滚矩阵。RIS engine/data 依赖通道按其独立组件契约验证，不改变客户端 Release 契约。
6. 既有公开仓库的旧组合 prerelease 可能仍高于独立 GKH 版本。MFA 会分页枚举 Release 并按通道筛选后取 SemVer 最大值；Stable 可通过非 prerelease 正式版独立承接，Beta／Alpha 在旧候选仍占优时不受支持。不得将 Stable 已通过的排序结论扩大到全部通道。

这些缺口必须在开发源码或模板中解决并重新生成产物；不得直接手工修改已经验证的候选、ZIP 或 manifest。

## 16. 公开历史不变量

- 初次建库必须显式使用 `--initial-public-root`；已有公开 `main` 后禁止再次生成根提交。
- 每次生成只以上一个已验证公开提交为唯一父提交，并增加一个对应真实逻辑变化的脱敏提交；父提交可以是实时核验的远端 `main`，也可以是本次已验证但尚未推送的公开提交。一次发版之前允许多次普通提交，也允许多次或一次快进推送。开发仓库、开发 worktree、浅历史、未核准的合并、replace、graft、alternate、额外 ref 和任意历史隐私门失败都必须拒绝。
- 普通提交保持父版，因此完整公开链可以有多个相同版本的提交；发版提交才要求版本严格递增。显式提交日期不得回退，消息必须描述本次实际变化。既有 `vMAJOR.MINOR.PATCH+gkh.*` 组合版本仅在迁移前作为兼容历史接受；出现首个独立 GKH SemVer 后不得重新出现旧命名空间，也不得版本倒退。各提交记录的上游 Maa 标签仍须作为独立来源字段通过验证。
- 构建器逐提交读取原始 Git blob 验证完整公开链；公开历史不得依赖导出属性隐藏内容。
- 推送只使用普通 fast-forward。远端 SHA 漂移时停止并重新核对已公开状态和未推清单，必要时从新的已验证基线重新生成，不通过 force、临时 merge 或父提交替换补救。
- 生成的新公开快照本身就是下一次普通更新或发版可复用的父仓库；应保留到后续快照通过验证并完成相应远端复核。
- 已发 tag 和 Release 资产保持不变。已批准的初始提交标题更名仅按构建器中固定的旧根对象兼容，全部文件树、作者和日期仍须与原历史一致；既有 tag 和下载包继续指向迁移前的源码，不要求迁移后的 `main` 包含这些旧 tag。该一次性历史兼容不改变后续普通快进规则，也不允许任意根改名。

### 已公开的拉取请求与历史兼容

- 从公开仓库核实拉取请求的实际合并提交、作者、变更树和有序父关系。`public_pr_history.py` 仅承认逐对象核准的图。贡献分支中已有的合并也要完整核对。未知合并、缺失依赖、父顺序或原始对象不符时停止。新增的导出提交仍须只有已验证的直接父提交，推送仍限快进。
- 以第一父链上的实际合入点划分来源。分支交叉时，前面已计入的提交不再次认领。所有公开提交均保留独立链接，发行说明按实际作者合并致谢，每个已接纳的请求保留链接、范围和对应提交。不要把合并操作者当作分支作者。同一请求如有维护者实际补交代码，在 `additional_contributions` 逐人登记相应提交，保留单个请求链接。`source_commits` 仅属于同一项的 `contributor`。复算应使用当批冻结的配置原始字节，核验正文与记录两份输出。
- `public_snapshot_compat.py` 仅列出实查过的历史版本记录和已公开的具名路径。旧版标题、日期和工程版本差异只适用于固定提交。v0.9.2 正文中的两处旧编号仅认该提交原始字节。历史 .NET 开发工具版本的误报按已核父链、文件路径、原始对象和版本文本区分。新文件、改写后的正文和真实网络地址仍按原规则拦截。工具逐树核对路径和隐私，历史功能分支已移除的试装脚本不得重新导出。道具或饮料目录有增删改时，按完整目录复查清单与图片。导出前对照上一公开树和冻结源码，已发表的测试及指南不应缺失或回到合并前的旧内容。遇到缺件先核对源树，不扩大目录授权。

### 独立培育与考试的源码核对

- 用已冻结源码的 `tools/task275/build_tower_choice_runtime.ps1` 核对七份补丁的名称和顺序。公开树同时保留 `tools/task275/live_core_runtime.py`，可在离线目录用 `python -m tools.task275.live_core_runtime --help` 核对命令参数。模型、原生扩展及其运行目录作为独立输入审查。公开源码不从个人目录补取程序、模型或对局资料。
- 隔离构建使用 `-IsolatedOutput` 指定新目录。`tools/deployment/isolated_cargo.py` 从 `-ToolchainRoot` 下面的 `cargo-home` 读取离线输入，只复制索引配置、锁文件涉及的索引项及已核对的包，目标在新目录的 `scratch/cargo-home`。未携带工作站配置、访问凭据或已展开的缓存，编译仍使用 `--offline --locked`。
- 运行依赖布局和主表的测试时，开发树需预置与 `formation_art.HIRO_SOURCE_SHA` 匹配的只读源资料。`agent/production/paths.py` 定义源码和成品的查找位置。源码导出不应含运行目录或本地游戏记录。
- 维护 `tools/deployment/public/ASSET_PROVENANCE.md` 时，逐节对照上版根目录的来源声明。模板改动会重新生成根文件，旧版本保留的来源与授权说明应随模板一同更新。用 `tests/test_public_runtime_sources.py` 检查导出结果，再核对新增文件及其许可范围。
- 导出后对照公开第一父提交逐件复核共用文件和测试。保留已接纳的拉取请求改动，不以路径仍存在作为功能已保留的证据。

## 17. 维护规则

- 本文只在发布契约、脚本接口或失败语义改变时更新。
- 某次发布的版本、SHA、资产大小、扫描结果和进度写入该版本的构建清单、Release manifest 和发布记录，不写入本文。
- 修改本文时必须同时核对三个发布脚本的 `--help`、相关测试、SemVer 规则和 GitHub Release 行为。
- 文档与脚本冲突时停止发布；先修正并验证冲突，不能任选一方继续。

### v1.0.6 发行核对

- 以 v1.0.5 正式附件的更新清单为前序，发布历史同时包含 PR #5 的原始贡献、功能分支适配合并及主线合并。按已核准的 Git 对象和父顺序核对，不移除原始作者。完整提交范围从上一版标签开始。
- 受管成品沿用上一版的精简运行库。核对新引擎与编成界面时按 Windows 导出源码。适配器 Rust、Cargo 输入与界面 C# 文件使用 CRLF，两份 integration 和 tower 补丁保留 LF。编译输入以对应源码附件中的导出件与构建记录为准。
- 首次安装和增量更新都应提供编成缩略图、别名、种子扫描器、对局引擎、两份引擎许可、依赖声明与主表。升级时保留用户配置、编成库和自备资料，验证旧版无图库升级和故障回退。不要把本地策略包、界面测试组件或档案作为生成输入。
- 启用手牌、竞技场和强化标记图库前，将两份精简数组与共用标记表合并，还原原始索引并逐项核对记录的类型、形状与内容。核实已继承的评测、保留段和停用编号。P 道具要用同批正式部署的可达目录与正文配对，逐项复核未覆盖项和停用项相等。
- 对应源码中包含固定引擎的原始构建输入、两层 MFA 补丁及相应说明。共享考试跟踪、HIF11 样例检查只供开发者离线验证。外部千奈组件须使用另行取得的授权输入，禁止收集用户自备文件。

### v1.0.7 发行核对

- 在干净目录分别用上版和本版核心检查升级、失败恢复与完整安装。核对竞技场期数旧下标与手选第 57 期，检查第 58 期三个舞台为 221、222、223，分别是 12、8、12 回合。保留原组件目录与独立更新指针，分别验证离线首装、既有组件和后续正式资料优先。
- 选择器应将预览期与正式期分开。缺少随包资料、标识冲突或同一期混有正式及预览行时，不得据此发布。可在发行源码根目录运行 `python -m pytest tests/test_arena_period_release.py tests/test_arena_season_supplement.py`。
- 依照上版的 Windows 导出方式核对引擎输入、配套源码和卡图。新旧引擎共用当前档案规则，核对搜索中止、已有路线复演与缺少选择记录的拒绝路径。

### v1.0.8 发行核对

- 复核高分挑战正常搜索、续搜和只重放。高分搜索的相邻回合重排最多用一秒，同分不得覆盖原路线。星级优先按原规则检查。用配套主表从头复演替换路线，比较分数和所选目标。
- 对 RIS f55a751b，核对上游源文件未改动、组件清单声明换行修复，派生目录包含连续的 220–223 号舞台。现有预览第 58 期与客户端正式期分开验证，正式三场仍为 12、8、12 回合。构建、独立更新、更新失败回退均须复核。
- 运行 `python -m pytest tests/test_arena_stage_csv.py tests/test_arena_repeated_additions.py tests/test_idol_road_engine.py`。检查同一行重复、不同画面拼接、强化次数冲突与同名的两行追加效果。

### v1.0.9 发行核对

- 竞技场使用成功部署的实际引擎与主表。用上版完整组件、只到第 57 期的独立组件和空缓存分别检查第 58 期。模拟文件缺失、主备通道中断、备用文件不符及重新下载成功。下载失败时检查整套随包组件能否支撑所选正式期，确认原活动组件未被替换，手选第 57 期仍能使用，缺少第 59 期的完整依据时停止。正式期三个舞台为 221、222、223，回合分别为 12、8、12。
- 两份复演程序共用 `gakumas-engine` 0.6.0 源码和已固定的离线 Rust 工具链。对应源码中的 `tower/gakumas-engine-source.zip` 为 Windows 行尾，文件摘要与 `tools/task275/engine_tracker/build.py` 一致。在隔离工作目录按下列步骤构建。两个输出目录必须尚未创建。
  1. 使用 `python tools/task275/engine_tracker/build.py <源码压缩包> <HIF 输出目录>`。
  2. 使用 `python tools/task275/engine_tracker/build.py <源码压缩包> <塔输出目录> --tower tools/idol_road/engine`。当前固定的 Git 导出按 `core.autocrlf=true` 处理补丁，设置只限构建进程。
  3. 使用 `tools/idol_road/build.py` 中的可移植编译选项，移除调试符号并映射源码和 Cargo 缓存路径。复核两份可执行文件使用的依赖和许可证。调用相同构建脚本中的 `pack_hif_master`，传入 `agent.idol_road_search.stage.catalog().master`、已验的塔引擎及目标文件名。
  4. 在冻结受管文件清单前，只将 `tracker-hif.exe`、`tracker-tower.exe` 和 `hif.gkmp` 放入 `data/exam_tracker/`。塔读取原有 `data/idol_road/tower-master.gkmp`。确认这三个文件都在关键文件清单、完整包和增量包中。验收使用独立副本，先测默认关闭，再检查启用诊断后可启动这两个本地程序。
- 使用 `GKH_EXAM_TRACKER=shadow` 记录普通爬塔和 HIF 的后台复演。它只消费已确认的操作，输出诊断保存在本机，缺少证据时保留未确认状态。核对千奈规则 77 需要另备相应的本地资源。日常使用可保持默认关闭。
- 分别验证默认演出设置和主动跳过，覆盖简体、繁体资源以及已有任务预设。不得在测试中改写日用配置。
- 分别加载 959 项技能分类中的 943 个有效编号和 16 个预留编号，确认 950 与 951 在基础、竞技场、徽标和七组 HIF 视图中均已启用。校验共享强化标记还原后与来源图库逐字节一致，旧卡行按身份对应。生成编成缩略图时在上一版清单末尾添加本次分类所绑定的数据集，塔主表所需的 2,174 个名称和别名不变。
- 复核 P 道具正文从 v15 到 v16 的独立升级。验证更新失败时保留原引擎文件，手选历史期数和随包正式第 58 期分别使用配套规则。舞台 220 的末尾可选字段允许缺省，额外列或缺少必填数据必须拒绝。
- 在高分挑战中核对三种主搜方式，验证「仅重放」隐藏选项且不清空已有选择。使用匹配的塔补丁重建求解器和后台复演程序，验证既有路线及新步骤分别按卡位和实例复演一致。保留旧版编成数据库和今日档案结构。
