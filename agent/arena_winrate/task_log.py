"""A transient presentation of the existing arena task and result events.

No game state, recovery budgets, or records are owned here. Detailed records keep
their original severity in the file sink; only concise messages reach the GUI.
"""

from __future__ import annotations

import time
from uuid import uuid4
from typing import TYPE_CHECKING
from functools import wraps
from threading import RLock
from dataclasses import field, dataclass

from .decision import QUICK_THIRD_OPPONENT_RULE, HIGHEST_WIN_RATE_FALLBACK_RULE
from .badge_glyph_pool import badge_glyph_task_pools

if TYPE_CHECKING:
    from .upstream_component import ArenaComponentResolution


def diagnostic_logger(logger):
    bind = getattr(logger, "bind", None)
    return bind(ui_visible=False) if callable(bind) else logger


@dataclass
class RunDisplay:
    task_id: int
    run_id: str = field(default_factory=lambda: uuid4().hex)
    started_at: float = field(default_factory=time.monotonic)
    enabled: bool = False
    background_shown: bool = False
    season_shown: bool = False
    gka_timed_out: bool = False
    daily_formal_component: ArenaComponentResolution | None = None
    gallery_fallback_kinds: set[str] = field(default_factory=set)
    reserved_starts: set[str] = field(default_factory=set)
    starts: set[str] = field(default_factory=set)
    battle_numbers: dict[str, int] = field(default_factory=dict)
    results: dict[str, str] = field(default_factory=dict)
    returned: set[str] = field(default_factory=set)
    failure: str | None = None
    terminal: str | None = None


class ArenaTaskLog:
    def __init__(self):
        # Maa task IDs are process-wide IDs, shared by the event and action.
        # AgentServer's tasker handles are temporary RemoteTasker proxies: the
        # event proxy and each action context have different pointer addresses.
        self._runs: dict[int, RunDisplay] = {}
        self._lock = RLock()

    def start(self, task_id):
        with self._lock:
            if task_id not in self._runs:
                self._runs[task_id] = RunDisplay(task_id)

    def current(self, context):
        with self._lock:
            get_job = getattr(context, "get_task_job", None)
            if callable(get_job):
                try:
                    return self._runs.get(get_job().job_id)
                except Exception:
                    pass
            return None

    def enable(self, context):
        with self._lock:
            state = self.current(context)
            if state is not None:
                state.enabled = True

    def active_run_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(run.run_id for run in self._runs.values())

    def background(self, context, message, logger):
        with self._lock:
            state = self.current(context)
            if state is None:
                return
            state.enabled = True
            if not state.background_shown:
                state.background_shown = True
                logger.info(message)

    def season_selected(self, context, season, selection, logger, *, standalone=False, preparation=False):
        """Show the resolved RIS season before reading, once in the daily task."""
        with self._lock:
            state = self.current(context)
            if state is None:
                if not standalone:
                    return
            elif state.season_shown:
                return
            else:
                state.season_shown = True
            status = "RIS预览" if season.preview else "RIS正式"
            if getattr(season, "packaged", False) is True:
                status = "游戏正式期，随包舞台"
            elif getattr(season, "supplemental", False) is True:
                status = "unoeins 预览，回合分配待核实，RIS 试算" if season.preview else "unoeins 舞台"
            if preparation:
                logger.info(f"已确认下一期准备页，本次重算自动使用第{season.season}期（{status}）。")
                return
            source = "手动选择" if selection == season.season else "自动切期"
            if selection == "latest":
                source = "latest"
            message = (
                f"本次使用第{season.season}期（{status}，{source}）。"
                "请核对游戏当期；不一致时停止任务，并在“竞技场期数”中手动选择。"
            )
            getattr(logger, "warning" if season.preview else "info")(message)

    def failed(self, context, message):
        with self._lock:
            state = self.current(context)
            if state is not None:
                state.enabled = True
                state.failure = message

    def gallery_fallback(self, context, missing_ids, logger, *, kind="技能卡"):
        """Explain slower detail recovery once across this task's reader instances."""
        with self._lock:
            state = self.current(context)
            if state is not None:
                if kind in state.gallery_fallback_kinds:
                    return
                state.gallery_fallback_kinds.add(kind)
            identifiers = "、".join(str(value) for value in missing_ids)
            logger.warning(
                f"竞技场{kind}图库暂缺 ID {identifiers}；"
                "仅对可能涉及缺图、且图像确认不足的槽位补读详情。"
                "本次读取可能较慢，图库补齐后自动恢复原节拍。"
            )

    def start_reserved(self, pending):
        """Expose an unverified Start separately without counting a consumed attempt."""
        with self._lock:
            state = self._runs.get(pending.get("origin_task_id"))
            if state is not None and state.run_id == pending.get("origin_run_id"):
                state.enabled = True
                state.reserved_starts.add(pending["capture_id"])

    def battle_started(self, context, capture_id):
        with self._lock:
            state = self.current(context)
            if state is not None:
                state.enabled = True
                if capture_id not in state.starts:
                    state.battle_numbers[capture_id] = len(state.starts) + 1
                state.starts.add(capture_id)

    def result_saved(self, context, capture_id, result, logger):
        with self._lock:
            state = self.current(context)
            if state is None:
                return
            previous = state.results.get(capture_id)
            outcome = result["outcome"]
            if previous is not None and (previous != "UNKNOWN" or outcome == "UNKNOWN"):
                return
            state.enabled = True
            state.results[capture_id] = outcome
            number = state.battle_numbers.get(capture_id)
            prefix = f"第 {number} 场" if number is not None else "恢复的对局"
            if outcome == "UNKNOWN":
                logger.warning(f"竞技场{prefix}：胜负页面可能被手动跳过，结果不确定。")
                return
            outcomes = {"WIN": "胜", "LOSS": "负", "TIE": "平"}
            winners = {"OWN": "胜", "OPPONENT": "负", "TIE": "平"}
            stages = "／".join(winners.get(row.get("winner"), "未确认") for row in result.get("stage_results", ()))
            logger.info(f"竞技场{prefix}：{outcomes.get(outcome, '未确认')}；三个舞台：{stages}")

    def returned(self, context, capture_id, *, exhausted=False):
        with self._lock:
            state = self.current(context)
            if state is not None:
                state.returned.add(capture_id)
                if exhausted:
                    state.terminal = "今日次数已用完"

    def node_finished(self, task_id, name):
        with self._lock:
            state = self._runs.get(task_id)
            if state is None:
                return
            normal = {"ChallengeRunOut": "今日次数已用完", "ChallengeReadyPeriod": "当前为准备期"}
            failed = {"ChallengeWinRateStop", "ChallengeEntryStateStop"}
            if name in normal:
                state.terminal = normal[name]
            elif name in failed:
                state.failure = state.failure or "流程未能继续"

    def finish(self, task_id, *, succeeded, logger):
        with self._lock:
            state = self._runs.pop(task_id, None)
            if state is None:
                return
            if not state.enabled:
                return
            outcomes = [value for capture_id, value in state.results.items() if capture_id in state.starts]
            wins = outcomes.count("WIN")
            losses = outcomes.count("LOSS")
            ties = outcomes.count("TIE")
            missing = len(state.starts - state.results.keys())
            unknown = outcomes.count("UNKNOWN") + missing
            unreturned = len((state.starts | state.results.keys()) - state.returned)
            recovered = len(state.results.keys() - state.starts)
            unverified = len(state.reserved_starts - state.starts)
            completed = (succeeded and not state.failure and not missing and not unreturned
                         and not unverified and bool(state.terminal))
            ending = "完成" if completed else "中断"
            elapsed = max(0, int(time.monotonic() - state.started_at))
            message = f"竞技场任务{ending}：本轮挑战 {len(state.starts)} 场，{wins} 胜 {losses} 负"
            if ties:
                message += f" {ties} 平"
            message += f"，{unknown} 场结果不确定"
            if unverified:
                message += f"；另有 {unverified} 次开战请求未确认是否消耗次数"
            if recovered:
                message += f"；另恢复此前对局 {recovered} 场"
            if unreturned:
                message += f"，{unreturned} 场回场未确认"
            message += f"；用时 {elapsed // 60} 分 {elapsed % 60} 秒"
            if completed:
                message += f"；{state.terminal}"
            getattr(logger, "info" if completed else "warning")(message)

    def read_terminal(self, tasker, task_id, logger):
        """Find the latest completed ending in this task's recorded nodes.

        Normal exhausted returns already carry their ending. No context sink
        is registered: parsing every OCR event just for display adds work.
        """
        with self._lock:
            state = self._runs.get(task_id)
            if (state is None or not state.enabled
                    or state.failure or state.terminal):
                return
        try:
            task = tasker.get_task_detail(task_id)
            if task is None:
                return
            endings = {"ChallengeRunOut", "ChallengeReadyPeriod", "ChallengeWinRateStop", "ChallengeEntryStateStop"}
            # Probing absent names makes MaaFramework emit ERR even on a
            # normal preparation-period exit. Query only recorded node IDs.
            for node_id in reversed(task.node_id_list):
                node = tasker.get_node_detail(node_id)
                if node is not None and node.node_id == node_id and node.completed and node.name in endings:
                    self.node_finished(task_id, node.name)
                    break
        except Exception:
            diagnostic_logger(logger).exception("竞技场结束状态日志查询失败")


arena_task_log = ArenaTaskLog()


def report_action_failure(message, logger):
    """Present a final action failure without exposing its diagnostic payload."""
    def decorate(operation):
        @wraps(operation)
        def wrapped(self, context, argv):
            result = operation(self, context, argv)
            if result is False:
                arena_task_log.failed(context, message)
                logger.error(message + "；详细原因已写入日志")
            return result
        return wrapped
    return decorate


def opponent_rates_message(decision, *, engine=None):
    rates = "，".join(f"{int(row['position']) + 1} 号 {float(row['win_rate']) * 100:.2f}%" for row in decision.estimates)
    selected = decision.selected_position
    label = {"gka": "GKArenaTool", "ris": "RIS"}.get(engine)
    message = (f"{label} " if label else "") + f"对手预测胜率：{rates}"
    if selected is not None:
        message += f"；选择 {selected + 1} 号"
        if decision.decision_rule == HIGHEST_WIN_RATE_FALLBACK_RULE:
            message += f"（均未达到 {decision.threshold * 100:.0f}% 门槛，选择最高胜率）"
        elif decision.decision_rule == QUICK_THIRD_OPPONENT_RULE:
            message += "（前两位均不高于快速下限，3号胜率未计算）"
    return message


def register_arena_log_sinks(agent_server, logger):
    from maa.tasker import TaskerEventSink
    from maa.event_sink import NotificationType

    from ._reader_resources import reader_resource_pools

    class TaskSink(TaskerEventSink):
        def on_tasker_task(self, tasker, noti_type, detail):
            if detail.entry != "Challenge":
                return
            if noti_type == NotificationType.Starting:
                badge_glyph_task_pools.start(detail.task_id)
                reader_resource_pools.start(detail.task_id)
                arena_task_log.start(detail.task_id)
            elif noti_type in (NotificationType.Succeeded, NotificationType.Failed):
                try:
                    if noti_type == NotificationType.Succeeded:
                        arena_task_log.read_terminal(tasker, detail.task_id, logger)
                    arena_task_log.finish(detail.task_id, succeeded=noti_type == NotificationType.Succeeded, logger=logger)
                finally:
                    badge_glyph_task_pools.finish(detail.task_id)
                    reader_resource_pools.finish(detail.task_id)

    sinks = (TaskSink(),)
    agent_server.add_tasker_sink(sinks[0])
    return sinks
