import json
import time
import ctypes
import random
from pathlib import Path
from datetime import datetime, timezone
from functools import wraps
from dataclasses import asdict
from collections.abc import Mapping, Callable

from maa.context import Context
from maa.pipeline import JClick, JActionType
from maa.custom_action import CustomAction
from maa.agent.agent_server import AgentServer

from agent.utils import logger as user_logger
from agent.arena_winrate import (
    DEFAULT_OWN_SCORE_CACHE,
    AdapterError,
    ArenaReaderError,
    ArenaLineupReader,
    ArenaRuntimeConfig,
    OwnScoreCacheError,
    OwnScoreCacheStore,
    ArenaComponentError,
    ContestStageCatalog,
    ArenaOwnScoreService,
    SubprocessArenaAdapter,
    ArenaChallengeFlowError,
    ContestSeasonDefinition,
    ArenaComponentResolution,
    ArenaChallengeRecordStore,
    contest_day_key,
    new_challenge_id,
    prepare_own_score_cache,
    resolve_arena_component,
    reset_prepared_own_score_cache,
    own_score_cache_prepared_for_current_task,
)
from agent.arena_winrate.config import DEFAULT_RATING_STRATEGY, resolve_cached_arena_grade
from agent.arena_winrate.reader import ArenaPageState
from agent.arena_winrate.catalog import ArenaEntityCatalog
from agent.arena_winrate.decision import HIGHEST_WIN_RATE_FALLBACK_RULE
from agent.arena_winrate.task_log import arena_task_log, diagnostic_logger, opponent_rates_message
from agent.live_decision.simd_ocr import without_vulkan_cold_wait
from agent.live_decision.ocr_nodes import OcrRows, read_ocr_node
from agent.arena_winrate._reader_io import read_screen_ocr
from agent.arena_winrate._screencap import ArenaCaptureError, capture_challenge_frame
from agent.arena_winrate.gka_adapter import DualArenaAdapter, arena_adapter
from agent.arena_winrate.progressive import ProgressiveArenaService
from agent.arena_winrate.action_probe import ActionProbe
from agent.arena_winrate.cancellation import (
    ArenaTaskCancelled,
    cancellation_for,
    active_cancellation,
)
from agent.arena_winrate.user_messages import (
    ArenaUserStatus,
    describe_arena_error,
    own_score_user_status,
    win_rate_stop_user_status,
)
from agent.arena_winrate.challenge_flow import DEFAULT_CHALLENGE_RECORD_ROOT
from agent.arena_winrate.rating_strategy import RatingStrategy
from agent.arena_winrate._arena_page_flow import recovery_ocr_visible
from agent.arena_winrate._reader_resources import manifest_identity, reader_resource_pools
from agent.arena_winrate.upstream_component import resolve_task_component, reset_failed_arena_component_checks
from agent.arena_winrate.cost_fallback_logging import (
    cost_customization_fallback_log_payloads,
)
from agent.arena_winrate.maa_challenge_actions import (
    ArenaChallengeRecordResultAction,
    ArenaChallengeVerifyRefreshAction,
    ArenaChallengeRetryCurrentBattleAction,
    challenge_result_saved,
    restore_challenge_action_next,
    finish_current_challenge_return,
    recover_skipped_challenge_result,
)

from .arena_reader import MaaArenaReaderBackend

logger = diagnostic_logger(user_logger)

_CHALLENGE_CONFIG_CARRIERS = (
    "ChallengeStrategyConfig",
    "ChallengeRatingStrategyConfig",
    "ChallengeEngineConfig",
    "ChallengeSeasonConfig",
    "ChallengeGradeConfig",
    "ChallengeAutoRecalculateConfig",
)


def _administrator_process() -> bool:
    return bool(ctypes.windll.shell32.IsUserAnAdmin())


def _failure_location(backend, error):
    lookup = getattr(backend, "last_failure_location", None)
    return lookup(error) if callable(lookup) else None


def _publish_status(context: Context, status: ArenaUserStatus, *, log_detail: str | None = None) -> bool:
    message = status.message
    if log_detail:
        message = f"{message}；技术细节：{log_detail}"
    getattr(logger, status.level)(message)
    getattr(user_logger, status.level)(status.message)
    if status.level == "error":
        arena_task_log.failed(context, status.message)
    focus_content = status.message.replace("\\", "＼").replace("/", "／")
    try:
        context.run_action(
            "ChallengeStatusNotification",
            pipeline_override={
                "ChallengeStatusNotification": {
                    "focus": {
                        "Node.ActionNode.Succeeded": {
                            "content": focus_content,
                            "display": ["notification"],
                        }
                    }
                }
            },
        )
    except Exception as error:
        logger.warning(f"竞技场任务状态未能显示在前台，结果仍已写入日志: {error}")
    return False


def _stop_with_error(context: Context, summary: str, error: object | None = None) -> bool:
    detail = describe_arena_error(error) if error is not None else None
    message = summary if detail is None else f"{summary}；{detail}"
    return _publish_status(
        context,
        ArenaUserStatus(message, "error"),
        log_detail=None if error is None else str(error),
    )


_ACTION_PROBE = ActionProbe(DEFAULT_CHALLENGE_RECORD_ROOT)


def _report_unexpected_errors(method: Callable[..., bool]) -> Callable[..., bool]:
    @wraps(method)
    def wrapped(self, context: Context, argv: CustomAction.RunArg) -> bool:
        cancellation = cancellation_for(context)
        token = active_cancellation.set(cancellation)
        probe = _ACTION_PROBE
        emit_probe = lambda entry: logger.info(json.dumps(entry, ensure_ascii=False))
        ticket = probe.start(type(self).__name__, str(getattr(argv, "node_name", "")), emit_probe)
        state, error_type = "exception", None
        try:
            cancellation.check()
            result = method(self, context, argv)
            state = "succeeded" if result else "returned_false"
            return result
        except ArenaTaskCancelled:
            state = "cancelled"
            logger.info("竞技场任务已停止")
            return False
        except Exception as error:
            error_type = type(error).__name__
            logger.exception("竞技场任务出现未处理异常")
            return _stop_with_error(
                context,
                "竞技场任务出现异常，已中断",
                error,
            )
        finally:
            probe.finish(ticket, state, error_type, emit_probe)
            active_cancellation.reset(token)

    return wrapped


def _resolved_challenge_params(context: Context) -> dict[str, object]:
    """Resolve base action parameters and independent UI configuration carriers."""

    node = context.get_node_data("ChallengeChoose")
    if not isinstance(node, Mapping):
        raise ValueError("ChallengeChoose node data is unavailable")

    action = node.get("action")
    action_param = action.get("param") if isinstance(action, Mapping) else None
    raw_base = (
        action_param.get("custom_action_param")
        if isinstance(action_param, Mapping)
        else None
    )
    if isinstance(raw_base, str):
        raw_base = json.loads(raw_base)
    if not isinstance(raw_base, Mapping):
        raise ValueError("ChallengeChoose custom_action_param must be an object")
    if any(not isinstance(key, str) for key in raw_base):
        raise ValueError("ChallengeChoose custom_action_param keys must be strings")

    resolved = dict(raw_base)
    carrier_by_key: dict[str, str] = {}
    for carrier_name in _CHALLENGE_CONFIG_CARRIERS:
        carrier = context.get_node_data(carrier_name)
        if carrier_name in ("ChallengeRatingStrategyConfig", "ChallengeEngineConfig") and carrier is None:
            # Older resource sets have no Pt or engine option.
            continue
        if not isinstance(carrier, Mapping):
            raise ValueError(f"{carrier_name} node data is unavailable")
        attached = carrier.get("attach")
        if isinstance(attached, str):
            attached = json.loads(attached)
        if not isinstance(attached, Mapping):
            raise ValueError(f"{carrier_name} attach must be an object")
        if any(not isinstance(key, str) for key in attached):
            raise ValueError(f"{carrier_name} attach keys must be strings")
        for key, value in attached.items():
            previous_carrier = carrier_by_key.get(key)
            if previous_carrier is not None:
                raise ValueError(
                    f"challenge parameter {key!r} is provided by both "
                    f"{previous_carrier} and {carrier_name}"
                )
            carrier_by_key[key] = carrier_name
            resolved[key] = value
    return resolved


def _log_own_score_evaluation(
    evaluation: object,
    *,
    trigger: str,
    cost_customization_fallbacks: tuple[dict[str, object], ...] = (),
) -> None:
    logger.info(
        json.dumps(
            {
                "event": "arena_own_score_recalculation",
                "executed": True,
                "trigger": trigger,
                "evaluation": asdict(evaluation),
                "cost_customization_fallbacks": list(cost_customization_fallbacks),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def _resolved_own_score_params(context: Context) -> dict[str, object]:
    """Resolve the own-only task without reading challenge mode or Grade."""

    resolved: dict[str, object] = {}
    for name, allowed in (
        ("ArenaOwnScoreRun", {"simulations", "timeout_seconds"}),
        ("ChallengeSeasonConfig", {"season"}),
        ("ChallengeEngineConfig", {"engine"}),
    ):
        node = context.get_node_data(name)
        if name == "ChallengeEngineConfig" and node is None:
            continue
        attached = node.get("attach") if isinstance(node, Mapping) else None
        if isinstance(attached, str):
            attached = json.loads(attached)
        if not isinstance(attached, Mapping) or set(attached) - allowed:
            raise ValueError(f"{name} attach contains invalid own-score parameters")
        resolved.update(attached)
    return resolved


@AgentServer.custom_action("ArenaOwnScoreRecalculate")
class ArenaOwnScoreRecalculate(CustomAction):
    """Read and cache only the own lineup; never dispatch challenge selection."""

    @_report_unexpected_errors
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        del argv
        try:
            config = ArenaRuntimeConfig.from_mapping(_resolved_own_score_params(context))
        except (TypeError, ValueError) as error:
            return _stop_with_error(context, "己方总分重算参数无效，已安全停止", error)
        try:
            reset_failed_arena_component_checks()
            logger.info("正在解析本次任务的竞技场识别资料与赛程")
            component = resolve_task_component(config.bundle_dir, config.season)
            season = component.season
            for warning in component.warnings:
                logger.warning(warning)
            logger.info(
                "竞技场己方独立重算组件就绪: "
                f"状态={component.status}, RIS={component.commit[:12]}, 配置赛季={season.season}"
            )

            def resolve_preparation_season():
                latest = resolve_task_component(config.bundle_dir, "latest")
                if latest.bundle_dir != component.bundle_dir or latest.commit != component.commit:
                    raise ArenaComponentError("the RIS component changed during the own-score task")
                if latest.season.preview:
                    return latest.season
                return _preparation_preview(latest)

            reported_season = False

            def report_season(effective_season, preparation):
                nonlocal reported_season
                if reported_season:
                    return
                reported_season = True
                arena_task_log.season_selected(
                    context, effective_season, config.season, user_logger, standalone=True, preparation=preparation,
                )

            def calculate(selected, preview=None):
                adapter, cache_store = _arena_scoring(context, config, selected)
                reset_prepared_own_score_cache(cache_store)
                backend = MaaArenaReaderBackend(
                    context, selected.season, selected.bundle_dir, standalone_own_score=True,
                    resolve_own_preparation_season=(
                        resolve_preparation_season if preview is None else lambda: preview
                    ),
                )

                def report(effective, preparation):
                    if preview is not None and (not preparation or effective != preview):
                        raise ArenaReaderError("arena_own_preparation_season_unconfirmed",
                                               "preparation view changed during refresh", retry_whole_read=False)
                    report_season(effective, preparation)

                reader = ArenaLineupReader(backend, selected.season, report_own_season=report)
                result = ArenaOwnScoreService(
                    adapter, simulations=config.simulations, cache_store=cache_store,
                ).calculate(reader, before_cache_save=cancellation_for(context).check)
                return result, reader, backend

            evaluation, reader, backend = calculate(component)
            if (not reported_season and component.status == "local_pinned"
                    and evaluation.status == "incomplete_input"
                    and evaluation.provider_error_code == "arena_own_preparation_season_unconfirmed"):
                # Only the preparation page can prove that a different season
                # is required. No member has been opened at this point.
                cancellation_for(context).check()
                checked = resolve_arena_component(config.bundle_dir, "latest")
                cancellation_for(context).check()
                if checked.bundle_dir != component.bundle_dir or checked.commit != component.commit:
                    upcoming = checked.season if checked.season.preview else _preparation_preview(checked)
                    evaluation, reader, backend = calculate(checked, upcoming)
            logger.info(
                json.dumps(
                    {
                        "event": "arena_own_read_metrics",
                        "status": evaluation.status,
                        **reader.last_read_metrics_summary(),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            own_cost_fallbacks = (
                _log_cost_customization_fallbacks(reader, side="own")
                if evaluation.status in {"calculated", "adapter_failure", "cache_failure"}
                else ()
            )
            _log_own_score_evaluation(
                evaluation,
                trigger="manual_task",
                cost_customization_fallbacks=own_cost_fallbacks,
            )
            _publish_status(
                context,
                own_score_user_status(evaluation, simulations=config.simulations,
                                      location=_failure_location(backend, evaluation.error_detail or evaluation.error)),
                log_detail=(
                    evaluation.error_detail or evaluation.error
                    if evaluation.status != "calculated"
                    else evaluation.summary_error_detail
                ),
            )
            return evaluation.status == "calculated"
        except (
            ArenaComponentError,
            ArenaReaderError,
            AdapterError,
            OwnScoreCacheError,
            OSError,
            ValueError,
        ) as error:
            return _stop_with_error(context, "己方总分重算失败，已安全停止", error)


def _log_cost_customization_fallbacks(
    reader: ArenaLineupReader,
    *,
    side: str,
) -> tuple[dict[str, object], ...]:
    """Log only assumptions belonging to the accepted reader attempt."""

    records = tuple(
        dict(value) for value in reader.last_cost_customization_fallbacks(side=side)
    )
    for payload in cost_customization_fallback_log_payloads(records, side=side):
        logger.warning(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    return records


def _own_score_cache_catalog(context: Context, bundle_dir: str | Path) -> ArenaEntityCatalog:
    """Reuse this task's fixed catalog without constructing a game reader."""

    cancellation_for(context).check()
    bundle_identity = manifest_identity(bundle_dir)
    identity = (bundle_identity, bundle_identity) if bundle_identity is not None else None
    catalog, _ = reader_resource_pools.for_context(context).load(
        "catalog", identity, lambda: ArenaEntityCatalog.from_bundle(bundle_dir),
    )
    cancellation_for(context).check()
    return catalog


def _arena_scoring(context, config, component):
    store = OwnScoreCacheStore(DEFAULT_OWN_SCORE_CACHE, season_view=component.season_view)

    def fallback(detail):
        logger.warning(f"GKArenaTool 不可用，本轮完整切换到 RIS：{detail}")
        user_logger.warning("本轮 GKArenaTool 无法完成模拟，改用 RIS 计算整组分数，保留原引擎设置。")

    adapter = arena_adapter(
        config, component, store, cancel_check=cancellation_for(context).check,
        load_catalog=lambda: _own_score_cache_catalog(context, component.bundle_dir), notify=fallback,
        run_state=arena_task_log.current(context),
    )
    engine = "GKArenaTool" if isinstance(adapter, DualArenaAdapter) else "RIS"
    logger.info(f"竞技场模拟引擎={engine}，用户选择={config.engine}，资料版本={component.commit[:12]}")
    return adapter, store


def _prepare_daily_own_score_cache(
    context: Context,
    *,
    season: ContestSeasonDefinition,
    bundle_dir: str | Path,
    adapter: SubprocessArenaAdapter | DualArenaAdapter,
    cache_store: OwnScoreCacheStore,
    simulations: int,
    trigger: str,
    expected_day: str | None = None,
) -> tuple[dict, dict] | None:
    """Run a fresh own read and return its validated on-disk cache."""

    preparation_day = expected_day if expected_day is not None else contest_day_key()

    def check_before_save() -> None:
        cancellation_for(context).check()
        if contest_day_key() != preparation_day:
            raise OwnScoreCacheError("竞技场已跨过每日 04:00 刷新边界，未保存新缓存")

    check_before_save()
    backend = MaaArenaReaderBackend(context, season, bundle_dir)
    reader = ArenaLineupReader(backend, season)
    evaluation, cached = prepare_own_score_cache(
        adapter,
        reader,
        cache_store,
        season=season.season,
        stage_ids=season.stage_ids,
        simulations=simulations,
        seed=400,
        expected_upstream_commit=adapter.expected_upstream_commit,
        force_recalculate=True,
        before_cache_save=check_before_save,
        validate_loadout=backend.catalog.validate_p_idol_loadout,
    )
    if evaluation is None:
        raise OwnScoreCacheError("automatic recalculation did not produce an evaluation")
    own_cost_fallbacks = (
        _log_cost_customization_fallbacks(reader, side="own")
        if evaluation.status in {"calculated", "adapter_failure", "cache_failure"}
        else ()
    )
    _log_own_score_evaluation(
        evaluation,
        trigger=trigger,
        cost_customization_fallbacks=own_cost_fallbacks,
    )
    if evaluation.status != "calculated":
        _publish_status(
            context,
            own_score_user_status(evaluation, simulations=simulations,
                                  location=_failure_location(backend, evaluation.error_detail or evaluation.error)),
            log_detail=evaluation.error_detail or evaluation.error,
        )
        return None
    if cached is None:
        _stop_with_error(
            context,
            "每日挑战自动重算完成，但新缓存仍不可复用，已安全停止",
        )
        return None
    if contest_day_key() != preparation_day:
        _stop_with_error(
            context,
            "每日挑战自动重算跨过了每日 04:00 刷新边界，请重新运行任务",
        )
        return None

    status = own_score_user_status(evaluation, simulations=simulations)
    getattr(logger, status.level)(f"每日挑战自动重算：{status.message}")
    if evaluation.summary_error_detail:
        logger.warning(
            "每日挑战自动重算的缓存摘要技术细节："
            f"{evaluation.summary_error_detail}"
        )
    return cached


def _challenge_rating_rows(context, image, roi, *, expected_count):
    override = {"recognition": "OCR", "expected": r"^\d{3,6}$", "roi": roi, "order_by": "Vertical"}

    def native_read():
        detail = context.run_recognition("ChallengeRating", image, pipeline_override={"ChallengeRating": override})
        if not detail or not detail.hit:
            return OcrRows(())
        return OcrRows(tuple(detail.filtered_results or detail.all_results or ()), best=getattr(detail, "best_result", None))

    def accept(rows):
        boxes = [row.box for row in rows]
        return len(boxes) == expected_count and all(
            y + h <= next_y for (_, y, _, h), (_, next_y, _, _) in zip(boxes, boxes[1:])
        )

    return read_ocr_node(
        context, image, "ArenaReaderOCR", override=override,
        accept=accept, prefer_gpu=True, native_read=native_read,
    )


def _select_challenge_index(
    context: Context,
    *,
    index: int,
    description: str,
) -> bool:
    """Select one legacy opponent and fail closed when Maa did not click it."""

    cancellation_for(context).check()
    result = context.run_task(
        "ChallengeIndex",
        pipeline_override={
            "ChallengeIndex": {
                "recognition": {"param": {"index": index}},
            }
        },
    )
    cancellation_for(context).check()
    if not result or not result.status.succeeded:
        return _stop_with_error(
            context,
            f"{description}未完成：对手位置识别或点击失败，已安全停止",
        )
    return True


@AgentServer.custom_action("ChallengeResetOwnScorePreparation")
class ChallengeResetOwnScorePreparation(CustomAction):
    """Release local state from earlier tasks before normal arena entry."""

    @_report_unexpected_errors
    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        del argv
        try:
            if _resolved_challenge_params(context).get("mode", "win_rate") == "win_rate":
                arena_task_log.enable(context)
        except Exception:
            logger.exception("竞技场日志模式尚未解析")
        state = arena_task_log.current(context)
        try:
            cancellation_for(context).check()
            retired = ArenaChallengeRecordStore().retire_previous_task(
                state.run_id if state is not None else None,
                active_run_ids=arena_task_log.active_run_ids(),
            )
        except (ArenaChallengeFlowError, OSError) as error:
            return _stop_with_error(context, "无法清理先前竞技场任务的待办记录，已停止", error)
        if retired is not None:
            logger.info(f"已解除先前竞技场任务的本地待办标记: {retired}")
        reset_failed_arena_component_checks()
        reset_prepared_own_score_cache(OwnScoreCacheStore(DEFAULT_OWN_SCORE_CACHE))
        logger.info("已清除上一任务可能遗留的竞技场己方缓存准备状态")
        return True


class _ArenaEntryRecoveryBackend(MaaArenaReaderBackend):
    """Reuse navigation without loading a season, catalog, or card gallery."""

    def __init__(self, context: Context) -> None:
        self.context = context
        self._cancellation = cancellation_for(context)
        self._runtime_counts = {}
        self._runtime_timing_seconds = {}
        self._full_frame_ocr_evidence = {}
        self._entry_deadline = None

    def _check_cancelled(self) -> None:
        super()._check_cancelled()
        if self._entry_deadline is not None and time.monotonic() >= self._entry_deadline:
            raise ArenaReaderError("arena_entry_recovery_exhausted", "entry recovery reached its time limit")

    def _title_start_observation(self, image, items):
        """The blinking TAP label alone is not evidence of a title page."""

        matches = lambda pattern: self._matching_ocr_items(items, pattern)
        version = matches(r"(?i)^Ver[.\s]*\d+\.\d+\.\d+$")
        producer = matches(r"^プロデューサー\s*ID[:：]")
        transfer = matches(r"^データ連携$")
        menu = matches(r"^メニュー$")
        height = image.shape[0]
        title = (
            len(version) == len(producer) == len(transfer) == len(menu) == 1
            and version[0].box[1] < height * 0.15
            and producer[0].box[1] < height * 0.15
            and transfer[0].box[1] < height * 0.25
            and menu[0].box[1] > height * 0.85
        )
        tap = matches(r"(?i)^[+＋\s]*TAP\s*TO\s*START[+＋\s]*$")
        tap_box = (
            tuple(tap[0].box)
            if title and len(tap) == 1 and height * 0.60 < tap[0].box[1] < height * 0.90
            else None
        )
        return title, tap_box

    def _advance_title_startup(self, image, actions) -> bool:
        """Reuse recognized startup actions, without its unbounded ClickCenter."""

        handlers = (
            ("StartUpDownload", "StartUpDownload", 1),
            ("StartUpLoginBonus", "StartUpLoginBonus", 3),
            ("StartUpGetFriendPoints", "StartUpCloseButton", 1),
            ("StartUpCloseRoundButton", "StartUpCloseRoundButton", 3),
        )
        for recognition, action, limit in handlers:
            matches = self._recognize(recognition, image)
            if len(matches) != 1:
                continue
            if action != recognition:
                matches = self._recognize(action, image)
                if len(matches) != 1:
                    continue
            if actions.get(action, 0) >= limit:
                raise ArenaReaderError(
                    "arena_entry_startup_recovery_exhausted",
                    f"startup action {action} exhausted its bounded retry budget",
                )
            self._check_cancelled()
            actions[action] = actions.get(action, 0) + 1
            result = self.context.run_action(action, box=tuple(matches[0].box))
            self._check_cancelled()
            if result is None or not result.success:
                raise ArenaReaderError("arena_entry_startup_action_failed", f"startup action {action} did not finish")
            self._runtime_counts["startup_actions"] = sum(actions.values())
            self._sleep(0.25)
            return True
        return False

    def _entry_ocr_ready(self, image, rows) -> bool:
        matches = lambda pattern: len(self._matching_ocr_items(rows, pattern)) == 1
        return (
            recovery_ocr_visible(rows)
            or self._title_start_observation(image, rows)[0]
            or matches(r"^(?:WIN|LOSE|LOSS|VICTORY|DEFEAT|勝利|敗北)$")
            or all(matches(pattern) for pattern in (r"^ホーム$", r"^コンテスト$", r"^活動費$", r"^ミッション$"))
            or all(matches(pattern) for pattern in (r"^(?:[RＲ]\s*)?[PＰ]\s*ランキング$", r"^レ[ー-]ト\s*Pt(?:\s*[0-9]+)?$"))
            or all(matches(pattern) for pattern in (r"^サークル$", r"^リクエスト$", r"^募集リスト$"))
        )

    @without_vulkan_cold_wait()
    def recover_entry(self) -> None:
        started = time.monotonic()
        deadline = started + 8.0
        self._entry_deadline = deadline
        returns = 0
        navigation_reads = 0
        loading_reads = 0
        loading_deadline = None
        home_entry_sent = False
        hub_entry_sent = False
        home_return_sent = False
        home_return_pending = False
        title_seen = False
        title_start_sent = False
        startup_actions = {}
        succeeded = False
        last_page = "unknown"
        try:
            for _ in range(64):
                if navigation_reads >= 6 and not title_seen:
                    break
                self._check_cancelled()
                if time.monotonic() >= deadline:
                    break
                image = self._capture()
                items = read_screen_ocr(
                    self.context, self._ocr, image, lambda rows: self._entry_ocr_ready(image, rows),
                )
                matches = lambda pattern: self._matching_ocr_items(items, pattern)
                now = time.monotonic()
                if now >= deadline:
                    break
                if matches(r"(?i)^\s*NOW\s*LOADING[.\s…]*$"):
                    # The previous member page can still be visible behind
                    # loading. Reobserve before applying any page/action gate.
                    last_page = "loading"
                    loading_reads += 1
                    self._runtime_counts["arena_entry_loading_frames"] = self._runtime_counts.get("arena_entry_loading_frames", 0) + 1
                    if loading_deadline is None:
                        loading_deadline = min(deadline, now + 5.0)
                    if loading_reads >= 12 or now >= loading_deadline:
                        raise ArenaReaderError(
                            "arena_entry_loading_timeout",
                            "entry recovery did not leave the loading screen within its recovery budget",
                        )
                    if self._retry_transient_communication_items(items):
                        last_page = "communication"
                    remaining = loading_deadline - time.monotonic()
                    if remaining > 0:
                        self._sleep(min(0.25, remaining))
                    continue
                loading_reads = 0
                loading_deadline = None
                navigation_reads += 1
                result_page = bool(
                    matches(r"^(?:WIN|LOSE|LOSS|VICTORY|DEFEAT|勝利|敗北)$")
                    or self._recognize("ChallengeNext", image)
                    or self._recognize("ChallengeFinishButton", image)
                )
                if time.monotonic() >= deadline:
                    break
                if result_page:
                    last_page = "result"
                    raise ArenaReaderError(
                        "arena_entry_result_unowned",
                        "arena entry reached a result page outside the active battle flow",
                    )
                if self._retry_transient_communication_items(items):
                    last_page = "communication"
                    self._sleep(0.25)
                    continue
                title, tap_box = self._title_start_observation(image, items)
                if title:
                    last_page = "title"
                    # A proven title transfers navigation to its existing
                    # startup handler, including recognized startup popups.
                    home_return_pending = False
                    if not title_seen:
                        title_seen = True
                        deadline = started + 60.0
                        self._entry_deadline = deadline
                        user_logger.info("检测到游戏标题画面，正在继续启动并进入竞技场")
                    if tap_box is not None and not title_start_sent:
                        self._check_cancelled()
                        title_start_sent = True
                        self._click(tap_box)
                    self._sleep(0.25)
                    continue
                # TAP also appears on home missions. Home entry needs the
                # navigation labels and both independent home-only features.
                home = matches(r"^ホーム$")
                contest = matches(r"^コンテスト$")
                home_page = (
                    len(home) == len(contest) == 1
                    and len(matches(r"^活動費$")) == 1
                    and len(matches(r"^ミッション$")) == 1
                    and home[0].box[1] > image.shape[0] * 0.85
                    and contest[0].box[1] > image.shape[0] * 0.85
                )
                if home_page:
                    last_page = "home"
                    home_return_pending = False
                    if not home_entry_sent:
                        if self._recognize("CloseRoundButton", image) or self._recognize("CloseMenu", image):
                            raise ArenaReaderError("arena_entry_home_overlay", "home navigation is covered by a closeable overlay")
                        self._check_cancelled()
                        home_entry_sent = True
                        self._click(tuple(contest[0].box))
                    self._sleep(0.25)
                    continue
                state, _ = self._arena_page_state(image)
                if state in (ArenaPageState.READY, ArenaPageState.OPPONENTS_UNAVAILABLE):
                    last_page = state.value
                    succeeded = True
                    return
                # The home contest tab opens the activity hub first. Reuse
                # its existing middle-button recognition; the bottom tab is
                # not itself proof that we have already entered the arena.
                rating = matches(r"^レ[ー-]ト\s*Pt(?:\s*[0-9]+)?$")
                hub = len(matches(r"^(?:[RＲ]\s*)?[PＰ]\s*ランキング$")) == len(rating) == 1
                if hub:
                    last_page = "activity_hub"
                    if not hub_entry_sent:
                        node = self.context.get_node_data("ChallengeEnter")
                        roi = node.get("recognition", {}).get("param", {}).get("roi") if isinstance(node, dict) else None
                        if callable(getattr(self.context, "run_recognition", None)) and isinstance(roi, (list, tuple)) and len(roi) == 4:
                            # Recovery needs all matching boxes to prove uniqueness.
                            entry = self._ocr(image, r"コンテスト", roi=tuple(roi), accept=lambda rows: len(rows) == 1)
                        else:
                            entry = self._recognize("ChallengeEnter", image)
                        self._check_cancelled()
                        if len(entry) == 1:
                            # Use the existing node's actual middle ROI, not
                            # the identical label on the bottom navigation.
                            if isinstance(roi, (list, tuple)) and len(roi) == 4:
                                left, top, width, height = roi
                                rx, ry, rw, rh = rating[0].box
                                bx, by, bw, bh = entry[0].box
                                overlap = min(rx + rw, bx + bw) - max(rx, bx)
                                same_section = (
                                    width > 0 and height > 0 and rw > 0 and rh > 0 and bw > 0 and bh > 0
                                    and left <= rx and rx + rw <= left + width
                                    and top <= ry and ry + rh <= top + height
                                    and left <= bx and bx + bw <= left + width
                                    and top <= by and by + bh <= top + height
                                    and ry + rh <= by
                                    and overlap >= min(rw, bw) / 2
                                )
                                if same_section:
                                    self._check_cancelled()
                                    hub_entry_sent = True
                                    self._click(tuple(entry[0].box))
                                    self._check_cancelled()
                    self._sleep(0.25)
                    continue
                if home_return_pending:
                    last_page = "home_return_pending"
                    self._sleep(0.25)
                    continue
                stages = matches(r"^ステージ\s*[123]$")
                totals = matches(r"^総合力$")
                stamina = matches(r"^体力$")
                member = (
                    len(stages) == 1 and len(totals) == 1 and len(stamina) == 1
                )
                preview = (
                    len(stages) == 3 and len(totals) in (3, 6) and not stamina
                    and len(matches(r"^サポートボーナス$")) == 1
                )
                last_page = "member" if member else "preview" if preview else "unknown"
                if time.monotonic() >= deadline:
                    break
                if member or preview:
                    if returns >= 3:
                        break
                    returns += 1
                    self._back(image=image)
                else:
                    if title_start_sent and self._advance_title_startup(image, startup_actions):
                        last_page = "startup_popup"
                        continue
                    society = matches(r"^サークル$")
                    request = matches(r"^リクエスト$")
                    recruit = matches(r"^募集リスト$")
                    society_page = (
                        len(society) == len(request) == len(recruit) == 1
                        and society[0].box[1] < image.shape[0] * 0.15
                        and request[0].box[1] > image.shape[0] * 0.75
                        and recruit[0].box[1] > image.shape[0] * 0.75
                    )
                    home_navigation = len(home) == 1 and home[0].box[1] > image.shape[0] * 0.85
                    if society_page:
                        last_page = "society"
                    if not home_return_sent and (home_navigation or society_page):
                        self._check_cancelled()
                        navigation = self._recognize("ReturnHome", image)
                        self._check_cancelled()
                        if len(navigation) == 1 and navigation[0].box[1] > image.shape[0] * 0.85:
                            home_flag = self._recognize("HomeFlag", image)
                            self._check_cancelled()
                            if not home_flag:
                                if self._recognize("CloseRoundButton", image) or self._recognize("CloseMenu", image):
                                    raise ArenaReaderError("arena_entry_home_overlay", "home navigation is covered by a closeable overlay")
                                self._check_cancelled()
                                home_return_sent = True
                                home_return_pending = True
                                self._click(tuple(navigation[0].box))
                                self._check_cancelled()
                                self._sleep(0.25)
                                continue
                    # Loading or an unproven page gets another bounded frame,
                    # never a Back merely because a back-shaped control exists.
                    self._sleep(0.25)
            raise ArenaReaderError(
                "arena_entry_home_return_unconfirmed" if home_return_pending else "arena_entry_recovery_exhausted",
                f"entry remained {last_page} after bounded recovery; back_actions={returns}",
            )
        finally:
            logger.info(json.dumps({
                "event": "arena_reader_recovery", "action": "entry_return",
                "succeeded": succeeded, "last_page": last_page, "back_actions": returns,
                "home_return_sent": home_return_sent,
                "hub_entry_sent": hub_entry_sent,
                "title_start_sent": title_start_sent, "startup_actions": dict(startup_actions),
                "wall_seconds": round(time.monotonic() - started, 6),
                "extra_counts": dict(self._runtime_counts),
            }, ensure_ascii=False, sort_keys=True))


@AgentServer.custom_action("ArenaChallengeRecoverEntry")
class ArenaChallengeRecoverEntry(CustomAction):
    @_report_unexpected_errors
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        del argv
        if not _administrator_process():
            return _stop_with_error(context, "竞技场入口自动返回未执行：Maa 输入进程需要管理员权限")
        try:
            _ArenaEntryRecoveryBackend(context).recover_entry()
            return True
        except (ArenaReaderError, ArenaChallengeFlowError) as error:
            logger.warning(f"竞技场入口自动返回未完成: {error}")
            arena_task_log.failed(context, "未能从当前页面返回竞技场")
            return False


def _save_daily_challenge_season(context: Context, from_season: str | int, next_season: int) -> None:
    cancellation_for(context).check()
    result = context.run_action(
        "ChallengeSaveNextSeason",
        pipeline_override={
            "ChallengeSaveNextSeason": {
                "action": {
                    "type": "Custom",
                    "param": {
                        "custom_action": "ArenaSaveNextSeason",
                        "custom_action_param": {"from_season": from_season, "next_season": next_season},
                    },
                },
            },
        },
    )
    if result is None or not result.success:
        raise ArenaComponentError("客户端未确认保存期数")


def _resolve_daily_challenge_component(context: Context, config: ArenaRuntimeConfig) -> ArenaComponentResolution:
    """Use one verified formal season for all reads and battles in this daily task."""
    state = arena_task_log.current(context)
    if state is not None and state.daily_formal_component is not None:
        return state.daily_formal_component

    component = resolve_task_component(config.bundle_dir, config.season)
    # Keep the original remote metadata intact. Only fresh, complete non-preview
    # rows may extend the daily selection beyond the confirmed RIS season.
    view = getattr(component, "season_view", None)
    formal = getattr(component, "formal_season", None)
    target = formal or getattr(component, "remote_latest_season", None)
    if (formal is None and view is not None and not component.season_cached and not view.season.preview
            and target is not None and view.season.season == target + 1):
        target = view.season.season
    current = (
        (component.status in {"current", "updated", "text_updated"}
         and component.remote_commit and component.remote_commit == component.commit)
        or (component.status == "local_pinned" and formal is not None and not component.season_cached)
    )
    if (
        state is None
        or not isinstance(config.season, int)
        or (not current and formal != 58)
        or target is None
        or target <= config.season
    ):
        return component

    node = context.get_node_data("Challenge")
    settings = node.get("attach") if isinstance(node, Mapping) else None
    if isinstance(settings, str):
        settings = json.loads(settings)
    if not isinstance(settings, Mapping) or settings.get("advance_formal_season") is not True:
        return component

    # The second selection shares the first production check and activated bundle.
    latest = resolve_task_component(config.bundle_dir, target if view is not None else "latest")
    if (
        latest.bundle_dir != component.bundle_dir
        or latest.commit != component.commit
        or latest.season.season != target
        or latest.season.preview
    ):
        return component

    try:
        _save_daily_challenge_season(context, config.season, latest.season.season)
    except ArenaTaskCancelled:
        raise
    except Exception as error:
        cancellation_for(context).check()
        logger.warning(f"每日挑战正式期保存失败：{error}")
        user_logger.warning(f"本次每日挑战使用第 {latest.season.season} 期，客户端未确认保存期数。")
    else:
        source = "unoeins" if view is not None and latest.season == view.season else "RIS"
        if getattr(latest.season, "packaged", False) is True:
            source = "随包赛程"
        user_logger.info(f"{source} 最新正式期为第 {latest.season.season} 期，每日挑战已从第 {config.season} 期切换。")
    cancellation_for(context).check()
    state.daily_formal_component = latest
    return latest


def _preparation_preview(component: ArenaComponentResolution):
    """A confirmed future preparation page can use the next preview, never a live season."""
    upcoming = ContestStageCatalog.from_bundle(component.bundle_dir).resolve_upcoming_preview()
    formal = getattr(component, "formal_season", None)
    if formal is not None:
        if upcoming.season != formal + 1 or component.season.season != formal:
            raise ArenaComponentError("当前预览期未衔接已确认的正式期")
    elif upcoming != component.season:
        raise ArenaComponentError("当前 RIS 组件的预览期不一致")
    return upcoming


@AgentServer.custom_action("ChallengeAdvancePreparationSeason")
class ChallengeAdvancePreparationSeason(CustomAction):
    """Request a saved season change after the daily preparation screen matched."""

    @_report_unexpected_errors
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        del argv
        try:
            params = _resolved_challenge_params(context)
            if params.get("mode", "win_rate") != "win_rate":
                return True
            config = ArenaRuntimeConfig.from_mapping(params)
            cancellation_for(context).check()
            component = resolve_arena_component(config.bundle_dir, "latest")
            if component.remote_commit != component.commit:
                raise ArenaComponentError("本次未确认 RIS 生产版本已启用")
            if getattr(component, "season_cached", False) is True:
                raise ArenaComponentError("未刷新备用赛季表，保留原期数")
            upcoming = _preparation_preview(component)
            if isinstance(config.season, int) and config.season >= upcoming.season:
                return True
            _save_daily_challenge_season(context, config.season, upcoming.season)
            user_logger.info(f"竞技场准备期：每日挑战的期数已更新到第 {upcoming.season} 期。")
        except Exception as error:
            logger.warning(f"竞技场准备期未更新期数: {error}")
            user_logger.warning("竞技场准备期：本次未能确认保存下一期期数。")
        return True


@AgentServer.custom_action("ChallengePrepareOwnScore")
class ChallengePrepareOwnScore(CustomAction):
    """Optionally refresh the own-score cache once, before the challenge loop."""

    @_report_unexpected_errors
    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        del argv
        params = _resolved_challenge_params(context)
        if params.get("mode", "win_rate") != "win_rate":
            return True

        auto_recalculate = params.get("auto_recalculate_own", False)
        if not isinstance(auto_recalculate, bool):
            return _stop_with_error(
                context,
                "每日挑战的自动重算己方数据参数必须为布尔值，已安全停止",
            )
        if not auto_recalculate:
            return True

        try:
            config = ArenaRuntimeConfig.from_mapping(params)
        except ValueError as error:
            return _stop_with_error(context, "每日挑战自动重算参数无效，已安全停止", error)
        try:
            logger.info("正在解析本次任务的竞技场识别资料与赛程")
            component = _resolve_daily_challenge_component(context, config)
            season = component.season
            arena_task_log.season_selected(context, season, config.season, user_logger)
            for warning in component.warnings:
                logger.warning(warning)
            logger.info(
                "竞技场组件就绪: "
                f"状态={component.status}, RIS={component.commit[:12]}, 赛季={season.season}"
            )
        except ArenaComponentError as error:
            return _stop_with_error(
                context,
                "每日挑战自动重算无法解析竞技场期数，已安全停止",
                error,
            )

        try:
            adapter, cache_store = _arena_scoring(context, config, component)
            return bool(_prepare_daily_own_score_cache(
                context,
                season=season,
                bundle_dir=component.bundle_dir,
                adapter=adapter,
                cache_store=cache_store,
                simulations=config.simulations,
                trigger="daily_option",
            ))
        except (
            ArenaReaderError,
            AdapterError,
            OwnScoreCacheError,
            ArenaChallengeFlowError,
            OSError,
            ValueError,
        ) as error:
            return _stop_with_error(
                context,
                "每日挑战自动重算己方数据失败，已安全停止",
                error,
            )


@AgentServer.custom_action("ChallengeAuto")
class ChallengeAuto(CustomAction):
    """
    自动运行挑战
    """

    @_report_unexpected_errors
    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        """执行挑战自动选择与进入流程。

        默认使用完整编成读取和本地模拟器胜率路线，同时保留 Maa
        原有的综合力、随机和固定位置选择模式。己方手动重算使用
        同一读取器和缓存协议。

        Args:
            context: MAA 任务上下文，提供控制器、识别和任务执行能力。
            argv: Maa 自定义动作运行参数；配置从本次任务解析后的节点数据读取。

        Returns:
            True 表示动作执行完毕。
        """
        del argv
        try:
            params = _resolved_challenge_params(context)
        except (TypeError, ValueError) as error:
            return _stop_with_error(context, "竞技场任务参数无效，已安全停止", error)

        mode_allowed = [
            "fixed",
            "random",
            "auto",
            "max",
            "min",
            "win_rate",
            "win_rate_recalculate_own",
        ]
        mode = params.get("mode", "win_rate")
        if mode not in mode_allowed:
            return _stop_with_error(
                context,
                f"竞技场任务模式 {mode!r} 无效，仅允许 {mode_allowed}，已安全停止",
            )
        if mode == "win_rate" and ArenaChallengeRecordStore().load_pending() is not None:
            return _stop_with_error(context, "当前竞技场对局尚未完成，未选择新对手")

        if mode == "fixed":
            index = params.get("index", 1)
            if isinstance(index, bool) or not isinstance(index, int) or index not in {0, 1, 2}:
                return _stop_with_error(
                    context,
                    "固定挑战位置无效，仅允许第一、第二或第三位，已安全停止",
                )
            logger.info(f"固定选择挑战第 {index + 1} 位")
            return _select_challenge_index(
                context,
                index=index,
                description=f"固定选择第 {index + 1} 位对手",
            )

        if mode == "random":
            index = random.choice([0, 1, 2])
            logger.info(f"随机选择挑战第 {index + 1} 位")
            return _select_challenge_index(
                context,
                index=index,
                description=f"随机选择第 {index + 1} 位对手",
            )

        if mode in {"auto", "max", "min"}:
            try:
                image = capture_challenge_frame(context)
            except ArenaCaptureError as error:
                return _stop_with_error(context, "竞技场对手页截图失败，未选择对手", error)
            detail = _challenge_rating_rows(context, image, [54, 634, 233, 447], expected_count=3)
            cancellation_for(context).check()
            if not detail.rows:
                return _stop_with_error(context, "三个对手的综合力识别失败，已安全停止")
            ratings = [result.text for result in detail.rows]
            logger.info(f"挑战评分识别结果: {ratings}")
            ratings_int: list[int] = []
            for rating in ratings:
                try:
                    ratings_int.append(int(rating))
                except ValueError:
                    ratings_int.append(-1)
            if len(ratings_int) != 3 or all(rating == -1 for rating in ratings_int):
                return _stop_with_error(context, "三个对手的综合力识别不完整，已安全停止")

            if mode == "max":
                index = ratings_int.index(max(ratings_int))
                logger.info(f"选择挑战评分最高的第 {index + 1} 位")
            elif mode == "min":
                valid = [(index, rating) for index, rating in enumerate(ratings_int) if rating >= 0]
                if not valid:
                    return _stop_with_error(context, "三个对手的综合力均不可用，已安全停止")
                index = min(valid, key=lambda item: item[1])[0]
                logger.info(f"选择挑战评分最低的第 {index + 1} 位")
            else:
                cancellation_for(context).check()
                own_detail = _challenge_rating_rows(context, image, [172, 505, 195, 69], expected_count=1)
                cancellation_for(context).check()
                if not own_detail.rows and own_detail.best is None:
                    return _stop_with_error(context, "己方综合力识别失败，已安全停止")
                try:
                    own_rating = int(own_detail.best.text)
                except (AttributeError, TypeError, ValueError) as error:
                    return _stop_with_error(context, "己方综合力不是有效整数，已安全停止", error)
                differences = [
                    abs(rating - own_rating) if rating >= 0 else float("inf")
                    for rating in ratings_int
                ]
                index = differences.index(min(differences))
                logger.info(f"自动选择挑战第 {index + 1} 位")
            return _select_challenge_index(
                context,
                index=index,
                description=f"按综合力选择第 {index + 1} 位对手",
            )

        if mode in {"win_rate", "win_rate_recalculate_own"}:
            arena_task_log.enable(context)
            try:
                config = ArenaRuntimeConfig.from_mapping(params)
            except ValueError as error:
                return _stop_with_error(context, "竞技场胜率参数无效，已安全停止", error)
            auto_recalculate_own = False
            if mode == "win_rate":
                auto_recalculate_own = params.get("auto_recalculate_own", False)
                if not isinstance(auto_recalculate_own, bool):
                    return _stop_with_error(
                        context,
                        "每日挑战的自动重算己方数据参数必须为布尔值，已安全停止",
                    )
            selection_summary = "最高期望" if config.threshold_percent is None else f"胜率门槛 {config.threshold_percent}%"
            logger.info(
                "竞技场胜率模式参数: "
                f"赛季={config.season}, {selection_summary}, 模拟次数={config.simulations}, "
                f"超时={config.timeout_seconds}s, Grade覆盖={config.grade_override}"
            )
            try:
                logger.info("正在解析本次任务的竞技场识别资料与赛程")
                component = (
                    _resolve_daily_challenge_component(context, config) if mode == "win_rate"
                    else resolve_task_component(config.bundle_dir, config.season)
                )
                season = component.season
                arena_task_log.season_selected(
                    context, season, config.season, user_logger,
                    standalone=mode == "win_rate_recalculate_own",
                )
                for warning in component.warnings:
                    logger.warning(warning)
                logger.info(
                    "竞技场组件就绪: "
                    f"状态={component.status}, RIS={component.commit[:12]}, 赛季={season.season}"
                )
            except ArenaComponentError as error:
                return _stop_with_error(
                    context,
                    "竞技场组件无法安全满足所选期数，已停止",
                    error,
                )
            logger.info(f"竞技场赛季 {season.season} 对应场地 ID: {season.stage_ids}")
            if config.season == "latest":
                logger.warning(
                    f"竞技场赛季使用 latest，当前 RIS 组件解析为第 {season.season} 期；"
                    "若与游戏当期不一致请在 UI 手动选择期数"
                )
            if season.preview:
                logger.warning(
                    "所选赛季为预览；将继续运行并保留警告，用户可在 UI 手动选择其他期数"
                )
            try:
                contest_day = contest_day_key()
                adapter, cache_store = _arena_scoring(context, config, component)
                if mode == "win_rate_recalculate_own":
                    backend = MaaArenaReaderBackend(context, season, component.bundle_dir)
                    reader = ArenaLineupReader(backend, season)
                    own_evaluation = ArenaOwnScoreService(
                        adapter,
                        simulations=config.simulations,
                        cache_store=cache_store,
                    ).calculate(reader, before_cache_save=cancellation_for(context).check)
                    own_cost_fallbacks = (
                        _log_cost_customization_fallbacks(reader, side="own")
                        if own_evaluation.status
                        in {"calculated", "adapter_failure", "cache_failure"}
                        else ()
                    )
                    _log_own_score_evaluation(
                        own_evaluation,
                        trigger="manual_task",
                        cost_customization_fallbacks=own_cost_fallbacks,
                    )
                    return _publish_status(
                        context,
                        own_score_user_status(
                            own_evaluation,
                            simulations=config.simulations,
                            location=_failure_location(backend, own_evaluation.error_detail or own_evaluation.error),
                        ),
                        log_detail=(
                            own_evaluation.error_detail or own_evaluation.error
                            if own_evaluation.status != "calculated"
                            else own_evaluation.summary_error_detail
                        ),
                    )

                prepared_own_score = own_score_cache_prepared_for_current_task(
                    cache_store, include_expired=True,
                )
                if auto_recalculate_own and not prepared_own_score:
                    logger.info(
                        "每日挑战自动重算前置未在页面稳定前命中；"
                        "正在从已确认的竞技场主界面补做一次己方读取"
                    )
                    if not _prepare_daily_own_score_cache(
                        context,
                        season=season,
                        bundle_dir=component.bundle_dir,
                        adapter=adapter,
                        cache_store=cache_store,
                        simulations=config.simulations,
                        trigger="daily_option_stable_entry_fallback",
                        expected_day=contest_day,
                    ):
                        return False
                    prepared_own_score = True

                class CachedOnlyOwnSnapshotProvider:
                    def read_own(self) -> Mapping[str, object]:
                        raise OwnScoreCacheError(
                            "daily opponent read unexpectedly requested a fresh own-team capture"
                        )

                try:
                    own_cache_evaluation, cached = prepare_own_score_cache(
                        adapter,
                        CachedOnlyOwnSnapshotProvider(),
                        cache_store,
                        season=season.season,
                        stage_ids=season.stage_ids,
                        simulations=config.simulations,
                        seed=400,
                        expected_upstream_commit=adapter.expected_upstream_commit,
                        force_recalculate=False,
                        require_prepared=prepared_own_score,
                        before_cache_save=cancellation_for(context).check,
                        validate_loadout=_own_score_cache_catalog(
                            context, component.bundle_dir,
                        ).validate_p_idol_loadout,
                    )
                except OwnScoreCacheError as error:
                    if prepared_own_score:
                        return _stop_with_error(
                            context,
                            "自动重算己方数据未能安全衔接到胜率计算，已停止",
                            error,
                        )
                    return _stop_with_error(
                        context,
                        "己方分数缓存不可复用；可在胜率选敌设置中临时启用"
                        "“每次任务重读己方”，或手动运行“重算竞技场己方总分”",
                        error,
                    )
                if own_cache_evaluation is not None:
                    _log_own_score_evaluation(
                        own_cache_evaluation,
                        trigger="cached_lineup_resimulation",
                    )
                    if own_cache_evaluation.status != "calculated":
                        return _publish_status(
                            context,
                            own_score_user_status(
                                own_cache_evaluation,
                                simulations=config.simulations,
                            ),
                            log_detail=(
                                own_cache_evaluation.error_detail
                                or own_cache_evaluation.error
                            ),
                        )
                if (cached is None and own_cache_evaluation is None and not prepared_own_score
                        and cache_store.needs_season_refresh(season.season, season.stage_ids)):
                    if contest_day_key() != contest_day:
                        return _stop_with_error(
                            context, "竞技场已跨过每日 04:00 刷新边界，未重读己方阵容，请重新运行任务",
                        )
                    arena_task_log.background(
                        context, f"第 {season.season} 期没有己方缓存，正在重读三个舞台的己方阵容",
                        user_logger,
                    )
                    cached = _prepare_daily_own_score_cache(
                        context,
                        season=season,
                        bundle_dir=component.bundle_dir,
                        adapter=adapter,
                        cache_store=cache_store,
                        simulations=config.simulations,
                        trigger="daily_cache_miss",
                        expected_day=contest_day,
                    )
                    if cached is None:
                        return False
                    prepared_own_score = True
                if cached is None:
                    return _stop_with_error(
                        context,
                        "所选期数的己方缓存不可复用；可在胜率选敌设置中启用"
                        "“每次任务重读己方”，或先手动运行“重算竞技场己方总分”"
                    )
                own_snapshot, own_score_cache = cached
                effective_grade, grade_state = resolve_cached_arena_grade(
                    cache_store,
                    None if prepared_own_score else config.grade_override,
                )
                logger.info(
                    "竞技场 Grade 已从己方缓存复用: "
                    f"有效值={effective_grade}, 来源={grade_state.source}, "
                    f"识别值={grade_state.recognized_grade}, 覆盖值={grade_state.grade_override}"
                )
                if config.threshold_percent is not None:
                    selection_summary += f"，快速选择下限 {config.lower_threshold_percent}%"
                arena_task_log.background(
                    context,
                    f"竞技场日常：Grade {effective_grade}；"
                    f"{selection_summary}；"
                    f"模拟 {config.simulations} 次，累计超时 {config.timeout_seconds} 秒；"
                    + ("本次任务已刷新己方数据" if prepared_own_score else "使用已保存的己方数据"),
                    user_logger,
                )
                if prepared_own_score and contest_day_key() != contest_day:
                    return _stop_with_error(context, "竞技场已跨过每日 04:00 刷新边界，请重新运行任务")
                backend = MaaArenaReaderBackend(
                    context,
                    season,
                    component.bundle_dir,
                    known_grade=effective_grade,
                )
                record_store = ArenaChallengeRecordStore()
                policy = None
                if config.rating_strategy != DEFAULT_RATING_STRATEGY:
                    policy = RatingStrategy(
                        config.rating_strategy, contest_day=contest_day, season=season.season, store=record_store,
                    )
                    if not policy.after_three:
                        backend.rating_strategy = policy
                reader = ArenaLineupReader(backend, season)
                provider = ProgressiveArenaService(
                    adapter,
                    threshold=config.threshold,
                    lower_threshold=config.lower_threshold,
                    simulations=config.simulations,
                    cancel_check=cancellation_for(context).check,
                )
                evaluation = provider.evaluate(reader, own_snapshot, own_score_cache=own_score_cache, allow_click=True)
                opponent_read_attempts = provider.read_attempts
            except (
                ArenaReaderError,
                AdapterError,
                OwnScoreCacheError,
                ArenaChallengeFlowError,
                OSError,
                ValueError,
            ) as error:
                return _stop_with_error(
                    context,
                    "竞技场只读编成读取或模拟初始化失败，已安全停止",
                    error,
                )
            opponent_cost_fallbacks = (
                _log_cost_customization_fallbacks(
                    reader,
                    side="opponent",
                )
                if provider.snapshot is not None
                else ()
            )
            opponent_read_summary = {
                "read_wall_seconds": (
                    None if provider.snapshot is None
                    else provider.snapshot.get("read_wall_seconds")
                ),
                "team_read_wall_seconds": [
                    opponent.get("read_wall_seconds")
                    for opponent in (
                        [] if provider.snapshot is None
                        else provider.snapshot["opponents"]
                    )
                ],
                **reader.last_read_metrics_summary(),
                "read_attempts": opponent_read_attempts,
                # Backend totals include unfinished members and earlier
                # failed attempts, which completed-member reports omit.
                "runtime_metrics_all_attempts": backend.runtime_metrics(),
            }
            logger.info(
                json.dumps(
                    {
                        "event": "arena_win_rate_evaluation",
                        **({"rating_strategy": policy.summary} if policy is not None and policy.summary else {}),
                        "executed": False,
                        "source_capture_id": (
                            None
                            if provider.snapshot is None
                            else provider.snapshot.get("capture_id")
                        ),
                        "evaluation": asdict(evaluation),
                        "provider_attempts": evaluation.attempts,
                        "opponent_read_summary": opponent_read_summary,
                        "cost_customization_fallbacks": list(opponent_cost_fallbacks),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            if (
                not evaluation.safe_to_click
                or evaluation.decision is None
                or evaluation.decision.selected_position is None
                or provider.snapshot is None
            ):
                return _publish_status(
                    context,
                    win_rate_stop_user_status(evaluation, location=_failure_location(backend, evaluation.error)),
                    log_detail=evaluation.error,
                )
            if policy is not None and policy.after_three:
                # Leave the progressive reader, early exits and quick third untouched.
                # Only a full set of estimates needs Pt from the two normal page checks.
                if policy.should_compare_three(evaluation.decision):
                    backend.rating_strategy = policy
                else:
                    policy = None
            actual_engine = (evaluation.distribution_summary or {}).get("engine")
            if policy is None or not policy.needs_preclick:
                if policy is not None:
                    user_logger.info(policy.message())
                user_logger.info(opponent_rates_message(evaluation.decision, engine=actual_engine))
            if contest_day_key() != contest_day:
                return _stop_with_error(
                    context,
                    "竞技场读取／模拟跨过了每日 04:00 刷新边界，已停止且不点击",
                )
            if not _administrator_process():
                return _stop_with_error(
                    context,
                    "实际 Maa 输入进程不是管理员权限，已停止且不点击",
                )

            source_capture_id = str(provider.snapshot["capture_id"])
            selected_position = evaluation.decision.selected_position
            if (evaluation.decision.decision_rule == HIGHEST_WIN_RATE_FALLBACK_RULE
                    and (policy is None or not policy.after_three)):
                selected_row = next(row for row in evaluation.decision.estimates if row["position"] == selected_position)
                logger.info(
                    "竞技场未有对手达到 "
                    f"{evaluation.decision.threshold * 100:.0f}% 门槛，"
                    f"按最高预测胜率选择第 {selected_position + 1} 位对手"
                    f"（胜率 {float(selected_row['win_rate']) * 100:.2f}%）"
                )
            display_run = arena_task_log.current(context)
            begun = False
            challenge_id = None

            def reserve_selection(before=None):
                nonlocal begun, challenge_id
                cancellation_for(context).check()
                decision = evaluation.decision
                if policy is not None and policy.needs_preclick:
                    # Keep the original win-rate choice if the two boards disagree.
                    decision = policy.confirm(decision, before)
                    user_logger.info(policy.message())
                    user_logger.info(opponent_rates_message(decision, engine=actual_engine))
                    if contest_day_key() != contest_day:
                        raise ArenaChallengeFlowError("contest day changed before opponent selection")
                position = decision.selected_position
                row = next((item for item in decision.estimates if item["position"] == position), None)
                challenge_id = new_challenge_id(position)
                record_store.begin(
                    {
                        "capture_id": challenge_id,
                        "source_capture_id": source_capture_id,
                        "capture_rating_points": True,
                        "start_reservation_required": True,
                        "origin_task_id": None if display_run is None else display_run.task_id,
                        "origin_run_id": None if display_run is None else display_run.run_id,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "contest_day": contest_day,
                        "season": season.season,
                        "stageIds": list(season.stage_ids),
                        "selected_position": position,
                        "selected_opponent_id": decision.selected_opponent_id,
                        "decision_rule": decision.decision_rule,
                        **({"rating_strategy": policy.summary} if policy is not None else {}),
                        "threshold": decision.threshold,
                        "lower_threshold": config.lower_threshold,
                        "selected_win_rate_known": row is not None,
                        "estimate": row,
                        "estimates": [dict(item) for item in decision.estimates],
                        "provider_attempts": evaluation.attempts,
                        "opponent_read_summary": opponent_read_summary,
                        "cost_customization_fallbacks": list(opponent_cost_fallbacks),
                    }
                )
                begun = True
                cancellation_for(context).check()
                return position

            try:
                if policy is not None and policy.needs_preclick:
                    guard = backend.select_opponent_for_challenge(selected_position, before_click=reserve_selection)
                else:
                    reserve_selection()
                    guard = backend.select_opponent_for_challenge(selected_position)
                cancellation_for(context).check()
                if contest_day_key() != contest_day:
                    raise ArenaChallengeFlowError(
                        "contest day changed after opponent selection and before start"
                    )
                rating_before = guard.get("rating_before")
                if isinstance(rating_before, Mapping):
                    try:
                        record_store.note_rating_before(challenge_id, rating_before)
                    except (ArenaChallengeFlowError, OSError) as error:
                        logger.warning(f"竞技场赛前 Pt 未记录: {error}")
            except ArenaTaskCancelled:
                if begun:
                    try:
                        # Abort validates that Start was never reserved.  A
                        # Stop must not leave an unstarted result to recover.
                        record_store.abort(challenge_id)
                    except (ArenaChallengeFlowError, OSError) as error:
                        logger.warning(f"停止后未能撤销未开战记录；保留原状态: {error}")
                raise
            except Exception as error:
                if begun:
                    record_store.abort(challenge_id)
                try:
                    backend.recover_to_arena_main(require_opponents=True)
                except Exception as recovery_error:
                    logger.error(f"挑战点击前置失败且竞技场主界面恢复失败: {recovery_error}")
                return _stop_with_error(
                    context,
                    "竞技场挑战点击前置失败，已停止且未点击开始",
                    error,
                )
            logger.info(
                json.dumps(
                    {
                        "event": "arena_challenge_selection_committed",
                        "executed": True,
                        "challenge_id": challenge_id,
                        "source_capture_id": source_capture_id,
                        "guard": guard,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return True

        return _stop_with_error(context, "竞技场任务未进入任何受支持的执行路径，已安全停止")


@AgentServer.custom_action("ArenaChallengeFailTask")
class ArenaChallengeFailTask(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        # An empty next list or StopTask completes successfully in MaaFramework.
        # Keep the exhausted recovery path failed without more input or retries.
        return False


@AgentServer.custom_action("ArenaChallengeRecordResult")
class ArenaChallengeRecordResult(ArenaChallengeRecordResultAction):
    @_report_unexpected_errors
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        return super().run(context, argv)


@AgentServer.custom_action("ArenaChallengeVerifyRefresh")
class ArenaChallengeVerifyRefresh(ArenaChallengeVerifyRefreshAction):
    @_report_unexpected_errors
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        return super().run(context, argv)


@AgentServer.custom_action("ArenaChallengeRetryCurrentBattle")
class ArenaChallengeRetryCurrentBattle(ArenaChallengeRetryCurrentBattleAction):
    @_report_unexpected_errors
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        return super().run(context, argv)


def _challenge_recognized_click(context: Context, argv: CustomAction.RunArg) -> bool:
    """Keep Maa's original recognized target without recapturing or re-OCR."""
    cancellation_for(context).check()
    result = context.run_action_direct(JActionType.Click, JClick(), argv.box)
    cancellation_for(context).check()
    return bool(result is not None and result.success)


@AgentServer.custom_action("ArenaChallengeStartOnce")
class ArenaChallengeStartOnce(CustomAction):
    @_report_unexpected_errors
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        if not _administrator_process():
            return False
        store = ArenaChallengeRecordStore()
        pending = store.load_pending()
        cancellation_for(context).check()
        if pending is None:
            # Only the original direct selectors run without a stored decision.
            # A lost win-rate record must not turn Start into an untracked click.
            mode = _resolved_challenge_params(context).get("mode", "win_rate")
            if mode not in {"fixed", "random", "auto", "max", "min"}:
                return _stop_with_error(context, "竞技场未找到本轮选敌记录，未发送开始")
        else:
            if pending.get("start_reservation_required") is not True:
                return _stop_with_error(context, "竞技场选敌记录不属于当前开战流程，未发送开始")
            owner = pending.get("origin_run_id")
            if owner is not None:
                current = arena_task_log.current(context)
                if current is None or current.run_id != owner:
                    return _stop_with_error(context, "竞技场选敌记录与当前任务不符，未发送开始")
            if pending.get("contest_day") != contest_day_key():
                return _stop_with_error(context, "竞技场选敌后游戏日已变化或无法核对，未发送开始")
            try:
                # Persist before sending: a lost response cannot rearm Start.
                cancellation_for(context).check()
                store.mark_battle_started(str(pending.get("capture_id", "")))
                if pending["contest_day"] != contest_day_key():
                    # Do not rearm a persisted reservation at the day boundary.
                    return _stop_with_error(context, "竞技场登记开战时游戏日已变化，未发送开始")
                arena_task_log.start_reserved(pending)
            except (ArenaChallengeFlowError, OSError) as error:
                return _stop_with_error(context, "当前对局已发送开始或无法登记，未重复挑战", error)
        return _challenge_recognized_click(context, argv)


@AgentServer.custom_action("ArenaChallengeConfirmBattleAndSkip")
class ArenaChallengeConfirmBattleAndSkip(CustomAction):
    @_report_unexpected_errors
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        if not _administrator_process():
            return False
        store = ArenaChallengeRecordStore()
        pending = store.load_pending()
        if pending is not None:
            cancellation_for(context).check()
            capture_id = str(pending.get("capture_id", ""))
            # The original Skip recognition proves the battle page. Reuse its
            # current frame/box and keep exactly the original single click.
            store.confirm_battle_started(capture_id, evidence={
                "battle_entered": True,
                "source": "ChallengeSkip",
            })
            state = arena_task_log.current(context)
            if state is None or pending.get("origin_run_id") == state.run_id:
                arena_task_log.battle_started(context, capture_id)
        return _challenge_recognized_click(context, argv)


@AgentServer.custom_action("ArenaChallengeLeaveResult")
class ArenaChallengeLeaveResult(CustomAction):
    @_report_unexpected_errors
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        if not _administrator_process():
            return False
        restore_challenge_action_next(context, argv)
        store = ArenaChallengeRecordStore()
        pending = store.load_pending()
        on_error_page = getattr(argv, "node_name", "") == "ChallengeError"
        if on_error_page:
            state = arena_task_log.current(context)
            if pending is not None and (state is None or pending.get("origin_run_id") != state.run_id):
                return _stop_with_error(context, "当前竞技场任务无法确认该结算页面的对局归属")
            if pending is None and _resolved_challenge_params(context).get("mode", "win_rate") == "win_rate":
                return _stop_with_error(context, "当前竞技场任务没有可恢复的结算记录")
        if pending is not None:
            if not challenge_result_saved(store):
                if on_error_page and pending.get("start_reservation_required") is True and not pending.get("battle_started"):
                    return _stop_with_error(context, "当前竞技场对局尚未开始，未处理该结算页面")
                if recover_skipped_challenge_result(context, argv, store=store):
                    return True
                return _stop_with_error(context, "竞技场结果尚未保存，保留当前页面继续结果恢复")
            if on_error_page:
                return finish_current_challenge_return(context, store)
            if getattr(argv, "node_name", "") == "ChallengeFinish":
                best = getattr(getattr(argv, "reco_detail", None), "best_result", None)
                detail = getattr(best, "detail", None)
                if isinstance(detail, Mapping) and detail.get("capture_id") == pending.get("capture_id"):
                    rating_reward = detail.get("rating_reward")
                    if isinstance(rating_reward, Mapping):
                        try:
                            store.note_rating_reward(pending["capture_id"], rating_reward)
                        except (ArenaChallengeFlowError, OSError) as error:
                            logger.warning(f"竞技场结算 Pt 未记录: {error}")
        return _challenge_recognized_click(context, argv)
