"""Reusable Maa actions for one arena result and post-finish verification."""

from __future__ import annotations

import re
import json
import time
import ctypes
from types import SimpleNamespace
from datetime import datetime, timezone

from utils import logger as user_logger
from maa.context import Context
from maa.custom_action import CustomAction

from agent.live_decision.simd_ocr import without_vulkan_cold_wait
from agent.live_decision.ocr_nodes import OcrRows, read_ocr_node

from .reader import ArenaPageState, classify_arena_page
from .recovery import ARENA_LOADING_TEXT, error_retry_box
from .task_log import arena_task_log, diagnostic_logger, report_action_failure
from .cancellation import cancellation_for
from .rating_points import (
    rating_reward_roi,
    read_arena_rating,
    read_rating_reward,
    arena_rating_header_roi,
)
from .challenge_flow import (
    CHALLENGE_LIFECYCLE_INTENT,
    ArenaChallengeFlowError,
    ArenaChallengeRecordStore,
    contest_day_key,
    battle_outcome_tap_box,
    classify_post_challenge_page,
    result_observations_complete,
    recover_battle_outcome_result,
    serialise_result_observations,
)

logger = diagnostic_logger(user_logger)

_START_TRANSITION_NODES = frozenset({
    "ChallengeRetryAfterStart", "ChallengeRetryBeforeSkip",
})


def _show_saved_result(context, capture_id, store, result=None, *, result_path=None):
    state = arena_task_log.current(context)
    if state is None or state.results.get(capture_id) not in (None, "UNKNOWN"):
        return
    try:
        if result is None:
            path = result_path if result_path is not None else store.recorded_result_path(capture_id)
            if path is None:
                return
            result = json.loads(path.read_text(encoding="utf-8"))["result"]
        arena_task_log.result_saved(context, capture_id, result, user_logger)
    except Exception as error:
        logger.warning(f"Could not display the saved arena result: {error}")


def _show_resumed_return(context, capture_id, store, path):
    """Reflect a completed child pipeline in its original parent task only."""
    if arena_task_log.current(context) is None:
        return
    try:
        if path is None:
            return
        record = store._load_result(path)
        store._require_result_capture_id(record, capture_id)
        if record["lifecycle"]["state"] not in {"FINISHED", "RECOVERED_FINISHED"}:
            return
        _show_saved_result(context, capture_id, store, record["result"])
        arena_task_log.returned(context, capture_id, exhausted=record["return_verification"]["evidence"].get("daily_attempts_exhausted", False))
    except Exception:
        logger.exception("竞技场已恢复对局的摘要生成失败")


def _administrator_process() -> bool:
    return bool(ctypes.windll.shell32.IsUserAnAdmin())


def _capture(context: Context):
    cancellation_for(context).check()
    image = context.tasker.controller.post_screencap().wait().get()
    cancellation_for(context).check()
    return image


def _post_click(context, *args, **kwargs):
    cancellation_for(context).check()
    return context.tasker.controller.post_click(*args, **kwargs)


def _full_ocr(context: Context, image, *, accept):
    cancellation_for(context).check()

    def accept_simd(rows):
        cancellation_for(context).check()
        return accept(rows)

    observed = read_ocr_node(
        context, image, "ArenaReaderOCR",
        override={"recognition": "OCR", "expected": r".+", "order_by": "Vertical"},
        all_results=True, accept=accept_simd, prefer_gpu=True,
    )
    cancellation_for(context).check()
    return observed.rows


def _rating_ocr(context, image, roi):
    cancellation_for(context).check()
    rows = read_ocr_node(
        context, image, "ArenaReaderOCR",
        override={"recognition": "OCR", "expected": r".+", "roi": list(roi), "order_by": "Vertical"},
        all_results=True, order="native",
    ).rows
    cancellation_for(context).check()
    return rows


def observe_finish_rating(context, image, rows=()):
    """Read on a recognized reward frame, with at most one optional OCR call."""
    height, width = image.shape[:2]
    if not rows:
        rows = _rating_ocr(context, image, rating_reward_roi(width, height))
    return read_rating_reward(rows, width=width, height=height)


def _add_return_rating(context, image, rows, pending, evidence):
    before = pending.get("rating_before")
    day = contest_day_key()
    if not (
        before and before.get("total") is not None and before.get("attempts") is not None
        and before.get("season_end") and pending.get("contest_day") == day
        and hasattr(image, "shape")
    ):
        return
    try:
        height, width = image.shape[:2]
        if not rows and pending.get("rating_reward") is not None:
            return
        if not rows:
            rows = _rating_ocr(context, image, arena_rating_header_roi(width, height))
        observation = read_arena_rating(rows, width=width, height=height)
        if observation["total"] is not None and contest_day_key() == day:
            evidence["rating_after"] = observation
            evidence["rating_contest_day"] = day
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        logger.debug(f"竞技场回场 Pt 观察缺失: {error}")


def _result_rows_ready(rows):
    return (
        _connection_pending(rows)
        or _communication_retry_box(rows) is not None
        or result_observations_complete(serialise_result_observations(rows))
    )


def challenge_result_saved(store: ArenaChallengeRecordStore | None = None) -> bool:
    """Gate result-leaving input on durable, capture-bound winner evidence."""

    store = ArenaChallengeRecordStore() if store is None else store
    pending = store.load_pending()
    return bool(
        pending is not None
        and store.recorded_result_path(str(pending.get("capture_id", ""))) is not None
    )


def _communication_retry_box(rows):
    return error_retry_box(rows)


def _pending_entry_page(rows, frame_size=(720, 1280)):
    """Recognize navigation destinations, never infer a completed battle."""
    height = frame_size[1]
    matches = lambda pattern: tuple(
        row for row in rows if re.fullmatch(pattern, str(getattr(row, "text", "")).strip())
    )
    home, contest = matches(r"ホーム"), matches(r"コンテスト")
    if (len(home) == len(contest) == len(matches(r"活動費")) == len(matches(r"ミッション")) == 1
            and home[0].box[1] > height * .85 and contest[0].box[1] > height * .85):
        return "home"
    if len(matches(r"[RＲ]?[PＰ]\s*ランキング")) == len(matches(r"レ[ー-]ト\s*Pt(?:\s*[0-9]+)?")) == 1:
        return "activity_hub"
    return None


def _connection_pending(rows):
    return any(re.fullmatch(r"(?:CONNECTING|通信中)[.．…・·]*", re.sub(
        r"\s+", "", str(getattr(row, "text", "")),
    ), re.IGNORECASE) for row in rows)


def _same_start_preview(rows):
    texts = tuple(str(getattr(row, "text", "")).strip() for row in rows)
    return (sum(text == "挑戦開始" for text in texts) == 1
            and sum(re.fullmatch(r"ステージ\s*[123]", text) is not None for text in texts) == 3
            and sum(text == "サポートボーナス" for text in texts) == 1)


def _challenge_progress_rows_ready(rows, frame_size):
    return (
        _result_rows_ready(rows)
        or _same_start_preview(rows)
        or battle_outcome_tap_box(rows, frame_size=frame_size) is not None
        or any(str(getattr(row, "text", "")).strip() == "レート報酬" for row in rows)
    )


def _read_challenge_progress(context, image):
    height, width = getattr(image, "shape", (1280, 720))[:2]
    return _full_ocr(context, image, accept=lambda rows: _challenge_progress_rows_ready(rows, (width, height)))


def _ready_battle_control(context, image):
    for recognition in ("ChallengeReady", "ChallengeSkip"):
        cancellation_for(context).check()
        detail = context.run_recognition(recognition, image)
        cancellation_for(context).check()
        results = () if not detail or not detail.hit else tuple(detail.filtered_results or detail.all_results or ())
        if len(results) == 1:
            return True
    return False


def _continue_ready_battle(context, argv, image):
    """Use the original battle controls; this continuation can never send Start."""
    name = getattr(argv, "node_name", None)
    if not name or not _ready_battle_control(context, image):
        return False
    next_node = "ChallengeSkip"
    if context.override_next(name, [next_node]) is False:
        raise ArenaChallengeFlowError("could not continue the observed battle controls")
    return True


def _wait_started_connection(context, argv, store, pending, image, rows):
    """A native recognition timeout hands off here, without ending a connection.

    Only a positively observed connection starts this wait. Its unchanged
    preview retains ownership; an empty OCR observation gets a bounded recheck.
    It neither spends nor renews the result/winner budgets and sends no input.
    """
    if not pending.get("battle_started"):
        return image, rows, False
    capture_id = str(pending["capture_id"])
    started = None
    empty_observations = 0
    while True:
        cancellation_for(context).check()
        current = store.load_pending()
        if current is None or current.get("capture_id") != capture_id:
            raise ArenaChallengeFlowError("connection observation no longer belongs to the pending battle")
        # A retry dialog may leave the underlying battle controls visible.
        if (_communication_retry_box(rows) is not None
                or any("エラー" in str(getattr(row, "text", "")) for row in rows)):
            return image, rows, False
        if _continue_ready_battle(context, argv, image):
            return image, rows, True
        shape = getattr(image, "shape", (1280, 720))
        if (_pending_entry_page(rows, (shape[1], shape[0]))
                or battle_outcome_tap_box(rows, frame_size=(shape[1], shape[0])) is not None):
            return image, rows, False
        connecting = _connection_pending(rows)
        if connecting or started is not None:
            # An old CONNECTING label cannot override an arrived result/reward
            # page. These are observations only, never result-leaving inputs.
            for recognition in ("ArenaReaderOpponentCards", "ArenaChallengeFormalResultPage", "ChallengeFinishButton", "CloseButton"):
                cancellation_for(context).check()
                detail = context.run_recognition(recognition, image)
                cancellation_for(context).check()
                results = () if not detail or not detail.hit else tuple(detail.filtered_results or detail.all_results or ())
                required = 3 if recognition == "ArenaReaderOpponentCards" else 1
                if len(results) == required:
                    return image, rows, False
        if started is not None and not connecting and not rows:
            empty_observations += 1
            if empty_observations >= 3:
                return image, rows, False
        else:
            empty_observations = 0
        if not connecting and not (started is not None and (not rows or _same_start_preview(rows))):
            return image, rows, False
        if started is None:
            started = time.monotonic()
            user_logger.info("竞技场仍在连接中，正在等待游戏响应；可手动停止任务")
        # Polling is paced; Stop remains responsive between screenshots/OCR.
        for _ in range(10):
            cancellation_for(context).check()
            time.sleep(.1)
        image = _capture(context)
        rows = _read_challenge_progress(context, image)


def recognize_pending_outcome(context, image, store=None):
    """Observe the normal intermediate result page without input or budget writes."""
    cancellation_for(context).check()
    store = ArenaChallengeRecordStore() if store is None else store
    pending = store.load_pending()
    if (pending is None or not pending.get("battle_started")
            or pending.get("lifecycle_state") != CHALLENGE_LIFECYCLE_INTENT):
        return None
    capture_id = str(pending["capture_id"])
    if store.recorded_result_path(capture_id) is not None:
        return None
    shape = getattr(image, "shape", (1280, 720))
    frame_size = (shape[1], shape[0])
    rows = _full_ocr(context, image, accept=lambda rows: battle_outcome_tap_box(rows, frame_size=frame_size) is not None)
    box = battle_outcome_tap_box(rows, frame_size=frame_size)
    if box is not None:
        logger.info(json.dumps({
            "event": "arena_challenge_outcome_page_ready", "capture_id": capture_id,
            "extra_captures": 0, "tap_box": list(box),
        }, ensure_ascii=False, sort_keys=True))
    return None if box is None else {"box": box, "capture_id": capture_id}


def _require_outcome_recognition_capture(argv, pending):
    """Bind the normal continuation to the challenge seen by its recognizer."""
    result = getattr(getattr(argv, "reco_detail", None), "best_result", None)
    detail = getattr(result, "detail", None)
    if isinstance(detail, str):
        try:
            detail = json.loads(detail)
        except ValueError:
            detail = None
    if (not isinstance(detail, dict) or detail.get("capture_id") != pending.get("capture_id")
            or not pending.get("battle_started")
            or pending.get("lifecycle_state") != CHALLENGE_LIFECYCLE_INTENT):
        raise ArenaChallengeFlowError("outcome continuation no longer belongs to the recognized battle")


_DEFAULT_ACTION_NEXT = {
    "ChallengeError": [],
    "ChallengeResultRecord": ["ChallengeNext"],
    "ChallengeNext": ["ChallengeFinish"],
    "ChallengeFinish": ["ChallengeVerifyRefresh"],
    "ChallengeResumeNext": ["ChallengeResumeVerify"],
    "ChallengeRetryAfterStart": ["ChallengeReady", "[JumpBack]ChallengeUnformation"],
    "ChallengeRetryBeforeSkip": ["ChallengeSkip"],
    "ChallengeRetryBeforeResult": ["ChallengeResultRecord", "ChallengeSkip", "ChallengeOutcomeContinue"],
    "ChallengeOutcomeContinue": ["ChallengeResultRecord"],
    "ChallengeRetryBeforeFinish": ["ChallengeFinish"],
}


def restore_challenge_action_next(context, argv):
    """A prior round's recovery route must not replace this round's normal route."""
    name = getattr(argv, "node_name", None)
    override = getattr(context, "override_next", None)
    if name in _DEFAULT_ACTION_NEXT and callable(override):
        cancellation_for(context).check()
        if override(name, list(_DEFAULT_ACTION_NEXT[name])) is False:
            raise ArenaChallengeFlowError("could not restore the challenge continuation")


def _confirm_observed_battle(context, store, pending, *, source):
    """A post-battle page verifies consumption, but does not reassign old battles."""
    if not pending.get("battle_started"):
        return
    capture_id = str(pending.get("capture_id", ""))
    if store.recorded_result_path(capture_id) is not None:
        return
    store.confirm_battle_started(capture_id, evidence={"battle_entered": True, "source": source})
    state = arena_task_log.current(context)
    if state is not None and pending.get("origin_run_id") == state.run_id:
        arena_task_log.battle_started(context, capture_id)


def recover_skipped_challenge_result(
    context, argv=None, *, store=None, image=None, rows=None, allow_result_page=False,
) -> bool:
    """Use a failed observation to recognize a skipped result and continue locally."""
    store = ArenaChallengeRecordStore() if store is None else store
    pending = store.load_pending()
    if pending is None:
        return False
    capture_id = str(pending.get("capture_id", ""))
    image = _capture(context) if image is None else image
    rows = _read_challenge_progress(context, image) if rows is None else rows
    texts = tuple(str(getattr(row, "text", "")).strip() for row in rows)
    # Communication dialogs and the intermediate TAP page keep their own retry.
    shape = getattr(image, "shape", (1280, 720))
    if (_communication_retry_box(rows) is not None
            or any("エラー" in text or "通信中" in text for text in texts)
            or battle_outcome_tap_box(rows, frame_size=(shape[1], shape[0])) is not None):
        return False

    def matches(name, **kwargs):
        cancellation_for(context).check()
        detail = context.run_recognition(name, image, **kwargs)
        cancellation_for(context).check()
        return () if not detail or not detail.hit else tuple(detail.filtered_results or detail.all_results or ())

    opponents = matches("ArenaReaderOpponentCards")
    close = matches("CloseButton")
    finish = matches("ChallengeFinish", pipeline_override={"ChallengeFinish": {
        "recognition": "TemplateMatch", "template": "challenge_finish.png",
        "roi": [0, 980, 720, 300], "threshold": 0.95, "order_by": "Score",
    }})
    exhausted = classify_arena_page(
        rehearsal_count=sum(text == "リハーサル" for text in texts),
        opponent_count=len(opponents),
        stage_label_count=sum(re.fullmatch(r"ステージ\s*[123]", text) is not None for text in texts),
        stage_total_count=sum(text == "総合力" for text in texts),
        exhausted_notice_count=sum(text == "本日の挑戦権を消費しました" for text in texts),
    ) is ArenaPageState.OPPONENTS_UNAVAILABLE
    state = classify_post_challenge_page(
        opponent_count=len(opponents), close_count=len(close), ocr_texts=texts,
        reward_close_clicks=0, finish_count=len(finish), finish_resend_clicks=0,
        finish_resend_authorized=True, arena_main_exhausted=exhausted,
    )
    page = {"RETURNED": "arena", "RESEND_FINISH": "finish", "CLOSE_REWARD": "reward"}.get(state)
    if page is None and allow_result_page and not (opponents or close or finish):
        if matches("ArenaChallengeFormalResultPage"):
            page = "result"
    if page is None:
        return False
    evidence = {
        "result_unavailable_verified": True, "post_battle_page": page,
        "arena_return_verified": page == "arena", "opponent_count": len(opponents),
        "daily_attempts_exhausted": exhausted,
        "arena_page_state": (ArenaPageState.OPPONENTS_UNAVAILABLE.value if exhausted
                             else ArenaPageState.READY.value if page == "arena"
                             else ArenaPageState.AMBIGUOUS.value),
        "source": getattr(argv, "node_name", None) or "pending_result_probe",
    }
    cancellation_for(context).check()
    if page != "arena":
        _confirm_observed_battle(context, store, pending, source=f"post_battle_{page}")
    candidate = store.recoverable_pending_result(capture_id)
    if candidate is not None:
        if not ArenaChallengeRecordResultAction(store)._save(capture_id, candidate, context=context):
            raise ArenaChallengeFlowError("confirmed result could not be saved")
        path = store.recorded_result_path(capture_id)
    else:
        path = store.complete_unknown_result(capture_id, evidence=evidence)
    _show_saved_result(context, capture_id, store, result_path=path)
    if page == "arena":
        _add_return_rating(context, image, rows, pending, evidence)
        store.complete_return(capture_id, evidence=evidence)
        arena_task_log.returned(context, capture_id, exhausted=exhausted)
    name = getattr(argv, "node_name", None)
    override = getattr(context, "override_next", None)
    if name == "ChallengeError":
        # This is a JumpBack leaf. Starting another Selector loop would leave
        # its original parent on the stack and run that parent a second time.
        if not callable(override) or override(name, []) is False:
            raise ArenaChallengeFlowError("could not restore the challenge recovery leaf")
        if page in {"finish", "reward"} and not finish_current_challenge_return(context, store):
            raise ArenaChallengeFlowError("post-battle return recovery did not finish")
    elif name and (page != "result" or name.startswith("ChallengeRetry")):
        child = "Resume" in name
        if page == "result":
            next_nodes = ["ChallengeResumeNext" if child else "ChallengeNext"]
        elif page == "arena":
            next_nodes = [] if child else ["ChallengeSelector"]
        else:
            next_nodes = ["ChallengeResumeVerify" if child else "ChallengeVerifyRefresh"]
        if not callable(override) or override(name, next_nodes) is False:
            raise ArenaChallengeFlowError("could not route the recovered challenge page")
    logger.info(json.dumps({
        "event": "arena_challenge_result_unavailable_recovered", "capture_id": capture_id,
        "result_path": str(path), **evidence,
    }, ensure_ascii=False, sort_keys=True))
    return True


def _retry_communication(context, store, capture_id: str, box) -> bool:
    if not store.reserve_communication_retry(capture_id):
        raise ArenaChallengeFlowError("communication retry budget exhausted")
    click = _post_click(context, box[0] + box[2] // 2, box[1] + box[3] // 2).wait()
    if not click.status.succeeded:
        raise ArenaChallengeFlowError("communication retry click failed")
    logger.info(json.dumps({
        "event": "arena_challenge_communication_retry", "capture_id": capture_id,
        "communication_retries": 1,
    }, ensure_ascii=False, sort_keys=True))
    return True


def _advance_battle_outcome(context, store, capture_id: str, box, *, rows=(), frame_size=(720, 1280)) -> bool:
    result = recover_battle_outcome_result(rows, frame_size=frame_size)
    if result is not None:
        pending = store._pending_for_capture(capture_id)
        result.update({"recorded_at": datetime.now(timezone.utc).isoformat(),
                       "contest_day": pending.get("contest_day", contest_day_key())})
        store.retain_outcome_result(capture_id, result)
    if not store.reserve_outcome_tap(capture_id):
        return False
    started = time.monotonic()
    succeeded = False
    try:
        click = _post_click(context, box[0] + box[2] // 2, box[1] + box[3] // 2).wait()
        succeeded = bool(click.status.succeeded)
        if not succeeded:
            raise ArenaChallengeFlowError("outcome TAP click failed")
        return True
    finally:
        logger.info(json.dumps({
            "event": "arena_challenge_outcome_tap", "capture_id": capture_id,
            "outcome_taps": 1, "tap_box": list(box), "succeeded": succeeded,
            "extra_captures": 0, "extra_ocr": 0, "extra_clicks": 1,
            "wall_seconds": round(time.monotonic() - started, 6),
        }, ensure_ascii=False, sort_keys=True))


def _result_wait_communication_box(node):
    recognition = node.recognition
    if recognition is None or not recognition.hit:
        return None
    if getattr(recognition, "algorithm", None) == "Custom":
        box = tuple(recognition.box or ())
        return box if len(box) == 4 and min(box[:2]) >= 0 and min(box[2:]) > 0 else None
    # The lightweight heading match and the dialog OCR share the native wait
    # frame. Use the latter's original boxes to require a unique control.
    sub_results = getattr(recognition.best_result, "sub_results", ())
    if sub_results:
        recognition = sub_results[-1]
    if not recognition.hit or recognition.algorithm != "OCR":
        return None
    return _communication_retry_box(recognition.all_results or recognition.filtered_results or ())


def recognize_result_communication(context, image):
    native_box = None

    def read_native():
        nonlocal native_box
        detail = context.run_recognition("ArenaChallengeResultCommunicationMaa", image)
        native_box = _result_wait_communication_box(SimpleNamespace(recognition=detail))
        return OcrRows(())

    def retry_box(rows):
        # The fallback verifies the original two native ROIs. SIMD must
        # corroborate the dialog and its control in the same lower region.
        height, width = image.shape[:2]
        dialog = tuple(row for row in rows if row.score >= 0.3 and row.box[1] >= height * 680 / 1280)
        headings = [
            row for row in dialog
            if re.fullmatch(r"(?:通信エラ[ー一]?|通信中にエラーが発生しました|アセット取得に失敗)", row.text.strip())
            and width * 20 / 720 <= row.box[0] < width * 420 / 720
            and height * 690 / 1280 <= row.box[1] < height * 1025 / 1280
        ]
        if not headings:
            return None
        box = _communication_retry_box(dialog)
        if box is None:
            return None
        x, y, w, h = box
        if not (0 <= x < x + w <= width
                and max(row.box[1] + row.box[3] for row in headings) <= y < y + h <= height * 1253 / 1280):
            return None
        return box

    observed = read_ocr_node(
        context, image, "ArenaReaderOCR", all_results=True, accept=lambda rows: retry_box(rows) is not None,
        prefer_gpu=True, native_read=read_native,
    )
    return retry_box(observed.rows) if observed.rows else native_box


def _await_formal_result(context, store, capture_id: str, *, argv=None) -> bool:
    """Wait on the original result template before spending any winner frame."""
    started = time.monotonic()
    remaining = store.begin_result_page_wait(capture_id)["remaining_seconds"]
    if remaining <= 0:
        raise ArenaChallengeFlowError("result page wait budget exhausted")
    formal_node = "ArenaChallengeFormalResultPage"
    communication_node = "ArenaChallengeResultCommunication"
    get_node_detail = getattr(context.tasker, "get_node_detail", None)
    budget = store._recovery_budget(store._pending_for_capture(capture_id))
    watch_communication = callable(get_node_detail) and budget["communication_retries"] == 0
    succeeded = False
    while remaining > 0:
        # Both native wait leaves only observe the current page. The formal
        # template gets first refusal and neither leaf can send input.
        timeout = max(1, int(remaining * 1000))
        next_nodes = [formal_node, communication_node] if watch_communication else [formal_node]
        cancellation_for(context).check()
        task = context.run_task("ArenaChallengeAwaitFormalResult", pipeline_override={
            "ArenaChallengeAwaitFormalResult": {"timeout": timeout, "next": next_nodes},
            formal_node: {"timeout": timeout},
        })
        cancellation_for(context).check()
        try:
            remaining = store.begin_result_page_wait(capture_id)["remaining_seconds"]
        except ArenaChallengeFlowError:
            pending = store.load_pending()
            if pending is None or store._remaining_winner_seconds(pending, datetime.now(timezone.utc)) != 0:
                raise
            remaining = 0
        if not (task and task.status.succeeded and remaining > 0):
            break
        if not watch_communication:
            succeeded = True
            break
        node_ids = getattr(task, "node_id_list", ())
        node = get_node_detail(node_ids[-1]) if node_ids else None
        cancellation_for(context).check()
        if node is None or not node.completed:
            break
        if node.name == formal_node:
            succeeded = True
            break
        if node.name != communication_node:
            break
        box = _result_wait_communication_box(node)
        remaining = store.begin_result_page_wait(capture_id)["remaining_seconds"]
        if box is not None and remaining > 0:
            _retry_communication(context, store, capture_id, box)
            watch_communication = False
            remaining = store.begin_result_page_wait(capture_id)["remaining_seconds"]
        elif remaining > 0:
            # Unconfirmed OCR may clear while the dialog is rendering.
            time.sleep(min(0.25, remaining))
            cancellation_for(context).check()
            remaining = store.begin_result_page_wait(capture_id)["remaining_seconds"]
    logger.info(json.dumps({
        "event": "arena_challenge_result_page_wait", "capture_id": capture_id,
        "succeeded": succeeded, "remaining_seconds": remaining,
        "wall_seconds": round(time.monotonic() - started, 6),
        "winner_frames_consumed": 0,
    }, ensure_ascii=False, sort_keys=True))
    if succeeded and remaining > 0:
        return True
    # The nested template wait exposes no reusable source image. One failed-
    # wait probe handles a result skipped while that wait was in flight.
    pending = store.load_pending()
    exhausted = pending is not None and store._remaining_winner_seconds(pending, datetime.now(timezone.utc)) == 0
    return recover_skipped_challenge_result(context, argv, store=store, allow_result_page=exhausted)


class ArenaChallengeRecordResultAction(CustomAction):
    """Save independent winner evidence before its result-page button is clicked."""

    def __init__(self, record_store: ArenaChallengeRecordStore | None = None) -> None:
        super().__init__()
        self._record_store = ArenaChallengeRecordStore() if record_store is None else record_store

    def _save(self, capture_id: str, result: dict, *, context=None) -> bool:
        store = self._record_store
        _confirm_observed_battle(context, store, store._pending_for_capture(capture_id), source="complete_result")
        unrecorded_failures = 0
        while True:
            if store.recorded_result_path(capture_id) is not None:
                _show_saved_result(context, capture_id, store)
                return True
            previous_attempts = store._recovery_budget(store._pending_for_capture(capture_id))["save_attempts"]
            try:
                reserved = store.reserve_result_save(
                    capture_id, result, unrecorded_failures=unrecorded_failures,
                )
            except (ArenaChallengeFlowError, OSError) as error:
                logger.error(f"竞技场结果保存预算写入失败，复用同帧结果重试一次: {error}")
                current_attempts = store._recovery_budget(store._pending_for_capture(capture_id))["save_attempts"]
                unrecorded_failures += int(current_attempts == previous_attempts)
                if max(previous_attempts, current_attempts) + unrecorded_failures >= 2:
                    return False
                continue
            if not reserved:
                return False
            unrecorded_failures = 0
            try:
                path = store.complete_idempotent(capture_id, result)
            except (ArenaChallengeFlowError, OSError) as error:
                logger.error(f"竞技场结果保存失败，保留同帧结果并按原预算重试: {error}")
                continue
            logger.info(json.dumps({
                "event": "arena_challenge_result_recorded",
                "result_path": str(path), "result": result,
            }, ensure_ascii=False, sort_keys=True))
            _show_saved_result(context, capture_id, store, result)
            return True

    @report_action_failure("竞技场结果尚未完整保存，任务已中断", user_logger)
    @without_vulkan_cold_wait()
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            restore_challenge_action_next(context, argv)
            if not _administrator_process():
                raise ArenaChallengeFlowError("Maa result process is not elevated")
            store = self._record_store
            pending = store.load_pending()
            if pending is None:
                raise ArenaChallengeFlowError("result page has no pending challenge")
            capture_id = str(pending.get("capture_id", ""))
            if store.recorded_result_path(capture_id) is not None:
                _show_saved_result(context, capture_id, store)
                return True
            result = store.recoverable_pending_result(capture_id)
            if result is not None:
                return self._save(capture_id, result, context=context)
            retry_deadline = None
            image, rows = None, ()
            while retry_deadline is None or time.monotonic() < retry_deadline:
                if not store.reserve_result_frame(capture_id):
                    break
                try:
                    image = _capture(context)
                    rows = _full_ocr(context, image, accept=_result_rows_ready)
                    result = serialise_result_observations(rows)
                except Exception as error:
                    image, rows = None, ()
                    result = {"ocr_observations": [], "observation_error": type(error).__name__}
                result.update({
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                    "contest_day": pending.get("contest_day", contest_day_key()),
                })
                if result_observations_complete(result):
                    return self._save(capture_id, result, context=context)
                store.note_incomplete_result(result, capture_id=capture_id)
                if image is not None and recover_skipped_challenge_result(
                    context, argv, store=store, image=image, rows=rows,
                ):
                    return True
                if retry_deadline is None:
                    retry_deadline = time.monotonic() + 2.0
            if image is not None and recover_skipped_challenge_result(
                context, argv, store=store, image=image, rows=rows, allow_result_page=True,
            ):
                return True
            raise ArenaChallengeFlowError("result winner recovery budget exhausted")
        except Exception as error:
            logger.error(f"竞技场结果未保存；保留原结果页并停止离页及下一次挑战: {error}")
        return False


def finish_current_challenge_return(context: Context, store: ArenaChallengeRecordStore) -> bool:
    """Finish return for a recorded round belonging to the current task."""
    try:
        pending = store.load_pending()
        state = arena_task_log.current(context)
        if pending is None or (state is not None and pending.get("origin_run_id") != state.run_id):
            return False
        if not _administrator_process():
            return False
        capture_id = pending["capture_id"]
        result_path = store.recorded_result_path(capture_id)
        if result_path is None:
            return False
        if store._finished_result_path(capture_id) is not None:
            store._clear_completed_pending()
            return True
        verification = pending.get("return_verification", {})
        if (
            verification.get("status") == "verified"
            and verification.get("evidence_origin") == "product"
            and isinstance(verification.get("evidence"), dict)
        ):
            path = store.complete_return(capture_id, evidence=verification["evidence"])
            _show_resumed_return(context, capture_id, store, path)
            return True
        cancellation_for(context).check()
        task = context.run_task("ArenaChallengeResumeReturn")
        cancellation_for(context).check()
        if not task or not task.status.succeeded or store.load_pending() is not None:
            return False
        _show_resumed_return(context, capture_id, store, result_path)
        return True
    except Exception as error:
        logger.error(f"Arena return for the current challenge failed: {error}")
        return False


class ArenaChallengeRetryCurrentBattleAction(CustomAction):
    """Recover a proven dialog; an outcome TAP must finish the page wait first."""

    def __init__(self, record_store: ArenaChallengeRecordStore | None = None) -> None:
        super().__init__()
        self._record_store = ArenaChallengeRecordStore() if record_store is None else record_store

    @report_action_failure("竞技场当前对局未能继续，自动恢复未完成", user_logger)
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            restore_challenge_action_next(context, argv)
            if not _administrator_process():
                raise ArenaChallengeFlowError("Maa retry process is not elevated")
            pending = self._record_store.load_pending()
            if pending is None:
                raise ArenaChallengeFlowError("communication retry has no pending challenge")
            if getattr(argv, "node_name", None) == "ChallengeOutcomeContinue":
                _require_outcome_recognition_capture(argv, pending)
            capture_id = str(pending.get("capture_id", ""))
            unresolved = self._record_store.recorded_result_path(capture_id) is None
            if getattr(argv, "node_name", None) == "ChallengeOutcomeContinue" and not unresolved:
                raise ArenaChallengeFlowError("recorded battle cannot use the normal outcome continuation")
            image = _capture(context)
            rows = _read_challenge_progress(context, image)
            start_transition = getattr(argv, "node_name", None) in _START_TRANSITION_NODES
            if start_transition:
                image, rows, continued = _wait_started_connection(
                    context, argv, self._record_store, pending, image, rows,
                )
                if continued:
                    return True
            shape = getattr(image, "shape", (1280, 720))
            tap = battle_outcome_tap_box(rows, frame_size=(shape[1], shape[0]))
            box = _communication_retry_box(rows)
            if tap is None and box is None:
                if recover_skipped_challenge_result(
                    context, argv, store=self._record_store, image=image, rows=rows,
                    allow_result_page=(unresolved and self._record_store._remaining_winner_seconds(
                        pending, datetime.now(timezone.utc),
                    ) == 0),
                ):
                    return True
                cancellation_for(context).check()
                formal = context.run_recognition("ArenaChallengeFormalResultPage", image)
                cancellation_for(context).check()
                if formal and formal.hit:
                    name = getattr(argv, "node_name", None)
                    if name:
                        next_node = "ChallengeResultRecord" if unresolved else (
                            "ChallengeResumeNext" if "Resume" in name else "ChallengeNext"
                        )
                        if context.override_next(name, [next_node]) is False:
                            raise ArenaChallengeFlowError("could not continue the formal result page")
                    return True
                raise ArenaChallengeFlowError("page has no unique supported communication dialog or outcome TAP")
            if start_transition and box is not None:
                # Connection recovery has its own single durable input budget.
                # An old winner deadline must not suppress this retry or turn
                # a still-loading battle into an expired result-page wait.
                _retry_communication(context, self._record_store, capture_id, box)
                return True
            if unresolved:
                if self._record_store._remaining_winner_seconds(pending, datetime.now(timezone.utc)) == 0:
                    raise ArenaChallengeFlowError("result winner recovery budget exhausted")
                if "page_wait" in pending.get("result_recovery", {}):
                    if self._record_store.begin_result_page_wait(capture_id)["remaining_seconds"] <= 0:
                        raise ArenaChallengeFlowError("result page wait budget exhausted")
            if tap is not None:
                _advance_battle_outcome(context, self._record_store, capture_id, tap, rows=rows, frame_size=(shape[1], shape[0]))
                return _await_formal_result(context, self._record_store, capture_id, argv=argv)
            _retry_communication(context, self._record_store, capture_id, box)
            if unresolved and "page_wait" in pending.get("result_recovery", {}):
                return _await_formal_result(context, self._record_store, capture_id, argv=argv)
            return True
        except Exception as error:
            logger.error(f"竞技场当前对局页面恢复停止: {error}")
            return False


class ArenaChallengeVerifyRefreshAction(CustomAction):
    """Close known reward pages, then verify the refreshed three-card page."""

    def __init__(self, record_store: ArenaChallengeRecordStore | None = None) -> None:
        super().__init__()
        self._record_store = (
            ArenaChallengeRecordStore() if record_store is None else record_store
        )

    @report_action_failure("竞技场返回确认未完成，任务已中断", user_logger)
    @without_vulkan_cold_wait()
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        del argv
        if not _administrator_process():
            logger.error("竞技场结束页 Maa 输入进程不是管理员权限，已停止")
            return False
        try:
            pending = self._record_store.load_pending()
        except ArenaChallengeFlowError as error:
            logger.error(f"竞技场待完成挑战记录不可读，已停止: {error}")
            return False
        if pending is None:
            logger.error("竞技场待完成挑战记录不存在，禁止独立补发结束页输入")
            return False
        pending_capture_id = str(pending.get("capture_id", ""))
        if not pending_capture_id:
            logger.error("竞技场待完成挑战记录缺少 capture_id，已停止")
            return False
        try:
            if self._record_store.recorded_result_path(pending_capture_id) is None:
                raise ArenaChallengeFlowError("challenge result must be saved before return input")
            return_budget = self._record_store.begin_return_recovery(pending_capture_id)
        except ArenaChallengeFlowError as error:
            logger.error(f"竞技场结果尚未保存，禁止回场输入: {error}")
            return False
        started = time.monotonic()
        deadline = started + return_budget["remaining_seconds"]
        retry_deadline = started + return_budget.get("retry_remaining_seconds", 0.0)
        retry_confirmed = "communication_retry_deadline" in return_budget
        retry_proof_center: tuple[int, int] | None = None
        reward_close_clicks = return_budget["reward_close_clicks"]
        finish_resend_clicks = return_budget["finish_resend_clicks"]
        finish_proof_box: tuple[int, int, int, int] | None = None
        last_return_evidence: dict[str, object] = {}
        expired_return_probe = max(deadline, retry_deadline) <= started
        while expired_return_probe or time.monotonic() < max(deadline, retry_deadline):
            expired_return_probe = False
            image = _capture(context)
            detail = context.run_recognition("ArenaReaderOpponentCards", image)
            results = (
                ()
                if not detail or not detail.hit
                else tuple(detail.filtered_results or detail.all_results or ())
            )
            close_detail = context.run_recognition("CloseButton", image)
            close_results = (
                ()
                if not close_detail or not close_detail.hit
                else tuple(
                    close_detail.filtered_results or close_detail.all_results or ()
                )
            )
            finish_detail = context.run_recognition(
                "ChallengeFinish",
                image,
                pipeline_override={
                    "ChallengeFinish": {
                        "recognition": "TemplateMatch",
                        "template": "challenge_finish.png",
                        "roi": [0, 980, 720, 300],
                        "threshold": 0.95,
                        "order_by": "Score",
                    }
                },
            )
            finish_results = (
                ()
                if not finish_detail or not finish_detail.hit
                else tuple(
                    finish_detail.filtered_results
                    or finish_detail.all_results
                    or ()
                )
            )

            def read_page_state(rows):
                texts = tuple(str(getattr(item, "text", "")).strip() for item in rows)
                arena_state = ArenaPageState.AMBIGUOUS
                if not (results or close_results or finish_results):
                    arena_state = classify_arena_page(
                        rehearsal_count=sum(text == "リハーサル" for text in texts),
                        opponent_count=0,
                        stage_label_count=sum(
                            re.fullmatch(r"ステージ\s*[123]", text) is not None
                            for text in texts
                        ),
                        stage_total_count=sum(text == "総合力" for text in texts),
                        exhausted_notice_count=sum(
                            text == "本日の挑戦権を消費しました" for text in texts
                        ),
                    )
                page_state = classify_post_challenge_page(
                    opponent_count=len(results),
                    close_count=len(close_results),
                    ocr_texts=texts,
                    reward_close_clicks=reward_close_clicks,
                    finish_count=len(finish_results),
                    finish_resend_clicks=finish_resend_clicks,
                    finish_resend_authorized=True,
                    arena_main_exhausted=(
                        arena_state is ArenaPageState.OPPONENTS_UNAVAILABLE
                    ),
                )
                return page_state, arena_state

            rows = ()
            if close_results or not (results or finish_results):
                rows = _full_ocr(
                    context, image,
                    accept=lambda evidence: (
                        _connection_pending(evidence)
                        or _communication_retry_box(evidence) is not None
                        or any(re.fullmatch(ARENA_LOADING_TEXT, str(getattr(row, "text", ""))) for row in evidence)
                        or read_page_state(evidence)[0] in {"RETURNED", "CLOSE_REWARD"}
                    ),
                )
            page_state, arena_state = read_page_state(rows)
            observed_at = time.monotonic()
            last_return_evidence = {
                "opponent_count": len(results),
                "arena_page_state": (
                    ArenaPageState.OPPONENTS_UNAVAILABLE.value
                    if arena_state is ArenaPageState.OPPONENTS_UNAVAILABLE
                    else (
                        ArenaPageState.READY.value
                        if len(results) == 3
                        else ArenaPageState.AMBIGUOUS.value
                    )
                ),
                "daily_attempts_exhausted": (
                    arena_state is ArenaPageState.OPPONENTS_UNAVAILABLE
                ),
                "reward_close_clicks": reward_close_clicks,
                "finish_resend_clicks": finish_resend_clicks,
                "wall_seconds": round(observed_at - started, 6),
                "screenshots_persisted": False,
            }
            retry_box = _communication_retry_box(rows)
            loading = _connection_pending(rows) or any(
                re.fullmatch(ARENA_LOADING_TEXT, str(getattr(row, "text", ""))) for row in rows
            )
            if retry_box is not None and not retry_confirmed and observed_at < deadline:
                x, y, width, height = retry_box
                center = (x + width // 2, y + height // 2)
                if retry_proof_center is not None and all(
                    abs(value - previous) <= 8
                    for value, previous in zip(center, retry_proof_center, strict=True)
                ):
                    try:
                        cancellation_for(context).check()
                        _retry_communication(context, self._record_store, pending_capture_id, retry_box)
                        recorded_at = time.monotonic()
                        retry_budget = self._record_store.note_return_communication_retry(pending_capture_id)
                        retry_deadline = recorded_at + retry_budget["retry_remaining_seconds"]
                    except ArenaChallengeFlowError as error:
                        logger.error(f"竞技场回场通讯重试未完成，已停止: {error}")
                        return False
                    retry_confirmed = True
                retry_proof_center = center
                finish_proof_box = None
                time.sleep(0.25)
                continue
            retry_proof_center = None
            if page_state == "RETURNED" and retry_box is None and not loading:
                _add_return_rating(context, image, rows, pending, last_return_evidence)
                try:
                    result_path = self._record_store.complete_return(
                        pending_capture_id,
                        evidence=last_return_evidence,
                    )
                except ArenaChallengeFlowError as error:
                    logger.error(f"竞技场已回场但挑战生命周期未能闭合，已停止: {error}")
                    return False
                logger.info(
                    json.dumps(
                        {
                            "event": "arena_challenge_return_verified",
                            "challenge_id": pending_capture_id,
                            "result_path": str(result_path),
                            **last_return_evidence,
                            "full_lineup_reread": False,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                )
                _show_saved_result(context, pending_capture_id, self._record_store, result_path=result_path)
                arena_task_log.returned(context, pending_capture_id, exhausted=last_return_evidence["daily_attempts_exhausted"])
                return True
            if observed_at >= max(deadline, retry_deadline):
                break
            if observed_at >= deadline or loading or retry_box is not None:
                finish_proof_box = None
                time.sleep(0.25)
                continue
            if page_state == "RESEND_FINISH":
                current_finish_box = tuple(int(value) for value in finish_results[0].box)
                if finish_proof_box is None or any(
                    abs(current - previous) > 2
                    for current, previous in zip(
                        current_finish_box,
                        finish_proof_box,
                        strict=True,
                    )
                ):
                    finish_proof_box = current_finish_box
                    time.sleep(0.12)
                    continue
                try:
                    current_pending = self._record_store.load_pending()
                except ArenaChallengeFlowError as error:
                    logger.error(f"竞技场待完成挑战记录复核失败，已停止: {error}")
                    return False
                if (
                    current_pending is None
                    or current_pending.get("capture_id") != pending_capture_id
                ):
                    logger.error("竞技场待完成挑战记录在结束页补发前已变化，已停止")
                    return False
                box = list(current_finish_box)
                try:
                    if not self._record_store.reserve_return_click(pending_capture_id, "finish_resend_clicks"):
                        raise ArenaChallengeFlowError("finish resend budget exhausted")
                except ArenaChallengeFlowError as error:
                    logger.error(f"竞技场结束页补发未获持久化预算，已停止: {error}")
                    return False
                click = _post_click(context,
                    box[0] + box[2] // 2,
                    box[1] + box[3] // 2,
                ).wait()
                finish_resend_clicks += 1
                if not click.status.succeeded:
                    logger.error("竞技场结束页补发点击未成功，已停止")
                    return False
                logger.warning(
                    json.dumps(
                        {
                            "event": "arena_challenge_finish_click_resent",
                            "capture_id": pending_capture_id,
                            "finish_resend_clicks": finish_resend_clicks,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                )
                time.sleep(0.25)
                continue
            finish_proof_box = None
            if page_state == "AMBIGUOUS":
                try:
                    self._record_store.note_return_unverified(
                        pending_capture_id,
                        reason_code="post_challenge_page_ambiguous",
                        evidence=last_return_evidence,
                    )
                except ArenaChallengeFlowError as error:
                    logger.error(f"竞技场回场失败证据未能持久化: {error}")
                logger.error("竞技场结束后页面证据不唯一，已停止且不会继续下一轮")
                return False
            if page_state == "CLOSE_REWARD":
                box = list(close_results[0].box)
                try:
                    if not self._record_store.reserve_return_click(pending_capture_id, "reward_close_clicks"):
                        raise ArenaChallengeFlowError("reward close budget exhausted")
                except ArenaChallengeFlowError as error:
                    logger.error(f"竞技场奖励页关闭未获持久化预算，已停止: {error}")
                    return False
                click = _post_click(context,
                    box[0] + box[2] // 2,
                    box[1] + box[3] // 2,
                ).wait()
                if not click.status.succeeded:
                    logger.error("竞技场奖励页关闭点击未成功，已停止")
                    return False
                reward_close_clicks += 1
                time.sleep(0.25)
                continue
            time.sleep(0.25)
        try:
            self._record_store.note_return_unverified(
                pending_capture_id,
                reason_code="post_challenge_return_timeout",
                evidence=last_return_evidence,
            )
        except ArenaChallengeFlowError as error:
            logger.error(f"竞技场回场超时证据未能持久化: {error}")
        logger.error("竞技场对战结束后未在回场时限内确认竞技场主界面，已停止下一轮")
        return False
