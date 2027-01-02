"""当前账号的回忆分片读取与中断恢复。

编成位置、断点及交接字段依据 matto49/hiro-gakumas-hero df0d2ae9
memory_scan.py（AGPL-3.0-or-later）。设备、账号核对和回首页由 GKH 路由持有。
"""

import json
import time
import logging
from datetime import datetime

from agent.production import preferences

from .state import memory_slices
from .runtime.loop import _pass_through

logger = logging.getLogger(__name__)
RESUME_SWITCH = "GKH_MEMORY_SCAN_RESUME"
FORCED_TITLE_RETRIES = 2
DATE_CHANGE_FAILED = "游戏弹了「日付変更 / データ更新」，回标题后没能重新打开同一个空编成的回忆选择页"


def _position(where):
    return where.get("used_mode") or where.get("mode"), where.get("used") or where.get("set")


def scan_context(where, rows):
    mode, number = _position(where)
    context = dict(mode=mode, formation_set=number, empty=bool(where.get("empty")))
    if not context["empty"]:
        # 非空编成的其他回忆会改变属性读数。
        matches = (row for row in rows if row.get("kind") == "memory" and (row.get("mode"), row.get("set")) == (mode, number))
        context["cards"] = list(next(matches, {}).get("cards") or [])
    return context


def split_locked(keys, arch):
    from .state import unlocks

    active, skipped = [], []
    for key in keys:
        feature = "modes." + key.rsplit(":", 1)[-1]
        if unlocks.state_of(arch, feature) == unlocks.LOCKED:
            skipped.append(dict(key=key, reason="locked", hint=unlocks.hint_of(arch, feature)))
        else:
            active.append(key)
    return active, skipped


def pick_empty_set(rows, mode, arch=None, *, unknown=True):
    """优先已知空位，其次才现场核对未知位。各自优先当前模式和较大编号。"""
    from .state import unlocks
    from .produce.formation_menu import MODES

    order = list(dict.fromkeys([mode, *MODES])) if mode else list(MODES)
    options = []
    for row in rows:
        target, filled = row.get("mode"), row.get("filled")
        if target not in order or row.get("kind") != "memory" or not (filled == 0 or (unknown and filled is None)):
            continue
        if unlocks.state_of(arch or {}, f"modes.{target}") != unlocks.LOCKED:
            options.append((filled is None, order.index(target), -row["set"]))
    if options:
        _, index, negative_number = min(options)
        return order[index], -negative_number
    return None


def _forced_title_screen(dev):
    from .produce import formation_menu

    return formation_menu.forced_title_on(formation_menu._texts(dev.shoot(), dev.ocr))


def make_reopen(dev, where, *, ready):
    """只有起点和当前都是同一空编成才可重开。每次尝试前重新读当前画面。"""
    from .produce import formation_menu as menu
    from .produce.ops import dispatch

    def reopen():
        expected = _position(where)
        if not where.get("empty") or None in expected:
            return False
        for attempt in range(menu.PICKER_TRIES):
            if attempt in (0, menu.PICKER_TRIES // 2):
                image = dev.shoot()
                page = menu.read_menu(image, menu._texts(image, dev.ocr)) or {}
                if page.get("tab") != "memory" or (page.get("mode"), page.get("number")) != expected:
                    return False
                if not all(tile.get("empty") for tile in menu.read_memory_icons(image)):
                    return False
                dispatch(dev.click, menu.MEMORY_TILES[0])
            dev.sleep(1.5)
            if ready(dev.shoot()):
                return True
        return False

    return reopen


def resume_enabled():
    switch = preferences.get(RESUME_SWITCH, "").strip().lower()
    if switch:
        return switch in {"1", "true", "yes", "on"}
    from agent.production.paths import formation_root

    home = formation_root()
    try:
        settings = json.loads((home / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return not isinstance(settings, dict) or not (settings.get("memory_scan_resume_off") or settings.get("memory_scan_resume") is False)


def resume_for_slice(store, key, *, empty):
    if empty and resume_enabled():
        previous = store.slice_coverage().get(key) or {}
        if (previous.get("context") or {}).get("empty"):
            return store.slice_resume(key)
    return None


def known_for_slice(store, key, *, empty=True, full_after=None, now=None):
    """只有空编成下完整的旧基线可以用于提前结束。"""
    row = store.slice_coverage().get(key) or {}
    full = row.get("full_at")
    if not full or not row.get("complete") or empty is False or not (row.get("context") or {}).get("empty"):
        return None
    if full_after is not None:
        try:
            age = (now or datetime.now()) - datetime.strptime(full, "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            return None
        if age > full_after or ((store.latest("memories")[0] or {}).get("scanned_at") or "") > full:
            return None

    from .produce.memory_sig import KnownSet

    return KnownSet(store.slice_entries(key))


def _merge_resumed(prior, new, row, offset=None):
    """首行与重叠行用本次实读。夹在中间的旧行按核对出的统一属性差换算。"""
    entries = list(new)
    for item in prior:
        if not item.get("cell") or not 0 < item["cell"][0] < row:
            continue
        if offset and isinstance(item.get("stats"), dict):
            stats = {name: value + int(offset.get(name) or 0) if isinstance(value, (int, float)) else value
                     for name, value in item["stats"].items()}
            item = dict(item, stats=stats)
        entries.append(item)
    return sorted(entries, key=lambda item: item.get("slot", 0))


def _stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def slice_hooks(out, context, *, resume_on, importer):
    """全读每页存断点，增量只在分片收尾入库。持久化成功后交还回执供最终导入去重。"""
    finished, added = {}, {}

    def save(rec, final=True):
        key = rec["key"]
        stamp = _stamp()
        if not rec.get("rejected") and (final or rec["mode"] == "full"):
            rec.pop("stored", None)
            try:
                result = importer("memories", dict(slices=[rec], context=context, scanned_at=stamp), source="scan-progress")
                added[key] = added.get(key, 0) + int(result["added"] or 0)
                rec["stored"] = dict(read=result["count"], added=added[key])
            except _pass_through():
                raise
            except Exception as exc:
                logger.warning("回忆分片 %s 暂未入库，保留进度供最后导入：%s", key, exc)
        # 跨日恢复时同一片可以交还多次，临时记录只保留各片最新状态。
        if final:
            finished[key] = rec
        latest = finished if final else {**finished, key: rec}
        progress = dict(slices=list(latest.values()), partial=True, scanned_at=stamp)
        if context is not None:
            progress["context"] = context
        out.write_text(json.dumps(progress, ensure_ascii=False), encoding="utf-8")

    return save, (lambda rec: save(rec, False)) if resume_on else None


def _sort_confirmed(picker):
    from .produce import memory_filter

    try:
        state = memory_filter.read_state(picker)
    except _pass_through():
        raise
    except memory_filter.PickerGone:
        picker.formation_may_have_changed = True
        raise
    except Exception as exc:
        return False, str(exc)
    if (state.get("sort"), state.get("dir")) == ("入手", "desc"):
        return True, ""
    return False, f"{state.get('sort') or '?'} / {state.get('dir') or '?'}"


def _plan_mismatch(key, entries, plan_of):
    expected = memory_slices.PLAN_CODES[key.partition(":")[0]]
    identified = wrong = 0
    for item in entries:
        card = (item.get("card") or {}).get("card_id")
        if card and (plan := plan_of(card)):
            identified += 1
            wrong += plan != expected
    if wrong > 1 and 10 * wrong > identified:
        return f"流派对不上（{wrong}/{identified} 格不是 {expected}），筛选可能没设对"
    return None


def _read_piece(picker, key, directory, *, label, deadline, known_for, resume_for, progress, plan_of):
    """交给选择页读取一片。返回分片记录、可尝试重开的关闭信号、滞留详情页的原因。"""
    from .produce import memory_picker

    known = resume = None
    confirmed, reason = _sort_confirmed(picker)
    if confirmed:
        known = known_for(key)
        if known is None and resume_for:
            resume = resume_for(key)
    else:
        logger.info("回忆扫描 %s 未确认按入手时间降序，改从头读（%s）", label, reason)
    mode = "full" if known is None else "incremental"
    path = directory / f"slice-{key.replace(':', '-')}.json"

    def entries(page):
        current = page.get("entries") or []
        if resume:
            return _merge_resumed(resume["entries"], current, resume["row"], page.get("resume_offset"))
        return current

    def checkpoint(page):
        progress(dict(key=key, mode=mode, entries=entries(page), complete=False, new=None, stopped="interrupted"))

    while True:
        before = path.stat().st_mtime_ns if path.exists() else None
        try:
            data = memory_picker.scan(picker, path, known=known, deadline=deadline, close=False, label=label,
                                      resume=resume, on_page=checkpoint if progress else None)
        except memory_picker.LeftPicker as exc:
            picker.left_picker = True
            page = {}
            try:
                if path.exists() and path.stat().st_mtime_ns != before:
                    page = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                logger.warning("无法读取详情页中断前的回忆分片 %s", key)
            rec = dict(key=key, mode=mode, entries=entries(page), complete=False, new=None, stopped="left_picker")
            return rec, False, str(exc)
        if not resume or data.get("stopped") != "resume_mismatch":
            break
        # 重叠行核对不通过，取消续读。第二次读取的每一页都不能再拼上旧行。
        resume = None

    rec = dict(key=key, mode=mode, entries=data["entries"], complete=bool(data.get("complete")),
               new=data.get("new"), stopped=data.get("stopped"))
    if resume and data.get("resumed_from") is not None:
        rec.update(entries=entries(data), resumed_from=data["resumed_from"])
    if data.get("formation_may_have_changed") or getattr(picker, "formation_may_have_changed", False):
        picker.formation_may_have_changed = True
        rec.update(formation_may_have_changed=True, complete=False)
        return rec, False, None
    closed = bool(data.get("picker_closed"))
    if closed:
        # 进度写入失败时同样要保留现场。只有核实原空编成并重新进入后才可撤销。
        picker.formation_may_have_changed = True
        rec.update(aborted=data["aborted"], complete=False)
    if mismatch := _plan_mismatch(key, data["entries"], plan_of or memory_slices._card_plan):
        rec["rejected"] = mismatch
    return rec, closed, None


def _leave_picker(picker, state):
    from .produce import memory_filter

    if getattr(picker, "formation_may_have_changed", False) or getattr(picker, "left_picker", False):
        return False, False

    def attempt(action, *args, **kwargs):
        try:
            return action(picker, *args, **kwargs)
        except (memory_filter.PickerGone, *_pass_through()):
            raise
        except Exception as exc:
            logger.warning("回忆扫描恢复筛选或关闭弹窗失败：%s", exc)
            return False

    report = {}
    try:
        restored = attempt(memory_filter.restore, state, report=report)
        attempt(memory_filter.close_popup)
        picker.cancel()
    except memory_filter.PickerGone as exc:
        picker.formation_may_have_changed = True
        logger.warning("回忆扫描收尾时选择页已关闭：%s", exc)
        return False, False
    return restored, bool(report.get("filter_reset"))


def _try_check(check):
    if check is None:
        return False
    try:
        return bool(check())
    except _pass_through():
        raise
    except Exception as exc:
        logger.warning("回忆扫描未能确认当前页面：%s", exc)
        return False


def scan_slices(picker, keys, out_dir, *, known_for, budget_s=None, plan_of=None, on_slice=None, reopen=None,
                resume_for=None, fresh=None, on_progress=None, state=None, forced_title=None):
    """同一选择页按分片筛选，按原排序收尾。离开选择页或遇到日切换时不操作被遮挡的界面。"""
    from .produce import memory_filter

    if state is None:
        state = memory_filter.read_state(picker)
    deadline = picker.clock() + budget_s if budget_s else None
    pending, done, skipped = list(keys), [], []
    left = error = None
    dialog = reset = restored = False
    try:
        for n, key in enumerate(keys, 1):
            if deadline is not None and picker.clock() >= deadline:
                break
            if fresh and key in fresh:
                pending.remove(key)
                skipped.append(key)
                continue
            closed = False
            try:
                memory_filter.apply_slice(picker, key)
            except memory_filter.EmptySlice:
                rec = dict(key=key, mode="full", empty=True, complete=True, entries=[], new=0, stopped=None)
            except memory_filter.MemoryFilterError as exc:
                if isinstance(exc, memory_filter.PickerGone):
                    picker.formation_may_have_changed = True
                error = str(exc)
                break
            else:
                plan, _, mode = key.partition(":")
                name = {"hif": "H.I.F", "nia": "N.I.A", "hajime": "初"}.get(mode, mode)
                label = f"第 {n} / {len(keys)} 片（{memory_slices.PLAN_LABELS.get(plan, plan)} · {name}）"
                rec, closed, left = _read_piece(picker, key, out_dir, label=label, deadline=deadline, known_for=known_for,
                                                resume_for=resume_for, progress=on_progress, plan_of=plan_of)
            done.append(rec)
            if on_slice:
                on_slice(rec)
            if closed:
                if not rec.get("rejected") and _try_check(reopen):
                    picker.formation_may_have_changed = False
                    continue
                rec["formation_may_have_changed"] = True
            if left is not None or rec.get("formation_may_have_changed") or rec.get("rejected"):
                break
            if rec["complete"]:
                pending.remove(key)
            if rec["stopped"] == "budget":
                break
        if pending or error is not None:
            dialog = _try_check(forced_title)
    except _pass_through():
        # 交还执行权后旧画面已失效，不能判标题、还原排序或点取消。
        raise
    except Exception:
        dialog = _try_check(forced_title)
        if not dialog:
            _leave_picker(picker, state)
            raise
    if dialog:
        left = None
        picker.formation_may_have_changed = False
        if getattr(picker, "left_picker", False):
            picker.left_picker = False
    else:
        restored, reset = _leave_picker(picker, state)
    changed = getattr(picker, "formation_may_have_changed", False)
    return dict(slices=done, pending=pending, fresh=skipped, sort_state=state, forced_title=dialog, restored=restored,
                filter_reset=reset, filter_error=error, scanned_at=_stamp(), formation_may_have_changed=changed,
                left_picker=left, complete=not pending and error is None and left is None and not changed)


def scan_slices_recovering(run, keys, *, picker, recover, tries=FORCED_TITLE_RETRIES):
    """恢复由路由核验账号及编成。后续只读未完成分片，始终沿用本次扫描最初的排序。"""
    todo, state, results, skipped = list(keys), None, {}, []
    attempts = 0
    while True:
        current = dict(run(todo, state))
        sort = current.pop("sort_state", None)
        if state is None:
            state = sort
        results.update((piece["key"], piece) for piece in current["slices"])
        skipped.extend(current.get("fresh", []))
        if not current.pop("forced_title", False):
            break
        if attempts >= tries or not recover():
            current.update(complete=False, date_change_failed=DATE_CHANGE_FAILED, filter_error=None)
            break
        attempts += 1
        todo = [key for key in todo if key in current["pending"]]
    current["slices"] = list(results.values())
    if attempts:
        current.update(fresh=skipped, complete=current["complete"] and all(s["complete"] for s in results.values()))
    return current
