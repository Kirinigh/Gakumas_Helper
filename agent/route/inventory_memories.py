"""Load the current profile's memory inventory for a formation.

Whole-list and grouped readers share the active Maa picker. Scan behavior follows
matto49/hiro-gakumas-hero df0d2ae9, cli/cmd_run.py (AGPL-3.0-or-later).
"""

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from .inventory_account import formation_account

logger = logging.getLogger(__name__)


def memory_picker(rt, device, *, advisor, sleep):
    from agent.production.produce import memory_picker as pickers
    from agent.production.produce.ops import ocr_boxes

    def swipe(*points):
        return device.swipe(*points, duration=pickers.SWIPE_DURATION, hold=pickers.SWIPE_HOLD)

    reader = pickers.Picker(device.shoot, device.click, swipe, clock=rt.clock, sleep=sleep, ocr=device.ocr or ocr_boxes)
    if advisor is not None:
        from .chinai77_formation import observe_picker

        observe_picker(reader, advisor)
    return reader


def _summary(result, imported, *, scanned, error=None, home_returned=None):
    if error or result.get('filter_error') or home_returned is False:
        status = 'failed'
    else:
        status = 'complete' if result['complete'] else 'partial'
    return {
        'status': status,
        'complete': result['complete'],
        'scanned': scanned,
        'pending': imported.get('pending', []),
        'skipped': imported.get('skipped', []),
        'count': imported.get('count', 0),
        'added': imported.get('added', 0),
        'filter_error': result.get('filter_error'),
        'filter_reset': result.get('filter_reset'),
        'restored': result.get('restored'),
        'home_returned': home_returned,
        'error': error,
    }


def _scan(rt, device, store, directory, keys, *, incremental, budget, memory_slot, full_after=None):
    from agent.production import memory_scan as scanner
    from agent.production import memory_refresh as refresh
    from agent.production.produce import memory_filter as filters
    from agent.production.produce import memory_picker as pickers
    from agent.production.produce import formation_menu as menus
    from agent.production.runtime import nav
    from agent.production.loop.errors import ResumeBlocked
    from agent.production.devices.base import DeviceError
    from agent.production.runtime.loop import _pass_through

    arch = store.unlocks()
    keys, skipped = scanner.split_locked(keys, arch)
    result = {'slices': [], 'pending': keys, 'skipped': skipped, 'complete': not keys}
    if not keys:
        return _summary(result, store.import_inventory('memories', result, source='maa-memory-refresh'), scanned=[])

    rows = store.latest('formations')[1]
    advisor = None
    if memory_slot and memory_slot[0] == 'hif':
        from .chinai77 import current_campaign

        advisor = current_campaign()
    picker = memory_picker(rt, device, advisor=advisor, sleep=device.sleep)

    def ready(image):
        return pickers.picker_open(picker.ocr(image))

    def use_set(mode):
        return memory_slot or scanner.pick_empty_set(rows, mode, arch)

    where = None
    failure = None
    with TemporaryDirectory(prefix='memory-refresh-', dir=directory) as scratch:
        folder = Path(scratch)
        progress = folder / 'memory-inventory.json'
        try:
            where = menus.open_picker(device, 'memory', ready=ready, use_set=use_set)
            context = scanner.scan_context(where, rows)
            # Opening the picker can discover a locked mode and update the same account's archive.
            keys, newly_locked = scanner.split_locked(keys, store.unlocks())
            skipped.extend(newly_locked)
            result['pending'] = keys
            coverage = store.slice_coverage() if full_after else {}

            def known(slice_key):
                if not incremental:
                    return None
                if full_after and (coverage.get(slice_key, {}).get('full_at') or '') < full_after:
                    # Early stopping preserves full_at, so it cannot make this slice
                    # take precedence over the more recent incomplete whole scan.
                    return None
                return scanner.known_for_slice(store, slice_key, empty=context['empty'])

            on_slice, on_page = scanner.slice_hooks(progress, context, resume_on=scanner.resume_enabled(),
                                                     importer=store.import_inventory)
            deadline = rt.clock() + budget if budget is not None else None

            def scan(remaining, state):
                available = None if deadline is None else deadline - rt.clock()
                if available is not None and available <= 0:
                    return {'slices': [], 'pending': remaining, 'complete': False, 'sort_state': state}
                return scanner.scan_slices(
                    picker, remaining, folder, known_for=known, budget_s=available, state=state,
                    on_slice=on_slice, on_progress=on_page,
                    resume_for=lambda key: scanner.resume_for_slice(store, key, empty=context['empty']),
                    reopen=scanner.make_reopen(device, where, ready=ready),
                    forced_title=lambda: scanner._forced_title_screen(device),
                )

            def recover():
                # Never attach a post-login page to the previous account's active scan.
                if not context['empty'] or not context['mode'] or not context['formation_set']:
                    return False
                if not nav.recover_date_change_home(rt) or formation_account(rt) != store.current_account():
                    return False
                again = menus.open_picker(device, 'memory', ready=ready,
                    use_set=lambda _: (context['mode'], context['formation_set']))
                return scanner.scan_context(again, rows) == context

            result = scanner.scan_slices_recovering(scan, keys, picker=picker, recover=recover)
            result.update(context=context, skipped=skipped)
        except Exception as error:
            failure = error
            if progress.is_file():
                try:
                    result.update(json.loads(progress.read_text(encoding='utf-8')))
                except (OSError, ValueError) as read_error:
                    logger.warning('未能读取回忆扫描的已完成分片：%s', read_error)
                else:
                    done = {row['key'] for row in result['slices'] if row['complete'] and not row.get('rejected')}
                    result['pending'] = [key for key in keys if key not in done]

        changed = result.get('formation_may_have_changed') or picker.formation_may_have_changed
        left = result.get('left_picker') or isinstance(failure, pickers.LeftPicker) or getattr(picker, 'left_picker', False)
        try:
            imported = store.import_inventory('memories', result, source='maa-memory-refresh')
        finally:
            if isinstance(failure, _pass_through()):
                # Preserve the host's interruption and its own recovery path.
                # The picker may have set these flags while handling the same stop.
                if changed or left:
                    failure.add_note(f'回忆扫描中断，编成可能改变={bool(changed)}，选择页未确认={bool(left)}')
                raise failure
            if changed:
                raise refresh.FormationMayHaveChanged('回忆扫描时选择页意外关闭，编成可能已改变。') from failure
            if left:
                reason = result.get('left_picker') or (str(failure) if failure else '进入回忆详情后未能退回选择页。')
                raise refresh.LeftMemoryPicker(reason) from failure

    if failure is not None and not isinstance(failure, (menus.FormationWriteError, filters.MemoryFilterError)):
        raise failure
    scanned = [row['key'] for row in result['slices'] if not row.get('rejected')]
    if result.get('date_change_failed'):
        # The screen may now belong to a different account or slot. Do not navigate by the old receipt.
        return _summary(result, imported, scanned=scanned, error=result['date_change_failed'], home_returned=False)
    if where and where.get('used') and where.get('set'):
        try:
            menus.back_to(device, where)
        except menus.FormationWriteError as error:
            logger.warning('回忆扫描后切回原编成失败：%s', error)
    home_error = None
    try:
        nav.goto_home(rt)
        home_returned = True
    except (ResumeBlocked, DeviceError) as error:
        logger.warning('回忆扫描后未能回到首页：%s', error)
        home_returned = False
        home_error = str(error)

    rejected = next((row['rejected'] for row in result['slices'] if row.get('rejected')), None)
    return _summary(result, imported, scanned=scanned, error=str(failure) if failure else rejected or home_error,
                    home_returned=home_returned)


def refresh_memories(rt, device, store, *, style, refresh, directory, memory_slot=None, keys=None):
    """Return refresh status and pending slices. The planner reads raw inventory from Store."""
    if store is None or not store.current_account():
        raise ValueError('回忆库存刷新需要已绑定当前账号的资料库。')
    if refresh not in ('incremental', 'full', 'before-start'):
        raise ValueError(f'未知的回忆库存刷新模式：{refresh}')
    from agent.production import memory_refresh
    from agent.production.state import memory_slices as slices

    requested = list(dict.fromkeys(keys)) if keys is not None else None
    if requested is not None and set(requested) - set(slices.SLICES):
        raise ValueError('回忆库存刷新包含未知分片。')
    with store.bound():
        whole, _ = store.latest('memories')
        full_after = whole['scanned_at'] if whole and whole['complete'] is not True else None
        if refresh != 'before-start':
            return _scan(rt, device, store, directory, list(slices.SLICES) if requested is None else requested,
                         incremental=refresh == 'incremental', budget=None, memory_slot=memory_slot,
                         full_after=full_after)
        summary = _summary({'complete': True}, {}, scanned=[])

        def run_scan(stale, budget):
            nonlocal summary
            target = stale if requested is None else [key for key in stale if key in requested]
            summary = _scan(rt, device, store, directory, target, incremental=True, budget=budget,
                            memory_slot=memory_slot, full_after=full_after)
            return summary

        memory_refresh.ensure_fresh(style, store=store, run_scan=run_scan)
        return summary


def _whole_inventory(store, style, read_all, *, use_cache):
    if store is not None and use_cache:
        memories = store.latest_raw('memories')
        if not memories or not memories.get('complete'):
            memories = store.memories_for_plan(style)
        if memories and memories.get('complete'):
            return memories, 'cache'
    memories = read_all()
    if store is not None and memories.get('complete'):
        store.import_inventory('memories', memories, 'maa')
    return memories, 'scan'


def _grouped_inventory(rt, device, store, read_all, *, style, slot, directory, options, deferred, summary):
    from agent.production.state.memory_slices import slices_for_plan

    memories = store.memories_for_plan(style)
    requested = refresh = options.get('refresh_memory', 'cache')
    keys = None
    if refresh == 'cache':
        if not memories or not memories.get('complete'):
            refresh, keys = 'incremental', slices_for_plan(style)
        elif deferred is not None and options.get('scan_before_start') is True:
            refresh = 'before-start'
        else:
            return memories, 'cache'

    result = refresh_memories(rt, device, store, style=style, refresh=refresh, directory=directory,
                              memory_slot=slot, keys=keys)
    summary['memory_refresh'] = result
    if result.get('home_returned') is False:
        raise ValueError('回忆刷新后未回到首页，未进入编成。')
    # The whole-list fallback is valid only after the original filter is restored.
    if (keys is not None or refresh == 'full') and result.get('filter_error') and result.get('filter_reset'):
        memories, _ = _whole_inventory(store, style, read_all, use_cache=False)
        summary['memory_whole_scan_complete'] = bool(memories.get('complete'))
    else:
        memories = store.memories_for_plan(style)
    if (requested != 'cache' or keys is not None) and not (
            result['complete'] or summary.get('memory_whole_scan_complete')):
        raise ValueError('回忆刷新未完成，已保留成功读到的分组。')
    if refresh == 'before-start' and result['pending'] and deferred is not None:
        deferred.update(account=store.current_account(), style=style, memory_slot=slot, keys=result['pending'])
    return memories, 'refresh'


def for_formation(rt, device, store, *, style, slot, directory, options, deferred, summary, read_all):
    """Resolve the selected inventory while the original account is still bound."""
    from agent.production.state import memory_slices
    from agent.production.produce.memory_positions import Positions

    grouped = memory_slices.enabled()
    summary['memory_scan'] = 'slices' if grouped else 'whole'
    if store is None or not grouped:
        cached = options.get('refresh_memory', 'cache') == 'cache'
        memories, source = _whole_inventory(store, style, read_all, use_cache=cached)
    else:
        memories, source = _grouped_inventory(rt, device, store, read_all, style=style, slot=slot, directory=directory,
                                              options=options, deferred=deferred, summary=summary)
    summary['memory_source'] = source
    if not memories or not memories.get('complete'):
        raise ValueError('回忆库存扫描未完成，未提交自动编成。')
    summary.update(memories=len(memories['entries']), memory_complete=True)
    return memories, Positions(memories, store, style)
