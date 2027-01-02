"""Account-scoped formation planning on the active Maa task.

List geometry, inventory fields and slot ownership follow matto49/hiro-gakumas-hero
df0d2ae9 tools/support_inventory.py, tool_device.py and cli/cmd_run.py
(AGPL-3.0-or-later). Scanning always uses the caller's device.
"""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import partial
from contextlib import ExitStack, contextmanager

from .inventory_account import account_inventory, formation_account
from .inventory_supports import LIST_MAX_SCREENS, level_read, scan_support_inventory

logger = logging.getLogger(__name__)
FORMATION_KINDS = ('support', 'memory')


def auto_formation_selected(context):
    node = context.get_node_data('ProduceHifAutoFormationSettings') or {}
    return (node.get('attach') or {}).get('auto') is True


def formation_request(options):
    """Only automatic parts may opt into overwriting an existing preset."""
    what = tuple(kind for kind in FORMATION_KINDS if options.get(f'auto_{kind}') is not False)
    consent = {}
    for kind in what:
        value = options.get(f'overwrite_{kind}', 0)
        if isinstance(value, str) and value.isdecimal():
            value = int(value)
        if type(value) is not int or not 0 <= value <= 20:
            raise ValueError('允许覆盖的编成编号必须为 1–20。')
        if value:
            consent[kind] = value
    return what, consent


def check_formation_plan(plan, *, skin, produce, what, slots, main_attr):
    """Validate the same plan before writing and when continuing an interrupted opening."""
    idol = (plan.get('idol') or {}).get('idol_card_id')
    if idol is not None and idol != skin.replace('i_card-skin-', 'i_card-'):
        raise ValueError('编成方案的偶像卡与当前选择不一致。')
    if plan.get('mode', produce) != produce:
        raise ValueError('编成方案与当前培育模式不一致。')
    if main_attr is not None and plan.get('main_attr') != main_attr:
        raise ValueError('编成方案改变了手动指定的主属性。')
    for kind in FORMATION_KINDS:
        if (kind in what) != (kind in plan):
            raise ValueError(f'{kind} 自动编成开关与已生成的方案不一致。')
        if kind in what and kind in slots and plan[kind].get('set', slots[kind]) != slots[kind]:
            raise ValueError(f'{kind} 编成方案与允许写入的编号不一致。')


def finals_memory_cells(image, picker):
    """Use the normal grid reader on the shorter finals list, without changing the shared geometry."""
    import numpy as np

    top, bottom = 433, 840
    shift = picker.GRID_Y[0] - top
    # Keep the original pixels and pitch. Mask the details and floating sort controls.
    grid = np.full_like(image, 255)
    grid[top + shift:bottom + shift] = image[top:bottom]
    cells = {}
    for cell in picker.grid_cells(grid):
        x, y, w, h = cell['rect']
        if y + h >= bottom + shift:
            continue  # A row clipped by the sort controls cannot be selected.
        cx, cy = cell['center']
        cells[cell['row'], cell['col']] = dict(cell, rect=(x, y - shift, w, h), center=(cx, cy - shift))
    return cells


@contextmanager
def formation_assets(*, what=FORMATION_KINDS):
    with ExitStack() as scope:
        if 'support' in what:
            from agent.production.paths import resource
            from agent.production.vision import support

            folder = resource('assets/pack/support')
            if not (folder / 'index.json').is_file() or not (
                    (folder / 'support_features.npz').is_file() or any(folder.glob('*.png'))):
                raise ValueError('自动编成缺少支援卡图，可改用游戏内保存的套组。')
            scope.enter_context(support.inventory_gallery(folder))
        directory = None
        if 'memory' in what:
            directory = Path(scope.enter_context(TemporaryDirectory(prefix='gkh-formation-')))
        yield directory


def _usable_support_cache(supports):
    """A finished list can have unread tiles. Only the observed cards go to the planner."""
    if not supports or not supports.get('cards') or supports.get('source') == 'formations':
        return False
    if supports.get('scan_finished') is not None:
        return supports['scan_finished']
    # Older Maa lists include unknown tiles and a page count, without a separate end flag.
    screens = supports.get('screens')
    return type(screens) is not int or 0 < screens < LIST_MAX_SCREENS


def _cached_supports(store):
    supports = store.latest_raw('supports')
    if not supports:
        return None
    # Legacy lists can contain cards without a level. The planner would assume level 1.
    rows = supports.get('cards') or {}
    known = {key: card for key, card in rows.items() if key and level_read(card)}
    if len(known) != len(rows):
        return dict(supports, cards=known, complete=False)
    return supports


def _own_full_slots(root, mode, kind, rows):
    """Only reuse occupied slots with a matching per-account write record."""
    from agent.production.brain import formation_plan

    occupied = {int(r['set']) for r in rows if r.get('mode', mode) == mode and r['kind'] == kind}
    owned = set(formation_plan.recorded_slots(root, mode, kind))
    for path in [*(root / 'plans' / mode).glob('*.json'), root / 'formation-plan.json']:
        plan = formation_plan.load(path) or {}
        write = (plan.get('written') or {}).get(mode) or {}
        if kind in (write.get('what') or ()) and (slot := write.get(f'{kind}_set')) in occupied:
            owned.add(slot)
    return sorted(occupied & owned)


def _qualifier_slots(dev, rt, read_formation, consent, *, mode='hif', previous_slots=None, what=FORMATION_KINDS):
    kinds = tuple(kind for kind in what if kind not in consent)
    slots = {kind: consent[kind] for kind in what if kind in consent}
    blank_only = []
    if kinds:
        from agent.production.produce import formation_survey
        from agent.production.runtime import nav

        survey = formation_survey.survey(dev, mode, kinds=kinds, read_formation=read_formation, stop_at_blank=True)
        if survey.get('mode', mode) != mode:
            raise ValueError('编成调查与当前培育模式不一致。')
        for kind in kinds:
            current = [row for row in survey['sets'] if row['kind'] == kind and row.get('mode', mode) == mode]
            empty = [row['set'] for row in current if row['filled'] == 0]
            if empty:
                slots[kind] = min(empty)
                blank_only.append(kind)
                continue
            if previous_slots is not None:
                rows = [row for row in current if row['filled'] not in (None, 0)]
                written = _own_full_slots(previous_slots, mode, kind, rows)
                if written:
                    slots[kind] = written[0]
                    continue
            nav.goto_home(rt)
            raise ValueError(f'{kind} 编成没有可用空位。请腾出空位或在任务中指定允许覆盖的编号。')
    return slots, tuple(blank_only)


def _inventory_root():
    from agent.production.paths import formation_root

    return formation_root()


def _inventory_store(account):
    return account_inventory(account, _inventory_root() if account is not None else None)


def _memory_style(skin):
    from agent.production.brain import guides
    from agent.production.brain import formation_plan as planner

    return guides.PLAN_OF.get(planner.idol_info(skin)['plan'])


def _save_inventory(store, kind, inventory):
    store.import_inventory(kind, inventory, 'maa')


def _formation_device(rt):
    from agent.production.produce import formation_writer as writer
    from agent.production.produce.ops import ocr_boxes

    def swipe(x1, y1, x2, y2, duration=None, hold=0.):
        # The inventory reader uses keywords. Both the picker and its filter pass hold positionally.
        return rt.device.swipe(x1, y1, x2, y2, duration=.3 if duration is None else duration, hold=hold)

    return writer.Device(shoot=lambda: rt.screen.shot().img, click=rt.device.tap, swipe=swipe,
                         sleep=rt.sleep, ocr=ocr_boxes)


def _scan_whole_memories(menu, picker, make_picker, dev, directory, mode, number):
    from agent.production.produce import memory_filter
    from agent.production.produce import formation_menu as module
    from agent.production.produce.ops import dispatch
    from agent.production.produce.memory_positions import NEWEST_FIRST

    menu.open()
    menu.ensure_mode(mode)
    menu.ensure_tab('memory')
    menu.ensure_set(number)
    dispatch(dev.click, module.MEMORY_TILES[0])
    chosen = make_picker()
    for _ in range(module.WAIT_TRIES):
        if picker.picker_open(dev.ocr(dev.shoot())):
            break
        dev.sleep(module.WAIT_GAP)
    else:
        raise ValueError('未确认打开回忆选择页，未开始全量扫描。')
    before = memory_filter.read_state(chosen)
    ordered = memory_filter.prefer_newest(chosen)
    memories = picker.scan(chosen, directory / 'memory-inventory.json', close=False)
    if chosen.formation_may_have_changed or getattr(chosen, 'left_picker', False):
        raise ValueError('回忆选择页意外关闭，未提交自动编成。')
    if ordered:
        memories['order'] = NEWEST_FIRST
    if picker.picker_open(chosen.ocr(chosen.shoot())):
        if before.get('sort') and before != memory_filter.read_state(chosen):
            if not memory_filter.try_restore(chosen, before):
                logger.warning('未确认恢复扫描前的回忆排序')
        chosen.cancel()
    menu.wait_menu(why='回忆扫描后返回编成')
    return memories


def finish_deferred_memories(rt, *, account, style, memory_slot, keys):
    from .inventory_memories import refresh_memories

    if formation_account(rt) != account:
        return {'complete': False, 'pending': keys, 'reason': '无法核实原培育账号'}
    with _inventory_store(account) as store, formation_assets(what=('memory',)) as directory:
        return refresh_memories(rt, _formation_device(rt), store, style=style, refresh='incremental',
                                directory=directory, memory_slot=memory_slot, keys=keys)


def _support_stock(dev, menu, store, *, mode, number, refresh, summary):
    from agent.production.vision import support_screens as screens
    from agent.production.produce.ops import dispatch

    stock = _cached_supports(store) if store is not None and not refresh else None
    if not refresh and _usable_support_cache(stock):
        summary.update(support_source='cache', support_complete=stock.get('complete'), supports=len(stock['cards']))
        return stock

    menu.open()
    menu.ensure_mode(mode)
    menu.ensure_tab('support')
    menu.ensure_set(number)
    x, y = screens.FORMATION_TILES[0]
    dispatch(dev.click, (x + screens.TILE_W // 2, y + 59))
    summary['support_source'] = 'scan'
    stock = scan_support_inventory(dev)
    summary.update(support_complete=stock['complete'], support_scan=stock['scan_diagnostics'],
                   supports=len(stock['cards']))
    if not stock['scan_finished']:
        raise ValueError('支援卡库存未确认扫到底，未提交自动编成。')
    if store is not None and stock['cards']:
        _save_inventory(store, 'supports', stock)
    return stock


def _reserve_rental(stock, request, intent):
    """Reserve one external slot for scoring without modifying owned stock or promising the level."""
    from agent.production.brain import support_select

    sid = request.support_id
    if sid in (intent or {}).get('support', ()):
        raise ValueError('HIF 借卡：指定支援与导入方案的自有支援重复。请更换借卡或编成方案。')
    owned = support_select.normalize_inventory(stock)
    level = request.cards[sid].limits[-1]
    return dict(owned, cards=[c for c in owned.get('cards', ()) if c.get('support_card_id') != sid],
                rentals=[dict(support_card_id=sid, level=level)])


class _FormationVisit:
    """Keep a single device, observed account and slot selection through the write."""

    def __init__(self, rt, skin, report, *, mode, directory, what, options, arena):
        from .chinai77 import current_campaign

        self.rt, self.dev = rt, _formation_device(rt)
        self.skin, self.idol = skin, skin.replace('i_card-skin-', 'i_card-')
        self.mode, self.directory = mode, directory
        self.what, self.options = what, options
        self.arena = arena
        self.advisor = current_campaign() if mode == 'hif' else None
        self.report = report
        # A Switch preflight on this entry already established the current account.
        switches = getattr(arena, 'switches', None)
        self.account = getattr(switches, 'fresh_account', None) or formation_account(rt)
        if switches:
            switches.fresh_account = None
        self.slot_root = _inventory_root() / 'accounts' / self.account if self.account else None

    def make_picker(self):
        from .inventory_memories import memory_picker

        return memory_picker(self.rt, self.dev, advisor=self.advisor, sleep=self.rt.sleep)

    def _slots(self, store, consent, reuse_written):
        from agent.production.brain import formation_plan
        from agent.production.vision import support_screens

        targets = dict(consent or {})
        missing = [kind for kind in self.what if kind not in targets]
        if self.options.get('reserved_slots', True) and missing:
            rows = store.latest('formations')[1] if self.slot_root is not None and store is not None else ()
            for kind in missing:
                targets[kind] = formation_plan.pick_reserved(self.slot_root, self.mode, kind, self.idol, rows)
        return _qualifier_slots(self.dev, self.rt, support_screens.read_support_formation, targets, mode=self.mode,
                                previous_slots=self.slot_root if reuse_written else None, what=self.what)

    def read(self, consent, reuse_written, deferred):
        from agent.production.produce import memory_picker, formation_menu

        from .inventory_memories import for_formation

        menu = formation_menu.Menu(self.dev)
        summary = self.report['formation_inventory'] = {'account_bound': self.account is not None}
        self.supports = self.memories = self.positions = None
        with _inventory_store(self.account) as store:
            self.slots, self.blank_only = self._slots(store, consent, reuse_written)
            if 'support' in self.what:
                self.supports = _support_stock(self.dev, menu, store, mode=self.mode, number=self.slots['support'],
                                               refresh=self.options.get('refresh_support') is True, summary=summary)
            if 'memory' in self.what:
                style = _memory_style(self.skin) if store is not None else None
                slot = self.mode, self.slots['memory']
                scan = partial(_scan_whole_memories, menu, memory_picker, self.make_picker, self.dev,
                               self.directory, *slot)
                self.memories, self.positions = for_formation(
                    self.rt, self.dev, store, style=style, slot=slot, directory=self.directory, options=self.options,
                    deferred=deferred, summary=summary, read_all=scan)

    def plan(self, produce, main_attr, requested_rental):
        from agent.production.brain import formation_plan, formation_import

        intent, warning = formation_import.targets(self.options.get('blueprint'), self.skin, produce, self.what)
        if warning:
            self.report['formation_import'] = dict(warning=warning, applied=[])
        if intent and main_attr is None:
            main_attr = intent.get('main_attr')
        reserve = requested_rental is not None and 'support' in self.what and requested_rental.support_id
        supports = _reserve_rental(self.supports, requested_rental, intent) if reserve else self.supports
        plan = formation_plan.build(
            self.skin, support_inventory=supports, memory_inventory=self.memories, mode=produce,
            support_set=self.slots.get('support'), memory_set=self.slots.get('memory'),
            main_attr=main_attr, fixed_main=main_attr is not None,
            dedicated_support=self.advisor is not None or self.arena is not None)
        if intent:
            self.report['formation_import'] = formation_import.compose(plan, intent, supports, self.memories)
        if reserve and not plan['support'].get('error'):
            plan['support'].update(rental_estimated=True,
                                   rental_rule=dict(why='指定支援按该卡满级预估。实际等级以游戏内借卡结果为准。'))
        if self.advisor is not None:
            from .chinai77_lineup import apply_reference

            apply_reference(plan, supports, self.memories, self.advisor)
        if self.arena and 'support' in self.what:
            from .arena_support import prioritize

            prioritize(plan, supports, self.arena)
        for kind in self.what:
            if plan[kind].get('error'):
                raise ValueError(f"无法生成自动编成：{plan[kind]['error']}")
        for kind in FORMATION_KINDS:
            if kind not in self.what:
                plan.pop(kind, None)
        check_formation_plan(plan, skin=self.skin, produce=produce, what=self.what, slots=self.slots, main_attr=main_attr)
        self.report['formation_plan'] = plan
        return plan

    def write(self, plan):
        from agent.production.brain import formation_plan
        from agent.production.vision import support_screens as screens
        from agent.production.produce import formation_menu
        from agent.production.runtime import nav

        bind_banners = self.advisor is not None and 'memory' in self.what
        with ExitStack() as matching:
            if bind_banners:
                from agent.production.produce.formation_writer import match_memory_banners

                matching.enter_context(match_memory_banners())
            changes = formation_menu.run(
                self.dev, plan, self.mode, what=self.what, make_picker=self.make_picker, memory_positions=self.positions,
                read_formation=screens.read_support_formation, read_list=screens.read_support_list, blank_only=self.blank_only)
        if self.slot_root and (written := {kind: n for kind, n in self.slots.items() if changes.get(kind)}):
            formation_plan.record_slots(self.slot_root, self.mode, written, idol=self.idol)
        self.report['formation_changes'] = changes
        if bind_banners:
            from .chinai77_formation import selected_memories

            self.advisor.formation['written'] = changes.get('memory') or []
            try:
                self.advisor.formation['memories'] = selected_memories(plan, self.memories, self.advisor)
            except (LookupError, TypeError, ValueError) as error:
                self.advisor.issue('memory inventory', error)
        nav.goto_home(self.rt)


def build_qualifier_formation(rt, skin, formation, report, directory, *, consent=None,
                             mode='hif', produce=None, reuse_written=False, auto_main_attr=False,
                             what=FORMATION_KINDS, inventory_options=None, deferred_memory=None, requested_rental=None):
    """Plan from the current account's stock, then write the chosen presets."""
    arena = getattr(getattr(rt, 'raw_device', None), 'arena_training', None) if mode == 'hif' else None
    main_attr = None if auto_main_attr else formation['main_attr']
    if arena and auto_main_attr and 'support' in what:
        needs = arena.stats[:3]
        if max(needs) and needs.count(max(needs)) == 1:
            main_attr = ('Vo', 'Da', 'Vi')[needs.index(max(needs))]
    if not what:
        if auto_main_attr:
            from agent.production.brain import formation_plan as planner

            main_attr = planner.idol_info(skin, None, produce)['default_main']
        plan = {'main_attr': main_attr}
        report.update(formation_plan=plan, formation_changes={})
        return plan

    visit = _FormationVisit(rt, skin, report, mode=mode, directory=directory, what=what,
                            options=inventory_options or {}, arena=arena)
    visit.read(consent, reuse_written, deferred_memory)
    plan = visit.plan(produce, main_attr, requested_rental)
    visit.write(plan)
    return plan
