"""Account-scoped formation planning on the active Maa task.

List geometry, inventory fields and slot ownership follow matto49/hiro-gakumas-hero
df0d2ae9 tools/support_inventory.py, tool_device.py and cli/cmd_run.py
(AGPL-3.0-or-later). Scanning always uses the caller's device.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack, closing, contextmanager
from collections import Counter

from agent.production.store import Store, bind_store
from agent.production.state.idol_locks import remember_profile

from .hiro_inventory_account import formation_account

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


class _SupportList:
    LIST_SWIPE = (360, 960, 360, 685)
    LIST_SETTLE = 1.2
    LIST_HOLD_S = .3
    LIST_MAX_SCREENS = 40
    CONTROL_RETRIES = 3

    @staticmethod
    def aggregate_list(pages):
        cards, unknown = {}, []
        for index, page in enumerate(pages):
            for tile in page['cards']:
                if tile['partial']:
                    continue
                identity = tile.get('support_card_id')
                if not identity:
                    unknown.append(dict(screen=index, page=page.get('page'), level=tile.get('level'),
                                        breaks=tile.get('breaks'), attr=tile.get('attr')))
                    continue
                if identity not in cards:
                    fields = ('support_card_id', 'name', 'type', 'attr', 'rarity', 'level', 'breaks', 'new')
                    cards[identity] = dict({key: tile.get(key) for key in fields}, seen_in=['list'])
                else:
                    for key in ('level', 'breaks'):
                        if cards[identity][key] is None:
                            cards[identity][key] = tile.get(key)
        return dict(cards=cards, unknown=unknown, screens=len(pages))


def _support_inventory_tool():
    return _SupportList()


@contextmanager
def formation_assets(*, what=FORMATION_KINDS):
    with ExitStack() as scope:
        if 'support' in what:
            from agent.production.paths import resource
            from agent.production.vision import support

            folder = resource('assets/pack/support')
            if not (folder / 'index.json').is_file() or not (
                    (folder / 'support_features.npz').is_file() or any(folder.glob('*.png'))):
                raise ValueError('自动编成缺少 Hiro 支援卡图，可改用游戏内保存的套组。')
            scope.enter_context(support.inventory_gallery(folder))
        directory = None
        if 'memory' in what:
            directory = Path(scope.enter_context(TemporaryDirectory(prefix='gkh-hiro-formation-')))
        yield directory


def _wait_support_page(dev, read):
    from agent.production.produce import formation_menu as menu

    for _ in range(menu.WAIT_TRIES):
        page = read(dev.shoot())
        if page is not None:
            return page
        dev.sleep(menu.WAIT_GAP)
    raise ValueError('未到达预期的支援卡库存页。')


def _support_level_read(card):
    return type(card.get('level')) is int and card['level'] >= 1


def _support_breaks(card):
    rank = card.get('breaks')
    return rank if _support_level_read(card) and type(rank) is int and 0 <= rank <= 4 else None


def _support_observation(card):
    return {key: card[key] for key in ('support_card_id', 'col', 'row_y', 'level', 'breaks', 'attr', 'score', 'margin')
            if key in card}


def _support_position_matches(left, right, scroll=0):
    return (type(left.get('col')) is int and left['col'] == right.get('col')
            and type(left.get('row_y')) is int and type(right.get('row_y')) is int
            and abs(left['row_y'] - right['row_y'] - scroll) <= 4)


def _support_tiles_agree(left, right, *, include_breaks=True):
    left_rank, right_rank = _support_breaks(left), _support_breaks(right)
    return all(left.get(key) is None or right.get(key) is None or left[key] == right[key]
               for key in ('support_card_id', 'attr', 'level')) and (
        not include_breaks or left_rank is None or right_rank is None or left_rank == right_rank)


def _merge_support_viewport(page, fresh):
    """Use a second read only for the same card position in an independently anchored list."""
    if (not fresh or fresh.get('page') != page.get('page') or fresh.get('pages') != page.get('pages')
            or (fresh.get('controls') or {}).get('cancel') != page['controls']['cancel']):
        return page, 0
    visible = [card for card in page['cards'] if not card['partial']]
    reread = [card for card in fresh['cards'] if not card['partial']]

    pairs = []
    for card in visible:
        choices = [other for other in reread if _support_position_matches(card, other)]
        if len(choices) == 1 and sum(_support_position_matches(old, choices[0]) for old in visible) == 1:
            pairs.append((card, choices[0]))
    if any(not _support_tiles_agree(card, other) for card, other in pairs):
        return page, 0
    anchors = {card['support_card_id'] for card, other in pairs
               if card.get('support_card_id') and card['support_card_id'] == other.get('support_card_id')}
    if len(anchors) < 2:
        return page, 0

    seen = {card['support_card_id'] for card in visible if card.get('support_card_id')}
    recovered = {}
    for card, other in pairs:
        identifier = other.get('support_card_id')
        if not identifier or not _support_level_read(other):
            continue
        if card.get('support_card_id'):
            if _support_level_read(card):
                continue
        elif identifier in seen:
            continue  # A missing identity cannot take a card already visible in a different cell.
        if sum(row.get('support_card_id') == identifier for row in reread) != 1:
            continue
        seen.add(identifier)
        recovered[id(card)] = other
    if not recovered:
        return page, 0
    return dict(page, cards=[recovered.get(id(card), card) for card in page['cards']]), len(recovered)


def _support_known_art(card, screens, min_score):
    return (not card['partial'] and card.get('support_card_id')
            and (card.get('score') or 0) >= min_score
            and type(card.get('col')) is int and 0 <= card['col'] < len(screens.LIST_COLS)
            and type(card.get('row_y')) is int and screens.LIST_TOP <= card['row_y'] < screens.LIST_BOTTOM
            and card.get('attr_icon') in (None, card.get('attr')))


def _support_adjacent_pairs(before, after, screens, min_score):
    if ((before.get('page'), before.get('pages')) != (after.get('page'), after.get('pages'))
            or not (controls := before.get('controls'))
            or not controls.get('cancel') or controls != after.get('controls')):
        return None
    left, right = before['cards'], after['cards']
    left_counts = Counter(card.get('support_card_id') for card in left)
    right_counts = Counter(card.get('support_card_id') for card in right)

    right_anchors = {card['support_card_id']: card for card in right if _support_known_art(card, screens, min_score)}
    anchors = [(card, right_anchors[identifier])
               for card in left if _support_known_art(card, screens, min_score)
               and (identifier := card['support_card_id']) in right_anchors
               and left_counts[identifier] == right_counts[identifier] == 1]
    if len(anchors) < 2 or any(a['col'] != b['col'] for a, b in anchors):
        return None
    if (len({a['col'] for a, _ in anchors}) < 2
            and max(a['row_y'] for a, _ in anchors) - min(a['row_y'] for a, _ in anchors) <= 4):
        return None
    shifts = [a['row_y'] - b['row_y'] for a, b in anchors]
    low, high = min(shifts), max(shifts)
    stationary = -4 <= low <= high <= 4
    if high - low > 4 or (not stationary and not 4 < low <= high < screens.LIST_BOTTOM - screens.LIST_TOP):
        return None
    scroll = (low + high) // 2
    pairs = []
    for card in left:
        matches = [other for other in right if _support_position_matches(card, other, scroll)]
        if not matches:
            continue
        if len(matches) != 1:
            return None
        other, = matches
        if (sum(_support_position_matches(row, other, scroll) for row in left) != 1
                or not _support_tiles_agree(card, other, include_breaks=not (card['partial'] or other['partial']))):
            return None
        pairs.append((card, other))
    return stationary, pairs, anchors


def _merge_adjacent_support_viewports(pages, screens, min_score):
    """Recover missing fields from uniquely aligned cells in original adjacent viewports."""
    changes, conflicting = {}, set()
    aligned = [_support_adjacent_pairs(a, b, screens, min_score) for a, b in zip(pages, pages[1:])]
    # Anchors prove the scroll. A new identity also needs agreement on that card
    # itself in two originally observed viewports, including a stationary tail.
    twice_seen = {id(card) for match in aligned if match for a, b in match[2] if a is not b for card in (a, b)}

    def visible_level(card):
        y = card['row_y']
        return (_support_level_read(card) and screens.LIST_TOP <= y + screens.LEVEL_BOX[1]
                and y + screens.LEVEL_BOX[3] <= screens.LIST_BOTTOM)

    def proposal(card, donor, own_cards, donor_cards):
        if card['partial']:
            return
        current, other = card.get('support_card_id'), donor.get('support_card_id')
        updates = {}
        if not current and other and id(donor) in twice_seen:
            if (not (visible_level(card) or visible_level(donor))
                    or any(row.get('support_card_id') == other for row in own_cards)
                    or sum(row.get('support_card_id') == other for row in donor_cards) != 1):
                return
            updates.update({key: donor[key] for key in ('support_card_id', 'name', 'type', 'attr', 'rarity')
                            if key in donor})
            updates['breaks'] = None
        if (current or updates) and visible_level(donor) and (not _support_level_read(card) or updates):
            has_owner = (_support_known_art(donor, screens, min_score)
                         and other == (current or updates.get('support_card_id')))
            if donor['partial']:
                has_owner = (_support_known_art(card, screens, min_score) and card.get('attr') is not None
                             and card['attr'] == donor.get('attr_icon')
                             and sum(row.get('support_card_id') == current for row in own_cards) == 1)
            if has_owner:
                complete_rank = (not donor['partial']
                                 and donor['row_y'] + screens.BREAK_Y + screens.BREAK_R <= screens.LIST_BOTTOM)
                updates.update(level=donor['level'], breaks=_support_breaks(donor) if complete_rank else None)
        if not updates:
            return
        key = id(card)
        old = changes.setdefault(key, {})
        if old.get('breaks') is not None and updates.get('breaks') is None:
            updates.pop('breaks', None)
        if any(name in old and old[name] != value for name, value in updates.items()
               if name != 'breaks' or old.get(name) is not None):
            conflicting.add(key)
        old.update(updates)

    for before, after, match in zip(pages, pages[1:], aligned):
        if match is None or match[0]:
            continue
        for card, other in match[1]:
            proposal(card, other, before['cards'], after['cards'])
            proposal(other, card, after['cards'], before['cards'])
    for page in pages:
        identities = Counter((changes.get(id(card), {}) if id(card) not in conflicting else {}).get(
            'support_card_id', card.get('support_card_id')) for card in page['cards'])
        conflicting.update(id(card) for card in page['cards'] if not card.get('support_card_id')
                           and (identifier := changes.get(id(card), {}).get('support_card_id'))
                           and identities[identifier] > 1)
    accepted = changes.keys() - conflicting
    stationary_tail = bool(aligned and aligned[-1] and aligned[-1][0])
    if not accepted:
        return pages, 0, stationary_tail
    return [dict(page, cards=[dict(card, **changes[id(card)]) if id(card) in accepted else card
                              for card in page['cards']]) for page in pages], len(accepted), stationary_tail


def _support_scan_diagnostics(pages, inventory, status, limit, *, rereads, recovered):
    """Separate lost coverage from unread observations, without inventing card identities."""
    seen = set()
    idle = duplicates = 0
    issues = []
    positions = {}
    for screen, page in enumerate(pages, 1):
        cards = [card for card in page['cards'] if not card['partial']]
        ids = Counter(card['support_card_id'] for card in cards if card.get('support_card_id'))
        idle = 0 if ids.keys() - seen else idle + 1
        seen.update(ids)
        duplicates += sum(ids.values())
        issues.extend(dict(reason='duplicate_id_on_screen', screen=screen, support_card_id=card_id)
                      for card_id, count in ids.items() if count > 1)
        for card in cards:
            observed = dict(screen=screen, **_support_observation(card))
            if card_id := card.get('support_card_id'):
                positions.setdefault(card_id, []).append(observed)
            else:
                issues.append(dict(reason='identity', **observed))
    levels = {
        card_id for card_id, observations in positions.items()
        if len({row['level'] for row in observations if _support_level_read(row)}) > 1
    }
    breaks = {card_id: {rank for row in observations if (rank := _support_breaks(row)) is not None}
              for card_id, observations in positions.items()}
    issues.extend(dict(reason='conflicting_level', observations=positions[card_id]) for card_id in sorted(levels))
    issues.extend(dict(reason='conflicting_breaks', observations=positions[card_id])
                  for card_id, ranks in sorted(breaks.items()) if len(ranks) > 1)
    issues.extend(dict(reason='level', observations=positions[card_id])
                  for card_id, card in inventory['cards'].items() if not _support_level_read(card))
    if len(pages) >= limit:
        stop = 'screen_limit'
    elif status.get('completed') is not True:
        stop = 'close_unverified' if pages else 'list_unverified'
    else:
        # The fixed scanner's status only confirms cancellation; it also needs
        # a recognized tail with its usual two consecutive no-new-ID reads.
        stop = 'end_observed' if idle >= 2 and ids else 'end_unverified'
    return dict(stop=stop, screens=len(pages), rereads=rereads, recovered=recovered,
                duplicate_observations=duplicates - len(seen), issues=issues), levels, breaks


def _support_pages(dev, read, tool):
    """Scan the current Maa list. Never open a second device or move a page with no cancel control."""
    from agent.production.produce.ops import dispatch

    from .hiro_support_detail import supplement

    pages, seen = [], set()
    known_levels = set()
    last_detail_page = None
    idle = rereads = recovered = 0

    def observe():
        for attempt in range(tool.CONTROL_RETRIES + 1):
            if attempt:
                dev.sleep(1.)
            page = read(dev.shoot())
            if page and (page.get('controls') or {}).get('cancel'):
                return page
        return None

    _wait_support_page(dev, read)
    page = observe()
    while page and len(pages) < tool.LIST_MAX_SCREENS:
        page = observe()
        if not page:
            break
        if any(not card['partial'] and (not card.get('support_card_id') or not _support_level_read(card))
               for card in page['cards']):
            rereads += 1
            fresh = read(dev.shoot())
            if not fresh or (fresh.get('controls') or {}).get('cancel') != page['controls']['cancel']:
                page = None
                break
            page, repaired = _merge_support_viewport(page, fresh)
            recovered += repaired
            # The end-of-list check can observe the same viewport twice more.
            # A missed detail should not keep reopening on that stationary tail.
            view = (page.get('page'), tuple((c.get('col'), c.get('row_y'), c.get('support_card_id'), c.get('level'))
                                            for c in page['cards']))
            if view != last_detail_page:
                last_detail_page = view
                page = supplement(dev, page, observe, known_levels)
                if page is None:
                    break
        else:
            last_detail_page = None
        known_levels.update(c['support_card_id'] for c in page['cards']
                            if not c['partial'] and c.get('support_card_id') and _support_level_read(c))
        pages.append(page)
        ids = {c['support_card_id'] for c in page['cards'] if not c['partial'] and c.get('support_card_id')}
        idle = 0 if ids - seen else idle + 1
        seen.update(ids)
        if idle >= 2 or len(pages) == tool.LIST_MAX_SCREENS:
            break
        dev.swipe(*tool.LIST_SWIPE, duration=1., hold=tool.LIST_HOLD_S)
        dev.sleep(tool.LIST_SETTLE)
    if page is not None:
        dispatch(dev.click, page['controls']['cancel'])
    return pages, {'completed': page is not None}, rereads, recovered


def scan_support_inventory(dev):
    """Keep the pinned reader and aggregation rules on the caller's active Maa device."""
    from agent.production.vision import support
    from agent.production.vision import support_screens as screens

    tool = _support_inventory_tool()
    with screens.inventory_levels():
        pages, status, rereads, recovered = _support_pages(dev, screens.read_support_list, tool)
    inventory = tool.aggregate_list(pages)
    diagnostics, conflicting_levels, supported_breaks = _support_scan_diagnostics(
        pages, inventory, status, tool.LIST_MAX_SCREENS, rereads=rereads, recovered=recovered,
    )
    min_score = support.MIN_SCORE
    aligned, filled, stationary_tail = _merge_adjacent_support_viewports(pages, screens, min_score)
    if filled:
        stop, duplicate_observations = diagnostics['stop'], diagnostics['duplicate_observations']
        originally_incomplete = bool(diagnostics['issues'])
        inventory = tool.aggregate_list(aligned)
        diagnostics, conflicting_levels, supported_breaks = _support_scan_diagnostics(
            aligned, inventory, status, tool.LIST_MAX_SCREENS, rereads=rereads, recovered=recovered,
        )
        diagnostics.update(stop=stop, duplicate_observations=duplicate_observations, adjacent_recovered=filled)
        if stop == 'end_observed' and originally_incomplete and not diagnostics['issues'] and not stationary_tail:
            diagnostics['issues'].append(dict(reason='adjacent_tail_unverified'))
    detail_reads = sum(bool(c.get('detail')) for page in pages for c in page['cards'])
    if detail_reads:
        diagnostics['detail_recovered'] = detail_reads
    finished = diagnostics['stop'] == 'end_observed'
    # The planner defaults unknown levels to 1. Use only observed levels.
    known = {}
    for card, row in inventory['cards'].items():
        if card in conflicting_levels or not _support_level_read(row):
            continue
        # Hiro may keep the first rank even when that observation's unread
        # level left the breakthrough markers' digit layout unknown.
        ranks = supported_breaks[card]
        rank = next(iter(ranks)) if len(ranks) == 1 else None
        row = dict(row, breaks=rank)
        if type(rank) is int and 1 <= rank <= 4:
            row['limit_rank'] = f'SupportCardLevelLimitRank__{rank}'
        known[card] = row
    unread_levels = len(inventory['cards']) - len(known)
    return dict(inventory, cards=known, scan_finished=finished, unread_levels=unread_levels,
                scan_diagnostics=diagnostics, complete=finished and not diagnostics['issues'])


def _usable_support_cache(supports):
    """A finished list can have unread tiles. Only the observed cards go to the planner."""
    if not supports or not supports.get('cards') or supports.get('source') == 'formations':
        return False
    if supports.get('scan_finished') is not None:
        return supports['scan_finished']
    # Older Maa lists include unknown tiles and a page count, without a separate end flag.
    screens = supports.get('screens')
    return type(screens) is not int or 0 < screens < _support_inventory_tool().LIST_MAX_SCREENS


def _cached_supports(store):
    supports = store.latest_raw('supports')
    if not supports:
        return None
    # Legacy lists can contain cards without a level. The planner would assume level 1.
    rows = supports.get('cards') or {}
    known = {key: card for key, card in rows.items() if key and _support_level_read(card)}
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
    from agent.production.paths import user_root

    return user_root() / 'hiro-formation'


@contextmanager
def _inventory_store(account):
    remember_profile(account)
    if account is None:
        with bind_store(None):
            yield None
        return
    store = Store(_inventory_root() / 'hiro.db')
    with closing(store.db):
        store.switch_account(account)
        with store.bound():
            yield store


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
    from agent.production.produce import formation_menu as module
    from agent.production.produce.ops import dispatch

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
    memories = picker.scan(chosen, directory / 'memory-inventory.json')
    if chosen.formation_may_have_changed or getattr(chosen, 'left_picker', False):
        raise ValueError('回忆选择页意外关闭，未提交自动编成。')
    menu.wait_menu(why='回忆扫描后返回编成')
    return memories


def finish_deferred_memories(rt, *, account, style, memory_slot, keys):
    from .hiro_inventory_memories import refresh_memories

    if formation_account(rt) != account:
        return {'complete': False, 'pending': keys, 'reason': '无法核实原培育账号'}
    with _inventory_store(account) as store, formation_assets(what=('memory',)) as directory:
        return refresh_memories(rt, _formation_device(rt), store, style=style, refresh='incremental',
                                directory=directory, memory_slot=memory_slot, keys=keys)


def build_qualifier_formation(rt, skin, formation, report, directory, *, consent=None,
                             mode='hif', produce=None, reuse_written=False, auto_main_attr=False,
                             what=FORMATION_KINDS, inventory_options=None, deferred_memory=None):
    """Plan from the current account's stock, then write the chosen presets."""
    main_attr = None if auto_main_attr else formation['main_attr']
    if not what:
        if auto_main_attr:
            from agent.production.brain import formation_plan as planner

            main_attr = planner.idol_info(skin, None, produce)['default_main']
        plan = {'main_attr': main_attr}
        report.update(formation_plan=plan, formation_changes={})
        return plan

    from agent.route.chinai77 import current_campaign
    from agent.production.brain import formation_plan as planner
    from agent.production.vision import support_screens as screens
    from agent.production.produce import memory_picker as picker
    from agent.production.produce import formation_menu as menu_module
    from agent.production.runtime import nav
    from agent.production.produce.ops import dispatch

    dev = _formation_device(rt)
    advisor = current_campaign() if mode == 'hif' else None

    def make_picker():
        reader = picker.Picker(dev.shoot, dev.click,
            lambda *points: dev.swipe(*points, duration=picker.SWIPE_DURATION, hold=picker.SWIPE_HOLD),
            ocr=dev.ocr, clock=rt.clock, sleep=rt.sleep)
        if advisor is not None:
            from agent.route.chinai77_formation import observe_picker

            observe_picker(reader, advisor)
        return reader

    menu = menu_module.Menu(dev)
    account = formation_account(rt)
    slot_root = _inventory_root() / 'accounts' / account if account else None
    options = inventory_options or {}
    inventory = report['formation_inventory'] = {'account_bound': account is not None}
    supports = memories = None
    idol = skin.replace('i_card-skin-', 'i_card-')
    with _inventory_store(account) as store:
        targets = dict(consent or {})
        if options.get('reserved_slots', True) and any(kind not in targets for kind in what):
            rows = store.latest('formations')[1] if slot_root is not None and store is not None else ()
            for kind in what:
                if kind not in targets:
                    targets[kind] = planner.pick_reserved(slot_root, mode, kind, idol, rows)
        slots, blank_only = _qualifier_slots(dev, rt, screens.read_support_formation, targets, mode=mode,
                                            previous_slots=slot_root if reuse_written else None, what=what)
        if 'support' in what:
            full_refresh = options.get('refresh_support') is True
            supports = _cached_supports(store) if store is not None and not full_refresh else None
            if full_refresh or not _usable_support_cache(supports):
                menu.open()
                menu.ensure_mode(mode)
                menu.ensure_tab('support')
                menu.ensure_set(slots['support'])
                x, y = screens.FORMATION_TILES[0]
                dispatch(dev.click, (x + screens.TILE_W // 2, y + 59))
                inventory['support_source'] = 'scan'
                supports = scan_support_inventory(dev)
                inventory['support_complete'] = supports['complete']
                inventory['support_scan'] = supports['scan_diagnostics']
                inventory['supports'] = len(supports['cards'])
                if not supports['scan_finished']:
                    raise ValueError('支援卡库存未确认扫到底，未提交自动编成。')
                if store is not None and supports['cards']:
                    _save_inventory(store, 'supports', supports)
            else:
                inventory['support_source'] = 'cache'
                inventory['support_complete'] = supports.get('complete')
            inventory['supports'] = len(supports['cards'])
        if 'memory' in what:
            if store is None:
                memories = _scan_whole_memories(menu, picker, make_picker, dev, directory, mode, slots['memory'])
                inventory['memory_source'] = 'scan'
            else:
                from .hiro_inventory_memories import refresh_memories

                style = _memory_style(skin)
                memories = store.memories_for_plan(style)
                requested = options.get('refresh_memory', 'cache')
                refresh = requested
                keys = None
                if refresh == 'cache' and not (memories and memories.get('complete')):
                    refresh = 'incremental'
                    from agent.production.state.memory_slices import slices_for_plan

                    keys = slices_for_plan(style)
                elif refresh == 'cache' and deferred_memory is not None and options.get('scan_before_start') is True:
                    refresh = 'before-start'
                if refresh != 'cache':
                    result = refresh_memories(rt, dev, store, style=style, refresh=refresh,
                                              directory=directory, memory_slot=(mode, slots['memory']), keys=keys)
                    inventory['memory_refresh'] = result
                    if result.get('home_returned') is False:
                        raise ValueError('回忆刷新后未回到首页，未进入编成。')
                    # Hiro's full collection falls back to the whole list only after the filter is reset.
                    can_retry_whole = keys is not None or refresh == 'full'
                    if can_retry_whole and result.get('filter_error') and result.get('filter_reset'):
                        memories = _scan_whole_memories(menu, picker, make_picker, dev, directory, mode, slots['memory'])
                        if memories.get('complete'):
                            _save_inventory(store, 'memories', memories)
                        inventory['memory_whole_scan_complete'] = bool(memories.get('complete'))
                    else:
                        memories = store.memories_for_plan(style)
                    if (requested != 'cache' or keys is not None) and not (
                        result['complete'] or inventory.get('memory_whole_scan_complete')
                    ):
                        raise ValueError('回忆刷新未完成，已保留成功读到的分组。')
                    if refresh == 'before-start' and result['pending'] and deferred_memory is not None:
                        deferred_memory.update(account=account, style=style, memory_slot=(mode, slots['memory']),
                                               keys=result['pending'])
                inventory['memory_source'] = 'cache' if refresh == 'cache' else 'refresh'
            if not memories or not memories.get('complete'):
                raise ValueError('回忆库存扫描未完成，未提交自动编成。')
            inventory.update(memories=len(memories['entries']), memory_complete=True)
    plan = planner.build(skin, support_inventory=supports,
        memory_inventory=memories,
        support_set=slots.get('support'), memory_set=slots.get('memory'),
        main_attr=main_attr, fixed_main=not auto_main_attr, mode=produce)
    if advisor is not None and not getattr(advisor, 'package_mode', False):
        from agent.route.chinai77_lineup import apply_reference

        apply_reference(plan, supports, memories, advisor)
    for kind in what:
        if plan[kind].get('error'):
            raise ValueError(f"无法生成自动编成：{plan[kind]['error']}")
    for kind in FORMATION_KINDS:
        if kind not in what:
            plan.pop(kind, None)
    check_formation_plan(plan, skin=skin, produce=produce, what=what, slots=slots, main_attr=main_attr)
    report['formation_plan'] = plan
    with ExitStack() as matching:
        if advisor is not None and 'memory' in what:
            from agent.production.produce.formation_writer import match_memory_banners

            matching.enter_context(match_memory_banners())
        changes = menu_module.run(dev, plan, mode, what=what, make_picker=make_picker,
            read_formation=screens.read_support_formation, read_list=screens.read_support_list, blank_only=blank_only)
    if slot_root and (written := {kind: slots[kind] for kind in slots if changes.get(kind)}):
        planner.record_slots(slot_root, mode, written, idol=idol)
    report['formation_changes'] = changes
    if advisor is not None and 'memory' in what:
        from agent.route.chinai77_formation import selected_memories

        advisor.formation['written'] = changes.get('memory') or []
        try:
            advisor.formation['memories'] = selected_memories(plan, memories, advisor)
        except (LookupError, TypeError, ValueError) as error:
            advisor.issue('memory inventory', error)
    nav.goto_home(rt)
    return plan
