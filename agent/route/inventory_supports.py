"""Read one support inventory, keeping unread or conflicting tiles out of the plan.

List geometry, collection fields and end-of-list behavior follow matto49/hiro-gakumas-hero
df0d2ae9 tools/support_inventory.py and tool_device.py (AGPL-3.0-or-later).
"""

from collections import Counter

LIST_SWIPE = (360, 960, 360, 685)
LIST_SETTLE = 1.2
LIST_HOLD_S = .3
LIST_MAX_SCREENS = 40
CONTROL_RETRIES = 3

_TILE_FIELDS = ('support_card_id', 'name', 'type', 'attr', 'rarity', 'level', 'breaks', 'new')


def _wait_support_page(dev, read):
    from agent.production.produce import formation_menu as menu

    for _ in range(menu.WAIT_TRIES):
        page = read(dev.shoot())
        if page is not None:
            return page
        dev.sleep(menu.WAIT_GAP)
    raise ValueError('未到达预期的支援卡库存页。')


def level_read(card):
    return type(card.get('level')) is int and card['level'] >= 1


def _support_breaks(card):
    rank = card.get('breaks')
    return rank if level_read(card) and type(rank) is int and 0 <= rank <= 4 else None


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
        if not identifier or not level_read(other):
            continue
        if card.get('support_card_id'):
            if level_read(card):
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
        return (level_read(card) and screens.LIST_TOP <= y + screens.LEVEL_BOX[1]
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
        if (current or updates) and visible_level(donor) and (not level_read(card) or updates):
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


def _support_observations(pages, status, *, rereads, recovered):
    """Use the same physical rows for the inventory and its coverage diagnostics."""
    known, unknown = {}, []
    inventory = dict(cards=known, unknown=unknown, screens=len(pages))
    ids = Counter()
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
                if card_id not in known:
                    known[card_id] = dict({key: card.get(key) for key in _TILE_FIELDS}, seen_in=['list'])
                else:
                    for key in ('level', 'breaks'):
                        if known[card_id][key] is None:
                            known[card_id][key] = card.get(key)
            else:
                # The list index is zero-based. The operator-facing diagnostics use one-based screens.
                unknown.append(dict(screen=screen - 1, page=page.get('page'), level=card.get('level'),
                                    breaks=card.get('breaks'), attr=card.get('attr')))
                issues.append(dict(reason='identity', **observed))
    levels = {
        card_id for card_id, observations in positions.items()
        if len({row['level'] for row in observations if level_read(row)}) > 1
    }
    breaks = {card_id: {rank for row in observations if (rank := _support_breaks(row)) is not None}
              for card_id, observations in positions.items()}
    issues.extend(dict(reason='conflicting_level', observations=positions[card_id]) for card_id in sorted(levels))
    issues.extend(dict(reason='conflicting_breaks', observations=positions[card_id])
                  for card_id, ranks in sorted(breaks.items()) if len(ranks) > 1)
    issues.extend(dict(reason='level', observations=positions[card_id])
                  for card_id, card in inventory['cards'].items() if not level_read(card))
    if len(pages) >= LIST_MAX_SCREENS:
        stop = 'screen_limit'
    elif status.get('completed') is not True:
        stop = 'close_unverified' if pages else 'list_unverified'
    else:
        # The fixed scanner's status only confirms cancellation; it also needs
        # a recognized tail with its usual two consecutive no-new-ID reads.
        stop = 'end_observed' if idle >= 2 and ids else 'end_unverified'
    diagnostics = dict(stop=stop, screens=len(pages), rereads=rereads, recovered=recovered,
                       duplicate_observations=duplicates - len(seen), issues=issues)
    return inventory, diagnostics, levels, breaks


def _support_pages(dev, read):
    """Scan the current Maa list. Never open a second device or move a page with no cancel control."""
    from agent.production.produce.ops import dispatch

    from .support_detail import supplement

    pages, seen = [], set()
    known_levels = set()
    last_detail_page = None
    idle = rereads = recovered = 0

    def observe():
        for attempt in range(CONTROL_RETRIES + 1):
            if attempt:
                dev.sleep(1.)
            page = read(dev.shoot())
            if page and (page.get('controls') or {}).get('cancel'):
                return page
        return None

    _wait_support_page(dev, read)
    page = observe()
    while page and len(pages) < LIST_MAX_SCREENS:
        page = observe()
        if not page:
            break
        if any(not card['partial'] and (not card.get('support_card_id') or not level_read(card))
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
                            if not c['partial'] and c.get('support_card_id') and level_read(c))
        pages.append(page)
        ids = {c['support_card_id'] for c in page['cards'] if not c['partial'] and c.get('support_card_id')}
        idle = 0 if ids - seen else idle + 1
        seen.update(ids)
        if idle >= 2 or len(pages) == LIST_MAX_SCREENS:
            break
        dev.swipe(*LIST_SWIPE, duration=1., hold=LIST_HOLD_S)
        dev.sleep(LIST_SETTLE)
    if page is not None:
        dispatch(dev.click, page['controls']['cancel'])
    return pages, {'completed': page is not None}, rereads, recovered


def scan_support_inventory(dev):
    """Keep the pinned reader and aggregation rules on the caller's active Maa device."""
    from agent.production.vision import support
    from agent.production.vision import support_screens as screens

    with screens.inventory_levels():
        pages, status, rereads, recovered = _support_pages(dev, screens.read_support_list)
    inventory, diagnostics, conflicting_levels, supported_breaks = _support_observations(
        pages, status, rereads=rereads, recovered=recovered)
    aligned, filled, stationary_tail = _merge_adjacent_support_viewports(pages, screens, support.MIN_SCORE)
    if filled:
        stop, duplicate_observations = diagnostics['stop'], diagnostics['duplicate_observations']
        originally_incomplete = bool(diagnostics['issues'])
        inventory, diagnostics, conflicting_levels, supported_breaks = _support_observations(
            aligned, status, rereads=rereads, recovered=recovered)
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
        if card in conflicting_levels or not level_read(row):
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
