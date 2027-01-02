"""Reconcile physical exam zones, overlap and unresolved cells from visible pages.

A partial second page may improve an unknown observation. It cannot erase
conflicting observations of the same physical position.
"""

import re
import unicodedata

from agent.production.vision import ocr, deck

_ZONE_NAMES = {'手札': 'hand', '山札': 'deck', '捨札': 'grave', '除外': 'lost', '保留': 'hold'}
_ZONE_LABEL = re.compile(r'(手札|山札|捨[札礼]|除外|保留)\s*\(\s*(\d+)\s*\)')
_PRECEDING_ZONE = {'deck': 'hand', 'grave': 'deck', 'lost': 'grave', 'hold': 'lost'}
OPENING_ZONES = {'hand', 'deck', 'grave'}
LAYOUT_JITTER = 4


def forward_view(previous, current, pitch):
    """Require upward list motion before giving a new viewport its own retry."""
    if previous['total_cards'] is None or current['total_cards'] != previous['total_cards']:
        return False
    old_headings, new_headings = previous.get('headings', ()), current.get('headings', ())
    prior = {row['zone']: (row['count'], row['y']) for row in old_headings}
    if len(prior) != len(old_headings) or len({row['zone'] for row in new_headings}) != len(new_headings):
        return False
    shared = [(prior[row['zone']], (row['count'], row['y'])) for row in new_headings
              if row['zone'] in prior]
    if any(old[0] != new[0] for old, new in shared):
        return False
    shifts = [old[1] - new[1] for old, new in shared]
    if not shifts:
        def rows(page):
            sections = {zone: part['cards'] for zone, part in page.get('physical_zones', {}).items()}
            sections[None] = page.get('unlabelled_cards', ())
            return {zone: viewport_rows(cells, pitch) for zone, cells in sections.items() if cells}

        new_rows = rows(current)
        for old_zone, old in rows(previous).items():
            for new_zone, new in new_rows.items():
                if old is not None and new is not None and (old_zone == new_zone or None in (old_zone, new_zone)):
                    step = scroll_step(old, new, (), ())
                    if step is not None:
                        shifts.append(step[1])
    return bool(shifts) and min(shifts) > LAYOUT_JITTER and max(shifts) - min(shifts) <= LAYOUT_JITTER


def view_positions(page):
    groups = {zone: part['cards'] for zone, part in page['physical_zones'].items()}
    groups[None] = page.get('unlabelled_cards', ())
    found = {(zone, card['row'], card['col']): card for zone, cards in groups.items() for card in cards}
    return found if len(found) == sum(map(len, groups.values())) else None


def rebound_view(previous, current, *, max_shift=24, allow_unlabelled=False):
    """Identify the same physical viewport for navigation, even with unread cells."""
    if current is None or previous['total_cards'] is None or current['total_cards'] != previous['total_cards']:
        return False
    before, after = previous['headings'], current['headings']
    if (not before and (not allow_unlabelled or previous['physical_zones'] or current['physical_zones'])
            or [(row['zone'], row['count']) for row in before] != [(row['zone'], row['count']) for row in after]
            or len({row['zone'] for row in before}) != len(before)):
        return False
    shifts = [new['y'] - old['y'] for old, new in zip(before, after, strict=True)]

    old, new = view_positions(previous), view_positions(current)
    if old is None or new is None or old.keys() != new.keys():
        return False
    anchors, columns = set(), set()
    for key, a in old.items():
        b = new[key]
        if not a.get('center') or not b.get('center') or abs(a['center'][0] - b['center'][0]) > LAYOUT_JITTER:
            return False
        shifts.append(b['center'][1] - a['center'][1])
        if a['card_id'] is not None and b['card_id'] is not None:
            if a['card_id'] != b['card_id']:
                return False
            anchors.add(a['card_id'])
            columns.add(key[2])
    return (len(anchors) >= 3 and len(columns) >= 2 and max(abs(shift) for shift in shifts) <= max_shift
            and max(shifts) - min(shifts) <= LAYOUT_JITTER)


def read_headings(image, view):
    left, top, _, bottom = view
    headings = []
    for row in ocr.screen_texts(image, (left + 16, top - 15, 215, bottom - top + 15)):
        if match := _ZONE_LABEL.search(unicodedata.normalize('NFKC', row.text)):
            label = match[1].replace('捨礼', '捨札')
            headings.append((row.rect.y1, row.rect.y2, _ZONE_NAMES[label], int(match[2])))
    return sorted(headings)


def heading_receipts(headings):
    return [dict(zone=zone, count=count, y=y) for y, _, zone, count in headings]


def cell_receipt(cards):
    unread = []
    for card in cards:
        missing = [name for name, kind in (('card_id', str), ('upgrade', int), ('customized', bool))
                   if type(card.get(name)) is not kind]
        if missing:
            unread.append(dict(row=card.get('row'), column=card.get('col'), missing=missing))
    return dict(cells=len(cards), unread=unread)


def read_page(image, known_counts=None, *, verify_zones=False):
    left, top, right, bottom = deck.LIST_VIEW

    def read_rows(region):
        # The zoned reader replaces Hiro's read_deck_list. Keep its row
        # filtering too: a clipped tile in column 3 is not a new last row.
        return deck._left_filled_rows(deck.read_card_grid(image, region, 'list'))

    headings = read_headings(image, deck.LIST_VIEW)
    observed = heading_receipts(headings)
    # After scrolling, the preceding section's heading can be above the
    # viewport. Its cells stop at the next visible section heading.
    if headings and known_counts is not None:
        preceding = _PRECEDING_ZONE.get(headings[0][2])
        if preceding in known_counts:
            headings.insert(0, (top, top, preceding, known_counts[preceding]))
    zones = {}
    for i, (_, start, zone, count) in enumerate(headings):
        end = min(bottom, headings[i + 1][0]) if i + 1 < len(headings) else bottom
        start = max(top, start)
        if count and end - start >= deck.GEOMETRY['list']['cell'] - 8:
            cells = read_rows((left, start, right, end))
        else:
            cells = []
        zones[zone] = {'count': count, 'cards': cells}
        if known_counts is not None:
            known_counts[zone] = count
    page = finish([{'total_cards': deck.read_deck_size(image), 'zones': zones}],
                            verify_zones=verify_zones)
    page['headings'] = observed
    page['physical_zones'] = zones
    page['pieces'] = {name: cell_receipt(part['cards']) for name, part in zones.items()}
    if not headings and known_counts:
        # A long zone can fill the whole viewport after its heading scrolls away.
        cells = read_rows(deck.LIST_VIEW)
        if len(getattr(image, 'shape', ())) == 3:
            sample = image[top:bottom, left + 70:right - 70]
            pale = (sample.min(axis=2) > 200) & (sample.max(axis=2) - sample.min(axis=2) < 25)
            panel_rows = pale.mean(axis=1) > .75
            for cell in cells:
                if rect := cell.get('rect'):
                    _, y, _, height = rect
                    if panel_rows[max(0, y - top):y + height - top].sum() >= height / 2:
                        # The detail panel covers most of this tile's art. Its
                        # remaining location can align rows, not certify a face.
                        cell['preview_occluded'] = True
        page['unlabelled_cards'] = cells
    return page


def verify_merged_cells(screens, merged):
    """Keep all exact readings of each cell in Hiro's overlapping rows."""
    rows_seen = 0
    observations = {}
    conflicts = {}
    for cards, added in zip(screens, merged['new_rows'], strict=True):
        rows = {row: index for index, row in enumerate(sorted({card['row'] for card in cards}))}
        offset = rows_seen + added - len(rows)
        for card in cards:
            if card['card_id'] is None:
                continue
            key = offset + rows[card['row']], card['col']
            recorded = observations.setdefault(key, {})
            for field in ('card_id', 'upgrade', 'customized', 'customizations'):
                value = card.get(field)
                if value is not None and recorded.setdefault(field, value) != value:
                    conflicts[(key, field)] = dict(row=key[0], column=key[1], field=field)
            if card.get('offhand_grade_verified'):
                recorded['offhand_grade_verified'] = True
            if card.get('positive_upgrade_badge'):
                recorded['positive_upgrade_badge'] = True
            if card.get('upgrade_verified_by_detail_effects'):
                recorded['upgrade_verified_by_detail_effects'] = True
        rows_seen += added
    for key, recorded in observations.items():
        if (recorded.get('positive_upgrade_badge') and recorded.get('upgrade') == 0
                and not recorded.get('upgrade_verified_by_detail_effects')):
            conflicts[(key, 'upgrade')] = dict(row=key[0], column=key[1], field='upgrade')
    if conflicts:
        return list(conflicts.values())
    for card in merged['cards']:
        fields = observations.get((card['row'], card['col']), {})
        card.update({name: value for name, value in fields.items()
                     if name not in ('positive_upgrade_badge', 'upgrade_verified_by_detail_effects')})
    return []


def viewport_rows(cards, pitch, *, partial=False):
    rows = {}
    for card in cards:
        center = card.get('center')
        if not center or len(center) != 2:
            return None
        row = rows.setdefault(card['row'], {})
        if card['col'] in row:
            return None
        row[card['col']] = card
    ordered = [rows[index] for index in sorted(rows)]
    if not ordered or any(not row.keys() <= {0, 1, 2, 3}
                          or (not partial or i not in (0, len(ordered) - 1)) and set(row) != set(range(len(row)))
                          for i, row in enumerate(ordered)):
        return None
    if any(abs(cell['center'][1] - row[min(row)]['center'][1]) > LAYOUT_JITTER
           for row in ordered for cell in row.values()):
        return None
    if any(abs(b[min(b)]['center'][1] - a[min(a)]['center'][1] - pitch) > LAYOUT_JITTER
           for a, b in zip(ordered, ordered[1:], strict=False)):
        return None
    return ordered


def scroll_step(previous, current, previous_headings, current_headings, *,
                           partial=False, bracketed=False, allow_unread_overlap=False):
    previous_y = {(row['zone'], row['count']): row['y'] for row in previous_headings}
    heading_shifts = [previous_y[key] - row['y'] for row in current_headings
                      if (key := (row['zone'], row['count'])) in previous_y]
    candidates = []
    for advance in range(len(previous)):
        overlap = tuple(zip(previous[advance:], current, strict=False))
        if not partial and any(old.keys() != new.keys() for old, new in overlap):
            continue
        intersections = [old.keys() & new.keys() for old, new in overlap]
        if not all(intersections):
            continue
        pairs = [(old[col], new[col]) for (old, new), columns in zip(overlap, intersections, strict=True)
                 for col in columns]
        shifts = [a['center'][1] - b['center'][1] for a, b in pairs] + heading_shifts
        if (min(shifts) < -LAYOUT_JITTER or max(shifts) - min(shifts) > LAYOUT_JITTER
                or any(abs(a['center'][0] - b['center'][0]) > LAYOUT_JITTER for a, b in pairs)):
            continue
        families = {a['card_id'] for a, b in pairs if a['card_id'] is not None and a['card_id'] == b['card_id']
                    and all(not card.get('preview_occluded') or card.get('identity_verified_by_detail') is True
                            for card in (a, b))
                    and (a['upgrade'] is None or b['upgrade'] is None or a['upgrade'] == b['upgrade'])}
        unread_overlap = (allow_unread_overlap and heading_shifts and len(overlap) == len(current)
                          and all(new.keys() <= old.keys() for old, new in overlap)
                          and all(card['card_id'] is None for row in current for card in row.values()))
        if len(families) >= 2 or families and heading_shifts or unread_overlap:
            candidates.append((advance, min(shifts), families))
    if len(candidates) != 1:
        return None
    advance, shift, families = candidates[0]
    if len(families) < (2 if bracketed else 3) and not heading_shifts:
        return None
    return advance, max(0, shift), families


def place_viewports(name, screens, headings, count, pitch, *, roles=()):
    """Bind scroll observations to the section's printed first row and row count."""
    if len(screens) < 2:
        return None
    observed_counts = {}
    for page in headings:
        for row in page:
            if observed_counts.setdefault(row['zone'], row['count']) != row['count']:
                return None
    roles = roles or [None] * len(screens)
    views = [viewport_rows(cards, pitch, partial=role is not None)
             for cards, role in zip(screens, roles, strict=True)]
    first = [row['y'] for row in headings[0] if row['zone'] == name and row['count'] == count]
    if (any(view is None for view in views) or len(first) != 1
            or not 0 < views[0][0][min(views[0][0])]['center'][1] - first[0] < pitch):
        return None
    starts, shifts, witnesses = [0], [], []
    for index in range(1, len(views)):
        adjacent = roles[index - 1:index + 1]
        step = scroll_step(views[index - 1], views[index], headings[index - 1], headings[index],
                                      partial=any(adjacent), bracketed='bridge' in adjacent,
                                      allow_unread_overlap=roles[index] == 'inferred')
        if step is None:
            return None
        starts.append(starts[-1] + step[0])
        shifts.append(step[1])
        witnesses.append(step[2])
    for index, role in enumerate(roles):
        if role != 'bridge' or index and roles[index - 1] == 'bridge':
            continue
        end = next((i for i in range(index + 1, len(roles)) if roles[i] != 'bridge'), len(roles))
        if (index == 0 or end == len(roles) or len(witnesses[index - 1]) < 2 or len(witnesses[end - 1]) < 2
                or len(witnesses[index - 1] | witnesses[end - 1]) < 5):
            return None
    cells, new_rows = {}, []
    for screen, (start, rows) in enumerate(zip(starts, views, strict=True)):
        added = 0
        for row, columns in enumerate(rows, start):
            width = min(4, count - 4 * row)
            partial = roles[screen] is not None and row in (start, start + len(rows) - 1)
            if not columns.keys() <= set(range(width)) or len(columns) != width and not partial:
                return None
            added += not any((row, col) in cells for col in range(width))
            for col, card in columns.items():
                cells.setdefault((row, col), []).append((card, screen))
        new_rows.append(added)
    return cells, new_rows, shifts


def merge_viewports(layout):
    cells, new_rows, shifts = layout
    cards, conflicts = [], []
    for (row, col), sightings in sorted(cells.items()):
        recognized = [(card, screen) for card, screen in sightings if card['card_id'] is not None
                      and (not card.get('preview_occluded') or card.get('identity_verified_by_detail') is True)]
        exact = {card['card_id'] for card, _ in recognized if card.get('identity_verified_by_detail') is True}
        if len(exact) == 1:
            # A thumbnail that failed to verify a form cannot veto a precise
            # title on the same physical tile. Two exact forms still conflict.
            recognized = [(card, screen) for card, screen in recognized
                          if card['card_id'] in exact or card['upgrade'] is not None
                          or card.get('customizations') is not None]
        sample, origin = (recognized or sightings)[0]
        merged = {field: sample.get(field) for field in ('name', 'dimmed')}
        for field in ('card_id', 'upgrade', 'customized', 'customizations'):
            values = [card[field] for card, _ in recognized if card.get(field) is not None]
            if values and all(value == values[0] for value in values):
                merged[field] = values[0]
            else:
                if field != 'customizations':
                    merged[field] = None
                if values:
                    conflicts.append(dict(row=row, column=col, field=field))
        if (merged['upgrade'] == 0 and any(card.get('positive_upgrade_badge') for card, _ in recognized)
                and not any(card.get('upgrade_verified_by_detail_effects') for card, _ in recognized)):
            conflicts.append(dict(row=row, column=col, field='upgrade'))
        if any(card.get('offhand_grade_verified') and card.get('upgrade') == merged['upgrade']
               for card, _ in recognized):
            merged['offhand_grade_verified'] = True
        cards.append(dict(merged, deck_index=len(cards), row=row, col=col, screen=origin))
    return dict(cards=cards, complete=True, new_rows=new_rows, scroll_shifts=shifts, problems=[]), conflicts


def finish(pages, *, strict=False, verify_zones=False):
    """A complete zone has the on-screen count and no unresolved cell."""
    total = next((page['total_cards'] for page in pages if page['total_cards'] is not None), None)
    conflicts = []
    zones, merged_zones, zone_headings, zone_roles = {}, {}, {}, {}
    last_zone = None
    unassigned, provisional = [], []
    provisional_zone = None
    pitch = deck.GEOMETRY['list']['row_pitch'] if strict else None
    for screen, page in enumerate(pages, 1):
        if verify_zones and page['total_cards'] not in (None, total):
            conflicts.append(dict(screen=screen, field='total_cards', expected=total, observed=page['total_cards']))
        headings = page.get('headings', ())
        parts = page.get('physical_zones', page['zones']) if strict else page['zones']
        inferred = _PRECEDING_ZONE.get(headings[0]['zone']) if headings else None
        if provisional and (parts or not page.get('unlabelled_cards')):
            name = provisional_zone
            group = zones[name]
            right = parts.get(name)
            if (headings and name in (headings[0]['zone'], inferred) and right and right['cards']
                    and page['total_cards'] == total and right['count'] == group['count']):
                bridge = [cells for _, cells, _ in provisional]
                bridge_headings = [rows for _, _, rows in provisional]
                roles = ['bridge'] * len(bridge)
                layout = place_viewports(name, [*group['cards'], *bridge, right['cards']],
                                                    [*zone_headings[name], *bridge_headings, headings],
                                                    group['count'], pitch,
                                                    roles=[*zone_roles[name], *roles,
                                                           'inferred' if name == inferred else None])
                if layout is not None:
                    group['cards'].extend(bridge)
                    zone_headings[name].extend(bridge_headings)
                    zone_roles[name].extend(roles)
                    for entry, _, _ in provisional:
                        unassigned.remove(entry)
            provisional.clear()
            provisional_zone = None
        for name, part in parts.items():
            group = zones.setdefault(name, {'count': part['count'], 'cards': []})
            if verify_zones and part['count'] != group['count']:
                conflicts.append(dict(screen=screen, zone=name, field='count',
                                      expected=group['count'], observed=part['count']))
            if group['count'] == part['count'] and part['cards']:
                group['cards'].append(part['cards'])
                zone_headings.setdefault(name, []).append(headings)
                zone_roles.setdefault(name, []).append('inferred' if name == inferred else None)
            last_zone = name
        cells = page.get('unlabelled_cards')
        if cells and last_zone is not None:
            group = zones[last_zone]
            screens = group['cards']
            # Attribute only rows that overlap the previous zone in Hiro's
            # grid matcher and fit the count printed on that zone's heading.
            joined = deck.merge_dialog_screens([*screens, cells])
            fits = screens and joined['complete'] and len(joined['cards']) <= group['count']
            if strict and screens and not fits:
                fits = place_viewports(last_zone, [*screens, cells],
                                                  [*zone_headings[last_zone], headings], group['count'],
                                                  pitch, roles=[*zone_roles[last_zone], None]) is not None
            if fits:
                screens.append(cells)
                zone_headings[last_zone].append(headings)
                zone_roles[last_zone].append(None)
            else:
                issue = dict(screen=screen, zone=last_zone, problems=joined['problems'],
                             count=group['count'], joined=len(joined['cards']))
                unassigned.append(issue)
                if strict and screens and type(total) is int and page['total_cards'] == total:
                    provisional_zone = last_zone
                    provisional.append((issue, cells, headings))
                last_zone = None
        elif cells:
            issue = dict(screen=screen, zone=None)
            unassigned.append(issue)
            if provisional and page['total_cards'] == total:
                provisional.append((issue, cells, headings))
            else:
                provisional.clear()
                provisional_zone = None
    for name, group in zones.items():
        count = group['count']
        screens = group['cards']
        full = [cards for cards in screens if len(cards) == count]
        if full and not strict:
            # An overlapping tail can refute a full view. A fragment with
            # no readable card has no anchor to contradict that view.
            if verify_zones:
                screens = [view for view in screens if any(c.get('card_id') for c in view)] or full
            else:
                screens = full
        merged = deck.merge_dialog_screens(screens, expected=count)
        if verify_zones and len(screens) > 1 and merged['complete'] and len(merged['cards']) == count:
            conflicts.extend(dict(zone=name, **c) for c in verify_merged_cells(screens, merged))
        cell_conflicts = verify_merged_cells(screens, merged) if strict else []
        roles = zone_roles.get(name, ())
        bracketed = 'bridge' in roles
        if strict and (bracketed or not merged['complete'] or len(merged['cards']) != count or cell_conflicts
                       or cell_receipt(merged['cards'])['unread']):
            layout = place_viewports(name, screens, zone_headings.get(name, ()), count, pitch, roles=roles)
            if layout is not None and len(layout[0]) == count:
                merged, cell_conflicts = merge_viewports(layout)
            elif bracketed:
                merged['complete'] = False
                merged['problems'].append('combat deck bridge placement unverified')
        cards = merged['cards']
        group['cards'] = cards
        receipt = cell_receipt(cards)
        # The first view can have every title but no customization reading.
        # Let the usual scroll fill the missing badge before reporting a deck.
        unread = receipt['unread'] if strict or verify_zones else merged['unknown']
        group['aligned'] = merged['complete'] and len(cards) == count and not cell_conflicts
        group['complete'] = group['aligned'] and not unread
        merged_zones[name] = dict(count=count, **receipt, complete=group['complete'],
                                  new_rows=merged['new_rows'], problems=merged['problems'])
        if 'scroll_shifts' in merged:
            merged_zones[name]['scroll_shifts'] = merged['scroll_shifts']
        if cell_conflicts:
            merged_zones[name]['conflicting_cells'] = cell_conflicts
    complete = (total is not None and OPENING_ZONES <= zones.keys()
                and sum(zone['count'] for zone in zones.values()) == total
                and all(zone['complete'] for zone in zones.values()) and not (strict and unassigned))
    return {'total_cards': total, 'zones': zones, 'deck_size': total if complete else None,
            'deck': [card for zone in zones.values() for card in zone['cards']] if complete else None,
            'merged': {'zones': merged_zones, 'unassigned': unassigned,
                       **({'conflicts': conflicts} if conflicts else {}),
                       'zone_count_sum': sum(zone['count'] for zone in zones.values())},
            'problems': [f'{name}: {len(zone["cards"])}/{zone["count"]}'
                         for name, zone in zones.items() if not zone['complete']]
                        + (['unassigned combat deck page'] if strict and unassigned else [])}
