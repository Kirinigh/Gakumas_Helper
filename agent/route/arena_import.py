"""Offline GKTools simulator link -> editable, unpinned HIF card targets."""

import json
from types import SimpleNamespace
from pathlib import Path
from functools import lru_cache
from collections import Counter

from agent.production.brain.arena_goals import sides, contest_plan
from agent.production.brain.arena_capacity import capacity, read_slots
from agent.production.brain.memory_targets import MemoryCatalog, compact

from .arena_link import card_cells, simulator_query


@lru_cache(maxsize=1)
def _native_rules(root):
    # Only read packaged GK data when positional matching cannot prove the branch.
    folder = root / 'data/runtime/node'
    release = json.loads((root / 'release.json').read_bytes())
    manifest = json.loads((folder / 'manifest.json').read_bytes())
    data = json.loads((folder / 'native-rules.json').read_bytes())
    if (data['master'] != manifest['master'] or manifest['master'] != release['data']['master']
            or manifest['revision'] != release['data']['engine']):
        raise ValueError('定制资料版本不一致。')
    cards = {r['id']: r for r in data['tables']['ProduceCard'] if r['upgradeCount'] == 1}
    steps = {(r['id'], r['customizeCount']): r for r in data['tables']['ProduceCardCustomize']}
    return data['ids']['customizations'], cards, steps


def _native_levels(master, key, levels, root, *, legal=None):
    from agent.arena_winrate._gka_worker import native_customization_id

    try:
        codes, cards, steps = _native_rules(root)
        local, = (r for r in master.by_id('ProduceCard', key) if r['upgradeCount'] == 1)
        choices = local['produceCardCustomizeIds']
        if not 1 <= len(choices) <= 3 or choices != cards[key]['produceCardCustomizeIds']:
            raise ValueError
        positions = [codes[b] for b in choices]
        if len(set(positions)) != len(positions):
            raise ValueError
        result = [0, 0, 0]
        for literal, count in levels.items():
            code = native_customization_id(key + ':1', int(literal), choices, codes)
            index = positions.index(code)
            if result[index]:
                raise ValueError
            branch = choices[index]
            # A code on a different card can have a different wrapper. Verify
            # the precise ordered levels of this card against the training master.
            for level in range(1, count + 1):
                actual, = (r for r in master.by_id('ProduceCardCustomize', branch) if r['customizeCount'] == level)
                native = steps[branch, level]
                if any(actual[k] != native[k] for k in ('producePoint', 'produceCardGrowEffectIds')):
                    raise ValueError
            result[index] = count
        # The old standalone training catalog may use the native number while
        # the shared URL uses an alias. Validate the translated combination too.
        canonical = {str(code): count for code, count in zip(positions, result) if count}
        if legal is not None and canonical not in legal:
            raise ValueError
        return tuple(result)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError('本机无法确认该卡的定制分支。') from exc


def _customize(reader, key, number, levels, *, active=None, gk_root=None):
    source = active if active is not None else reader.catalog
    legal = source.legal_customization_groups(number, expected_count=sum(levels.values()))
    root = gk_root or Path(__file__).resolve().parents[2] / 'assets/arena-gka'
    if levels not in legal:
        if active is None and levels.keys() - set(map(str, source.available_customization_ids(number))):
            return _native_levels(reader.tracker.db, key, levels, root, legal=legal)
        raise ValueError('定制编号或等级不符合这张卡。')
    found = reader.mapping.get(key)
    branches = tuple(found[1]) if found and found[0] == number else ()
    if (not branches or reader.ambiguous.intersection(branches)
            or tuple(map(str, source.available_customization_ids(number))) != branches):
        return _native_levels(reader.tracker.db, key, levels, root)
    if len(branches) > 3:
        raise ValueError('没有可核对的定制分支。')
    return tuple(levels.get(k, 0) for k in branches) + (0,) * (3 - len(branches))


def training_cards(master, book, cells, *, active=None, gk_root=None):
    from .chinai77_formation import MemoryBranches

    if not cells:
        raise ValueError('链接中没有技能卡。')
    try:
        reader = MemoryBranches(SimpleNamespace(db=master))
    except OSError as exc:
        raise ValueError('本地竞技场卡片或定制表不可用，未导入。') from exc
    codes = {name: pair for pair, name in book.cards.items()}
    result = []
    for index, (_, _, number, payload) in enumerate(cells, 1):
        try:
            name = compact(reader.catalog.skill_card_title(number))
        except ValueError as exc:
            raise ValueError(f'第 {index} 张卡的编号 {number} 不在本机竞技场目录中。') from exc
        if active is not None and compact(active.skill_card_title(number)) != name:
            raise ValueError(f'「{name}」的试算和练卡目录不一致，请更新本机资料。')
        if name not in codes:
            raise ValueError(f'「{name}」不在本机培育卡目录中。')
        key, grade = codes[name]
        if reader.catalog.resolve_skill_card(name, upgraded=bool(grade)) != number:
            raise ValueError(f'「{name}」的编号或强化状态不一致。')
        if payload:
            try:
                custom = _customize(reader, key, number, payload, active=active, gk_root=gk_root)
            except ValueError as exc:
                raise ValueError(f'「{name}」{exc}') from exc
            name += '[' + ','.join(map(str, custom)) + ']'
        result.append(name)
    return result


def import_deck(master, link, fields, primary):
    """Plan an import without copying simulator stats, items, actors or runtime options."""
    book = MemoryCatalog.load(master)
    _, params = simulator_query(link)
    text = '；'.join(training_cards(master, book, list(card_cells(params))))
    slots = read_slots(text, master, book, 'exact')
    requested = sides(fields)
    owners = [s.owner for s in slots if s.owner]
    pair = (len(requested) == 2 or len(owners) > 1 or len(slots) > 6
            or sum(s.kind != 'idol' for s in slots) > 5 or sum(s.kind == 'support' for s in slots) > 1)
    selected = [primary, fields.get('partner', '')] if len(requested) == 2 else [primary]
    preview = {k: fields[k] for k in ('rank', 'sub_rank', 'switch_mode', 'mode', 'arena', 'partner') if k in fields}
    preview['arena_stage'] = text
    hints = []
    if not requested or (pair and len(requested) != 2):
        hints.append('请先选主副练卡方式。' if pair else '请先选择练卡方式。')
        preview.update(arena='pair' if pair else 'main', mode='all')
    if Counter(owners) - Counter(selected):
        idols = {row['id']: row for row in master.rows('IdolCard')}
        names = {r['id']: r['lastName'] + r['firstName'] for r in master.rows('Character')}
        required = [f'{names[idols[i]["characterId"]]} · {idols[i]["name"]}' for i in dict.fromkeys(owners)]
        both = len(owners) == 2 and len(required) == 1
        hints.append(('主副都需选择' if both else '固有卡需要') + '、'.join(required) + '。')
        primary = owners[0]
        if pair:
            preview['partner'] = owners[-1]
    if pair and not preview.get('partner'):
        preview['partner'] = primary
        if requested and len(requested) == 2:
            hints.append('请先选择副回忆卡。')
    ranks = ['rank', 'sub_rank'] if pair else ['sub_rank' if requested == ('sub',) else 'rank']
    available = sum(capacity(preview.get(key) or 'SSS')['custom'] for key in ranks)
    needed = sum(s.kind == 'ordinary' and bool(s.custom) for s in slots)
    if needed > available:
        raise ValueError(f'有 {needed} 张普通技能卡带定制，当前评级最多 {available} 张。请调整预计评级。')
    plan = contest_plan(preview, master, book, primary, preview=True)
    return dict(arena_stage=text, count=len(slots), custom_cards=sum(bool(s.custom) for s in slots),
                steps=sum(sum(s.custom) for s in slots), recommend=plan.config['recommend'], blocked=''.join(hints))
