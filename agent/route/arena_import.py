"""Offline GKTools simulator link -> editable, unpinned HIF card targets."""

import re
from types import SimpleNamespace
from collections import Counter
from urllib.parse import parse_qs, urlsplit

from agent.production.brain.arena_goals import sides, contest_plan
from agent.production.brain.arena_capacity import capacity, read_slots
from agent.production.brain.memory_targets import MemoryCatalog, compact


def _groups(text):
    if not isinstance(text, str) or not 0 < len(text) <= 16384:
        raise ValueError('请粘贴 GKTools 模拟器链接。')
    # Accept a copied Markdown table cell as well as the address bar.
    lines = text.strip().splitlines()
    if any(re.search(r'[^|:\s-]', row) for row in lines[1:]):
        raise ValueError('请一次粘贴一个卡组链接。')
    address = lines[0].strip('| ').strip() if lines else ''
    if match := re.fullmatch(r'\[[^]]+\]\((https://[^)\s]+)\)', address):
        address = match[1]
    address = address.replace(r'\&', '&').replace(r'\_', '_')
    try:
        url = urlsplit(address)
        params = parse_qs(url.query, keep_blank_values=True, max_num_fields=64, errors='strict')
    except ValueError as error:
        raise ValueError('无法解析 GKTools 链接。') from error
    if (url.scheme != 'https' or url.netloc.lower() != 'gktools.unoeins.org'
            or not re.fullmatch(r'/(?:[A-Za-z-]+/)?simulator/?', url.path)):
        raise ValueError('请使用 gktools.unoeins.org 的模拟器链接。')
    cards = params.get('cards', [])
    customs = params.get('customizations', [''])
    if len(cards) != 1 or len(customs) != 1:
        raise ValueError('缺少卡组或链接包含重复的卡组、定制参数。')
    halves = cards[0].split('_')
    effects = customs[0].split('_') if customs[0] else [''] * len(halves)
    if len(halves) not in (1, 2) or len(halves) != len(effects):
        raise ValueError('主副卡组与定制的分组不一致。')
    for side, (group, options) in enumerate(zip(halves, effects, strict=True)):
        ids = group.split('-')
        levels = options.split('-') if options else [''] * len(ids)
        if len(ids) > 6 or len(ids) != len(levels):
            raise ValueError('每面最多 6 格，卡片和定制必须逐格对应。')
        for index, (value, payload) in enumerate(zip(ids, levels, strict=True), 1):
            if value == '0' and not payload:
                continue
            if not re.fullmatch('[1-9][0-9]{0,8}', value):
                raise ValueError(f'{"主副"[side]}面第 {index} 格卡号无效或空格带定制。')
            yield int(value), payload


def _customize(reader, key, number, payload):
    # IDs are arena option IDs, not branch positions. Reuse the existing
    # branch mapping whose price levels were verified against the master.
    found = reader.mapping.get(key)
    if not found or found[0] != number:
        raise ValueError('没有可核对的定制分支。')
    branches = tuple(found[1])
    levels = {}
    for value in payload.split('e'):
        match = re.fullmatch('([1-9][0-9]{0,8})x([1-3])', value)
        if not match or match[1] not in branches or match[1] in reader.ambiguous or match[1] in levels:
            raise ValueError('定制编号不匹配、重复或等级无效。')
        levels[match[1]] = int(match[2])
    legal = reader.catalog.legal_customization_groups(number, expected_count=sum(levels.values()))
    if len(branches) > 3 or levels not in legal:
        raise ValueError('定制等级超过本卡上限。')
    return tuple(levels.get(k, 0) for k in branches) + (0,) * (3 - len(branches))


def _read(master, book, link):
    from .chinai77_formation import MemoryBranches

    cells = list(_groups(link))
    if not cells:
        raise ValueError('链接中没有技能卡。')
    try:
        reader = MemoryBranches(SimpleNamespace(db=master))
    except OSError as exc:
        raise ValueError('本地竞技场卡片或定制表不可用，未导入。') from exc
    codes = {name: pair for pair, name in book.cards.items()}
    result = []
    for index, (number, payload) in enumerate(cells, 1):
        try:
            name = compact(reader.catalog.skill_card_title(number))
        except ValueError as exc:
            raise ValueError(f'第 {index} 张卡的编号 {number} 不在本机竞技场目录中。') from exc
        if name not in codes:
            raise ValueError(f'「{name}」不在本机培育卡目录中。')
        key, grade = codes[name]
        if reader.catalog.resolve_skill_card(name, upgraded=bool(grade)) != number:
            raise ValueError(f'「{name}」的编号或强化状态不一致。')
        if payload:
            try:
                custom = _customize(reader, key, number, payload)
            except ValueError as exc:
                raise ValueError(f'「{name}」{exc}') from exc
            name += '[' + ','.join(map(str, custom)) + ']'
        result.append(name)
    return '；'.join(result)


def import_deck(master, link, fields, primary):
    """Plan an import without copying simulator stats, items, actors or runtime options."""
    book = MemoryCatalog.load(master)
    text = _read(master, book, link)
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
