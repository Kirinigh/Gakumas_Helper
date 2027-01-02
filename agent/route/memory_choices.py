"""Read-only material for the local Maa memory picker. Does not open a save or a device."""

import re
import sys
import json
from pathlib import Path

if __name__ == '__main__':
    # The portable embedded interpreter has an isolated ._pth.
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / 'agent')]

from agent.utils.runtime_paths import resolve_runtime_path
from agent.production.brain.cards import description_text
from agent.production.brain.arena_goals import sides, contest_plan
from agent.production.brain.arena_switch import PAIRS
from agent.production.brain.arena_capacity import RANKS, capacity, card_cost, card_kind, branch_catalog
from agent.production.brain.memory_targets import _TRIGGER_CARD, MemoryCatalog, compact, parse_plan

_PLANS = {'Plan1': 1, 'Plan2': 2, 'Plan3': 3, 'Common': 0}
_ATTRIBUTES = {'ボーカル': 'Vo', 'ダンス': 'Da', 'ビジュアル': 'Vi', 'Pポイント': 'P'}
_HIF_EFFECTS = {
    'スキルカード使用数追加+1': 'extra',
    'スキルカード使用数追加+1・スキルカードを引く': 'draw',
    'ランダムな山札か捨札の眠気を除外に移動': 'exclude',
}
_PLAN_TAGS = {'センス': 1, 'ロジック': 2, 'アノマリー': 3}


def _roles(master, records):
    people = {compact(c['lastName'] + c['firstName']): c['id'] for c in master.rows('Character')}
    names = {}
    for group in records.values():
        if not isinstance(group, list):
            continue
        for row in group:
            name = compact(row['偶像名称'])
            if name in people:
                for label in (name, compact(row['偶像中文'])):
                    names.setdefault(label, set()).add(people[name])
    return {name: next(iter(ids)) for name, ids in names.items() if name and len(ids) == 1}


def _ordinary(body):
    """Keep the master text as the value. Split the display only at known game phrases."""
    plan = re.match(r'【(.+?)専用】', body)
    text = body[plan.end():] if plan else body
    attr = next((code for token, code in _ATTRIBUTES.items() if token in text), '')
    if text.startswith('初期'):
        kind = 'initial'
    elif 'パラメータボーナス' in text:
        kind = 'bonus'
    elif 'オーディション' in text:
        kind = 'exam'
    elif 'レッスン' in text:
        kind = 'lesson'
    else:
        kind = 'other'
    return dict(name=body, kind=kind, stat=attr, plan=_PLAN_TAGS.get(plan[1], 0) if plan else 0)


def _idols(master, records):
    names = {r['id']: compact(r['lastName'] + r['firstName']) for r in master.rows('Character')}
    skins = {r['idolCardId'] for r in master.rows('IdolCardSkin')
             if r['id'] == r['idolCardId'].replace('i_card-', 'i_card-skin-', 1)}
    translations = {(compact(r['偶像名称']), compact(r['歌曲名称'])): r
                    for group in records.values() if isinstance(group, list) for r in group}
    def released(row):
        key = row['characterId']
        info = translations.get((names.get(key), compact(row['name'])), {})
        return info.get('登场日期') or ''

    # Use the same release dates and stable tie order as the Produce actor picker.
    rows = sorted(master.rows('IdolCard'), key=lambda r: int(r.get('order') or 0))
    for row in sorted(rows, key=released, reverse=True):
        if row['id'] not in skins or row['characterId'] not in names:
            continue
        name, song = names[row['characterId']], row['name']
        localized = translations.get((name, compact(song)), {})
        aliases = [localized.get('歌曲中文') or song, *(localized.get('歌曲中文别名') or ())]
        yield dict(id=row['id'], role=row['characterId'], name=name, song=song, aliases=aliases,
                   display=localized.get('偶像中文') or name, plan=_PLANS[row['planType'].split('_')[-1]],
                   stamina=row['produceStamina'])


def _items(master, book):
    supports = {row['id']: row['name'] for row in master.rows('SupportCard')}
    idols = {row['id']: row['name'] for row in master.rows('IdolCard')}
    rows = []
    for row in master.rows('ProduceItem'):
        name = compact(row['name'])
        item = book.items.get(name)
        if not item or item.item_id != row['id']:
            continue
        kind = 'support' if item.support else 'idol' if item.idol else 'scenario'
        source = supports.get(item.support) or idols.get(item.idol) or ''
        rows.append(dict(name=name, kind=kind, source=source, asset=item.asset, owner=item.idol or '',
                         upgraded=bool(row['isUpgraded']),
                         plan=_PLANS.get(row['planType'].split('_')[-1], 0),
                         description=description_text(row['produceDescriptions'])))
    return sorted(rows, key=lambda r: (r['kind'] != 'support', r['kind'] == 'idol', r['plan'], r['name']))


def _item_pictures(items, book):
    """Use the simulator's icon sources, without constructing a simulator or changing item IDs."""
    from agent.arena_winrate._planner_catalog import _art_index, item_icons

    assets = {r['asset'] for r in items if r['asset']}
    references = {}
    for number, entry in _art_index('p_item').items():
        official = (entry.get('source') or {}).get('official') or {}
        key = official.get('assetId')
        item = book.items.get(compact(entry.get('name') or ''))
        if (item and item.item_id == official.get('id') and item.asset == key
                and compact(official.get('name') or '') == compact(entry['name'])
                and entry.get('upgraded') is official.get('isUpgraded') is False
                and entry.get('reference_available') is True and type(number) is int):
            references.setdefault(key, set()).add(number)
    return item_icons(assets, {next(iter(ids)): asset for asset, ids in references.items() if len(ids) == 1})


def choices(master, records):
    book = MemoryCatalog.load(master)
    cards = {}
    branches = branch_catalog(master)

    def card_order(row):
        # Show the general pool before idol/support-specific and hidden entries.
        # The final memory catalog excludes temporary lesson forms.
        specific = bool(row['originIdolCardId'] or row['originSupportCardId'] or row['originCharacterId'])
        rarity = row['rarity'].split('_')[-1]
        rank = {'Ssr': 0, 'Sr': 1, 'R': 2, 'N': 3}.get(rarity, 4)
        return row['libraryHidden'], specific, rank, row['order'], row['id'], row['upgradeCount']

    for row in sorted(master.rows('ProduceCard'), key=card_order):
        name = book.cards.get((row['id'], row['upgradeCount']))
        if name is None:
            continue
        card = cards.setdefault(row['id'], dict(
            plan=_PLANS.get(row['planType'].split('_')[-1], 0), rarity=row['rarity'].split('_')[-1].upper(),
            kind=row['category'].split('_')[-1], forms=[]))
        card['forms'].append(dict(name=name, grade=row['upgradeCount'], asset=row['assetId'],
                                  character=bool(row['isCharacterAsset']),
                                  origin=card_kind(row), cost=card_cost(row), owner=row['originIdolCardId'],
                                  unique=bool(row['noDeckDuplication']), limit=row['maxCustomizeCount'],
                                  branches=[branches.get(k, []) for k in row['produceCardCustomizeIds']],
                                  description=description_text(row['produceDescriptions'])))
    hif = []
    for body in sorted(book.hif):
        trigger = _TRIGGER_CARD.search(body)
        count = re.search(r'以降(\d+)回まで', body)
        hif.append(dict(name=body, card=trigger[1] if trigger else '', count=int(count[1]) if count else None,
                        kind=_HIF_EFFECTS.get(body.split('使用後、')[-1], 'other')))
    items = _items(master, book)
    return dict(roles=_roles(master, records), cards=list(cards.values()), pitems=items,
                switches=[dict(left=book.cards[p.left, 0], right=book.cards[p.right, 0], level=p.level) for p in PAIRS
                          if (p.left, 0) in book.cards and (p.right, 0) in book.cards],
                idols=list(_idols(master, records)), ranks=[capacity(rank) for rank in RANKS],
                item_art=_item_pictures(items, book),
                ordinary=[_ordinary(body) for body in sorted(book.ordinary)], hif=hif)


def request(master, fields):
    if fields['action'] in ('hif_guides', 'formation_preview'):
        from agent.route.cultivation_options import request as cultivation_request

        return cultivation_request(fields)
    if fields['action'] == 'choices':
        path = resolve_runtime_path('assets/data/idols_cards.json', 'data/idols_cards.json')
        return choices(master, json.loads(path.read_bytes()))
    if fields['action'] == 'import_deck' and fields.get('hif') is True:
        from agent.route.arena_import import import_deck

        return import_deck(master, fields['link'], fields['options'], fields.get('primary', ''))
    if fields['action'] == 'validate':
        # Use the same rule engine as the preflight. No second set of target rules in the GUI.
        options = fields['options']
        book = MemoryCatalog.load(master)
        if fields['hif'] is True and sides(options):
            from agent.route.arena_campaign import validate_training

            plan = contest_plan(options, master, book, fields.get('primary', ''), preview=True)
            validate_training(plan, book, master)
            return dict(count=len(plan.targets), recommend=plan.config['recommend'])
        plan = parse_plan(options, book, hif=fields['hif'] is True)
        return dict(count=len(plan.targets) if plan else 0)
    raise ValueError('回忆目标操作无法识别。')


def main():
    from contextlib import redirect_stdout

    from agent.production.state.catalog import catalog

    try:
        with redirect_stdout(sys.stderr):
            result = request(catalog(), json.loads(sys.stdin.readline()))
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        result = {'error': str(exc)}
    print(json.dumps(result, ensure_ascii=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
