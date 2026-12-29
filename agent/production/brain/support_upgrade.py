"""只读估算支援卡强化 Pt，供编成报告使用。

主表字段与累计经验算法依据 matto49/hiro-gakumas-hero df0d2ae9
brain/support_upgrade.py (AGPL-3.0-or-later)。
"""

from .support_select import _catalog


def _card(cid):
    try:
        return _catalog().one('SupportCard', str(cid))
    except (LookupError, RuntimeError, OSError):
        return {}


def card_name(card_id):
    return _card(card_id).get('name') or None


def exp_table(rarity_level_id):
    try:
        rows = _catalog().by_id('SupportCardLevel', str(rarity_level_id))
    except (LookupError, RuntimeError, OSError):
        return {}
    return {int(row['level']): int(row['totalExp']) for row in rows
            if row.get('level') is not None and row.get('totalExp') is not None}


def cost(card_id: str, now: int, target: int) -> int | None:
    if target <= now:
        return 0
    key = _card(card_id).get('supportCardLevelId')
    curve = exp_table(key) if key else {}
    return curve[target] - curve[now] if {now, target} <= curve.keys() else None


def upgrade_items(support_plan):
    items = []
    for row in (support_plan or {}).get('own') or ():
        now = row.get('level_now')
        if now is None:
            now = row.get('level')
        target = row.get('level_reach')
        if row.get('rental') or now is None or target is None or int(target) <= int(now):
            continue
        cid = str(row.get('support_card_id'))
        rarity = _card(cid).get('rarity')
        if rarity:
            rarity = rarity.removeprefix('SupportCardRarity_').upper()
        elif cid.count('-') >= 2:
            rarity = {'1': 'R', '2': 'SR', '3': 'SSR'}.get(cid.split('-')[1])
        items.append(dict(support_card_id=cid, name=row.get('name'), rarity=rarity, level_now=int(now),
                          level_target=int(target), pt=cost(cid, int(now), int(target))))
    return items


def total_pt(items) -> int | None:
    total = 0
    for row in items:
        if row.get('pt') is None:
            return None
        total += row['pt']
    return total
