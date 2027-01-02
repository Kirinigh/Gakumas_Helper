"""Qualifying save checks on the start confirmation, before the HIF main charge."""

from agent.production.loop.errors import ResumeBlocked

from .arena_support import confirmed_rewards


def _support_items(image, book):
    from agent.production.vision.memory_panel import _item

    from .chinai77_finals import _texts

    rows = _texts(image)
    anchors = [y for s, x, y in rows if 'カスタム' in s and x < 110]
    if len(anchors) != 1 or not any('Pアイドル' in s and abs(cy-anchors[0]) < 15 for s, _, cy in rows):
        raise ResumeBlocked('选拔存档的 P 道具栏无法核实。')
    held = set()
    for text, x, y in rows:
        if 'サポー' not in text or abs(y - anchors[0]) >= 15:
            continue
        y += 55
        if not (34 <= x <= 686 and 34 <= y <= 1010):
            raise ResumeBlocked('选拔存档的支援 P 道具未完整显示。')
        name = _item(image[y-33:y+33, x-33:x+33], '', book)
        item = book.items.get(name)
        if not name or not item or not item.support or item.item_id in held:
            raise ResumeBlocked('选拔存档的支援 P 道具图标不唯一。')
        held.add(item.item_id)
    return held


def review_selected(rt, run, *, deck=False):
    from .chinai77_finals import read_team, read_events, selected_pages

    def failed(_where, why):
        raise ResumeBlocked(f'竞技场练卡：选拔回忆详情未核实（{why}）。')

    extra = dict(cards=True, support=bool(run.plan.minimum_items)) if deck else {}
    pages = selected_pages(rt, failed, abilities=False, **extra)
    if deck and (not pages or not pages.get('cards')):
        raise ResumeBlocked('选拔回忆的技能卡区域未读全。')
    if deck and not run.plan.minimum_items:
        return run.items, pages
    if not pages or pages['formation'] is None or not pages['events']:
        raise ResumeBlocked('选拔编成或支援事件页未读全。')
    try:
        team = read_team(pages['formation'], run.job.plan_type)['supports']
        events = [read_events(img) for img in pages['events']]
        given = confirmed_rewards(run, {s['id']: s['level'] for s in team}, events)
        held = _support_items(pages['basic'], run.job.book) & run.plan.support.keys()
    except (KeyError, ValueError, TypeError, IndexError, StopIteration) as err:
        raise ResumeBlocked('竞技场练卡：未核实同一选拔存档的支援和道具。') from err
    if given != held:
        raise ResumeBlocked('支援剧情和实际持有道具不一致，不计为取得，已暂停。')
    return (held, pages) if deck else held
