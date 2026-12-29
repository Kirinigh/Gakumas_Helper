"""Translate GKH deck and inventory records into exam inputs.

Deck grammar, customization order, memory matching thresholds and diagnostics
follow matto49/hiro-gakumas-hero df0d2ae9 search/loadout.py (AGPL-3.0-or-later).
Only the supplied run and formation are read. No external profile is loaded.
"""

import re
from difflib import SequenceMatcher
from functools import cache
from collections import Counter

from .exam_env import PLAN_TYPES, _idols, _master


def parse_deck_entry(s: str | dict) -> tuple[str, int, dict]:
    """Keep the current grade and sum repeated branches on this one copy."""
    counts = Counter()
    if isinstance(s, dict):
        if 'produce_card_id' in s:
            key = s['produce_card_id']
            grade = s.get('current_upgrade_count', s.get('base_upgrade_count'))
        else:
            key, grade = s['id'], s.get('upgrade_count')
        for mark in s.get('customizes') or ():
            counts[mark['id']] += int(mark.get('customize_count') or 1)
    else:
        head, _, suffix = str(s).partition('/')
        key, _, grade = head.partition('+')
        for mark in suffix.replace(',', '/').split('/'):
            if mark:
                branch, _, n = mark.partition('*')
                counts[branch] += int(n or 1)
    return key, int(grade or 0), dict(counts)


def customize_ids(card_id, upgrade, *, master=None):
    """Temporary upgrades above the highest master row use that last row's branches."""
    if master is None:
        master = _master()
    for grade in range(int(upgrade), -1, -1):
        row = master.get('ProduceCard', card_id, grade)
        if row is not None:
            return row.get('produceCardCustomizeIds') or []
    return []


def opening_deck(master, entries, prefix):
    from gakumas_exam.cards import ExamCard

    cards = []
    for slot, entry in enumerate(entries):
        key, grade, marks = parse_deck_entry(entry)
        counts = None
        if marks:
            counts = [marks.get(branch, 0) for branch in customize_ids(key, grade, master=master)]
        cards.append(ExamCard(master, key, grade, counts, guid=f'{prefix}-{slot:03d}'))
    return cards


def _inventory(produce, idol):
    items = tuple(produce.get('items') or ())
    if not idol or not any(str(key).startswith('customize_pitem-') for key in items):
        return items
    from agent.production.brain.pitem import for_plan

    row = _idols().get(idol.replace('i_card-skin-', 'i_card-'), {})
    plan = PLAN_TYPES.get(row.get('planType'))
    if plan not in (2, 3, 4):
        return items
    return tuple(for_plan(key, f'{plan - 1:02}') for key in items)


def supports_from_plan(plan: dict):
    master = _master()
    from gakumas_exam.loadout import support_entry

    slots = plan.get('support') or {}
    team = list(slots.get('own') or ())
    if slots.get('rental'):
        team.append(slots['rental'])
    return [support_entry(master, card['support_card_id'], int(card.get('level') or 1))
            for card in team if card.get('support_card_id')]


def _compact(text):
    return ''.join((text or '').split()).replace('＋', '+')


@cache
def _memory_texts():
    from agent.production.master import rows
    from agent.production.brain.cards import description_text

    descriptions, names = {}, {}
    records = rows(
        'SELECT DISTINCT skill.id, skill.produceDescriptions FROM MemoryAbility AS ability '
        'JOIN ProduceSkill AS skill ON (skill.id, skill.level) = (ability.skillId, ability.level) '
        'WHERE skill.produceTriggerId1 = ?', 'p_trigger-start_audition-for_hif_memory',
    )
    for key, raw in records:
        text = description_text(raw)
        descriptions[key] = _compact(text)
        card = re.search(r'以降\d+回まで、(.+?)使用後', text)
        if card:
            names[_compact(card[1])] = key
    return descriptions, names


def _match_skill(text, descriptions, names):
    # The effect clause can mention a second skill. Prefer the earliest
    # reference and then the longest card name at that position.
    hits = [(text.index(name), -len(name), key) for name, key in names.items() if name in text]
    if hits:
        return min(hits)[2]
    if descriptions:
        scores = ((key, SequenceMatcher(None, body, text).ratio()) for key, body in descriptions.items())
        key, confidence = max(scores, key=lambda pair: pair[1])
        if confidence >= 0.85:
            return key
    return None


def skills_from_abilities(texts):
    skills = []
    for text in map(_compact, texts):
        if re.search(r'使用後|除外|試験ごと|以降.{0,2}回まで', text):
            key = _match_skill(text, *_memory_texts())
            if key and key not in skills:
                skills.append(key)
    return skills


def run_loadout(produce: dict | None, plan: dict | None, *, idol: str | None = None):
    """Use the owned item ledger even when no support or memory plan was supplied."""
    produce = produce or {}
    items = _inventory(produce, idol)
    notes = []
    if 'pitem_triggers' in produce and produce['pitem_triggers'] is None:
        notes.append('定制 P 道具没读到选的是哪一件：按上一段的算，这一段的加成按没有搜')
    if not items:
        notes.append('P 道具没记账：按没有 P 道具搜')
    team, skills = (), ()
    if plan:
        try:
            team = tuple(supports_from_plan(plan))
        except Exception as error:
            notes.append(f'支援卡换算失败（{type(error).__name__}: {error}）：按没有搜')
        memories = (plan.get('memory') or {}).get('chosen') or ()
        if memories and not any('abilities' in memory for memory in memories):
            notes.append('编成方案里的回忆没存能力文字（旧方案）：回忆附魔按没有搜')
        skills = tuple(skills_from_abilities(text for memory in memories for text in memory.get('abilities') or ()))
    else:
        notes.append('没有开局编成方案：支援卡 / 回忆附魔按没有搜')
    return dict(items=items, supports=team, skills=skills), notes
