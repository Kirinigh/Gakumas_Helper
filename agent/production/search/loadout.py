"""Translate GKH deck and inventory records into exam inputs.

Deck grammar, customization order, memory matching thresholds and diagnostics
follow matto49/hiro-gakumas-hero df0d2ae9 search/loadout.py (AGPL-3.0-or-later).
Only the supplied run and formation are read. No external profile is loaded.
"""

import re
import json
from difflib import SequenceMatcher
from functools import cache
from collections import Counter
from dataclasses import dataclass
from unicodedata import normalize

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
    # The status detail reader also folds full-width punctuation.
    return ''.join(normalize('NFKC', text or '').split())


@dataclass(frozen=True, slots=True)
class MemorySkill:
    ability: str
    level: int
    skill: str
    card: str
    description: str
    opening: str
    active: str
    uses: int
    draw: int
    removal: str | None


@cache
def hif_memory_skills():
    """Follow the skill's opening enchant to the actual after-play trigger.

    Both enchants have IDs. The former belongs to setup, the latter to live
    counters. The first card reference is the owner, not an effect's target.
    """
    from agent.production.master import rows
    from agent.production.brain.cards import description_text

    records = rows(
        """SELECT DISTINCT a.id, a.level, s.id, s.produceDescriptions, opening.id, active.id, attach.effectCount,
                  COALESCE((SELECT sum(draw.effectValue1)
                            FROM json_each(active.produceExamEffectIds) AS eff
                            JOIN ProduceExamEffect AS draw ON draw.id = eff.value
                            WHERE draw.effectType = 'ProduceExamEffectType_ExamCardDraw'), 0)
           FROM MemoryAbility AS a
           JOIN ProduceSkill AS s ON (s.id, s.level) = (a.skillId, a.level)
           JOIN ProduceEffect AS e ON e.id = s.produceEffectId1
           JOIN ProduceExamStatusEnchant AS opening ON opening.id = e.produceExamStatusEnchantId
           JOIN ProduceExamEffect AS attach ON attach.id = json_extract(opening.produceExamEffectIds, '$[0]')
           JOIN ProduceExamStatusEnchant AS active ON active.id = attach.produceExamStatusEnchantId
           WHERE s.produceTriggerId1 = ?""", 'p_trigger-start_audition-for_hif_memory',
    )
    skills = {}
    for ability, level, key, raw, opening, active, uses, draw in records:
        cards = [d['targetId'] for d in json.loads(raw) if d.get('targetId', '').startswith('p_card-')]
        if cards:
            skills[key] = MemorySkill(ability, level, key, cards[0], _compact(description_text(raw)),
                                      opening, active, uses, draw, cards[1] if len(cards) > 1 else None)
    return skills


@cache
def _memory_texts():
    descriptions, names = {}, {}
    for key, skill in hif_memory_skills().items():
        descriptions[key] = skill.description
        if card := re.search(r'以降\d+回まで、(.+?)使用後', skill.description):
            names[card[1]] = key
    return descriptions, names


@cache
def memory_by_card():
    return {row.card: row for row in hif_memory_skills().values()}


def memory_for_title(title):
    """Resolve the exact trigger title already verified by the HIF detail reader."""
    key = _memory_texts()[1].get(_compact(title).rstrip('+'))
    return hif_memory_skills().get(key)


def start_skills(planned, statuses, *, first):
    """Hiro search/loadout.start_skills for both HIF segments.

    A normal played card can leave the very same icon. Only a fresh opening
    distinguishes it from a memory. Prefer GKH's bound card ID to OCR text.
    """
    planned = tuple(dict.fromkeys(planned or ()))
    seen = []
    unknown = False
    for row in (statuses or ()) if first else ():
        if row.get('type'):
            continue
        if not row.get('name') and not row.get('card_id'):
            unknown = True
        if not row.get('value') or row.get('unit') not in ('stack', 'none', '回', None):
            continue
        card = row.get('card_id')
        if card:
            memory = memory_by_card().get(card)
            key = memory.skill if memory else None
        else:
            key = _memory_texts()[1].get(_compact(row.get('name')))
        if key and key not in seen:
            seen.append(key)
    if not seen or set(seen) <= set(planned):
        return planned
    if planned and not unknown and set(seen).isdisjoint(planned):
        return tuple(seen)
    return planned + tuple(key for key in seen if key not in planned)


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
    for value in texts:
        if isinstance(value, dict):
            if value.get('disabled') or value.get('active') is False:
                continue
            if value.get('id'):
                key = next((s.skill for s in hif_memory_skills().values()
                            if (s.ability, s.level) == (value['id'], value.get('level', 1))), None)
                if key and key not in skills:
                    skills.append(key)
                continue
            value = value.get('text')
        text = _compact(value) if isinstance(value, str) else ''
        if re.search(r'使用後|除外|試験ごと|以降.{0,2}回まで', text):
            key = _match_skill(text, *_memory_texts())
            if key and key not in skills:
                skills.append(key)
    return skills


def memory_skills_from_plan(plan):
    memories = ((plan or {}).get('memory') or {}).get('chosen') or ()
    return tuple(skills_from_abilities(text for memory in memories
                                      for text in memory.get('abilities') or (memory.get('ability'),)))


def next_exam_enchants(produce, idol):
    """Hiro's one-exam customized item grants need the actual prior triggers."""
    from agent.production.brain import pitem

    seen = produce.get('pitem_triggers')
    if not seen:
        return ()
    return tuple(enchant for item in _inventory(produce, idol)
                 if item.startswith('customize_pitem-') for enchant in pitem.next_exam_enchants(item, seen))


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
        skills = memory_skills_from_plan(plan)
    else:
        notes.append('没有开局编成方案：支援卡 / 回忆附魔按没有搜')
    return dict(items=items, supports=team, skills=skills), notes
