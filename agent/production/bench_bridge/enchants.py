"""Read card, drink and item effects from the local Gakumas Exam catalog.

Trigger categories and charge conventions follow matto49/hiro-gakumas-hero
df0d2ae9, bench_bridge/enchants.py (AGPL-3.0-or-later).
"""
from functools import cached_property

from .tower import _catalog
from .uiobs import INF

_EXAM = 'ProduceExamEffectType_Exam'
_MOVE = 'ProduceCardMovePositionType_'
_DECK = {_MOVE + key for key in ('DeckFirst', 'DeckLast', 'DeckRandom')}


def _limits(effect):
    counts = (int(effect.get(key) or 0) for key in ('effectCount', 'effectTurn'))
    return (effect['produceExamStatusEnchantId'], *(n if n > 0 else INF for n in counts))


class Enchants:
    """Expose facts only. Movement, timing and once-per-play tracking belong to the host."""

    def __init__(self, catalog=None):
        self.cat = _catalog() if catalog is None else catalog

    def _lookup(self, table, key, variant=None):
        try:
            return self.cat.one(table, key, variant) or {}
        except (LookupError, ValueError):
            return {}

    def _form(self, card_id, upgrade):
        for grade in range(int(upgrade or 0), -1, -1):
            if row := self._lookup('ProduceCard', card_id, grade):
                return row
        return {}

    def _plays(self, card_id, upgrade):
        for play in self._form(card_id, upgrade).get('playEffects') or ():
            yield play, self._lookup('ProduceExamEffect', play.get('produceExamEffectId'))

    def card(self, card_id, upgrade):
        return tuple((*_limits(effect), bool(play.get('isOncePlayEffect')))
                     for play, effect in self._plays(card_id, upgrade)
                     if effect.get('effectType') in (_EXAM + 'StatusEnchant', _EXAM + 'StatusEnchantEncore')
                     and effect.get('produceExamStatusEnchantId'))

    def creates(self, card_id, upgrade):
        return tuple((effect['targetProduceCardId'], int(effect.get('targetUpgradeCount') or 0),
                      max(1, int(effect.get('effectValue1') or 0)))
                     for _, effect in self._plays(card_id, upgrade)
                     if effect.get('effectType') == _EXAM + 'CardCreateId' and effect.get('targetProduceCardId')
                     and effect.get('movePositionType') in _DECK)

    def plays_added(self, card_id, upgrade):
        additions = []
        for play, effect in self._plays(card_id, upgrade):
            if play.get('produceExamTriggerId'):
                continue
            if effect.get('effectType') == _EXAM + 'EffectTimer':
                delay = max(1, int(effect.get('effectValue1') or 0))
                # The master uses either one child or a list, as in the native engine.
                children = effect.get('chainProduceExamEffectIds') or (effect.get('chainProduceExamEffectId'),)
                steps = (self._lookup('ProduceExamEffect', key) for key in children if key)
            else:
                delay, steps = 0, (effect,)
            additions.extend((delay, max(1, int(step.get('effectCount') or 0)))
                             for step in steps if step.get('effectType') == _EXAM + 'PlayableValueAdd')
        return tuple(additions)

    def end_turn_lost(self, card_id, upgrade):
        return bool(self._form(card_id, upgrade).get('isEndTurnLost'))

    def lost_on_play(self, card_id, upgrade):
        return self._form(card_id, upgrade).get('playMovePositionType') == _MOVE + 'Lost'

    def _inventory(self, category, key):
        row = self._lookup('Produce' + category, key)
        for ref in row.get(f'produce{category}EffectIds') or ():
            effect = self._lookup(f'Produce{category}Effect', ref)
            if category == 'Drink':
                if linked := effect.get('produceExamEffectId'):
                    effect = self._lookup('ProduceExamEffect', linked)
                if 'Enchant' not in str(effect.get('effectType')):
                    continue
            elif effect.get('effectType') != 'ProduceItemEffectType_ExamStatusEnchant':
                continue
            if effect.get('produceExamStatusEnchantId'):
                yield _limits(effect)

    def drink(self, drink_id):
        return tuple(self._inventory('Drink', drink_id))

    def item(self, item_id):
        return tuple(self._inventory('Item', item_id))

    def idol_items(self, idol):
        key = self._lookup('IdolCard', idol).get('beforeProduceItemId') if idol else None
        return [key] if key else []

    @cached_property
    def _by_name(self):
        names = {}
        for row in self.cat.rows('ProduceCard'):
            names.setdefault(str(row.get('name') or '').rstrip('+'), row['id'])
        return names

    def enchant_card(self, name):
        return self._by_name.get(str(name).rstrip('+')) if name else None
