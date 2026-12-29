"""GKH card and drink records for route and vision consumers.

Field names and display semantics follow matto49/hiro-gakumas-hero df0d2ae9
(master.py, AGPL-3.0-or-later).
"""

import json
import sqlite3
from functools import cache, cached_property
from dataclasses import field, dataclass

from .state.catalog import catalog


def rows(sql: str, *args) -> list[sqlite3.Row]:
    return catalog().db.execute(sql, args).fetchall()


def _effect_text(effect_id: str) -> str | None:
    result = rows('SELECT produceDescriptions FROM ProduceExamEffect WHERE id = ?', effect_id)
    if not result or not result[0][0]:
        return None
    return ''.join(part.get('text', '') for part in json.loads(result[0][0]))


@dataclass(frozen=True)
class Card:
    _id: str
    upgrade_count: int
    name: str
    rarity: str | None = None
    plan_type: str | None = None
    category: str | None = None
    stamina: int | None = None
    force_stamina: int | None = None
    cost_type: str | None = None
    cost_value: int | None = None
    play_move_position_type: str | None = None
    produce_descriptions: str | None = None
    _play_effects: str | None = field(default=None, repr=False)

    @cached_property
    def effect_display_text(self) -> str:
        parts = []
        for effect in json.loads(self._play_effects or '[]'):
            if isinstance(effect, dict) and (key := effect.get('produceExamEffectId')):
                text = _effect_text(key)
                if text is not None:
                    parts.append(text)
        return '\n'.join(parts).replace('<nobr>', '').replace('</nobr>', '').strip()


@dataclass(frozen=True)
class Drink:
    id: str
    asset_id: str
    name: str


@cache
def _card_index():
    """Keep all forms in master order and use the first variant for an image."""
    forms, artwork = {}, {}
    for row in rows(
        'SELECT id, coalesce(upgradeCount, 0), name, rarity, planType, category, stamina, forceStamina, '
        'costType, costValue, playMovePositionType, produceDescriptions, playEffects, assetId '
        'FROM ProduceCard ORDER BY rowid'
    ):
        entry = Card(*row[:-1])
        forms[entry._id, entry.upgrade_count] = entry
        artwork.setdefault(row['assetId'], entry)
    return tuple(forms.values()), forms, artwork


def cards() -> tuple[Card, ...]:
    return _card_index()[0]


def card(card_id: str, upgrade: int = 0) -> Card | None:
    return _card_index()[1].get((card_id, upgrade))


def card_by_asset(asset_id: str) -> Card | None:
    return _card_index()[2].get(asset_id)


@cache
def drinks() -> tuple[Drink, ...]:
    return tuple(Drink(*row) for row in rows('SELECT id, assetId, name FROM ProduceDrink ORDER BY rowid'))


def drink_by_asset(asset_id: str) -> Drink | None:
    return next((item for item in drinks() if item.asset_id == asset_id), None)


def clear() -> None:
    _card_index.cache_clear()
    drinks.cache_clear()
