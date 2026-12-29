"""页面读数和菜单字段。协议表对照 Hiro df0d2ae9 contracts/observation.py (AGPL-3.0-or-later)。"""

from typing import Any
from dataclasses import field, dataclass

from .base import VERSION, OPTIONAL, Contract

SOURCES = ('screen', 'save', 'dataset', 'replay', 'plugin')

# 字段顺序也是存档中补齐未读项的顺序。相近页面只共享确实同义的列。
_CHOICE = 'choices selected effect complete'
_PICK = 'candidates recommended rerolls_left excludes_left'
_GRID = 'cards selected selected_card agree'
_DECK = 'deck_complete deck_screens'
_VITALS = 'stamina max_stamina produce_point'
_PAGES = {
    'ACTION_SELECT': f'mode step {_VITALS} params growth_permil star param_cap options complete advice drinks drink_capacity',
    'HIF_EXAM': (
        'remaining_turns hp genki score hand drinks motivation impression buffs deck_count attr multiplier_pct rank_line '
        'participants pitems unrecognized_cards exam_label npc_scores my_rank_index multiplier_permil statuses stance '
        'drink_slots finals finals_round pitem_charges'
    ),
    'SELECT_CARD': _PICK,
    'SELECT_DRINK': 'candidates held full',
    'SELECT_PITEM': 'pitems selected confirm_enabled',
    'PRODUCE_START_CONFIRM': 'supports main_attr',
    'CONSULT': f'shelf services rerolls_left complete drinks drink_capacity drinks_full {_VITALS}',
    'HIF_EXAM_RESULT': 'score rank passed exam_no rank_line participants entries retry',
    'STUDY': _CHOICE,
    'OUTING': _CHOICE,
    'EVENT_CHOICE': f'{_CHOICE} dialogue_only none_selected',
    'DECK_LIST': 'deck deck_size cards complete problems',
    'SKILL_CARD_REMOVAL': f'{_GRID} confirm {_DECK} cancelable',
    'SKILL_CARD_ENHANCE': f'{_GRID} confirm upgradable {_DECK} cancelable trigger',
    'SKILL_CARD_CHANGE_2': f'{_GRID} confirm {_DECK}',
    'SKILL_CARD_CHANGE_1': f'{_PICK} complete',
    'PDRINK_MAX': 'held incoming select_left complete incomings',
    'SPECIAL_GUIDANCE': f'{_GRID} scrollable complete view menu cards_left at_top produce_point stamina max_stamina',
    'DIALOG': 'kind title danger confirm',
    'ACQUIRE': 'kind card_id drink_id pitem_id pitem_ids name upgrade agree memory_effect',
    'STAR_GAIN': 'gain star star_shown',
    'HIF_EXAM_BRIEFING': 'exam_no rank_line participants star star_ok params multiplier_pct complete finals',
    'PITEM_CUSTOMIZE': '',
    'PITEM_CUSTOMIZE_DONE': '',
    'MENU': 'kind',
    'UPGRADE_RESULT': 'name card_id upgrade',
    'TRANSITION': 'kind',
    'GIFT': 'bag',
    'PRODUCE_LOG': 'close',
    'CUSTOMIZE_RESULT': 'name card_id upgrade',
    'DELETE_RESULT': 'cards text',
    'HIF_FINALS_START': 'selected_memory qualify_memories',
    'HIF_FINALS_RANKING': (
        'kind score round_score entries next my_score rank finals_round round_result retry my_gain final outcome passed'
    ),
    'HIF_ROUND_INTERVAL': f'{_VITALS} interval complete dialog',
}
FIELD_CATALOG = {page: tuple(columns.split()) for page, columns in _PAGES.items()}


@dataclass
class PageObs:
    name: str
    area: str = 'unknown'
    confidence: float = 1.0
    stable_frames: int = 1
    source: str | None = None


@dataclass
class FieldMeta:
    method: str
    confidence: float | None = None
    note: str | None = None


@dataclass
class Observation(Contract):
    seq: int
    t: float
    page: PageObs
    fields: dict[str, Any] = field(default_factory=dict)
    field_meta: dict[str, FieldMeta] = field(default_factory=dict)
    screenshot: str | None = None
    source: str = 'screen'
    timings_ms: dict[str, float] = field(default_factory=dict)
    by: str | None = field(default=None, metadata=OPTIONAL)
    trust: str | None = field(default=None, metadata=OPTIONAL)
    hidden: dict[str, Any] = field(default_factory=dict, metadata=OPTIONAL)
    version: str = VERSION

    def known(self) -> dict[str, Any]:
        return {name: reading for name, reading in self.fields.items() if reading is not None}

    def missing(self, names: tuple[str, ...] | list[str] | None = None) -> list[str]:
        return [key for key in names or FIELD_CATALOG.get(self.page.name, ()) if self.fields.get(key) is None]

    def problems(self, *, strict: bool = False) -> list[str]:
        errors = super().problems()
        names = FIELD_CATALOG.get(self.page.name)
        if strict and names is not None:
            errors.extend(f'$.fields: 页面 {self.page.name} 未登记的字段 {key}' for key in self.fields if key not in names)
        if self.source not in SOURCES:
            errors.append(f'$.source: {self.source!r} 不在 {SOURCES}')
        return errors
