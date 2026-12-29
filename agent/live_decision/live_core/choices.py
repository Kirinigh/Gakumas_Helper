"""Selection rules on observed physical cells. No controller or engine state changes."""

import re
import unicodedata
from typing import NamedTuple
from dataclasses import dataclass

from ..high_score.contracts import ActionKind


def covers_point(box, point):
    """Allow localization drift while the proposed tap still hits this control."""
    if box is None:
        return False
    x, y, width, height = box
    return x <= point[0] < x + width and y <= point[1] < y + height


class ChoicePanel(NamedTuple):
    kind: ActionKind
    heading: str
    button: str


# A use button can have identical text for a free or a paid play. The
# pending effect decides its meaning for the native host and replay alike.
NATIVE_PANELS = {
    9: ChoicePanel(ActionKind.MOVE_CARD, r'移動|移動するスキルカードを選択', r'移動|決定'),
    11: ChoicePanel(ActionKind.CHOOSE_TARGET, r'強化|強化するスキルカードを選択', r'強化|強化する|決定'),
    21: ChoicePanel(ActionKind.CHOOSE_TARGET, r'コピー|作成|コピーするスキルカードを選択', r'コピー|作成|決定'),
    24: ChoicePanel(ActionKind.FREE_PLAY, r'発動|使用|発動するスキルカードを選択|使用するスキルカードを選択', r'発動|使用|使う|決定'),
    30: ChoicePanel(ActionKind.CHOOSE_TARGET, r'コピー|複製|コピーするスキルカードを選択', r'コピー|複製|決定'),
    156: ChoicePanel(ActionKind.CHOOSE_TARGET, r'成長|成長させるスキルカードを選択', r'成長|成長させる|決定'),
    187: ChoicePanel(ActionKind.PAID_PLAY, r'使用|使用するスキルカードを選択', r'使用|使う|決定'),
}
NATIVE_HEADINGS = {key: panel.heading for key, panel in NATIVE_PANELS.items()}
ACTION_PANELS = {p.kind: p for p in NATIVE_PANELS.values() if p.kind is not ActionKind.CHOOSE_TARGET}
ACTION_PANELS[ActionKind.HOLD_CARD] = ChoicePanel(ActionKind.HOLD_CARD, r'保留|保留するスキルカードを選択', r'保留|決定')


def compact_label(text):
    return ''.join(unicodedata.normalize('NFKC', text).split()).replace('顏', '顔')


def is_move_limit_text(text):
    """Read only the dialog text. The host must also have a partial move receipt."""
    title = compact_label(text)
    return '選択確認' in title or '上限まで選択せず' in title


@dataclass(frozen=True)
class MoveFooter:
    cancel: bool
    selected: int | None = None
    quota: int | None = None

    @classmethod
    def parse(cls, text):
        """Read both numbers from one OCR result. Missing text never means zero."""
        label = compact_label(text)
        pairs = {(int(a), int(b)) for a, b in re.findall(r'([0-9]+)/([0-9]+)', label)}
        cancel = 'キャンセル' in label
        if not pairs:
            return cls(cancel)
        if len(pairs) != 1:
            raise ValueError('idol_road_move_quota_ambiguous')
        selected, quota = pairs.pop()
        if not 0 <= selected <= quota or not quota:
            raise ValueError('idol_road_move_quota_invalid')
        return cls(cancel, selected, quota)


def move_tap_limit(quota):
    # Hiro _card_move_page counts preview and check together, per physical card.
    return 3 if quota is None else 4


@dataclass
class MoveCellRecheck:
    """Observe a failed click settling on the same cell in the existing poll loop.

    A positive marker or increment is usable immediately. Only a miss needs
    rechecking, and rereading the same capture cannot spend another tap.
    """

    pending: tuple | None = None

    def unchanged(self, frame, slot, phase, count, quota, taps):
        key = slot, phase, count, quota, taps
        prior = self.pending
        self.pending = key, frame
        if not frame or not prior or prior[0] != key or not prior[1] or prior[1] == frame:
            return False
        if taps >= move_tap_limit(quota):
            raise ValueError('move_selection_unconfirmed')
        self.pending = None
        return True


def equivalent_instances(menu):
    """Only interchangeable copies may share a thumbnail match."""
    groups, identities = {}, {}
    instance_keys = getattr(menu, 'instance_keys', {})
    forms = getattr(menu, 'forms', ()) or (None,) * len(menu.cards)
    for card, source, form in zip(menu.cards, menu.source_zones, forms, strict=True):
        groups.setdefault(card.card_id, []).append(card.instance_id)
        key = instance_keys.get(card.instance_id, card.semantic_key)
        identities.setdefault(card.card_id, set()).add((source, form, key))
    return {cid: guids for cid, guids in groups.items() if len(identities[cid]) == 1}


def _priority(wire, grade, knowledge, base_card):
    """Reproduce the pinned 7451f1c7 move priorities with injected data tables."""
    entry = knowledge.YARUKI_CARDS.get(wire) or {}
    tier = entry.get('tier')
    core = bool(entry.get('must') or tier in ('S', 'A') or entry.get('role') in knowledge.CORE_ROLES)
    try:
        card = base_card(wire, 0)
    except KeyError:
        card = {}  # Some generated forms have no base row in the catalog.
    trouble = wire == 'p_card-00-acc-0_002' or card.get('category') == 'ProduceCardCategory_Trouble'
    if entry.get('value') is not None:
        value = float(entry['value'])
    elif wire in knowledge.CONFLICT_CARDS:
        value = 0
    elif entry.get('must') or wire in knowledge.CORE_CARDS:
        value = 10
    elif tier:
        value = {'S': 8, 'A': 6, 'B': 3}.get(tier, 2)
    elif entry:
        value = 5 if entry.get('loop') else 2
    elif wire in knowledge.OFF_PLAN_CARDS:
        value = 1
    else:
        value = .5 if '基本' in card.get('name', '') else 1.5
    return core, value + (.5 if grade else 0), trouble


def rank_move_targets(menu, visible, *, knowledge, base_card):
    """Rank recognized cells only. Destination 4 does not reveal an insertion position."""
    # movePositionType, not an occurrence of e.g. "lost" in a search predicate,
    # specifies the destination. 2 and 4 share a preference, not deck knowledge.
    discard = menu.destination in (5, 6)
    if not discard and menu.destination not in (1, 2, 4, 7):
        raise ValueError('idol_road_native_choice_targets_unbound')
    by_guid = {card.instance_id: (card.card_id, form)
               for card, form in zip(menu.cards, menu.forms, strict=True)}
    if not visible or len(by_guid) != len(menu.cards):
        raise ValueError('idol_road_native_choice_targets_unbound')
    cells, used, priorities = set(), set(), {}
    ranked = []
    for target in visible:
        slot, cid, guid = target
        if (type(slot) is not int or slot < 0 or slot in cells or guid in used
                or guid not in by_guid or by_guid[guid][0] != cid):
            raise ValueError('idol_road_native_choice_targets_unbound')
        cells.add(slot)
        used.add(guid)
        form = by_guid[guid][1]
        if form not in priorities:
            priorities[form] = _priority(*form, knowledge, base_card)
        core, score, trouble = priorities[form]
        key = (not trouble, core, score, slot) if discard else (not core, -score, slot)
        ranked.append((key, target))
    return [target for _, target in sorted(ranked)[:menu.maximum]]
