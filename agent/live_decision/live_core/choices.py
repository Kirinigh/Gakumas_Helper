"""Selection rules on observed physical cells. No controller or engine state changes."""

import re
import unicodedata
from time import monotonic
from typing import NamedTuple
from dataclasses import dataclass

from ..high_score.contracts import ActionKind


def covers_point(box, point):
    """Allow localization drift while the proposed tap still hits this control."""
    if box is None:
        return False
    x, y, width, height = box
    return x <= point[0] < x + width and y <= point[1] < y + height


def control_center(box):
    x, y, w, h = box
    return int(x + w // 2), int(y + h // 2)


def control_hits(boxes):
    """Group only boxes already filtered for the same visible control."""
    boxes = tuple(boxes)
    hits = {control_center(box): box for box in boxes}
    if len(hits) < 2:
        return hits
    if all(covers_point(box, point) for box in boxes for point in hits):
        return {control_center(boxes[0]): boxes[0]}
    # OCR may include the complete button and the word at one end of it.
    # Only a nested sequence identifies one word. A chain of overlaps does not.
    ordered = sorted(boxes, key=lambda b: b[2] * b[3])
    if all(covers_point(outer, (x, y)) and covers_point(outer, (x + w - 1, y + h - 1))
           for (x, y, w, h), outer in zip(ordered, ordered[1:])):
        return {control_center(ordered[0]): ordered[0]}
    return hits


def covers_drink_point(center, point):
    """The caller rebinds the bottle ID and physical slot on the latest image."""
    from ..drink_icons import ICON_SIZE

    if center is None:
        return False
    x, y = center
    half = ICON_SIZE // 2
    return covers_point((x - half, y - half, ICON_SIZE, ICON_SIZE), point)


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


# Apply the same UI glyph mapping at initial classification and when the
# selection owner re-reads its controls. Card identity has separate rules.
_PROMPT_GLYPHS = str.maketrans('确认终决细详闭变弃选择强动发查战开长换', '確認終決細詳閉変棄選択強動発査戦開長換')
MOVE_LIMIT_CONFIRM = r'[✓✔レくメ]{0,2}[決决]定'
MOVE_LIMIT_ROI = (380, 1100, 280, 110)


def prompt_label(text):
    return compact_label(text).translate(_PROMPT_GLYPHS)


def is_deck_close_label(text):
    """Hiro _deck_list_open uses a substring only on the deck's close button."""
    return '閉じる' in prompt_label(text)


def is_move_limit_text(text):
    """Read only the dialog text. The host must also have a partial move receipt."""
    title = prompt_label(text)
    return '選択確認' in title or '上限まで選択せず' in title


def move_limit_point(host, image, *, proposed=None):
    """Hiro _card_move_page after a confirmed partial move, on its own prompt."""
    if search := getattr(host, 'choice_text', None):
        if box := search(image, 'IdolRoadChoiceCommit', MOVE_LIMIT_CONFIRM, MOVE_LIMIT_ROI):
            return proposed if proposed and covers_point(box, proposed) else control_center(box)
    # A filtered miss may mean either no text or an entirely different control.
    read = getattr(host, 'ocr', None)
    rows = read(image, roi=MOVE_LIMIT_ROI) if read else ()
    labels = [(compact_label(row.text), row) for row in rows if row.text and row.text.strip()]
    if not labels:
        return (523, 1159)
    hits = control_hits(tuple(row.box) for label, row in labels if re.fullmatch(MOVE_LIMIT_CONFIRM, label))
    if len(hits) == 1:
        point, box = next(iter(hits.items()))
        return proposed if proposed and covers_point(box, proposed) else point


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


class MoveCellRecheck:
    """Reuse time already spent in the exam loop instead of matching two OCR tuples."""

    def __init__(self):
        self.started = monotonic()
        self.first = None

    def ready(self, frame):
        from agent.production.produce.ops import POLL_INTERVAL

        if not frame or frame == self.first:
            return False
        # A synchronous poll can return the just-posted preview. Defer that
        # one early miss, never a positive marker or a counter increment.
        if self.first is None:
            self.first = frame
            return monotonic() - self.started >= POLL_INTERVAL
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
