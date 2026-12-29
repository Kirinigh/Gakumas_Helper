"""Classify the frontmost exam panel and keep nested reads under the same Maa owner."""

import re
from typing import Literal
from dataclasses import field, dataclass

import numpy as np

from .device import bind_inputs
from .choices import NATIVE_HEADINGS, control_hits, covers_point, prompt_label, is_move_limit_text, is_deck_close_label
from .choices import control_center as _center
from ..exam_hud import battle_choice_buttons
from ..hif_upstream_ui import upstream_drink_actions
from ..high_score.contracts import ActionKind


@dataclass(frozen=True, slots=True)
class Overlay:
    phase: Literal['dialog-confirm', 'drink-use', 'drink-cancel', 'auxiliary', 'detail-close',
                   'communication', 'date-change', 'choice', 'covered']
    point: tuple[int, int] | None
    reason: str
    choice_heading: str | None = field(default=None, compare=False)
    bounds: tuple[int, int, int, int] | None = field(default=None, compare=False)

    @classmethod
    def control(cls, phase, box, reason):
        return cls(phase, _center(box), reason, bounds=tuple(box))

    def covers(self, point):
        return self.point == point or covers_point(self.bounds, point)


def exam_scene(page: str | None) -> Literal['exam', 'result', 'outside'] | None:
    """Classify an existing page hit. A ranking guess alone cannot settle a tower."""
    if page in ('EXAM', 'TOWER_EXAM', 'HIF_EXAM'):
        return 'exam'
    if page in ('HIF_EXAM_RESULT', 'HIF_FINALS_RANKING', 'TOWER_RESULT'):
        return 'result'
    if page in ('home', 'title', 'TITLE', 'ACTION_SELECT', 'PRODUCE_END', 'CONSULT',
                'HIF_ROUND_INTERVAL', 'ALLOWANCE', 'STUDY', 'OUTING', 'SELECT_PITEM', 'SELECT_DRINK',
                'TOWER_LIST', 'TOWER_LAYERS', 'TOWER_FORMATION', 'TOWER_RESUME'):
        return 'outside'
    return None


_CLOSE = (240, 1110, 260, 100)
_CANCEL = ('キャンセル', 'キヤンセル')
_CONFIRM = {
    ActionKind.END_TURN: ('はい',),
    ActionKind.PLAY_CARD: ('決定', '使用する'),
    ActionKind.USE_DRINK: ('決定',),
}
_PANEL_ICONS = ('InProduce.IconTitleSkillCardMove', 'InProduce.IconTitleSkillCardEnhance',
                'InProduce.IconTitleSkillCardRemoval')


def _label(row):
    return prompt_label(row.text)


def _button_boxes(rows, pattern, min_y):
    return control_hits(row.box for row in rows if re.fullmatch(pattern, _label(row))
                        and _center(row.box)[1] >= min_y)


def _button(host, image, rows, labels, *, min_y, cancel=False):
    # OCR sometimes attaches the check mark or X to the beginning of a label.
    pattern = r'.{0,2}(?:' + '|'.join(labels) + ')'
    hits = _button_boxes(rows, pattern, min_y)
    if hits:
        return next(iter(hits.values())) if len(hits) == 1 else None
    search = getattr(host, 'choice_text', None)
    if search is not None:
        node = 'IdolRoadBattleCancel' if cancel else 'IdolRoadBattleConfirm'
        box = search(image, node, pattern, (20, min_y, 680, 1265 - min_y))
        if box is not None and _center(box)[1] >= min_y:
            return box
    return None


def visible_drink_use(host, image, read_buttons, *, point=None):
    """An OCR hit below an intervening modal is never the current Use button."""
    if battle_dialog_header(image) is not None or battle_choice_buttons(image) is not None:
        hit = resolve_overlay(host, image, kind=ActionKind.USE_DRINK)
        if hit is None or hit.phase != 'drink-use':
            return True, None
        if point is None or hit.covers(point):
            return True, hit.point if point is None else point
        # A refreshed OCR rectangle may shift while still covering the point.
        box = read_buttons(host.context, image).get('use')
        return True, point if covers_point(box, hit.point) and covers_point(box, point) else None
    hit = _drink_control(host, image, None, below=0, read_buttons=read_buttons)
    if hit is None or hit.phase != 'drink-use':
        return hit is not None, None
    return True, hit.point if point is None else point if hit.covers(point) else None


def _drink_control(host, image, rows, *, below, read_buttons=None):
    """Report a visible control. Only the attempt owner knows when the use wait expired."""
    from agent.production.vision import ui_templates as ui

    # Hiro _drink_detail: the fixed Use template can survive an unread label.
    # An unheaded probe must stay in the button row, not the effect description.
    minimum = max(500, below) if below else 1000
    uses = _button_boxes(rows or (), r'.{0,2}使う', minimum)
    if len(uses) > 1:
        return Overlay('covered', None, 'drink-detail')
    if getattr(image, 'shape', ()) == (1280, 720, 3):
        match = ui.tpl('InProduce.ButtonUse').find(image)
        if match and match.center.y >= minimum:
            return Overlay.control('drink-use', match.rect.xywh, 'drink-detail')
    if uses:
        return Overlay.control('drink-use', next(iter(uses.values())), 'drink-detail')
    controls = (read_buttons or upstream_drink_actions)(getattr(host, 'context', None), image)
    if (use := controls.get('use')) is not None:
        if _center(use)[1] >= minimum:
            return Overlay.control('drink-use', use, 'drink-detail')
        return Overlay('covered', None, 'drink-detail')
    if rows is None:
        # The ordinary Maa strip starts at y=1120. Hiro also reads higher
        # footers, and a late button must not cause a second bottle tap.
        rows = host.ocr(image, roi=(0, 700, 720, 540))
        title = ''.join(_label(row) for row in rows)
        uses = _button_boxes(rows, r'.{0,2}使う', minimum)
        if any(label in title for label in ('使用確認', '使用の確認', 'リタイア', '破棄')):
            return Overlay('covered', None, 'dialog')
        if len(uses) == 1:
            return Overlay.control('drink-use', next(iter(uses.values())), 'drink-detail')
        if controls or uses or 'ドリンク詳細' in title:
            return Overlay('covered', None, 'drink-detail')
    if below:
        # A cancellation requires the frontmost drink title and its own footer.
        # On a headerless restore the same label could belong to a card choice.
        floor = max(1000, below)
        cancels = _button_boxes(rows, r'.{0,2}(?:' + '|'.join(_CANCEL) + ')', floor)
        if not cancels and (box := controls.get('cancel')) is not None and _center(box)[1] >= floor:
            cancels[_center(box)] = box
        if len(cancels) == 1:
            return Overlay.control('drink-cancel', next(iter(cancels.values())), 'drink-detail')
    return Overlay('covered', None, 'drink-detail') if below else None


def _close_detail(host, image, rows, reason):
    def targets(texts):
        for row in texts:
            x, y = _center(row.box)
            if reason == 'deck-list':
                if 240 <= x <= 500 and 1110 <= y <= 1210 and is_deck_close_label(row.text):
                    yield row.box
            elif 330 <= x <= 410 and 1130 <= y <= 1190 and _label(row) == '閉じる':
                yield row.box

    points = control_hits(targets(rows)) or control_hits(targets(host.ocr(image, roi=_CLOSE)))
    if len(points) == 1:
        return Overlay.control('detail-close', next(iter(points.values())), reason)
    return Overlay('covered', None, reason)


def _effects(image, rows):
    # This page has no orange title. Its close control is a dark X on a white square.
    square = image[730:778, 336:384]
    if np.mean(square > 220) < .70:
        return None
    center = square[8:40, 8:40]
    if any(np.mean(np.diagonal(part) < 175) < .9 for part in (center, center[:, ::-1])):
        return None
    text = ''.join(_label(row) for row in rows if _center(row.box)[1] < 710)
    if all(word in text for word in ('好調', 'スコア上昇量', 'ターン終了時', '再演')):
        return Overlay.control('detail-close', (336, 730, 48, 48), 'effects')
    return None


def _interrupt(title):
    if any(word in title for word in ('通信エラー', '通信工ラー', '通信中にエラー', '网络错误', '通信错误')):
        return Overlay('communication', None, 'communication-error')
    if any(word in title for word in ('日付変更', '日付が変わりました', 'データ更新')):
        return Overlay('date-change', None, 'data-update' if 'データ更新' in title else 'date-change')
    return None


def _title(host, image, rows, band):
    top, bottom = band
    cells = [row for row in rows if top <= _center(row.box)[1] <= bottom]
    title = ''.join(_label(row) for row in sorted(cells, key=lambda r: r.box[0]))
    keys = ('使用確認', '使用の確認', '選択確認', 'スキルカード詳細', 'ドリンク詳細', 'ターン終了',
            'リタイア', '破棄', '審査基準', '再開')
    if not (_interrupt(title) or any(key in title for key in keys)):
        # The lower half of a title can be detected as a narrow separate stripe.
        start = max(0, top - 40) if bottom - top < 40 else top
        crop = host.ocr(image, roi=(25, start, 670, bottom - start))
        title = ''.join(_label(row) for row in crop) or title
    return title


def _confirm(title, kind):
    if kind is ActionKind.END_TURN:
        return re.search(r'ターン終了(?!時)', title) is not None
    # Allow a title ornament, never an AP or currency prefix.
    if kind is ActionKind.PLAY_CARD:
        return re.search(r'^[^\w]{0,2}使用確認|スキルカード使用(?:の)?確認', title) is not None
    return kind is ActionKind.USE_DRINK and re.match(r'[^\w]{0,2}(?:P?ドリンク)?使用(?:の)?確認', title) is not None


def _choice_reason(label, kind):
    # A shared 使用 label cannot tell whether the effect waives the cost.
    for words, reason in ((('移動', '保留'), 'move'), (('コピー', '作成', '複製'), 'copy'),
                          (('強化', '成長'), 'enhance'), (('削除',), 'remove')):
        if any(word in label for word in words):
            return reason
    if kind in (ActionKind.FREE_PLAY, ActionKind.PAID_PLAY):
        return 'free-play' if kind is ActionKind.FREE_PLAY else 'paid-play'
    return 'selection'


def _choice(host, image, rows, kind):
    # A mandatory move has only one, initially disabled button. The same title
    # icon also appears on the deck list, which the caller has checked first.
    buttons = battle_choice_buttons(image)
    if buttons is None:
        from agent.production.vision import ui_templates as ui

        if not any(ui.tpl(name).exists(image, region=(0, 15, 150, 85)) for name in _PANEL_ICONS):
            return None
    # Share exactly the heading crop used to bind the effect. The right-hand
    # control and score behind this panel can otherwise leak into the label.
    title_rows = [row for row in rows if _center(row.box)[0] < 360 and 25 <= _center(row.box)[1] < 90]
    if not title_rows:
        title_rows = host.ocr(image, roi=(0, 25, 360, 65))
    raw = ''.join(row.text for row in sorted(title_rows, key=lambda row: row.box[0])).strip()
    heading = prompt_label(raw)
    # The tower list also displays the same star icon beside アイドルへの道.
    if buttons is None and not re.search(r'移動|保留|コピー|作成|複製|強化|成長|削除|選択|発動|使用', heading):
        return None
    return Overlay('choice', None, _choice_reason(heading, kind), raw or None)


def battle_dialog_header(image):
    """Use Hiro's title reader consistently, including on a solid orange load screen."""
    from agent.production.vision.pages import dialog_header

    band = dialog_header(image)
    # An orange lesson footer can mask a real title. Inspect the area above it
    # with the same reader, not a second detector with different coverage.
    if band and band[0] >= 1100:
        return dialog_header(image[:band[0]])
    return band


def resolve_overlay(host, image, *, kind=None, slow=False, restoring=False, inside_choice=False) -> Overlay | None:
    """Only return an action point for a matching pending intent or a safe dismissal.

    A covered frame consumes no input. The owner retains the outstanding action
    and handles choices, recovery, and receipts for its own dispatches.
    """
    from agent.production.vision import deck as vision_deck

    if getattr(image, 'shape', ()) != (1280, 720, 3):
        return None
    band = battle_dialog_header(image)
    if inside_choice and band is None:
        # The choice reader already owns this frame and its card grid.
        return None
    top = band[0] if band else 0
    below = band[1] if band else 0
    rows = tuple(host.ocr(image, roi=(0, top, 720, 1280 - top))) if band or slow or restoring else ()
    text = ''.join(_label(row) for row in rows)
    title = _title(host, image, rows, band) if band else text
    if band:
        if interrupted := _interrupt(title):
            return interrupted
        if '審査基準' in title and '挑戦する' in text:
            return None  # The formation's orange score strip is part of the page.
        if '再開' in title and '再開する' in text:
            # The right-hand リタイア is a separate option, not a discard warning.
            return Overlay('covered', None, 'resume')
        if not title and top:
            # A lower orange loading stripe may be detected instead of the real header.
            previous = battle_dialog_header(image[:top])
            if previous and (interrupted := _interrupt(_title(host, image, (), previous))):
                return interrupted
    elif slow and (effects := _effects(image, rows)):
        return effects

    if any(word in title or word in text for word in ('リタイア', '破棄')):
        box = _button(host, image, rows, _CANCEL, min_y=max(600, below), cancel=True)
        if box is not None:
            return Overlay.control('auxiliary', box, 'cancel-danger')
        return Overlay('covered', None, 'danger') if band else None

    if band and 'スキルカード詳細' in title:
        return _close_detail(host, image, rows, 'skill-detail')
    if is_move_limit_text(title) or is_move_limit_text(text):
        # The choice owner needs the original move receipt to confirm a partial quota.
        return Overlay('choice', None, 'move-limit')
    confirm = _confirm(title, kind)
    if confirm:
        box = _button(host, image, rows, _CONFIRM[kind], min_y=max(1000, below))
        if box is not None:
            return Overlay.control('dialog-confirm', box, kind.value)
    if not band or not title or (confirm and kind is ActionKind.PLAY_CARD):
        from agent.production.vision import ui_templates as ui

        heading = ui.tpl('InProduce.DialogSkillCardUseConfirm.Title').find(image)
        if heading and (not band or top <= heading.center.y <= below):
            match = ui.tpl('InProduce.DialogSkillCardUseConfirm.ButtonConfirm').find(image)
            if kind is ActionKind.PLAY_CARD and match is not None:
                return Overlay.control('dialog-confirm', match.rect.xywh, 'skill-confirm')
            return Overlay('covered', None, 'skill-confirm')
    if confirm or '使用確認' in title or '使用の確認' in title:
        return Overlay('covered', None, 'unresolved-confirmation') if band else None

    if not band:
        if vision_deck.is_deck_list(image, any_tab=True):
            return _close_detail(host, image, rows, 'deck-list')
        if 'ドリンク詳細' not in title and (panel := _choice(host, image, rows, kind)):
            return panel
    if kind is ActionKind.USE_DRINK and ('ドリンク詳細' in title or not band and restoring):
        # With no title, use the existing scoped drink control reader only.
        return _drink_control(host, image, rows, below=below)

    return Overlay('covered', None, 'dialog') if band else None


class _ChoiceCovered(Exception):
    """Keep the current receipts and let the outer loop observe the covering page."""


def _changed_prompt(first, current):
    """A new effect may replace a covered panel without moving a single thumbnail."""
    from .visible_moves import _destination

    if not first or not current or not first.choice_heading or not current.choice_heading:
        return False
    left, right = (prompt_label(page.choice_heading) for page in (first, current))
    if left == right:
        return False
    if '削除' in right:
        return True
    effects = {k for k, pattern in NATIVE_HEADINGS.items() if re.search(pattern, left)}
    new = {k for k, pattern in NATIVE_HEADINGS.items() if re.search(pattern, right)}
    if effects and new and effects.isdisjoint(new):
        return True
    if 9 in effects & new:
        initial = _destination(left)
        return initial is not None and _destination(right, initial) not in (None, initial)
    return False


def read_native_choice(port, image, hit):
    """Keep the same native choice and pre-swipe pixels while servicing a dialog."""
    host = port.host
    capture, click = host.capture, host.click
    if hit is not None and hit.phase == 'choice':
        port._dismissed = None

    def read():
        frame = capture()
        # The existing communication handler can retain its capture callback.
        # It must always recheck through the raw owner, never through this choice.
        if port is None or host.capture is not read:
            return frame
        cover = resolve_overlay(host, frame, inside_choice=True)
        if cover is None or cover.phase == 'choice':
            return frame
        if cover.phase not in ('communication', 'date-change', 'auxiliary', 'detail-close') and cover.reason != 'resume':
            raise _ChoiceCovered
        with bind_inputs(host, capture, click):
            port.last_image = frame
            port.overlay(frame, hit=cover)
            fresh = port.capture()
        # A visible dialog is neither a list displacement nor a closed menu.
        # Re-enter the owning loop without issuing another tap or swipe here.
        upper = resolve_overlay(host, fresh)
        if fresh is None or (upper is not None and upper.phase != 'choice') or _changed_prompt(hit, upper):
            raise _ChoiceCovered
        port._dismissed = None
        return fresh

    with bind_inputs(host, read, click):
        try:
            if hit is not None and hit.phase == 'choice' and hit.choice_heading:
                return port.bridge.feedback.read(image, choices_only=True, choice_heading=hit.choice_heading)
            return port.bridge.feedback.read(image, choices_only=True)
        except _ChoiceCovered:
            return True
        finally:
            # A cached communication reader must not retain a completed policy or panel.
            port = hit = None
