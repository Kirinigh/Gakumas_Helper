"""Single-image exam routing. The host deliberately has no input or capture operation."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from agent.live_decision.live_core import dialogs
from agent.live_decision.hiro_runtime import hiro_module, hiro_ui_templates
from agent.live_decision.high_score.contracts import ActionKind


def _frame(top=None):
    image = np.zeros((1280, 720, 3), np.uint8)
    if top is not None:
        _header(image, top)
    return image


def _header(image, top):
    image[top:top + 50, 30:690] = (0, 173, 255)
    image[top + 8:top + 40, 60:178] = 255


def _row(text, x=500, y=1160):
    return SimpleNamespace(text=text, box=(x - 40, y - 14, 80, 28), score=.99)


def _host(source, *rows):
    calls = []

    def ocr(image, *, roi):
        assert image is source
        calls.append(roi)
        x, y, width, height = roi
        return tuple(row for row in rows
                     if x <= row.box[0] + 40 < x + width and y <= row.box[1] + 14 < y + height)

    return SimpleNamespace(ocr=ocr, calls=calls, context=None)


def _buttons(image):
    image[120:315, 39:689] = 255
    image[1147:1177, 110:328] = 255
    image[1148:1177, 391:613] = (0, 170, 255)


def _template(image, name):
    with hiro_ui_templates() as ui:
        part = ui.tpl(name)
        x, y, width, height = part.slice_rect
        image[y:y + height, x:x + width] = cv2.imread(str(ui.PACK / part.file))


@pytest.mark.parametrize(('kind', 'title', 'button'), [
    (ActionKind.PLAY_CARD, 'スキルカード使用の確認', '使用する'),
    (ActionKind.PLAY_CARD, 'スキルカード使用確認', '決定'),
    (ActionKind.PLAY_CARD, '✦使用確認', 'く決定'),
    (ActionKind.USE_DRINK, 'Pドリンク使用确认', '✓决定'),
    (ActionKind.USE_DRINK, '✦Ｐドリンク使用確認', '決定'),
    (ActionKind.USE_DRINK, 'Ｐドリンク使用の確認', '決定'),
    (ActionKind.END_TURN, 'ターン终了', 'くはい'),
])
def test_single_frame_confirm_above_choice_and_drink(kind, title, button):
    image = _frame(900)
    _buttons(image)
    _header(image, 400)
    host = _host(image, _row('ドリンク詳細', 120, 425), _row(title, 130, 925), _row(button), _row('使う', 620))
    result = dialogs.resolve_overlay(host, image, kind=kind, restoring=True)
    assert (result.phase, result.point) == ('dialog-confirm', (500, 1160))
    assert host.calls == [(0, 900, 720, 380)]


@pytest.mark.parametrize(('kind', 'title'), [
    (ActionKind.PLAY_CARD, 'Pドリンク使用確認'),
    (ActionKind.PLAY_CARD, '✦Pドリンク使用確認'),
    (ActionKind.PLAY_CARD, '✦AP使用確認'),
    (ActionKind.PLAY_CARD, 'ジュエル使用確認'),
    (ActionKind.USE_DRINK, 'スキルカード使用確認'),
    (ActionKind.USE_DRINK, 'APドリンク使用確認'),
    (ActionKind.USE_DRINK, '✦APドリンク使用確認'),
    (ActionKind.USE_DRINK, 'ジュエル使用の確認'),
    (ActionKind.END_TURN, 'Pドリンク使用確認'),
    (None, 'スキルカード使用確認'),
])
def test_mismatched_or_unowned_confirmation_is_covered(kind, title):
    image = _frame(900)
    _buttons(image)
    host = _host(image, _row(title, 120, 925), _row('決定'), _row('使う', 480))
    assert dialogs.resolve_overlay(host, image, kind=kind, restoring=True).phase == 'covered'


@pytest.mark.parametrize(('kind', 'title', 'button', 'x', 'phase'), [
    (ActionKind.END_TURN, 'リタイア', 'キャンセル', 140, 'auxiliary'),
    (ActionKind.PLAY_CARD, 'データ破棄', 'キヤンセル', 140, 'auxiliary'),
    (ActionKind.END_TURN, 'スキルカード詳細', '閉じる', 360, 'detail-close'),
    (ActionKind.USE_DRINK, 'Pドリンク使用の確認', '決定', 490, 'dialog-confirm'),
    (ActionKind.PLAY_CARD, 'スキルカード使用の確認', '使用する', 490, 'dialog-confirm'),
    (ActionKind.USE_DRINK, 'APドリンク使用確認', '決定', 490, None),
    (ActionKind.PLAY_CARD, 'ジュエル使用確認', '決定', 490, None),
    (ActionKind.END_TURN, 'ターン終了時', 'はい', 490, None),
    (ActionKind.END_TURN, 'リタイア', 'はい', 490, None),
])
def test_replay_uses_only_the_current_exam_dialog_button(kind, title, button, x, phase):
    import re

    from agent.live_decision.idol_road_maa import IdolRoadMaaBattle

    image = _frame(900)
    control = _row(button, x)
    host = _host(image, _row(title, 120, 925), control)
    host.choice_text = lambda img, node, pattern, roi: control.box if re.fullmatch(pattern, button) else None
    result = IdolRoadMaaBattle.pending_dialog_button(host, image, SimpleNamespace(kind=kind))
    assert result == ((control.box, phase) if phase else None)


def test_replay_accepts_paired_skill_templates_without_an_ocr_header():
    from agent.live_decision.idol_road_maa import IdolRoadMaaBattle

    image = _frame()
    host = _host(image)
    action = SimpleNamespace(kind=ActionKind.PLAY_CARD)
    _template(image, 'InProduce.DialogSkillCardUseConfirm.Title')
    assert IdolRoadMaaBattle.pending_dialog_button(host, image, action) is None
    _template(image, 'InProduce.DialogSkillCardUseConfirm.ButtonConfirm')
    box, phase = IdolRoadMaaBattle.pending_dialog_button(host, image, action)
    assert (dialogs._center(box), phase) == ((472, 1158), 'dialog-confirm')


def test_split_title_crop_wins_over_visible_use_and_unknown_button(monkeypatch):
    image = _frame(900)
    calls = []

    def read(frame, *, roi):
        assert frame is image
        calls.append(roi)
        if roi == (25, 900, 670, 50):
            return _row('使用', 100, 925), _row('确认', 200, 925)
        return _row('使用', 100, 925), _row('使う')

    monkeypatch.setattr(dialogs, 'upstream_drink_actions', lambda *_: pytest.fail('underlying use'))
    host = SimpleNamespace(ocr=read)
    assert dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK, restoring=True).phase == 'covered'
    assert calls == [(0, 900, 720, 380), (25, 900, 670, 50)]
    host.choice_text = lambda frame, node, *_: (400, 1130, 110, 50) if node == 'IdolRoadBattleConfirm' else None
    result = dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK)
    assert (result.phase, result.point) == ('dialog-confirm', (455, 1155))


@pytest.mark.parametrize('danger', [('リタ', 'イア'), ('データ', '破棄')])
def test_only_cancel_a_danger_even_with_visible_decision(danger):
    image = _frame(880)
    rows = (_row(danger[0], 95, 905), _row(danger[1], 185, 905), _row('使用確認', 250, 960), _row('決定'))
    no_cancel = _host(image, *rows)
    assert dialogs.resolve_overlay(no_cancel, image, kind=ActionKind.PLAY_CARD).phase == 'covered'
    host = _host(image, *rows, _row('メキャンセル', 215))
    result = dialogs.resolve_overlay(host, image, kind=ActionKind.PLAY_CARD)
    assert (result.phase, result.point) == ('auxiliary', (215, 1160))


@pytest.mark.parametrize(('title', 'button', 'phase'), [
    ('ターン终了', 'はい', 'dialog-confirm'), ('リタイア', 'キャンセル', 'auxiliary'),
])
def test_restore_headerless_dialog_requires_the_button_below(title, button, phase):
    image = _frame()
    kind = ActionKind.END_TURN
    for y in (None, 450, 1140):
        host = _host(image, _row(title, 100, 550), *(() if y is None else (_row(button, 490, y),)))
        result = dialogs.resolve_overlay(host, image, kind=kind, restoring=True)
        if y == 1140:
            assert (result.phase, result.point) == (phase, (490, 1140))
        else:
            assert result is None
    host = _host(image, _row('ターン終了時'), _row('はい'))
    assert dialogs.resolve_overlay(host, image, kind=kind, slow=True) is None


def test_ambiguous_confirm_does_not_select_first_ocr_row():
    image = _frame(830)
    host = _host(image, _row('使用確認', 120, 855), _row('決定'), _row('決定', 270))
    assert dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK).phase == 'covered'


@pytest.mark.parametrize(('kind', 'title', 'label', 'phase', 'x'), [
    (ActionKind.END_TURN, 'ターン終了', 'はい', 'dialog-confirm', 470),
    (ActionKind.PLAY_CARD, '使用確認', '決定', 'dialog-confirm', 470),
    (ActionKind.USE_DRINK, 'ドリンク詳細', '使う', 'drink-use', 480),
    (ActionKind.USE_DRINK, 'ドリンク詳細', 'キャンセル', 'drink-cancel', 180),
    (None, 'リタイア', 'キャンセル', 'auxiliary', 170),
    (None, 'スキルカード詳細', '閉じる', 'detail-close', 360),
])
@pytest.mark.parametrize('offset', [3, 48])
def test_single_button_read_twice_is_distinct_from_two_partly_overlapping_controls(kind, title, label, phase, x, offset):
    image = _frame(900)
    host = _host(image, _row(title, 160, 925), _row(label, x), _row(label, x + offset, 1161))
    hit = dialogs.resolve_overlay(host, image, kind=kind)
    if offset == 3:
        assert (hit.phase, hit.point) == (phase, (x, 1160))
        assert hit.covers((x + offset, 1161))
    else:
        assert hit.point is None


def test_overlapping_chain_does_not_turn_two_confirm_buttons_into_one():
    image = _frame(900)
    host = _host(image, _row('使用確認', 160, 925), _row('決定', 420), _row('決定', 390), _row('決定', 450))
    assert dialogs.resolve_overlay(host, image, kind=ActionKind.PLAY_CARD).point is None


def test_same_center_does_not_hide_a_narrower_region_when_another_control_is_present():
    narrow = SimpleNamespace(text='決定', box=(410, 1146, 20, 28))
    hits = dialogs._button_boxes((narrow, _row('決定', 420), _row('決定', 445)), '決定', 1000)
    assert len(hits) == 2


@pytest.mark.parametrize('reverse', [False, True])
def test_nested_button_label_uses_the_shared_visible_word(reverse):
    rows = [SimpleNamespace(text='決定', box=box) for box in ((380, 1140, 120, 40), (390, 1146, 22, 28))]
    if reverse:
        rows.reverse()
    hits = dialogs._button_boxes(rows, '決定', 1000)
    assert list(hits) == [(401, 1160)]


def test_choice_confirmation_belongs_to_the_move_receipt():
    image = _frame(885)
    host = _host(image, _row('スキルカード選択確認', 175, 910), _row('上限まで選択せず実行しますか？', 330, 1000),
                 _row('決定'))
    result = dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK, restoring=True)
    assert result == dialogs.Overlay('choice', None, 'move-limit')


def test_covered_lower_card_template_must_not_bypass_unread_upper_title():
    image = _frame(900)
    _template(image, 'InProduce.DialogSkillCardUseConfirm.Title')
    _template(image, 'InProduce.DialogSkillCardUseConfirm.ButtonConfirm')
    result = dialogs.resolve_overlay(_host(image), image, kind=ActionKind.PLAY_CARD)
    assert (result.phase, result.point) == ('covered', None)


def test_choice_after_drink_wins_over_old_use_button(monkeypatch):
    image = _frame()
    _buttons(image)
    host = _host(image, _row('保留へ移動', 120, 60), _row('使う'))
    monkeypatch.setattr(dialogs, 'upstream_drink_actions', lambda *_: pytest.fail('old drink control'))
    result = dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK, restoring=True)
    assert result == dialogs.Overlay('choice', None, 'move')


@pytest.mark.parametrize('top', [None, 880])
def test_drink_template_survives_empty_ocr_and_keeps_the_refreshed_use_point(top):
    from agent.live_decision.live_core import ports

    port = object.__new__(ports.ExamPort)
    image = _frame(top)
    _template(image, 'InProduce.ButtonUse')
    rows = [_row('Pドリンク詳細', 160, 905)] if top else []
    host = port.host = _host(image, *rows)
    assert port.drink_detail(image) == (True, (524, 1150))
    assert dialogs.visible_drink_use(host, image, lambda *_: {}, point=(503, 1150)) == (True, (503, 1150))
    assert dialogs.visible_drink_use(host, image, lambda *_: {}, point=(300, 1150)) == (True, None)
    hit = dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK, restoring=True)
    assert hit.phase == 'drink-use' and hit.covers((503, 1150))
    other = dialogs.resolve_overlay(host, image, kind=ActionKind.PLAY_CARD, restoring=True)
    assert other is None or other.phase != 'drink-use'


@pytest.mark.parametrize('caption, expected', [('く使う', (True, (505, 1050))), ('Pドリンク詳細', (True, None)),
                                               ('使用確認', (True, None)), ('キャンセル', (False, None))])
def test_drink_fallback_checks_hiros_footer_when_the_maa_strip_misses(caption, expected):
    image = _frame()
    host = _host(image, _row(caption, 505, 1050))
    assert dialogs.visible_drink_use(host, image, lambda *_: {}) == expected
    if expected[1]:
        hit = dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK, restoring=True)
        assert hit.phase == 'drink-use' and hit.point == expected[1]


@pytest.mark.parametrize('cover', ['通信エラー', 'Pドリンク使用確認', 'APドリンク使用確認', 'リタイア', '保留へ移動'])
def test_drink_template_does_not_cross_a_cover(cover):
    image = _frame(None if cover == '保留へ移動' else 910)
    _buttons(image)
    _template(image, 'InProduce.ButtonUse')
    host = _host(image, _row(cover, 160, 55 if cover == '保留へ移動' else 935))
    assert dialogs.visible_drink_use(host, image, lambda *_: {}) == (True, None)


def test_drink_detail_uses_current_button_only_for_pending_drink(monkeypatch):
    image = _frame(900)
    host = _host(image, _row('Pドリンク詳細', 140, 925), _row('使う'))
    result = dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK)
    assert (result.phase, result.point) == ('drink-use', (500, 1160))
    assert dialogs.resolve_overlay(host, image, kind=ActionKind.PLAY_CARD).phase == 'covered'
    blank = _frame()
    monkeypatch.setattr(dialogs, 'upstream_drink_actions', lambda _, frame: {'use': (460, 1110, 80, 40)})
    result = dialogs.resolve_overlay(_host(blank), blank, kind=ActionKind.USE_DRINK, restoring=True)
    assert (result.phase, result.point) == ('drink-use', (500, 1130))
    ambiguous = _host(image, _row('Pドリンク詳細', 140, 925), _row('使う'), _row('使う', 375))
    assert dialogs.resolve_overlay(ambiguous, image, kind=ActionKind.USE_DRINK).phase == 'covered'


@pytest.mark.parametrize('label', ['キャンセル', 'メキヤンセル'])
def test_cancel_only_drink_is_a_separate_control_and_never_use(label):
    from agent.live_decision.live_core.ports import ExamPort

    image = _frame(480)
    host = _host(image, _row('Pドリンク詳細', 118, 500), _row(label, 485))
    port = object.__new__(ExamPort)
    port.host = host
    hit = dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK)
    assert hit == dialogs.Overlay('drink-cancel', (485, 1160), 'drink-detail')
    assert port.drink_detail(image) == (True, None)
    assert dialogs.resolve_overlay(host, image).phase == 'covered'
    assert dialogs.resolve_overlay(host, image, kind=ActionKind.PLAY_CARD).phase == 'covered'


def test_drink_use_can_appear_after_cancel_without_ending_the_open_probe():
    from agent.live_decision.live_core.ports import ExamPort

    port = object.__new__(ExamPort)
    title, cancel = _row('ドリンク詳細', 135, 500), _row('キャンセル', 215)
    early, late = _frame(480), _frame(480)
    port.host = _host(early, title, cancel)
    assert port.drink_detail(early) == (True, None)
    port.host = _host(late, title, cancel, _row('く使う', 510))
    assert port.drink_detail(late) == (True, (510, 1160))


@pytest.mark.parametrize('late_use', [True, False])
def test_cancel_candidate_preserves_the_existing_drink_wait(late_use):
    from agent.live_decision.live_core.ports import Attempt, ExamPort
    from agent.live_decision.live_core.actions import ExamActions

    ready, early, late = _frame(), _frame(480), _frame(480)
    port = object.__new__(ExamPort)
    port.attempt = Attempt('drink:0', 0.)
    port.signature = lambda _: ((3, 50, 0), (1, 2, 3))
    taps = []
    now = 0.

    def advance(seconds):
        nonlocal now
        now += seconds

    def record(x, y, *, phase):
        taps.append((phase, (x, y), now))
        port.attempt.phases.add(phase)
        return len(taps)

    def capture():
        if not taps:
            return ready
        title, cancel = _row('Pドリンク詳細', 150, 500), _row('キャンセル', 215)
        if late_use and now - taps[0][2] >= 7.5:
            port.host = _host(late, title, cancel, _row('使う', 515))
            return late
        port.host = _host(early, title, cancel)
        return early

    port.capture, port.tap = capture, record
    result = ExamActions(port, clock=lambda: now, sleep=advance).drink(ready, (180, 225))
    if late_use:
        assert result.confirmed and not result.unavailable
        assert [entry[:2] for entry in taps] == [('drink-open', (180, 225)), ('drink-use', (515, 1160))]
        assert 7.5 <= now - taps[0][2] <= 8.
    else:
        assert result.unavailable and result.reason == 'drink-use-unavailable'
        assert now - taps[0][2] == pytest.approx(8.)
        assert [entry[0] for entry in taps] == ['drink-open']


def test_scoped_drink_controls_corroborate_only_a_visible_drink_detail(monkeypatch):
    image = _frame(480)
    controls = {'cancel': (140, 1130, 100, 50)}
    monkeypatch.setattr(dialogs, 'upstream_drink_actions', lambda *_: controls)
    kind = ActionKind.USE_DRINK
    assert dialogs.resolve_overlay(_host(image), image, kind=kind).phase == 'covered'
    host = _host(image, _row('Pドリンク詳細', 130, 500))
    assert dialogs.resolve_overlay(host, image, kind=kind) == dialogs.Overlay('drink-cancel', (190, 1155), 'drink-detail')
    blank = _frame()
    assert dialogs.resolve_overlay(_host(blank, _row('キャンセル')), blank, kind=kind, restoring=True) is None
    controls['use'] = (440, 1130, 100, 50)
    assert dialogs.resolve_overlay(host, image, kind=kind) == dialogs.Overlay('drink-use', (490, 1155), 'drink-detail')


@pytest.mark.parametrize('rows', [
    (_row('キャンセル', 190, 805),),
    (_row('キャンセル', 180), _row('キャンセル', 490)),
    (_row('キャンセル', 180), _row('使う', 370), _row('使う', 510)),
    (_row('捨てる', 230),),
])
def test_missing_or_ambiguous_drink_footer_cannot_cancel(rows):
    image = _frame(480)
    host = _host(image, _row('Pドリンク詳細', 130, 500), *rows)
    result = dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK)
    assert (result.phase, result.point) == ('covered', None)


def test_drink_cancel_is_not_taken_through_a_confirmation():
    image = _frame(480)
    _header(image, 905)
    host = _host(image, _row('Pドリンク詳細', 130, 500), _row('Pドリンク使用確認', 160, 930),
                 _row('キャンセル', 215))
    hit = dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK)
    assert (hit.phase, hit.point) == ('covered', None)


def test_paired_skill_template_precedes_choice_buttons():
    image = _frame()
    _buttons(image)
    host = _host(image)
    _template(image, 'InProduce.DialogSkillCardUseConfirm.Title')
    assert dialogs.resolve_overlay(host, image, kind=ActionKind.PLAY_CARD).phase == 'covered'
    _template(image, 'InProduce.DialogSkillCardUseConfirm.ButtonConfirm')
    result = dialogs.resolve_overlay(host, image, kind=ActionKind.PLAY_CARD)
    assert (result.phase, result.point) == ('dialog-confirm', (472, 1158))
    assert dialogs.resolve_overlay(host, image).phase == 'covered'


@pytest.mark.parametrize(('x', 'phase'), [(350, 'detail-close'), (490, 'covered')])
def test_skill_detail_has_a_distinct_close_region(x, phase):
    image = _frame(200)
    host = _host(image, _row('スキルカード詳細', 130, 225), _row('ターン終了時'), _row('闭じる', x))
    result = dialogs.resolve_overlay(host, image, kind=ActionKind.END_TURN)
    assert (result.phase, result.reason) == (phase, 'skill-detail')
    assert result.point == ((350, 1160) if phase == 'detail-close' else None)


def test_effects_require_both_diagonals_and_text():
    image = _frame()
    image[730:778, 336:384] = 255
    idx = np.arange(32)
    image[738 + idx, 344 + idx] = 0
    host = _host(image, _row('好調 スコア上昇量', 300, 210), _row('ターン終了時 再演', 300, 560))
    assert dialogs.resolve_overlay(host, image, slow=True) is None
    image[738 + idx, 375 - idx] = 0
    assert dialogs.resolve_overlay(_host(image), image, slow=True) is None
    assert dialogs.resolve_overlay(host, image, slow=True) == dialogs.Overlay('detail-close', (360, 754), 'effects')
    assert dialogs.resolve_overlay(host, image) is None


def test_deck_title_wins_over_shared_move_icon_and_needs_close():
    image = _frame()
    _template(image, 'InProduce.IconTitleSkillCardMove')
    from agent.production.paths import resource

    label = cv2.imread(str(resource('vision/templates/deck_list_title.png')))
    h, w = label.shape[:2]
    image[36:36 + h, 65:65 + w] = label
    host = _host(image, _row('移動', 380))
    assert dialogs.resolve_overlay(host, image) == dialogs.Overlay('covered', None, 'deck-list')
    host = _host(image, _row('閉じる', 380))
    assert dialogs.resolve_overlay(host, image) == dialogs.Overlay('detail-close', (380, 1160), 'deck-list')


@pytest.mark.parametrize('text', ['× 閉じる', '闭じる ×'])
def test_deck_close_with_icon_is_specific_to_the_deck_list(monkeypatch, text):
    from agent.production.vision import deck

    image = _frame()
    monkeypatch.setattr(deck, 'is_deck_list', lambda img, **kw: img is image)
    target = _row(text, 380)
    hit = dialogs.resolve_overlay(_host(image, target), image)
    assert hit == dialogs.Overlay('detail-close', (380, 1160), 'deck-list')
    assert hit.covers((360, 1160)) and not hit.covers((280, 1160))
    for rows in [(target, _row('閉じる', 315)), (_row(text, 380, 500),), (_row('移動', 380),)]:
        assert dialogs.resolve_overlay(_host(image, *rows), image).phase == 'covered'
    detail = _frame(200)
    host = _host(detail, _row('スキルカード詳細', 130, 225), target)
    assert dialogs.resolve_overlay(host, detail) == dialogs.Overlay('covered', None, 'skill-detail')


@pytest.mark.parametrize(('label', 'kind', 'reason'), [
    ('保留へ移動', ActionKind.USE_DRINK, 'move'), ('コピー!', ActionKind.CHOOSE_TARGET, 'copy'),
    ('強化l', ActionKind.CHOOSE_TARGET, 'enhance'), ('削除', ActionKind.CHOOSE_TARGET, 'remove'),
    ('使用', ActionKind.FREE_PLAY, 'free-play'), ('使用', ActionKind.PAID_PLAY, 'paid-play'),
    ('使用', None, 'selection'),
])
def test_choice_only_routes_the_panel(label, kind, reason):
    image = _frame()
    _buttons(image)
    host = _host(image, _row(label, 110, 52))
    assert dialogs.resolve_overlay(host, image, kind=kind) == dialogs.Overlay('choice', None, reason)


def test_disabled_mandatory_move_is_still_a_choice():
    image = _frame()
    image[1120:1200, 232:489] = (77, 103, 186)
    _template(image, 'InProduce.IconTitleSkillCardMove')
    result = dialogs.resolve_overlay(_host(image, _row('保留へ移動', 150, 55)), image)
    assert (result.phase, result.point, result.reason) == ('choice', None, 'move')


def test_tower_list_star_and_formation_band_do_not_consume_an_exam_tick():
    image = _frame()
    _template(image, 'InProduce.IconTitleSkillCardMove')
    assert dialogs.resolve_overlay(_host(image, _row('アイドルヘの道', 130, 56)), image) is None
    assert dialogs.exam_scene('TOWER_LIST') == 'outside'
    image = _frame(282)
    host = _host(image, _row('審查基準', 260, 310), _row('挑戦する', 370, 1090))
    assert dialogs.resolve_overlay(host, image) is None
    assert dialogs.exam_scene('TOWER_FORMATION') == 'outside'


def test_resume_retire_option_is_not_a_retire_confirmation():
    image = _frame(650)
    host = _host(image, _row('アイドルへの道再開', 135, 675), _row('リタイア', 590, 675),
                 _row('キャンセル', 220), _row('再開する'))
    assert dialogs.resolve_overlay(host, image) == dialogs.Overlay('covered', None, 'resume')


@pytest.mark.parametrize(('title', 'phase'), [
    ('通信工ラー', 'communication'), ('网络错误', 'communication'), ('通信エラー', 'communication'),
    ('データ更新', 'date-change'), ('日付変更', 'date-change'),
])
def test_interrupt_never_uses_the_button_behind_it(title, phase):
    image = _frame(900)
    _buttons(image)
    host = _host(image, _row(title, 120, 925), _row('使用確認', 210, 970), _row('決定'))
    result = dialogs.resolve_overlay(host, image, kind=ActionKind.USE_DRINK, restoring=True)
    assert (result.phase, result.point) == (phase, None)


@pytest.mark.parametrize('background', ['orange', 'lower-band', 'body-text'])
def test_network_title_must_be_in_the_actual_header(background):
    image = _frame()
    orange = (30, 160, 245)
    if background == 'orange':
        image[:865] = orange
    image[865:930] = orange
    image[878:903, 60:180] = 255
    image[930:1090] = 255
    if background != 'orange':
        _header(image, 1090)
    host = _host(image, _row('通信エラー', 130, 980 if background == 'body-text' else 890))
    result = dialogs.resolve_overlay(host, image)
    assert result.phase == ('covered' if background == 'body-text' else 'communication')


def test_lesson_footer_is_not_a_dialog_but_can_hide_one_above():
    image = _frame(1210)
    assert dialogs.resolve_overlay(_host(image), image) is None
    _header(image, 910)
    host = _host(image, _row('日付変更', 160, 935))
    assert dialogs.resolve_overlay(host, image).phase == 'date-change'


@pytest.mark.parametrize('reader', ['dispatch', 'restore', 'visible', 'native', 'replay', 'opening'])
@pytest.mark.parametrize('background', ['footer', 'orange', 'both', 'ordinary-above-footer'])
def test_exam_consumers_agree_on_the_foreground_under_the_lesson_footer(reader, background):
    from agent.live_decision import idol_road_choice
    from agent.idol_road_search import playback
    from agent.live_decision.live_core import ports, opening, visible_moves
    from agent.live_decision.hiro_maa_exam import MaaExam

    image = _frame()
    if background in ('orange', 'both'):
        image[:930] = (30, 160, 245)
        image[878:903, 60:180] = 255
        image[930:1090] = 255
    if background != 'orange':
        _header(image, 1210)
    if background == 'ordinary-above-footer':
        _header(image, 865)
    host = _host(image, _row('保留へ移動', 135, 55), _row('通信エラー', 125, 890))
    covered = background != 'footer'
    if reader == 'dispatch':
        assert (ports.ExamPort.dialog_top(None, image) is not None) == covered
    elif reader == 'restore':
        assert bool(MaaExam._recovery_interstitial(image)) == covered
    elif reader == 'visible':
        title = visible_moves.VisibleMoves(host, pytest.fail)._title(image)
        assert title == ('' if covered else '保留へ移動')
    elif reader == 'native':
        assert idol_road_choice._same_panel(host, image, SimpleNamespace(effect_type=9, destination=7)) != covered
    elif reader == 'opening':
        assert (opening.battle_dialog_header(image) is not None) == covered
    else:
        assert (playback.battle_dialog_header(image) is not None) == covered
    hit = dialogs.resolve_overlay(host, image)
    assert (hit.phase if hit else None) == ('communication' if covered else None)


def test_orange_loading_dialog_precedes_the_drink_template():
    image = _frame()
    image[:930] = (30, 160, 245)
    image[878:903, 60:180] = 255
    image[930:1090] = 255
    _template(image, 'InProduce.ButtonUse')
    host = _host(image, _row('通信エラー', 125, 890))
    assert dialogs.visible_drink_use(host, image, lambda *_: {}) == (True, None)


def test_animation_and_hand_preview_do_not_become_exits():
    image = _frame()
    host = _host(image, _row('SELECT', 360, 1120))
    assert dialogs.resolve_overlay(host, image, kind=ActionKind.PLAY_CARD) is None
    assert host.calls == []
    for page in ('TRANSITION', 'PRACTICE', 'SKILL_CARD_REMOVAL', 'SELECT_CARD', 'TOWER_RANKING', None):
        assert dialogs.exam_scene(page) is None
    for page in ('ACTION_SELECT', 'home', 'TITLE', 'HIF_ROUND_INTERVAL'):
        assert dialogs.exam_scene(page) == 'outside'
    assert dialogs.exam_scene('HIF_EXAM_RESULT') == 'result'
    assert dialogs.exam_scene('TOWER_EXAM') == 'exam'


def test_exam_port_retains_the_attempt_and_does_not_resend_confirm():
    from agent.live_decision.live_core.ports import Attempt, ExamPort

    image = _frame(825)
    attempt = Attempt('drink:0', 0, phases={'drink-open', 'drink-use'})
    calls = []

    def record(x, y, *, phase):
        calls.append((x, y, phase))
        attempt.phases.add(phase)
        return 41

    host = _host(image, _row('Pドリンク使用確認', 180, 850), _row('決定'), _row('使う', 420))
    port = SimpleNamespace(host=host, attempt=attempt, restoring=True, tap=record)
    assert ExamPort.overlay(port, image)
    assert ExamPort.overlay(port, image)
    assert calls == [(500, 1160, 'dialog-confirm')]
    assert port.attempt is attempt


@pytest.mark.parametrize('title', ['Pドリンク使用確認', '通信エラー', 'データ更新', 'リタイア', None])
def test_drink_probe_never_returns_use_behind_a_front_panel(monkeypatch, title):
    from agent.live_decision.live_core import ports

    image = _frame(910 if title else None)
    _buttons(image)
    heading = _row(title, 160, 935) if title else _row('保留へ移動', 135, 55)
    port = object.__new__(ports.ExamPort)
    port.host = _host(image, heading, _row('使う', 482, 1155))
    monkeypatch.setattr(ports, 'upstream_drink_actions', lambda *_: {'use': (420, 1130, 124, 50)})
    assert port.drink_detail(image) == (True, None)


@pytest.mark.parametrize('top', [None, 910])
def test_drink_probe_retains_visible_detail_and_headerless_controls(monkeypatch, top):
    from agent.live_decision.live_core import ports

    image = _frame(top)
    port = object.__new__(ports.ExamPort)
    port.host = _host(image, _row('Pドリンク詳細', 145, 935), _row('使う', 482, 1155))
    monkeypatch.setattr(ports, 'upstream_drink_actions', lambda *_: {'use': (420, 1130, 124, 50)})
    assert port.drink_detail(image) == (True, (482, 1155))


@pytest.mark.parametrize('title', ['Pドリンク使用確認', '未読ダイアログ'])
@pytest.mark.parametrize(('slow', 'restoring'), [(False, False), (True, False), (False, True)])
def test_covered_port_checks_result_without_entering_underlying_choice(title, slow, restoring):
    from agent.live_decision.live_core.ports import Attempt, ExamPort

    image = _frame(910)
    _buttons(image)
    attempt = Attempt('drink:0', 1., phases={'drink-open'})
    host = _host(image, _row(title, 160, 935), _row('使う', 482, 1155))
    seen = []
    port = SimpleNamespace(host=host, attempt=attempt, restoring=restoring,
                           choice=lambda *_: pytest.fail('choice controls behind the upper dialog'),
                           tap=lambda *args, **kwargs: pytest.fail('covered frame has no target'),
                           ended=lambda frame: seen.append(frame))
    assert ExamPort.overlay(port, image, slow=slow)
    assert len(seen) == 1 and seen[0] is image
    assert port.attempt is attempt and attempt.phases == {'drink-open'}


def test_port_still_delegates_an_uncovered_choice():
    from agent.live_decision.live_core.ports import Attempt, ExamPort

    image = _frame()
    _buttons(image)
    host = _host(image, _row('保留へ移動', 135, 55))
    seen = []
    port = SimpleNamespace(host=host, attempt=Attempt('drink:0', 1., phases={'drink-open', 'drink-use'}),
                           restoring=True, choice=lambda frame, hit: seen.append((frame is image, hit)) or True)
    assert ExamPort.overlay(port, image)
    assert seen == [(True, dialogs.Overlay('choice', None, 'move'))]


@pytest.mark.parametrize('title', ['通信エラー', 'データ更新'])
def test_one_loop_tick_hands_interrupt_to_its_owner_before_any_stage_work(title):
    from agent.live_decision.live_core.loop import ExamLoop, ReturnToRoute
    from agent.live_decision.live_core.ports import ExamPort

    image = _frame(905)
    _buttons(image)
    calls = []
    port = SimpleNamespace(host=_host(image, _row(title, 160, 930)), attempt=None, restoring=False, result=None,
                           classify=None, capture=lambda: image, communication=lambda frame: calls.append(frame))
    port.overlay = lambda frame, **kwargs: ExamPort.overlay(port, frame, **kwargs)
    loop = ExamLoop(port, clock=lambda: 0.)
    with pytest.raises(ReturnToRoute) as exc:
        loop.tick()
    if title == '通信エラー':
        assert exc.value.category == 'dialog'
        assert len(calls) == 1 and calls[0] is image
    else:
        assert exc.value.category == 'date_change'
        assert not calls


def test_departure_retains_the_existing_cadence_and_ignores_transitions():
    from agent.live_decision.live_core import timing
    from agent.live_decision.live_core.loop import Departure

    departure = Departure(lambda name: SimpleNamespace(name=name))
    assert departure.check('home', now=0., missing=0.) is None
    now = timing.LEAVE_AFTER
    for page in ('home', 'TRANSITION', 'TOWER_RANKING', 'TOWER_RANKING', 'ACTION_SELECT'):
        assert departure.check(page, now=now, missing=now) is None
        now += timing.LEAVE_INTERVAL
    assert departure.check('ACTION_SELECT', now=now, missing=now) == 'ACTION_SELECT'
