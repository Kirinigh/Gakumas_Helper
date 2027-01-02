"""Exercise the actual exam click guard with replacement images and no controller."""

from copy import deepcopy
from types import SimpleNamespace as NS
from dataclasses import replace

import numpy as np
import pytest

from agent.live_decision import idol_road_choice as choice
from agent.production.vision import card_move
from agent.production.runtime import guard
from agent.live_decision.live_core import maa_exam as exam
from agent.live_decision.live_core.rules import NativeChoice
from agent.live_decision.live_core.session import TargetChanged
from agent.live_decision.high_score.contracts import CardRef, ActionKind

MENU = NativeChoice('hold', 9, 7, 0, 1, (CardRef('a', '11'), CardRef('b', '22')), ('Deck', 'Deck'))
BOXES = choice.CHOICE_BOXES[:2]
OK = (440, 1120, 150, 64)
CANCEL = (110, 1120, 150, 64)


@pytest.fixture
def guarded(monkeypatch):
    frame = NS(size=1, ids=('22', '11'), title='保留へ移動', count=0, quota=1, marker=None,
               cancel=CANCEL, confirm=OK, detail='B+', limit='上限まで選択せず実行しますか？', hidden=False)
    host = NS(frame_id='original', position_owner='run', context=None, current=frame, client_size=(720, 1280),
              pending_record={'pending': {}}, snapshots=[], guard_calls=[], events=[], refreshes=[], heading_reads=0,
              capture=lambda: frame, preview_only=False, algorithm='recorded',
              kernel=NS(cards={'11': NS(name='A'), '22': NS(name='B+')}), loadout=NS(idol=NS(plan='logic')))
    host.write_pending_record = lambda: host.snapshots.append(deepcopy(host.pending_record['pending']))
    host.choice_card_id = lambda image, box, slot, faces: image.ids[slot]
    host.formation_matcher = NS(identify_visible_target=lambda image, box, plan: image.ids[BOXES.index(box)])
    host.choice_text = lambda image, *_: image.confirm

    def read_ocr(image, *, roi):
        if roi == (0, 25, 360, 65):
            host.heading_reads += 1
            text = image.title
        elif roi == (140, 1100, 520, 120):
            text = '移動' if image.quota is None else f'{image.count}/{image.quota} 移動'
        elif roi == (380, 1100, 280, 110):
            return [NS(text=image.footer_text, box=OK)] if getattr(image, 'footer_text', '') else []
        else:
            assert roi == (120, 780, 500, 420)
            text = image.limit
        return [NS(text=text, box=(0, 0, 50, 30))]

    def poll(probe, purpose):
        for _ in range(2):
            answer = probe(frame)
            if answer is not None:
                return answer
        raise TimeoutError(purpose)

    def dispatch(point, *, purpose):
        # The checkpoint may first contain the intent here, never before check_tap.
        pending = host.snapshots[-1]
        if purpose == 'confirm-move-limit':
            intent = pending['move_limit']
        else:
            steps = pending['choice_progress']['steps']
            intent, = [step for step in steps.values() if step['job'] is None]
        assert (intent['frame'], intent['job'], intent['purpose']) == (host.frame_id, None, purpose)
        host.events.append((purpose, point))
        if purpose in ('select-move-choice', 'preview-move-choice', 'preview-recorded-copy'):
            frame.marker = next(i for i, box in enumerate(BOXES) if choice._center(box) == point)
            if purpose == 'select-move-choice' or not host.preview_only:
                frame.count += 1
        return 100 + len(host.events)

    def check_tap(screen, x, y, words):
        host.guard_calls.append(deepcopy(host.pending_record['pending']))
        changed = host.refreshes.pop(0) if host.refreshes else None
        if changed is not None:
            host.frame_id = f'fresh-{len(host.guard_calls)}'
            screen.frame = NS(img=NS(**{**vars(frame), **changed}))

    def grid(image, **kwargs):
        if image.hidden:
            raise ValueError('grid disappeared')
        return BOXES

    def marker(image, boxes):
        if image.marker is not None and BOXES[image.marker] in boxes:
            return boxes.index(BOXES[image.marker])
        return None

    host.click, host.ocr, host.poll = dispatch, read_ocr, poll
    monkeypatch.setattr(guard, 'check_tap', check_tap)
    monkeypatch.setattr(choice, 'battle_choice_buttons', lambda img: (img.cancel, img.confirm))
    monkeypatch.setattr(choice, 'hif_choice_grid', grid)
    monkeypatch.setattr(choice, '_choice_selected_slot', marker)
    monkeypatch.setattr(choice, '_choice_selected_title_rows', lambda _, image: [NS(text=image.detail)])
    monkeypatch.setattr(card_move, 'bubble', lambda _: False)
    with exam._guard_exam_clicks(host, 'r1'):
        yield host


def run(host, *, selection=('b',), menu=MENU, choice_heading=None):
    kind = ActionKind.MOVE_CARD if menu.effect_type == 9 else ActionKind.CHOOSE_TARGET
    return choice.execute_native_choice(host, host.current, menu, kind, requested=selection,
                                        confirm=lambda frame: frame.confirm, choice_heading=choice_heading)


@pytest.mark.parametrize('changed', [
    dict(title='日付変更'), dict(title='手札へ移動'), dict(title='強化'), dict(ids=('11', '22')),
    dict(hidden=True), dict(count=1), dict(quota=2), dict(marker=0), dict(marker=1),
])
def test_guard_rejects_stale_cell_before_attaching_any_intent(guarded, changed):
    guarded.refreshes = [changed]
    with pytest.raises(TargetChanged, match='preview-move-choice'):
        run(guarded)
    assert guarded.guard_calls == [{}]
    assert guarded.pending_record == {'pending': {}} and not guarded.events and not guarded.snapshots
    assert run(guarded).job_id == 102


def test_unchanged_guard_does_not_recheck_or_write_ahead_of_the_guard(guarded):
    # Supply unchanged, calibrated pixel bands. A text-only stand-in cannot
    # prove equality of observations and must re-read its heading.
    class Image(np.ndarray):
        pass

    def with_pixels(frame):
        image = np.zeros((1280, 720, 3), dtype=np.uint8).view(Image)
        vars(image).update(vars(frame))
        return image

    poll = guarded.poll
    guarded.current = with_pixels(guarded.current)
    guarded.poll = lambda probe, phase: poll(lambda frame: probe(with_pixels(frame)), phase)
    # NativePort already resolved the heading of this exact image.
    receipt = run(guarded, choice_heading=guarded.current.title)
    assert receipt.job_id == 102 and guarded.heading_reads == 0
    assert guarded.guard_calls[0] == {}
    assert set(guarded.guard_calls[1]['choice_progress']['steps']) == {'preview-0'}
    assert len(guarded.snapshots) == 4


@pytest.mark.parametrize('effect, title', [
    (9, '手札へ移動'), (11, 'コピー'), (156, '強化'), (24, '成長'), (187, '強化'),
    (30, '変換するスキルカードを選択'), (9, '変化するスキルカードを選択'),
])
def test_first_observed_heading_cannot_be_overridden_by_matching_art(guarded, effect, title):
    guarded.current.title = title
    with pytest.raises(ValueError, match='heading_mismatch'):
        run(guarded, menu=replace(MENU, effect_type=effect))
    assert guarded.heading_reads == 1 and not guarded.events and not guarded.snapshots


@pytest.mark.parametrize('destination', [2, 4])
def test_generic_deck_heading_keeps_the_native_destination(guarded, destination):
    guarded.current.title = '山札へ移動'
    assert run(guarded, menu=replace(MENU, destination=destination)).slots == ((0, 'b'),)


@pytest.mark.parametrize('restart', [False, True])
@pytest.mark.parametrize('effect, title', [(9, '保留へ移動'), (11, '強化'), (156, '成長')])
def test_checked_preview_can_shrink_before_guard_or_restart(guarded, monkeypatch, effect, title, restart):
    from agent.live_decision.hif_choice_panel import hif_choice_grid

    guarded.current.title, guarded.current.quota = title, 2
    guarded.preview_only = True
    menu = replace(MENU, effect_type=effect, maximum=2)
    pixels = np.zeros((1280, 720, 3), dtype=np.uint8)
    x, y, w, h = BOXES[0]
    pixels[y+12:y+h-12, x+12:x+w-12] = 230
    for u in (x - 12, x + w + 4):
        for v in (y - 12, y + h + 4):
            pixels[v:v+8, x-12:x+w+12] = pixels[y-12:y+h+12, u:u+8] = (0, 140, 255)

    def grid(frame, **kw):
        return BOXES if frame.marker is None else hif_choice_grid(pixels, **kw)

    monkeypatch.setattr(choice, 'hif_choice_grid', grid)
    if restart:
        guarded.refreshes = [None, dict(ids=('11', '22'))]
        with pytest.raises(TargetChanged):
            run(guarded, menu=menu)
        assert [p for p, _ in guarded.events] == ['preview-move-choice']
        guarded.pending_record = {'pending': deepcopy(guarded.snapshots[-1])}
    guarded.refreshes = [{}] if restart else [None, {}]
    receipt = run(guarded, menu=menu)
    assert receipt.slots == ((0, 'b'),) and receipt.job_id == 103
    assert [p for p, _ in guarded.events] == [
        'preview-move-choice', 'select-move-choice', 'confirm-move-choice']


def test_growth_counter_does_not_toggle_an_already_checked_target(guarded):
    guarded.current.title = '成長'
    guarded.current.quota = 2
    receipt = run(guarded, menu=replace(MENU, effect_type=156, maximum=2), selection=('b', 'a'))
    assert receipt.slots == ((0, 'b'), (1, 'a')) and receipt.job_id == 103
    assert [event[0] for event in guarded.events] == ['preview-move-choice', 'preview-move-choice', 'confirm-move-choice']


@pytest.mark.parametrize('replacement', [
    dict(count=1), dict(marker=1), dict(ids=('11', '22')), dict(title='通信エラー'), dict(hidden=True),
])
def test_growth_retry_rebinds_before_dispatch_and_never_replays_a_checked_cell(guarded, monkeypatch, replacement):
    from itertools import count

    tick = count(0, 6)
    monkeypatch.setattr(choice, 'monotonic', lambda: next(tick))
    menu = replace(MENU, effect_type=156, maximum=2)
    frame = guarded.current
    frame.title, frame.quota = '成长', 2
    poll = guarded.poll

    def stalled(probe, label):
        # The first acknowledged tap did not change the page. The final
        # dispatch guard, however, is already seeing a later observation.
        frame.marker, frame.detail, frame.count = None, '', 0
        guarded.frame_id = 'unselected'
        return poll(probe, label)

    guarded.poll = stalled
    guarded.refreshes = [None, replacement]
    with pytest.raises(TargetChanged, match='preview-move-choice'):
        run(guarded, menu=menu)
    steps = guarded.pending_record['pending']['choice_progress']['steps']
    assert list(steps) == ['preview-0'] and steps['preview-0']['job'] == 101
    guarded.poll = poll
    frame.marker, frame.detail, frame.count = 0, 'B+', 1
    assert run(guarded, menu=menu).job_id == 102
    assert [e[0] for e in guarded.events] == ['preview-move-choice', 'confirm-move-choice']


def test_guarded_receipt_uses_the_authorized_replacement_frame(guarded):
    guarded.refreshes = [{}, {}]
    receipt = run(guarded)
    assert receipt.job_id == 102 and receipt.frame_id == 'fresh-2'
    steps = guarded.pending_record['pending']['choice_progress']['steps']
    assert steps['preview-0']['frame'] == 'fresh-1'
    assert steps['confirm']['frame'] == 'fresh-2'
    assert run(guarded) == receipt and len(guarded.guard_calls) == 2


def test_no_counter_single_still_requires_the_target_cell_on_a_replacement(guarded):
    guarded.current.quota = None
    guarded.refreshes = [{}, dict(marker=1)]
    menu = replace(MENU, minimum=1)
    with pytest.raises(TargetChanged, match='confirm-move-choice'):
        run(guarded, menu=menu)
    guarded.refreshes = [{}]
    assert run(guarded, menu=menu).job_id == 102
    assert [purpose for purpose, _ in guarded.events] == ['select-move-choice', 'confirm-move-choice']


def test_multi_select_preserves_both_checked_cells_when_confirmation_count_regresses(guarded):
    guarded.current.quota = 2
    guarded.refreshes = [{}, {}, dict(count=1)]
    menu = replace(MENU, minimum=2, maximum=2)
    with pytest.raises(TargetChanged, match='confirm-move-choice'):
        run(guarded, menu=menu, selection=('b', 'a'))
    assert list(guarded.pending_record['pending']['choice_progress']['steps']) == ['preview-0', 'preview-1']
    guarded.refreshes = [{}]
    receipt = run(guarded, menu=menu, selection=('b', 'a'))
    assert receipt.slots == ((0, 'b'), (1, 'a')) and receipt.job_id == 103


@pytest.mark.parametrize('changed', [
    dict(count=0), dict(marker=1), dict(ids=('11', '22')), dict(title='選択確認'), dict(confirm=CANCEL),
])
def test_rejected_confirmation_keeps_only_the_real_preview_and_can_resume(guarded, changed):
    guarded.refreshes = [None, changed]
    with pytest.raises(TargetChanged, match='confirm-move-choice'):
        run(guarded)
    steps = guarded.pending_record['pending']['choice_progress']['steps']
    assert list(steps) == ['preview-0'] and steps['preview-0']['job'] == 101
    assert len(guarded.snapshots) == 2 and len(guarded.events) == 1
    assert run(guarded).job_id == 102
    assert [purpose for purpose, _ in guarded.events] == ['preview-move-choice', 'confirm-move-choice']


@pytest.mark.parametrize('changed', [
    dict(ids=('11', '22')), dict(marker=1), dict(title='手札へ移動'), dict(title='コピー'),
])
def test_reentry_without_another_guard_refresh_rechecks_the_bound_cell_and_menu(guarded, changed):
    guarded.refreshes = [None, dict(count=0)]
    with pytest.raises(TargetChanged):
        run(guarded)
    guarded.pending_record = deepcopy(guarded.pending_record)
    original = vars(guarded.current).copy()
    vars(guarded.current).update(changed)
    with pytest.raises(ValueError, match='slot_changed'):
        run(guarded)
    assert len(guarded.events) == 1 and len(guarded.guard_calls) == 2
    assert list(guarded.pending_record['pending']['choice_progress']['steps']) == ['preview-0']
    vars(guarded.current).update(original)
    assert run(guarded).job_id == 102


@pytest.mark.parametrize('changed', [
    dict(ids=('11', '22')), dict(marker=1), dict(title='手札へ移動'), dict(title='コピー'),
])
def test_new_counted_confirmation_frame_cannot_change_target_without_guard_refresh(guarded, changed):
    poll = guarded.poll

    def current(probe, phase):
        if phase == 'move-choice-confirm':
            vars(guarded.current).update(changed)
        return poll(probe, phase)

    guarded.poll = current
    with pytest.raises(ValueError, match='slot_changed'):
        run(guarded)
    assert [event[0] for event in guarded.events] == ['preview-move-choice']
    assert len(guarded.guard_calls) == 1


@pytest.mark.parametrize('change', [
    dict(forms=(('wire-a', 0), ('wire-b', 0))),
    dict(instance_keys={'b': ('different customization',)}),
    dict(cards=(CardRef('a', '11'), CardRef('b', '22', stamina_cost_delta=1))),
    dict(source_zones=('Deck', 'Grave')),
])
def test_reentry_keeps_the_selected_rule_identity_even_when_local_art_id_is_unchanged(guarded, change):
    menu = replace(MENU, forms=(('wire-a', 0), ('wire-b', 1)), instance_keys={'b': ('existing growth',)})
    guarded.refreshes = [None, dict(count=0)]
    with pytest.raises(TargetChanged):
        run(guarded, menu=menu)
    with pytest.raises(ValueError, match='receipt_mismatch'):
        run(guarded, menu=replace(menu, **change))
    assert len(guarded.events) == 1
    # An unrelated candidate's growth does not change the chosen card.
    same = replace(menu, instance_keys={**menu.instance_keys, 'a': ('unrelated growth',)})
    assert run(guarded, menu=same).job_id == 102


def test_bound_limit_with_empty_button_read_uses_the_hiro_point_once(guarded):
    pending = guarded.pending_record['pending']
    pending['move_limit'] = {'move_job': 61}
    guarded.current.confirm = None
    guarded.refreshes = [{}]
    assert choice.confirm_move_limit(guarded, guarded.current, pending)
    assert pending['move_limit'] == dict(move_job=61, job=101, owner='run', frame='fresh-1')
    guarded.current.confirm = OK
    assert choice.confirm_move_limit(guarded, guarded.current, pending)
    assert guarded.events == [('confirm-move-limit', (523, 1159))]


@pytest.mark.parametrize('replaced', [dict(limit='ドリンク使用確認'), dict(footer_text='購入決定'), dict(confirm=CANCEL)])
def test_limit_fallback_loses_its_authority_if_replaced_before_dispatch(guarded, replaced):
    pending = guarded.pending_record['pending']
    pending['move_limit'] = {'move_job': 61}
    guarded.current.confirm = None
    guarded.refreshes = [replaced]
    with pytest.raises(TargetChanged, match='confirm-move-limit'):
        choice.confirm_move_limit(guarded, guarded.current, pending)
    assert pending['move_limit'] == {'move_job': 61}
    assert not guarded.events and not guarded.snapshots
    guarded.current.confirm = OK
    assert choice.confirm_move_limit(guarded, guarded.current, pending)
    assert guarded.events == [('confirm-move-limit', choice._center(OK))]


@pytest.mark.parametrize('text, expected', [
    ('く決定', True), ('✓レ决定', True), ('購入決定', False), ('未決定', False), ('決定する', False)])
def test_native_move_limit_uses_the_same_label_after_refresh(guarded, text, expected):
    import re

    pending = guarded.pending_record['pending']
    pending['move_limit'] = {'move_job': 61}
    guarded.current.limit = 'スキルカード選択確認'
    guarded.current.footer_text = text
    guarded.choice_text = lambda image, node, pattern, roi: OK if re.fullmatch(pattern, text) else None
    guarded.refreshes = [{}]
    assert choice.confirm_move_limit(guarded, guarded.current, pending)
    assert choice.confirm_move_limit(guarded, guarded.current, pending)
    assert len(guarded.events) == expected
    assert pending['move_limit']['move_job'] == 61
    if expected:
        assert pending['move_limit']['job'] == 101 and pending['move_limit']['frame'] == 'fresh-1'


def test_already_checked_preview_cannot_be_toggled_on_a_replacement_frame(guarded):
    guarded.preview_only = True
    guarded.refreshes = [None, dict(count=1)]
    with pytest.raises(TargetChanged, match='select-move-choice'):
        run(guarded)
    assert len(guarded.events) == 1
    guarded.current.count = 1
    assert run(guarded).job_id == 102 and guarded.events[-1][0] == 'confirm-move-choice'


def test_cancel_must_still_cover_the_original_point(guarded):
    guarded.refreshes = [dict(cancel=OK)]
    with pytest.raises(TargetChanged, match='cancel-move-choice'):
        run(guarded, selection=())
    assert not guarded.snapshots
    guarded.refreshes = [{}]
    assert run(guarded, selection=()).job_id == 101


@pytest.mark.parametrize('changed', [dict(limit='使用確認'), dict(confirm=CANCEL)])
def test_limit_rechecks_the_dialog_and_button_without_consuming_the_move(guarded, changed):
    pending = guarded.pending_record['pending']
    pending['move_limit'] = {'move_job': 61}
    guarded.refreshes = [changed]
    with pytest.raises(TargetChanged, match='confirm-move-limit'):
        choice.confirm_move_limit(guarded, guarded.current, pending)
    assert pending['move_limit'] == {'move_job': 61} and not guarded.snapshots
    guarded.refreshes = [{}]
    assert choice.confirm_move_limit(guarded, guarded.current, pending)
    assert pending['move_limit']['job'] == 101 and pending['move_limit']['frame'] == 'fresh-2'


@pytest.mark.parametrize('ids, accepted', [(('22', None), True), ((None, '11'), False),
                                           (('22', '22'), False), (('22', '33'), False)])
def test_bound_copy_refresh_can_lose_only_an_unrelated_read(guarded, ids, accepted):
    menu = replace(MENU, effect='copy', effect_type=30)
    guarded.current.title = 'コピー'
    guarded.refreshes = [dict(ids=ids), {}]
    if accepted:
        assert run(guarded, menu=menu).job_id == 102
        assert [p for p, _ in guarded.events] == ['preview-recorded-copy', 'confirm-recorded-copy']
    else:
        with pytest.raises(TargetChanged, match='preview-recorded-copy'):
            run(guarded, menu=menu)
        assert not guarded.events


def test_copy_guard_rejects_swapped_grid_and_wrong_confirmed_face(guarded):
    menu = replace(MENU, effect='copy', effect_type=30)
    guarded.current.title = 'コピー'
    guarded.refreshes = [dict(ids=('11', '22'))]
    with pytest.raises(TargetChanged, match='preview-recorded-copy'):
        run(guarded, menu=menu)
    assert not guarded.events and guarded.pending_record['pending'] == {}
    guarded.refreshes = [{}, dict(detail='A')]
    with pytest.raises(TargetChanged, match='confirm-recorded-copy'):
        run(guarded, menu=menu)
    assert set(guarded.pending_record['pending']['choice_progress']['steps']) == {'preview'}
    guarded.refreshes = [{}]
    assert run(guarded, menu=menu).job_id == 102
    assert [purpose for purpose, _ in guarded.events] == ['preview-recorded-copy', 'confirm-recorded-copy']
