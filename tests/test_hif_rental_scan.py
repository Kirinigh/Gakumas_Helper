"""Inert replay of the H.I.F. rental-list boundary. No games, accounts or SDK inputs."""
import json
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from agent.route import hif_preselect
from agent.route import hif_rental_scan as scan

TARGET = 's_card-3-0011'
OTHER = 's_card-3-0033'
DECIDE = (487, 1162)


class Blocked(RuntimeError):
    pass


def offer(sid=TARGET, *, y=608, level=60, breaks=4, selected=False, covered=False):
    return dict(player='PRIVATE-OCR', comment='PRIVATE-COMMENT', selected=selected, covered=covered,
                center=[360, y + 30], card=dict(support_card_id=sid, level=level, breaks=breaks, name='PRIVATE-LABEL',
                                              rect=[44, y, 211, 118], attr='Da', attr_icon='Da',
                                              type='SupportCardType_Dance', rarity='SSR', score=.92, margin=.13))


def request(level=55):
    return NS(support_id=TARGET, name='合成支援', min_level=level,
              accepts=lambda c: (c.get('support_card_id') == TARGET and type(c.get('level')) is int
                                 and level <= c['level'] <= 60 and c['margin'] >= .05 and c['score'] >= .70
                                 and c['attr_icon'] == c['attr']))


class Game:
    def __init__(self, monkeypatch):
        self.pages = [[offer()]]
        self.position = 0
        self.now = 10.
        self.screen = NS(frame=None, shot=self.shot)
        self.raw_device = NS(tap=self.record, sequence=0)
        self.device = NS(tap=self.tap, swipe=self.swipe)
        self.fault = self.change = self.after = None
        self.marked = self.decided = self.stopped = False
        self.actions, self.events = [], []
        self.skip = 0
        self.delay = 0
        self.time_per_shot = .1
        self.check_count = 0
        self.buttons = 1
        self.enabled = True
        self.marker = 'both'
        self.button = DECIDE
        screens = NS(read_rental_list=self.read)
        ui = NS(tpl=self.template, primary_button_enabled=lambda *args: self.enabled)
        modules = {'runtime.loop': NS(ResumeBlocked=Blocked), 'vision.support_screens': screens,
                   'vision.ui_templates': ui}
        monkeypatch.setattr(scan, 'hiro_module', modules.__getitem__)
        monkeypatch.setattr(hif_preselect, 'hiro_module', modules.__getitem__)

    @property
    def rows(self):
        return self.pages[self.position]

    @property
    def taps(self):
        return [point for op, point in self.actions if op == 'tap']

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def checkpoint(self):
        self.check_count += 1
        if self.stopped:
            raise Blocked('PRIVATE-CANCEL')

    def shot(self):
        if self.fault == 'stale' and self.screen.frame is not None:
            return self.screen.frame
        if self.fault == 'timeout':
            self.now += 151
        self.raw_device.sequence += 1
        self.now += self.time_per_shot
        img = np.full((1280, 720, 3), 150, np.uint8)
        boxes = [('キャンセル', .94, (140, 1135, 285, 1178)),
                 ('決定', .98, (463, 1144, 531, 1179)),
                 ('プラン適正', .95, (575, 1004, 660, 1021))]
        for row in self.rows:
            y = row['center'][1] - 30
            boxes.append(('PLv50', .9, (295, y + 3, 357, y + 23)))
            art = (row.get('card') or {}).get('support_card_id')
            pattern = np.indices((64, 211)).sum(axis=0) % 97 + 40
            if art != TARGET or self.fault == 'art':
                pattern = 255 - pattern
            img[y:y+64, 44:255] = pattern[:, :, None]
            if row['selected']:
                if self.marker in ('left', 'both'):
                    img[y-45:y-38, 15:50] = (0, 145, 255)
                if self.marker in ('right', 'both'):
                    img[y-45:y-38, 670:705] = (0, 145, 255)
        if self.skip > 0:
            boxes = []
            self.skip -= 1
        elif self.fault == 'no_decide':
            boxes[1] = ('決定済み', .97, (449, 227, 570, 256))
        elif self.fault == 'duplicate_label':
            boxes.append(boxes[1])
        elif self.fault == 'no_toolbar':
            boxes = [boxes[1], *boxes[3:]]
        elif self.fault == 'no_plv':
            boxes = boxes[:3]
        elif self.fault == 'smudged':
            boxes[1] = ('決定', .31, boxes[1][-1])
        elif self.fault == 'shape':
            img = img[:100]
        if self.marked and self.delay:
            self.delay -= 1
            boxes = []
        if self.fault == 'ocr_error':
            raise ValueError('PRIVATE-OCR')
        self.screen.frame = NS(img=img, boxes=boxes, t=self.clock(), has_dialog=self.fault == 'dialog')
        return self.screen.frame

    def read(self, image, boxes):
        assert all('PRIVATE' not in text for text, _ in boxes)
        if self.fault == 'malformed':
            return {'rows': [dict(covered=False, selected=True, card={'breaks': 0})]}
        return dict(rows=self.rows, controls=dict(decide=(123, 456), refresh=(400, 1071)),
                    pager=dict(page=1, pages=2, next=(485, 533)))

    def template(self, name):
        assert name == 'Produce.Step2.Rent.ConfirmButton'

        def matches(image, region):
            assert region == scan._BUTTON_REGION
            x, y = self.button
            return [NS(rect=NS(x1=x-92, x2=x+93, y1=y-28, y2=y+28, center=self.button))] * self.buttons

        return NS(find_all=matches)

    def swipe(self, x, y, end_x, end_y, *, duration):
        assert x == end_x == 360 and min(y, end_y) >= 555 and max(y, end_y) < 990
        assert not self.marked and not self.decided
        self.actions.append(('swipe', (x, y, end_x, end_y)))
        self.position = max(0, min(len(self.pages) - 1, self.position + (1 if end_y < y else -1)))
        if self.fault == 'cancel_after_swipe':
            self.stopped = True

    def tap(self, x, y):
        # A real GuardedDevice can renew its frame between matching and dispatch.
        when = 'confirm' if y > 1080 else 'choose'
        if self.change and self.change[0] == when:
            fault = self.change[1]
            row = self.rows[0]
            if fault == 'id':
                row['card']['support_card_id'] = OTHER
            elif fault == 'level':
                row['card']['level'] = 56
            elif fault == 'move':
                row['center'][1] += 21
                row['card']['rect'][1] += 21
            elif fault == 'unmark':
                row['selected'] = False
            elif fault == 'disabled':
                self.enabled = False
            elif fault == 'button_shift':
                self.button = (495, 1162)
            elif fault == 'already':
                row['selected'] = True
            else:
                self.fault = fault
            self.shot()
        self.raw_device.tap(x, y)

    def record(self, x, y):
        assert not self.decided
        self.actions.append(('tap', (x, y)))
        if (x, y) == DECIDE:
            self.decided = True
            if self.after == 'lost_decision':
                raise RuntimeError('PRIVATE-SDK')
            return
        assert not self.marked
        self.marked = True
        for row in self.rows:
            row['selected'] = row['center'] == [x, y]
        if self.after == 'lost_row':
            raise RuntimeError('PRIVATE-SDK')
        if self.after == 'adjacent':
            self.rows[0]['selected'] = False
            self.rows[1]['selected'] = True
        elif self.after == 'multiple':
            self.rows[1]['selected'] = True
        elif self.after == 'offscreen':
            self.rows[0]['covered'] = True
        elif self.after == 'none':
            self.rows[0]['selected'] = False
        elif self.after == 'dialog':
            self.fault = 'dialog'
        elif self.after == 'bad_identity':
            self.rows[0]['card']['support_card_id'] = OTHER

    def run(self, req=None):
        return scan.pick_exact(self, req or request(), log=self.events.append)


@pytest.fixture
def game(monkeypatch):
    return Game(monkeypatch)


def test_success_stable_single_taps_no_personal_data(game):
    game.skip = 2
    game.delay = 2
    result = game.run()
    assert game.taps == [(360, 638), DECIDE] and game.decided
    assert result['support_card_id'] == TARGET and result['level'] == 60
    assert 'PRIVATE' not in json.dumps([result, game.events])
    assert [e['state'] for e in game.events if e['event'] == 'hif_rental'] == ['searching', 'selecting']
    assert all(e['event'] in ('hif_rental', 'hif_rental_view') for e in game.events)


def test_already_selected_does_not_toggle(game):
    game.pages = [[offer(selected=True)]]
    assert game.run()['level'] == 60
    assert game.taps == [DECIDE]


@pytest.mark.parametrize('level,breaks', [(59, 4), (60, 2), (60, None)])
def test_same_screen_uses_highest_level_then_breaks(game, level, breaks):
    game.pages = [[offer(level=level, breaks=breaks), offer(y=785)]]
    assert game.run()['breaks'] == 4
    assert game.taps == [(360, 815), DECIDE]


@pytest.mark.parametrize('y', [555, 872])
def test_tiles_fully_visible_at_boundaries(game, y):
    game.pages = [[offer(y=y)]]
    game.run()
    assert game.taps == [(360, y + 30), DECIDE]


def test_do_not_prefer_a_different_card_by_same_owner_or_level(game):
    game.pages = [[offer(OTHER, selected=True), offer(y=785, level=55)]]
    assert game.run()['support_card_id'] == TARGET
    assert game.taps == [(360, 815), DECIDE]


@pytest.mark.parametrize('start', [0, 1, 2])
def test_scans_both_directions_without_detail_paging_or_fallback(game, start):
    game.position = start
    game.pages = [[offer(OTHER)], [offer(y=779, level=58)], [offer(OTHER, y=710)]]
    assert game.run()['level'] == 58
    assert game.taps == [(360, 809), DECIDE]
    assert sum(op == 'swipe' for op, _ in game.actions) <= 4


@pytest.mark.parametrize('bad', ['wrong', 'partial_top', 'partial_bottom', 'margin', 'score', 'covered',
                                  'unknown', 'icon', 'low_level', 'missing_level', 'missing_card'])
def test_ineligible_offers_cannot_fall_back_to_a_different_card(game, bad):
    row = offer()
    if bad == 'wrong':
        row['card']['support_card_id'] = OTHER
    elif bad in ('partial_top', 'partial_bottom'):
        row = offer(y=554 if bad == 'partial_top' else 873)
    elif bad == 'covered':
        row['covered'] = True
    elif bad == 'missing_card':
        row['card'] = None
    else:
        row['card'].update({'margin': dict(margin=0), 'score': dict(score=.52),
                            'unknown': dict(support_card_id=None), 'icon': dict(attr_icon='Vo'),
                            'low_level': dict(level=54), 'missing_level': dict(level=None)}[bad])
    game.pages = [[row, offer(OTHER, y=785)]]
    with pytest.raises(Blocked, match='游戏内手选'):
        game.run()
    assert not game.taps and len(game.actions) == 4


@pytest.mark.parametrize('fault', ['timeout', 'shape', 'stale', 'dialog', 'ocr_error', 'malformed',
                                   'no_decide', 'duplicate_label', 'no_toolbar', 'no_plv', 'smudged'])
def test_untrusted_page_never_dispatches_and_hides_sensitive_errors(game, fault):
    game.fault = fault
    with pytest.raises(Blocked, match='^HIF 借卡：') as blocked:
        game.run()
    assert 'PRIVATE' not in str(blocked.value)
    assert not game.actions


@pytest.mark.parametrize('count', [0, 2])
def test_button_template_must_be_unique(game, count):
    game.buttons = count
    with pytest.raises(Blocked):
        game.run()
    assert not game.actions


def test_duplicate_row_anchors_block_before_click(game):
    game.pages = [[offer(), offer(y=618)]]
    with pytest.raises(Blocked):
        game.run()
    assert not game.actions


@pytest.mark.parametrize('fault', ['id', 'level', 'move', 'art', 'already', 'dialog', 'no_decide', 'timeout'])
def test_guard_refresh_never_taps_a_changed_row(game, fault):
    game.change = ('choose', fault)
    with pytest.raises(Blocked):
        game.run()
    assert not game.actions


@pytest.mark.parametrize('fault', ['id', 'level', 'move', 'art', 'unmark', 'disabled', 'dialog', 'button_shift', 'no_plv', 'timeout'])
def test_guard_refresh_cannot_confirm_the_wrong_card_or_new_button(game, fault):
    game.change = ('confirm', fault)
    with pytest.raises(Blocked):
        game.run()
    assert game.taps == [(360, 638)] and not game.decided


@pytest.mark.parametrize('marker', ['left', 'right', 'missing'])
def test_one_sided_or_missing_highlight_cannot_confirm(game, marker):
    game.marker = marker
    with pytest.raises(Blocked, match='未确认唯一高亮'):
        game.run()
    assert game.taps == [(360, 638)]


@pytest.mark.parametrize('failure', ['adjacent', 'multiple', 'none', 'offscreen', 'bad_identity', 'dialog', 'lost_row', 'lost_decision'])
def test_unconfirmed_results_never_issue_retries(game, failure):
    game.after = failure
    game.pages = [[offer(), offer(OTHER, y=785)]]
    with pytest.raises(Blocked, match='^HIF 借卡：') as blocked:
        game.run()
    assert 'PRIVATE' not in str(blocked.value)
    assert game.taps == ([(360, 638), DECIDE] if failure == 'lost_decision' else [(360, 638)])


def test_cancel_during_scan_does_not_select_a_later_visible_candidate(game):
    game.fault = 'cancel_after_swipe'
    game.pages = [[offer(OTHER)], [offer()]]
    with pytest.raises(Blocked):
        game.run()
    assert len(game.actions) == 1 and not game.taps


def test_specific_confirmation_requires_two_fresh_enabled_observations(game):
    game.enabled = False
    with pytest.raises(Blocked):
        game.run()
    assert game.taps == [(360, 638)] and game.clock() < 20.


def test_same_view_scan_limits_and_absolute_deadline(game, monkeypatch):
    monkeypatch.setattr(scan, '_TOTAL_SECONDS', 1.)
    game.pages = [[offer(OTHER)], [offer()]]
    with pytest.raises(Blocked):
        game.run()
    assert len(game.actions) == 1 and game.taps == []


@pytest.mark.parametrize('label', ['PLv.88', 'ＰＬｖ８８', 'P.Lv 88'])
def test_player_level_variants_only_preserve_anchors(game, label):
    frame = game.shot()
    frame.boxes[-1] = (label, .95, frame.boxes[-1][2])
    boxes, _ = scan._controls(frame)
    assert boxes[-1][0] == 'PLv88'


def test_swipe_blocked_when_capture_changes_during_checkpoint(game):
    game.pages = [[offer(OTHER)]]
    original = game.checkpoint

    def cancel():
        original()
        if game.check_count == 2:
            game.raw_device.sequence += 1

    game.checkpoint = cancel
    with pytest.raises(Blocked, match='滑动前'):
        game.run()
    assert not game.actions


def animate(game, frames):
    """Each dictionary entry describes a new observation before the guard may dispatch."""
    original = game.shot

    def shot():
        action = frames.get(game.raw_device.sequence + 1)
        if callable(action):
            action()
        elif action is not None:
            game.pages[game.position] = action
        return original()

    game.screen.shot = game.shot = shot


def evidence(game):
    return [e['evidence'] for e in game.events if e['event'] == 'hif_rental_view']


def test_relocate_after_inertia_without_a_stale_coordinate(game):
    animate(game, {2: [offer(y=682)], 3: [offer(y=708)], 4: [offer(y=709)]})
    assert game.run()['support_card_id'] == TARGET
    assert game.taps == [(360, 739), DECIDE]
    assert 'moving' in evidence(game)
    assert [e['frame'] for e in game.events if e.get('evidence') == 'dispatched'] == [4, 6]


def test_plv_anchor_is_independent_of_art_matcher_rectangle_jitter(game):
    a, b = offer(), offer()
    a['card']['rect'] = [36, 600, 211, 118]
    b['card']['rect'] = [52, 616, 211, 118]
    animate(game, {1: [a], 2: [b]})
    game.run()
    assert game.taps == [(360, 638), DECIDE] and game.raw_device.sequence == 4


def test_every_matcher_offset_uses_the_same_anchored_reference(game):
    frame = game.shot()
    rows = [offer() for _ in range(81)]
    shifts = [(dx, dy) for dx in range(-8, 9, 2) for dy in range(-8, 9, 2)]
    for row, (dx, dy) in zip(rows, shifts, strict=True):
        row['card']['rect'] = [44+dx, 608+dy, 211, 118]
    reference = scan._art(frame, rows[0])
    for row in rows:
        assert scan._visible(row) and np.array_equal(scan._art(frame, row), reference)
        assert scan._difference(frame, row, rows[0], reference) is None


def test_constant_template_with_dynamic_border_is_not_identity_evidence(game):
    frame = game.shot()
    row = offer()
    art = np.full((18, 64), 90, np.uint8)
    art[:2, :] = 255
    assert art.std() > 5
    assert scan._difference(frame, row, row, art) == 'art_changed'


def test_no_permission_to_retry_if_the_sdk_loses_its_receipt(game):
    game.after = 'lost_decision'
    with pytest.raises(Blocked, match='不重试'):
        game.run()
    assert game.taps == [(360, 638), DECIDE]
    assert [(v['phase'], v['evidence']) for v in game.events if v['event'] == 'hif_rental_view'][-2:] == [
        ('confirm_guard', 'authorized'), ('stopped', 'observation_or_dispatch_failed')]


@pytest.mark.parametrize('temporary', [
    [offer(OTHER)], [offer(covered=True)], [offer(level=None)], [offer(level=49)],
    [offer(breaks=None)], [offer(breaks=3)], [offer(), offer(y=625)],
])
def test_transient_absence_or_conflict_requires_the_new_visible_offer_twice(game, temporary):
    animate(game, {2: temporary, 3: [offer(y=736)], 4: [offer(y=737)]})
    result = game.run()
    assert game.taps == [(360, 767), DECIDE] and len(game.actions) == 2
    assert result['level'] == 60 and result['breaks'] == 4


def test_low_level_at_first_read_is_not_a_confirmed_candidate(game):
    animate(game, {1: [offer(level=None)], 2: [offer(level=None)], 3: [offer(y=711)]})
    assert game.run()['level'] == 60
    assert game.taps == [(360, 741), DECIDE] and len(game.actions) == 2


def test_initial_and_intermediate_toolbar_transition_requires_two_new_observations(game):
    animate(game, {
        2: lambda: setattr(game, 'buttons', 0), 4: lambda: setattr(game, 'buttons', 1),
        7: lambda: setattr(game, 'fault', 'no_toolbar'), 8: lambda: setattr(game, 'fault', None),
    })
    game.run()
    assert game.taps == [(360, 638), DECIDE]
    assert [e['frame'] for e in game.events if e.get('evidence') == 'dispatched'] == [5, 9]


def test_back_to_front_reordering_with_equal_instances_does_not_use_player_name(game):
    first, second = offer(), offer(y=795)
    first['player'], second['player'] = 'PRIVATE-SAME-A', 'PRIVATE-SAME-B'
    animate(game, {1: [first, second], 2: [second, first]})
    game.run()
    assert game.taps == [(360, 638), DECIDE]
    assert 'PRIVATE' not in json.dumps(game.events)


def test_new_best_identical_card_on_reordered_screen_requires_own_stable_reads(game):
    animate(game, {1: [offer(level=55), offer(OTHER, y=790)],
                   2: [offer(level=55), offer(y=790)]})
    assert game.run()['level'] == 60
    assert game.taps == [(360, 820), DECIDE]
    assert [e['frame'] for e in game.events if e.get('evidence') == 'dispatched'] == [3, 5]


def test_reordering_after_selection_waits_for_fresh_matching_highlight(game):
    animate(game, {3: [offer(OTHER, selected=True), offer(y=791)],
                   4: [offer(OTHER), offer(y=735, selected=True)],
                   5: [offer(OTHER), offer(y=780, selected=True)],
                   6: [offer(OTHER), offer(y=777, selected=True)]})
    game.run()
    assert game.taps == [(360, 638), DECIDE]
    assert 'different_card' in evidence(game)
    assert [e['frame'] for e in game.events if e.get('evidence') == 'dispatched'] == [2, 6]


@pytest.mark.parametrize('loss', [dict(level=None), dict(breaks=None), dict(covered=True)])
def test_lost_metadata_after_tap_does_not_retry_or_skip_the_highlight(game, loss):
    animate(game, {4: [offer(selected=True, **loss)], 5: [offer(selected=True)]})
    game.run()
    assert game.taps == [(360, 638), DECIDE] and game.raw_device.sequence == 6


@pytest.mark.parametrize('conflict', [dict(sid=OTHER), dict(level=55), dict(breaks=3)])
def test_known_postselection_conflict_never_confirms_a_different_instance(game, conflict):
    animate(game, {3: [offer(selected=True, **conflict)]})
    with pytest.raises(Blocked):
        game.run()
    assert game.taps == [(360, 638)] and not game.decided
    assert evidence(game)[-1] == 'unconfirmed_selection'


@pytest.mark.parametrize('phase,guard_frame', [('choose', 3), ('confirm', 5)])
def test_one_guard_refresh_can_reacquire_motion_but_not_repeat_an_input(game, phase, guard_frame):
    game.change = (phase, 'move')
    animate(game, {guard_frame: lambda: setattr(game, 'change', None)})
    game.run()
    expected = (360, 659) if phase == 'choose' else (360, 638)
    assert game.taps == [expected, DECIDE]
    assert 'moving' in evidence(game)


def test_persistent_inertia_can_neither_escape_deadline_nor_force_a_click(game):
    animate(game, {n: [offer(y=(700 if n % 2 else 790))] for n in range(1, 100)})
    with pytest.raises(Blocked):
        game.run()
    assert not game.actions and game.clock() <= 25
    assert evidence(game)[-1] in ('unstable_candidate', 'timeout')


def test_genuine_vanish_resumes_search_only_after_bounded_observation(game):
    game.pages = [[offer(OTHER)], [offer()]]
    game.position = 1
    animate(game, {2: [offer(OTHER)], 7: [offer(y=765)]})
    game.run()
    assert game.taps == [(360, 795), DECIDE]
    assert [op for op, _ in game.actions] == ['swipe', 'tap', 'tap']
    assert game.raw_device.sequence == 10


def test_diagnostic_fields_are_bounded_even_on_ocr_failure(game):
    game.fault = 'ocr_error'
    with pytest.raises(Blocked):
        game.run()
    assert game.events[-1] == dict(event='hif_rental_view', phase='stopped',
                                  evidence='observation_or_dispatch_failed', frame=1, swipes=0)
    assert 'PRIVATE' not in json.dumps(game.events)


def test_example_0064_vi_full_level_recovers_only_using_the_current_visible_anchor(game, monkeypatch):
    from agent.route import hif_rental

    sid = 's_card-3-0064'
    name = 'いつも頑張ってるね。'
    request = hif_rental.RentalRequest('fixed', sid, 60, {sid: hif_rental.Card(name, 'Vi', (40, 45, 50, 55, 60))})
    calls = []

    def wanted(y, *, level=60, identified=True, visible=True):
        row = offer(sid, y=y, level=level, covered=not visible)
        row['card'].update(attr='Vi', attr_icon='Vi', type='SupportCardType_Visual', name=name)
        if not identified:
            row['card'].update(support_card_id=None, score=.35, margin=.01, name=None, breaks=None)
        return row

    def refine(image, tile, x, y, cards):
        assert x == 44 and cards is request.cards and image is game.screen.frame.img
        calls.append((x, y))
        expected = wanted(y)['card']
        return dict(expected, rect=[38, y-2, 205, 115], art_recovered=True)

    monkeypatch.setattr(hif_rental, 'refine_tile', refine, raising=False)
    animate(game, {
        1: [wanted(565, visible=False, level=None), wanted(775, level=None, identified=False)],
        2: [offer(OTHER), wanted(754, level=None)],
        3: [wanted(565, level=50), wanted(755)],
    })
    result = game.run(request)
    assert request.accepts(result) and result['breaks'] == 4
    assert calls == [(44, 775), (44, 754)]
    assert game.taps == [(360, 785), DECIDE]


def test_bundled_hiro_reader_detects_independent_marks_and_shifted_button(monkeypatch):
    """Real Hiro parser, templates, frame clock and guard. Only the OCR and rental art are synthetic."""
    from agent.live_decision.hiro_runtime import hiro_module, hiro_runtime_root, hiro_ui_templates

    if not (hiro_runtime_root() / 'assets/pack/ui/templates.json').is_file():
        pytest.skip('requires optional fixed Hiro templates')
    from agent.route.hif_rental import Card, RentalRequest

    screens = hiro_module('vision.support_screens')
    frames = hiro_module('runtime.frame')
    guard = hiro_module('runtime.guard')
    ocr = hiro_module('vision.ocr')
    request = RentalRequest('fixed', TARGET, 50, {TARGET: Card('合成支援', 'Da', (40, 45, 50, 55, 60))})
    taps = []

    def read_tile(img, x, y):
        assert x == 44 and y == 608
        card = offer()['card']
        card['name'] = request.name
        return card

    def get_text(img, *args, **kwargs):
        lines = (('キャンセル', (145, 1140, 286, 1175)), ('決定', (467, 1140, 526, 1175)),
                 ('プラン適正', (578, 1001, 677, 1027)), ('PLv88', (260, 610, 317, 632)))
        return [ocr.Text(text, ocr.Box(*rect), .97) for text, rect in lines]

    monkeypatch.setattr(screens, 'read_tile', read_tile)
    monkeypatch.setattr(frames, 'screen_texts', get_text)
    monkeypatch.setattr(guard, 'screen_texts', get_text)
    monkeypatch.setattr(guard, 'FRESH_S', -1.)  # force every guarded tap through the fresh-frame checks

    class Replay:
        name = 'inert'
        now = 0.
        sequence = 0

        def __init__(self):
            self.raw_device = self
            self.screen = frames.Screen(self, self.clock)
            self.device = guard.GuardedDevice(self, self.screen)

        def clock(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds

        def checkpoint(self):
            assert self.sequence < 12

        def screenshot(self):
            self.now += .01
            self.sequence += 1
            return selected.copy() if taps else waiting.copy()

        def tap(self, x, y):
            taps.append((x, y))

        def swipe(self, *args, **kwargs):
            pytest.fail('must not scroll past an exact card')

    with hiro_ui_templates() as ui:
        tpl = ui.tpl('Produce.Step2.Rent.ConfirmButton')
        tile = cv2.imdecode(np.fromfile(ui.PACK / tpl.file, np.uint8), cv2.IMREAD_COLOR)
        x, y, w, h = tpl.slice_rect
        x, y = x+10, y-5  # Match the newer location without lowering the template threshold.
        waiting = np.full((1280, 720, 3), 148, np.uint8)
        waiting[y:y+h, x:x+w] = (tile*.72).astype(np.uint8)
        waiting[608:672, 44:255] = (np.indices((64, 211)).sum(axis=0) % 97 + 40)[:, :, None]
        selected = waiting.copy()
        selected[y:y+h, x:x+w] = tile
        for start in (15, 670):
            selected[563:570, start:start+35] = (0, 145, 255)
        assert not scan._read(frames.Frame(waiting, .1)).enabled
        assert scan._read(frames.Frame(selected, .2)).enabled
        replay = Replay()
        result = scan.pick_exact(replay, request)
        assert taps == [(360, 638), (497, 1157)] and replay.sequence == 6
        assert result['name'] == request.name and request.accepts(result)
