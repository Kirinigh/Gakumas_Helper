"""Synthetic saved-set inspection. No account, OCR service or real client."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from produce_action_stub import stub_services

from agent.route import hif_preselect
from agent.route import chinai77_formation as formation
from agent.route import hif_preselect_memory as reader
from agent.production.vision import memory_icons, support_screens
from agent.production.produce import prep_steps
from agent.production.runtime import opening

SLOTS = ((152, 770), (478, 770), (152, 901), (478, 901))
ICONS = ((261, 744, 348, 831), (587, 744, 674, 831), (261, 875, 348, 962), (587, 875, 674, 962))
CANCEL, PREV, NEXT = (220, 1160), (230, 530), (485, 530)
ADVANCE = (355, 1130)


def _card(key):
    return dict(card_id=key, upgrade=1)


def _cached(i):
    return dict(card=_card(f'card{i}'), timing='mid' if i % 2 else 'start', stats={}, customized=False,
                abilities=[dict(text='effect')])


def _thumb(img, cell):
    x, y, w, h = cell['rect']
    area = img[y + 8:y + h - 8, x + 8:x + w - 8]
    return cv2.resize(cv2.cvtColor(area, cv2.COLOR_BGR2GRAY), (48, 24)).astype(np.float32)


class Game:
    """Only the three permitted button types exist. Every tap is recorded."""

    def __init__(self, occupied=(0, 1, 2, 3)):
        self.taps, self.advanced, self.confirmed = [], [], []
        self.device, self.screen, self.raw_device = NS(tap=self.guarded_tap), self, self
        self.sequence, self.frame = 0, None
        self.refresh_on = None
        self.page = 0
        self.number = 14
        self.slot = None
        self.fault = ''
        self.seen = [dict(slot=i, card=f'card{i}', known=True) if i in occupied else dict(slot=i, empty=True)
                     for i in range(4)]
        self.image = np.zeros((1280, 720, 3), np.uint8)
        self.tiles = np.random.default_rng(5).integers(0, 255, size=(4, 118, 210, 3), dtype=np.uint8)
        for tile, (x, y, _, _) in zip(self.tiles, ICONS):
            self.image[y - 16:y + 102, x - 216:x - 6] = tile

    def sleep(self, _):
        pass

    def checkpoint(self):
        pass

    def clock(self):
        return float(self.sequence)

    def guarded_tap(self, x, y):
        if (x, y) == self.refresh_on:
            self.shot()
            self.frame.has_dialog = True
        self.raw_device.tap(x, y)

    def tap(self, x, y):
        pos = (x, y)
        if pos == ADVANCE:
            self.advanced.append(3)
            return
        self.taps.append(pos)
        if not self.page:
            self.slot = SLOTS.index(pos)
            assert not self.seen[self.slot].get('empty')
            if self.fault != 'lost':
                self.page = 1 + self.slot % 2
        elif pos == CANCEL:
            self.page = 0
            if self.fault == 'switched':
                self.number = 13
        else:
            assert pos == (PREV if self.page == 2 else NEXT)
            if self.fault != 'stuck':
                self.page = 3 - self.page

    def shot(self):
        self.sequence += 1
        self.frame = self._capture()
        self.frame.t = self.clock()
        return self.frame

    def _capture(self):
        if self.page == 0:
            return NS(img=self.image, boxes=[(f'{self.number}/20', 1, (67, 654, 137, 684))], has_dialog=False, step=3)
        image = np.zeros_like(self.image)
        image[586:704, 35:245] = self.tiles[self.slot if self.fault != 'wrong-art' else 3]
        boxes = [(str(self.page) + '/2', 1, (340, 510, 380, 540)),
                 ('決定', .99, (489, 1140, 555, 1180)), ('編成詳細', .99, (77, 1002, 175, 1042))]
        if self.fault != 'cancel':
            boxes.append(('キャンセル', 1, (150, 1140, 290, 1180)))
        return NS(img=image, boxes=boxes, has_dialog=self.fault == 'dialog', step=None)

    def modules(self):
        advance_once = opening._tap_next_once

        def advance(rt, frame, indicator, match, step):
            if step == 3:
                return advance_once(rt, frame, indicator, match, step)
            self.advanced.append(step)
            return True

        def page_one(_):
            name = f'card{self.slot}'
            timing = 'mid' if self.slot % 2 else 'start'
            return dict(card=_card(name), card_text='?' if self.fault == 'fuzzy' else name,
                        timing=None if self.fault == 'timing' else timing, effect=[])

        def abilities(_):
            if self.fault == 'missing':
                return []
            return [dict(text='unknown' if self.fault == 'unmatched' else 'effect')]

        def find_text(boxes, text, *, region, exact):
            assert exact and region[2] < 360 and text == 'キャンセル'
            return CANCEL if text in [box[0] for box in boxes] else None

        def counter(image, roi):
            assert roi == (66, 651, 73, 35)
            return [NS(text=f'{self.number}/20', conf=.99, rect=NS(x1=67))]

        def roi_diff(a, b, rect):
            x, y, w, h = rect
            return cv2.absdiff(a[y:y + h, x:x + w], b[y:y + h, x:x + w]).mean()

        icons = NS(STEP3_ICONS=ICONS, DETAIL_ICON=(44, 222, 192, 370), MIN_STD=15, card_key=lambda key: key,
                   read_step3_icons=lambda *_a, **_kw: self.seen,
                   read_icon=lambda _: dict(card=f'card{self.slot}', known=self.fault != 'icon'))
        picker = NS(PAGE_NEXT=NEXT, PAGE_PREV=PREV, picker_open=lambda boxes: boxes[0][0].endswith('/2'),
                    detail_page=lambda boxes: int(boxes[0][0][0]), read_stats=lambda _: {}, read_card_page=page_one,
                    read_ability_page=abilities, entry_key=lambda item: item['card']['card_id'],
                    grid_cells=lambda _: [dict(rect=(35, 586, 210, 118), row=0, col=0)],
                    cell_selected=lambda *_: self.fault != 'unselected', cell_thumb=_thumb,
                    same_row=lambda a, b: np.abs(a[0]['thumb'] - b[0]['thumb']).mean() <= 14)
        team = [dict(support_card_id=str(i), level=40) for i in range(6)]
        support = dict(view='step2', slots=team[:5], rental=dict(tile=team[5]))
        return {
            'produce.memory_picker': picker,
            'vision.ocr': NS(screen_texts=counter),
            'produce.formation_check': NS(memory_set_number=lambda texts: int(texts[0][0][:-3])
                                          if texts[0][0].endswith('/20') and texts[0][0][:-3].isdigit() else None),
            'produce.formation_writer': NS(STEP3_SLOTS=SLOTS),
            'produce.ops': NS(find_text=find_text, roi_diff=roi_diff, ROI_DIFF_THRESHOLD=12),
            'runtime.nav': NS(find=lambda f, name, **kwargs: NS(rect=NS(center=ADVANCE))
                              if f.step == 3 and name in (reader.STEP, reader.NEXT) else None),
            'runtime.opening': NS(_tap_next_once=advance),
            'runtime.loop': NS(ResumeBlocked=RuntimeError),
            'vision.memory_icons': icons,
            'vision.memory': NS(_customized=lambda _: False,
                                read_ability_page=lambda *_: dict(ability=None, ability_truncated=False, stats=[])),
            'vision.deck': NS(card_from_name=lambda name: _card(name) if name != '?' else None),
            'vision.ui_templates': NS(box=lambda _: NS(xywh=(66, 651, 73, 35)),
                                      primary_button_enabled=lambda *_: self.fault != 'disabled-next'),
            'vision.support_screens': NS(read_support_formation=lambda _img, **kw: support),
        }

    def advisor(self, cached=None):
        tables = {
            'ProduceSkill': [dict(id='p_memory_skill-test', level=1, produceDescriptions=[dict(text='effect')])],
            'MemoryAbility': [dict(id='effect-id', level=1, skillId='p_memory_skill-test', produceGroupIds=[])],
        }
        tracker = NS(db=NS(rows=tables.__getitem__), idol_id='idol', history=True, memory_enchants=lambda _: [],
                     card=lambda card: dict(id=card['card_id'], up=card['upgrade'], cz=[]), support=lambda *_: None,
                     export_state=lambda: dict(idol='idol', account=dict(level_limit_rank=6, potential_rank=2, dearness_level=25)))

        def stop(area, reason):
            raise ValueError(f'{area}：{reason}')

        return NS(formation=dict(preselect_set=14, manual=cached, record_roster=self.confirmed.append),
                  tracker=tracker, idol='idol',
                  blocked=stop, save=lambda **_: None)


@pytest.fixture
def game(monkeypatch):
    game = Game()
    game.modules = game.modules()
    # The selection reader and the formation observer now import the same
    # services. Keep the actual scoped observers and replace only their reads.
    game.modules['vision.memory_icons'].observe_step3 = memory_icons.observe_step3
    stub_services(monkeypatch, {name: mod for name, mod in game.modules.items()
                                if name not in ('runtime.opening', 'vision.support_screens')})
    monkeypatch.setattr(support_screens, 'read_support_formation', game.modules['vision.support_screens'].read_support_formation)
    monkeypatch.setattr(memory_icons, 'card_key', game.modules['vision.memory_icons'].card_key)
    monkeypatch.setattr(opening, '_tap_next_once', game.modules['runtime.opening']._tap_next_once)
    monkeypatch.setattr(opening.nav, 'find', game.modules['runtime.nav'].find)
    monkeypatch.setattr(opening, '_select_set', lambda *_: lambda: game.image)
    return game


def run(game, cached=None, before_next=None):
    advisor = game.advisor(cached)
    original = opening._handlers.get()

    def drive(advance, timeout, label):
        if before_next:
            before_next()
        advance(game.shot())

    game.drive = drive
    try:
        with formation.watch_formation(advisor, None, rt=game):
            opening._advance_formation(game, NS(img='support'), NS(), 2)
            opening.step3(game, set_no=14)
            advisor.formation['verify']()
    finally:
        assert opening._handlers.get() is original
        assert 'verify' not in advisor.formation


def test_missing_db_reads_only_initial_selection_and_rechecks_before_next(game):
    run(game)
    assert game.taps == [tap for i, slot in enumerate(SLOTS) for tap in (slot, PREV if i % 2 else NEXT, CANCEL)]
    assert game.advanced == [2, 3]
    roster, = game.confirmed
    assert [row['produce_card']['id'] for row in roster['memories']] == [f'card{i}' for i in range(4)]
    assert [row['produce_card_phase_type'] for row in roster['memories']] == [1, 2, 1, 2]
    assert roster['memories'][2]['abilities'] == [dict(id='effect-id', level=1)]


def test_debounced_step3_does_not_claim_an_unsent_receipt_or_repeat_a_confirmed_next(game):
    advisor = game.advisor([_cached(i) for i in range(4)])

    def drive(advance, timeout, label):
        game._next_tap_at = {3: game.clock()}
        advance(game.shot())
        assert game.advanced == [2]
        with pytest.raises(ValueError, match='未完成第 3 步最终回忆核对'):
            advisor.formation['verify']()
        assert not game.confirmed
        game._next_tap_at[3] -= 5
        advance(game.shot())
        game._next_tap_at.clear()
        advance(game.shot())
        assert game.advanced == [2, 3]

    game.drive = drive
    with formation.watch_formation(advisor, None, rt=game):
        opening._advance_formation(game, NS(img='support'), NS(), 2)
        opening.step3(game, set_no=14)
        advisor.formation['verify']()
    assert len(game.confirmed) == 1 and not game.taps


def test_reuses_only_complete_unique_inventory_and_skips_empty(game):
    game.seen[3] = dict(slot=3, empty=True)
    run(game, dict(entries=[_cached(0), _cached(1), _cached(1), dict(_cached(2), timing=None)]))
    assert game.taps == [SLOTS[1], PREV, CANCEL, SLOTS[2], NEXT, CANCEL]
    assert len(game.confirmed[0]['memories']) == 3


@pytest.mark.parametrize('empty', [False, True])
def test_no_clicks_with_complete_cache_or_explicitly_empty_slots(game, empty):
    if empty:
        game.seen = [dict(slot=i, empty=True) for i in range(4)]
    run(game, None if empty else [_cached(i) for i in range(4)])
    assert not game.taps
    assert len(game.confirmed[0]['memories']) == (0 if empty else 4)


@pytest.mark.parametrize('fault,count', [('lost', 1), ('dialog', 1), ('unselected', 1), ('wrong-art', 1),
                                         ('cancel', 1), ('stuck', 2), ('fuzzy', 2), ('icon', 2), ('timing', 2),
                                         ('missing', 2), ('switched', 3), ('unmatched', 3)])
def test_never_retries_a_tap_or_guesses_missing_details(game, fault, count):
    game.fault = fault
    with pytest.raises(ValueError, match='第 14 组第 1 格'):
        run(game)
    assert game.taps == [SLOTS[0], NEXT, CANCEL][:count]
    assert game.advanced == [2] and not game.confirmed


@pytest.mark.parametrize('fault', ['unknown', 'different-set', 'mismatch', 'duplicate', 'missing-slot'])
def test_unproven_overview_blocks_before_first_slot(game, fault):
    if fault == 'unknown':
        game.seen[0]['known'] = False
    if fault == 'different-set':
        game.number = 1
    if fault == 'mismatch':
        game.seen[2]['plan_mismatch'] = True
    if fault == 'duplicate':
        game.seen[1]['card'] = game.seen[0]['card']
    if fault == 'missing-slot':
        game.seen.pop()
    with pytest.raises(ValueError, match='HIF 回忆：'):
        run(game)
    assert not game.taps and not game.confirmed and game.advanced == [2]


@pytest.mark.parametrize('changed', ['illustration', 'card', 'set'])
def test_final_button_frame_must_still_show_the_proven_set(game, changed):
    def change():
        if changed == 'illustration':
            game.image[740:830, 50:250] = 0
        if changed == 'card':
            game.seen[0]['card'] = 'new'
        if changed == 'set':
            game.number = 1

    with pytest.raises(ValueError, match='HIF 回忆：'):
        run(game, [_cached(i) for i in range(4)], before_next=change)
    assert not game.taps and not game.confirmed and game.advanced == [2]


@pytest.mark.parametrize('point,count', [(SLOTS[0], 0), (NEXT, 1), (CANCEL, 2), (ADVANCE, 12)])
def test_guard_refresh_that_reveals_a_dialog_blocks_the_actual_dispatch(game, point, count):
    game.refresh_on = point
    with pytest.raises(ValueError, match='HIF 回忆：'):
        run(game)
    assert len(game.taps) == count and not game.confirmed and game.advanced == [2]


def test_untrusted_ocr_error_never_appears_in_the_message(game):
    def unreadable(_):
        raise RuntimeError('unknown untrusted OCR text')

    game.modules['produce.memory_picker'].read_card_page = unreadable
    with pytest.raises(ValueError, match='HIF 回忆：') as exc:
        run(game)
    assert 'untrusted' not in str(exc.value)
    assert game.taps == [SLOTS[0], NEXT] and not game.confirmed and game.advanced == [2]


@pytest.mark.parametrize('words', [['14/20'], ['14', '/20'], ['- 14/20'], ['14', '／', '２０']])
def test_final_count_allows_separate_marker_boxes_only_in_the_counter_region(game, words):
    frame = game.shot()
    frame.boxes = [(word, .99, (67 + i*20, 653, 85 + i*20, 683)) for i, word in enumerate(words)]
    assert reader._slots(frame, 14) == game.seen
    frame.boxes = [(word, .99, (67 + i*20, 80, 85 + i*20, 92)) for i, word in enumerate(words)]
    with pytest.raises(reader.MemoryReadError, match='套组号'):
        reader._slots(frame, 14)


@pytest.mark.parametrize('words', [['13', '/20'], ['14', '/30'], ['-14/20'], ['1', '4/20'], ['1420'], ['14/20', '14/20']])
def test_final_count_rejects_conflicting_and_ambiguous_full_frame_reads(game, words):
    frame = game.shot()
    frame.boxes = [(word, .99, (67 + i*20, 653, 85 + i*20, 683)) for i, word in enumerate(words)]
    with pytest.raises(reader.MemoryReadError, match='套组号'):
        reader._slots(frame, 14)


def test_valid_full_frame_counter_and_wrong_cropped_number_do_not_confirm(game):
    frame = game.shot()
    game.number = 13
    with pytest.raises(reader.MemoryReadError, match='套组号'):
        reader._slots(frame, 14)


def test_disabled_next_is_not_a_ready_memory_page(game):
    game.fault = 'disabled-next'
    with pytest.raises(ValueError, match='HIF 回忆：'):
        run(game)
    assert not game.taps and not game.confirmed and game.advanced == [2]


@pytest.mark.parametrize('fault,reason', [('red', 'プラン不一致'), ('unreadable', '技能图标未能辨认')])
def test_fourth_memory_failure_explains_the_observation_without_exposing_text(game, fault, reason):
    events = []
    game.log = events.append
    game.seen[3].update(known=False, score=24.01, margin=5.31, plan_mismatch=fault == 'red', title='private')
    with pytest.raises(ValueError, match=f'第 14 组第 4 格.*{reason}') as err:
        run(game)
    event, = events
    assert event['evidence'] == ('plan_warning' if fault == 'red' else 'unreadable')
    assert event['slot'] == 4 and event['set_no'] == 14 and event['raw_score'] == 24.01
    assert 'private' not in str(events) + str(err.value)
    assert ('プラン不一致' in str(err.value)) == (fault == 'red')
    assert not game.taps and game.advanced == [2] and not game.confirmed


@pytest.mark.parametrize('weak', [1, 2, 'both'])
def test_either_weak_observation_forces_detail_and_only_the_last_guarded_read_is_issued(game, monkeypatch, weak):
    from agent.route import hif_memory_icons

    events, final = [], []
    game.log = events.append
    icons = game.modules['vision.memory_icons']
    count = 0

    def read(image, **kw):
        nonlocal count
        count += 1
        assert 3 not in game.advanced
        rows = [dict(item, observation=count) for item in game.seen]
        if weak == 'both' or count == weak:
            rows[3].update(known=False, score=21.1)
        return rows

    def resolve(image, row, icons):
        return dict(row, known=True, score=7.2, margin=19., realigned=True, dx=2, dy=-1)

    def refresh(x, y):
        if (x, y) == ADVANCE:
            game.shot()
        game.raw_device.tap(x, y)

    from agent.route import chinai77_roster as roster
    issue = roster.issued

    def issued(tracker, team, inventory, seen, written, icons):
        final.append(seen)
        return issue(tracker, team, inventory, seen, written, icons)

    monkeypatch.setattr(icons, 'read_step3_icons', read)
    monkeypatch.setattr(hif_memory_icons, 'realign', resolve)
    monkeypatch.setattr(game.device, 'tap', refresh)
    monkeypatch.setattr(roster, 'issued', issued)
    run(game, [_cached(i) for i in range(4)])
    assert game.taps == [SLOTS[3], PREV, CANCEL] and game.advanced == [2, 3]
    assert len(game.confirmed) == len(final) == 1 and count == 5
    assert all(row['observation'] == count and row['known'] for row in final[0])
    assert [event['evidence'] for event in events if event['evidence'] != 'realigned'] == [
        'detail_opened', 'detail_page_2', 'detail_page_1', 'detail_verified']
    assert events[0]['slot'] == 4 and (events[0]['dx'], events[0]['dy']) == (2, -1)


@pytest.mark.parametrize('change', ['mismatch', 'duplicate', 'different', 'unknown', 'empty'])
def test_changed_memory_on_final_guard_refresh_does_not_advance(game, monkeypatch, change):
    def refresh(x, y):
        if (x, y) == ADVANCE:
            game.shot()
            game.seen[3].update({'mismatch': dict(plan_mismatch=True), 'duplicate': dict(card='card0'),
                                 'different': dict(card='other'), 'unknown': dict(known=False),
                                 'empty': dict(empty=True, card=None)}[change])
        game.raw_device.tap(x, y)

    monkeypatch.setattr(game.device, 'tap', refresh)
    with pytest.raises(ValueError, match='HIF 回忆：'):
        run(game, [_cached(i) for i in range(4)])
    assert not game.taps and game.advanced == [2] and not game.confirmed


LEFT, RIGHT = (14, 832), (702, 832)


class Sets(Game):
    """Only the saved-set arrows and the opening's real count region exist."""

    def __init__(self):
        super().__init__()
        self.headings, self.full, self.text, self.conf = ['2'], None, None, .95
        self.transitions, self.events = [], []
        self.log = self.events.append
        self.distance, self.delay, self.pending = 1, False, 0
        self.tap_sequences = []
        self.templates = NS(box=lambda name: NS(xywh=(66, 651, 73, 35)),
                            point={'Produce.PointProducePrevSet': LEFT, 'Produce.PointProduceNextSet': RIGHT}.__getitem__)
        self.original = Mock(return_value=True)

    def _capture(self):
        if self.transitions:
            self.headings = self.transitions.pop(0)
        n = self.number
        if self.pending:
            self.number += self.pending
            self.pending = 0
        boxes = [(self.full or f'- {n}/20', 1, (60, 651, 135, 686)), ('1/20', 1, (500, 150, 550, 180))]
        img = NS(shape=(1280, 720, 3), number=n)
        if self.sequence == 2 and self.fault == 'unstable':
            img.number += 1
        return NS(img=img, boxes=boxes, has_dialog=self.fault == 'dialog')

    def texts(self, image, roi):
        assert roi == (66, 651, 73, 35)
        if self.fault == 'error':
            raise ValueError('untrusted OCR content')
        parts = self.text if self.text is not None else [str(image.number), '/20']
        return [NS(text=part, conf=self.conf, rect=NS(x1=67 + 15 * i)) for i, part in enumerate(parts)]

    def find(self, frame, name, **kwargs):
        if name == 'Produce.TextAPInsufficient':
            return True if self.fault == 'ap' else None
        if not kwargs:
            assert name == reader.STEP
            return True if self.headings == ['outside'] else None
        assert kwargs['region'] == (0, 0, 340, 100)
        return True if name in ['Produce.TextStepIndicator' + n for n in self.headings] else None

    def tap(self, x, y):
        assert (x, y) in (LEFT, RIGHT)
        self.taps.append((x, y))
        self.tap_sequences.append(self.sequence)
        change = self.distance if (x, y) == RIGHT else -self.distance
        if self.delay:
            self.pending = change
        else:
            self.number += change
        if self.fault == 'changed-page':
            self.headings = ['3']
        if self.fault == 'bad-after-tap':
            self.text = ['920']


@pytest.fixture
def sets(monkeypatch):
    rt = Sets()
    modules = {'vision.ui_templates': rt.templates, 'vision.ocr': NS(screen_texts=rt.texts),
               'runtime.nav': NS(find=rt.find), 'runtime.loop': NS(ResumeBlocked=RuntimeError)}
    stub_services(monkeypatch, modules)
    monkeypatch.setattr(opening, '_wait_step', lambda *_: None)
    monkeypatch.setattr(prep_steps, 'select_set', rt.original)
    original = opening._handlers.get()
    yield rt
    assert opening._handlers.get() is original and prep_steps.select_set is rt.original


def test_saved_support_then_memory_watch_each_arrow_in_both_directions(sets):
    sets.number, sets.delay = 11, True
    with reader.guard_saved_sets(sets):
        assert opening._select_set(sets, 2, 9)
        assert sets.number == 9 and prep_steps.select_set is sets.original
        sets.headings = ['3']
        assert opening._select_set(sets, 3, 14)
    sets.original.assert_not_called()
    assert sets.taps == [LEFT] * 2 + [RIGHT] * 5
    assert all(b - a >= 3 for a, b in zip(sets.tap_sequences, sets.tap_sequences[1:]))
    assert sets.number == 14


@pytest.mark.parametrize('start,target', [(1, 20), (20, 1), (9, 9)])
def test_saved_sets_never_wrap_or_tap_the_current_number(sets, start, target):
    sets.number = start
    with reader.guard_saved_sets(sets):
        assert opening._select_set(sets, 2, target)
    assert sets.number == target and len(sets.taps) == abs(target - start)
    assert sets.sequence >= 2 + 2 * len(sets.taps)


def test_fullwidth_number_and_other_runtime_are_handled_separately(sets):
    sets.text = ['１４', '／', '２０']
    with reader.guard_saved_sets(sets):
        assert opening._select_set(sets, 2, 14)
        other = Sets()
        assert opening._select_set(other, 2, 9)
        assert sets.original.call_count == 1 and sets.original.call_args.args == (9,)
        assert sets.original.call_args.kwargs['tap'] == other.device.tap
    assert not sets.taps


@pytest.mark.parametrize('parts', [['920'], ['/20'], ['9'], ['9/21'], ['0/20'], ['21/20'], ['09/20'], ['-9/20'],
                                   ['9/20', '8/20'], ['1', '4/20'], ['9/2O'], [], ['14/20', 'other']])
def test_saved_sets_do_not_guess_malformed_numbers(sets, parts):
    sets.text = parts
    with pytest.raises(RuntimeError, match='HIF 编成：'), reader.guard_saved_sets(sets):
        opening._select_set(sets, 2, 9)
    assert not sets.taps


@pytest.mark.parametrize('target', [0, 21, -1, 920, '9', True, None])
def test_saved_sets_reject_an_invalid_target(sets, target):
    with pytest.raises(RuntimeError, match='HIF 编成：'), reader.guard_saved_sets(sets):
        opening._select_set(sets, 2, target)
    assert not sets.taps


@pytest.mark.parametrize('fault', ['dialog', 'ap', 'unstable', 'conflict', 'low', 'wrong-step', 'both-steps',
                                   'dispatch-dialog', 'error'])
def test_saved_sets_invalid_or_changed_view_is_not_clicked(sets, fault):
    sets.fault = fault
    if fault == 'conflict':
        sets.full = '8/20'
    if fault == 'low':
        sets.conf = .35
    if fault == 'wrong-step':
        sets.headings = ['3']
    if fault == 'both-steps':
        sets.headings = ['2', '3']
    if fault == 'dispatch-dialog':
        sets.refresh_on = LEFT
    with pytest.raises(RuntimeError, match='HIF 编成：') as exc, reader.guard_saved_sets(sets):
        opening._select_set(sets, 2, 9)
    assert not sets.taps and 'untrusted' not in str(exc.value)


@pytest.mark.parametrize('distance,fault', [(0, ''), (-1, ''), (2, ''), (1, 'changed-page'), (1, 'bad-after-tap')])
def test_saved_sets_stop_after_one_unconfirmed_arrow(sets, distance, fault):
    sets.distance, sets.fault = distance, fault
    with pytest.raises(RuntimeError, match='HIF 编成：'), reader.guard_saved_sets(sets):
        opening._select_set(sets, 2, 9)
    assert sets.taps == [LEFT]


@pytest.mark.parametrize('initial,code', [([], 'set_heading_missing'), (['outside'], 'set_heading_outside'),
                                         (['2'], 'set_previous_step'), (['2', '3'], 'set_heading_overlap')])
def test_memory_entry_waits_for_two_fresh_good_frames_after_a_transition(sets, initial, code):
    sets.transitions = [['3'], initial, ['3'], ['3']]
    with reader.guard_saved_sets(sets):
        assert opening._select_set(sets, 3, 15)
    assert sets.taps == [RIGHT] and sets.tap_sequences == [4]
    assert [(row['frame'], row['evidence'], row['phase']) for row in sets.events] == [
        (2, code, 'entry'), (4, 'set_ready', 'entry')]


@pytest.mark.parametrize('initial,reason', [([], '未识别到回忆页标题'), (['outside'], '核对区域外'),
                                           (['2'], '支援页标题'), (['2', '3'], '同时命中')])
def test_memory_entry_timeout_reports_the_actual_heading_problem_without_clicks(sets, initial, reason):
    sets.headings = initial
    with pytest.raises(RuntimeError, match=f'HIF 编成：等待编成第 3 步超时，.*{reason}'), reader.guard_saved_sets(sets):
        opening._select_set(sets, 3, 9)
    assert not sets.taps and 2 <= sets.sequence <= 8
    assert sets.events[-1]['evidence'] == 'set_timeout'
    assert all(row['event'] == 'hif_preselect_view' and row['expected_step'] == 3 for row in sets.events)


@pytest.mark.parametrize('headings,fault,code', [(['1'], '', 'set_unexpected_heading'),
                                                (['3', '4Or2'], '', 'set_unexpected_heading'),
                                                (['3'], 'ap', 'set_ap_insufficient'),
                                                (['3'], 'dialog', 'set_dialog')])
def test_unexpected_page_or_alert_during_memory_entry_stops_immediately(sets, headings, fault, code):
    sets.transitions, sets.fault = [headings, ['3']], fault
    with pytest.raises(RuntimeError, match='HIF 编成：'), reader.guard_saved_sets(sets):
        opening._select_set(sets, 3, 9)
    assert sets.sequence == 1 and not sets.taps and sets.events[-1]['evidence'] == code


def test_heading_transition_does_not_allow_an_earlier_set_number_to_be_forgotten(sets):
    sets.transitions = [['3'], ['2', '3'], ['3']]
    capture = sets._capture

    def moved():
        if sets.sequence == 3:
            sets.number = 13
        return capture()

    sets._capture = moved
    with pytest.raises(RuntimeError, match='套组编号未稳定'), reader.guard_saved_sets(sets):
        opening._select_set(sets, 3, 9)
    assert sets.sequence == 3 and not sets.taps
    assert sets.events[-1]['evidence'] == 'set_number_changed'


def test_unknown_memory_set_number_is_not_retried_or_logged_as_ocr_text(sets):
    sets.transitions, sets.text = [['2'], ['3'], ['3']], ['920-untrusted']
    with pytest.raises(RuntimeError, match='未能确认左侧套组编号') as exc, reader.guard_saved_sets(sets):
        opening._select_set(sets, 3, 9)
    assert sets.sequence == 2 and not sets.taps
    assert 'untrusted' not in str(exc.value) + str(sets.events)
    assert sets.events[-1]['evidence'] == 'set_number_unreadable'


def test_missing_heading_after_a_memory_set_tap_cannot_restart_entry_wait(sets):
    sets.transitions = [['3'], ['3'], [], ['3'], ['3']]
    with pytest.raises(RuntimeError, match='未识别到回忆页标题'), reader.guard_saved_sets(sets):
        opening._select_set(sets, 3, 9)
    assert sets.sequence == 3 and sets.taps == [LEFT]
    assert sets.events[-1]['phase'] == 'turn'


def test_concurrent_page_turn_reports_only_the_expected_and_observed_groups(sets):
    sets.headings = ['3']
    sets.number, sets.distance = 4, 9
    with pytest.raises(RuntimeError, match='预期第 5 组，读到第 13 组'), reader.guard_saved_sets(sets):
        opening._select_set(sets, 3, 14)
    assert sets.taps == [RIGHT] and sets.events[-1]['evidence'] == 'set_unexpected_number'


def test_memory_preview_reports_visible_slots_without_detail_navigation(game):
    game.seen[0] = dict(slot=0, empty=True)
    game.seen[3].update(realigned=True, dx=2, dy=1)
    info = reader.preview_memories(game.shot())
    assert info['set_no'] == 14 and info['occupied'] == 3 and info['aligned_slots'] == [4]
    assert '已校准第 4 格' in info['message']
    game.seen[3].update(plan_mismatch=True)
    assert 'プラン不一致' in reader.preview_memories(game.shot())['message']
    assert not game.taps and not game.advanced and not game.confirmed


DECIDE = ('決定', .99, (489, 1140, 555, 1179))


@pytest.mark.parametrize('title,rect', [
    ('キャンセル', (165, 1144, 312, 1176)), ('×キャンセル', (104, 1145, 307, 1183)),
    ('Ｘ キャンセル', (109, 1143, 312, 1177)), ('メキャンセル', (105, 1145, 309, 1183)),
    ('くキャンセル', (111, 1145, 316, 1183)), ('✕キャンセル', (109, 1141, 310, 1176)),
])
def test_cancel_text_and_attached_cross_share_an_interior_point(title, rect):
    target = reader._cancel_target([(title, .96, rect), DECIDE])
    assert target == CANCEL and rect[0] < target[0] < rect[2] and rect[1] < target[1] < rect[3]


@pytest.mark.parametrize('bad', [
    [], [DECIDE], [('キャンセル', .93, (151, 1140, 290, 1180))],
    [('キャンセル', .55, (151, 1140, 290, 1180)), DECIDE],
    [('キャンセル', .98, (151, 1140, 290, 1180)), DECIDE, DECIDE],
    [('キャンセル', .98, (151, 1140, 290, 1180))]*2 + [DECIDE],
    [('キャンセル', .98, (460, 1140, 600, 1180)), DECIDE],
    [('キャンセル', .98, (151, 1055, 290, 1101)), DECIDE],
    [('キャンセル', .98, (151, 1140, 520, 1180)), DECIDE],
    [('キャンセル決定', .99, (151, 1140, 290, 1180)), DECIDE],
    [('決定キャンセル', .99, (151, 1140, 290, 1180)), DECIDE],
    [('再キャンセル', .99, (151, 1140, 290, 1180)), DECIDE],
    [('キャンセル？', .99, (151, 1140, 290, 1180)), DECIDE],
    [('キャンセル', .99, (151, 1140, 290, 1180)), ('決定', .99, (180, 1140, 310, 1180))],
])
def test_no_inferred_cancel_coordinate_when_the_controls_are_unproven(bad):
    with pytest.raises(reader.MemoryReadError):
        reader._cancel_target(bad)


def test_observe_a_moving_cancel_then_refresh_with_separate_and_joined_text(game, monkeypatch):
    raw = game._capture
    starts = {}

    def capture():
        frame = raw()
        if game.page:
            key = (game.slot, game.page)
            count = starts.get(key, 0)
            starts[key] = count + 1
            frame.boxes[-1] = [
                ('×キャンセル', .99, (100, 1210, 292, 1250)),
                ('×キャンセル', .99, (105, 1145, 309, 1183)),
                ('キャンセル', .99, (165, 1143, 313, 1179)),
                ('Xキャンセル', .99, (104, 1145, 307, 1183)),
            ][min(3, count)]
        return frame

    def refreshed_tap(x, y):
        game.shot()
        game.tap(x, y)

    monkeypatch.setattr(game, '_capture', capture)
    monkeypatch.setattr(game.device, 'tap', refreshed_tap)
    run(game)
    assert len(starts) == 8 and min(starts.values()) >= 4
    assert game.taps == [tap for i, slot in enumerate(SLOTS) for tap in (slot, PREV if i % 2 else NEXT, CANCEL)]
    assert game.advanced == [2, 3] and len(game.confirmed) == 1


def test_refresh_cannot_use_old_button_after_it_moves(game, monkeypatch):
    def guarded(x, y):
        if (x, y) == CANCEL:
            game.shot()
            game.frame.boxes[-1] = ('キャンセル', .99, (488, 1140, 620, 1180))
        game.tap(x, y)

    monkeypatch.setattr(game.device, 'tap', guarded)
    with pytest.raises(ValueError, match='キャンセル'):
        run(game)
    assert game.taps == [SLOTS[0], NEXT] and not game.confirmed and game.advanced == [2]


@pytest.mark.parametrize('target', [NEXT, CANCEL])
def test_changed_effect_line_on_guard_refresh_never_uses_an_older_panel(game, monkeypatch, target):
    def guarded(x, y):
        if (x, y) == target:
            game.shot()
            game.frame.img[233:265, 288:419] = 240
        game.tap(x, y)

    monkeypatch.setattr(game.device, 'tap', guarded)
    with pytest.raises(ValueError, match='第 14 组第 1 格'):
        run(game)
    assert game.taps == ([SLOTS[0]] if target == NEXT else [SLOTS[0], NEXT])
    assert not game.confirmed and game.advanced == [2]


def test_guard_refresh_during_memory_dispatch_cannot_restart_entry_wait(sets):
    sets.transitions = [['3'], ['3'], ['2'], ['3'], ['3']]

    def refresh(x, y):
        sets.shot()
        sets.raw_device.tap(x, y)

    sets.device.tap = refresh
    with pytest.raises(RuntimeError, match='仍显示支援页标题'), reader.guard_saved_sets(sets):
        opening._select_set(sets, 3, 9)
    assert sets.sequence == 3 and not sets.taps
    assert sets.events[-1]['phase'] == 'dispatch'
