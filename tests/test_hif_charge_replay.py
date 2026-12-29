"""Inert replays of the packaged Hiro opening. No SDK, window, game, real account or OCR service."""

import json
from copy import deepcopy
from types import SimpleNamespace as NS
from pathlib import Path

import cv2
import numpy as np
import pytest

from agent.route.hiro_opening import HiroOpening
from agent.route.hif_preselect import verify_start_items
from agent.live_decision.hiro_runtime import hiro_module, hiro_runtime_root, hiro_ui_templates

COST = 20
MEMORY = ('1331', '2171', '1646')
SKIN = 'i_card-skin-kcna-3-014'
NORMAL = 'Produce.Step4.ButtonProduceStart'
DIRECT = 'Produce.ButtonHifFinalsStart'
STEP = 'Produce.TextStepIndicator4Or2'
NOTE = 'Produce.Step4.CheckboxNoteBoost'
PT = 'Produce.Step4.CheckboxPtBoost'
OFF = dict(note_boost=False, pt_boost=False)


class Stage:
    name = 'synthetic'
    sequence = 0
    now = 0.
    hold = 0.
    paid = None
    fault = None
    before = None
    shift = 0
    disabled = False
    missing = ''
    quote = '100→80'
    show_memory = True
    memory = MEMORY
    job = 47
    header = None
    extra = ()
    marker = None
    persisted = None

    def __init__(self, ui, mode):
        self.ui = ui
        self.segment = 'qualify' if mode == 'qualify' else 'main'
        self.direct = mode == 'direct'
        self.opening = hiro_module('runtime.opening')
        self.guard = hiro_module('runtime.guard')
        self.blocked = hiro_module('runtime.loop').ResumeBlocked
        self.device_error = hiro_module('devices.base').DeviceError
        self.clicks, self.records, self.preflight = [], [], []
        self.tiles, self.ticked, self.desired = {}, set(), OFF.copy()
        self.checkboxes = {key: ui.tpl(key).slice_rect for key in (NOTE, PT)}
        self.boost_taps = []
        self.words = []
        self.checkout = HiroOpening(costs={'qualify': COST, 'main': COST}, persist=self.persist, refill=False)
        if self.segment == 'main':
            self.checkout.starts['qualify'] = dict(sdk_success=True, job_id=5, quoted_ap=dict(before=120, after=100, cost=COST))
        self.rt = hiro_module('runtime.loop').Runtime(raw_device=self, classify=lambda _: NS(name='TRANSITION'),
                                                     clock=self.clock, sleep=self.sleep, interrupts=())

    def clock(self):
        return self.now

    def sleep(self, delay):
        self.now += delay

    def text(self, word, x, y, w=75, conf=.99):
        ocr = hiro_module('vision.ocr')
        self.words.append(ocr.Text(word, ocr.Box(x, y, x + w, y + 22), conf))

    def stamp(self, image, name):
        if name == self.missing:
            return
        template = self.ui.tpl(name)
        x, y, w, h = self.checkboxes.get(name, template.slice_rect)
        if name in (NORMAL, DIRECT):
            x += self.shift
            y += self.shift
        if name not in self.tiles:
            self.tiles[name] = cv2.imdecode(np.fromfile(self.ui.PACK / template.file, np.uint8), cv2.IMREAD_COLOR)
        tile = self.tiles[name]
        if self.disabled and name in (NORMAL, DIRECT):
            tile = (tile * .72).astype(np.uint8)
        if name in self.ticked:
            tile = cv2.addWeighted(tile, .45, np.full_like(tile, (0, 146, 255)), .55, 0)
        image[y:y+h, x:x+w] = tile

    def screenshot(self):
        self.now += .12
        self.sequence += 1
        assert self.sequence <= 160, 'unbounded opening'
        if self.fault:
            self.fault(self)
        self.words = []
        image = np.full((1280, 720, 3), 180, np.uint8)
        if self.paid is not None and self.now - self.paid > self.hold:
            self.text('1日目', 51, 21)
            if self.marker:
                self.stamp(image, self.marker)
            return image
        self.text(self.header or ('4.開始確認' if self.segment == 'qualify' else '2.開始確認'), 32, 36, 135)
        if not self.direct:
            # The native Step 4 waits for the labels of the complete item panel.
            self.text('衣装', 80, 710)
            self.text('アイテム', 96, 921)
            for key in (NOTE, PT):
                x, y, w, h = self.checkboxes[key]
                self.text('使う', x + w, y + h // 2 - 11, 40)
        if self.show_memory and self.segment == 'main':
            for n, value in enumerate(self.memory):
                self.text(value, 365 + 117*n, 484)
        if self.quote:
            self.text(self.quote, 295, 1102, 124)
        for words in self.extra:
            self.text(*words)
        for key in ((DIRECT, NOTE, PT) if self.direct else (STEP, NORMAL, NOTE, PT)):
            self.stamp(image, key)
        if self.marker:
            self.stamp(image, self.marker)
        return image

    def tap(self, x, y):
        for key in (NOTE, PT):
            left, top, w, h = self.checkboxes[key]
            if (left + w // 2, top + h // 2) == (x, y):
                assert not self.records and not self.clicks
                self.boost_taps.append(key)
                self.ticked.symmetric_difference_update([key])
                return 32
        self.clicks.append((x, y))
        assert self.records and self.records[-1][self.segment]['sdk_success'] is None
        self.paid = self.now
        if self.fault_code == 'device':
            raise self.device_error('uncertain handoff')
        return self.job

    def persist(self, data):
        self.records.append(deepcopy(data))
        if self.persisted:
            self.persisted(self)
        if self.fault_code == 'persist':
            raise OSError('write failure')

    def verify(self):
        verify_start_items(self.rt.screen.frame, self.segment, self.desired)
        self.preflight.append(self.sequence)
        if self.before:
            self.before(self)

    fault_code = ''

    def launch(self, **checks):
        self.checkout.enter(self.rt, self.segment, skin=SKIN, memory=MEMORY if self.segment == 'main' else (),
                            before_start=self.verify, formation=self.desired, package_mode=True, **checks)


@pytest.fixture
def stage(monkeypatch, request):
    if not (hiro_runtime_root() / 'assets/pack/ui/templates.json').is_file():
        pytest.skip('optional pinned Hiro templates absent')
    with hiro_ui_templates() as ui:
        rig = Stage(ui, request.param)
        opening = rig.opening
        # Begin at the actual Step 4 / post-qualifier confirmation boundary. Earlier
        # formation screens and every native input endpoint remain out of scope.
        monkeypatch.setattr(opening, 'enter_produce', lambda *a, **kw: 'new')
        monkeypatch.setattr(opening, 'select_hif', lambda *a, **kw: None)
        monkeypatch.setattr(opening, 'choose_mode', lambda *a, **kw: True)
        for op in ('step1', 'step2', 'step3'):
            monkeypatch.setattr(opening, op, lambda *a, **kw: None)
        for module in ('runtime.frame', 'runtime.guard', 'vision.ocr'):
            monkeypatch.setattr(hiro_module(module), 'screen_texts', lambda *a, **kw: list(rig.words))
        monkeypatch.setattr(hiro_module('produce.memory_select'), 'select_memory',
                            lambda *a, **kw: pytest.fail('wrong memory would trigger selection'))
        yield rig


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
@pytest.mark.parametrize('hold,shift', [(0., 0), (4.3, 0), (0., 3)])
def test_original_opening_hands_off_once_despite_delayed_or_offset_button(stage, hold, shift):
    stage.hold, stage.shift = hold, shift
    stage.launch()
    assert len(stage.clicks) == 1 and stage.paid is not None and stage.now - stage.paid > hold
    assert len(stage.preflight) == 1 and len(stage.records) == 2
    before, after = [r[stage.segment] for r in stage.records]
    assert before == dict(quoted_ap=dict(before=100, after=80, cost=20), job_id=None, sdk_success=None)
    assert after == dict(before, job_id=47, sdk_success=True)
    assert stage.words[0].text == '1日目'


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
@pytest.mark.parametrize('condition', ['missing_note', 'missing_pt', 'no_quote', 'wrong_quote', 'disabled'])
def test_no_dispatch_on_unverified_charge(stage, condition):
    if condition.startswith('missing'):
        stage.missing = NOTE if condition == 'missing_note' else PT
    elif condition == 'disabled':
        stage.disabled = True
    else:
        stage.quote = '' if condition == 'no_quote' else '100→70'
    with pytest.raises(stage.blocked):
        stage.launch()
    assert stage.clicks == stage.records == [] and stage.segment not in stage.checkout.starts


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
def test_quote_changed_during_preflight_cannot_be_used_for_payment(stage):
    stage.before = lambda rig: setattr(rig, 'quote', '100→40')
    with pytest.raises(stage.blocked):
        stage.launch()
    assert not stage.clicks and not stage.records


@pytest.mark.parametrize('stage', ['direct'], indirect=True)
def test_disappearing_finals_after_memory_does_not_imply_charged_start(stage):
    def vanish(rig):
        if rig.sequence >= 4:
            rig.missing = DIRECT

    stage.fault = vanish
    with pytest.raises(stage.blocked):
        stage.launch()
    assert not stage.clicks and not stage.records


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
@pytest.mark.parametrize('failure', ['device', 'persist'])
def test_pending_receipt_cannot_resubmit_or_skip_to_day_one(stage, failure):
    stage.fault_code = failure
    with pytest.raises((stage.device_error, stage.blocked, OSError)):
        stage.launch()
    assert stage.records[-1][stage.segment]['sdk_success'] is None
    if failure == 'persist':
        assert not stage.clicks
    else:
        assert len(stage.clicks) == 1
    previous = list(stage.clicks)
    with pytest.raises(stage.blocked):
        stage.launch()
    assert stage.clicks == previous


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
def test_guarded_tap_rereads_the_price_if_the_device_refreshes(stage, monkeypatch):
    monkeypatch.setattr(stage.guard, 'FRESH_S', -1.)

    def change(rig):
        if rig.preflight and rig.sequence > rig.preflight[0] + 1:
            rig.quote = '81→61'

    stage.fault = change
    with pytest.raises(stage.blocked):
        stage.launch()
    assert not stage.records and not stage.clicks


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
@pytest.mark.parametrize('fault', ['slow_write', 'changed_frame', 'cancelled'])
def test_pending_write_is_not_permission_for_stale_or_cancelled_dispatch(stage, monkeypatch, fault):
    def cancel():
        raise stage.blocked('cancelled')

    def after_write(rig):
        if fault == 'slow_write':
            rig.sleep(4.)
        elif fault == 'changed_frame':
            rig.rt.screen.shot()
        else:
            monkeypatch.setattr(rig.rt, 'checkpoint', cancel)

    stage.persisted = after_write
    with pytest.raises(stage.blocked):
        stage.launch()
    assert not stage.clicks and stage.records[-1][stage.segment]['sdk_success'] is None


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
def test_slow_preflight_is_followed_by_a_new_same_quote_and_guarded_frame(stage):
    stage.before = lambda rig: rig.sleep(12.)
    stage.launch()
    assert stage.paid > 12. and len(stage.clicks) == 1 and len(stage.preflight) == 1


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
def test_unchanged_screen_never_causes_a_second_payment(stage, monkeypatch):
    monkeypatch.setattr(stage.opening, 'STEP_TIMEOUT', 3.)
    stage.hold = 30.
    with pytest.raises(stage.blocked, match='未能确认转场'):
        stage.launch()
    assert len(stage.clicks) == 1 and stage.records[-1][stage.segment]['sdk_success'] is True
    with pytest.raises(stage.blocked):
        stage.launch()
    assert len(stage.clicks) == 1


@pytest.mark.parametrize('stage', ['qualify', 'main'], indirect=True)
def test_qualifying_and_main_price_cannot_be_exchanged(stage):
    stage.header = '２．開始確認' if stage.segment == 'qualify' else '４．開始確認'
    with pytest.raises(stage.blocked):
        stage.launch()
    assert stage.records == stage.clicks == []


@pytest.mark.parametrize('stage', ['main', 'direct'], indirect=True)
def test_memory_order_matters_even_when_hiro_found_all_numbers(stage):
    stage.memory = tuple(reversed(MEMORY))
    with pytest.raises(stage.blocked, match='选拔回忆'):
        stage.launch()
    assert stage.records == stage.clicks == []


@pytest.mark.parametrize('stage', ['qualify'], indirect=True)
def test_paired_qualifier_and_main_use_two_distinct_confirmed_quotes(stage):
    stage.launch()
    previous = deepcopy(stage.records[-1]['qualify'])
    stage.segment = 'main'
    stage.direct = True
    stage.paid = None
    stage.quote = '80→60'
    stage.launch()
    assert len(stage.clicks) == 2 and len(stage.records) == 4
    assert stage.records[-1]['qualify'] == previous
    assert stage.records[-1]['main']['quoted_ap'] == {'before': 80, 'after': 60, 'cost': 20}


@pytest.mark.parametrize('stage', ['qualify'], indirect=True)
@pytest.mark.parametrize('job', [0, -1, None, False])
def test_missing_sdk_job_never_confirms_a_paid_start(stage, job):
    stage.job = job
    with pytest.raises(stage.blocked, match='有效回执'):
        stage.launch()
    assert len(stage.records) == len(stage.clicks) == 1 and stage.records[0]['qualify']['sdk_success'] is None


@pytest.mark.parametrize('stage', ['qualify'], indirect=True)
@pytest.mark.parametrize('parts, valid', [
    ([('１００', 295, 1100, 42), ('→', 343, 1102, 18), ('８０', 368, 1102, 31)], True),
    ([('AP １００→', 278, 1102, 77), ('８０', 358, 1101, 35)], True),
    ([('100→80', 295, 1102, 124), ('１００ → ８０', 297, 1101, 124)], True),
    ([('100→80', 295, 1102, 124), ('ＡＰ１００→８０', 275, 1102, 144)], True),
    ([('100→80', 295, 1102, 124), ('100→', 297, 1102, 73), ('80', 371, 1102, 41)], True),
    ([('AP100→', 273, 1102, 85), ('100→80', 295, 1102, 124), ('80', 359, 1102, 54)], True),
    ([('AP75→', 273, 1102, 85), ('100→80', 295, 1102, 124), ('55', 359, 1102, 54)], False),
    ([('100→80', 295, 1102, 124), ('100→', 297, 1140, 73), ('80', 371, 1140, 41)], False),
    ([('100', 295, 1100, 42), ('→', 350, 1102, 18), ('→', 355, 1101, 18), ('80', 389, 1102, 32)], True),
    ([('100', 295, 1100, 42), ('→', 339, 1100, 7), ('→', 347, 1100, 7), ('80', 355, 1102, 32)], False),
    ([('100', 295, 1100, 42), ('→', 343, 1102, 18), ('→', 345, 1101, 18), ('80', 368, 1102, 31)], True),
    ([('100→80', 295, 1102, 124), ('100→80', 297, 1140, 124)], False),
    ([('100→80', 295, 1102, 124), ('75→55', 297, 1101, 124)], False),
    ([('100→80', 295, 1102, 124), ('100→80', 296, 1110, 124), ('100→80', 297, 1118, 124)], False),
    ([('100→80', 310, 1102, 90, .21)], False),
    ([('100→80', 10, 1102, 90)], False),
    ([('100→', 260, 1101, 62), ('80', 334, 1175, 50)], False),
    ([('100', 260, 1101, 62), ('80', 334, 1102, 50)], False),
    ([('100→80', 280, 1101, 80), ('75→55', 395, 1101, 80)], False),
])
def test_ocr_fragments_require_one_exact_price_line(stage, parts, valid):
    stage.quote = ''
    stage.extra = parts
    if valid:
        stage.launch()
        assert len(stage.clicks) == 1 and len(stage.records) == 2
        assert stage.records[-1]['qualify']['quoted_ap'] == {'before': 100, 'after': 80, 'cost': 20}
    else:
        with pytest.raises(stage.blocked):
            stage.launch()
        assert stage.records == stage.clicks == []


@pytest.mark.parametrize('stage', ['main', 'direct'], indirect=True)
@pytest.mark.parametrize('case', ['overlap', 'separate', 'conflict', 'wrong_column'])
def test_memory_columns_distinguish_duplicate_reads_from_different_values(stage, case):
    stage.extra = [('1771' if case == 'conflict' else MEMORY[0],
                    480 if case == 'wrong_column' else 367, 506 if case == 'separate' else 485, 75)]
    if case == 'overlap':
        stage.launch()
        assert len(stage.clicks) == 1 and len(stage.records) == 2
        assert stage.records[-1]['main']['job_id'] == 47
    else:
        with pytest.raises(stage.blocked):
            stage.launch()
        assert stage.clicks == stage.records == []


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
@pytest.mark.parametrize('note,pt', [(False, False), (True, False), (False, True), (True, True)])
def test_confirm_each_boost_setting_on_the_charged_frame(stage, note, pt):
    stage.desired = dict(note_boost=note, pt_boost=pt)
    stage.ticked = {name for name, enabled in ((NOTE, note), (PT, pt)) if enabled}
    stage.launch()
    assert not stage.boost_taps and len(stage.clicks) == 1


@pytest.mark.parametrize('stage', ['qualify', 'main'], indirect=True)
def test_unwanted_boosts_unchecked_exactly_once_before_regular_start(stage):
    stage.ticked = {NOTE, PT}
    stage.launch()
    assert stage.boost_taps == [NOTE, PT] and not stage.ticked and len(stage.clicks) == 1


@pytest.mark.parametrize('stage', ['direct'], indirect=True)
def test_direct_page_with_unwanted_boost_is_not_modified_or_paid(stage):
    stage.ticked = {NOTE}
    with pytest.raises(stage.blocked, match='勾选'):
        stage.launch()
    assert stage.boost_taps == stage.records == stage.clicks == []


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
def test_just_verified_boost_changed_before_the_ap_call(stage):
    stage.before = lambda rig: rig.ticked.add(PT)
    with pytest.raises(stage.blocked, match='勾选'):
        stage.launch()
    assert stage.records == stage.clicks == []


@pytest.mark.parametrize('stage', ['qualify'], indirect=True)
@pytest.mark.parametrize('cost', [0, 21, -1, True])
def test_unknown_or_unapproved_ap_cost_rejected_before_entry(stage, cost):
    stage.checkout.costs['qualify'] = cost
    with pytest.raises(stage.blocked, match='体力'):
        stage.launch()
    assert stage.records == stage.clicks == [] and stage.sequence == 0


@pytest.mark.parametrize('stage', ['main', 'direct'], indirect=True)
def test_unconfirmed_qualification_receipt_never_allows_main_start(stage):
    stage.checkout.starts['qualify']['sdk_success'] = None
    with pytest.raises(stage.blocked, match='选拔开局回执'):
        stage.launch()
    assert stage.records == stage.clicks == [] and stage.sequence == 0


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
@pytest.mark.parametrize('already_sent', [True, False])
def test_insufficient_ap_interrupt_before_or_after_dispatch_never_refills(stage, already_sent):
    def marker(rig):
        if not already_sent or rig.paid is not None:
            rig.marker = 'Produce.TextAPInsufficient'

    stage.fault = marker
    with pytest.raises(stage.blocked, match='体力'):
        stage.launch()
    assert len(stage.clicks) == int(already_sent) and not stage.boost_taps
    assert len(stage.records) == 2 * int(already_sent)


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
def test_temporarily_missing_button_may_settle_before_one_dispatch(stage):
    def wait(rig):
        if 4 <= rig.sequence < 7:
            rig.missing = DIRECT if rig.direct else NORMAL
        else:
            rig.missing = ''

    stage.fault = wait
    stage.launch()
    assert stage.preflight[0] >= 7 and len(stage.clicks) == 1


@pytest.mark.parametrize('stage', ['direct'], indirect=True)
def test_skipping_hiro_opening_without_a_charge_cannot_start_the_main_loop(stage, monkeypatch):
    monkeypatch.setattr(stage.opening, 'new_produce', lambda *a, **kw: None)
    with pytest.raises(stage.blocked, match='没有成功'):
        stage.launch()
    assert not stage.clicks and not stage.records


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
def test_plain_next_cannot_land_on_a_visible_ap_button(stage, monkeypatch):
    def wrong_next(rt, *args, **kwargs):
        frame = rt.screen.shot()
        start = stage.opening.nav.find(frame, DIRECT if stage.direct else NORMAL)
        rt.device.tap(*start.rect.center)

    monkeypatch.setattr(stage.opening, 'new_produce', wrong_next)
    with pytest.raises(stage.blocked, match='未授权'):
        stage.launch()
    assert not stage.records and not stage.clicks and not stage.rt.device._tap_checks


@pytest.mark.parametrize('stage', ['qualify', 'main'], indirect=True)
def test_start_follows_the_visible_skip_prompt_without_confirming_a_later_dialog(stage, monkeypatch):
    find, dispatch = stage.opening.nav.find, stage.tap
    radio, confirm = (215, 815), (360, 933)
    prompt = []

    def locate(frame, name, **kwargs):
        if stage.paid is not None:
            if name == 'Produce.RadioTextSkipCommu':
                return NS(rect=NS(center=radio)) if len(prompt) < 4 else None
            if name == 'Common.ButtonConfirmNoIcon':
                return NS(rect=NS(center=confirm))
        return find(frame, name, **kwargs)

    def send(x, y):
        if (x, y) not in (radio, confirm):
            return dispatch(x, y)
        assert stage.records[-1][stage.segment]['sdk_success'] is True
        prompt.append(((x, y), stage.sequence))
        return 47 + len(prompt)

    monkeypatch.setattr(stage.opening.nav, 'find', locate)
    monkeypatch.setattr(stage, 'tap', send)
    stage.launch()
    # The first confirmation did not close the prompt. The next dialog has only 決定.
    assert [point for point, _ in prompt] == [radio, confirm, radio, confirm]
    assert prompt[0][1] == prompt[1][1] < prompt[2][1] == prompt[3][1]
    assert len(stage.clicks) == 1 and len(stage.records) == 2
    assert stage.records[-1][stage.segment]['job_id'] == 47


@pytest.mark.parametrize('stage', ['main', 'direct'], indirect=True)
def test_verify_actual_finals_idol_after_slow_preflight_before_receipt(stage):
    frames = []

    def reject(frame):
        frames.append(stage.sequence)
        assert frame is stage.rt.screen.frame and stage.sequence > stage.preflight[0]
        raise ValueError('different idol')

    stage.before = lambda s: s.sleep(8)
    with pytest.raises(stage.blocked, match='different idol'):
        stage.launch(verify_idol=reject)
    assert len(frames) == 1 and not stage.records and not stage.clicks


@pytest.mark.parametrize('stage', ['direct'], indirect=True)
def test_direct_finals_preserves_native_assist_confirmation_after_one_charge(stage, monkeypatch):
    capture, dispatch = stage.screenshot, stage.tap
    aid = []

    def screen():
        image = capture()
        if stage.paid is not None and not aid:
            stage.text(stage.opening.ASSIST_START_TEXT, 160, 460, 413)
            stage.text('決定', 325, 754, 70)
        return image

    def send(x, y):
        if (x, y) == (360, 765):
            assert stage.records[-1]['main']['sdk_success'] is True
            aid.append((x, y))
            return 48
        return dispatch(x, y)

    monkeypatch.setattr(stage, 'screenshot', screen)
    monkeypatch.setattr(stage, 'tap', send)
    stage.launch(verify_idol=lambda _: 'i_card-kcna-3-014')
    assert aid == [(360, 765)] and len(stage.clicks) == 1
    assert stage.records[-1]['main']['confirmed_idol'] == 'i_card-kcna-3-014'
    assert len(stage.records) == 2 and stage.records[-1]['main']['job_id'] == 47


def _add_checkbox(stage, monkeypatch, kind, left, top, *, width=None):
    # Use a whole template or just its left edge, never a user's screenshot.
    original = stage.screenshot
    tile = cv2.imdecode(np.fromfile(stage.ui.PACK / stage.ui.tpl(kind).file, np.uint8), cv2.IMREAD_COLOR)
    tile = tile[:, :width]

    def screenshot():
        image = original()
        if stage.paid is None:
            image[top:top+tile.shape[0], left:left+tile.shape[1]] = tile
        return image

    monkeypatch.setattr(stage, 'screenshot', screenshot)


@pytest.mark.parametrize('stage', ['qualify', 'main'], indirect=True)
@pytest.mark.parametrize('kind', [NOTE, PT])
@pytest.mark.parametrize('toggle', ['off', 'enable', 'disable'])
def test_weak_off_row_patch_cannot_mask_the_labelled_pair(stage, monkeypatch, kind, toggle):
    # A weak grey patch near (630, 1024) in qualifying is a real control in finals.
    if stage.segment == 'qualify':
        stage.checkboxes = {NOTE: (519, 968, 27, 26), PT: (607, 967, 27, 26)}
        noise_y = 1024
    else:
        stage.checkboxes = {NOTE: (531, 1009, 27, 26), PT: (619, 1009, 27, 26)}
        noise_y = 973
    x, _, _, h = stage.checkboxes[kind]
    _add_checkbox(stage, monkeypatch, kind, x + 10, noise_y - h // 2, width=8)
    _add_checkbox(stage, monkeypatch, PT, 664, 1080)
    if toggle == 'disable':
        stage.ticked.add(kind)
    stage.desired['note_boost' if kind == NOTE else 'pt_boost'] = toggle == 'enable'
    hits = stage.ui.tpl(kind).find_all(stage.screenshot(), threshold=.60)
    assert any(m.rect.center.y == noise_y and .60 <= m.score < .80 for m in hits)
    stage.launch()
    assert stage.boost_taps == ([] if toggle == 'off' else [kind])
    assert len(stage.clicks) == 1 and len(stage.records) == 2
    assert stage.records[-1][stage.segment]['job_id'] == 47


@pytest.mark.parametrize('stage', ['qualify', 'main'], indirect=True)
@pytest.mark.parametrize('case', ['other_use', 'same_row', 'straddle', 'missing', 'misaligned'])
def test_weak_hit_never_replaces_a_missing_or_conflicting_control(stage, monkeypatch, case):
    x, y = dict(same_row=(650, 1014), straddle=(617, 1047)).get(case, (617, 960))
    _add_checkbox(stage, monkeypatch, PT, x, y, width=8)
    if case == 'other_use':
        stage.extra = [('使う', 648, y + 2, 40)]
    elif case in ('missing', 'misaligned'):
        stage.missing = PT
        if case == 'misaligned':
            _add_checkbox(stage, monkeypatch, PT, 617, 1011)
    stage.desired['note_boost'] = True
    assert any(.60 <= m.score < .80 for m in stage.ui.tpl(PT).find_all(stage.screenshot(), threshold=.60))
    with pytest.raises(stage.blocked):
        stage.launch()
    assert not stage.boost_taps and not stage.clicks and not stage.records


@pytest.mark.parametrize('stage', ['direct'], indirect=True)
@pytest.mark.parametrize('labels', [False, True])
def test_direct_finals_only_resolves_weak_noise_with_both_use_labels(stage, monkeypatch, labels):
    _add_checkbox(stage, monkeypatch, PT, 617, 960, width=8)
    stage.extra = [('使う', 546, 1015, 40)]
    if labels:
        stage.extra.append(('使う', 634, 1015, 40))
        stage.launch()
        assert len(stage.clicks) == 1 and not stage.boost_taps
    else:
        with pytest.raises(stage.blocked):
            stage.launch()
        assert not stage.boost_taps and not stage.clicks and not stage.records


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
@pytest.mark.parametrize('kind,x', [(NOTE, 522), (PT, 664)])
@pytest.mark.parametrize('initial', [False, True])
def test_footer_hit_cannot_override_the_actual_control(stage, monkeypatch, kind, x, initial):
    stage.quote = '77 → 57'
    _add_checkbox(stage, monkeypatch, kind, x, 1080)
    if initial:
        stage.ticked.add(kind)
    stage.desired['note_boost' if kind == NOTE else 'pt_boost'] = initial
    original = stage.ui.tpl(kind).find_all(stage.screenshot(), threshold=.60)
    assert len(original) == 2
    stage.launch()
    assert not stage.boost_taps and len(stage.clicks) == 1
    assert stage.records[-1][stage.segment]['quoted_ap'] == dict(before=77, after=57, cost=20)


@pytest.mark.parametrize('stage', ['qualify', 'main'], indirect=True)
@pytest.mark.parametrize('kind,x', [(NOTE, 522), (PT, 664)])
@pytest.mark.parametrize('enable', [True, False])
def test_toggle_never_sent_to_a_footer_hit(stage, monkeypatch, kind, x, enable):
    _add_checkbox(stage, monkeypatch, kind, x, 1080)
    if not enable:
        stage.ticked.add(kind)
    stage.desired['note_boost' if kind == NOTE else 'pt_boost'] = enable
    stage.launch()
    assert stage.boost_taps == [kind] and len(stage.clicks) == 1
    assert (kind in stage.ticked) is enable


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
@pytest.mark.parametrize('kind,x', [(NOTE, 522), (PT, 664)])
def test_footer_only_is_never_an_item_even_if_its_score_is_perfect(stage, monkeypatch, kind, x):
    _add_checkbox(stage, monkeypatch, kind, x, 1080)
    stage.missing = kind
    stage.desired['note_boost' if kind == NOTE else 'pt_boost'] = True
    with pytest.raises(stage.blocked):
        stage.launch()
    assert not stage.boost_taps and not stage.clicks and not stage.records


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
@pytest.mark.parametrize('top', [957, 1047])
def test_extra_hit_above_or_straddling_footer_remains_ambiguous(stage, monkeypatch, top):
    _add_checkbox(stage, monkeypatch, PT, 607, top)
    stage.desired['note_boost'] = True
    with pytest.raises(stage.blocked):
        stage.launch()
    assert not stage.boost_taps and not stage.clicks and not stage.records


@pytest.mark.parametrize('stage', ['qualify', 'main'], indirect=True)
@pytest.mark.parametrize('changed', ['vanish', 'move', 'toggle', 'other', 'button', 'dialog'])
def test_guard_refresh_stops_changes_before_the_first_setting_tap(stage, monkeypatch, changed):
    stage.desired['pt_boost'] = True
    _add_checkbox(stage, monkeypatch, PT, 664, 1080)
    original = stage.rt.device.tap

    def guarded(x, y):
        assert (x, y) == (620, 1027)
        if changed == 'vanish':
            stage.missing = PT
        elif changed == 'toggle':
            stage.ticked.add(PT)
        elif changed == 'other':
            stage.ticked.add(NOTE)
        elif changed == 'button':
            stage.missing = NORMAL
        current = stage.rt.screen.shot()
        if changed == 'dialog':
            current.has_dialog = True
        if changed == 'move':
            current.img[1014:1040, 607:637] = np.roll(current.img[1014:1040, 607:637], 3, axis=1)
        original(x, y)

    monkeypatch.setattr(stage.rt.device, 'tap', guarded)
    with pytest.raises(stage.blocked):
        stage.launch()
    assert not stage.boost_taps and not stage.clicks and not stage.records


def test_boost_ui_labels_address_the_correct_nodes_and_default_off():
    options = json.loads(Path('assets/tasks/produce.json').read_bytes())['option']['使用道具']
    assert options['default_case'] == []
    mapping = {case['name']: case['pipeline_override'] for case in options['cases']}
    assert mapping == {'支援强化Pt提升': {'ProduceUsePt': {'enabled': True}},
                       '笔记数量提升': {'ProduceUseNote': {'enabled': True}}}
    pipeline = json.loads(Path('assets/resource/base/pipeline/Produce.json').read_bytes())
    for node, file in (('ProduceUsePt', 'pt'), ('ProduceUseNote', 'note')):
        assert pipeline[node]['enabled'] is False
        assert pipeline[node]['recognition']['param']['template'] == [f'produce/{file}.png']
