"""Inert replays of the packaged Hiro opening. No SDK, window, game, real account or OCR service."""

import json
from copy import deepcopy
from types import SimpleNamespace as NS
from pathlib import Path

import cv2
import numpy as np
import pytest

from agent.production.paths import root as rule_root
from agent.route.cultivation_opening import CultivationOpening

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
        from agent.production.devices import base
        from agent.production.runtime import loop
        from agent.production.runtime import guard as service_runtime_guard
        from agent.production.runtime import opening as service_runtime_opening

        self.ui = ui
        self.segment = 'qualify' if mode == 'qualify' else 'main'
        self.direct = mode == 'direct'
        self.opening = service_runtime_opening
        self.guard = service_runtime_guard
        self.blocked = loop.ResumeBlocked
        self.device_error = base.DeviceError
        self.clicks, self.records, self.preflight = [], [], []
        self.tiles, self.ticked, self.desired = {}, set(), OFF.copy()
        self.checkboxes = {key: ui.tpl(key).slice_rect for key in (NOTE, PT)}
        self.boost_taps = []
        self.words = []
        self.checkout = CultivationOpening(costs={'qualify': COST, 'main': COST}, persist=self.persist, refill=False)
        if self.segment == 'main':
            self.checkout.starts['qualify'] = dict(sdk_success=True, job_id=5, quoted_ap=dict(before=120, after=100, cost=COST))
        self.rt = loop.Runtime(raw_device=self, classify=lambda _: NS(name='TRANSITION'),
                                                     clock=self.clock, sleep=self.sleep, interrupts=())

    def clock(self):
        return self.now

    def sleep(self, delay):
        self.now += delay

    def text(self, word, x, y, w=75, conf=.99):
        from agent.production.vision import ocr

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
        # The upstream direct finals page has the same step indicator and boost panel.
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
        for key in (STEP, DIRECT if self.direct else NORMAL, NOTE, PT):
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
        self.preflight.append(self.sequence)
        if self.before:
            self.before(self)

    fault_code = ''

    def launch(self, **checks):
        self.checkout.enter(self.rt, self.segment, skin=SKIN, memory=MEMORY if self.segment == 'main' else (),
                            formation_ready=self.verify, formation=self.desired, **checks)


@pytest.fixture
def stage(monkeypatch, request):
    from agent.production.produce import memory_select

    if not (rule_root() / 'assets/pack/ui/templates.json').is_file():
        pytest.skip('optional pinned Hiro templates absent')
    from agent.production.vision import ui_templates as ui
    rig = Stage(ui, request.param)
    opening = rig.opening
    # Begin at the actual Step 4 / post-qualifier confirmation boundary. Earlier
    # formation screens and every native input endpoint remain out of scope.
    monkeypatch.setattr(opening, 'enter_produce', lambda *a, **kw: 'new')
    monkeypatch.setattr(opening, 'select_hif', lambda *a, **kw: None)
    monkeypatch.setattr(opening, 'choose_mode', lambda *a, **kw: True)
    for op in ('step1', 'step2', 'step3'):
        monkeypatch.setattr(opening, op, lambda *a, **kw: None)
    from agent.production.vision import ocr
    from agent.production.runtime import frame, guard
    for module in (frame, guard, ocr):
        monkeypatch.setattr(module, 'screen_texts', lambda *a, **kw: list(rig.words))
    monkeypatch.setattr(memory_select, 'select_memory',
                        lambda *a, **kw: pytest.fail('wrong memory would trigger selection'))
    yield rig


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
@pytest.mark.parametrize('hold,shift', [(0., 0), (4.3, 0), (0., 3)])
def test_original_opening_hands_off_once_despite_delayed_or_offset_button(stage, hold, shift):
    stage.hold, stage.shift = hold, shift
    stage.launch()
    assert len(stage.clicks) == 1 and stage.paid is not None and stage.now - stage.paid > hold
    assert len(stage.preflight) == int(stage.segment == "qualify") and len(stage.records) == 2
    before, after = [r[stage.segment] for r in stage.records]
    assert before == dict(quoted_ap=dict(before=100, after=80, cost=20), job_id=None, sdk_success=None)
    assert after == dict(before, job_id=47, sdk_success=True)
    assert stage.words[0].text == '1日目'


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
@pytest.mark.parametrize('condition', ['missing_note', 'missing_pt', 'no_quote', 'wrong_quote', 'disabled'])
def test_only_a_known_overcharge_blocks_a_recognised_start(stage, condition):
    if condition.startswith('missing'):
        stage.missing = NOTE if condition == 'missing_note' else PT
    elif condition == 'disabled':
        stage.disabled = True
    else:
        stage.quote = '' if condition == 'no_quote' else '100→70'
    if condition == 'wrong_quote':
        with pytest.raises(stage.blocked, match='AP'):
            stage.launch()
        assert stage.clicks == stage.records == []
        return
    stage.launch()
    assert len(stage.clicks) == 1 and len(stage.records) == 2
    assert (stage.records[-1][stage.segment]['quoted_ap'] is None) == (condition == 'no_quote')


@pytest.mark.parametrize('stage', ['qualify'], indirect=True)
def test_price_after_formation_is_the_one_observed_at_dispatch(stage):
    stage.before = lambda rig: setattr(rig, 'quote', '100→40')
    with pytest.raises(stage.blocked, match='AP'):
        stage.launch()
    assert not stage.clicks and not stage.records


@pytest.mark.parametrize('stage', ['direct'], indirect=True)
def test_disappearing_finals_after_memory_does_not_imply_charged_start(stage):
    def vanish(rig):
        if rig.sequence >= 4:
            rig.missing = DIRECT

    stage.fault = vanish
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
        if rig.sequence >= 4:
            rig.quote = '81→61'

    stage.fault = change
    stage.launch()
    assert len(stage.clicks) == 1
    assert stage.records[-1][stage.segment]['quoted_ap'] == dict(before=81, after=61, cost=20)


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
@pytest.mark.parametrize('fault', ['slow_write', 'changed_frame', 'cancelled'])
def test_pending_write_honours_cancellation_without_a_second_clock_limit(stage, monkeypatch, fault):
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
    if fault == 'cancelled':
        with pytest.raises(stage.blocked, match='cancelled'):
            stage.launch()
        assert not stage.clicks and stage.records[-1][stage.segment]['sdk_success'] is None
    else:
        stage.launch()
        assert len(stage.clicks) == 1 and stage.records[-1][stage.segment]['sdk_success'] is True


@pytest.mark.parametrize('stage', ['qualify'], indirect=True)
def test_slow_formation_is_completed_once_before_the_start_page(stage):
    stage.before = lambda rig: rig.sleep(12.)
    stage.launch()
    assert stage.paid > 12. and len(stage.clicks) == 1 and len(stage.preflight) == 1


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
def test_unchanged_screen_never_causes_a_second_payment(stage, monkeypatch):
    attempted = []
    stage.rt.device.on_tap = lambda *p: attempted.append(p)
    monkeypatch.setattr(stage.opening, 'STEP_TIMEOUT', 3.)
    stage.hold = 30.
    with pytest.raises(stage.blocked, match='没完成'):
        stage.launch()
    assert len(attempted) == len(stage.clicks) == 1 and stage.records[-1][stage.segment]['sdk_success'] is True
    with pytest.raises(stage.blocked):
        stage.launch()
    assert len(stage.clicks) == 1


@pytest.mark.parametrize('stage', ['qualify', 'main'], indirect=True)
def test_title_ocr_does_not_override_the_selected_segment(stage):
    stage.header = '２．開始確認' if stage.segment == 'qualify' else '４．開始確認'
    stage.launch()
    assert len(stage.clicks) == 1 and stage.records[-1][stage.segment]['job_id'] == 47


@pytest.mark.parametrize('stage', ['main', 'direct'], indirect=True)
def test_upstream_memory_match_does_not_require_a_second_column_read(stage):
    stage.memory = tuple(reversed(MEMORY))
    stage.launch()
    assert len(stage.clicks) == 1 and stage.records[-1]['main']['job_id'] == 47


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
    with pytest.raises(stage.blocked, match='有效.*回执'):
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
    ([('100→80', 310, 1102, 90, .21)], True),
    ([('100→80', 10, 1102, 90)], False),
    ([('100→', 260, 1101, 62), ('80', 334, 1175, 50)], False),
    ([('100', 260, 1101, 62), ('80', 334, 1102, 50)], False),
    ([('100→80', 280, 1101, 80), ('75→55', 395, 1101, 80)], False),
])
def test_ocr_fragments_are_for_accounting_only(stage, parts, valid):
    stage.quote = ''
    stage.extra = parts
    stage.launch()
    assert len(stage.clicks) == 1 and len(stage.records) == 2
    expected = dict(before=100, after=80, cost=20) if valid else None
    assert stage.records[-1]['qualify']['quoted_ap'] == expected


@pytest.mark.parametrize('stage', ['main', 'direct'], indirect=True)
@pytest.mark.parametrize('case', ['overlap', 'separate', 'conflict', 'wrong_column'])
def test_extra_memory_digits_do_not_veto_an_upstream_match(stage, case):
    stage.extra = [('1771' if case == 'conflict' else MEMORY[0],
                    480 if case == 'wrong_column' else 367, 506 if case == 'separate' else 485, 75)]
    stage.launch()
    assert len(stage.clicks) == 1 and len(stage.records) == 2
    assert stage.records[-1]['main']['job_id'] == 47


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
def test_direct_page_uses_the_same_boost_controls_as_step_four(stage):
    stage.ticked = {NOTE}
    stage.launch()
    assert stage.boost_taps == [NOTE] and len(stage.clicks) == 1 and not stage.ticked


@pytest.mark.parametrize('stage', ['qualify'], indirect=True)
@pytest.mark.parametrize('cost', [0, 21, 30])
def test_uses_actual_tariff_instead_of_hard_coded_twenty(stage, cost):
    stage.checkout.costs['qualify'] = cost
    stage.quote = f'100→{100 - cost}'
    stage.launch()
    assert len(stage.clicks) == 1 and stage.records[-1]['qualify']['quoted_ap']['cost'] == cost


@pytest.mark.parametrize('stage', ['main', 'direct'], indirect=True)
@pytest.mark.parametrize('has_prior', [False, True])
def test_finals_use_actual_save_and_never_resend_qualification(stage, has_prior):
    if has_prior:
        stage.checkout.starts['qualify']['sdk_success'] = None
    else:
        stage.checkout.starts.clear()
    before = deepcopy(stage.checkout.starts.get('qualify'))
    stage.launch()
    assert len(stage.clicks) == 1 and stage.checkout.starts.get('qualify') == before
    assert stage.records[-1]['main']['job_id'] == 47


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
@pytest.mark.parametrize('already_sent', [True, False])
def test_insufficient_ap_interrupt_before_or_after_dispatch_never_refills(stage, already_sent):
    def marker(rig):
        if not already_sent or rig.paid is not None:
            rig.marker = 'Produce.TextAPInsufficient'

    stage.fault = marker
    if already_sent and stage.direct:
        # The refusal must still be on the confirmation page. The day-one
        # screenshot tests a different outcome with the same stale template.
        stage.hold = 10.
        # The chained finals can acknowledge an AP refusal, but this marker
        # alone supplies no shortfall. Keep the one start and never refill.
        with pytest.raises(stage.blocked, match='尚未核实缺口或开始回执'):
            stage.launch()
        assert stage.checkout.starts['main']['sdk_success'] is True
    elif already_sent:
        stage.launch()
    else:
        with pytest.raises(stage.blocked, match='体力'):
            stage.launch()
    assert len(stage.clicks) == int(already_sent) and not stage.boost_taps
    assert len(stage.records) == 2 * int(already_sent)


@pytest.mark.parametrize('stage', ['direct'], indirect=True)
def test_first_day_after_finals_start_takes_precedence_over_a_stale_marker(stage):
    def marker(rig):
        if rig.paid is not None:
            rig.marker = 'Produce.TextAPInsufficient'

    stage.fault = marker
    stage.launch()
    assert [word.text for word in stage.words] == ['1日目']
    assert stage.checkout.starts['main']['sdk_success'] is True
    assert len(stage.records) == 2 and len(stage.clicks) == 1 and not stage.boost_taps


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
def test_temporarily_missing_button_may_settle_before_one_dispatch(stage):
    def wait(rig):
        if 4 <= rig.sequence < 7:
            rig.missing = DIRECT if rig.direct else NORMAL
        else:
            rig.missing = ''

    stage.fault = wait
    stage.launch()
    assert stage.sequence >= 7 and len(stage.clicks) == 1


@pytest.mark.parametrize('stage', ['direct'], indirect=True)
def test_already_started_save_has_no_fabricated_ap_receipt(stage, monkeypatch):
    monkeypatch.setattr(stage.opening, 'new_produce', lambda *a, **kw: None)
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
def test_start_follows_both_standard_skip_controls_independently(stage, monkeypatch):
    find, dispatch = stage.opening.nav.find, stage.tap
    radio, confirm = (215, 815), (360, 933)
    prompt = []

    def locate(frame, name, **kwargs):
        if stage.paid is not None:
            if name == 'Produce.RadioTextSkipCommu':
                return NS(rect=NS(center=radio)) if len(prompt) < 4 else None
            if name == 'Common.ButtonConfirmNoIcon' and len(prompt) < 5:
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
    assert [point for point, _ in prompt] == [radio, confirm, radio, confirm, confirm]
    assert prompt[0][1] == prompt[1][1] < prompt[2][1] == prompt[3][1]
    assert len(stage.clicks) == 1 and len(stage.records) == 2
    assert stage.records[-1][stage.segment]['job_id'] == 47


@pytest.mark.parametrize('stage', ['main', 'direct'], indirect=True)
def test_reject_known_wrong_finals_idol_before_receipt(stage):
    frames = []

    def reject(frame):
        frames.append(stage.sequence)
        assert frame is stage.rt.screen.frame and not stage.preflight
        raise ValueError('different idol')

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
    stage.launch()
    assert stage.boost_taps == [NOTE] and len(stage.clicks) == 1


@pytest.mark.parametrize('stage', ['direct'], indirect=True)
@pytest.mark.parametrize('labels', [False, True])
def test_direct_finals_uses_each_label_independently(stage, monkeypatch, labels):
    _add_checkbox(stage, monkeypatch, PT, 617, 960, width=8)
    stage.desired['pt_boost'] = True
    screenshot = stage.screenshot

    def read():
        image = screenshot()
        if not labels:
            stage.words = [row for row in stage.words if row.text != '使う' or row.rect.center.x < 620]
        return image

    monkeypatch.setattr(stage, 'screenshot', read)
    stage.launch()
    assert stage.boost_taps == ([PT] if labels else [])
    assert len(stage.clicks) == 1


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
    stage.launch()
    assert not stage.boost_taps and len(stage.clicks) == 1


@pytest.mark.parametrize('stage', ['qualify', 'main', 'direct'], indirect=True)
@pytest.mark.parametrize('top', [957, 1047])
def test_off_label_hit_does_not_block_the_other_boost(stage, monkeypatch, top):
    _add_checkbox(stage, monkeypatch, PT, 607, top)
    stage.desired['note_boost'] = True
    stage.launch()
    assert stage.boost_taps == [NOTE] and len(stage.clicks) == 1


@pytest.mark.parametrize('stage', ['qualify', 'main'], indirect=True)
@pytest.mark.parametrize('changed', ['vanish', 'move', 'toggle', 'other', 'button', 'dialog'])
def test_guard_refresh_only_skips_a_changed_target(stage, monkeypatch, changed):
    stage.desired['pt_boost'] = True
    _add_checkbox(stage, monkeypatch, PT, 664, 1080)
    original = stage.rt.device.tap

    def guarded(x, y):
        if changed == 'other' and stage.boost_taps:
            assert stage.boost_taps == [PT] and NOTE in stage.ticked
            return original(x, y)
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
    if changed == 'button':
        with pytest.raises(stage.blocked, match='没完成'):
            stage.launch()
        assert stage.boost_taps == [PT] and not stage.clicks and not stage.records
    else:
        stage.launch()
        assert stage.boost_taps == ([PT, NOTE] if changed == 'other' else [])
        assert NOTE not in stage.ticked and len(stage.clicks) == 1


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
def test_boost_uses_own_label_without_pair_geometry(stage):
    stage.checkboxes[NOTE] = (510, 969, 27, 26)
    stage.desired.update(note_boost=True, pt_boost=True)
    stage.launch()
    assert stage.boost_taps == [NOTE, PT] and len(stage.clicks) == 1


@pytest.mark.parametrize('stage', ['qualify', 'direct'], indirect=True)
def test_unknown_box_does_not_toggle_or_gate_start(stage, monkeypatch):
    stage.desired['note_boost'] = True
    monkeypatch.setattr(stage.ui, 'checkbox_checked', lambda *args: None)
    stage.launch()
    assert stage.boost_taps == [] and len(stage.clicks) == 1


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
