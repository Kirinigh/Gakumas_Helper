"""Run the production opening steps against offline page transitions."""

from copy import deepcopy
from types import SimpleNamespace as Obj
from contextlib import nullcontext

import numpy as np
import pytest

from agent.route import hif_campaign
from agent.production.runtime import finish, opening
from agent.production.vision.ocr import Box
from agent.production.loop.errors import DriveTimeoutError
from agent.route.cultivation_opening import CultivationOpening, at_produce_scenario


@pytest.mark.parametrize('label,expected', [
    ('27121668', (1108, 2712, 1668)), ('2712891', (1108, 2712, 891)), ('missing', None), ('conflict', None), ('timeout', None),
])
def test_auto_finals_columns_use_same_frame_for_merged_attributes(monkeypatch, label, expected):
    from agent.production.vision import ocr

    pixels = np.zeros((1280, 720, 3), dtype=np.uint8)
    pixels[479:507, 470:490] = (255, 40, 0)
    pixels[479:507, 590:610] = (0, 150, 255)
    texts = [ocr.Text('↓1108', Box(349, 479, 461, 508)), ocr.Text(label, Box(458, 480, 700, 508)),
             ocr.Text('60.5%', Box(477, 513, 563, 535))]
    if label == 'conflict':
        texts.append(ocr.Text('1109', Box(349, 479, 461, 508)))
    seen = []

    def digits(crop, **_):
        seen.append(crop.shape[1])
        assert crop.shape[0] == 70 and not crop.any()
        if label == 'timeout':
            raise TimeoutError
        return '2712' if crop.shape[1] == 180 else '' if label == 'missing' else '891' if label == '2712891' else '1668'

    monkeypatch.setattr(ocr, 'ocr_line', digits)
    frame = Obj(img=pixels, texts=texts)
    assert hif_campaign._memory_columns(frame, ()) == expected
    assert seen == [180, 190]
    # Existing expected-memory selection keeps its own verification and never consults the automatic reader.
    assert hif_campaign._memory_columns(frame, ('1108', '2712', '1668')) is None
    assert len(seen) == 2


@pytest.mark.parametrize('complete', [True, False])
def test_main_receipt_retains_observed_stats_without_prescribing_a_future_selection(monkeypatch, complete):
    from agent.production.vision.ocr import Text

    button = (360, 1078)
    frame = Obj(img=None, texts=[Text(str(n), Box(x-18, 482, x+18, 502))
                                 for n, x in zip((1108, 2712, 1668), (400, 525, 640), strict=True)])
    if not complete:
        frame.texts.pop()
    frame.texts.append(Text('55→35', Box(300, 1110, 420, 1130)))
    saved, taps = [], []
    device = Obj()
    rt = Obj(screen=Obj(frame=frame, shot=pytest.fail), raw_device=device, device=device)

    def prepare(rt, mode, **options):
        assert mode == 'main' and options['expect_memory'] == ()
        opening._handlers.get().charge(*button, dispatch=lambda *xy: taps.append(xy) or 18)

    monkeypatch.setattr(opening, 'new_produce', prepare)
    monkeypatch.setattr(opening, '_finals_start', lambda _: True)
    monkeypatch.setattr(opening, '_finals_button', lambda _: button)
    monkeypatch.setattr(opening.nav, 'find', lambda *_: None)
    monkeypatch.setattr(opening, 'check_arena_assist', lambda *_: None)
    tx = CultivationOpening(costs={'main': 20}, persist=lambda d: saved.append(deepcopy(d['main'])), refill=False)
    tx.enter(rt, 'main', skin='skin', verify_idol=lambda _: 'idol')
    assert taps == [button]
    assert [item['sdk_success'] for item in saved] == [None, True]
    assert all(item.get('selected_memory') == (dict(Vo=1108, Da=2712, Vi=1668) if complete else None) for item in saved)
    assert saved[-1]['quoted_ap'] == dict(before=55, after=35, cost=20)


def test_scenario_picker_respects_saves_and_other_device_dialogs(monkeypatch):
    monkeypatch.setattr(opening.nav, 'find', lambda frame, template: frame.get(template))
    for logo in ('Produce.LogoHajime', 'Produce.LogoNia', 'Produce.LogoHif'):
        assert at_produce_scenario({logo: True})
        assert not at_produce_scenario({logo: True, 'Produce.ButtonResume': True})
        assert not at_produce_scenario({logo: True, 'Produce.BreakProduceDialog.Title': True})


def test_resume_dialog_precedes_the_saved_qualifier_memory(monkeypatch):
    monkeypatch.setattr(opening.nav, 'find', lambda *_: None)
    frame = Obj(texts=[Obj(text='プロデュース再開')])
    assert hif_campaign._resume_entry(finish, frame, Obj(name='DIALOG'), (721, 902, 1100)) is finish.resume_produce
    frame.texts.append(Obj(text='破棄'))
    assert hif_campaign._resume_entry(finish, frame, Obj(name='DIALOG'), (721, 902, 1100)) is None


@pytest.mark.parametrize('source', ['saved', 'selected', 'unread', 'submitted', 'delayed'])
def test_finals_first_step_keeps_the_idol_memory_and_single_charge(monkeypatch, source):
    skin = 'i_card-skin-shro-3-018'
    memory = (2222, 837, 1591)
    button = (360, 1078)
    first = Obj(img='step1', texts=[Obj(text='選抜試験メモリー', rect=Obj(center=Obj(y=200)))],
                matches={'Produce.TextStepIndicator1', 'Produce.Step1.ButtonNext'})
    confirm = Obj(img='confirm', texts=[Obj(text='80→60', rect=Box(300, 1110, 420, 1130))],
                  matches={opening.FINALS_START_BUTTON})
    started = Obj(img='action', texts=[], matches=set())
    screen = Obj(frame=first)
    screen.shot = lambda: screen.frame
    taps, reads, checks, receipts, events = [], [], [], [], []

    def find(frame, name):
        if name in frame.matches:
            return Obj(rect=Obj(center=button))

    def tap(x, y):
        assert (x, y) == button
        taps.append(screen.frame.img)
        if screen.frame is first:
            screen.frame = confirm
        else:
            assert receipts[-1]['main']['sdk_success'] is None
            if source != 'delayed':
                screen.frame = started
        return 31

    def drive(step, *args, **kwargs):
        for _ in range(4):
            result = step(screen.shot())
            if result is not None:
                return result
        raise DriveTimeoutError('Opening did not advance')

    def read_memory(*_):
        assert screen.frame is confirm
        reads.append('confirmed')
        return None if source == 'unread' else memory

    def verify_memory(runtime, expected):
        assert runtime.screen.frame is confirm
        checks.append(expected)

    def enter(runtime, segment, expected):
        assert segment == 'main'
        transaction.enter(runtime, segment, skin=skin, memory=expected)

    def run_segment(*args, mode, enter, **kwargs):
        assert mode == 'main' and enter is not None
        enter(rt)

    device = Obj(tap=tap)
    rt = Obj(screen=screen, raw_device=device, device=device, drive=drive, sleep=lambda _: None,
             clock=lambda: 0., tick=lambda: (screen.shot(), None),
             classify=lambda img: Obj(name='ACTION_SELECT' if img == 'action' else 'unknown'))
    transaction = CultivationOpening(costs={'main': 20}, persist=lambda data: receipts.append(deepcopy(data)), refill=False)
    monkeypatch.setattr(opening.nav, 'find', find)
    monkeypatch.setattr(opening, 'enter_produce', lambda *_a, **_kw: pytest.fail('left the player selection'))
    monkeypatch.setattr(opening, 'idol_selected', lambda frame, chosen: frame is first and chosen == skin)
    monkeypatch.setattr(opening, 'check_main_memory', verify_memory)
    monkeypatch.setattr(hif_campaign, 'maa_route', lambda *_: nullcontext(rt))
    monkeypatch.setattr(hif_campaign, '_memory_columns', read_memory)
    monkeypatch.setattr(hif_campaign, 'run_cultivation_segment', run_segment)
    status = hif_campaign.run_hif_campaign(device, None, skin=skin, enter=enter, play_exam=None,
        log=events.append, resume_qualifier=True, standalone_memory=memory if source == 'saved' else None,
        opening_submitted=lambda mode: source == 'submitted' and mode == 'main')

    assert opening.check_main_memory is verify_memory
    assert status == (3 if source in ('submitted', 'delayed') else 0)
    assert reads == ([] if source in ('saved', 'submitted') else ['confirmed'])
    if source == 'submitted':
        assert taps == []
        assert checks == receipts == []
    else:
        assert taps == ['step1', 'confirm']
        assert checks == ([tuple(map(str, memory))] if source == 'saved' else [])
        assert len(receipts) == 2
        assert receipts[-1]['main'] == dict(quoted_ap=dict(before=80, after=60, cost=20), job_id=31, sdk_success=True)


def test_chained_landing_is_consumed_once_even_when_title_interrupts_setup(monkeypatch):
    from agent.production.loop.date_change import DateChanged

    landed, after_title = Obj(), Obj()
    flags, events = [], []
    frames = iter([landed, after_title])
    runtime = Obj(screen=Obj(shot=lambda: next(frames)), clock=lambda: 0.)
    monkeypatch.setattr(hif_campaign, 'maa_route', lambda *_: nullcontext(runtime))
    monkeypatch.setattr(opening, 'on_finals_page', lambda frame: frame is landed)
    monkeypatch.setattr(opening, 'on_finals_step1', lambda frame: False)
    monkeypatch.setattr(hif_campaign, '_memory_columns', lambda frame, _: (333, 888, 1211))

    def enter(rt, mode, expected):
        assert mode == 'main' and not expected
        flags.append(opening.at_finals_entry(rt))
        if len(flags) == 1:
            raise DateChanged('title before AP')

    def run(*args, mode, enter, **options):
        if mode == 'main':
            with pytest.raises(DateChanged):
                enter(runtime)
            enter(runtime)

    monkeypatch.setattr(hif_campaign, 'run_cultivation_segment', run)
    status = hif_campaign.run_hif_campaign(None, None, skin='skin', enter=enter, play_exam=None, log=events.append)
    assert status == 0 and flags == [True, False]
    assert [event['memory'] for event in events if event['event'] == 'hiro_hif_selected_qualifier_memory'] == [(333, 888, 1211)]
