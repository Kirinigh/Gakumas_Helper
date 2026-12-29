"""Run the production opening steps against offline page transitions."""

from copy import deepcopy
from types import SimpleNamespace as Obj
from contextlib import nullcontext

import pytest

from agent.route import hiro_hif
from agent.production.runtime import finish, opening
from agent.route.hiro_opening import HiroOpening, at_produce_scenario
from agent.production.vision.ocr import Box
from agent.production.loop.errors import DriveTimeoutError


def test_scenario_picker_respects_saves_and_other_device_dialogs(monkeypatch):
    monkeypatch.setattr(opening.nav, 'find', lambda frame, template: frame.get(template))
    for logo in ('Produce.LogoHajime', 'Produce.LogoNia', 'Produce.LogoHif'):
        assert at_produce_scenario({logo: True})
        assert not at_produce_scenario({logo: True, 'Produce.ButtonResume': True})
        assert not at_produce_scenario({logo: True, 'Produce.BreakProduceDialog.Title': True})


def test_resume_dialog_precedes_the_saved_qualifier_memory(monkeypatch):
    monkeypatch.setattr(opening.nav, 'find', lambda *_: None)
    frame = Obj(texts=[Obj(text='プロデュース再開')])
    assert hiro_hif._resume_entry(finish, frame, Obj(name='DIALOG'), (721, 902, 1100)) is finish.resume_produce
    frame.texts.append(Obj(text='破棄'))
    assert hiro_hif._resume_entry(finish, frame, Obj(name='DIALOG'), (721, 902, 1100)) is None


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
    transaction = HiroOpening(costs={'main': 20}, persist=lambda data: receipts.append(deepcopy(data)), refill=False)
    monkeypatch.setattr(opening.nav, 'find', find)
    monkeypatch.setattr(opening, 'enter_produce', lambda *_a, **_kw: pytest.fail('left the player selection'))
    monkeypatch.setattr(opening, 'idol_selected', lambda frame, chosen: frame is first and chosen == skin)
    monkeypatch.setattr(opening, 'check_main_memory', verify_memory)
    monkeypatch.setattr(hiro_hif, 'hiro_maa_route', lambda *_: nullcontext(rt))
    monkeypatch.setattr(hiro_hif, '_memory_columns', read_memory)
    monkeypatch.setattr(hiro_hif, 'run_hiro_cultivation', run_segment)
    status = hiro_hif.run_hiro_hif_campaign(device, None, skin=skin, enter=enter, play_exam=None,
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
    monkeypatch.setattr(hiro_hif, 'hiro_maa_route', lambda *_: nullcontext(runtime))
    monkeypatch.setattr(opening, 'on_finals_page', lambda frame: frame is landed)
    monkeypatch.setattr(opening, 'on_finals_step1', lambda frame: False)
    monkeypatch.setattr(hiro_hif, '_memory_columns', lambda frame, _: (333, 888, 1211))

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

    monkeypatch.setattr(hiro_hif, 'run_hiro_cultivation', run)
    status = hiro_hif.run_hiro_hif_campaign(None, None, skin='skin', enter=enter, play_exam=None, log=events.append)
    assert status == 0 and flags == [True, False]
    assert [event['memory'] for event in events if event['event'] == 'hiro_hif_selected_qualifier_memory'] == [(333, 888, 1211)]
