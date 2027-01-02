from copy import deepcopy
from types import SimpleNamespace as Obj

import pytest

from agent.production.vision import ocr
from agent.production.runtime import nav, guard, opening
from agent.production.loop.errors import ResumeBlocked
from agent.production.devices.base import DeviceError
from agent.route.cultivation_opening import CultivationOpening


@pytest.mark.parametrize('mode', ['qualify', 'main', 'hajime', 'nia'])
@pytest.mark.parametrize('outcome', ['ok', 'discount', 'unknown', 'overcharge'])
def test_ap_start_records_before_and_after_exactly_once(monkeypatch, mode, outcome):
    calls, records = [], []
    target = (360, 1155)
    after = {'discount': 24, 'overcharge': 20}.get(outcome, 21)
    frame = Obj(texts=[ocr.Text(f'41→{after}', ocr.Box(290, 1108, 398, 1124))], has_dialog=False)
    started = Obj(texts=[], img='started')
    now = 0.
    screen = Obj(frame=frame, clock=lambda: now)

    def sleep(delay):
        nonlocal now
        now += delay

    def drive(step, *args, **kwargs):
        screen.frame, frame.t = frame, now
        result = step(frame)
        assert result is None
        screen.frame = started
        return step(started)

    def tap(x, y):
        calls.append((x, y))
        assert records[-1][mode]['sdk_success'] is None
        if outcome == 'unknown':
            raise DeviceError('outcome unknown')
        return 17

    raw = Obj(name='offline', tap=tap)
    rt = Obj(raw_device=raw, device=guard.GuardedDevice(raw, screen), screen=screen, drive=drive,
             clock=screen.clock, sleep=sleep, tick=lambda: (started, None), classify=lambda _: Obj(name='ACTION_SELECT'))
    monkeypatch.setattr(guard, 'word_at', lambda *_: '本戦へ' if mode == 'main' else 'プロデュース開始')
    monkeypatch.setattr(opening, '_finals_start', lambda current: current is frame and mode == 'main')
    monkeypatch.setattr(opening, '_finals_button', lambda frame: target)
    monkeypatch.setattr(nav, 'find', lambda current, name, **kwargs: Obj(rect=Obj(center=target))
                        if current is frame and name == 'Produce.Step4.ButtonProduceStart' else None)

    # All four scenarios share new_produce. Stub only the pre-charge navigation,
    # leaving the actual start buttons, guarded dispatch and receipt binding intact.
    def arrive(runtime, selected_mode, *args):
        assert runtime is rt and selected_mode == mode

    def prepared(runtime, stage, **kwargs):
        assert stage == ('main' if mode == 'main' else 'qualify')
        return stage == 'main' and opening._press_finals_start(runtime)

    monkeypatch.setattr(opening, '_scenario', arrive)
    monkeypatch.setattr(opening, '_hif', arrive)
    monkeypatch.setattr(opening, 'prepare', prepared)
    transaction = CultivationOpening(costs={mode: 20}, persist=lambda receipt: records.append(deepcopy(receipt)), refill=True)
    kwargs = dict(skin='i_card-skin-shro-3-018', difficulty='pro')
    if mode == 'qualify' and outcome == 'ok':
        def missing_formation(current):
            assert current is frame
            raise ValueError('未确认实带编成')

        with pytest.raises(ResumeBlocked, match='未确认实带编成'):
            transaction.enter(rt, mode, verify_idol=missing_formation, **kwargs)
        assert calls == records == [] and not transaction.starts
    if outcome in ('ok', 'discount'):
        transaction.enter(rt, mode, **kwargs)
        assert records[-1][mode] == dict(quoted_ap=dict(before=41, after=after, cost=41-after), job_id=17, sdk_success=True)
    elif outcome == 'unknown':
        with pytest.raises(DeviceError):
            transaction.enter(rt, mode, **kwargs)
        assert records[-1][mode]['sdk_success'] is None
    else:
        with pytest.raises(ResumeBlocked, match='AP 超过'):
            transaction.enter(rt, mode, **kwargs)
        assert calls == records == []
        return
    with pytest.raises(ResumeBlocked, match='already submitted'):
        transaction.enter(rt, mode, **kwargs)
    assert calls == [target]
    assert len(records) == (2 if outcome in ('ok', 'discount') else 1)
    assert rt.raw_device.tap is tap
