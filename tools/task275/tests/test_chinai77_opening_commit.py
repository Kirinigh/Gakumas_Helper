from copy import deepcopy
from types import SimpleNamespace as Obj

import pytest

from agent.route.hiro_opening import HiroOpening
from agent.live_decision.hiro_runtime import hiro_module


@pytest.mark.parametrize('mode', ['qualify', 'main', 'hajime', 'nia'])
@pytest.mark.parametrize('outcome', ['ok', 'unknown', 'wrong_quote'])
def test_ap_start_records_before_and_after_exactly_once(monkeypatch, mode, outcome):
    opening, nav = hiro_module('runtime.opening'), hiro_module('runtime.nav')
    dev_error = hiro_module('devices.base').DeviceError
    blocked = hiro_module('runtime.loop').ResumeBlocked
    calls, records = [], []
    target = (360, 1155)
    price = '41→24' if outcome == 'wrong_quote' else '41→21'
    frame = Obj(texts=[Obj(text=price, rect=Obj(center=Obj(y=1116)))])

    def tap(x, y):
        calls.append((x, y))
        if outcome == 'unknown':
            raise dev_error('outcome unknown')
        assert records[-1][mode]['sdk_success'] is None
        return 17

    rt = Obj(raw_device=Obj(tap=tap), screen=Obj(frame=frame))
    monkeypatch.setattr(opening, '_finals_start', lambda frame: mode == 'main')
    monkeypatch.setattr(opening, '_finals_button', lambda frame: target)
    monkeypatch.setattr(nav, 'find', lambda *args: Obj(rect=Obj(center=target)))
    runner = opening if mode in ('qualify', 'main') else hiro_module(
        'runtime.hajime' if mode == 'hajime' else 'runtime.nia_sample')
    def open_stub(rt, *args, **kw):
        if mode == 'main':
            opening._finals_button(rt.screen.frame)
        else:
            nav.find(rt.screen.frame, 'Produce.Step4.ButtonProduceStart')
        rt.raw_device.tap(*target)

    monkeypatch.setattr(runner, 'new_produce', open_stub)
    transaction = HiroOpening(costs={mode: 20}, persist=lambda receipt: records.append(deepcopy(receipt)), refill=True)
    kwargs = dict(skin='i_card-skin-shro-3-018', difficulty='pro')
    if mode == 'qualify' and outcome == 'ok':
        def missing_formation():
            raise ValueError('未确认实带编成')

        with pytest.raises(blocked, match='未确认实带编成'):
            transaction.enter(rt, mode, before_start=missing_formation, **kwargs)
        assert calls == records == [] and not transaction.starts
    if outcome == 'ok':
        transaction.enter(rt, mode, **kwargs)
        assert records[-1][mode] == dict(quoted_ap=dict(before=41, after=21, cost=20), job_id=17, sdk_success=True)
    elif outcome == 'unknown':
        with pytest.raises(dev_error):
            transaction.enter(rt, mode, **kwargs)
        assert records[-1][mode]['sdk_success'] is None
    else:
        with pytest.raises(blocked, match='quote differs'):
            transaction.enter(rt, mode, **kwargs)
        assert calls == records == []
        return
    with pytest.raises(blocked, match='already submitted'):
        transaction.enter(rt, mode, **kwargs)
    assert calls == [target]
    assert rt.raw_device.tap is tap
