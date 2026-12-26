"""Package mode cannot opt in to spending resources through Hiro's retry paths."""
from types import SimpleNamespace as NS

import pytest

from agent.route import hiro_cultivation as host


class Stopped(RuntimeError):
    pass


def _stop(area, message):
    raise Stopped(f'{area}: {message}')


def _runtime(monkeypatch, tmp_path, mode, *, package=True, retry=True, failed=False):
    # The runtime and its callback are real. No screens, OCR, controllers or credential
    # stores are available to the synthetic parent.
    calls = []
    advisor = NS(package_mode=package, strict=True, blocked=_stop)
    monkeypatch.setattr(host, 'current_campaign', lambda: advisor)

    class Parent:
        def __init__(self, **kwargs):
            self.deciders = NS(decide=None)

        def retry_cap(self):
            return 3

        def _retry_if_failed(self, label, **kwargs):
            calls.append(('result', label, kwargs))
            return False

        def _click_retry(self, label, button, texts, **kwargs):
            calls.append(('retry', label, kwargs))
            return 'ticket'

    def session(trace, **kwargs):
        return NS(state=NS(exam_session=NS(label=None)))

    modules = {
        'runtime.play': NS(advance=None, IDLE_STOP_S=10),
        'runtime.nia_sample': NS(),
        'produce.hif': NS(HifCore=Parent),
        'loop.session': NS(Session=session),
        'produce.handlers': NS(make_handlers=lambda core: {}),
        'loop.landscape': NS(LandscapeGuard=NS),
        'runtime.loop': NS(),
        'runtime.nav': NS(),
        'vision.pages': NS(),
        'vision.hif': NS(is_hif_result=None),
    }
    monkeypatch.setattr(host, 'hiro_module', modules.__getitem__)
    rt = NS(clock=lambda: 0., sleep=lambda t: None)
    trace = host._Trace(tmp_path, mode, lambda _: None, None)
    battle, core = host._new_runtime(
        rt, trace, mode=mode, difficulty=None, skin='fixture', main_attr=None,
        play_exam=lambda *a: NS(score=123, failed=failed), fallback=None, log=lambda _: None,
        retry=retry, reward_policy='hiro',
    )
    return rt, battle, core, calls


@pytest.mark.parametrize('mode,label', [('qualify', 'qualify-1'), ('qualify', 'qualify-3'), ('main', 'r2')])
@pytest.mark.parametrize('text', ['', '無料', 'チケット', 'ジュエル'])
def test_result_hint_never_authorizes_package_retry(monkeypatch, tmp_path, mode, label, text):
    _, _, core, calls = _runtime(monkeypatch, tmp_path, mode)
    with pytest.raises(Stopped, match=label + '.*本机策略包'):
        core._click_retry(label, object(), [NS(text=text)], free_only=True, require_cost=True)
    assert not calls


@pytest.mark.parametrize('retry', [False, True])
def test_failed_selection_pauses_before_searching_for_any_button(monkeypatch, tmp_path, retry):
    rt, battle, core, calls = _runtime(monkeypatch, tmp_path, 'qualify', retry=retry, failed=True)
    battle(None, 'qualify-2', None, None, session=rt.session, advisor=None)
    with pytest.raises(Stopped, match='qualify-2.*本机策略包'):
        core._retry_if_failed('qualify-2')
    assert not calls


def test_passing_exam_keeps_result_processing(monkeypatch, tmp_path):
    rt, battle, core, calls = _runtime(monkeypatch, tmp_path, 'qualify')
    battle(None, 'qualify-1', None, None, session=rt.session, advisor=None)
    assert core._retry_if_failed('qualify-1') is False
    assert calls == [('result', 'qualify-1', {})]


@pytest.mark.parametrize('mode,label', [('qualify', 'qualify-2'), ('main', 'r2')])
def test_previous_advisors_preserve_retry_arguments(monkeypatch, tmp_path, mode, label):
    _, _, core, calls = _runtime(monkeypatch, tmp_path, mode, package=False)
    assert core._click_retry(label, None, [], require_cost=True) == 'ticket'
    assert calls == [('retry', label, {'require_cost': True})]


def test_pinned_hiro_finals_ranking_cannot_open_retry(monkeypatch, tmp_path):
    from agent.live_decision.hiro_runtime import hiro_runtime_root

    if not (hiro_runtime_root() / 'src/hiro/produce/hif.py').is_file():
        pytest.skip('optional local Hiro source is absent')
    hif = host.hiro_module('produce.hif')
    pages = host.hiro_module('vision.pages')
    trace = host._Trace(tmp_path, 'main', lambda _: None, None)
    rt = NS(clock=lambda: 0., sleep=lambda _: None)
    _, core = host._new_runtime(rt, trace, mode='main', difficulty=None, skin='i_card-skin-kcna-3-014',
                                main_attr=None, play_exam=None, fallback=None, log=lambda _: None, retry=True, reward_policy='hiro')
    monkeypatch.setattr(host, 'current_campaign', lambda: NS(package_mode=True, blocked=_stop))
    monkeypatch.setattr(core, '_handoff_retry', lambda label: False)
    monkeypatch.setattr(hif, 'device', NS(click=lambda *a: pytest.fail('unexpected input')))
    button = NS(text='再挑戦', rect=NS(center=NS(y=1111)))
    monkeypatch.setattr(hif, 'screen_texts', lambda image: [button])
    fields = dict(kind='final', score=100, rank=1)
    monkeypatch.setattr(pages, 'classify_page', lambda img: ('HIF_FINALS_RANKING', fields))
    assert core._finals_retry(None, 'r2') is False
    fields.update(rank=2, outcome='敗退')
    with pytest.raises(Stopped, match='r2.*本机策略包'):
        core._finals_retry(None, 'r2')
