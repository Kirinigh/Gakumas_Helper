"""Package mode cannot opt in to spending resources through the local retry paths."""
from types import SimpleNamespace as NS

import pytest

from agent.route import hiro_cultivation as host
from agent.production.vision import pages
from agent.production.produce import hif


class Stopped(RuntimeError):
    pass


def _stop(area, message):
    raise Stopped(f'{area}: {message}')


def _runtime(monkeypatch, tmp_path, mode, *, package=True, retry=True, failed=False):
    # Keep the real host and policy guard. Only record calls past that boundary.
    calls = []
    advisor = NS(package_mode=package, strict=True, blocked=_stop)
    monkeypatch.setattr(host, 'current_campaign', lambda: advisor)

    def result(self, label, **kwargs):
        calls.append(('result', label, kwargs))
        return False

    def click(self, label, button, texts, **kwargs):
        calls.append(('retry', label, kwargs))
        return 'ticket'

    monkeypatch.setattr(hif.HifCore, 'retry_cap', lambda self: 3)
    monkeypatch.setattr(hif.HifCore, '_retry_if_failed', result)
    monkeypatch.setattr(hif.HifCore, '_click_retry', click)
    rt = NS(clock=lambda: 0., sleep=lambda t: None, interrupts=())
    trace = host._Trace(tmp_path, mode, lambda _: None, None)
    battle, core = host._new_runtime(
        rt, trace, mode=mode, difficulty=None, skin='i_card-skin-kcna-3-014', main_attr=None,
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
    _, battle, core, calls = _runtime(monkeypatch, tmp_path, 'qualify', retry=retry, failed=True)
    battle('qualify-2', None)
    with pytest.raises(Stopped, match='qualify-2.*本机策略包'):
        core._retry_if_failed('qualify-2')
    assert not calls


def test_passing_exam_keeps_result_processing(monkeypatch, tmp_path):
    _, battle, core, calls = _runtime(monkeypatch, tmp_path, 'qualify')
    battle('qualify-1', None)
    assert core._retry_if_failed('qualify-1') is False
    assert calls == [('result', 'qualify-1', {})]


def test_failed_qualifier_retry_only_accepts_the_bound_failed_title(monkeypatch, tmp_path):
    from agent.route import hiro_hif_exam
    from agent.production.vision import hif as results

    _, battle, core, calls = _runtime(monkeypatch, tmp_path, 'qualify', package=False, failed=True)
    readings = {'same': dict(exam=2, passed=False), 'pass': dict(exam=2, passed=True), 'other': dict(exam=1, passed=False)}
    monkeypatch.setattr(results, 'is_hif_result', lambda frame: frame == 'template')
    original = results.is_hif_result
    monkeypatch.setattr(hiro_hif_exam, 'read_qualifier_result', lambda frame, *, title_only: readings.get(frame) if title_only else None)
    battle('qualify-2', None)
    assert core._retry_if_failed('qualify-2') is False
    (kind, label, options), = calls
    assert (kind, label) == ('result', 'qualify-2')
    check = options['is_result']
    assert check('template') and check('same')
    assert not check('other') and not check('pass') and not check('missing')
    assert results.is_hif_result is original and not original('same')


@pytest.mark.parametrize('mode,label', [('qualify', 'qualify-2'), ('main', 'r2')])
def test_previous_advisors_preserve_retry_arguments(monkeypatch, tmp_path, mode, label):
    _, _, core, calls = _runtime(monkeypatch, tmp_path, mode, package=False)
    assert core._click_retry(label, None, [], require_cost=True) == 'ticket'
    assert calls == [('retry', label, {'require_cost': True})]


def test_pinned_hiro_finals_ranking_cannot_open_retry(monkeypatch, tmp_path):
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
