"""HIF retry uses the actual result of the current exam."""
from types import SimpleNamespace as NS

import pytest

from agent.route import cultivation_run as host
from agent.production.produce import hif


class Stopped(RuntimeError):
    pass


def _stop(area, message):
    raise Stopped(f'{area}: {message}')


def _runtime(monkeypatch, tmp_path, mode, *, retry=True, failed=False, accept_defeat=False):
    # Keep the real host and policy guard. Only record calls past that boundary.
    calls = []
    advisor = NS(strict=True, blocked=_stop)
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
    rt = NS(clock=lambda: 0., sleep=lambda t: None, interrupts=(), raw_device=NS(accept_hif_defeat=accept_defeat))
    trace = host._Trace(tmp_path, mode, lambda _: None, None)
    battle, core = host._new_runtime(
        rt, trace, mode=mode, difficulty=None, skin='i_card-skin-kcna-3-014', main_attr=None,
        play_exam=lambda *a: NS(score=123, failed=failed), fallback=None, log=lambda _: None,
        retry=retry, reward_policy='hiro',
    )
    return rt, battle, core, calls


def test_passing_exam_keeps_result_processing(monkeypatch, tmp_path):
    _, battle, core, calls = _runtime(monkeypatch, tmp_path, 'qualify')
    battle('qualify-1', None)
    assert core._retry_if_failed('qualify-1') is False
    assert calls == [('result', 'qualify-1', {})]


def test_failed_qualifier_retry_only_accepts_the_bound_failed_title(monkeypatch, tmp_path):
    from agent.route import hif_exam
    from agent.production.vision import hif as results

    _, battle, core, calls = _runtime(monkeypatch, tmp_path, 'qualify', failed=True)
    readings = {'same': dict(exam=2, passed=False), 'pass': dict(exam=2, passed=True), 'other': dict(exam=1, passed=False)}
    monkeypatch.setattr(results, 'is_hif_result', lambda frame: frame == 'template')
    original = results.is_hif_result
    monkeypatch.setattr(hif_exam, 'read_qualifier_result', lambda frame, *, title_only: readings.get(frame) if title_only else None)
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
    _, _, core, calls = _runtime(monkeypatch, tmp_path, mode)
    assert core._click_retry(label, None, [], require_cost=True) == 'ticket'
    assert calls == [('retry', label, {'require_cost': True})]
