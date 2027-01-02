"""HIF final, from a freshly selected qualifier memory. No game or live inventory."""
from types import SimpleNamespace as NS
from contextlib import contextmanager

import numpy as np
import pytest

from agent.route import chinai77_finals as finals
from agent.route.chinai77_state import ChinaiState


@pytest.fixture
def tracker():
    from agent.production import paths as rule_paths
    rule_paths.prepare_rules()
    from gakumas_exam.master import Master

    master = Master()
    try:
        yield ChinaiState(master)
    finally:
        master.catalog.db.close()


def test_read_cache_only_for_a_bound_account_at_home(monkeypatch, tmp_path):
    from agent.route import cultivation_formation as formation
    from agent.production.runtime import nav

    opened = []

    @contextmanager
    def store(account):
        opened.append(account)
        yield NS(memories_for_plan=lambda name: {'entries': [name]}) if account else None

    monkeypatch.setattr(formation, '_inventory_root', lambda: tmp_path)
    monkeypatch.setattr(formation, '_memory_style', lambda skin: 'sense')
    monkeypatch.setattr(formation, '_inventory_store', store)
    monkeypatch.setattr(formation, 'formation_account', lambda rt: rt.account)
    monkeypatch.setattr(nav, 'at_home', lambda frame: frame == 'home')
    rt = NS(account=None, screen=NS(shot=lambda: 'home'))
    assert finals.account_memories(rt, 'skin') is None and not opened
    (tmp_path / 'hiro.db').touch()
    assert finals.account_memories(rt, 'skin') is None
    rt.account = 'this-profile'
    assert finals.account_memories(rt, 'skin') == {'entries': ['sense']}
    rt.screen.shot = lambda: 'confirm'
    assert finals.account_memories(rt, 'skin') is None
    assert opened == [None, 'this-profile']


def _frame(tab, *, bottom=True):
    from agent.production.vision import card_select

    image = np.full((1280, 720, 3), 250, np.uint8)
    texts = []
    if tab is None:
        # The orange confirmation buttons reach into the tab strip.
        image[1110:1127, 238:274] = (10, 118, 255)
        texts.append(NS(text='詳細', rect=NS(center=card_select.Box(500, 570, 514, 584).center)))
    else:
        image[1115:1120, tab - 28:tab + 28] = (10, 118, 255)
        image[800:1010 if bottom else 960, 706] = 110
    return NS(img=image, texts=texts, confirm=tab is None)


def test_standalone_reads_selected_tabs_and_returns_without_charging(monkeypatch, tracker):
    from agent.production.runtime import opening

    state = [_frame(None)]
    assert finals._tab(state[0]) is None
    moves, saved, issues = [], [], []
    frames = iter([_frame(93), _frame(226), _frame(493, bottom=False), _frame(493),
                   _frame(360, bottom=False), _frame(360), _frame(None)])

    def move(*points, **kw):
        moves.append(points)
        state[0] = next(frames)

    def read(t, **kwargs):
        assert t is tracker and kwargs['inventory'] == {'entries': ['current']}
        assert len(kwargs['events']) == len(kwargs['abilities']) == 2
        return {'supports': [{'id': 's1', 'level': 50}], 'memory_enchants': ['observed']}

    rt = NS(device=NS(tap=move, swipe=move), sleep=lambda *_: None, screen=NS(shot=lambda: state[0]),
            wait_until=lambda check, *a, **kw: (check(state[0]), state[0]))
    monkeypatch.setattr(opening, 'on_start_confirm', lambda frame: frame.confirm)
    monkeypatch.setattr(finals, 'selected_facts', read)
    advisor = NS(tracker=tracker, save=lambda *, flush: saved.append(flush), issue=lambda *args: issues.append(args))
    finals.collect_selected(rt, advisor, {'entries': ['current']})
    assert not issues and saved == [True] and state[0].confirm
    assert moves == [(507, 577), (226, 1081), (493, 1081), (355, 904, 355, 95),
                     (360, 1081), (355, 904, 355, 95), (82, 1213)]
    assert tracker.start_enchants == ('observed',)
    assert tracker.export_state()['bound'] and not tracker.export_state()['started']
    state[0].texts.clear()
    finals.collect_selected(rt, advisor, None)
    assert len(moves) == 7 and issues == [('selected memory', 'detail button unavailable')]


def test_partial_support_screen_preserves_memory_and_missing_inventory_is_not_an_empty_deck(monkeypatch, tracker):
    from agent.route import chinai77_abilities as abilities

    def unresolved(*_):
        raise ValueError('support missing')

    monkeypatch.setattr(finals, 'read_team', unresolved)
    monkeypatch.setattr(abilities, 'read_abilities', lambda *a: {'memory_enchants': ['observed']})
    problems = []
    known = finals.selected_facts(tracker, basic=object(), formation=object(), events=[], abilities=[object()],
                                  inventory=None, on_missing=lambda key, error: problems.append(key))
    assert known == {'memory_enchants': ['observed']} and problems == ['memory support team']
    assert tracker.start_enchants is None
    tracker.bind_finals(known)
    assert tracker.start_enchants == ('observed',)
    assert tracker.export_state()['deck_known'] is False


@pytest.mark.parametrize('refresh,possibilities', [(1, 6), (0, 7)])
def test_no_inferred_history_enters_persistent_menu_counts(tracker, refresh, possibilities):
    tracker.bind_finals({'shop_refresh': refresh})
    assert tracker._counter('upgrade_count', {}, 'upgrades_done') == tuple(range(possibilities))
    assert tracker._counter('upgrade_count', {'upgrades_done': 2}, 'upgrades_done') == 2
    tracker._bump('delete_count', 1)
    saved = tracker.export_state()
    assert 'delete_count' not in saved['facts'] and 'upgrade_count' not in saved['facts']
    tracker.restore_state(saved)
    assert tracker._counter('delete_count', {}, 'deletes_done') == tuple(range(1, possibilities + 1))
    tracker._day('produce-008', 1)
    with pytest.raises(ValueError, match='already in progress'):
        tracker.bind_finals({'shop_refresh': 4})
