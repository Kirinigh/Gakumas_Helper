"""Exercise formation cache selection through the pinned Hiro Store and Maa entry."""

from types import SimpleNamespace

import pytest

from agent.route import inventory_supports, cultivation_formation
from agent.live_decision.live_core.device import _master_source

SENA = 'i_card-skin-jsna-3-017'
ACCOUNT = 'CACHEQA1'
OTHER_ACCOUNT = 'CACHEQB2'
SUPPORT = 's_card-3-0001'
OLDER = '2026-12-07 18:00:00'
PARTIAL = '2026-12-07 18:10:00'
CURRENT = '2026-12-07 18:20:00'


@pytest.fixture
def formation_entry(monkeypatch, tmp_path):
    from agent.production.brain import formation_plan
    from agent.production.produce import formation_menu
    from agent.production.runtime import nav

    account = SimpleNamespace(id=ACCOUNT)
    device = SimpleNamespace(shoot=lambda: None, click=lambda *_: None, sleep=lambda _: None, ocr=lambda _: [])
    menu = SimpleNamespace(open=lambda: None, ensure_mode=lambda _: None,
                           ensure_tab=lambda _: None, ensure_set=lambda _: None)
    entered = []
    written = []

    def plan(skin, **options):
        entered.append(options)
        assert skin == SENA
        return {'support': {}, 'memory': {}, 'main_attr': 'Vi'}

    monkeypatch.setattr(cultivation_formation, '_inventory_root', lambda: tmp_path)
    monkeypatch.setattr(cultivation_formation, 'formation_account', lambda _: account.id)
    monkeypatch.setattr(cultivation_formation, '_formation_device', lambda _: device)
    monkeypatch.setattr(formation_menu, 'Menu', lambda _: menu)
    monkeypatch.setattr(formation_menu, 'run',
                        lambda *_args, **kwargs: written.append(kwargs['what']) or {})
    monkeypatch.setattr(nav, 'goto_home', lambda _: None)
    monkeypatch.setattr(formation_plan, 'build', plan)

    def run(kind, report, **options):
        rt = SimpleNamespace(clock=lambda: 0, sleep=device.sleep)
        with _master_source():
            return cultivation_formation.build_qualifier_formation(
                rt, SENA, {'main_attr': 'Vi'}, report, tmp_path, consent={kind: 5},
                mode='hajime', produce='produce-003', what=(kind,), inventory_options=options,
            )

    return SimpleNamespace(account=account, device=device, run=run, entered=entered, written=written)


def _support_page(*cards, cancel=True):
    return {'page': 1, 'controls': {'cancel': (640, 1170)} if cancel else None, 'cards': cards}


def _card(identity, level=40):
    return {'support_card_id': identity, 'name': identity, 'partial': False, 'level': level,
            'attr': 'Vi', 'breaks': 4, 'rarity': 3}


def _support_reads(monkeypatch, device, pages):
    from agent.production.vision import support_screens

    swipes, clicks = [], []
    device.shoot = lambda: len(swipes)
    device.swipe = lambda *points, **options: swipes.append(points)
    device.click = lambda *point: clicks.append(point)
    monkeypatch.setattr(support_screens, 'read_support_list',
                        lambda index: pages[min(index, len(pages) - 1)])
    return swipes, clicks


def _save_supports(cache, account=ACCOUNT):
    with cultivation_formation._inventory_store(account) as store:
        cultivation_formation._save_inventory(store, 'supports', cache)


@pytest.mark.parametrize('reason', ['cap', 'formation-only', 'unfinished'])
def test_incomplete_legacy_support_snapshot_triggers_account_local_scan(formation_entry, monkeypatch, reason):
    legacy = {'cards': {SUPPORT: _card(SUPPORT)}, 'unknown': [], 'screens': 29}
    _save_supports(legacy, OTHER_ACCOUNT)
    if reason == 'unfinished':
        legacy = dict(legacy, scan_finished=False, complete=False)
    elif reason == 'cap':
        legacy = dict(legacy, screens=inventory_supports.LIST_MAX_SCREENS)
    else:
        legacy = dict(legacy, source='formations')
    _save_supports(legacy)
    actual = 's_card-3-0002'
    swipes, clicks = _support_reads(monkeypatch, formation_entry.device, [_support_page(_card(actual))])

    report = {}
    formation_entry.run('support', report)
    assert report['formation_inventory']['support_source'] == 'scan'
    assert report['formation_inventory']['support_complete'] is True
    assert len(swipes) == 2 and clicks[-1] == (640, 1170)
    assert list(formation_entry.entered[-1]['support_inventory']['cards']) == [actual]
    with cultivation_formation._inventory_store(ACCOUNT) as store:
        assert store.latest('supports')[0]['complete'] is True
    formation_entry.run('support', report)
    assert report['formation_inventory']['support_source'] == 'cache' and len(swipes) == 2

    formation_entry.account.id = OTHER_ACCOUNT
    formation_entry.run('support', report)
    assert report['formation_inventory']['support_source'] == 'cache' and len(swipes) == 2
    assert report['formation_inventory']['support_complete'] is None
    assert list(formation_entry.entered[-1]['support_inventory']['cards']) == [SUPPORT]


def test_existing_list_with_an_unknown_cell_needs_no_fresh_scan(formation_entry, monkeypatch):
    # Previous Maa list snapshots have only cards, unknown and screens.
    known = {SUPPORT: _card(SUPPORT)}
    saved = dict(cards=known, unknown=[dict(screen=11, level=10, attr='Da')], screens=29)
    _save_supports(saved)
    swipes, clicks = _support_reads(monkeypatch, formation_entry.device, [_support_page(_card('other'))])
    report = {}
    formation_entry.run('support', report)
    assert report['formation_inventory']['support_source'] == 'cache'
    assert formation_entry.entered[-1]['support_inventory']['cards'] == known
    assert not swipes and not clicks
    with cultivation_formation._inventory_store(ACCOUNT) as store:
        assert store.latest_raw('supports') == saved and len(store.history('supports')) == 1


def test_cached_missing_level_is_not_invented_or_used_for_planning(formation_entry, monkeypatch):
    missing = 's_card-3-0002'
    saved = dict(cards={SUPPORT: _card(SUPPORT), missing: _card(missing, None)}, screens=29, unread_levels=1)
    _save_supports(saved)
    swipes, clicks = _support_reads(monkeypatch, formation_entry.device, [_support_page(_card('other'))])
    report = {}
    formation_entry.run('support', report)
    assert not swipes and not clicks
    assert report['formation_inventory']['support_source'] == 'cache'
    assert report['formation_inventory']['support_complete'] is False
    assert formation_entry.entered[-1]['support_inventory']['cards'] == {SUPPORT: _card(SUPPORT)}
    with cultivation_formation._inventory_store(ACCOUNT) as store:
        assert store.latest_raw('supports') == saved


@pytest.mark.parametrize('refresh', [False, True])
@pytest.mark.parametrize('unread_card', [_card(None), _card('s_card-3-0002', None)])
def test_finished_list_saves_observed_cards_for_next_run_even_with_gaps(
    formation_entry, monkeypatch, unread_card, refresh
):
    if refresh:
        _save_supports(dict(cards={'old': _card('old')}, complete=True))
    page = _support_page(_card(SUPPORT), unread_card)
    swipes, clicks = _support_reads(monkeypatch, formation_entry.device, [page])
    report = {}

    formation_entry.run('support', report, refresh_support=refresh)
    assert report['formation_inventory']['support_source'] == 'scan'
    assert report['formation_inventory']['support_complete'] is False
    assert list(formation_entry.entered[-1]['support_inventory']['cards']) == [SUPPORT]
    assert formation_entry.written == [('support',)]
    with cultivation_formation._inventory_store(ACCOUNT) as store:
        saved = store.latest_raw('supports')
        assert saved and saved['scan_finished'] and not saved['complete']
        assert saved['scan_diagnostics']['issues']
        assert list(saved['cards']) == [SUPPORT] and saved['cards'][SUPPORT]['level'] == 40
        header, rows = store.latest('supports')
        assert header['complete'] is False and [row['id'] for row in rows] == [SUPPORT]

    assert len(swipes) == 2 and clicks[-1] == (640, 1170)
    clicks.clear()
    report = {}
    formation_entry.run('support', report)
    assert not clicks and len(swipes) == 2
    assert report['formation_inventory']['support_source'] == 'cache'
    assert report['formation_inventory']['support_complete'] is False
    assert formation_entry.entered[-1]['support_inventory'] == saved
    assert formation_entry.written == [('support',), ('support',)]
    with cultivation_formation._inventory_store(ACCOUNT) as store:
        assert store.latest_raw('supports') == saved and len(store.history('supports')) == 1 + int(refresh)


def test_explicit_support_refresh_replaces_a_verified_same_account_snapshot(formation_entry, monkeypatch):
    _save_supports({'cards': {SUPPORT: _card(SUPPORT)}, 'unknown': [], 'screens': 29, 'complete': True})
    actual = 's_card-3-0002'
    swipes, _ = _support_reads(monkeypatch, formation_entry.device, [_support_page(_card(actual))])
    report = {}

    formation_entry.run('support', report, refresh_support=True)
    assert report['formation_inventory']['support_source'] == 'scan'
    assert report['formation_inventory']['support_complete'] is True
    assert list(formation_entry.entered[-1]['support_inventory']['cards']) == [actual]

    formation_entry.run('support', report)
    assert report['formation_inventory']['support_source'] == 'cache' and len(swipes) == 2
    assert list(formation_entry.entered[-1]['support_inventory']['cards']) == [actual]


@pytest.mark.parametrize('end', ['screen-limit', 'end-without-cancel', 'lost-list'])
@pytest.mark.parametrize('refresh', [False, True])
def test_unverified_support_scan_stops_before_planning(formation_entry, monkeypatch, end, refresh):
    previous = dict(cards={SUPPORT: _card(SUPPORT)}, scan_finished=True, complete=False)
    if refresh:
        _save_supports(previous)
    if end == 'screen-limit':
        pages = [_support_page(_card(f's_card-3-{number:04}')) for number in range(inventory_supports.LIST_MAX_SCREENS)]
    elif end == 'end-without-cancel':
        pages = [_support_page(_card(SUPPORT), cancel=False)]
    else:
        pages = [_support_page(_card(SUPPORT)), None]
    _support_reads(monkeypatch, formation_entry.device, pages)

    with pytest.raises(ValueError, match='未确认扫到底'):
        formation_entry.run('support', {}, refresh_support=refresh)
    assert formation_entry.entered == formation_entry.written == []
    with cultivation_formation._inventory_store(ACCOUNT) as store:
        assert store.latest_raw('supports') == (previous if refresh else None)


@pytest.mark.parametrize('option', ['cache', 'incremental', 'full', 'failed'])
def test_incomplete_memory_whole_can_be_repaired_through_production_formation(
    formation_entry, monkeypatch, option
):
    from agent.production import memory_scan as scanner
    from agent.production.state import memory_slices as slices
    from agent.production.produce import formation_menu as menus

    needed = slices.slices_for_plan('logic')
    assert len(needed) == 6
    with _master_source():
        assert cultivation_formation._memory_style(SENA) == 'logic'
    old_whole = {'entries': [], 'complete': True, 'source': 'older-full'}
    partial_whole = {'entries': [], 'complete': False, 'source': 'newer-partial'}
    with cultivation_formation._inventory_store(OTHER_ACCOUNT) as store:
        store.save_snapshot('memories', [], 'test', raw=old_whole, complete=True, scanned_at=CURRENT)
    with cultivation_formation._inventory_store(ACCOUNT) as store:
        old_snapshot = store.save_snapshot('memories', [], 'test', raw=old_whole, complete=True, scanned_at=OLDER)
        for i, key in enumerate(needed):
            # Only the newer slice from the same formation context can use Hiro's KnownSet.
            store.save_slice(key, [], mode='full', complete=True, context={'empty': i != 4},
                             scanned_at=OLDER if i < 4 else CURRENT)
        store.save_snapshot('memories', [], 'test', raw=partial_whole, complete=False, scanned_at=PARTIAL)
        assert store.memories_for_plan('logic') == partial_whole

    monkeypatch.setattr(menus, 'open_picker', lambda *_args, **_kwargs: {'empty': True})
    observed = {}

    def scan_slices(_picker, keys, _folder, *, known_for, **_options):
        observed.update((key, known_for(key) is not None) for key in keys)
        result = [{'key': key, 'entries': [], 'mode': 'incremental' if observed[key] else 'full',
                   'stopped': observed[key], 'complete': True} for key in keys]
        if option == 'failed':
            result.pop()
        return {'slices': result, 'complete': option != 'failed', 'scanned_at': CURRENT}

    monkeypatch.setattr(scanner, 'scan_slices', scan_slices)
    config = {'refresh_memory': option} if option in ('incremental', 'full') else {}
    report = {}
    if option == 'failed':
        with pytest.raises(ValueError, match='回忆刷新未完成'):
            formation_entry.run('memory', report, **config)
        assert formation_entry.entered == formation_entry.written == []
    else:
        formation_entry.run('memory', report, **config)
        assert report['formation_inventory']['memory_source'] == 'refresh'
        assert formation_entry.entered[-1]['memory_inventory']['source'] == 'slices'
        assert len(formation_entry.written) == 1
    assert list(observed) == (needed if option in ('cache', 'failed') else list(slices.SLICES))
    assert [key for key, reused in observed.items() if reused] == ([] if option == 'full' else [needed[-1]])
    with cultivation_formation._inventory_store(ACCOUNT) as store:
        assert store.latest_raw('memories') == partial_whole
        assert store.db.execute('SELECT complete FROM snapshots WHERE id=?', (old_snapshot,)).fetchone() == (1,)
        if option != 'failed':
            assert all(store.slice_coverage()[key]['full_at'] == CURRENT for key in needed)
    if option != 'failed':
        observed.clear()
        formation_entry.run('memory', report)
        assert not observed and report['formation_inventory']['memory_source'] == 'cache'
        assert formation_entry.entered[-1]['memory_inventory']['source'] == 'slices'

    formation_entry.account.id = OTHER_ACCOUNT
    observed.clear()
    formation_entry.run('memory', report)
    assert not observed and report['formation_inventory']['memory_source'] == 'cache'
    assert formation_entry.entered[-1]['memory_inventory'] == old_whole
