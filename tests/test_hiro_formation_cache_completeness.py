"""Exercise formation cache selection through the pinned Hiro Store and Maa entry."""

from types import SimpleNamespace

import pytest

from agent.route import hiro_formation
from agent.live_decision.hiro_runtime import hiro_module
from agent.live_decision.hiro_maa_device import _master_source

SENA = 'i_card-skin-jsna-3-017'
ACCOUNT = 'CACHEQA1'
OTHER_ACCOUNT = 'CACHEQB2'
SUPPORT = 's_card-3-0001'
OLDER = '2026-12-07 18:00:00'
PARTIAL = '2026-12-07 18:10:00'
CURRENT = '2026-12-07 18:20:00'


@pytest.fixture
def formation_entry(monkeypatch, tmp_path):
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

    monkeypatch.setattr(hiro_formation, '_inventory_root', lambda: tmp_path)
    monkeypatch.setattr(hiro_formation, 'formation_account', lambda _: account.id)
    monkeypatch.setattr(hiro_formation, '_formation_device', lambda _: device)
    monkeypatch.setattr(hiro_module('produce.formation_menu'), 'Menu', lambda _: menu)
    monkeypatch.setattr(hiro_module('produce.formation_menu'), 'run',
                        lambda *_args, **kwargs: written.append(kwargs['what']) or {})
    monkeypatch.setattr(hiro_module('runtime.nav'), 'goto_home', lambda _: None)
    monkeypatch.setattr(hiro_module('brain.formation_plan'), 'build', plan)

    def run(kind, report, **options):
        rt = SimpleNamespace(clock=lambda: 0, sleep=device.sleep)
        with _master_source():
            return hiro_formation.build_qualifier_formation(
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
    swipes, clicks = [], []
    device.shoot = lambda: len(swipes)
    device.swipe = lambda *points, **options: swipes.append(points)
    device.click = lambda *point: clicks.append(point)
    monkeypatch.setattr(hiro_module('vision.support_screens'), 'read_support_list',
                        lambda index: pages[min(index, len(pages) - 1)])
    return swipes, clicks


def _save_supports(cache, account=ACCOUNT):
    with hiro_formation._inventory_store(account) as store:
        hiro_formation._save_inventory(store, 'supports', cache)


@pytest.mark.parametrize('reason', ['unread', 'cap', 'formation-only'])
def test_incomplete_legacy_support_snapshot_triggers_account_local_scan(formation_entry, monkeypatch, reason):
    legacy = {'cards': {SUPPORT: _card(SUPPORT)}, 'unknown': [], 'screens': 29}
    _save_supports(legacy, OTHER_ACCOUNT)
    if reason == 'unread':
        legacy = dict(legacy, unknown=[{'screen': 12, 'level': 40}])
    elif reason == 'cap':
        legacy = dict(legacy, screens=hiro_formation._support_inventory_tool().LIST_MAX_SCREENS)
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
    with hiro_formation._inventory_store(ACCOUNT) as store:
        assert store.latest('supports')[0]['complete'] is True
    formation_entry.run('support', report)
    assert report['formation_inventory']['support_source'] == 'cache' and len(swipes) == 2

    formation_entry.account.id = OTHER_ACCOUNT
    formation_entry.run('support', report)
    assert report['formation_inventory']['support_source'] == 'cache' and len(swipes) == 2
    assert report['formation_inventory']['support_complete'] is None
    assert list(formation_entry.entered[-1]['support_inventory']['cards']) == [SUPPORT]


@pytest.mark.parametrize('unread_card', [_card(None), _card('s_card-3-0002', None)])
def test_local_support_unread_is_usable_once_and_failed_explicit_refresh_keeps_cache(
    formation_entry, monkeypatch, unread_card
):
    page = _support_page(_card(SUPPORT), unread_card)
    _support_reads(monkeypatch, formation_entry.device, [page])
    report = {}

    formation_entry.run('support', report)
    assert report['formation_inventory']['support_source'] == 'scan'
    assert report['formation_inventory']['support_complete'] is False
    assert list(formation_entry.entered[-1]['support_inventory']['cards']) == [SUPPORT]
    assert formation_entry.written == [('support',)]
    with hiro_formation._inventory_store(ACCOUNT) as store:
        assert store.latest_raw('supports') is None

    trusted = {'cards': {SUPPORT: _card(SUPPORT)}, 'unknown': [], 'screens': 29, 'complete': True}
    _save_supports(trusted)
    with pytest.raises(ValueError, match='全量刷新有未读卡'):
        formation_entry.run('support', report, refresh_support=True)
    assert formation_entry.written == [('support',)]
    with hiro_formation._inventory_store(ACCOUNT) as store:
        assert store.latest_raw('supports') == trusted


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
def test_unverified_support_scan_stops_before_planning(formation_entry, monkeypatch, end):
    if end == 'screen-limit':
        tool = hiro_formation._support_inventory_tool()
        pages = [_support_page(_card(f's_card-3-{number:04}')) for number in range(tool.LIST_MAX_SCREENS)]
    elif end == 'end-without-cancel':
        pages = [_support_page(_card(SUPPORT), cancel=False)]
    else:
        pages = [_support_page(_card(SUPPORT)), None]
    _support_reads(monkeypatch, formation_entry.device, pages)

    with pytest.raises(ValueError, match='未确认扫到底'):
        formation_entry.run('support', {})
    assert formation_entry.entered == formation_entry.written == []
    with hiro_formation._inventory_store(ACCOUNT) as store:
        assert store.latest_raw('supports') is None


@pytest.mark.parametrize('option', ['cache', 'incremental', 'full', 'failed'])
def test_incomplete_memory_whole_can_be_repaired_through_production_formation(
    formation_entry, monkeypatch, option
):
    slices = hiro_module('state.memory_slices')
    needed = slices.slices_for_plan('logic')
    assert len(needed) == 6
    with _master_source():
        assert hiro_formation._memory_style(SENA) == 'logic'
    old_whole = {'entries': [], 'complete': True, 'source': 'older-full'}
    partial_whole = {'entries': [], 'complete': False, 'source': 'newer-partial'}
    with hiro_formation._inventory_store(OTHER_ACCOUNT) as store:
        store.save_snapshot('memories', [], 'test', raw=old_whole, complete=True, scanned_at=CURRENT)
    with hiro_formation._inventory_store(ACCOUNT) as store:
        old_snapshot = store.save_snapshot('memories', [], 'test', raw=old_whole, complete=True, scanned_at=OLDER)
        for i, key in enumerate(needed):
            # Only the newer slice from the same formation context can use Hiro's KnownSet.
            store.save_slice(key, [], mode='full', complete=True, context={'empty': i != 4},
                             scanned_at=OLDER if i < 4 else CURRENT)
        store.save_snapshot('memories', [], 'test', raw=partial_whole, complete=False, scanned_at=PARTIAL)
        assert store.memories_for_plan('logic') == partial_whole

    menus = hiro_module('produce.formation_menu')
    scanner = hiro_module('memory_scan')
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
    with hiro_formation._inventory_store(ACCOUNT) as store:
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
