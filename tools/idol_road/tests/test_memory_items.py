"""Memory identities on the paired master, including ambiguous aliases."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from agent.live_decision import idol_road_formation as formation
from agent.live_decision.high_score.contracts import PlanType


def test_tower_memory_resolves_each_slot_before_counting_identities(monkeypatch):
    from agent.idol_road_search import formation as search
    from agent.live_decision.idol_road_maa import _data

    # Two identical illustrations, different upgrade marks. The second physical
    # slot is also present as both a local number and a master ID.
    image = np.full((1280, 720, 3), 220, np.uint8)
    for x in (107, 177):
        image[600:644, x + 9:x + 53] = 255
    # Red inside an illustration must not stand in for the upper-right plus.
    image[608:614, 147:152] = (0, 0, 255)
    image[594:600, 217:227] = (0, 0, 255)
    monkeypatch.setattr(formation, '_formation_item_asset', lambda *_a, **_kw: 'img_general_pitem_3-071')
    normal, upgraded = 'pitem_02-3-071-0', 'pitem_02-3-071-1'
    assert search.item_ids(image, PlanType.LOGIC) == [normal, upgraded]
    metadata = formation.formation_item_metadata(_data('p_items.csv'))
    fixed = ({'id': 'pitem_tower_001-exam_review-1-stage_024'},)
    items = formation.read_formation_items(image, _data('hif_item_icons'), metadata, PlanType.LOGIC, fixed_items=fixed)
    assert items == (fixed[0]['id'], normal, upgraded)
    image[594:600, 217:227] = 255
    assert search.item_ids(image, PlanType.LOGIC) == [normal, normal]
    with pytest.raises(ValueError, match='formation_item_identity_unread'):
        search.item_ids(image, PlanType.SENSE)


@pytest.mark.parametrize('plan', list(PlanType))
def test_tower_memory_catalog_matches_all_compatible_master_forms(plan):
    from agent.live_decision.idol_road_maa import _data

    icons = _data('hif_item_icons')
    metadata = formation.formation_item_metadata(_data('p_items.csv'))
    forms, aliases = formation._formation_item_catalog(icons, metadata, plan)
    master = formation.hiro_module('bench_bridge.tower').master()
    official = {row['id']: row for row in master.rows('ProduceItem')}
    _, crosswalk = formation.load_hud_references(icons, frozenset(forms), (44,))
    expected = {key for key, (kind, _) in forms.items() if kind in ('free', plan.value.lower())}
    assert set(aliases) == expected
    for asset, keys in crosswalk.items():
        grades = {}
        for key in expected.intersection(keys):
            wire = aliases[key]
            row = official[wire]
            assert row['assetId'] == asset and row['isUpgraded'] is forms[key][1]
            assert row['planType'] == 'ProducePlanType_Common' or formation._PLANS[row['planType']] == plan
            assert not wire.startswith('pitem_tower_')
            assert key.isdecimal() or key == wire
            grades.setdefault(row['isUpgraded'], set()).add(wire)
        assert grades.get(False, set()).isdisjoint(grades.get(True, set()))


def test_tower_memory_legacy_counters_keep_their_local_keys():
    from agent.live_decision.idol_road_maa import _data

    metadata = formation.formation_item_metadata(_data('p_items.csv'))
    icons = _data('hif_item_icons')
    fixed = 'pitem_tower_001-exam_review-1-stage_024'
    normal, upgraded, master_only = 'pitem_02-3-071-0', 'pitem_02-3-071-1', 'pitem_02-3-336-0'
    expected = [(fixed, fixed), ('192', normal), ('193', upgraded), (master_only, master_only)]
    for items in ((fixed, '192', '193', master_only), (fixed, normal, upgraded, master_only)):
        assert list(formation.local_formation_items(icons, metadata, PlanType.LOGIC, items)) == expected
    with pytest.raises(ValueError, match='formation_item_identity_unread'):
        list(formation.local_formation_items(icons, metadata, PlanType.SENSE, ('193',)))


@pytest.mark.parametrize('second', ['unknown', 'different', 'ambiguous'])
def test_tower_memory_rejects_unproven_or_conflicting_aliases(monkeypatch, tmp_path, second):
    import json

    asset = 'img_general_pitem_3-900'
    first, other = 'pitem_01-3-900-0', 'pitem_01-3-901-0'
    keys = (first, '8' if second == 'ambiguous' else other)
    entries = [{'business_id': k, 'asset_name': asset, 'plan': 'sense', 'upgraded': False} for k in keys]
    (tmp_path / 'crosswalk.json').write_text(json.dumps(entries), encoding='utf-8')
    ids = (first,) if second == 'unknown' else (first, other)
    master = SimpleNamespace(rows=lambda _table: [
        {'id': k, 'assetId': asset, 'planType': 'ProducePlanType_Plan1', 'isUpgraded': False} for k in ids])
    monkeypatch.setattr(formation, 'hiro_module', lambda _: SimpleNamespace(master=lambda: master))
    monkeypatch.setattr(formation, 'load_hud_references', lambda *_: ({}, {asset: keys}))
    monkeypatch.setattr(formation, '_formation_item_asset', lambda *_a, **_kw: asset)
    frame = np.full((1280, 720, 3), 220, np.uint8)
    frame[600:644, 116:160] = 255
    with pytest.raises(ValueError, match='formation_item_identity_unread'):
        formation.read_formation_items(frame, tmp_path, (), PlanType.SENSE, fixed_items=())
