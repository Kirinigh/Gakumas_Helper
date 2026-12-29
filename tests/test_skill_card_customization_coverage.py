"""The Tower, inventory, and training readers share one local card-to-option map."""

import csv
import json
from pathlib import Path

import pytest

from agent.idol_road_search import formation
from agent.route.customization import CustomizationCatalog
from agent.idol_road_search.setup import _card, branch_labels
from tools.sync_skill_card_catalog import sync
from agent.live_decision.inventory_customization import load_customization_catalog

DATA = Path(__file__).resolve().parents[1] / 'assets/data'
CARDS = DATA / 'skill_cards.csv'
OPTIONS = DATA / 'customizations.json'


def test_bound_gallery_cards_reach_all_customization_readers():
    gallery = json.loads((DATA / 'skill_card_classification.json').read_bytes())['cards']
    active = {row['business_id']: row for row in gallery if row['internal_id'] and row['asset_id']}
    with CARDS.open(encoding='utf-8-sig', newline='') as stream:
        cards = list(csv.DictReader(stream))
    assert len(cards) == len(active)
    assert {int(row['id']) for row in cards} == active.keys()
    inventory = load_customization_catalog(CARDS, OPTIONS)
    training = CustomizationCatalog.load(CARDS, OPTIONS)
    tower = formation.customizations()
    evidence = {record.card_id: record.unsupported_customization_ids
                for record in tower.customization_evidence_inventory()}
    prices = {}
    for step in formation.catalog().master.rows('ProduceCardCustomize'):
        prices[step['id'], step['customizeCount']] = step['producePoint']
    for row in cards:
        cid = int(row['id'])
        assert active[cid]['upgraded'] == (row['upgraded'] == 'TRUE')
        if row.get('metadataOnly') != 'TRUE':
            continue
        assert (row['name'], row['plan']) == (active[cid]['name'], active[cid]['plan'])
        codes = tuple(map(int, filter(None, row['availableCustomizations'].split(','))))
        assert tower.available_customization_ids(cid) == inventory.available_customization_ids(cid) == codes
        assert training.identity_catalog.available_customization_ids(cid) == codes
        if codes:
            assert active[cid]['upgraded']
            rules = training.rules(str(cid))
            assert set(rules) == set(map(str, codes))
            card = formation.official_cards()[active[cid]['internal_id'], 1]
            assert card['assetId'] == active[cid]['asset_id']
            assert len(codes) == len(card['produceCardCustomizeIds'])
            assert not evidence[cid]
            for code, branch in formation._branch_mapping(codes, card['produceCardCustomizeIds']).items():
                name = branch_labels()[branch].replace('\\n', '')
                assert name == training.options[str(code)]['name']
                limit, costs = rules[str(code)]
                assert tuple(prices[branch, level] for level in range(1, limit + 1)) == costs


@pytest.mark.parametrize('effect, code, branch', [
    ('集中消費1', 32, 'a'),
    ('集中消費2\n元気+9', 28, 'b'),
])
def test_upgraded_card_effect_is_bound_to_the_official_branch(effect, code, branch):
    catalog = formation.customizations()
    assert catalog.available_customization_ids(886) == (32, 28)
    assert catalog.available_customization_ids(885) == ()
    assert formation._cost_values(886, (), None) is None
    card = formation.official_cards()['p_card-01-sup-3_253', 1]
    detail = 'なりきりデビル+\n' + effect
    assert catalog.resolve_effective_customizations(886, detail, expected_count=1) == {str(code): 1}
    assert formation.resolve_customizations(886, card, detail, 1) == [
        {'id': f'p_card_custom-wrapper-p_card-01-sup-3_253-{branch}-01', 'customize_count': 1}]
    with pytest.raises(ValueError):
        formation.resolve_customizations(886, card, 'なりきりデビル+\n集中消費2', 1)
    with pytest.raises(ValueError):
        formation.resolve_customizations(886, card, 'なりきりデビル\n' + effect, 1)


@pytest.mark.parametrize('cid, wire, effect, cost, expected', [
    (880, 'p_card-03-sup-3_252', '全力値+5', 1, 'g_effect-cost_reduce-2'),
    (880, 'p_card-03-sup-3_252', '全力値+5 山札からスキルカードを選択し、保留に移動', 3,
     'g_effect-effect_add-e_effect-exam_card_move-p_card_search-deck-hold-select-1_1'),
    (908, 'p_card-03-act-2_120', '全力値+3', None, 'g_effect-play_move_position_type_change-grave'),
    (908, 'p_card-03-act-2_120', '全力値+4 試験・ステージ中1回', None, 'g_effect-full_power_point_add-1'),
])
def test_cost_and_once_only_limit_still_select_the_correct_growth(cid, wire, effect, cost, expected):
    card = formation.official_cards()[wire, 1]
    text = card['name'] + '\n' + effect
    chosen = formation.resolve_customizations(cid, card, text, 1, (cost,) * 3 if cost else None)
    instance, _ = _card(0, dict(id=wire, upgrade_count=1, customizes=chosen))
    assert instance['customizeGrowEffectIds'] == [expected]


def test_sync_uses_bound_ids_preserves_existing_rules_and_is_repeatable(tmp_path):
    # Join by ID even when two grades share the same image. Never turn a
    # placeholder into a playable card just because it has an arena row.
    cards = tmp_path / 'skill_cards.csv'
    cards.write_text('id,name,upgraded,availableCustomizations\n1,local,FALSE,\n', encoding='utf8')
    (tmp_path / 'customizations.json').write_text('[{"id": 7, "max": 1}]', encoding='utf8')
    faces = [dict(business_id=i, name=f'card{i}', upgraded=i == 3, plan='sense', rarity='SSR',
                  internal_id='card' if i != 4 else '', asset_id='art' if i != 4 else '') for i in range(1, 5)]
    (tmp_path / 'skill_card_classification.json').write_text(json.dumps(dict(cards=faces)), encoding='utf8')
    rows = [dict(id=face['business_id'], name=face['name'], plan=face['plan'], rarity=face['rarity'],
                 upgraded=face['upgraded'], availableCustomizations='7' if face['upgraded'] else '')
            for face in reversed(faces)]
    (tmp_path / 'skill_cards.json').write_text(json.dumps(rows), encoding='utf8')
    generated = tmp_path / 'generated.csv'
    sync(tmp_path, tmp_path, generated)
    with generated.open(encoding='utf-8', newline='') as stream:
        assert list(csv.reader(stream))[1:] == [
            ['1', 'local', 'FALSE', '', 'FALSE'],
            ['2', 'card2', 'FALSE', '', 'TRUE'],
            ['3', 'card3', 'TRUE', '7', 'TRUE']]
    cards.write_bytes(generated.read_bytes())
    sync(tmp_path, tmp_path, generated)
    assert generated.read_bytes() == cards.read_bytes()
