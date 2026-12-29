"""The Tower, inventory, and training readers share one local card-to-option map."""

import csv
import json
import hashlib
from pathlib import Path

import pytest

from agent.idol_road_search import formation
from agent.route.customization import CustomizationCatalog
from agent.idol_road_search.setup import _card, branch_labels
from tools.sync_skill_card_catalog import sync
from tools.deployment.tower_card_master import _arena
from agent.live_decision.high_score.contracts import PlanType
from agent.live_decision.high_score.catalog_v2 import _compile_card_modification, compile_skill_card_catalog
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


@pytest.mark.parametrize('cid, wire, codes, detail, wrong, cost, growth', [
    (35, 'p_card-01-act-1_020', (65, 29, 28), 'パラメータ+23\n元気+9', 'パラメータ+23\n元気+4',
     (4, 4, 4), 'g_effect-effect_add-e_effect-exam_block-0009'),
    (47, 'p_card-02-act-1_004', (67, 9, 30), '体力消費2\n元気の120%分パラメータ上昇',
     '体力消費1\n元気の120%分パラメータ上昇', None, 'g_effect-cost_penetrate_reduce-1'),
])
def test_existing_card_options_match_official_growth(cid, wire, codes, detail, wrong, cost, growth):
    inventory = load_customization_catalog(CARDS, OPTIONS)
    training = CustomizationCatalog.load(CARDS, OPTIONS)
    assert inventory.available_customization_ids(cid) == training.identity_catalog.available_customization_ids(cid) == codes
    assert formation.customizations().available_customization_ids(cid) == codes
    card = formation.official_cards()[wire, 1]
    name = card['name'] + '\n'
    chosen = formation.resolve_customizations(cid, card, name + detail, 1, cost)
    instance, _ = _card(0, dict(id=wire, upgrade_count=1, customizes=chosen))
    assert instance['customizeGrowEffectIds'] == [growth]
    with pytest.raises(ValueError):
        formation.resolve_customizations(cid, card, name + wrong, 1, cost)


def test_legacy_rows_use_current_prices_and_native_values():
    catalog = CustomizationCatalog.load(CARDS, OPTIONS)
    assert catalog.rules('153')['11'] == (1, (100,))
    assert catalog.rules('219')['94'] == (1, (120,))
    assert catalog.rules('101')['58'] == (2, (40, 70))
    assert catalog.cards['728']['cost'] == 'cost-=7'
    assert catalog.cards['801']['cost'] == 'cost-=2'
    assert catalog.cards['951']['cost'] == 'concentration-=1'
    assert catalog.cards['951']['limit'] == 1
    assert 'baseId(950)' in catalog.cards['951']['actions']
    for cid in ('855', '856'):
        assert catalog.cards[cid]['sourceType'] == 'support' and not catalog.cards[cid]['pIdolId']
    assert catalog.cards['325']['name'] == '初めての場所+'
    assert catalog.cards['327']['name'] == '初めてのご褒美+'


def test_legacy_projection_is_local_to_the_compiler(tmp_path):
    prior = tmp_path / 'legacy.csv'
    with CARDS.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    with prior.open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in rows:
            if row['id'] in ('576', '577'):
                assert 'g.cost-=1; g.staminaCost-=1' in row['actions']
                row['actions'] = row['actions'].replace('; g.staminaCost-=1', '')
            writer.writerow(row)
    old = compile_skill_card_catalog(prior, plan_type=PlanType.ANOMALY)
    new = compile_skill_card_catalog(CARDS, plan_type=PlanType.ANOMALY)
    assert {'576', '577'} <= new.cards.keys() and old.cards == new.cards
    assert '951' not in compile_skill_card_catalog(CARDS, plan_type=PlanType.SENSE).cards
    assert _compile_card_modification("g.staminaCost-=1") is None
    assert _compile_card_modification("g.cost-=1; g.staminaCost-=2") is None
    assert _compile_card_modification("g.cost-=1; g.staminaCost+=1") is None


@pytest.mark.parametrize('number,wire,body,code,effect', [
    (499, 'p_card-03-sup-2_093', '全力値+3\n体力回復3\n温存に変更', 89, 'e_effect-exam_preservation-0001'),
    (405, 'p_card-03-act-2_068', 'パラメータ+10（2回）\n次のターン、温存に変更', 42,
     'e_effect-exam_effect_timer-0001-01-e_effect-exam_preservation-0001'),
])
def test_timing_is_selected_by_the_native_card_branch(number, wire, body, code, effect):
    card = formation.official_cards()[wire, 1]
    text = card['name'] + '\n' + body
    inventory = load_customization_catalog(CARDS, OPTIONS)
    assert inventory.resolve_effective_customizations(number, text, expected_count=1) == {str(code): 1}
    result = formation.resolve_customizations(number, card, text, 1)
    assert result == [{'id': 'p_card_custom-070-g_effect-effect_add-' + effect, 'customize_count': 1}]


def _paired_input(root, *, change=None):
    data, catalog = root / 'data', root / 'assets/arena-winrate/node_modules/gakumas-data/json'
    node = root / 'assets/arena-gka/data/runtime/node'
    for path in (data, catalog, node / 'catalog', root / 'work'):
        path.mkdir(parents=True, exist_ok=True)
    card = dict(id=7, name='current+', upgraded=True, type='mental', plan='sense', rarity='SSR',
                limit=1, forceInitialHand=False, sourceType='support', pIdolId='', cost='cost-=2',
                actions='genki+=3', conditions='', effects='', availableCustomizations='5')
    face = dict(business_id=7, internal_id='wire', asset_id='icon', upgraded=True, plan='sense')
    options = [dict(id=5, max=2, price='30,60', name='shield', actions='genki+=4')]
    native = [dict(card, id=777)]
    rows = dict(ProduceCardGrowEffect=[], ProduceCard=[dict(id='wire', upgradeCount=1, assetId='icon', name='current+', isInitial=False,
                                  stamina=2, forceStamina=0, costValue=0, produceCardCustomizeIds=['branch'])],
                ProduceCardCustomize=[dict(id='branch', customizeCount=i, producePoint=p,
                                           description='shield', produceCardGrowEffectIds=[])
                                      for i, p in enumerate((30, 60), 1)])
    if change:
        change(face, rows, options, native[0])
    rules = dict(master='revision', ids=dict(cards={'wire': {'1': 777}}, customizations={'branch': 5}), tables=rows)
    files = {}
    for name, content in (('native-rules.json', rules), ('catalog/skill_cards.json', native)):
        raw = json.dumps(content).encode()
        files[name] = hashlib.sha256(raw).hexdigest()
        (node / name).write_bytes(raw)
    (node / 'manifest.json').write_text(json.dumps(dict(master='revision', files=files)), encoding='utf8')
    (catalog / 'skill_cards.json').write_text(json.dumps([card, dict(card, id=8)]), encoding='utf8')
    (catalog / 'customizations.json').write_text(json.dumps(options), encoding='utf8')
    gallery = [face, dict(business_id=8, internal_id=None, asset_id=None, upgraded=False)]
    (data / 'skill_card_classification.json').write_text(json.dumps(dict(cards=gallery)), encoding='utf8')
    (data / 'skill_cards.csv').write_text(
        'id,name,upgraded,availableCustomizations,actions,cost,metadataOnly\n'
        '7,prior+,TRUE,5,genki+=1,cost-=5,FALSE\n8,unbound,FALSE,,,cost-=1,TRUE\n', encoding='utf8')
    (data / 'customizations.json').write_text(json.dumps([dict(options[0], price='10,60')]), encoding='utf8')
    return data, catalog


def test_staging_rechecks_equal_option_sets_and_removes_unbound_rows(tmp_path):
    data, catalog = _paired_input(tmp_path)
    work = tmp_path / 'work'
    with pytest.raises(ValueError, match='skill_cards.csv'):
        _arena(tmp_path, work)
    cards, definitions = data / 'skill_cards.csv', data / 'customizations.json'
    cards.write_bytes((work / cards.name).read_bytes())
    with pytest.raises(ValueError, match='customizations.json'):
        _arena(tmp_path, work)
    definitions.write_bytes((work / definitions.name).read_bytes())
    _, faces = _arena(tmp_path, work)
    assert [f['business_id'] for f in faces] == [7]
    assert cards.read_text(encoding='utf8').splitlines()[1:] == ['7,current+,TRUE,5,genki+=3,cost-=2,FALSE']
    assert json.loads(definitions.read_bytes())[0]['price'] == '30,60'
    sync(data, catalog, work / cards.name, options_output=work / definitions.name)
    for p in (cards, definitions):
        assert p.read_bytes() == (work / p.name).read_bytes()


@pytest.mark.parametrize('change', [
    lambda f, r, o, n: f.update(asset_id='other'),
    lambda f, r, o, n: f.update(asset_id=''),
    lambda f, r, o, n: n.update(name='wrong form'),
    lambda f, r, o, n: r['ProduceCardCustomize'].pop(),
    lambda f, r, o, n: r['ProduceCard'][0].update(produceCardCustomizeIds=[]),
    lambda f, r, o, n: r['ProduceCard'][0].update(stamina=5),
    lambda f, r, o, n: o[0].update(price='30,61'),
    lambda f, r, o, n: o[0].update(max=1),
])
def test_changed_binding_or_incomplete_price_table_is_not_silent(tmp_path, change):
    data, catalog = _paired_input(tmp_path, change=change)
    with pytest.raises(ValueError):
        sync(data, catalog, tmp_path / 'new.csv', options_output=tmp_path / 'new.json')


def test_sync_uses_bound_ids_preserves_existing_rules_and_is_repeatable(tmp_path):
    # Join by ID even when two grades share the same image. Never turn a
    # placeholder into a playable card just because it has an arena row.
    cards = tmp_path / 'skill_cards.csv'
    cards.write_text('id,name,upgraded,availableCustomizations\n1,local,FALSE,\n', encoding='utf8')
    (tmp_path / 'customizations.json').write_text('[{"id": 7, "max": 1}, {"id": 8, "max": 1}]', encoding='utf8')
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

    # Changes in option membership apply to existing cards too. Preserve local
    # order when only the upstream ordering differs, and never import actions.
    cards.write_text('id,name,upgraded,availableCustomizations,actions\n'
                     '3,card3,TRUE,8,local_rule\n', encoding='utf8')
    for row in rows:
        row['actions'] = 'new_rule'
    (tmp_path / 'skill_cards.json').write_text(json.dumps(rows), encoding='utf8')
    sync(tmp_path, tmp_path, generated)
    assert '3,card3,TRUE,7,local_rule,FALSE' in generated.read_text(encoding='utf8')
    cards.write_text('id,name,upgraded,availableCustomizations,actions\n'
                     '3,card3,TRUE,"8,7",local_rule\n', encoding='utf8')
    next(row for row in rows if row['id'] == 3)['availableCustomizations'] = '7,8'
    (tmp_path / 'skill_cards.json').write_text(json.dumps(rows), encoding='utf8')
    sync(tmp_path, tmp_path, generated)
    assert '3,card3,TRUE,"8,7",local_rule,FALSE' in generated.read_text(encoding='utf8')
