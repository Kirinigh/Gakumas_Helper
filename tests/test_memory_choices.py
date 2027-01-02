"""The visual picker must use the same names, grades and effects as final settlement."""

import json
from types import SimpleNamespace
from pathlib import Path

import pytest

from agent.route import memory_choices
from agent.production.state.catalog import catalog
from agent.production.brain.memory_targets import MemoryCatalog, compact

ASSETS = Path(__file__).resolve().parents[1] / 'assets'


@pytest.fixture(scope='module')
def directory():
    return memory_choices.request(catalog(), dict(action='choices'))


def test_same_picture_items_retain_their_actual_upgrade_and_names(directory):
    master = catalog()
    book = MemoryCatalog.load(master)
    expected = {r['id']: r for r in master.rows('ProduceItem')}
    entries = {r['name']: r for r in directory['pitems']}
    assert set(entries) == set(book.items)
    for name, item in book.items.items():
        row = entries[name]
        assert row['asset'] == item.asset
        assert row['upgraded'] is bool(expected[item.item_id]['isUpgraded'])
    base = entries['すべてを賭けた輝き']
    plus = entries['すべてを賭けた輝き+']
    assert base['asset'] == plus['asset'] and directory['item_art'][base['asset']]
    assert not base['upgraded'] and plus['upgraded']
    assert {row['asset'] for row in entries.values()} == directory['item_art'].keys()


def test_memory_icon_lookup_rejects_wrong_or_non_unique_arena_references(monkeypatch):
    from agent.arena_winrate import _planner_catalog as planner

    book = MemoryCatalog.load(catalog())
    name = '零れ落ちるメロディ'
    item = book.items[name]
    official = dict(id=item.item_id, name=name, assetId=item.asset, isUpgraded=False)
    reference = dict(name=name, upgraded=False, reference_available=True, source=dict(official=official))
    index = {530: reference}
    monkeypatch.setattr(planner, '_art_index', lambda _: index)
    monkeypatch.setattr(planner, 'item_icons', lambda assets, refs: {v: k for k, v in refs.items()})

    def lookup():
        return memory_choices._item_pictures([dict(asset=item.asset)], book)

    assert lookup() == {item.asset: 530}
    index[531] = reference
    assert not lookup()
    del index[531]
    official['id'] = 'wrong'
    assert not lookup()
    official['id'] = item.item_id
    official['name'] = name + '+'
    assert not lookup()


def test_picker_groups_all_permanent_grades_without_guessing_art_or_a_missing_grade(directory):
    master = catalog()
    cards = {compact(c['name']): c for c in master.rows('ProduceCard') if c['upgradeCount'] in (0, 1)}
    forms = [f for group in directory['cards'] for f in group['forms']]
    assert len(forms) == len(cards) and {f['name'] for f in forms} == cards.keys()
    assert not any(f['name'].endswith('++') for f in forms)
    assert set(MemoryCatalog.load(master).cards.values()) == cards.keys()
    for group in directory['cards']:
        levels = group['forms']
        assert len({cards[f['name']]['id'] for f in levels}) == 1
        assert levels[0]['grade'] == 0 and [f['grade'] for f in levels] == sorted(f['grade'] for f in levels)
        for form in levels:
            card = cards[form['name']]
            assert (form['grade'], form['asset'], form['character']) == (
                card['upgradeCount'], card['assetId'], bool(card['isCharacterAsset']))


def test_both_maa_name_sets_resolve_to_the_original_character(directory):
    roles = directory['roles']
    assert roles['筱泽广'] == roles['篠澤広'] == 'shro'
    for task in ('produce', 'produce_cn'):
        opts = json.loads((ASSETS / 'tasks' / f'{task}.json').read_bytes())['option']
        for option in opts.values():
            for case in option.get('cases', []):
                if selected := case.get('pipeline_override', {}).get('ProduceChooseIdol'):
                    assert compact(selected['custom_recognition_param']['idol_name']) in roles
    people = [dict(id='one', firstName='甲', lastName='藤田'), dict(id='two', firstName='乙', lastName='藤田')]
    records = [{'偶像名称': name, '偶像中文': '相同译名'} for name in ['藤田甲', '藤田乙']]
    assert '相同译名' not in memory_choices._roles(SimpleNamespace(rows=lambda name: people), {'list': records})


def test_complete_hif_body_and_ordinary_statistics_roundtrip(directory):
    catalog_data = MemoryCatalog.load(catalog())
    ordinary = directory['ordinary']
    assert {row['name'] for row in ordinary} == catalog_data.ordinary
    assert {row['kind'] for row in ordinary} == {'initial', 'bonus', 'exam', 'lesson'}
    assert {row['stat'] for row in ordinary if row['kind'] == 'initial'} == {'Vo', 'Da', 'Vi', 'P'}
    assert {row['name'] for row in directory['hif']} == catalog_data.hif
    for row in directory['hif']:
        assert row['card'] in catalog_data.cards.values()
        assert row['count'] and f"以降{row['count']}回まで、{row['card']}使用後" in row['name']
        assert row['kind'] in ('draw', 'extra', 'exclude')
        assert catalog_data.alternatives('hif', row['card'], False) == {row['name']}


def test_apply_checks_real_rules_preserves_typed_threshold_and_rejects_overlaps():
    values = dict(mode='all', grade='minimum', value='minimum', stage='アドリブ×2；前途洋々',
                  inherited='軌道修正+', ordinary='初期ボーカル上昇+14', hif='アドリブ')
    request = dict(action='validate', hif=True, options=values)
    assert memory_choices.request(catalog(), request) == {'count': 5}
    values['stage'] += '；アドリブ+'
    with pytest.raises(ValueError, match='重复或范围重叠'):
        memory_choices.request(catalog(), request)
    with pytest.raises(ValueError, match='H.I.F.'):
        memory_choices.request(catalog(), {**request, 'hif': False})
    with pytest.raises(ValueError, match='无法识别'):
        memory_choices.request(catalog(), dict(action='run'))


def test_arena_picker_uses_current_card_branches_and_matches_the_campaign(directory):
    actor, = [i for i in directory['idols'] if i['role'] == 'hski' and '荆棘之路' in i['aliases']]
    assert actor['id'] == 'i_card-hski-3-018' and actor['plan'] == 3
    card, = [f for c in directory['cards'] for f in c['forms'] if f['name'] == '積み重ね+']
    assert card['limit'] == 3 and card['origin'] == 'ordinary' and card['cost'] == 60
    assert [len(b) for b in card['branches']] == [1, 3, 1]
    assert '\\n' not in card['branches'][0][0]['label']
    fields = dict(mode='all', arena='pair', partner='i_card-hski-3-015',
                  arena_stage='積み重ね+[1,2,0]@主；精一杯+', sub_rank='SS+', rank='SSS+',
                  support_items='星のリトルプリンス；おさぼりタオル', minimum_items='2',
                  vo='3360', hp='55')
    request = dict(action='validate', hif=True, options=fields, primary=actor['id'])
    plan = memory_choices.request(catalog(), request)
    assert plan['recommend']['main']['cost'] == 60
    assert plan['recommend']['sub']['cards'] == '精一杯+'
    with pytest.raises(ValueError, match='支援'):
        memory_choices.request(catalog(), dict(request, options=dict(fields, minimum_items='3')))
    with pytest.raises(ValueError, match='方案'):
        memory_choices.request(catalog(), dict(request, options=dict(fields, partner='i_card-amao-1-000')))
    with pytest.raises(ValueError, match='同一位偶像'):
        memory_choices.request(catalog(), dict(request, options=dict(fields, partner='i_card-amao-3-007')))
    restored = memory_choices.request(catalog(), dict(request, options=dict(fields, arena='off', stage='アドリブ')))
    assert restored == {'count': 1}


def test_sub_picker_matches_release_order_of_primary_and_includes_both_fes_skills(directory):
    options = json.loads((ASSETS / 'tasks/produce.json').read_bytes())['option']
    for name in {a['name'] for a in directory['idols']}:
        cases = options[name + '卡片']['cases']
        expected = [c['pipeline_override']['ProduceChooseIdol']['custom_recognition_param']['song_name']
                    for c in cases if 'ProduceChooseIdol' in c.get('pipeline_override', {})]
        assert [a['song'] for a in directory['idols'] if a['name'] == name] == expected
    skills = {form['name'] for card in directory['cards'] for form in card['forms']
              if form['owner'] == 'i_card-shro-3-018' and form['grade'] == 1}
    assert skills == {'わたしだけの思い出+', 'あなたがくれた夢+'}
