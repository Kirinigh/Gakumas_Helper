"""Link imports must preserve physical card copies and never import resource settings."""

import csv
import json
from types import SimpleNamespace
from pathlib import Path
from collections import Counter
from urllib.parse import urlencode

import pytest

from agent.route.arena_import import _customize
from agent.arena_winrate.stages import ContestStageCatalog
from agent.route.arena_campaign import prepare_job
from agent.route.memory_choices import request
from agent.production.state.catalog import catalog
from agent.route.chinai77_formation import MemoryBranches
from agent.arena_winrate._planner_catalog import Library
from agent.arena_winrate._planner_transfer import transfer
from agent.production.brain.arena_capacity import read_slots
from agent.production.brain.memory_targets import Memory, MemoryCatalog

ROOT = 'https://gktools.unoeins.org/zh-Hans/simulator?'
IDS = '816-709-87-752-99-163_818-864-117-752-762-599'
CUSTOM = '---3x1e54x1--_-14x1e18x1-31x1-3x1e54x1-17x1-'
SHARE = ROOT + f'stage=221&support_bonus=0.05&params=1800-2400-1200-50&items=442-73-363-141&cards={IDS}&customizations={CUSTOM}'
HIRO = 'i_card-shro-3-018'


def read(link, primary=HIRO, **options):
    fields = dict(mode='all', arena='pair', partner=HIRO, rank='SSS', sub_rank='SSS', hp='49',
                  tickets='0', pitems='天川ラーメン巡り')
    fields.update(options)
    before = dict(fields)
    result = request(catalog(), dict(action='import_deck', hif=True, primary=primary, options=fields, link=link))
    assert fields == before and result.keys() == {'arena_stage', 'count', 'custom_cards', 'steps', 'recommend', 'blocked'}
    return result


@pytest.fixture(scope='module')
def example():
    return read(SHARE)


def test_full_example_keeps_both_copies_and_five_independent_customizations(example):
    assert example['count'] == 12 and example['custom_cards'] == 5 and example['steps'] == 8
    assert not example['blocked'] and '@' not in example['arena_stage']
    assert example['arena_stage'].split('；') == [
        'わたしだけの思い出+', '大胆不敵+', 'シュプレヒコール+', '精神統一+[1,1,0]', 'アイドル宣言+', '国民的アイドル+',
        'あなたがくれた夢+', 'のんびりすやすや+[0,1,1]', '存在感+[1,0,0]', '精神統一+[1,1,0]', '脚光+[0,1,0]', '天賦の才+']
    assert all(v['customized'] == 2 for v in example['recommend'].values())
    assert sorted(v['support'] for v in example['recommend'].values()) == [0, 1]
    assert sorted(v['cost'] for v in example['recommend'].values()) == [768, 816]
    assert read(SHARE.replace('221', '222').replace('442-73-363-141', '0').replace('1200', '999')) == example


@pytest.mark.parametrize('order', ['pair', 'reverse'])
def test_farm_after_import_allows_inherent_swap_in_either_order(order, example):
    master = catalog()
    book = MemoryCatalog.load(master)
    fields = dict(mode='all', arena=order, partner=HIRO, arena_stage=example['arena_stage'])
    first = prepare_job(master, HIRO, fields)
    left, right = [list(read_slots(first.goals.config['recommend'][key]['cards'], master, book, 'exact'))
                   for key in (('main', 'sub') if order == 'pair' else ('sub', 'main'))]
    assert len(left) == len(right) == 6 and Counter(left + right) == Counter(first.goals.total)
    a = next(i for i, slot in enumerate(left) if slot.owner)
    b = next(i for i, slot in enumerate(right) if slot.owner)
    left[a], right[b] = right[b], left[a]

    def result(slots):
        return Memory(stage=tuple(s.name for s in slots), stage_custom=tuple(s.custom or (0, 0, 0) for s in slots))

    kept = first.goals.evaluate(result(left))
    assert kept['satisfied'] and kept['coverage'] == 6
    start = dict(job_id=1, sdk_success=True, confirmed_idol=HIRO)
    report = dict(status='settled', run_id='first', starts=dict(qualify=start, main=start),
                  arena_training=dict(step=first.step, qualifier=dict(passed=True)),
                  memory_settlement=dict(phase='complete', results=[kept], retained=0, settings=first.goals.settings()))
    step = first.next_step(json.loads(json.dumps(report)), lambda _: None)
    second = prepare_job(master, HIRO, fields, step=step)
    assert Counter(second.goals.slots) == Counter(right)
    assert second.goals.evaluate(result(right))['satisfied']
    assert not second.goals.evaluate(result(left))['satisfied']


def test_markdown_paste_and_empty_slots_and_base_cards(example):
    link = SHARE.replace('&', r'\&').replace('_', r'\_')
    assert read(f'| [{SHARE}]({link}) |\n| --- |') == example
    assert read(ROOT + urlencode(dict(cards='751-0-752', customizations='--54x2')))['arena_stage'] == '精神統一；精神統一+[0,2,0]'
    assert read(ROOT + 'cards=752-0_0-752')['arena_stage'] == '精神統一+；精神統一+'


def test_preview_does_not_switch_actor_or_change_mode_to_fit():
    mismatch = read(SHARE, primary='i_card-hski-3-018', partner='i_card-hski-3-018')
    assert '篠澤広' in mismatch['blocked'] and 'ガラクタロード' in mismatch['blocked']
    assert '主副' in read(SHARE, arena='main')['blocked']
    with pytest.raises(ValueError, match='4 张.*定制.*3 张'):
        read(SHARE, rank='SS+')


@pytest.mark.parametrize('bad', [
    'https://gktools.unoeins.org.fake/zh-Hans/simulator?cards=752', 'https://elsewhere.invalid/?cards=752',
    ROOT + 'cards=0-0', ROOT + 'cards=0-0&customizations=-1x1', ROOT + 'cards=752&cards=753',
    ROOT + 'cards=12345678', ROOT + 'cards=752-752&customizations=54x1', ROOT + 'cards=752_752&customizations=54x1',
    ROOT + 'cards=752&customizations=54x0', ROOT + 'cards=752&customizations=54x3',
    ROOT + 'cards=752&customizations=54x1e54x1', ROOT + 'cards=752&customizations=17x1',
    ROOT + 'cards=751&customizations=54x1', ROOT + 'cards=752-0-752-0-0-0-0',
    ROOT + 'cards=816_816', ROOT + 'cards=752_752_752', SHARE + '\n' + SHARE,
])
def test_bad_or_ambiguous_link_cannot_replace_a_draft(bad):
    with pytest.raises(ValueError):
        read(bad)


def test_effect_number_uses_each_card_native_branch_and_level(tmp_path):
    # Same price, opposite order in the two sources. The old training CSV
    # also calls the immediate preservation effect 89, while simulator links use 42.
    master = catalog()
    reader = MemoryBranches(SimpleNamespace(db=master))
    keys = {297: ('p_card-02-men-2_056', [21, 19]), 499: ('p_card-03-sup-2_093', [57, 89, 83])}
    codes, cards, steps = {}, [], []
    for key, numbers in keys.values():
        row, = (r for r in master.by_id('ProduceCard', key) if r['upgradeCount'] == 1)
        branches = row['produceCardCustomizeIds']
        cards.append(dict(id=key, upgradeCount=1, produceCardCustomizeIds=branches))
        for branch, number in zip(branches, numbers, strict=True):
            codes[branch] = number
            for record in master.by_id('ProduceCardCustomize', branch):
                steps.append({k: record[k] for k in ('id', 'customizeCount', 'producePoint', 'produceCardGrowEffectIds')})

    def evaluate(number, payload, *, altered=False):
        root = tmp_path / ('bad' if altered else 'ok')
        folder = root / 'data/runtime/node'
        if not folder.exists():
            folder.mkdir(parents=True)
            data = dict(master='test', ids=dict(customizations=codes),
                        tables=dict(ProduceCard=cards, ProduceCardCustomize=steps))
            if altered:
                steps[0]['produceCardGrowEffectIds'] = ['wrong-effect']
            (root / 'release.json').write_text(json.dumps(dict(data=dict(master='test', engine='v1'))))
            (folder / 'manifest.json').write_text(json.dumps(dict(master='test', revision='v1')))
            (folder / 'native-rules.json').write_text(json.dumps(data))
        return _customize(reader, keys[number][0], number, payload, gk_root=root)

    assert evaluate(297, {'21': 1}) == (1, 0, 0)
    assert evaluate(297, {'19': 1}) == (0, 1, 0)
    assert evaluate(499, {'42': 1}) == evaluate(499, {'89': 1}) == (0, 1, 0)
    assert evaluate(499, {'42': 1, '83': 1}) == (0, 1, 1)
    with pytest.raises(ValueError):
        evaluate(499, {'42': 1, '89': 1})
    with pytest.raises(ValueError):
        evaluate(297, {'42': 1})
    with pytest.raises(ValueError):
        evaluate(297, {'21': 1}, altered=True)


def test_training_uses_edited_member_and_keeps_sides_or_reports_reassignment(tmp_path):
    # Exercise the real training preflight with the share example from the memory
    # editor. Supply just the simulator catalog, without requiring a live bundle.
    folder = tmp_path / 'node_modules/gakumas-data/json'
    folder.mkdir(parents=True)
    assets = Path(__file__).resolve().parents[1] / 'assets/data'
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(schema_version=1, project='gakumas-tools', commit='a' * 40)))
    with (assets / 'skill_cards.csv').open(encoding='utf-8-sig', newline='') as stream:
        cards = [dict(id=int(row['id']), name=row['name'], rarity=row['rarity'], plan=row['plan'],
                      upgraded=row['upgraded'] == 'TRUE', unique=row['unique'] == 'TRUE', sourceType=row['sourceType'],
                      pIdolId=int(row['pIdolId'] or 0) or '', availableCustomizations=row['availableCustomizations'])
                 for row in csv.DictReader(stream) if row['id'] in IDS.replace('_', '-').split('-')]
    item = dict(id=442, name='すべてを賭けた輝き', upgraded=False, plan='sense', mode='stage',
                rarity='SSR', effects='score+=1', sourceType='pIdol', pIdolId=140)
    referenced = {code for card in cards for code in card['availableCustomizations'].split(',')}
    customs = json.loads((assets / 'customizations.json').read_bytes())
    supports = {73: '悔しさの象徴', 363: 'めちゃかわプリ', 141: 'とろけた時間'}
    tools = [dict(item, id=k, name=v, sourceType='support', pIdolId='', plan='free') for k, v in supports.items()]
    tables = dict(skill_cards=cards, p_items=[item, *tools], p_idols=[dict(id=140, idolId=7, title='ガラクタロード')],
                  idols=[dict(id=7, name='篠澤広')], customizations=[c for c in customs if str(c['id']) in referenced],
                  stages=[dict(id=221+i, season=58, stage=i+1, type='contest', plan='sense', preview=False, effects='',
                               criteria='0.2,0.4,0.4', turnCounts='3,3,6', firstTurns='1,0,0') for i in range(3)])
    for name, rows in tables.items():
        (folder / (name + '.json')).write_text(json.dumps(rows))
    season = ContestStageCatalog.from_bundle(tmp_path).resolve(58)
    lib = Library(SimpleNamespace(bundle_dir=tmp_path, commit='a' * 40, season=season))
    params = dict(season=58, stage=1, catalog=lib.component.commit)
    link = SHARE.replace('442-73-363-141', '442')
    data = transfer(dict(params, action='import', link=link), lib)['member']

    def train(*selected):
        before = json.dumps(data)
        result = transfer(dict(params, action='training', member=data), lib)
        assert result['primary'] == HIRO and json.dumps(data) == before
        fields = result['options']
        assert fields['attempts'] == fields['tickets'] == fields['retries'] == '0'
        names = [supports[k] for k in selected]
        assert fields['pitems'] == '；'.join([item['name'], *names]) and 'hp' not in fields
        assert fields['support_items'] == '；'.join(names)
        assert fields['minimum_items'] == str(min(2, len(names)))
        assert fields['partner'] == HIRO and fields['grade'] == 'exact'
        return fields, result['notice']

    options, note = train()
    assert '重新分配' in note and options['arena_stage'] == read(SHARE)['arena_stage']
    # A post-import edit reduces the second side to two ordinary tuned cards.
    data['customizationGroups'][1][2] = {}
    options, note = train()
    assert not note and options['arena'] == 'pair' and '存在感+@副' in options['arena_stage']
    assert options['arena_stage'].count('@主') == options['arena_stage'].count('@副') == 6
    data['pItemIds'] = [442, 0, 363, 0]
    one, _ = train(363)
    assert prepare_job(catalog(), HIRO, one).training.minimum_items == 1
    data['pItemIds'] = [442, 73, 363, 141]
    all_items, _ = train(*supports)
    first = prepare_job(catalog(), HIRO, all_items)
    assert first.training.minimum_items == 2 and len(first.training.support) == 3
    data['skillCardIdGroups'][0][4] = 0
    options, note = train(*supports)
    assert not prepare_job(catalog(), HIRO, options).training.support
    assert options['arena'] == 'reverse' and '先练副面' in note
    assert options['arena_stage'].count('@副') == 6 and options['arena_stage'].count('@主') == 5
    assert 'アイドル宣言' not in options['arena_stage']
