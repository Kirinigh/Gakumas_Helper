"""Check the HIF11 data release against GKH's rule-77 input boundary, without HIF11 inference."""
import io
import os
import csv
import sys
import json
import runpy
from pathlib import Path
from collections import defaultdict

import pytest
from test_chinai77_state import tracker, catalogue  # noqa: F401
from test_chinai77_bundle import bundle  # noqa: F401

from agent.route import chinai77_hif8_worker
from agent.route.chinai77_hif8 import _Stream
from agent.route.chinai77_bundle import final_scores
from agent.route.chinai77_roster import MemorySkills, issued
from agent.live_decision.hiro_runtime import hiro_module
from tools.task276.verify_chinai_hif11 import reports, contents, _check_discard


@pytest.fixture(scope='module')
def release():
    path = os.environ.get('CHINAI_HIF11_FIXTURE')
    if not path:
        pytest.skip('set CHINAI_HIF11_FIXTURE to the optional local HIF11 data archive')
    return contents(Path(path))


def _table(files, stem):
    return csv.DictReader(io.StringIO(files[f'验证数据/{stem}.csv'].decode('utf-8-sig')))


def test_hif11_scores_separate_round_increments_from_final_rating(release, bundle):
    # The two columns of round contributions are distinct from both the raw
    # battle scores and the displayed ranking points. Reuse the pinned rule
    # code independently of the release's summed rating and score ratios.
    module = bundle.root / 'build/pick-preflight-upstream/runtime-77/GakumasCLI/produce/produce_effects.py'
    effects = runpy.run_path(str(module))
    rating = effects['hif_rating']

    def r1(points):
        return rating([0, 0, 0], 0, points, 0) + 2000

    def r2(points):
        # Isolate the contribution. The report already includes post-exam stars.
        return rating([0, 0, 0], 0, 0, points) + 2000 - effects['hif_star_gain'](points) * 15 // 2

    checked = doubled = 0
    for table in ('主对照', '特殊槽位', '事件开关'):
        # The event-on half repeats a subset of the main table.
        versions = ('HIF11_off',) if table == '事件开关' else ('HIF9', 'HIF10', 'HIF11')
        for row in _table(release, table):
            for v in versions:
                first, second = (int(row[v + '_raw' + n]) for n in '12')
                points = first * 6 // 5
                assert final_scores('r1', points)['raw_score'] == first
                assert final_scores('r2', second)['raw_score'] == second
                assert (r1(points), r2(second)) == (int(row[v + '_r1']), int(row[v + '_r2']))
                doubled += r1(points * 6 // 5) != r1(points)
                checked += 1
    assert (checked, doubled) == (496, 320)
    # The rating routine rounds twice. Its internal score need not be
    # the unique original raw score, even for a reversible display value.
    assert final_scores('r1', 840400)['raw_score'] == 700334
    assert r1(840400) == 4000


def test_hif11_static_replay_has_two_separate_consult_actions_and_distinct_training_exams(release):
    model = json.loads(release['模型/summary.json'])['checkpoints']['latest.pt']
    audit = reports(release, model)
    two, none = (audit['examples'][key] for key in ('实带两条', '无词条'))
    assert (two['menus'], none['menus']) == (136, 111)
    assert two['event_changes'] == [26, 77, 107] and none['event_changes'] == [103]
    assert two['consult_discards'] == [dict(step=79, slot_one_based=4, price=35),
                                       dict(step=81, slot_one_based=4, price=100)]
    assert none['consult_discards'] == [dict(step=65, slot_one_based=3, price=70),
                                        dict(step=67, slot_one_based=4, price=75)]
    assert (audit['holdout'], audit['selection_training']['exams']) == (568, 384)


def test_consult_proactive_discard_requires_the_original_slot_shelf_and_two_balances():
    def shop(step, bottles, choice, pp):
        actions = [f'丢掉第 {i} 瓶 {label}' for i, label in enumerate(bottles, 1)]
        return dict(page=('选拔', 19, '咨询'), step=step, actions=actions[::-1], choice=choice, pp=pp)

    before = shop(65, 'ABAB', '丢掉第 3 瓶 A', 184)
    buy = shop(66, 'ABB', '买 A（70P）', 184)
    after = shop(67, 'ABBA', '丢掉第 4 瓶 A', 114)
    assert _check_discard(before, buy, after) == dict(step=65, slot_one_based=3, price=70)
    for changed in [dict(before, choice='丢掉第 1 瓶 A'), dict(before, pp=114),
                    dict(before, actions=before['actions'][1:]), dict(before, page=('轮间', 8, '轮间商店'))]:
        with pytest.raises(ValueError):
            _check_discard(changed, buy, after)
    with pytest.raises(ValueError):
        _check_discard(before, buy, dict(after, pp=184))


def _support(n):
    return f's_card-{3 if n > 0 else 2}-{abs(n):04d}'


def _ordinary(code, grade):
    if code == 'pp':
        effect = 'initial-produce_point_addition_disable_trigger'
    else:
        axis = {'Vo': 'vocal', 'Da': 'dance', 'Vi': 'visual'}[code[1:]]
        effect = {'i': 'initial-' + axis + '_addition', 'g': 'no_description-' + axis + '_growth_rate_addition'}[code[0]]
    return f'memory_ability-p_memory_skill-common-p_trigger-produce_start-{effect}-{grade:02d}-001-001', 1


def _synthetic(spec, base, versions, cards, targets):
    """Exercise the declared fields. No guesses about the author's unshipped loader defaults."""
    profile = spec['profile']
    team = [dict(id=_support(n), level=level, limit_rank=rank, rental=i == 5)
            for i, (n, level, rank) in enumerate(zip(spec['team'], profile['levels'], profile['ranks'], strict=True))]
    variant = versions[str(int(spec['adlib']))]
    memories = []
    equipped = [None] * 4 if spec['hif'] == [] else spec['hif']
    for gift, up, codes, grades, target in zip(spec['carry'], profile['upgrades'], spec['ordinary'],
                                              profile['grades'], equipped, strict=True):
        name = gift.removeprefix('^')
        cid, = cards[name]
        options = variant['gifts'][name]['custom']
        mods = []
        if mark := spec['cz'].get(name):
            key, = [key for key, level, _ in options if mark[0] in key and level == mark[1]]
            mods.append(dict(id=key, customize_count=mark[1]))
        ids = [_ordinary(c, g) for c, g in zip(codes, grades, strict=True)]
        if target:
            assert target in variant['targets']
            ids.append(targets[target])
        memories.append(dict(produce_card=dict(id=cid, upgrade_count=up, customizes=mods),
                             produce_card_phase_type=1 if gift.startswith('^') else 2,
                             abilities=[dict(id=k, level=v) for k, v in ids]))
    return dict(idol=dict(base['idol'], potential_rank=profile['potential']), account=base['account'],
                supports=team, memories=memories)


def _project(tracker, skills, source):
    icons = hiro_module('vision.memory_icons')
    idol, account = source['idol'], source['account']
    tracker.update(level_limit_rank=idol['level_limit_rank'], potential_rank=idol['potential_rank'],
                   dearness_level=account['dearness_level'], growth_panel=account['growth_panel'])
    team = [dict(support_card_id=s['id'], level=s['level'], limit_rank=s['limit_rank']) for s in source['supports']]
    inventory, seen = [], []
    for i, row in enumerate(source['memories']):
        card = row['produce_card']
        refs = [(a['id'], a['level']) for a in row['abilities']]
        # The release gives machine identifiers. Feed their full printed effects to GKH.
        texts = [skills.by_id[ref] for ref in refs]
        banner = [t for t in texts if t.startswith('試験ごとに')]
        abilities = skills.read(dict(abilities=texts, ability=next(iter(banner), None)), banner)
        assert sorted((a['id'], a['level']) for a in abilities) == sorted(refs)
        inventory.append(dict(card=dict(card, card_id=card['id']), abilities=abilities,
                              timing={1: 'start', 2: 'mid'}[row['produce_card_phase_type']],
                              customized=bool(card['customizes'])))
        seen.append(dict(slot=i, card=icons.card_key(card['id']), known=True))
    form = issued(tracker, team, inventory, seen, [], icons)
    assert form['supports'] == source['supports']
    for actual, expected in zip(form['memories'], source['memories'], strict=True):
        assert actual['produce_card'] == expected['produce_card']
        assert actual['produce_card_phase_type'] == expected['produce_card_phase_type']
    assert 'prima_stella' not in form['idol'] and 'producer_level' not in form['account']
    tracker.bind_formation(form)
    facts = tracker.export_state()['facts']
    original = [a for memory in source['memories'] for a in memory['abilities']]
    assert facts['memory_enchants'] == tracker.memory_enchants(original)
    return dict(preflight=form, state={k: facts[k] for k in ('memory_cards', 'memory_enchants')})


def _cases(files):
    for kind, stem in (('常规', '主对照'), ('特殊', '特殊槽位')):
        families = json.loads(files[f'验证数据/{kind}独测编成.json'])
        for row in _table(files, stem):
            name, choice = row['family'], row['actual']
            family = families[name]
            yield (name, choice), dict(family['spec'], hif=family['choices'][choice])
        if kind == '常规':
            reference = json.loads(files['模型/通用参考.json'])['reference']
            for row in _table(files, '能力组合'):
                spec = families[row['key']]['spec']
                assert int(spec['adlib']) == int(row['mode'])
                for key in ('reference', 'subA', 'subB'):
                    labels = row[key + '_choice'].split(' / ')
                    if key == 'reference':
                        assert labels == reference[row['mode']]
                    yield (row['key'], key), dict(spec, hif=labels)
    for stem in ('混合槽位示例', '无词条与限定池', '计算器/开局补充示例', '合成配置示例'):
        sample = json.loads(files[stem + '.json'])
        yield (stem, 'actual'), sample['actual']
        for name, spec in sample.get('alternatives', {}).items():
            yield (stem, name), spec


def test_hif11_issued_and_all_holdout_rosters_at_the_rule77_boundary(tracker, bundle, release):
    files = release
    catalog = json.loads(files['模型/编成目录.json'])
    reference = json.loads(files['完整格式示例.json'])['actual']['issued']
    supports = {s['id']: s['name'] for s in tracker.db.rows('SupportCard')}
    for key, row in catalog['support'].items():
        assert supports[_support(int(key))] == row['name']
    cards = defaultdict(list)
    for card in tracker.db.rows('ProduceCard'):
        if card['upgradeCount'] == 0 and card['planType'] in ('ProducePlanType_Plan1', 'ProducePlanType_Common'):
            cards[card['name']].append(card['id'])
    skills, targets = MemorySkills(tracker), {}
    for variant in catalog['versions'].values():
        for label in variant['gifts']:
            assert len(cards[label]) == 1
        for label in variant['targets']:
            cid, = cards[label]
            targets[label], = [(a, lv) for (a, lv), text in skills.by_id.items()
                               if label + '使用後' in text and a.startswith('memory_ability-')
                               and tracker.memory_enchants([dict(id=a, level=lv)]) == [f'enchant-p_ef-hif_memory-{cid}-enc02']]
    worker = _Stream([sys.executable, '-I', '-B', '-S', '-X', 'utf8', '-u',
                      chinai77_hif8_worker.__file__, '--jsonl'], bundle.root)
    try:
        assert worker.receive() == dict(ready=True)
        assert worker.send(_project(tracker, skills, reference)) == dict(verified=True, off_plan=[])
        cases = list(_cases(files))
        assert len({label for label, _ in cases}) == len(cases) == 144 + 72 + 7
        for label, spec in cases:
            form = _synthetic(spec, reference, catalog['versions'], cards, targets)
            check = _project(tracker, skills, form)
            assert len(check['state']['memory_enchants']) == len({t for t in spec['hif'] if t}), label
            assert worker.send(check) == dict(verified=True, off_plan=[]), label
    finally:
        worker.close()
