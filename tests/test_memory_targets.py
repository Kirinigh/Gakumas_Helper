from types import SimpleNamespace

import pytest

from agent.production.brain.memory_targets import Memory, MemoryCatalog, parse_plan

CARD = '軌道修正'
OTHER = 'アドリブ'
HIF = '試験ごとに、以降2回まで、アドリブ使用後、スキルカード使用数追加+1'
INITIAL = '初期ボーカル上昇+'
BONUS = 'ビジュアルパラメータボーナス+'
PASSIVE = '【センス専用】最終オーディション開始時、50%の確率で集中+1'


@pytest.fixture
def catalog():
    return MemoryCatalog(
        {(name, n): name + '+' * n for name in (CARD, OTHER) for n in range(2)},
        {INITIAL + '15', INITIAL + '20', BONUS + '2.1%', BONUS + '2.8%', PASSIVE},
        {HIF},
    )


def plan(catalog, **fields):
    return parse_plan({'mode': 'all', **fields}, catalog, hif=True)


def test_join_memory_skills_by_id_and_level():
    tables = {
        'MemoryAbility': [dict(skillId='a', level=2), dict(skillId='b', level=1)] * 2,
        'ProduceSkill': [
            dict(id='a', level=1, produceTriggerId1='begin', produceDescriptions=[dict(text=INITIAL + '10')]),
            dict(id='a', level=2, produceTriggerId1='begin', produceDescriptions=[dict(text=INITIAL), dict(text='<nobr>15</nobr>')]),
            dict(id='b', level=1, produceTriggerId1='p_trigger-start_audition-for_hif_memory',
                 produceDescriptions=[dict(text=HIF + 'H.I.F専用　重複発動不可')]),
        ],
        'ProduceCard': [dict(id='a', upgradeCount=n, name=CARD + '＋' * n) for n in (1, 2, 3)],
        'ProduceItem': [],
    }
    catalog = MemoryCatalog.load(SimpleNamespace(rows=tables.__getitem__))
    assert catalog.ordinary == {INITIAL + '15'}
    assert catalog.hif == {HIF}
    assert catalog.cards == {('a', 1): CARD + '+'}


def test_inactive_or_no_goals_ignores_stale_fields(catalog):
    assert parse_plan({'mode': 'off', 'stage': 'unknown', 'attempts': -1}, None, hif=False) is None
    assert plan(catalog, stage='  ', tickets=1) is None
    assert plan(catalog, inherited=CARD).tickets == plan(catalog, inherited=CARD).attempts == 0


@pytest.mark.parametrize('fields', [
    dict(mode='bad'), dict(inherited='軌道'), dict(grade='auto'), dict(hif='アド'),
    dict(stage='軌道修正*0'), dict(stage='軌道修正*'), dict(stage='軌道修正*2;軌道修正'),
    dict(ordinary='50%の確率で集中+1'), dict(inherited='軌道修正;アドリブ'),
    dict(attempts=True), dict(tickets=1.5), dict(attempts='-1'), dict(tickets=100),
    dict(keep='whatever'), dict(stage='軌道修正;軌道修正+', grade='minimum'),
])
def test_invalid_or_overlapping_goals_do_not_authorize_a_miss(catalog, fields):
    with pytest.raises(ValueError, match='回忆结算'):
        plan(catalog, **{'inherited': CARD, **fields})


def test_ambiguous_trigger_and_other_routes(catalog):
    with pytest.raises(ValueError, match='H.I.F.'):
        parse_plan(dict(mode='any', hif=OTHER), catalog, hif=False)
    catalog.hif.add(HIF.replace('2回', '3回'))
    with pytest.raises(ValueError, match='专用能力'):
        plan(catalog, hif=OTHER)


@pytest.mark.parametrize('mode, hit', [('all', False), ('any', True)])
def test_distinct_sources_grade_and_quantities(catalog, mode, hit):
    rules = plan(catalog, mode=mode, inherited=CARD + '＋', ordinary=INITIAL + '15；' + PASSIVE,
                 hif=OTHER, stage='軌道修正+×2;アドリブ*1', attempts='2', tickets=1)
    memory = Memory(CARD + '+', (PASSIVE, INITIAL + '20'), HIF, (CARD + '+', CARD + '+', OTHER, OTHER))
    evaluation = rules.evaluate(memory)
    assert evaluation['matches'] == [True, False, True, True, True, False]
    assert evaluation['hits'] == 4 and evaluation['satisfied'] is hit
    assert rules.attempts == 2 and rules.tickets == 1
    assert rules.settings()['targets'][3]['text'] == HIF


def test_grade_and_count_are_independent(catalog):
    cards = Memory(CARD + '+', stage=(CARD + '+', CARD + '+', CARD, CARD + '+'))
    options = dict(inherited=CARD, stage=CARD + '×2')
    assert plan(catalog, **options).evaluate(cards)['matches'] == [False, False]
    assert plan(catalog, **options, grade='minimum').evaluate(cards)['matches'] == [True, False]
    assert plan(catalog, **options, quantity='minimum').evaluate(cards)['matches'] == [False, False]
    assert plan(catalog, **options, grade='minimum', quantity='minimum').evaluate(cards)['satisfied']


@pytest.mark.parametrize('extra', ['++', '＋＋＋'])
def test_temporary_grades_never_become_goals_or_spendable_misses(catalog, extra):
    for field in ('inherited', 'stage'):
        with pytest.raises(ValueError, match='临时强化'):
            plan(catalog, **{field: CARD + extra}, grade='minimum')
    rules = plan(catalog, inherited=CARD + '+', stage=CARD + '+', grade='minimum', attempts=2, tickets=2)
    assert all(t.matches == {CARD + '+'} for t in rules.targets)
    assert rules.evaluate(Memory(CARD + extra, stage=(CARD + '+',)))['satisfied'] is None
    assert rules.evaluate(Memory(CARD + '+', stage=(CARD + '+', OTHER + extra)))['satisfied'] is None


def test_numeric_lower_bound_does_not_mix_chance_effect_or_attribute(catalog):
    first = PASSIVE.replace('最終', '1次')
    second = PASSIVE.replace('最終', '2次')
    catalog.ordinary.update((first, second))
    assert plan(catalog, value='minimum', ordinary=first).evaluate(Memory(ordinary=(second,)))['matches'] == [False]
    options = dict(value='minimum', ordinary=INITIAL + '14;' + BONUS + '2.2%;' + PASSIVE.replace('50%', '40%'))
    rules = plan(catalog, **options)
    assert rules.evaluate(Memory(ordinary=(INITIAL + '15', BONUS + '2.1%', PASSIVE)))['matches'] == [True, False, True]
    assert rules.evaluate(Memory(ordinary=(BONUS + '2.8%',)))['matches'] == [False, True, False]
    with pytest.raises(ValueError, match='普通词条'):
        plan(catalog, value='minimum', ordinary=PASSIVE.replace('集中', 'やる気'))


def test_incomplete_goals_never_count_as_spendable_miss_or_as_a_winner(catalog):
    best = plan(catalog, inherited=CARD, hif=OTHER, keep='best')
    unknown = best.evaluate(Memory(OTHER))
    assert unknown['matches'] == [False, None] and unknown['satisfied'] is None
    original = best.evaluate(Memory(OTHER, hif=HIF))
    tie = best.evaluate(Memory(OTHER, hif=HIF))
    preferred = best.evaluate(Memory(CARD, hif=HIF))
    assert best.winner([original, unknown]) is None
    assert best.winner([original, tie]) == 0
    assert best.winner([original, preferred, preferred]) == 1
    assert plan(catalog, inherited=CARD).winner([original, preferred]) is None
