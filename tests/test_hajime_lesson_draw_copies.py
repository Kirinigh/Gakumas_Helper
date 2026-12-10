"""Opening card ownership bounds for partially observed Hajime lessons."""

import json
from types import SimpleNamespace
from collections import Counter

import pytest

from agent.live_decision import cultivation_maa_exam as cultivation


def test_initial_lesson_draw_copies_use_the_mode_and_opening_replacement(monkeypatch):
    idol = 'i_card-test'
    effects = [{'produceId': 'produce-003', 'examEffectType': 'concentration', 'examInitialDeckId': 'shared'}]
    tables = {
        ('IdolCard', idol): {'examEffectType': 'concentration', 'examInitialDeckId': 'other'},
        ('ExamInitialDeck', 'shared'): {'produceCardIds': ['p_card-basic', 'p_card-basic', 'p_card-other'],
                                        'produceCardUpgradeCounts': [0, 0, 1]},
        ('ExamInitialDeck', 'other'): {'produceCardIds': ['p_card-fallback']},
    }
    catalog = SimpleNamespace(one=lambda table, key: tables[table, key], rows=lambda _: effects)
    monkeypatch.setattr(cultivation, 'hiro_module', lambda _: SimpleNamespace(IDOL_START_CHANGE={
        idol: (('p_card-basic',), 'p_card-replacement', 1),
    }))

    assert cultivation.initial_lesson_draw_copies(catalog, produce='produce-003', idol=idol) == Counter({
        ('p_card-basic', 0): 1, ('p_card-replacement', 1): 1, ('p_card-other', 1): 1,
    })
    assert cultivation.initial_lesson_draw_copies(catalog, produce='produce-002', idol=idol) == Counter({
        ('p_card-fallback', 0): 1,
    })
    effects.append(effects[0])
    assert not cultivation.initial_lesson_draw_copies(catalog, produce='produce-003', idol=idol)


def _trace(tmp_path, steps):
    (tmp_path / 'steps.jsonl').write_text('\n'.join(map(json.dumps, steps)), encoding='utf-8')
    return tmp_path / 'native-exam.json'


def _acquire(seq, wire, grade, *, observed_grade=None):
    offer = {'kind': 'CARD_ACQUIRE', 'origin': 'action', 'seq': seq,
             'args': {'card_id': wire, 'upgrade': grade}}
    confirmation = {'kind': 'CARD_ACQUIRE', 'origin': 'observed', 'confirmed': True, 'ref': {'paired': seq},
                    'args': {'card_id': wire, 'upgrade': grade if observed_grade is None else observed_grade}}
    return [{'execution': {'ok': True}, 'events': [offer]}, {'events': [confirmation]}]


def test_targeted_removal_preserves_other_starting_copies_and_confirmed_rewards(tmp_path):
    starting = Counter({('p_card-deleted', 0): 2, ('p_card-starter', 0): 2})
    args = {'card_id': 'p_card-deleted', 'upgrade': 0}
    choice = {'kind': 'CARD_DELETE', 'origin': 'action', 'seq': 26, 'args': args}
    result = {'kind': 'SHOP_DELETE', 'origin': 'observed', 'confirmed': True, 'ref': {'paired': 26}, 'args': args}
    execution = {'ok': True, 'action': {'kind': 'ShopBuy', 'args': {'service': 'delete'}}}
    path = _trace(tmp_path, [
        *_acquire(20, 'p_card-earned', 1),
        *_acquire(22, 'p_card-conflicting-grade', 1, observed_grade=0),
        {'execution': execution, 'events': [choice]},
        {'events': [result]},
    ])

    assert cultivation.confirmed_lesson_draw_copies(path, starting_copies=starting) == Counter({
        ('p_card-deleted', 0): 1, ('p_card-starter', 0): 2, ('p_card-earned', 1): 1,
    })
    assert starting['p_card-deleted', 0] == 2


@pytest.mark.parametrize('kind, args, ref, unaffected', [
    ('CARD_UPGRADE', {'card_id': 'p_card-target', 'upgrade': 1}, {'page': 'UPGRADE_RESULT'}, 1),
    ('CARD_CHANGE', {'remove_card_id': 'p_card-target', 'remove_upgrade': 0,
                     'card_id': 'p_card-unconfirmed-new'}, {}, 1),
    ('CARD_DELETE', {'card_id': 'p_card-target'}, {}, 0),
])
def test_observed_change_debits_only_its_possible_source_forms(tmp_path, kind, args, ref, unaffected):
    starting = Counter({('p_card-target', 0): 2, ('p_card-target', 1): 1, ('p_card-other', 0): 2})
    path = _trace(tmp_path, [{'events': [{'kind': kind, 'origin': 'observed', 'confirmed': True,
                                         'args': args, 'ref': ref}]}])

    copies = cultivation.confirmed_lesson_draw_copies(path, starting_copies=starting)
    assert copies['p_card-target', 0] == 1
    assert copies['p_card-target', 1] == unaffected
    assert copies['p_card-other', 0] == 2
    assert copies['p_card-unconfirmed-new', 0] == 0


def test_unpaired_memory_result_could_upgrade_a_known_lower_form(tmp_path):
    base, earned, other = ('p_card-same', 0), ('p_card-same', 1), ('p_card-other', 0)
    path = _trace(tmp_path, [{'events': [{
        'kind': 'CARD_ACQUIRE', 'origin': 'observed', 'confirmed': True,
        'args': {'card_id': earned[0], 'upgrade': earned[1], 'memory_effect': True},
    }]}])

    assert cultivation.confirmed_lesson_draw_copies(path, starting_copies=Counter({base: 2, other: 1})) == Counter({
        base: 1, other: 1,
    })


@pytest.mark.parametrize('mutation', [
    {'events': [{'kind': 'CARD_AUTO_PROCESS'}]},
    {'events': [{'kind': 'UNMODELED_CHANGE', 'args': {'field': 'produce.deck_size'}}]},
    {'execution': {'ok': True, 'action': {'kind': 'ShopBuy', 'args': {'service': 'delete'}}}},
])
def test_unidentified_mutation_discards_prior_bounds_but_new_pairs_rebuild_them(tmp_path, mutation):
    starting = Counter({('p_card-starter', 0): 2})
    path = _trace(tmp_path, [*_acquire(20, 'p_card-old', 1), mutation, *_acquire(30, 'p_card-new', 0)])

    assert cultivation.confirmed_lesson_draw_copies(path, starting_copies=starting) == Counter({('p_card-new', 0): 1})
    assert cultivation.confirmed_lesson_draw_copies(path.parent / 'missing' / path.name, starting_copies=starting) is None


@pytest.mark.parametrize('contents', ['', '{malformed-json}\n'])
def test_absent_or_invalid_trace_is_not_empty_permanent_evidence(tmp_path, contents):
    path = tmp_path / 'native-exam.json'
    path.with_name('steps.jsonl').write_text(contents, encoding='utf-8')

    assert cultivation.confirmed_lesson_draw_copies(path, starting_copies=Counter({('p_card-starter', 0): 1})) is None
