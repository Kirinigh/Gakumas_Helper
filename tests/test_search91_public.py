"""Synthetic public-prefix and isolated provider contract checks."""
from types import SimpleNamespace
from contextlib import contextmanager

import pytest

from agent.live_decision.high_score.chinai91_search import decide


class Sample:
    def clone(self):
        return Sample()

    @property
    def deck(self):
        return self

    def step(self, move, *, observe):
        if move[0] == 'select':
            self.numbers = move[1]
        elif hasattr(self, 'numbers'):
            self.select_choices.append(dict(effect_id='choose', picked_numbers=self.numbers))


class Planner:
    compare_single = False

    def __init__(self, lines, override=None):
        self.lines = lines
        self.override = override
        self.seen = []
        self.compared = None
        self.closed = False

    @contextmanager
    def planning(self, master, solver, position, parts, seed, stats):
        assert parts is False and seed == 1
        stats.update(objective='public', expansions=9)
        try:
            yield self
        finally:
            self.closed = True

    def propose(self, sample, seed, *, primary):
        self.seen.append((seed, primary))
        return self.lines

    def compare(self, prefixes, paired, candidates):
        self.compared = ([s for s, _ in paired], candidates)
        return self.override or candidates[-1]


def search(provider, *, rules=91, legal=(('play', 0), ('end',)), paired=(3, 4)):
    solver = SimpleNamespace(nat=SimpleNamespace(exam_rules_version=rules))
    position = dict(hand=[{'id': 'A'}], deck=[{'id': 'B'}], grave=[], lost=[], hold=[],
                    legal=list(map(list, legal)))
    return decide(None, solver, position, [(1, Sample()), (2, Sample())],
                  [(n, Sample()) for n in paired], set(legal), has_parts=False, provider=provider)


def test_only_legal_unique_first_actions_compete_on_unseen_draws():
    planner = Planner([[('drink', 0)], [('play', 0), ('end',)], [('play', 0)], [('end',)]])
    result = search(planner)
    assert planner.closed
    assert planner.seen == [(1, True), (2, False)]
    assert planner.compared == ([3, 4], ((('play', 0), ()), (('end',), ())))
    assert result['action'] == ('end',)
    assert result['targets'] == []
    assert result['evaluation']['rules'] == 91
    assert result['evaluation']['score_parts'] == 'unknown'
    assert result['evaluation']['public_candidates'] == 2


def test_target_identity_uses_known_pile_and_form():
    planner = Planner([[('select', [2]), ('play', 0)]])
    result = search(planner)
    assert planner.compared is not None
    assert result['targets'] == [dict(effect='choose', cards=[dict(zone='deck', card={'id': 'B'})])]


@pytest.mark.parametrize('line', [
    [('select', [3]), ('play', 0)],
    [('select', [0]), ('play', 0)],
    [('play', False)],
    [('play', 9)],
    [('drink', 1)],
])
def test_provider_cannot_return_unobserved_moves(line):
    planner = Planner([line])
    with pytest.raises(ValueError, match='no_legal_public_prefix'):
        search(planner)
    assert planner.closed


@pytest.mark.parametrize('settings, reason', [
    ({'rules': 77}, 'wrong_exam_rules'),
    ({'paired': (1, 4)}, 'incomplete_sample_bank'),
    ({'paired': (3,)}, 'incomplete_sample_bank'),
    ({'legal': (('end',), ('end',))}, 'changed_legal_actions'),
    ({'legal': (('play', False),)}, 'changed_legal_actions'),
])
def test_refuse_invalid_inputs_before_proposals(settings, reason):
    planner = Planner([])
    with pytest.raises(ValueError, match=reason):
        search(planner, **settings)
    assert not planner.seen


def test_cannot_nominate_new_action_during_comparison():
    planner = Planner([[('play', 0)], [('end',)]], override=(('drink', 0), ()))
    with pytest.raises(ValueError, match='unverified_exam_proposal'):
        search(planner)
    assert planner.closed
