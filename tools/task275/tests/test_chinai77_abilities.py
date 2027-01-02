"""Ability-list reads use the real Hiro master and GKH reward interpreter, without inputs."""
from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from agent.route.chinai77_state import ChinaiState
from agent.route.chinai77_abilities import read_abilities

_BODIES = (
    '試験ごとに、以降2回まで、軽い足取り使用後、スキルカード使用数追加+1',
    '試験ごとに、以降1回まで、シュプレヒコール使用後、ランダムな山札か捨札の眠気を除外に移動',
    '試験ごとに、以降1回まで、始まりの合図使用後、スキルカード使用数追加+1・スキルカードを引く',
    '試験ごとに、以降1回まで、演出計画使用後、ランダムな山札か捨札の眠気を除外に移動',
)


@pytest.fixture(scope='module')
def tracker():
    from agent.production import paths as rule_paths
    rule_paths.prepare_rules()
    from gakumas_exam.master import Master
    master = Master()
    try:
        yield ChinaiState(master)
    finally:
        master.catalog.db.close()


def _pages(monkeypatch, bodies=_BODIES):
    from agent.production.vision import ocr

    images = [np.zeros((1280, 720, 3), dtype=np.uint8) for _ in range(3)]
    texts = [[] for _ in images]
    artwork = np.random.default_rng(77).integers(0, 256, size=(4, 28, 97, 3), dtype=np.uint8)

    def add(page, text, y, x=175):
        texts[page].append(NS(text=text, rect=NS(center=(x, y))))

    # Deliberately put the stat rows in a different order to their banners.
    for y, index in ((110, 3), (220, 0)):
        add(0, '初期ボーカル上昇+' + ('25' if index == 0 else '15'), y)
        images[0][y-12:y+16, 569:666] = artwork[index]
    for page, indices in ((1, (0, 1)), (2, (1, 2, 3))):
        for n, i in enumerate(indices):
            y = 200 + n * 125
            add(page, bodies[i][:22], y - 24)
            add(page, 'F', y, x=50)
            add(page, bodies[i][22:], y)
            add(page, 'H.I.F専用 重複発動不可', y + 24)
            images[page][y-14:y+14, 568:665] = artwork[i]
        add(page, 'アビリティ順', 1080)
    lookup = {id(image): rows for image, rows in zip(images, texts, strict=True)}
    monkeypatch.setattr(ocr, 'screen_texts', lambda image: lookup[id(image)])
    return images


def _entry(i, cid, stat, effect):
    return dict(ability=_BODIES[i] + '…', ability_truncated=True, abilities=[dict(text=f'初期ボーカル上昇+{stat}')],
                card=dict(card_id=cid, upgrade=1), timing='start' if not i else 'mid',
                customized=True, effect=effect)


def _first():
    return _entry(0, 'p_card-01-act-1_002', 25, ['センスのみ', '+パラメータ+9', '好調5ターン'])


def _last():
    return _entry(3, 'p_card-01-men-2_011', 15, ['センスのみ', '体力消費3', '元気+9', '好調9ターン',
                                                '次のターン、スキルカードを2枚引く', '2ターン後、スキルカードを引く'])


def test_complete_effect_body_maps_counts_not_card_name_or_enchant_suffix(tracker, monkeypatch):
    pages = _pages(monkeypatch)
    facts = read_abilities(tracker, pages, None)
    assert facts == dict(memory_enchants=tracker.memory_enchants(_BODIES))
    counts = []
    for key in facts['memory_enchants']:
        effect, = tracker._by_id('ProduceExamStatusEnchant', key)['produceExamEffectIds']
        counts.append(tracker._by_id('ProduceExamEffect', effect)['effectCount'])
    assert counts == [2, 1, 1, 1]
    for partial in ([], pages[:2], [None, pages[-1], pages[-1]]):
        assert read_abilities(tracker, partial, None) == {}
    for invalid in (_BODIES[0].replace('2回', '1回'), _BODIES[0].replace('追加+1', '追加+2'), _BODIES[0][:-3]):
        assert read_abilities(tracker, _pages(monkeypatch, [invalid, *_BODIES[1:]]), None) == {}


def test_artwork_links_stats_to_inventory_and_two_custom_rewards(tracker, monkeypatch):
    pages = _pages(monkeypatch)
    other = dict(_first(), abilities=[dict(text='初期ボーカル上昇+15')], customized=False)
    inventory = dict(entries=[other, _last(), _first(), _first()])
    before = deepcopy((inventory, tracker.export_state()))
    facts = read_abilities(tracker, pages, inventory)
    assert (inventory, tracker.export_state()) == before
    first, = facts['memory_cards']['1']
    last, = facts['memory_cards']['2']
    assert first['id'] == 'p_card-01-act-1_002'
    assert first['cz'] == [['p_card_custom-040_040_070-g_effect-parameter_buff_turn_add-1-'
                            'g_effect-parameter_buff_turn_add-2-g_effect-parameter_buff_turn_add-4', 2]]
    # The card supplied by a memory is independent of the card triggering its effect.
    assert last['id'] == 'p_card-01-men-2_011'
    assert last['cz'] == [['p_card_custom-040_070-g_effect-parameter_buff_turn_add-1-g_effect-parameter_buff_turn_add-3', 2]]


def test_partial_or_ambiguous_inventory_never_proves_an_empty_reward(tracker, monkeypatch):
    pages = _pages(monkeypatch)
    for alternate in (dict(_first(), timing='mid'), dict(_first(), effect=[]), dict(_first(), customized=False)):
        facts = read_abilities(tracker, pages, dict(entries=[_first(), alternate, _last()]))
        assert set(facts['memory_cards']) == {'2'}
        assert facts['memory_enchants'] == tracker.memory_enchants(_BODIES)
    inv = dict(entries=[_first(), _last()])
    for images, inventory in ((pages, {}), (pages[1:], inv), (pages, dict(entries=[dict(_first(), abilities=[])]))):
        assert read_abilities(tracker, images, inventory) == dict(memory_enchants=tracker.memory_enchants(_BODIES))
    pages[0][:] = 0
    assert read_abilities(tracker, pages, inv) == dict(memory_enchants=tracker.memory_enchants(_BODIES))
