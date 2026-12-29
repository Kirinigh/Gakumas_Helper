"""Synthetic formation views for optional HIF packages. No game, models or installed master."""
from copy import deepcopy
from types import SimpleNamespace as NS
from contextlib import nullcontext

import pytest

from agent.route.chinai77_state import ChinaiState
from agent.route.chinai77_roster import issued, preflight_formation
from agent.route.chinai77_state_master import IDOL, PANEL


class Catalogue:
    def __init__(self, idol):
        self.tables = {
            'IdolCard': [dict(id=idol, characterId='test', maxIdolCardLevelLimitRank='rank__6',
                              produceCardId='unique', secondProduceCardId='', idolCardLevelLimitStatusUpId='ranks',
                              produceStepAuditionDifficultyId='standard')],
            'IdolCardLevelLimitStatusUp': [
                dict(id='ranks', rank='rank__3', effectTypes=['IdolCardLevelLimitEffectType_ProduceCardUpgrade']),
                dict(id='ranks', rank='rank__6', effectTypes=['IdolCardLevelLimitEffectType_SecondProduceCardUpgrade']),
            ],
            'CharacterDearnessLevel': [dict(characterId='test', dearnessLevel=25, produceSkills=[])],
            'SupportCard': [dict(id=f'support-{i}', produceCardUpgradePermil=0,
                                 supportCardLevelLimitId='level-limit') for i in range(6)],
            'SupportCardLevelLimit': [dict(id='level-limit', rank='SupportCardLevelLimitRank_Unknown', levelLimit=40),
                                      dict(id='level-limit', rank='SupportCardLevelLimitRank__1', levelLimit=45)],
            'SupportCardProduceSkillLevelVocal': [
                dict(supportCardId=f'support-{i}', supportCardLevel=1, order=1, produceSkillId='boost', produceSkillLevel=1)
                for i in range(6)
            ],
            'ProduceSkill': [
                dict(id='boost', level=1, produceTriggerId1=''),
                dict(id='hif-skill', level=1, produceTriggerId1='p_trigger-start_audition-for_hif_memory', produceEffectId1='bonus')
            ],
            'MemoryAbility': [dict(id='bonus-id', level=1, skillId='hif-skill', produceGroupIds=['produce_group-003'])],
            'ProduceEffect': [dict(id='bonus', produceExamStatusEnchantId='effect')],
            'ProduceCard': [dict(id='gift-a', upgradeCount=1, maxCustomizeCount=1, produceCardCustomizeIds=['branch']),
                            *(dict(id=cid, upgradeCount=up, maxCustomizeCount=0, produceCardCustomizeIds=[])
                              for cid in ('unique', 'other') for up in (0, 1)),
                            dict(id='gift-b', upgradeCount=0, maxCustomizeCount=0, produceCardCustomizeIds=[])],
            'ProduceCardCustomize': [dict(id='branch', customizeCount=1, producePoint=40)],
        }

    def rows(self, name):
        return self.tables.get(name, [])

    def by_id(self, name, key):
        return [r for r in self.rows(name) if r['id'] == key]


def roster(idol='i_card-test-3-001'):
    tracker = ChinaiState(NS(catalog=Catalogue(idol)), idol=idol, history=True)
    tracker.update(level_limit_rank=4, potential_rank=2, dearness_level=25, growth_panel={PANEL+'04': 0, PANEL+'06': 0})
    team = [dict(support_card_id=f'support-{i}', level=40) for i in range(6)]
    team[0]['limit_rank'] = 1
    seen = [dict(slot=0, card='gift-b', known=True), dict(slot=1, empty=True),
            dict(slot=2, card='gift-a', known=True), dict(slot=3, empty=True)]
    abilities = [dict(id='bonus-id', level=1)]
    inventory = [
        dict(card=dict(card_id='gift-a', upgrade=1, cz=[['branch', 1]]), customized=True, timing='mid', abilities=abilities),
        dict(card=dict(card_id='gift-b', upgrade=0), customized=False, timing='start', abilities=abilities),
    ]
    return tracker, team, inventory, seen, [], NS(card_key=lambda key: key)


@pytest.mark.parametrize('idol', [IDOL, 'i_card-test-3-001'])
def test_profile_is_bound_to_actual_idol_and_final_slot_order(idol):
    args = roster(idol)
    tracker = args[0]
    form = issued(*args)
    assert form['idol'] == dict(id=idol, level_limit_rank=4, potential_rank=2)
    assert form['supports'][-1] == dict(id='support-5', level=40, rental=True)
    assert form['supports'][0]['limit_rank'] == 1
    assert [row['produce_card']['id'] for row in form['memories']] == ['gift-b', 'gift-a']
    receipt = preflight_formation(tracker, form)
    assert receipt['memory_cards'] == {'1': [dict(id='gift-b', up=0, cz=[])],
                                       '2': [dict(id='gift-a', up=1, cz=[['branch', 1]])]}
    assert receipt['memory_enchants'] == ['effect']
    assert tracker.export_state()['bound'] is True
    receipt['memory_cards'].clear()
    assert tracker.export_state()['facts']['memory_cards']['1']


@pytest.mark.parametrize("rank, first, second", [(2, 0, 0), (3, 1, 0), (5, 1, 0), (6, 1, 1)])
def test_double_signature_cards_use_independent_upgrades_and_keep_memory_positions(rank, first, second):
    args = roster()
    t = args[0]
    t.db.tables["IdolCard"][0]["secondProduceCardId"] = "other"
    t.initial_deck = []
    t.update(level_limit_rank=rank)
    preflight_formation(t, issued(*args))
    deck = t._deck({}, True, rank)
    assert [(c["id"], c["up"]) for c in deck] == [("unique", first), ("other", second), ("gift-b", 0)]
    assert t._deck(dict(deck=deck), True, rank) == deck
    with pytest.raises(ValueError, match="opening deck"):
        t._deck(dict(deck=[deck[0], deck[2]]), True, rank)
    deck[1]["up"] = 1 - second
    with pytest.raises(ValueError, match="opening deck"):
        t._deck(dict(deck=deck), True, rank)
    t._run["started"] = True
    with pytest.raises(ValueError, match="changed deck"):
        t._deck({}, True, rank)


@pytest.mark.parametrize("second", [None, "missing", "unique"])
def test_unknown_or_inconsistent_second_card_rejected_before_opening(second):
    args = roster()
    t = args[0]
    t.db.tables["IdolCard"][0]["secondProduceCardId"] = second
    with pytest.raises(ValueError, match="second idol"):
        preflight_formation(t, issued(*args))
    assert not t.export_state()["bound"]


@pytest.mark.parametrize('mutate', [
    lambda f: f['idol'].update(id=IDOL),
    lambda f: f['idol'].update(potential_rank=3),
    lambda f: f['account']['growth_panel'].pop(PANEL+'04'),
    lambda f: f['account']['growth_panel'].update({PANEL+'06': False}),
    lambda f: f['supports'][-1].update(rental=False),
    lambda f: f['supports'][2].update(rental=True),
    lambda f: f['supports'][3].update(id='support-0'),
    lambda f: f['supports'][4].update(level=None),
    lambda f: f['supports'][0].update(limit_rank=0, level=41),
    lambda f: f['supports'][-1].update(level=46),
    lambda f: f['memories'][0].update(abilities=None),
    lambda f: f['memories'][0].update(produce_card_phase_type=0),
    lambda f: f['memories'][1]['produce_card']['customizes'][0].update(customize_count=2),
    lambda f: f['memories'][0]['abilities'][0].update(id='unknown'),
    lambda f: f['memories'][0].update(abilities=[dict(id='bonus-id', level=1)] * 2),
])
def test_preflight_rejects_incomplete_or_conflicting_records_without_binding(mutate):
    args = roster()
    tracker = args[0]
    form = issued(*args)
    before = tracker.export_state()
    mutate(form)
    with pytest.raises(ValueError):
        preflight_formation(tracker, form)
    assert tracker.export_state() == before


def test_unread_memory_slots_are_not_filled_as_empty():
    tracker, team, _, _, _, icons = roster()
    empty = [dict(slot=i, empty=True) for i in range(4)]
    form = issued(tracker, team, [], empty, [], icons)
    assert form['memories'] == []
    assert preflight_formation(tracker, form)['memory_enchants'] == []
    for seen in [empty[:3], [*empty[:3], dict(slot=3)], [*empty[:3], dict(slot=3, card='gift-b', empty=True)]]:
        with pytest.raises(ValueError):
            issued(tracker, team, None, seen, [], icons)


def test_zero_breaks_do_not_inherit_the_highest_rank():
    args = roster()
    args[1][0]['limit_rank'] = 0
    form = issued(*args)
    preflight_formation(args[0], form)
    assert form['supports'][0]['limit_rank'] == 0 and 'limit_rank' not in form['supports'][-1]


@pytest.mark.parametrize('index', ['04', '06'])
def test_explicit_zero_and_unread_growth_panels_are_distinct(index):
    args = roster()
    tracker = args[0]
    form = issued(*args)
    before = tracker.export_state()
    before['account']['growth_panel'].pop(PANEL + index)
    tracker.restore_state(before)
    with pytest.raises(ValueError, match='面板 ' + index):
        preflight_formation(tracker, form)
    assert tracker.export_state() == before


def test_partial_formation_write_is_rolled_back_if_tracker_cannot_bind_the_memory(monkeypatch):
    args = roster()
    tracker = args[0]
    form = issued(*args)
    before = tracker.export_state()
    bind = tracker.bind_formation

    def interrupted(formation):
        bind(formation)
        raise ValueError('unconfirmed inventory')

    monkeypatch.setattr(tracker, 'bind_formation', interrupted)
    with pytest.raises(ValueError, match='unconfirmed inventory'):
        preflight_formation(tracker, form)
    assert tracker.export_state() == before


@pytest.mark.parametrize('condition', ['verified', 'missing-final', 'empty-rental', 'other-idol'])
def test_package_preflight_uses_the_final_hiro_views_and_keeps_default_rental_order(monkeypatch, condition):
    from agent.route import chinai77_formation
    from agent.production.vision import ocr, memory_icons
    from agent.production.vision import support_screens as screens
    from agent.production.produce import formation_steps as formation
    from agent.production.runtime import opening as step

    tracker, team, inventory, seen, _, icons = roster()
    tiles = dict(zip([*screens.STEP2_TILES, screens.STEP2_RENTAL], team, strict=True))

    def labels(img, boxes):
        if img == 'final' and condition == 'missing-final':
            return []
        texts = [('サポート選択', (0, 0, 100, 40))]
        if img == 'final' and condition == 'empty-rental':
            texts.append(('レンタルのみ', (470, 880, 510, 915)))
        return texts

    # Feed the two existing reads below their observation hooks so the test
    # exercises the real opening context and the final four physical slots.
    monkeypatch.setattr(screens, '_texts', labels)
    monkeypatch.setattr(screens, 'read_tile', lambda img, x, y: tiles[x, y])
    monkeypatch.setattr(memory_icons, 'card_key', icons.card_key)
    monkeypatch.setattr(memory_icons, '_read_slot', lambda img, box, expect: seen[memory_icons.STEP3_ICONS.index(box)])
    monkeypatch.setattr(ocr, 'screen_texts', lambda _: [])
    monkeypatch.setattr(step, '_tap_next_once', lambda *_: True)
    confirmed = []

    def check(form):
        confirmed.append(preflight_formation(tracker, form))

    def stop(_area, reason):
        raise ValueError(str(reason))

    advisor = NS(tracker=tracker, idol=IDOL if condition == 'other-idol' else tracker.idol_id,
                 package_mode=True, hif8=False, formation=dict(memories=inventory), policy=NS(confirm_formation=check),
                 save=lambda **kw: None, blocked=stop, issue=lambda *a: None)
    plan = dict(memory=dict(cards=['gift-b', 'gift-a']), support=dict(method='chinai77'))
    with chinai77_formation.watch_formation(advisor, plan):
        formation.check_support('before', plan)
        step._advance_formation(None, NS(img='final'), object(), 2)
        step._advance_formation(None, NS(img='memories'), object(), 3)
        if condition == 'verified':
            advisor.formation['verify']()
            assert len(confirmed) == 1 and confirmed[0]['memory_enchants'] == ['effect']
        else:
            with pytest.raises(ValueError):
                advisor.formation['verify']()
            assert not confirmed
    assert 'verify' not in advisor.formation


@pytest.mark.parametrize('package', [False, True])
def test_package_respects_the_selected_formation_instead_of_using_another_idol_reference(monkeypatch, package):
    from agent.route import chinai77, hiro_formation, chinai77_lineup
    from agent.production.brain import formation_plan
    from agent.production.produce import formation_menu
    from agent.production.runtime import nav

    advisor = NS(package_mode=package)
    original = dict(main_attr='Vi', support=dict(method='planned'))
    store = NS(latest_raw=lambda _: dict(complete=True, cards={}))
    monkeypatch.setattr(formation_menu, 'Menu', lambda _: None)
    monkeypatch.setattr(formation_menu, 'run', lambda *a, **kw: {})
    monkeypatch.setattr(nav, 'goto_home', lambda _: None)
    monkeypatch.setattr(formation_plan, 'build', lambda *a, **kw: deepcopy(original))
    monkeypatch.setattr(chinai77, 'current_campaign', lambda: advisor)
    monkeypatch.setattr(chinai77_lineup, 'apply_reference', lambda p, *_: p['support'].update(method='reference'))
    monkeypatch.setattr(hiro_formation, '_formation_device', lambda _: None)
    monkeypatch.setattr(hiro_formation, 'formation_account', lambda _: None)
    monkeypatch.setattr(hiro_formation, '_inventory_store', lambda _: nullcontext(store))
    monkeypatch.setattr(hiro_formation, '_qualifier_slots', lambda *a, **kw: ({'support': 1}, False))
    monkeypatch.setattr(hiro_formation, '_usable_support_cache', lambda _: True)
    result = hiro_formation.build_qualifier_formation(None, 'skin', dict(main_attr='Vi'), {}, None, what=('support',))
    assert result['support']['method'] == ('planned' if package else 'reference')
