"""Hiro picker surfaces and the local Arena effect interpreter, without a controller."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from agent.route.chinai77_state import ChinaiState
from agent.route.chinai77_formation import MemoryBranches, observe_picker, watch_formation, selected_memories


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


def _entry(card_id, text, badge, index):
    return dict(card=dict(card_id=card_id, upgrade=1), cell=[0, index], timing='mid',
                stats=dict(Vo=1, Da=2, Vi=3, hp=4), abilities=[dict(text='初期ボーカル上昇+20')],
                customized=badge, effect=[text])


def _plan(entries):
    from agent.production.produce import memory_picker

    key = memory_picker.entry_key
    return dict(memory=dict(
        chosen=[dict(**item['card'], key=key(item), cell=item['cell']) for item in entries],
        cards=[item['card']['card_id'] for item in entries]))


def test_reference_cards_become_real_picker_keys_and_grants(tracker):
    from agent.route.chinai77_lineup import prefer_rental, apply_reference

    tracker = ChinaiState(tracker.master)
    advisor = NS(tracker=tracker, details={}, formation={}, strict=True, issue=lambda *args: pytest.fail(str(args)))
    plan = dict(main_attr='Da', profile='sense_spotlight', idol=dict(plan='ProducePlanType_Plan1'),
                support=dict(set=2), memory=dict(set=3), guide_check={'old': True})
    inventory = dict(cards={sid: dict(level=lv) for sid, lv in zip(
        ['s_card-3-0030', 's_card-3-0069', 's_card-2-0007', 's_card-3-0070', 's_card-3-0099'],
        [60, 55, 50, 50, 45], strict=True)})
    cards = ['p_card-01-men-1_025', 'p_card-01-men-2_011', 'p_card-01-act-2_001', 'p_card-01-act-2_059']
    entries = [dict(_entry(key, '', False, i), slot=i, abilities=[], timing='start' if i == 0 else 'mid')
               for i, key in enumerate([*cards, 'p_card-01-act-3_185', cards[1]])]
    kk = 'p_card_custom-040_070-g_effect-parameter_buff_turn_add-1-g_effect-parameter_buff_turn_add-3'
    entries[1].update(cz=[[kk, 2]], customized=True, stats=dict(Vo=10, Da=20, Vi=30, hp=4))
    entries[2].update(cz=[['p_card_custom-040-g_effect-cost_lesson_buff_reduce-1', 1]], customized=True)
    apply_reference(plan, inventory, entries, advisor)
    assert plan['memory']['cards'] == cards
    assert [r['cell'] for r in plan['memory']['chosen']] == [[0, i] for i in range(4)]
    assert not plan['memory']['chosen'][1]['core_unique']
    assert plan['memory']['set'] == 3 and plan['support']['set'] == 2
    assert [row['level'] for row in plan['support']['own']] == [60, 55, 50, 50, 45]
    assert plan['support']['rental_estimated']
    assert plan['support']['reference']['s_card-3-0070']['expected_level'] == 55
    assert not advisor.details['lineup']['memory'][3]['matched']['phase']
    resolved = selected_memories(plan, entries, advisor)
    tracker.bind_formation(dict(memories=resolved))
    granted = tracker.export_state()['facts']['memory_cards']
    assert [r['id'] for r in granted['1']] == cards[:1]
    assert [r['id'] for r in granted['2']] == cards[1:]
    assert granted['2'][0]['cz'] == [[kk, 2]]
    score = prefer_rental(lambda row: row['score'])
    rental = dict(card=dict(support_card_id='s_card-3-0064'))
    assert score(dict(rental, score=10)) > score(dict(card={}, score=400))
    assert score(dict(rental, score=None)) is None


def test_hiro_sibling_check_ignores_only_the_duplicate_hif_badge():
    from agent.production.produce import formation_writer as writer
    from agent.production.produce.formation_writer import match_memory_banners

    original = writer._abilities_text

    def key(label, bonus):
        from agent.production.produce import memory_picker

        row = _entry('p_card-01-act-3_185', '', True, 0)
        row['abilities'] = [dict(text=label), dict(text=f'ボーカルパラメータボーナス+{bonus}%')]
        return memory_picker.entry_key(row)

    cached = key('H.I.F5H.I.F専用重複発動不可', '2.8')
    live = key('H.I.FaH.I.F専用重複発動不可', '2.8')
    split = key('H.I.F試験ごとに、以降2回までH.I.F専用重複発動不可', '2.8')
    baseline = original(split)
    assert writer._numbers(original(cached)) != writer._numbers(original(live))
    with match_memory_banners():
        assert writer._abilities_text(cached) == writer._abilities_text(live)
        other = key('H.I.FaH.I.F専用重複発動不可', '2.1')
        assert writer._numbers(writer._abilities_text(live)) != writer._numbers(writer._abilities_text(other))
        assert writer._abilities_text(split) == baseline
    assert writer._abilities_text is original
    assert writer._numbers(original(cached)) != writer._numbers(original(live))


def test_two_pending_memory_branches_are_identified_from_same_card_effects(tracker):
    examples = [
        _entry('p_card-01-act-2_001', '集中消費1 パラメータ+6 好調3ターン スキルカード使用数追加+1', True, 0),
        _entry('p_card-01-men-2_011', '体力消費3 元気+9 好調9ターン 次のターン、スキルカードを2枚引く 次の次のターン、スキルカードを1枚引く', True, 1)]
    data = selected_memories(_plan(examples), dict(entries=examples), NS(tracker=tracker, formation={}))
    tracker.bind_formation(dict(memories=data))
    pending = tracker.export_state()['facts']['memory_cards']['2']
    assert pending[0]['cz'] == [['p_card_custom-040-g_effect-cost_lesson_buff_reduce-1', 1]]
    assert pending[1]['cz'] == [['p_card_custom-040_070-g_effect-parameter_buff_turn_add-1-g_effect-parameter_buff_turn_add-3', 2]]
    assert all('customize' not in row['card'] for row in examples)


def test_green_artwork_and_removed_limit_are_checked_against_actual_printed_form(tracker):
    resolver = MemoryBranches(tracker)
    normal = dict(card_id='p_card-01-act-2_059', upgrade=0)
    effect = ['センスのみ', '集中消費3', '元気+15', 'パラメータ+30（', '好調効果を2倍適用)', '元気増加無効2ターン', 'レッスン中1回']
    assert resolver.resolve(normal, True, effect) == {}
    assert resolver.resolve(normal, True, effect[:-1]) is None

    enhanced = dict(card_id='p_card-01-act-3_184', upgrade=1)
    removed = ['センスのみ', '絕好調消費1', '好調が8ターン以上の場合、使用可', 'パラメータ+50（',
               '好調効果を2.5倍適用）', 'パラメータ上昇量増加30%（1ターン)', '重複不可']
    assert resolver.resolve(enhanced, True, removed) == {'p_card_custom-wrapper-p_card-01-act-3_184-b-01': 1}
    key = enhanced['card_id'], enhanced['upgrade']
    assert resolver._printed_form(key, removed[2:], tracker.cards[key][1]) is None
    assert resolver._printed_form(key, [*removed, 'レッスン中1回'], tracker.cards[key][1]) is None


def test_unknown_is_not_uncustomized_and_ambiguous_inventory_has_no_guessed_key(tracker):
    resolver = MemoryBranches(tracker)
    card = dict(card_id='p_card-01-act-2_001', upgrade=1)
    assert resolver.resolve(card, None, []) is None
    assert resolver.resolve(card, False, []) == {}
    assert resolver.resolve(dict(card, upgrade=0), None, []) == {}
    assert resolver.resolve(card, True, []) is None
    item = _entry(card['card_id'], '', None, 0)
    plan = _plan([item])
    with pytest.raises(ValueError, match='unique'):
        selected_memories(plan, [item, item])
    plan['memory']['chosen'][0]['upgrade'] = 0
    with pytest.raises(ValueError, match='identity'):
        selected_memories(plan, [item])


def test_picker_supports_strict_catalog_and_does_not_force_green_badge(tracker, monkeypatch):
    resolver = MemoryBranches(tracker)
    card = dict(card_id='p_card-01-act-2_001', upgrade=1)
    calls = []

    def strict(number, text, *, expected_count):
        calls.append(expected_count)
        return {next(iter(resolver.mapping[card['card_id']][1])): 1}

    monkeypatch.setattr(resolver.catalog, 'resolve_effective_customizations', strict)
    monkeypatch.setattr(resolver.catalog, 'resolve_effective_customizations_unconstrained', lambda *_: {})
    effect = ['センスのみ', '集中消費2', 'パラメータ+6', '好調3ターン', 'スキルカード使用数追加+1', '重複不可']
    assert resolver.resolve(card, True, effect) == {}
    assert not calls
    assert resolver.resolve(card, True, [effect[0], '集中消費1', *effect[2:]])
    assert calls == [1]


def test_low_margin_memory_requires_its_own_verified_write_and_same_icon():
    from agent.route.chinai77_formation import _memories_verified

    seen = [dict(slot=0, known=True, card='men-2_037'), dict(slot=3, known=False, card='men-2_012')]
    expected = ['men-2_037', 'men-2_012']
    receipt = dict(slot=3, to='men-2_012')
    assert _memories_verified(expected, seen, [receipt])
    for wrong in ([], [dict(receipt, slot=2)], [dict(receipt, dry_run=True)], [dict(receipt, to='men-2_075')]):
        assert not _memories_verified(expected, seen, wrong)
    assert not _memories_verified(expected, [seen[0], dict(seen[1], plan_mismatch=True)], [receipt])


def test_existing_picker_two_images_supply_badge_and_banner_without_extra_reads(monkeypatch):
    from agent.production.vision import memory as vision
    from agent.production.produce import memory_picker

    calls = []

    class Picker(memory_picker.Picker):
        def to_page(self, page, **kw):
            calls.append(page)
            return np.zeros((1280, 720, 3), np.uint8), [('x', 1., [0, 1, 2, 3])]

    monkeypatch.setattr(memory_picker, '_parse_detail', lambda *_: _entry('p_card-01-act-2_001', '', None, 0))
    monkeypatch.setattr(vision, '_customized', lambda im: True)
    monkeypatch.setattr(vision, 'read_ability_page', lambda im, boxes: dict(ability='text', ability_truncated=True))
    advisor = NS(formation={})
    picker = observe_picker(Picker(lambda: pytest.fail('extra read'), None, None), advisor)
    picker._page = 2
    monkeypatch.setattr(picker, 'ensure_open', lambda **_: None)
    original = picker.to_page
    result = picker.read_selected()
    assert calls == [2, 1] and picker.to_page == original
    assert result['customized'] is True and result['ability_truncated']
    assert len(advisor.formation['observed']) == 1
    assert selected_memories(_plan([result]), [result])[0]['abilities'] is None


def test_more_button_can_hide_only_badges_but_must_not_infer_a_missing_effect(tracker, monkeypatch):
    text = '試験ごとに、以降1回まで、安定感使用後、スキルカード使用数追加+1・スキルカードを引く'
    advisor = NS(formation={}, tracker=tracker)
    row = dict(_entry('p_card-01-act-2_001', '', False, 0), ability_truncated=True)

    def observed(banner):
        entry = dict(row, ability=banner)
        return selected_memories(_plan([entry]), [entry], advisor)[0]['abilities']

    for dots in ('…', '...', '….'):
        assert tracker.memory_enchants(observed(text + dots)) == ['enchant-p_ef-hif_memory-p_card-01-men-1_091-enc02']
    assert observed(text.split('・')[0] + '…') is None
    assert observed(None) is None
    monkeypatch.setitem(tracker._memory_text, text + '追加効果', {'other'})
    assert observed(text + '…') is None


@pytest.mark.parametrize('mode', ['hif', 'nia'])
def test_account_slices_reuse_hif_details_only_in_active_profile(monkeypatch, tmp_path, mode):
    from agent.route import chinai77, inventory_memories
    from agent.production import memory_scan as scanner
    from agent.production.vision import memory
    from agent.production.produce import memory_picker as pickers
    from agent.production.produce import formation_menu
    from agent.production.runtime import nav

    seen = []
    ctrl = NS(clock=lambda: 0, sleep=lambda _: None, shoot=None, click=None, ocr=lambda _: [])
    store = NS(unlocks=dict, latest=lambda _: (None, []), import_inventory=lambda *a, **kw: {})
    monkeypatch.setattr(chinai77, 'current_campaign', lambda: NS(formation={}))
    monkeypatch.setattr(formation_menu, 'open_picker', lambda *a, **kw: {})
    monkeypatch.setattr(nav, 'goto_home', lambda rt: None)
    monkeypatch.setattr(scanner, 'split_locked', lambda keys, _: (keys, []))
    monkeypatch.setattr(scanner, 'scan_context', lambda *a: {'empty': True})
    monkeypatch.setattr(scanner, 'make_reopen', lambda *a, **kw: None)
    monkeypatch.setattr(pickers.Picker, 'to_page', lambda self, page, **kw: (None, []))
    monkeypatch.setattr(pickers.Picker, 'ensure_open', lambda self, **kw: None)
    monkeypatch.setattr(memory, '_customized', lambda _: True)
    monkeypatch.setattr(memory, 'read_ability_page', lambda *_: dict(ability=None))

    def read(*_):
        item = _entry('p_card-01-act-2_001', '', None, 0)
        del item['customized']
        return item

    def scan(picker, keys, *a, **kw):
        seen.append(picker.read_selected())
        return dict(complete=True, slices=[dict(key=keys[0], complete=True)])

    monkeypatch.setattr(pickers, '_parse_detail', read)
    monkeypatch.setattr(scanner, 'scan_slices', scan)
    result = inventory_memories._scan(ctrl, ctrl, store, tmp_path, ['logic'], incremental=True,
                                          budget=None, memory_slot=(mode, 2))
    assert result['complete']
    assert [s.get('customized') for s in seen] == [True if mode == 'hif' else None]


def _formation_reads(monkeypatch, screens, icons, team, seen):
    """Inject below the page readers to keep the session's observation hooks active."""
    tiles = dict(zip([*screens.STEP2_TILES, screens.STEP2_RENTAL], team, strict=True))

    def labels(img, boxes):
        rows = [('サポート選択', (0, 0, 100, 40))]
        if img is None:
            rows.append(('レンタルのみ', (470, 880, 510, 915)))
        return rows

    monkeypatch.setattr(screens, '_texts', labels)
    monkeypatch.setattr(screens, 'read_tile', lambda img, x, y: tiles[x, y])
    monkeypatch.setattr(icons, '_read_slot', lambda img, box, expect: seen[icons.STEP3_ICONS.index(box)])


@pytest.mark.parametrize('advance', [None, False, True])
def test_observed_support_and_rental_precede_planner_estimate(monkeypatch, advance):
    from agent.production.vision import ocr
    from agent.production.vision import memory_icons as icons
    from agent.production.vision import support_screens as screens
    from agent.production.produce import rental
    from agent.production.produce import formation_steps as steps
    from agent.production.runtime import opening

    reads = []
    own = [dict(support_card_id=f's{i}', level=45) for i in range(5)]
    actual = dict(view='step2', slots=own, rental=dict(tile=dict(support_card_id='actual', level=60)))
    seen = [dict(known=True, card='men-1_025'), *[dict(empty=True) for _ in range(3)]]
    _formation_reads(monkeypatch, screens, icons, [*own, actual['rental']['tile']], seen)
    sent = []

    def tapped(rt, frame, indicator, match, step):
        sent.append((frame.img, step))
        return advance

    monkeypatch.setattr(opening, '_tap_next_once', tapped)
    monkeypatch.setattr(ocr, 'screen_texts', lambda img: [NS(text='親愛度37')])
    clicks = []
    monkeypatch.setattr(rental, 'device', NS(click=lambda *xy: clicks.append(xy) or len(clicks)))
    monkeypatch.setattr(rental, '_sleep', lambda _: None)
    monkeypatch.setattr(rental, '_list_still_open', lambda: False)
    tracker = NS(bind_formation=reads.append, visible_account=ChinaiState.visible_account,
                 update=lambda **data: reads.append(data))
    inventory = [dict(card=dict(card_id='p_card-01-men-1_025', upgrade=1), abilities=[], timing='start')]
    advisor = NS(tracker=tracker, formation={'memories': inventory}, save=lambda **kw: None,
                 issue=lambda *msg: pytest.fail(str(msg)))
    plan = dict(memory=dict(cards=['p_card-01-men-1_025']), support=dict(
        rental=dict(support_card_id='guess', level=60), rental_estimated=True))
    with watch_formation(advisor, plan):
        steps.check_support(None, plan)
        candidate = dict(support_card_id='observed', level=51) if not advance else dict(level=60)
        assert rental._tap_and_decide(dict(card=candidate, center=(360, 632)), {})
        assert clicks == [(360, 632), (497, 1157)]
        if advance is not None:
            assert opening._handlers.get().next_once(None, NS(img='final'), 'indicator', None, 2) is advance
            assert sent == [('final', 2)]
        icons.read_step3_icons(None)
    assert opening._tap_next_once is tapped
    assert reads[0] == {'dearness_level': 37}
    assert reads[1]['supports'] == [*own, actual['rental']['tile'] if advance else candidate]
    assert reads[2] == {'memories': inventory}


def test_hif_team_compares_the_inventory_enum_and_observed_breaks_without_guessing_the_rental():
    from agent.route.chinai77_formation import _team

    ids = ['3-0070', '3-0069', '3-0030', '2-0007', '3-0097']
    own = [dict(support_card_id='s_card-' + k, level=level, limit_rank=f'SupportCardLevelLimitRank__{rank}')
           for k, level, rank in zip(ids, [50, 55, 60, 50, 60], [2, 3, 4, 4, 4], strict=True)]
    support = dict(own=own, rental=dict(support_card_id='s_card-3-0099', level=60, limit_rank=4), rental_estimated=True)
    slots = [dict(support_card_id=s['support_card_id'], level=s['level']) for s in own]
    slots[0]['breaks'] = 2
    tile = dict(support_card_id='s_card-3-0077', level=60)
    actual = dict(slots=slots, rental=dict(tile=tile))
    team = _team(support, actual, None, detailed=True)
    assert [s.get('limit_rank') for s in team] == [2, 3, 4, 4, 4, None]
    assert _team(support, actual, dict(tile, breaks=4), detailed=True)[-1]['limit_rank'] == 4
    with pytest.raises(ValueError, match='租借确认'):
        _team(support, actual, support['rental'], detailed=True)
    slots[0]['breaks'] = 0
    with pytest.raises(ValueError, match='支援突破'):
        _team(support, actual, None, detailed=True)
    own[0].update(limit_rank=None, level=40)
    slots[0]['level'] = 40
    assert _team(support, actual, None, detailed=True)[0]['limit_rank'] == 0
    own[0]['limit_rank'] = 'SupportCardLevelLimitRank__5'
    with pytest.raises(ValueError, match='支援突破'):
        _team(support, actual, None, detailed=True)


def test_issued_abilities_require_complete_and_consistent_detail(tracker):
    from agent.route.chinai77_roster import MemorySkills

    skills = MemorySkills(tracker)
    banner = '試験ごとに、以降1回まで、天使の微笑み使用後、スキルカード使用数追加+1・スキルカードを引く'
    ordinary = ['初期ボーカル上昇+25', 'ビジュアルパラメータボーナス+2.1%', 'ダンスパラメータボーナス+2.8%']
    item = dict(ability=banner, abilities=['カードを引く…', *ordinary, banner[:-6] + 'もっとみる',
                                          dict(text='初期ボーカル上昇+20', disabled=True)])
    got = skills.read(item, [banner])
    assert len(got) == 4 and all(a['id'].startswith('memory_ability-') for a in got)
    assert tracker.memory_enchants(got) == ['enchant-p_ef-hif_memory-p_card-02-act-2_044-enc02']
    assert skills.read(dict(abilities=[]), []) == []
    assert len(skills.read(dict(abilities=[*ordinary, '初期ビジュアル上昇+20']), [])) == 4
    five = [*ordinary, '初期ビジュアル上昇+20', '初期ダンス上昇+20']
    assert len(skills.read(dict(abilities=five), [])) == 5
    with pytest.raises(ValueError, match='超出范围'):
        skills.read(dict(abilities=[*five, '初期ボーカル上昇+20']), [])
    with pytest.raises(ValueError, match='超出范围'):
        skills.read(dict(item, abilities=[*ordinary, '初期ビジュアル上昇+20']), [banner])
    with pytest.raises(ValueError, match='不一致'):
        skills.read(dict(item, abilities=[banner.replace('天使の微笑み', '成功への道筋')]), [banner])
    with pytest.raises(ValueError, match='完整'):
        skills.read(item, None)
    with pytest.raises(ValueError, match='未识别'):
        skills.read(dict(item, abilities=[*item['abilities'], '初期ボーカル上昇+?']), [banner])


@pytest.mark.parametrize('manual', [False, True])
def test_issued_preserves_physical_slots_actual_rental_and_deduplicates_only_enchants(tracker, monkeypatch, manual):
    from agent.route.chinai77 import Campaign
    from agent.production.vision import memory_icons as icons
    from agent.production.vision import support_screens as screens
    from agent.production.runtime import opening as step
    from agent.route.chinai77_strict import ChinaiAcceptanceError

    state = ChinaiState(tracker.master)
    state.update(level_limit_rank=6, potential_rank=1, dearness_level=37)
    checked = []
    advisor = Campaign(NS(), state, {})
    advisor.formation['record_roster'] = checked.append
    advisor.details = dict(issues={})
    banner = '試験ごとに、以降1回まで、シュプレヒコール使用後、ランダムな山札か捨札の眠気を除外に移動'
    entries = [dict(_entry(key, '', False, i), ability=banner, timing='start' if i == 0 else 'mid')
               for i, key in enumerate(['p_card-01-men-1_025', 'p_card-01-act-2_001'])]
    entries[1].update(cz=[['p_card_custom-040-g_effect-cost_lesson_buff_reduce-1', 1]], customized=True)
    plan = None if manual else _plan(entries)
    if manual:
        advisor.formation['manual'] = entries
    else:
        advisor.formation['memories'] = selected_memories(plan, entries, advisor)
    seen = [dict(known=True, slot=0, card='act-2_001'), dict(slot=1, empty=True),
            dict(known=True, slot=2, card='men-1_025'), dict(slot=3, empty=True)]
    team = [dict(support_card_id='s_card-' + key, level=50, limit_rank=4)
            for key in ['3-0070', '3-0069', '3-0030', '2-0007', '3-0097', '3-0077']]
    monkeypatch.setattr(step, '_tap_next_once', lambda *a: True)
    _formation_reads(monkeypatch, screens, icons, team, seen)
    with watch_formation(advisor, plan):
        for n in [2, 3]:
            step._advance_formation(None, NS(img='verified'), object(), n)
        advisor.verify_formation()
        form, = checked
        assert form['supports'][-1] == dict(id='s_card-3-0077', level=50, limit_rank=4, rental=True)
        assert [m['produce_card_phase_type'] for m in form['memories']] == [2, 1]
        assert form['memories'][0]['produce_card']['customizes'][0]['customize_count'] == 1
        assert [len(m['abilities']) for m in form['memories']] == [2, 2]
        state.bind_formation(form)
        assert len(state.start_enchants) == 1
        if manual:
            entries.append(entries[1])
        else:
            seen[0]['known'] = False
            icons.read_step3_icons('verified')
        with pytest.raises(ChinaiAcceptanceError, match='编成核对'):
            advisor.verify_formation()
    assert 'verify' not in advisor.formation
    assert len(checked) == 1
