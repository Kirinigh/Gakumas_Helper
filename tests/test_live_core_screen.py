"""Screen observation and proposal tests, without a controller or simulator."""

from types import SimpleNamespace as NS

import pytest

from agent.live_decision.live_core import screen
from agent.live_decision.hiro_runtime import hiro_module


def bottle(slot, asset='tea', *, available=True):
    items = hiro_module('vision.items')
    cx, cy = items.DRINK_CENTERS[slot]
    size = items.DRINK_SIZE
    return dict(slot=slot, asset=asset, drink_id=asset, state='drink', available=available, center=[cx, cy],
                rect=[cx - size // 2, cy - size // 2, size, size])


@pytest.fixture
def visible(monkeypatch):
    box = hiro_module('vision.ocr').Box
    hif = hiro_module('vision.hif')
    source = hiro_module('defaults.exam_state')
    cards = [hif.HandCard(box(x - 57, 933, x, 1081), box(x - 12, 1081, x + 12, 1105), x != 114, None)
             for x in (114, 278, 442, 606)]
    observed = NS(image=object(), cards=cards, bottles=[], turns=2, layout='ok', now=100., filled=[],
                  empty=False, selections=[], calls=[], opened=[], floating=False,
                  rows=[NS(label='suggestions', score=.98, box=(346, 885, 192, 248))])

    def recognize(node, image):
        assert image is observed.image
        observed.calls.append(node)
        if node == 'ProduceRecognitionNoCards':
            return NS(hit=observed.empty)
        assert node == 'ProduceRecognitionCards'
        return NS(hit=bool(observed.rows), all_results=observed.rows)

    def read(image):
        assert image is observed.image
        return dict(hand=[dict(slot=slot, available=bool(card and card.available)) for slot, card in
                          enumerate(observed.cards)], hand_layout=observed.layout, remaining_turns=observed.turns,
                    my_score=0, hp=42, genki=0)

    def fill(image, raw, controls):
        assert image is observed.image
        observed.filled.append(controls)
        return raw

    def strip(image):
        assert image is observed.image
        return NS(hit=bool(observed.selections), filtered_results=observed.selections)

    observed.host = NS(context=NS(run_recognition=recognize), fill_hiro_hand_slots=fill, read_hand_strip=strip,
                       _screen_attempt_cache=NS(screen_exam_opened=lambda: observed.opened.append('exam')))
    monkeypatch.setattr(screen, 'time', NS(monotonic=lambda: observed.now))
    monkeypatch.setattr(hif, 'read_hif_hud', lambda img, **_: dict(remaining_turns=observed.turns, hp=42, genki=0))
    monkeypatch.setattr(hif, 'hand_cards', lambda image, **_: observed.cards)
    monkeypatch.setattr(hiro_module('vision.hand_slots'), 'card_letters',
                        lambda img: [card.letter for card in reversed(observed.cards) if card])
    monkeypatch.setattr(hiro_module('vision.hand_slots'), 'played_card_floating', lambda img: observed.floating)
    monkeypatch.setattr(hiro_module('vision.items'), 'read_drink_slots', lambda img, **_: observed.bottles)
    monkeypatch.setattr(hiro_module('master'), 'drink_by_asset', lambda asset: NS(id=asset, name='同名'))
    monkeypatch.setattr(hiro_module('brain.cards'), '_drink_text', lambda _: '')
    monkeypatch.setattr(source, 'read_screen', read)
    return observed


def test_recommended_targets_letter_without_a_deck_or_card_names(visible):
    reader = screen.ScreenReader(visible.host, policy='recommended')
    memory = reader.new_memory('tower-recommended')
    frame = reader.frame(visible.image)
    assert frame.cards[2].rect.center.x == 413 and frame.cards[2].rect.width == 57
    assert frame.cards[2].letter.center.x == 442
    assert frame.score == 0 and frame.signature[:3] == (2, 42, 0)
    assert reader.decide(frame, memory) == 'play:2'
    assert [c.card_id for c in reader.last_state.hand] == [None] * 4
    assert visible.filled == [frame.cards] and visible.opened == ['exam']
    assert reader.physical_slot(frame, 'play:0') is None
    assert reader.physical_slot(frame, 'play:2') == 2
    assert reader.physical_slot(frame, 'play:-1') is None
    assert reader.physical_slot(frame, 'drink:0') is None
    assert memory.history == []
    with pytest.raises(ValueError, match='action_mismatch'):
        reader.commit(memory, 'play:3')
    assert memory.history == []
    reader.commit(memory, 'play:2')
    with pytest.raises(ValueError, match='action_mismatch'):
        reader.commit(memory, 'play:2')
    assert len(memory.history) == 1


@pytest.mark.parametrize('next_screen', ['same', 'new-turn', 'no-button', 'floating', 'floating-on-refresh'])
def test_three_ineffective_actions_can_skip_even_while_recommendation_is_waiting(visible, next_screen):
    from agent.live_decision.live_core.loop import ExamLoop
    from agent.live_decision.live_core.ports import Attempt, ScreenPort

    host = visible.host
    host.log = host.check_tower_date = lambda _: None
    host.context.tasker = NS(stopping=False)
    visible.rows = []
    taps = []
    original = host.context.run_recognition

    def recognize(node, img, **kw):
        if node == 'ProduceRecognitionSkipRound':
            return NS(hit=next_screen != 'no-button', best_result=NS(box=(620, 740, 80, 80)))
        return original(node, img, **kw)

    def capture():
        device.sequence += 1
        if next_screen == 'new-turn':
            visible.turns -= 1
        if next_screen == 'floating-on-refresh':
            visible.floating = True
        visible.image = object()
        return visible.image

    def tap(x, y):
        taps.append((x, y))
        device.last_dispatch = NS(status='succeeded', receipt_id=501)

    host.context.run_recognition = recognize
    reader = screen.ScreenReader(host, policy='recommended')
    device = NS(screenshot=capture, tap=tap, sequence=0, last_dispatch=None)
    port = ScreenPort(host, 'tower-recommended', pytest.fail, None, reader, device, pytest.fail,
                      guard=lambda *_: None, communication=pytest.fail, source='recommended', clock=lambda: visible.now)
    loop = ExamLoop(port, clock=lambda: visible.now)
    port.dialog_top = lambda _: None
    port.memory.observe_turn(visible.turns)
    for i in range(3):
        before = reader.frame(visible.image)
        port.attempt = Attempt(f'play:{i+1}', visible.now - 10, before, phases={'card-open'})
        loop._live(reader.frame(visible.image))
    assert loop.force_skip and not taps
    visible.floating = next_screen == 'floating'
    loop._live(reader.frame(visible.image))
    assert taps == {'same': [(660, 780)], 'no-button': [(663, 781)]}.get(next_screen, [])
    assert 'ProduceRecognitionCards' not in visible.calls
    if taps:
        assert not loop.force_skip and port.attempt.token == 'skip'
        assert [(r['phase'], r['job']) for r in port.attempt.receipts] == [('primary', 501)]


@pytest.mark.parametrize('kind, phases', [('play:1', {'card-open'}), ('skip', {'primary'}),
                                         ('play:1', {'card-open', 'card-confirm', 'card-deselect'})])
@pytest.mark.parametrize('old, new, release', [(42, None, True), (None, 42, True), (42, 41, False)])
def test_uncommitted_miss_uses_readable_resources_only(visible, kind, phases, old, new, release):
    from agent.live_decision.live_core.loop import Effect
    from agent.live_decision.live_core.ports import Attempt, ScreenPort

    visible.host.log = lambda _: None
    reader = screen.ScreenReader(visible.host, policy='recommended')
    port = ScreenPort(visible.host, 'r1', pytest.fail, None, reader, NS(sequence=0), pytest.fail,
                      guard=pytest.fail, communication=pytest.fail, source='recommended', clock=lambda: visible.now)
    before, fresh = (reader.frame(visible.image) for _ in range(2))
    before.hp, fresh.hp = old, new
    port.attempt = Attempt(kind, visible.now - 10, before, phases=phases)
    assert port.reconcile(fresh) is (Effect.MISSED if release else Effect.WAIT)
    assert port.pending != release and not port.memory.history


@pytest.mark.parametrize('kind, phases', [('skip', {'primary', 'dialog-confirm'}),
                                         ('drink:1', {'drink-open', 'drink-use'}),
                                         ('play:1', {'card-open', 'card-confirm'})])
def test_masked_genki_does_not_release_a_confirmed_action(visible, kind, phases):
    from agent.live_decision.live_core.loop import Effect
    from agent.live_decision.live_core.ports import Attempt, ScreenPort

    visible.host.log = lambda _: None
    visible.bottles = [bottle(1)]
    reader = screen.ScreenReader(visible.host, policy='recommended')
    port = ScreenPort(visible.host, 'r1', pytest.fail, None, reader, NS(sequence=0), pytest.fail,
                      guard=pytest.fail, communication=pytest.fail, source='recommended', clock=lambda: visible.now)
    before, fresh = (reader.frame(visible.image) for _ in range(2))
    fresh.genki = None
    port.attempt = Attempt(kind, visible.now - 10, before, phases=phases)
    assert port.reconcile(fresh) is Effect.WAIT
    assert port.attempt.phases == phases and not port.memory.history


def test_recommendation_wait_and_blocked_physical_slots(visible):
    reader = screen.ScreenReader(visible.host, policy='recommended')
    memory = reader.new_memory('cultivation-recommended')
    visible.cards[1] = None
    visible.rows = []
    assert reader.decide(reader.frame(visible.image), memory) is None
    assert reader.last_state.hand[1].card_id is None
    visible.now += 15
    assert reader.decide(reader.frame(visible.image), memory) == 'play:2'
    memory.block('play:2')
    assert reader.decide(reader.frame(visible.image), memory) == 'play:3'
    memory.block('play:3')
    assert reader.decide(reader.frame(visible.image), memory) == 'skip'
    memory.block('skip')
    assert reader.decide(reader.frame(visible.image), memory) is None
    assert visible.opened == ['exam']
    assert len(visible.calls) == 3 and not memory.history


def test_bottle_recheck_keeps_physical_holes_and_compares_ids(visible):
    visible.bottles = [bottle(0, available=False), bottle(1), dict(state='unknown', slot=2), bottle(3)]
    reader = screen.ScreenReader(visible.host, policy='recommended', opening_drinks=True)
    memory = reader.new_memory('tower-recommended')
    frame = reader.frame(visible.image)
    assert reader.drink_point(frame, 1) is None
    assert reader.decide(frame, memory) == 'drink:1'
    assert [(d.slot, d.drink_id) for d in reader.last_state.drinks] == [(1, 'tea'), (3, 'tea')]
    assert reader.physical_slot(frame, 'drink:1') == 1
    assert reader.drink_point(frame, 1) == (147, 1200)
    assert not visible.calls
    visible.turns = 1
    assert reader.drink_point(reader.frame(visible.image), 1) is None
    visible.turns = 2
    visible.bottles = [bottle(1, 'coffee'), bottle(3)]
    assert reader.drink_point(reader.frame(visible.image), 1) is None
    visible.bottles = [bottle(3)]
    fresh = reader.frame(visible.image)
    assert reader.drink_point(fresh, 1) is None and frame.signature != fresh.signature
    reader.commit(memory, 'drink:1')
    assert reader.decide(fresh, memory) == 'drink:3'
    assert reader.drink_point(fresh, 3) == (318, 1200)
    reader.commit(memory, 'drink:3')
    visible.bottles = []
    assert reader.decide(reader.frame(visible.image), memory) == 'play:2'
    visible.bottles = [bottle(0)]
    assert reader.decide(reader.frame(visible.image), memory) == 'play:2'
    assert len(memory.history) == 2


def test_screen_can_open_a_previously_identified_bottle_on_a_weak_read_but_never_invent_an_id(visible):
    import numpy as np

    visible.bottles = [bottle(1)]
    reader = screen.ScreenReader(visible.host, policy='recommended', opening_drinks=True)
    memory = reader.new_memory('opening')
    assert reader.decide(reader.frame(visible.image), memory) == 'drink:1'
    visible.image = np.zeros((1280, 720, 3), dtype=np.uint8)
    visible.image[1172:1228, 119:175, 1] = 255
    visible.bottles = [dict(slot=1, center=[147, 1200], state='unknown', score=.44)]
    weak = reader.frame(visible.image)
    assert reader.drink_point(weak, 1) == (147, 1200)
    assert 1 not in weak.bottles and dict(weak.drink_slots)[1] is None
    visible.image = np.zeros_like(visible.image)
    assert reader.drink_point(reader.frame(visible.image), 1) is None


def test_unknown_bottle_disagreement_and_duplicate_positions_have_no_point(visible):
    visible.bottles = [bottle(0), bottle(0, 'coffee'), {**bottle(2), 'drink_id': 'coffee'},
                       {**bottle(1), 'rect': bottle(3)['rect']}]
    reader = screen.ScreenReader(visible.host, policy='recommended', opening_drinks=True)
    frame = reader.frame(visible.image)
    assert reader.decide(frame, reader.new_memory('test')) == 'play:2'
    assert reader.last_state.drinks == []
    assert all(reader.drink_point(frame, slot) is None for slot in range(4))


def test_screen_port_only_consumes_drink_after_observed_empty(visible):
    from agent.live_decision.live_core.loop import Effect
    from agent.live_decision.live_core.ports import Attempt, ScreenPort

    visible.host.log = lambda _: None
    reader = screen.ScreenReader(visible.host, policy='recommended', opening_drinks=True)
    port = ScreenPort(visible.host, 'tower-recommended', pytest.fail, None, reader, None, pytest.fail,
                      guard=pytest.fail, communication=pytest.fail, source='game-recommended', clock=lambda: 0.)
    visible.bottles = [bottle(1), bottle(3)]
    frame = reader.frame(visible.image)
    assert reader.decide(frame, port.memory) == 'drink:1'
    port.attempt = Attempt('drink:1', 0., frame=frame, phases={'drink-open', 'drink-use'})
    for row in (dict(slot=1, state='unknown'), bottle(1, available=False), bottle(1, 'coffee')):
        visible.bottles = [row, bottle(3)]
        assert port.reconcile(reader.frame(visible.image)) is Effect.WAIT
        assert not port.memory.history
    visible.bottles = [dict(slot=1, state='empty'), bottle(3)]
    assert port.reconcile(reader.frame(visible.image)) is Effect.APPLIED
    assert len(port.memory.history) == 1 and not port.pending


def test_recommendation_through_screen_port_keeps_the_left_hand_target_until_effect(visible):
    from agent.live_decision.live_core.loop import Effect
    from agent.live_decision.live_core.ports import ScreenPort

    visible.host.log = visible.host.check_tower_date = lambda _: None
    visible.host.context.tasker = NS(stopping=False)
    reader = screen.ScreenReader(visible.host, policy='recommended')
    inputs, checked = [], []

    def next_image():
        device.sequence += 1
        visible.image = object()
        return visible.image

    def tap(x, y):
        assert checked[-1] == (visible.image, (x, y))
        inputs.append((x, y))
        device.last_dispatch = NS(status='succeeded', receipt_id=len(inputs))
        visible.selections = [NS(text='SELECT', box=(402, 1112, 80, 28))] if len(inputs) == 1 else []

    device = NS(screenshot=next_image, tap=tap, sequence=0, last_dispatch=None)
    port = ScreenPort(visible.host, 'tower-recommended', pytest.fail, None, reader, device, pytest.fail,
                      guard=lambda image, point: checked.append((image, point)), communication=pytest.fail,
                      source='recommended', clock=lambda: visible.now,
                      sleep=lambda delay: setattr(visible, 'now', visible.now + delay))
    assert port.dispatch(port.recognize(port.capture()), force_skip=False)
    assert port.attempt.token == 'play:2' and port.attempt.confirmed
    assert [(row['frame'], row['job']) for row in port.attempt.receipts] == [('screen-2', 1), ('screen-3', 2)]
    assert inputs == [(413, 1007), (413, 1007)] and checked[0][0] is not checked[1][0]
    assert port.reconcile(port.recognize(port.capture())) is Effect.WAIT
    assert not port.memory.history
    visible.cards.pop(2)
    assert port.reconcile(port.recognize(port.capture())) is Effect.APPLIED
    assert len(inputs) == 2 and len(port.memory.history) == 1 and not port.pending


def test_reader_observes_only_current_session_fields(visible):
    reader = screen.ScreenReader(visible.host, policy='recommended')
    memory = reader.new_memory('cultivation-recommended')
    current = NS(seq=20, origin='screen')
    old = NS(seq=19, origin='screen')
    state = NS(exam=dict(hp=41, genki=28, score=5000), conflicts=[],
               sources={'exam.hp': current, 'exam.genki': old, 'exam.score': old})

    def observe(*, scene, area, img, fields):
        assert scene == 'HIF_EXAM' and area == 'produce'
        assert img is visible.image and fields['hand'][2]['slot'] == 2
        return current

    reader.session = NS(state=state, observe=observe)
    assert reader.decide(reader.frame(visible.image), memory) == 'play:2'
    assert reader.last_state.hp == 41 and reader.last_state.genki == 0
    assert reader.last_state.score is None


@pytest.mark.parametrize('policy', ['recommended', 'hiro-screen'])
def test_overlay_partial_select_and_floating_card_suppress_new_choices(visible, policy):
    reader = screen.ScreenReader(visible.host, policy=policy)
    memory = reader.new_memory('test')
    visible.layout = 'overlay'
    assert reader.decide(reader.frame(visible.image), memory) is None
    visible.layout = 'partial'
    visible.selections = [NS(text='SE LECT', box=(564, 1112, 80, 28))]
    assert reader.selects(visible.image) == ((604, 1126),)
    assert reader.decide(reader.frame(visible.image), memory) is None
    visible.layout, visible.floating = 'ok', True
    assert reader.decide(reader.frame(visible.image), memory) is None
    assert reader.last_state is None and not visible.opened and not visible.calls
    assert memory.turn == 0 and not memory.history


@pytest.mark.parametrize(('layout', 'next_x', 'expected'), [
    ('partial', 605, [(360, 330)]),
    ('shifted', 607, [(360, 330)]),
    ('partial', None, []),
    ('partial', 443, []),
])
def test_screen_port_rechecks_idle_select_before_deselecting(visible, layout, next_x, expected):
    from agent.live_decision.live_core.ports import ScreenPort

    visible.host.log = visible.host.check_tower_date = lambda _: None
    visible.host.context.tasker = NS(stopping=False)
    reader = screen.ScreenReader(visible.host, policy='recommended')
    visible.layout = layout
    inputs, frames = [], []
    start = visible.now

    def capture():
        device.sequence += 1
        visible.image = object()
        center = next_x if frames else 605
        visible.selections = ([NS(text='SELECT', box=(center - 40, 1111, 80, 28))]
                              if center is not None else [])
        frames.append((visible.image, visible.now - start))
        return visible.image

    def guard(image, point):
        assert image is frames[-1][0] and image is not frames[0][0]
        assert point == (360, 330)

    def tap(x, y):
        inputs.append((x, y))
        device.last_dispatch = NS(status='succeeded', receipt_id=len(inputs))

    device = NS(screenshot=capture, tap=tap, sequence=0, last_dispatch=None)
    port = ScreenPort(visible.host, 'tower-recommended', pytest.fail, None, reader, device, pytest.fail,
                      guard=guard, communication=pytest.fail, source='recommended', clock=lambda: visible.now,
                      sleep=lambda delay: setattr(visible, 'now', visible.now + delay))
    port.dispatch(port.recognize(port.capture()), force_skip=False)
    assert len(frames) == 2 and frames[1][1] == pytest.approx(.8)
    assert inputs == expected
    assert not port.pending and not port.memory.history and reader.last_state is None
    assert not visible.opened and not visible.calls


@pytest.mark.parametrize('policy', ['recommended', 'hiro-screen'])
def test_missing_letters_do_not_prove_zero_cards(visible, policy):
    reader = screen.ScreenReader(visible.host, policy=policy)
    memory = reader.new_memory('test')
    visible.cards.clear()
    assert reader.signature(visible.image) is None
    assert reader.decide(reader.frame(visible.image), memory) is None
    assert visible.opened == []
    visible.empty, visible.layout = True, 'empty'
    frame = reader.frame(visible.image)
    assert reader.usable(frame)
    assert reader.decide(frame, memory) == 'skip'
    assert visible.calls == ['ProduceRecognitionNoCards'] * 2
    assert reader.last_state.hand == [] and not memory.history
    reader.commit(memory, 'skip')
    assert len(memory.history) == 1


def test_hiro_screen_uses_gkh_filled_hand_and_default_advice(visible, monkeypatch):
    reader = screen.ScreenReader(visible.host, policy='hiro-screen')
    memory = reader.new_memory('tower-x')
    card = NS(_id='known', name='テスト+', upgrade_count=1, produce_descriptions=None, effect_display_text='',
              play_move_position_type=None, cost_value=None, category='ProduceCardCategory_Active', stamina=0,
              force_stamina=0)
    monkeypatch.setattr(hiro_module('vision.cards'), 'card_version',
                        lambda identifier, upgrade: card if (identifier, upgrade) == ('known', 1) else None)

    def fill(image, raw, controls):
        assert image is visible.image and len(controls) == 4
        hand = list(raw['hand'])
        hand[3] = dict(hand[3], card_id='known', upgrade=1, source='gkh-hand')
        return dict(raw, hand=hand)

    visible.host.fill_hiro_hand_slots = fill
    assert reader.decide(reader.frame(visible.image), memory) == 'play:3'
    assert reader.last_state.hand[3].name == 'テスト+' and reader.last_state.hand[3].upgrade == 1
    assert not visible.calls and not memory.history
    reader.commit(memory, 'play:3')
    assert memory.history == ['T1 打 テスト+']


def test_light_signature_reads_positions_without_card_art_or_full_observation(visible, monkeypatch):
    reader = screen.ScreenReader(visible.host, policy='recommended')
    monkeypatch.setattr(hiro_module('vision.hif'), 'hand_cards', pytest.fail)
    monkeypatch.setattr(hiro_module('defaults.exam_state'), 'read_screen', pytest.fail)
    assert reader.signature(visible.image) == ((2, 42, 0), ((12, 135), (33, 135), (53, 135), (74, 135)))
    visible.turns = None
    monkeypatch.setattr(hiro_module('vision.ui_templates'), 'box', lambda name: name)
    monkeypatch.setattr(hiro_module('perception.lesson'), '_read_int', lambda *_: 8)
    monkeypatch.setattr(hiro_module('vision.hif'), 'read_extra_turns', lambda *_: None)
    assert reader.signature(visible.image) is None
    monkeypatch.setattr(hiro_module('vision.hif'), 'read_extra_turns', lambda *_: 2)
    assert reader.signature(visible.image)[0] == (10, 42, 0)


@pytest.mark.parametrize(('policy', 'label'), [('recommended', 'tower-recommended'), ('hiro-screen', 'tower-x')])
def test_screen_uses_shared_rank_and_right_edge_digits_without_a_loadout(visible, monkeypatch, policy, label):
    visible.host.read_stamina = pytest.fail
    visible.host.ranking_number = pytest.fail
    reads = []

    def rank(image, read_number, *, hiro, include_columns):
        assert image is visible.image and read_number is visible.host.ranking_number
        assert hiro and include_columns
        reads.append('ranking')
        return dict(rank=6, score=8629, scores=[80279, 66719, 60979, 34001, 26277, 8629], source='hiro_ranking')

    def genki(image):
        assert image is visible.image
        reads.append('genki')
        return 1012

    visible.host.read_genki = genki
    source = hiro_module('defaults.exam_state')
    raw = dict(source.read_screen(visible.image), my_score=29, my_rank_index=6, genki=101)
    monkeypatch.setattr(source, 'read_screen', lambda image: raw)
    monkeypatch.setattr(hiro_module('vision.hif'), 'read_hif_hud', lambda *_a, **_k: dict(
        remaining_turns=2, hp=15, genki=101))
    monkeypatch.setattr('agent.live_decision.idol_road_battle.read_idol_road_live_ranking', rank)
    reader = screen.ScreenReader(visible.host, policy=policy)
    memory = reader.new_memory(label)
    frame = reader.frame(visible.image)
    assert reader.signature(visible.image)[0] == (2, 15, 1012)
    assert reads == ['genki']
    assert reader.decide(frame, memory) == ('play:2' if policy == 'recommended' else 'skip')
    assert frame.score == reader.last_state.score == memory.last_score == 8629
    assert frame.genki == reader.last_state.genki == 1012
    assert reader.last_state.my_rank_index == 6
    assert reader.last_state.npc_scores == [80279, 66719, 60979, 34001, 26277]
    assert reads == ['genki', 'ranking']
    assert raw['my_score'] == 29 and raw['genki'] == 101


@pytest.mark.parametrize(('prior', 'rank', 'column', 'score', 'expected'), [
    (None, 3, 252544, 252544, 252544),
    (None, 3, 0, 0, 0),
    (None, 2, 252544, 252544, None),
    (None, 3, None, 252544, None),
    (None, 3, None, None, None),
    (1797, 3, 252544, 252544, None),
    (0, 3, 120, 120, None),
])
def test_player_column_must_agree_before_using_shared_score(visible, monkeypatch, prior, rank, column, score, expected):
    visible.host.ranking_number = pytest.fail
    source = hiro_module('defaults.exam_state')
    raw = dict(source.read_screen(visible.image), my_score=prior, my_rank_index=3, tower={'my_rank': 3})
    monkeypatch.setattr(source, 'read_screen', lambda image: raw)
    columns = [491213, 350555, None, 210790, 105196, 105083]
    columns[rank - 1] = column
    monkeypatch.setattr('agent.live_decision.idol_road_battle.read_idol_road_live_ranking',
                        lambda *_a, **_k: dict(rank=rank, score=score, scores=columns, source='hiro_ranking'))
    reader = screen.ScreenReader(visible.host, policy='recommended')
    frame = reader.frame(visible.image)
    memory = reader.new_memory('nia-final')
    assert reader.decide(frame, memory) == 'play:2'
    assert frame.score == reader.last_state.score == expected


def test_short_finals_strip_preserves_rivals_and_lessons_do_not_read_a_ranking(visible, monkeypatch):
    visible.host.ranking_number = pytest.fail
    source = hiro_module('defaults.exam_state')
    raw = dict(source.read_screen(visible.image), my_score=None, my_rank_index=3, finals=True,
               npc_scores=[600859, 464026])
    monkeypatch.setattr(source, 'read_screen', lambda image: raw)
    monkeypatch.setattr('agent.live_decision.idol_road_battle.read_idol_road_live_ranking', lambda *_a, **_k:
                        dict(rank=3, score=128092, scores=[600859, 464026, 128092, None, None, None],
                             source='hiro_ranking'))
    reader = screen.ScreenReader(visible.host, policy='recommended')
    memory = reader.new_memory('r1')
    assert reader.decide(reader.frame(visible.image), memory) == 'play:2'
    assert reader.last_state.score == 128092 and reader.last_state.npc_scores == [600859, 464026]
    monkeypatch.setattr('agent.live_decision.idol_road_battle.read_idol_road_live_ranking', pytest.fail)
    memory = reader.new_memory('hajime-lesson-vo')
    assert reader.decide(reader.frame(visible.image), memory) == 'play:2'
    assert reader.last_state.score is None


def test_unrelated_genki_digits_do_not_replace_a_truncated_read(visible, monkeypatch):
    visible.host.read_genki = lambda _: 4567
    monkeypatch.setattr(hiro_module('vision.hif'), 'read_hif_hud',
                        lambda *_a, **_k: dict(remaining_turns=2, hp=15, genki=101))
    reader = screen.ScreenReader(visible.host, policy='recommended')
    memory = reader.new_memory('cultivation-recommended')
    frame = reader.frame(visible.image)
    assert reader.decide(frame, memory) == 'play:2'
    assert frame.genki is None and reader.last_state.genki is None
