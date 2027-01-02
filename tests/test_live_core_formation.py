"""Offline production entry, real pinned writer readbacks and opening steps with synthetic UI observations."""

from types import SimpleNamespace as Obj
from functools import partial
from contextlib import nullcontext

import numpy as np
import pytest

from agent.route import campaign_entry as product
from agent.route import cultivation_formation as formation
from agent.route.cultivation_opening import CultivationOpening

SKIN = 'i_card-skin-jsna-3-017'
IDOL = 'i_card-jsna-3-017'
ACCOUNT = 'PLAN1234'
SUPPORTS = [f's_card-3-{n:04}' for n in (1, 5, 10, 12, 4, 8, 9, 14, 0, 3, 6, 7)]
MEMORIES = ['act-2_009', 'men-2_012', 'men-2_014', 'men-3_003', 'men-3_005', 'men-3_011', 'men-3_012']


def text(label, x, y):
    from agent.production.vision import ocr

    return ocr.Text(label, ocr.Box(x - 10, y - 5, x + 10, y + 5))


def drive(screen, step, *_args, **_kwargs):
    for _ in range(8):
        result = step(screen.shot())
        if result is not None:
            return result
    pytest.fail('No progress through synthetic opening')


@pytest.fixture
def entry(monkeypatch, tmp_path):
    from agent.utils import local_data
    from agent.production.brain import formation_plan
    from agent.production.vision import ocr, support_screens
    from agent.production.vision import memory_icons as service_vision_memory_icons
    from agent.production.produce import prep_steps, idol_select, formation_survey
    from agent.production.produce import formation_menu as menu
    from agent.production.runtime import opening, nia_sample

    monkeypatch.setenv('GKH_GUIDES_FETCH', '0')
    monkeypatch.setenv('GKH_GUIDES_DIR', str(tmp_path))
    monkeypatch.setattr(local_data, 'DEFAULT_RUNTIME_ROOT', tmp_path)
    monkeypatch.setattr(formation, '_inventory_root', lambda: tmp_path)
    monkeypatch.setattr(formation, 'formation_account', lambda _: ACCOUNT)
    options = dict(auto=True, auto_main_attr=True, auto_support=True, auto_memory=True)
    nodes = {
        'ProduceHifAutoFormationSettings': {'attach': options},
        'ProduceChooseIdol': {'recognition': {'param': {'custom_recognition_param': {
            'idol_name': '十王星南', 'song_name': 'ガラクタロード'}}}},
    }
    context = Obj(get_node_data=nodes.get)
    frame = Obj(img='menu', texts=[], has_dialog=False)
    screen = Obj(frame=frame, shot=lambda: frame)
    device = Obj(tap=lambda *_: pytest.fail('Unexpected device input'), swipe=lambda *_: None, authorise=lambda: None)
    rt = Obj(screen=screen, device=device, raw_device=device, drive=partial(drive, screen), sleep=lambda _: None,
             clock=lambda: 0.)
    state = Obj(rt=rt, context=context, options=options, report={'produce': 'produce-007'},
                base=dict(support_set=4, memory_set=7, main_attr='Da', rental_attr='Da'),
                selected=[], writes=[], readback=True, rental=True, started=[], calls=[], support=[], memory=[], attrs={})
    inventory = {cid: dict(level=60, limit_rank='SupportCardLevelLimitRank__4') for cid in SUPPORTS}
    rentals = [dict(support_card_id='s_card-3-0011', level=60, limit_rank='SupportCardLevelLimitRank__4')]
    memories = [dict(card=dict(card_id=f'p_card-00-{cid}', upgrade=0), timing='initial' if i < 4 else 'mid',
                     slot=i, cell=[i // 3, i % 3], stats=dict(Vo=49, Da=43, Vi=46, hp=6), abilities=[])
                for i, cid in enumerate(MEMORIES)]
    with formation._inventory_store(ACCOUNT) as store:
        formation._save_inventory(store, 'supports', dict(cards=inventory, rentals=rentals, complete=True))
        store.save_snapshot('memories', [], 'test', raw=dict(entries=memories, complete=True))

    build = formation_plan.build

    def plan(skin, **params):
        assert skin == SKIN
        state.calls.append(params)
        assert (params['support_inventory'] is not None) == options['auto_support']
        assert (params['memory_inventory'] is not None) == options['auto_memory']
        return build(skin, **params)

    def survey(dev, mode, **kwargs):
        return dict(mode=mode, sets=[dict(kind='support', set=2, mode='tower', filled=0),
                                    dict(kind='support', set=18, mode=mode, filled=0),
                                    dict(kind='memory', set=19, mode=mode, filled=0)])

    def support_page(img):
        ids = state.support or [None] * 5
        number = getattr(state, 'wrong_support_no', 18)
        return dict(view='step2' if img == 2 else 'formation', number=number,
                    slots=[dict(support_card_id=cid, slot=i, attr=state.attrs.get(cid)) for i, cid in enumerate(ids)])

    def memory_icons(*_args, **_kwargs):
        from agent.production.vision import memory_icons as service_vision_memory_icons

        card_key = service_vision_memory_icons.card_key
        return [dict(slot=i, known=bool(cid), empty=not cid, card=card_key(cid) if cid else None)
                for i, cid in enumerate(state.memory or [None] * 4)]

    def write_support(_dev, plan, **kwargs):
        if state.readback:
            state.support = [item['support_card_id'] for item in plan['support']['own']]
            state.attrs = {item['support_card_id']: item['attr'] for item in plan['support']['own']}
        return [dict(slot=i, to=row['support_card_id']) for i, row in enumerate(plan['support']['own'])]

    def write_memory(_dev, plan, **kwargs):
        state.memory = plan['memory']['cards']
        return [dict(slot=i, to=cid) for i, cid in enumerate(state.memory)]

    def enter_step1(runtime, skin, *, scope=None):
        assert skin == SKIN
        frame.img = 2

    def find(current, target, **kwargs):
        if target == f'Produce.TextStepIndicator{current.img}':
            return Obj()
        if current.img == 4 and target == 'Produce.TextStepIndicator4Or2':
            return Obj()
        if current.img == 3 and target == 'Produce.Step3.ButtonNext':
            return Obj()

    def advance(rt, current, _indicator, _button, step):
        assert current.img == step
        current.img += 1
        return True

    def select_set(number, **_kwargs):
        state.selected.append((frame.img, number))
        return True

    def step4(runtime, **kwargs):
        assert frame.img == 4
        state.boost = kwargs

    menus = Obj(open=lambda: None, ensure_mode=lambda m: state.writes.append(m),
                ensure_tab=state.writes.append, ensure_set=state.writes.append)
    monkeypatch.setattr(menu, 'Menu', lambda dev: menus)
    monkeypatch.setattr(menu, 'read_memory_icons', memory_icons)
    monkeypatch.setattr(menu, 'fix_support', write_support)
    monkeypatch.setattr(menu, 'fix_memory', write_memory)
    monkeypatch.setattr(menu, 'check_memory_totals', lambda *_: None)
    monkeypatch.setattr(support_screens, 'read_support_formation', support_page)
    monkeypatch.setattr(service_vision_memory_icons, 'read_step3_icons', memory_icons)
    monkeypatch.setattr(ocr, 'screen_texts', lambda _: [text(
        f"{18 if options.get('reserved_slots', True) else 19}/20", 120, 270)])
    monkeypatch.setattr(formation_plan, 'build', plan)
    monkeypatch.setattr(formation_survey, 'survey', survey)
    monkeypatch.setattr(prep_steps, 'select_set', select_set)
    monkeypatch.setattr(idol_select, 'has_image', lambda _: True)
    monkeypatch.setattr(nia_sample, 'choose_difficulty', lambda *a, **kw: None)
    monkeypatch.setattr(opening.nav, 'goto_home', lambda _: None)
    monkeypatch.setattr(opening.nav, 'find', find)
    monkeypatch.setattr(opening, 'enter_produce', lambda *_a, **_kw: 'new')
    monkeypatch.setattr(opening, 'select_scenario', lambda *a: None)
    monkeypatch.setattr(opening, 'select_hif', lambda *a: None)
    monkeypatch.setattr(opening, 'set_event_mode', lambda *a: None)
    monkeypatch.setattr(opening, 'choose_mode', lambda *a, **kw: True)
    monkeypatch.setattr(opening, 'step1', enter_step1)
    monkeypatch.setattr(opening, '_next_enabled', lambda *a: Obj() if state.rental else None)
    monkeypatch.setattr(opening, '_tap_next_once', advance)
    monkeypatch.setattr(opening, 'step4', step4)
    monkeypatch.setattr(opening, 'start', lambda runtime: state.started.append(frame.img))
    monkeypatch.delenv('GKH_FORMATION_AUTOFIX', raising=False)
    monkeypatch.delenv('GKH_FORMATION_PLAN', raising=False)

    def run(segment='qualify'):
        opening = CultivationOpening(costs={segment: 20}, persist=lambda *_: None, refill=False)
        opening.enter(rt, segment, skin=SKIN, difficulty='master', formation=state.base,
            setup=lambda runtime: product.product_formation(runtime, segment, context, device, {}, state.report,
                                                            skin=SKIN, formation=state.base))
    state.run = run
    return state


@pytest.mark.parametrize('mode, produce, family', [
    ('qualify', 'produce-007', 'hif'), ('hajime', 'produce-003', 'hajime'), ('nia', 'produce-005', 'nia')])
def test_selected_presets_reach_pinned_opening(entry, mode, produce, family):
    from agent.production.brain import formation_plan as service_brain_formation_plan

    entry.options['reserved_slots'] = False
    entry.report['produce'] = produce
    entry.run(mode)
    assert entry.writes == [family, 'support', 18, 'memory', 19]
    assert entry.selected == [(2, 18), (3, 19)]
    assert entry.started == [4]
    assert entry.report['formation_plan']['main_attr'] == 'Vi'
    assert entry.report['formation_inventory']['memory_source'] == 'cache'
    assert entry.report['formation_inventory']['support_source'] == 'cache'
    assert entry.report['formation_changes']['support'] and entry.report['formation_changes']['memory']
    assert len(entry.support) == 5 and len(entry.memory) == 4
    assert entry.support == [row['to'] for row in entry.report['formation_changes']['support']]
    assert entry.memory == [row['to'] for row in entry.report['formation_changes']['memory']]
    assert 'memory_refresh' not in entry.report['formation_inventory']
    root = formation._inventory_root() / 'accounts' / ACCOUNT
    slots = service_brain_formation_plan.recorded_slots
    assert slots(root, family, 'memory') == [19] and slots(root, family, 'support') == [18]
    assert not slots(root, 'other', 'memory')
    assert entry.base == dict(support_set=4, memory_set=7, main_attr='Da', rental_attr='Da')


@pytest.mark.parametrize('mode, produce, family', [
    ('qualify', 'produce-007', 'hif'), ('hajime', 'produce-003', 'hajime'), ('nia', 'produce-005', 'nia')])
def test_reserved_entry_does_not_search_for_blank_sets(entry, monkeypatch, mode, produce, family):
    from agent.production.produce import formation_survey

    monkeypatch.setattr(formation_survey, 'survey', lambda *a, **kw: pytest.fail('Unexpected survey'))
    entry.report['produce'] = produce
    entry.run(mode)
    assert entry.writes == [family, 'support', 18, 'memory', 18]
    assert entry.selected == [(2, 18), (3, 18)] and entry.started == [4]


@pytest.mark.parametrize('manual', ['support', 'memory'])
def test_manual_half_and_manual_attribute_are_never_overwritten(entry, manual):
    entry.options.update(auto_main_attr=False, **{f'auto_{manual}': False, f'overwrite_{manual}': '13'})
    entry.run()
    assert manual not in entry.writes and manual not in entry.report['formation_plan']
    assert entry.selected == [(2, 4 if manual == 'support' else 18), (3, 7 if manual == 'memory' else 18)]
    assert entry.report['formation_plan']['main_attr'] == 'Da'
    assert entry.calls[0]['fixed_main'] is True


def test_changed_preset_after_write_stops_before_entry(entry):
    from agent.production.produce import formation_check

    entry.wrong_support_no = 11
    with pytest.raises(formation_check.FormationMismatch, match='11'):
        entry.run()
    assert entry.started == [] and entry.selected == [(2, 18)]


def test_failed_write_is_not_a_preset_receipt(entry):
    from agent.production.produce import formation_menu

    entry.readback = False
    with pytest.raises(formation_menu.FormationWriteError, match='写完回读'):
        entry.run()
    assert entry.started == entry.selected == []
    assert 'formation_changes' not in entry.report
    assert not (formation._inventory_root() / 'accounts' / ACCOUNT).exists()


def test_retry_obeys_current_manual_choice_and_does_not_rewrite(entry):
    entry.run()
    entry.options.update(auto_memory=False)
    with pytest.raises(ValueError, match='自动编成开关'):
        entry.run()
    assert len(entry.calls) == 1 and entry.started == [4]


def test_no_rental_returns_home_and_never_uses_another_card(entry, monkeypatch):
    from agent.production.produce import rental as service_produce_rental
    from agent.production.produce import formation_steps
    from agent.production.runtime import loop, opening

    attempts = []
    entry.rental = False
    monkeypatch.setattr(service_produce_rental, 'last_failure', lambda: {'reason': 'refind_failed'})
    monkeypatch.setattr(formation_steps, 'rental_pick',
                        lambda plan, attr, main: attempts.append((attr, main)) or False)
    monkeypatch.setattr(opening, '_home_after_rental_failure', lambda _: attempts.append('home'))
    with pytest.raises(loop.ResumeBlocked):
        entry.run()
    assert attempts == [('Vi', 'Vi'), 'home'] and not entry.started


def test_prepare_only_uses_the_same_choice_and_never_spends_ap(entry, monkeypatch):
    from agent.production.runtime import frame as frames
    from agent.live_decision.live_core import device as maa_device

    monkeypatch.setattr(maa_device, 'maa_route', lambda *a, **kw: nullcontext(entry.rt))
    monkeypatch.setattr(product, 'MaaDevice', lambda *a, **kw: entry.rt.device)
    ui = Obj(context=entry.context, authorised=lambda: None, attempts=[], clock=lambda: 0., sleep=lambda _: None,
             capture=lambda: None, frame=Obj(image='confirm'))
    master = product.load_native_tower()[1].master()
    cost = next(row['actionPointQuantity'] for row in master.rows('Produce') if row['id'] == 'produce-007')
    monkeypatch.setattr(frames, 'Frame', lambda *_: Obj(texts=[text(f'80→{80 - cost}', 400, 1100)]))
    args = dict(support_set='4', memory_set='7', attribute='Da')
    result = product.prepare_auto_qualifier(entry.context, ui, args, entry.report)
    assert result['status'] == 'prepared' and result['quoted_ap']['cost'] == cost
    assert entry.selected == [(2, 18), (3, 18)] and entry.started == []
    assert 'starts' not in result


def test_no_art_uses_authorized_maa_and_stops_on_missing_receipt(entry, monkeypatch):
    from agent.production.produce import idol_select
    from agent.production.runtime import loop, opening

    selected = []
    monkeypatch.setattr(idol_select, 'has_image', lambda _: False)
    previous = opening.step1
    entry.rt.screen.frame.img = 1
    entry.rt.device.authorise = lambda: selected.append('authorized')
    entry.context.run_task = lambda name, **kw: selected.append(name) or Obj(status=Obj(succeeded=False))
    entry.options.update(auto=False)
    with pytest.raises(loop.ResumeBlocked, match='Maa'):
        entry.run('nia')
    assert opening.step1 is previous
    assert selected == ['authorized', 'ProduceChooseIdolFlag'] and not entry.started


@pytest.mark.parametrize('title', ['[ガラクタロード]', 'ガラクタ…', '[荆棘之路]'])
def test_finals_require_both_idol_and_card_from_the_pinned_master(title):
    master = product.load_native_tower()[1].master()
    frame = Obj(texts=[text(title, 480, 120), text('十王星南', 490, 185)])
    assert product.verify_finals_idol(frame, master, IDOL) == IDOL
    frame.texts[-1] = text('雨夜燕', 490, 185)
    with pytest.raises(ValueError):
        product.verify_finals_idol(frame, master, IDOL)


def test_finals_use_full_cells_in_the_short_list_without_changing_the_shared_picker():
    from agent.production.produce import memory_picker as picker

    original = picker.GRID_Y
    image = np.full((1280, 720, 3), 255, np.uint8)
    for top in (410, 552, 690):
        image[top:top + 120, 40:240] = (150, 60, 7)
    cells = formation.finals_memory_cells(image, picker)
    assert [row['center'] for row in cells.values()] == [(140, 612), (140, 750)]
    assert picker.GRID_Y == original


@pytest.mark.parametrize('failure', ['none', 'columns', 'duplicate_columns', 'idol', 'receipt', 'clipped', 'duplicate'])
def test_confirmation_binds_the_qualifier_memory_and_once_only_charge(monkeypatch, failure):
    from agent.production.runtime import loop, opening

    master = product.load_native_tower()[1].master()
    blocked = loop.ResumeBlocked
    expected = ('2222', '837', '1591')
    name = '雨夜燕' if failure == 'idol' else '十王星南'
    wrong = failure in ('columns', 'duplicate_columns')
    values = (expected[2], expected[1], expected[0]) if wrong else expected
    if failure == 'clipped':
        values = (*expected[:2], '159')
    button = text('本戦', 351, 1075)
    confirm = Obj(img='confirm', texts=[text('80→60', 265, 1100), text('[ガラクタロード]', 540, 120),
                  text(name, 570, 181), button, *[text(n, x, 492) for n, x in zip(values, (400, 525, 640))]])
    screen = Obj(frame=confirm)
    screen.shot = lambda: screen.frame
    inputs, persisted, checked = [], [], []

    def tap(*point):
        inputs.append(point)
        assert persisted == [None]
        screen.frame = Obj(img='started', texts=[])
        return None if failure == 'receipt' else 32

    device = Obj(tap=tap)
    if failure in ('duplicate', 'duplicate_columns'):
        confirm.img = np.zeros((1280, 720, 3), np.uint8)
        confirm.texts.append(text('Vo ' + values[0] if wrong else values[0], 401, 491))
        device.context = Obj()
    if failure == 'clipped':
        # The saved HIF confirmation read 1591 as 159 in a full-screen pass.
        confirm.img = np.zeros((1280, 720, 3), np.uint8)
        for left in (345, 470, 585):
            confirm.img[475:510, left:left + 22] = (0, 0, 240)
        digits = iter((*expected, *expected))

        def read_column(node, pixels, **kwargs):
            assert node == 'HifStartMemoryNumber' and pixels.shape[0] == 70
            return Obj(hit=True, filtered_results=[Obj(text=next(digits))])

        device.context = Obj(run_recognition=read_column)
    rt = Obj(device=device, raw_device=device, screen=screen, drive=partial(drive, screen), sleep=lambda _: None)
    monkeypatch.setattr(opening.nav, 'find', lambda frame, key:
                        button if frame is confirm and key == opening.FINALS_START_BUTTON else None)
    monkeypatch.setattr(opening, 'check_main_memory', lambda rt, memory: checked.append(memory))
    monkeypatch.setattr(opening, '_confirm_assist_start', lambda _: None)
    start = CultivationOpening(costs={'main': 20}, refill=False,
                        persist=lambda records: persisted.append(records['main']['sdk_success']))

    def run():
        start.enter(rt, 'main', skin=SKIN, memory=expected,
                    verify_idol=lambda frame: product.verify_finals_idol(frame, master, IDOL))

    if failure not in ('idol', 'receipt'):
        run()
        assert persisted == [None, True]
        assert start.starts['main']['confirmed_idol'] == IDOL
        if failure in ('clipped', 'duplicate'):
            assert checked == [] and inputs == [(351, 1075)]  # no selector opened
            return
    else:
        with pytest.raises(blocked):
            run()
    if failure == 'idol':
        assert checked == [expected]
        assert inputs == persisted == []
    else:
        screen.frame = confirm
        with pytest.raises(blocked, match='already submitted'):
            run()
        assert inputs == [(351, 1075)]
        assert start.starts['main']['sdk_success'] is (None if failure == 'receipt' else True)
        if wrong:
            assert checked == [expected]  # Hiro's selector, no second column veto.


@pytest.mark.parametrize('extra,expected', [
    ([('２，２２２', 401, 491)], (2222, 2222, 1591)),
    ([('2222', 401, 506)], None),
    ([('2223', 401, 491)], None),
    ([('2222', 401, 474)], (2222, 2222, 1591)),
])
def test_ordinary_memory_repeated_values_stay_in_their_original_columns(extra, expected):
    from agent.route.cultivation_opening import _memory_columns

    rows = [text('2222', 400, 492), text('2222', 525, 492), text('1591', 640, 492)]
    frame = Obj(img=None, texts=rows + [text(*args) for args in extra])
    assert _memory_columns(frame, ('2222', '2222', '1591')) == expected


@pytest.mark.parametrize('outcome', ['selected', 'duplicate_ok', 'different', 'already_closed', 'ambiguous_ok', 'chain_ok'])
def test_finals_picker_only_confirms_a_matching_live_header(monkeypatch, outcome):
    from agent.production.vision import ocr
    from agent.production.produce import memory_select as memory
    from agent.production.runtime import loop, opening

    master = product.load_native_tower()[1].master()
    button = text('OK', 351, 1078)
    selected = [text('[ガラクタロード]', 400, 24), text('十王星南', 422, 64)]
    other = [text('[ガラクタロード]', 400, 24), text('雨夜燕', 422, 64)]
    initial = Obj(img='start', texts=[text('[ガラクタロード]', 420, 120), text('雨夜燕', 440, 185)])
    fresh = Obj(img='list' if outcome != 'already_closed' else 'start')
    actions = []
    rt = Obj(screen=Obj(frame=initial, shot=lambda: fresh), device=Obj(tap=lambda *point: actions.append(point)),
             sleep=lambda _: None)
    monkeypatch.setattr(opening, 'on_start_confirm', lambda frame: frame.img == 'start')

    def read(image, rect):
        if rect[1] == 12:
            return other if outcome == 'different' else selected
        if outcome == 'duplicate_ok':
            return [button, text(' ok ', 352, 1077)]
        if outcome == 'chain_ok':
            return [button, text('OK', 359, 1078), text('OK', 367, 1078)]
        return [button, text('OK', 381, 1111)] if outcome == 'ambiguous_ok' else [button]

    def miss_or_select(expected, **callbacks):
        # The pinned selector also sends OK on exhaustion. Only a matching fresh header may accept it.
        callbacks['click'](*memory.MEMORY_OK_BTN)
        return True

    monkeypatch.setattr(ocr, 'screen_texts', read)
    monkeypatch.setattr(memory, 'select_memory', miss_or_select)
    if outcome in ('selected', 'duplicate_ok', 'ambiguous_ok', 'chain_ok'):
        product.select_finals_memory(rt, master, IDOL)
        assert actions == [memory.MEMORY_OK_BTN]
    else:
        with pytest.raises(loop.ResumeBlocked):
            product.select_finals_memory(rt, master, IDOL)
        assert not actions


def test_finals_memory_missing_grid_uses_original_slots_scroll_and_ok(monkeypatch):
    from agent.production.vision import ocr
    from agent.production.produce import memory_select as memory
    from agent.production.runtime import opening

    master = product.load_native_tower()[1].master()
    actions = []
    original = Obj(texts=[text('[ガラクタロード]', 447, 120), text('雨夜燕', 448, 182)])
    frame = Obj(img=np.zeros((1280, 720, 3), np.uint8), texts=[])
    rt = Obj(screen=Obj(frame=original, shot=lambda: frame), sleep=lambda _: None,
             device=Obj(tap=lambda *p: actions.append(p), swipe=lambda *p, duration: actions.append((*p, duration))))
    monkeypatch.setattr(opening, 'on_start_confirm', lambda _: False)
    monkeypatch.setattr(ocr, 'screen_texts',
                        lambda *_: [text('[ガラクタロード]', 397, 24), text('十王星南', 418, 64)])

    def select(expected, **callbacks):
        callbacks['click'](*memory.MEMORY_CELLS[1])
        callbacks['swipe'](360, 900, 360, 620, 1.2)
        callbacks['click'](*memory.MEMORY_OK_BTN)
        return True

    monkeypatch.setattr(memory, 'select_memory', select)
    product.select_finals_memory(rt, master, IDOL)
    assert actions == [memory.MEMORY_CELLS[1], (360, 900, 360, 620, 1.2), memory.MEMORY_OK_BTN]
    assert product.verify_finals_idol(Obj(texts=[]), master, IDOL) is None
