"""Exercise the product formation readers and pickers on offline Maa page transitions."""

from types import SimpleNamespace as Obj

import numpy as np
import pytest

from agent.route import cultivation_formation as formation
from agent.production.vision import ocr, support_screens
from agent.production.produce import rental
from agent.production.produce import formation_steps as steps
from agent.production.produce import formation_writer as writer
from agent.production.runtime import opening
from agent.route.campaign_entry import product_formation
from agent.production.loop.errors import ResumeBlocked
from agent.production.bench_bridge import tower

SKIN = 'i_card-skin-jsna-3-017'
TARGET = 's_card-3-0001'


def _text(label, x, y):
    return ocr.Text(label, ocr.Box(x - 10, y - 4, x + 10, y + 4))


@pytest.mark.parametrize('other', ['荆棘之路', 'ガラクタ…', '[ガラクタロード]'])
def test_finals_translated_title_cannot_be_overridden_by_a_different_original(monkeypatch, other):
    from agent.route.campaign_entry import verify_finals_idol

    master = tower.master()
    frame = Obj(img='old', texts=[_text(other, 500, 115), _text('Agitato', 500, 141), _text('花海咲季', 500, 178)])
    monkeypatch.setattr(ocr, 'screen_texts', lambda *_: pytest.fail('Discarded conflicting title'))
    with pytest.raises(ValueError, match='finals_idol_conflict'):
        verify_finals_idol(frame, master, 'i_card-hski-3-022')
    frame.texts[0] = _text(other, 500, 207)
    assert verify_finals_idol(frame, master, 'i_card-hski-3-022') == 'i_card-hski-3-022'
    frame.img = None
    frame.texts.pop(1)
    # A missing title adds no confirmation. It cannot become a conflicting identified card.
    assert verify_finals_idol(frame, master, 'i_card-hski-3-018') is None


def _setup(mode='nia', *, automatic=False):
    options = dict(auto=automatic, auto_support=False, auto_memory=False)
    context = Obj(get_node_data=lambda _: dict(attach=options))
    report = {'produce': 'produce-007'} if mode == 'qualify' else {}
    return product_formation(None, mode, context, None, {}, report, skin=SKIN, formation=dict(main_attr='Da'))


@pytest.mark.parametrize('case, mode, auto', [
    ('equivalent', 'nia', False), ('other_id', 'qualify', True), ('excluded', 'hajime', False),
    ('different_attr', 'nia', False), ('alternative', 'qualify', True), ('covered', 'hajime', False)])
def test_rental_refind_uses_card_not_player_and_keeps_scored_alternatives(monkeypatch, case, mode, auto):
    controls = support_screens.CONTROLS
    original = rental._find_row, rental._card_sig
    own = [dict(support_card_id=f's_card-3-{i:04}', level=50, attr=attr)
           for i, attr in [(4, 'Da'), (8, 'Da'), (9, 'Da'), (1, 'Vo'), (0, 'Vi')]]
    plan = dict(idol=dict(plan='ProducePlanType_Plan2'), support=dict(own=own))
    wanted = dict(support_card_id='s_card-3-0014', name='まじか。', level=45, attr='Da', breaks=1)
    winner = dict(player='P', card=wanted, center=(360, 632))
    # Same player and title as before but the observed ID is one of our own five.
    changed = dict(player='P', card=dict(wanted, support_card_id=own[0]['support_card_id']), center=(360, 660))
    after = [changed]
    if case == 'equivalent':
        after.append(dict(winner, player='another', center=(360, 770)))
    if case == 'different_attr':
        changed['card'].update(support_card_id='s_card-3-0006', attr='Vi')
    if case == 'excluded':
        changed['card'] = dict(wanted, level=5)
    if case == 'covered':
        changed.update(covered=True, card=wanted)
    if case == 'alternative':
        after.append(dict(winner, player='B', card=dict(wanted, support_card_id='s_card-3-0017', name='ほら、一緒に持と♪'),
                          center=(360, 801)))
    swipes, clicks = [], []

    def rows():
        return dict(rows=after if swipes else [winner], controls=controls)

    device = Obj(swipe=lambda *p: swipes.append(p), click=lambda *p: clicks.append(p))
    monkeypatch.setattr(rental, 'device', device)
    monkeypatch.setattr(rental, '_sleep', lambda _: None)
    monkeypatch.setattr(rental, 'progress', lambda _: None)
    monkeypatch.setattr(rental, '_rows', rows)
    monkeypatch.setattr(rental, '_ensure_plan_fit', lambda: None)
    monkeypatch.setattr(rental, '_list_still_open', lambda: False)
    monkeypatch.setattr(rental, 'rental_mismatch', lambda: False)
    monkeypatch.setattr(rental, '_LAST_FAILURE', None)
    with _setup(mode, automatic=auto):
        if case == 'excluded':
            accepted = rental.pick_rental('Da', scorer=lambda row: 100 if row['card'] == wanted else None)
        else:
            accepted = steps.rental_pick(None if case == 'different_attr' else plan, 'Da')
    assert (rental._find_row, rental._card_sig) == original
    assert swipes and clicks[0] == rental.RENTAL_SLOT
    if case in ('equivalent', 'alternative'):
        target = (360, 770) if case == 'equivalent' else (360, 801)
        assert accepted and clicks[1:] == [target, tuple(controls['decide'])]
    else:
        assert not accepted and clicks[1:] == [tuple(controls['cancel'])]
        assert rental.last_failure()['reason'] == 'refind_failed'


def test_finals_never_install_rental_search():
    before = rental._card_sig, rental._find_row
    with _setup('main'):
        assert (rental._card_sig, rental._find_row) == before


@pytest.mark.parametrize('path', ['top', 'refind', 'fallback'])
@pytest.mark.parametrize('identity', [None, 's_card-3-0014'])
def test_rental_requires_a_card_before_deciding_even_on_fallback(monkeypatch, path, identity):
    controls = support_screens.CONTROLS
    original = rental.best_row, rental.scored_best
    level = 60 if path == 'top' else 45
    known = dict(support_card_id='s_card-3-0014', name='まじか。', attr='Da', level=level, breaks=1)
    observed = dict(known, support_card_id=identity, name=None)
    first = dict(card=known, player='P', center=(360, 632))
    last = dict(card=observed, player='P', center=(360, 804))
    swipes, clicks = [], []

    def rows():
        return dict(rows=[first if path == 'refind' and not swipes else last], controls=controls)

    monkeypatch.setattr(rental, 'device', Obj(click=lambda *p: clicks.append(p), swipe=lambda *p: swipes.append(p)))
    monkeypatch.setattr(rental, '_rows', rows)
    monkeypatch.setattr(rental, 'RENTAL_REFRESHES', 0)
    monkeypatch.setattr(rental, 'FALLBACK_ON', True)
    monkeypatch.setattr(rental, '_LAST_FAILURE', None)
    monkeypatch.setattr(rental, '_sleep', lambda _: None)
    monkeypatch.setattr(rental, 'progress', lambda _: None)
    monkeypatch.setattr(rental, '_ensure_plan_fit', lambda: None)
    monkeypatch.setattr(rental, '_list_still_open', lambda: False)
    monkeypatch.setattr(rental, 'rental_mismatch', lambda: False)
    expected = [rental.RENTAL_SLOT]
    options = {}
    if path == 'fallback':
        expected.extend([tuple(controls['cancel']), rental.RENTAL_SLOT])
        options = dict(scorer=lambda _: None, fallback=lambda attr: attr == 'Da')
    with _setup('nia'):
        success = rental.pick_rental('Da', **options)
    if identity:
        expected.extend([last['center'], tuple(controls['decide'])])
    else:
        expected.append(tuple(controls['cancel']))
    assert clicks == expected
    assert success is bool(identity)
    assert (rental.best_row, rental.scored_best) == original
    assert observed['name'] is None


@pytest.mark.parametrize('fallback', [False, True])
def test_no_recommended_rental_obeys_optional_fallback_and_zero_refresh(monkeypatch, fallback):
    controls = support_screens.CONTROLS
    alternative = dict(card=dict(support_card_id=TARGET, name='A', attr='Vo', level=50, breaks=2),
                       center=(360, 778))
    clicks = []
    monkeypatch.setattr(rental, 'device', Obj(click=lambda *p: clicks.append(p), swipe=lambda *_: None))
    monkeypatch.setattr(rental, '_rows', lambda: dict(rows=[alternative], controls=controls))
    monkeypatch.setattr(rental, 'RENTAL_REFRESHES', 0)
    monkeypatch.setattr(rental, 'FALLBACK_ON', fallback)
    monkeypatch.setattr(rental, '_LAST_FAILURE', None)
    monkeypatch.setattr(rental, '_sleep', lambda _: None)
    monkeypatch.setattr(rental, 'progress', lambda _: None)
    monkeypatch.setattr(rental, '_ensure_plan_fit', lambda: None)
    monkeypatch.setattr(rental, '_list_still_open', lambda: False)
    monkeypatch.setattr(rental, 'rental_mismatch', lambda: False)
    with _setup('qualify', automatic=True):
        assert rental.pick_rental('Da', scorer=lambda _: None, fallback=lambda attr: attr == 'Vo') is fallback
    expected = [rental.RENTAL_SLOT, tuple(controls['cancel'])]
    if fallback:
        expected.extend([rental.RENTAL_SLOT, alternative['center'], tuple(controls['decide'])])
    assert clicks == expected


@pytest.mark.parametrize('case', ['found', 'missing', 'selection_changed', 'detail'])
def test_fixed_support_search_scroll_and_recovery(monkeypatch, case):
    monkeypatch.delenv('GKH_CARD_SEARCH_FILTER', raising=False)
    controls = support_screens.LIST_CONTROLS
    tile = (140, 675)
    calls, swipes = [], []
    page = Obj(index=0, detail=False, selected=False)

    def swipe(*point, duration, hold):
        swipes.append((point, duration, hold))
        if point == writer.LIST_SWIPE:
            page.index += 1
            page.detail = case == 'detail' and page.index == 1

    def click(*point):
        calls.append(point)
        if point == writer.SUPPORT_DETAIL_BACK:
            page.detail = False
        if point == tile:
            page.selected = case != 'selection_changed'

    def read(current):
        if current.detail:
            return None
        # A partial match at the edge must never be tapped.
        partial = current.index == 0
        target = 'other' if case == 'missing' and not partial else TARGET
        card = dict(support_card_id=target, partial=partial, center=(140, 555) if partial else tile,
                    selected=current.selected)
        return dict(controls=controls, cards=[card], pages=1, page=1)

    rt = Obj(device=Obj(swipe=swipe, tap=click), screen=Obj(shot=lambda: Obj(img=page)), sleep=lambda _: None)
    dev = formation._formation_device(rt)
    dev.ocr = lambda _: [('上限解放',), ('Lv強化',)]
    if case in ('missing', 'selection_changed'):
        with pytest.raises(writer.FormationWriteError):
            writer.pick_support(dev, TARGET, read_list=read)
        assert calls == ([tile] if case == 'selection_changed' else []) + [tuple(controls['cancel'])]
    else:
        writer.pick_support(dev, TARGET, read_list=read)
        assert calls == ([writer.SUPPORT_DETAIL_BACK] if case == 'detail' else []) + [tile, tuple(controls['decide'])]
    assert len(swipes) >= 2
    assert all((duration, hold) == (writer.LIST_SWIPE_DURATION, writer.LIST_SWIPE_HOLD)
               for _, duration, hold in swipes)


@pytest.mark.parametrize('direction', ['asc', 'desc', 'unread'])
def test_memory_sort_uses_visible_arrow_and_does_not_click_unknown_pages(direction):
    from agent.production.produce import memory_filter as filters

    x, y, *_ = filters.DIR_ICON
    clicks = []

    def image():
        pixels = np.zeros((1280, 720, 3), np.uint8)
        if direction != 'unread':
            y_tip = y + 20 if direction == 'desc' or clicks else y + 5
            pixels[y + 5:y + 24, x + 8:x + 10] = 255
            pixels[y_tip:y_tip + 4, x + 2:x + 18] = 255
        return pixels

    rt = Obj(device=Obj(tap=lambda *p: clicks.append(p)), screen=Obj(shot=lambda: Obj(img=image())),
             sleep=lambda _: None)
    dev = formation._formation_device(rt)
    dev.ocr = lambda _: []
    if direction == 'unread':
        with pytest.raises(filters.MemoryFilterError):
            filters.ensure_newest_first(dev)
        assert not clicks
    else:
        filters.ensure_newest_first(dev)
        assert clicks == ([filters.DIR_BTN] if direction == 'asc' else [])
        assert filters.sort_direction(dev.shoot()) == 'desc'


@pytest.mark.parametrize('lost_popup', [False, True])
def test_memory_slice_selects_only_requested_filters_and_restores_sort(lost_popup):
    from agent.production.produce import memory_filter as filters

    state = Obj(tab='list', sort='タグ', direction='asc', filters=set())
    decide, clear, plan, mode = (495, 1150), (500, 955), (110, 465), (152, 755)
    sort_positions = {'入手': (150, 289), 'タグ': (320, 365)}
    clicks = []

    def image():
        pixels = np.zeros((1280, 720, 3), np.uint8)
        x, y, *_ = filters.DIR_ICON
        tip = y + 20 if state.direction == 'desc' else y + 5
        pixels[y + 5:y + 24, x + 8:x + 10] = 255
        pixels[tip:tip + 4, x + 2:x + 18] = 255
        return pixels

    def read(_):
        labels = [('決定', decide)]
        if state.tab == 'list':
            labels.append((state.sort, filters.PILL))
        else:
            labels += [('ソート・フィルタ', (215, 125)), *filters.TABS.items()]
            if state.tab == 'ソート':
                labels += [('表示順', (100, 215)), *sort_positions.items()]
            else:
                labels += [('リセット', clear), ('プラン', (93, 412)), (filters.PLAN_LABELS['logic'], plan),
                           ('スキルカードタイプ', (154, 549)), ('プロデュース', (150, 660)),
                           (filters.PRODUCE_LABELS['hif'], mode), ('保護済みメモリー', (145, 822))]
        return [(s, 1., (x - 8, y - 7, x + 8, y + 7)) for s, (x, y) in labels]

    def tap(*point):
        clicks.append(point)
        if point == filters.PILL:
            state.tab = 'ソート'
        elif point in filters.TABS.values():
            state.tab = next(k for k, value in filters.TABS.items() if value == point)
        elif point in sort_positions.values():
            state.sort = next(k for k, value in sort_positions.items() if value == point)
        elif point == clear:
            state.filters.clear()
        elif point in (plan, mode):
            state.filters.add(point)
            if point == mode and lost_popup:
                state.tab = 'list'
        elif point == decide:
            assert state.tab == 'フィルタ'
            state.tab = 'list'
        elif point == filters.DIR_BTN:
            state.direction = 'desc' if state.direction == 'asc' else 'asc'
        else:
            pytest.fail('Unexpected memory action')

    rt = Obj(screen=Obj(shot=lambda: Obj(img=image())), device=Obj(tap=tap), sleep=lambda _: None)
    dev = formation._formation_device(rt)
    dev.ocr = read
    before = filters.read_state(dev)
    if lost_popup:
        with pytest.raises(filters.MemoryFilterError, match='弹窗已经不在'):
            filters.apply_slice(dev, 'logic:hif')
        assert decide not in clicks and filters.DIR_BTN not in clicks
    else:
        filters.apply_slice(dev, 'logic:hif')
        assert state.filters == {plan, mode} and filters.read_state(dev) == dict(sort='入手', dir='desc')
        result = {}
        assert filters.restore(dev, before, report=result)
        assert result['filter_reset'] and not state.filters
        assert filters.read_state(dev) == before == dict(sort='タグ', dir='asc')


@pytest.mark.parametrize('popup', ['clear', 'unknown'])
def test_pinned_support_writer_restores_type_filter_or_stops_before_card(monkeypatch, popup):
    from agent.production.produce import card_search_filter as filters

    monkeypatch.setenv(filters.ENV, 'support')
    monkeypatch.setattr(filters, '_to_frame', lambda observed: observed)
    assert not filters.enabled('idol')
    controls = support_screens.LIST_CONTROLS
    positions = {(filters.TYPE_COLS[i % 2], filters.TYPE_ROWS[i // 2]): kind
                 for i, kind in enumerate(filters.TYPES)}
    state = Obj(page='formation', top=False, checked={'dance'}, selected=False, saved=None)
    clicks, swipes, committed = [], [], []
    slot, tile, ok = (141, 689), (140, 755), (515, 1160)

    def observe():
        f = Obj(page=state.page, has_dialog=False, texts=[])
        if f.page == 'filter':
            f.img = np.zeros((1280, 720, 3), np.uint8)
            f.img[1062:1066, 420:600] = (0, 128, 255)
            f.texts = [_text('ソート・フィルタ', 165, 350), _text('決定', *ok)]
            if popup != 'unknown':
                f.texts.append(_text('キャンセル', 211, 1160))
            if state.top:
                f.texts.append(_text('タイプ', 99, 622))
                for (x, y), kind in positions.items():
                    f.img[y - 9:y + 9, x - 9:x + 9] = (0, 128, 255) if kind in state.checked else (179, 179, 179)
                    f.texts.append(_text(filters.TYPES[kind][0], x + 87, y))
        return Obj(img=f)

    def swipe(*point, duration, hold):
        swipes.append((point, duration, hold))
        if state.page == 'filter':
            assert point == filters.POPUP_SWIPE
            state.top = True

    def click(*point):
        clicks.append(point)
        if state.page == 'formation' and point == slot:
            state.page = 'list'
        elif state.page == 'list' and point == tuple(controls['filter']):
            state.page = 'filter'
        elif state.page == 'filter' and point in positions:
            state.checked.symmetric_difference_update({positions[point]})
        elif state.page == 'filter' and point == ok:
            committed.append(state.checked.copy())
            state.page = 'list'
        elif state.page == 'list' and point == tile:
            assert state.checked == {'vocal'}
            state.selected = True
        elif state.page == 'list' and point == tuple(controls['decide']) and state.selected:
            state.saved = TARGET
            state.page = 'formation'
        elif state.page == 'list' and point == tuple(controls['cancel']):
            state.page = 'formation'
        else:
            pytest.fail(f'Unexpected operation {state.page} {point}')

    def observe_list(frame):
        if frame.page == 'list':
            return dict(controls=controls, cards=[dict(center=tile, support_card_id=TARGET, selected=state.selected)])

    def observe_formation(frame):
        if frame.page == 'formation':
            return dict(view=frame.page, slots=[dict(center=slot, support_card_id=state.saved)])

    rt = Obj(screen=Obj(shot=observe), device=Obj(swipe=swipe, tap=click), sleep=lambda _: None)
    dev = formation._formation_device(rt)
    plan = dict(support=dict(own=[dict(support_card_id=TARGET, attr='Vo')]))
    options = dict(view='formation', read_list=observe_list, read_formation=observe_formation)
    if popup == 'unknown':
        with pytest.raises(writer.FormationWriteError, match='筛选'):
            writer.fix_support(dev, plan, **options)
        assert clicks == [slot, tuple(controls['filter'])] and not swipes
    else:
        changes = writer.fix_support(dev, plan, **options)
        assert [change['to'] for change in changes] == [TARGET]
        assert committed == [{'vocal'}, {'dance'}] and state.page == 'formation'
        assert clicks[-1] == tuple(controls['cancel'])
        assert swipes[0] == (filters.POPUP_SWIPE, filters.SWIPE_DURATION, filters.SWIPE_HOLD)


@pytest.mark.parametrize('outcome', ['selected', 'same_person_other_card', 'duplicate_avatar'])
def test_avatar_filter_never_substitutes_for_idol_card_identity(monkeypatch, outcome):
    from agent.production.produce import idol_select as select
    from agent.production.produce import card_search_filter as filters

    monkeypatch.setenv(filters.ENV, 'idol')
    assert not filters.enabled('support') and select.has_image(SKIN)
    face = filters.avatar_template('jsna')
    assert face is not None
    h, w = face.shape
    portrait = (310 + w // 2, 238 + h // 2)
    taps, lookups = [], []
    state = Obj(page='idle')

    def observe():
        pixels = np.zeros((1280, 720, 3), np.uint8)
        labels = [_text('特訓段階', 500, 740)]
        if state.page == 'menu':
            labels.append(_text('ALL', 430, 646))
            pixels[238:238 + h, 310:310 + w] = face[:, :, None]
            if outcome == 'duplicate_avatar':
                pixels[238:238 + h, 450:450 + w] = face[:, :, None]
        if state.page == 'selected':
            pixels[725:755, 230:310] = (0, 128, 255)
            title = '[ガラクタロード]' if outcome == 'selected' else '[Campus mode!!]'
            labels += [_text(title, 462, 90), _text('十王星南', 514, 150)]
        return Obj(img=pixels, texts=labels, has_dialog=False)

    def click(*point):
        taps.append(point)
        if point == filters.IDOL_ENTRY:
            state.page = 'menu' if state.page == 'idle' else 'idle'
        elif point == portrait:
            state.page = 'selected'
        else:
            pytest.fail('A different portrait was tapped')

    monkeypatch.setattr(opening.nav, 'find', lambda _, key:
                        True if key in ('Produce.TextStepIndicator1', 'Produce.ButtonPIdolOverview') else None)
    monkeypatch.setattr(select, 'load_learned', lambda: None)
    monkeypatch.setattr(select, 'locate', lambda skin, **kw: lookups.append(skin))
    rt = Obj(device=Obj(tap=click), screen=Obj(shot=observe), sleep=lambda _: None, drive=lambda *a: True)
    with _setup():
        if outcome == 'selected':
            opening.select_idol(rt, SKIN)
            assert not lookups
        else:
            with pytest.raises(ResumeBlocked):
                opening.select_idol(rt, SKIN)
            assert lookups == [SKIN]
    assert taps == [filters.IDOL_ENTRY, filters.IDOL_ENTRY if outcome == 'duplicate_avatar' else portrait]
