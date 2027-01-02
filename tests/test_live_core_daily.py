"""Feed decoded Produce frames through the real page loop without borrowing a controller."""

from copy import deepcopy
from types import SimpleNamespace as Obj
from contextlib import contextmanager

import numpy as np
import pytest
from test_live_core_routes import Device

from agent.route import cultivation_run as route
from agent.production.devices.active import bound

OLD = 'p_card-01-act-3_049'
NEW = 'p_card-01-act-2_033'
THIRD = 'p_card-03-act-3_054'
SKIN = 'i_card-skin-hski-3-018'


class Daily:
    """A deterministic source of pages, policy decisions, clock and SDK receipts."""

    def __init__(self, tmp_path, mode, report=None):
        from agent.production import contracts as service_contracts
        from agent.production.vision import classify as service_vision_classify
        from agent.production.produce import hif as service_produce_hif
        from agent.production.runtime import loop
        from agent.production.runtime import interrupts as service_runtime_interrupts

        self.now = 1.
        self.mode = mode
        self.inputs = Device()
        if report:
            self.inputs.report.update(deepcopy(report))
        self.image = np.full((1280, 720, 3), 150, np.uint8)
        self.inputs.screenshot = lambda: self.image
        self.log, self.decisions = [], []
        self.contracts = service_contracts
        self.hif = service_produce_hif
        self.recognised = service_vision_classify.PageHit
        self.rt = loop.Runtime(
            self.inputs, lambda _: self.hit, interrupts=(service_runtime_interrupts.rest_confirm,),
            clock=self.clock, sleep=self.sleep)
        self.rt.device = self.inputs
        self.trace = route._Trace(tmp_path, mode, self.log.append, None)
        self.trace.native_position = tmp_path / 'native-exam.json'
        self.trace.produce_run_id = 'offline'
        _, self.core = route._new_runtime(self.rt, self.trace, mode=mode,
            difficulty='pro' if mode == 'nia' else 'master' if mode == 'hajime' else None, skin=SKIN,
            main_attr='Vi', play_exam=pytest.fail, fallback=None, log=self.log.append,
            retry=False, reward_policy='recommended')
        self.s = self.rt.session
        self.s.state.produce = dict(self.s.state.produce or {}, step=1, stamina=12, max_stamina=32,
                                    produce_point=210, deck=[dict(card_id=OLD, upgrade=0)])
        self.s.shoot = self.inputs.screenshot
        self.s.extract = lambda scene, _: (deepcopy(self.fields[scene]), 0.)
        self.s.classify = lambda: (self.after, 'produce')
        self.fields, self.actions = {}, {}

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def decide(self, page, state, **kwargs):
        self.decisions.append(page)
        action = self.actions[page]
        if callable(action):
            action = action(state)
        return self.contracts.Decision(action, 'offline', 'rule', 1.)

    def show(self, page, fields, *, after='ACQUIRE'):
        self.fields['EVENT_CHOICE' if page == 'INITIAL_CHOICE' else page] = fields
        self.hit = self.recognised(page, 'offline', fields=deepcopy(fields))
        self.after = after

    def step(self):
        with bound(self.rt):
            return self.rt._step().kind

    def observe(self, page, fields, *, after='ACQUIRE'):
        self.show(page, fields, after=after)
        return self.step()

    def recorded(self, page):
        return [e for e in self.log if e['event'] == 'hiro_cultivation_events' and e['page'] == page]


@pytest.fixture
def run(tmp_path, monkeypatch):
    @contextmanager
    def simulate(mode='qualify', report=None):
        from agent.production.vision import ocr
        from agent.production.vision import scene as service_vision_scene
        from agent.production.produce import ops
        from agent.production.runtime import frame

        with monkeypatch.context() as patch:
            patch.setenv('GKH_DECK_REVIEW', '0')
            daily = Daily(tmp_path, mode, report)
            patch.setattr(daily.core.deciders, 'decide', daily.decide)
            patch.setattr(daily.hif, 'time', Obj(monotonic=daily.clock))
            patch.setattr(ops, 'CALIB_DIR', None)
            patch.setattr(ocr, 'screen_texts', lambda *_a, **_kw: [])
            patch.setattr(service_vision_scene, 'classify_current', lambda: Obj(scene=daily.after))
            patch.setattr(frame, 'screen_texts', lambda *_: [])
            yield daily, patch
    return simulate


def _menu(day, kind='rest'):
    return dict(exam='選抜試験1', days_left=7-day, complete=True, stamina=12, max_stamina=32, p_points=210,
                params=dict(vo=95, da=120, vi=240), options=[dict(kind=kind, center=(150, 900))])


def _rest(day, patch, *, lingering=False):
    from agent.production.vision import action_buttons
    from agent.production.produce import action_select as action

    patch.setattr(action_buttons, 'available_actions', lambda _: [])
    day.actions['ACTION_SELECT'] = day.contracts.Action.produce_next('rest')
    clicks = day.inputs.taps
    def find(name):
        if name == 'InProduce.Rest' and not clicks:
            return Obj(center=(150, 900))
        if name == 'InProduce.RestConfirmBtn' and len(clicks) in ((1, 2) if lingering else (1,)):
            return Obj(center=(510, 1150))
    patch.setattr(action, 'tpl', lambda name: Obj(find=lambda _: find(name), exists=lambda _: find(name) is not None))


def test_day_one_gift_selected_on_first_press_advances_as_one_menu_choice(run):
    # 12/29 first day: the gift remains selected at (360, 995) after one press.
    # 12/20 same offer: three controller receipts before the first reward.
    from agent.production.vision import action_buttons
    from agent.production.produce import action_select

    with run() as (day, patch):
        buttons = action_buttons
        gift = buttons.ActionButton('gift', None, None, buttons.Box(320, 955, 400, 1035), 'InProduce.ButtonIconGift')
        patch.setattr(buttons, 'available_actions', lambda _: [gift])
        patch.setattr(action_select, 'tpl',
                      lambda _: Obj(exists=lambda _: len(day.inputs.taps) < 3))
        day.s.classify = lambda: ('SELECT_DRINK' if len(day.inputs.taps) >= 3 else 'ACTION_SELECT', 'produce')
        day.actions['ACTION_SELECT'] = day.contracts.Action.produce_next('gift')
        fields = dict(_menu(1), step=1, options=[dict(option=option, center=center) for option, center in (
            ('shop', (197, 1008)), ('gift', (359, 1009)), ('special_guidance', (522, 1009)))])
        assert day.observe('ACTION_SELECT', fields, after='SELECT_DRINK') == 'done'
        assert day.inputs.taps == [(360, 995)] * 3
        execution = day.recorded('ACTION_SELECT')[-1]['execution']
        assert execution['ok'] and execution['page_after'] == 'SELECT_DRINK'
        assert day.inputs.route_receipts.pending['job_id'] == 3
        assert day.observe('ACTION_SELECT', fields) == 'stay'
        assert day.decisions == ['ACTION_SELECT'] and len(day.inputs.taps) == 3


def test_day_menu_rest_recovers_after_confirmation_without_resending(run):
    with run() as (day, patch):
        _rest(day, patch)
        assert day.observe('ACTION_SELECT', _menu(1), after='TRANSITION') == 'done'
        assert day.inputs.taps == [(150, 900), (510, 1150)]
        assert day.recorded('ACTION_SELECT')[-1]['execution']['ok']
        report = day.inputs.writes[-1]
        assert report['route_pending']['job_id'] == 2
    with run(report=report) as (day, patch):
        _rest(day, patch)
        assert day.observe('ACTION_SELECT', _menu(1)) == 'stay'
        assert not day.inputs.taps and not day.decisions
        assert day.observe('ACTION_SELECT', _menu(2), after='TRANSITION') == 'done'
        assert day.inputs.taps == [(150, 900), (510, 1150)]


def _offers(day, patch, *, selected=1, ids=(OLD, NEW, THIRD)):
    from agent.production.vision import ocr
    from agent.production.vision import extract as service_vision_extract
    from agent.production.vision import card_select as select

    cands = [dict(slot=i, card_id=cid, upgrade=0, name='sample') for i, cid in enumerate(ids)]
    visible = dict(options=cands, recommended=selected)
    rect = ocr.Box
    options = [Obj(rect=rect(135+i*160, 920, 165+i*160, 950), card=Obj(_id=cid, name=cid,
                   upgrade_count=0, effect_display_text='sample')) for i, cid in enumerate(ids)]
    patch.setattr(select, 'select_card_options', lambda _: options)
    patch.setattr(select, 'recommended_index', lambda *_: selected)
    patch.setattr(day.hif, '_acquire_overlay', lambda _: None)
    patch.setattr(service_vision_extract, 'extract', lambda *_: (deepcopy(visible), 0.))
    def acquire(center):
        day.inputs.tap(*center)
        day.inputs.tap(*day.hif.ops.RECEIVE_TAP)
        return True
    patch.setattr(day.hif.ops, 'fast_acquire', acquire)
    day.actions['SELECT_CARD'] = lambda state: day.core.deciders.select_card(state).action
    return visible


def test_gray_offer_does_not_leave_a_claim_receipt_for_selection_only(run):
    from agent.production.produce import card_ops

    with run() as (day, patch):
        offer = _offers(day, patch)
        take = day.hif.ops.fast_acquire

        def preview(center):
            day.inputs.tap(*center)
            return False

        patch.setattr(day.hif.ops, 'fast_acquire', preview)
        patch.setattr(day.core, '_settings_dialog', lambda _: False)
        patch.setattr(card_ops, 'card_select_commit', lambda _: False)
        patch.setattr(day.core, '_confirm_acquire', lambda: 0)
        day.observe('SELECT_CARD', offer, after='SELECT_CARD')
        assert not day.recorded('SELECT_CARD')[-1]['execution']['ok']
        assert not day.inputs.route_receipts.pending
        assert not day.core.deciders.picked_musts and not hasattr(day.core, '_last_pick')
        patch.setattr(day.hif.ops, 'fast_acquire', take)
        day.observe('SELECT_CARD', offer)
        assert day.recorded('SELECT_CARD')[-1]['execution']['ok']
        assert day.inputs.taps == [(310, 935), (310, 935), day.hif.ops.RECEIVE_TAP]


def test_sales_reward_after_restart_is_not_awarded_twice(run):
    with run('nia') as (day, patch):
        topic = _event_fields(['舞台の話', '今週のお仕事'])
        day.actions['NIA_SALES_EVENT'] = day.contracts.Action.event_select(1)
        assert day.observe('NIA_SALES_EVENT', topic) == 'done'
        offer = _offers(day, patch)
        assert day.observe('SELECT_CARD', offer) == 'done'
        assert day.inputs.taps == [(240, 900), (310, 935), day.hif.ops.RECEIVE_TAP]
        assert day.s.state.produce['deck'] == [dict(card_id=OLD, upgrade=0), dict(card_id=NEW, upgrade=0)]
        assert [e.kind for e in day.s.state.ledger].count('CARD_ACQUIRE') == 1
        report = day.inputs.writes[-1]
    with run('nia', report) as (day, patch):
        assert day.observe('SELECT_CARD', _offers(day, patch)) == 'stay'
        assert day.inputs.taps == [] and day.decisions == []


def _cards(*card_ids):
    return [dict(index=i, slot=i, card_id=cid, upgrade=0, row=0, col=i, name=cid,
                 center=[150 + i*140, 910]) for i, cid in enumerate(card_ids)]


def _card_grid(patch):
    from agent.production.produce import card_ops as cards

    patch.setattr(cards, 'scan_dialog_deck', lambda *a, **kw: dict(screens=1, complete=True))
    patch.setattr(cards, 'change2_layout', lambda _: dict(area=cards.CHANGE2_CARD_AREA))
    return cards


def test_change_dialog_keeps_incoming_and_outgoing_identity_in_one_route_step(run):
    from agent.production.vision import deck, ui_templates

    with run('hajime') as (day, patch):
        cards = _card_grid(patch)
        c = day.contracts
        day.s.state.produce['deck'][0]['upgrade'] = 1
        day.actions['SKILL_CARD_CHANGE_1'] = c.Action(c.ActionKind.CHANGE_CARD, dict(stage=1, pick_index=1))
        day.actions['SKILL_CARD_CHANGE_2'] = c.Action(c.ActionKind.CHANGE_CARD,
            dict(stage=2, remove_card_id=OLD, remove_index=0, remove_upgrade=1))
        day.fields['SKILL_CARD_CHANGE_2'] = dict(cards=[dict(_cards(OLD)[0], upgrade=1)])
        first = dict(candidates=_cards(THIRD, NEW), complete=True)

        def choose(ctx, pick, *, x):
            assert pick == 1 and x == 290
            day.inputs.tap(x, 910)
            day.after = 'SKILL_CARD_CHANGE_2'
            return True

        exchange = cards.change_stage2

        def checked_exchange(ctx, index, *, card_id, cancel, remove_index, remove_upgrade):
            assert not cancel and card_id == OLD and remove_index == 0 and remove_upgrade == 1
            return exchange(ctx, index, card_id, cancel, remove_index, remove_upgrade)

        def grid(image, region, *, detail_box=None, **kwargs):
            assert region == cards.CHANGE2_CARD_AREA
            if detail_box is None:
                # The grid alone cannot supply the upgrade. The real operation
                # must carry it from the selected detail to LAST_CHANGED.
                return dict(cards=[dict(_cards(OLD)[0], upgrade=None)])
            assert detail_box == deck.CHANGE2_DETAIL_BOX and day.inputs.taps[-1] == (150, 910)
            return dict(agree=True, selected_card=dict(card_id=OLD, upgrade=1))

        def confirm(image, *args):
            if day.inputs.taps[-1] == (510, 1155):
                day.after = 'ACQUIRE'
                return None
            return 510, 1155

        patch.setattr(cards, 'change_stage1', choose)
        patch.setattr(cards, 'change_stage2', checked_exchange)
        patch.setattr(cards, 'change2_layout', lambda _: dict(area=cards.CHANGE2_CARD_AREA, event=False))
        patch.setattr(cards, '_change_confirmation', confirm)
        patch.setattr(cards, '_change_button', lambda *_: None)
        patch.setattr(deck, 'read_card_dialog', grid)
        patch.setattr(ui_templates, 'tpl', lambda name: Obj(exists=lambda _: day.after == 'SKILL_CARD_CHANGE_2'))
        with route._route_captures(day.trace), route._record_card_changes():
            assert day.observe('SKILL_CARD_CHANGE_1', first) == 'done'
            assert cards.LAST_CHANGED == dict(card_id=OLD, upgrade=1)
        assert day.inputs.taps == [(290, 910), (150, 910), (510, 1155)]
        assert day.s.state.produce['deck'] == [dict(card_id=NEW, upgrade=1)]
        changed, = [e.args for e in day.s.state.ledger if e.kind == 'CARD_CHANGE']
        assert (changed['remove_card_id'], changed['remove_upgrade'], changed['card_id']) == (OLD, 1, NEW)


@pytest.mark.parametrize('left_page', [True, False])
def test_late_exchange_confirmation_never_certifies_a_deck_or_reuses_the_offer(run, left_page):
    from agent.production.loop import events

    with run('hajime') as (day, _), route._record_card_changes():
        c = day.contracts
        offer = c.Action(c.ActionKind.CHANGE_CARD, dict(stage=1, pick_index=0))
        before = day.s.state.produce['deck'].copy()
        events.events_from_step('SKILL_CARD_CHANGE_1', offer.to_dict(), True, dict(candidates=_cards(NEW)), {}, seq=1)
        obs = day.s.observe(scene='SKILL_CARD_CHANGE_2', img=day.image, fields=False, save_frame=False)
        late = c.Action(c.ActionKind.CHANGE_CARD, dict(stage=2, confirm_late=True))
        outcome = c.ExecutionResult(late, ok=left_page, page_before=obs.page.name)
        step = day.s.record(obs, execution=outcome)
        assert step.execution.ok is left_page
        assert [event.kind for event in step.events] == ['UNMODELED_CHANGE']
        assert 'produce.deck' in day.s.state.pending_review and day.s.state.produce['deck'] == before
        next_action = c.Action(c.ActionKind.CHANGE_CARD, dict(stage=2, remove_card_id=OLD))
        following, = events.events_from_step(obs.page.name, next_action.to_dict(), True, {}, {}, seq=2)
        assert following.args.get('card_id') is None
        assert not day.inputs.taps


def _enable_card_grid(day, patch):
    """Keep Hiro's actual grid, selected-card and page-close checks."""
    from agent.production.vision import deck as grid
    from agent.production.produce import shop

    cards = _card_grid(patch)
    operation = cards._card_op
    patch.setattr(grid, 'dialog_scroll', lambda *_: {'scrollable': False})
    patch.setattr(shop, 'cancel_visible', lambda _: False)

    def edit(kind, card_id, **kwargs):
        start = len(day.inputs.taps)
        visible = day.fields[day.hit.name]['cards']
        def read(image, region):
            current = day.inputs.taps[start:]
            if len(current) == 2:
                return dict(cards=[])
            selected = next((c for c in visible if current and tuple(c['center']) == current[0]), None)
            return dict(cards=visible, selected_card=selected)
        with patch.context() as stage:
            stage.setattr(grid, 'read_card_dialog', read)
            return operation(kind, card_id, **kwargs, ocr=lambda _: [], clock=day.clock,
                             sleep=day.sleep, calib=False)
    patch.setattr(cards, '_card_op', edit)


def _enable_guidance(day, patch):
    """Use the native menu and confirmation operations with scripted OCR rectangles."""
    from agent.production.produce import special_guidance as sg

    customise, leave = sg.customize, sg.leave
    view = 'grid'
    end = (650, 1080)
    item = (sg.MENU_COLS[2], sg.MENU_BLOCK_Y)

    def row(text, x, y):
        return text, 1., (x-30, y-10, x+30, y+10)

    def rows(image):
        if view in ('grid', 'card'):
            return [row('カスタマイズ可能スキルカード', 330, 580), row('終了', *end)]
        if view in ('menu', 'item'):
            return [row('カスタマイズメニュー', 360, 180), row(NEW, 320, 360),
                    row('一覧に戻る', *sg.BACK_TAP), row('会心', *item), row('あと2回', item[0], 800)]
        if view == 'confirm':
            return [row('カスタマイズ実行確認', 360, 720), row('実行する', *sg.EXEC_CONFIRM_TAP)]
        if view == 'toast':
            return [row('カスタマイズしました', *sg.TOAST_TAP)]
        return []

    def shoot():
        image = day.image.copy()
        if view in ('card', 'item'):
            x, y, width, height = sg.CUSTOMIZE_BTN_ROI if view == 'card' else sg.EXEC_BTN_ROI
            image[y:y+height, x:x+width] = (0, 120, 255)
        return image

    def click(x, y):
        nonlocal view
        new_view = {('grid', (150, 910)): 'card', ('card', sg.CUSTOMIZE_TAP): 'menu',
                    ('menu', item): 'item', ('item', sg.EXEC_TAP): 'confirm',
                    ('confirm', sg.EXEC_CONFIRM_TAP): 'toast', ('toast', sg.TOAST_TAP): 'menu',
                    ('menu', sg.BACK_TAP): 'grid', ('grid', end): 'done'}
        view = new_view[view, (x, y)]
        day.inputs.tap(x, y)
        if view == 'grid':
            day.fields[sg.PAGE]['cards'][0]['available'] = False

    io = dict(shoot=shoot, click=click, clock=day.clock, sleep=day.sleep, ocr=rows, calib=False)
    patch.setattr(sg, 'customize', lambda *a, **kw: customise(*a, **kw, **io))
    patch.setattr(sg, 'leave', lambda: leave(**io))
    return sg, end


def test_card_removal_enhancement_then_customization_runs_as_nonbattle_pages(run):
    with run('qualify') as (day, patch):
        c = day.contracts
        day.s.state.produce['deck'].append(dict(card_id=NEW, upgrade=0))
        _enable_card_grid(day, patch)
        sg, end = _enable_guidance(day, patch)
        page = 'SPECIAL_GUIDANCE'
        details = dict(card_index=0, card_id=NEW, item_index=2, customize_id='custom-1', levels=2)
        day.actions['SKILL_CARD_REMOVAL'] = c.Action(c.ActionKind.REMOVE_CARD, dict(card_id=OLD, upgrade=0, index=0))
        day.actions['SKILL_CARD_ENHANCE'] = c.Action(c.ActionKind.ENHANCE_CARD, dict(card_id=NEW, upgrade=0, index=0))
        day.actions[page] = lambda state: (c.Action(c.ActionKind.CUSTOMIZE_CARD, details)
            if state.page_fields['cards'][0]['available'] else c.Action(c.ActionKind.CUSTOMIZE_END))

        with route._record_card_changes():
            assert day.observe('SKILL_CARD_REMOVAL', dict(cards=_cards(OLD, NEW), cancelable=False)) == 'done'
            assert day.s.state.produce['deck'] == [dict(card_id=NEW, upgrade=0)]
            assert day.observe('SKILL_CARD_ENHANCE', dict(cards=_cards(NEW), cancelable=False),
                               after='ACTION_SELECT') == 'done'
            assert day.s.state.produce['deck'] == [dict(card_id=NEW, upgrade=1)]
            fields = dict(view='select', cards=[dict(_cards(NEW)[0], upgrade=1, available=True)], cards_left=1)
            assert day.observe(page, fields) == 'done'
        card, = day.s.state.produce['deck']
        assert card['card_id'] == NEW and card['upgrade'] == 1 and card['customize'] == {'custom-1': 2}
        assert [e.kind for e in day.s.state.ledger if e.origin == 'action'] == [
            'CARD_DELETE', 'CARD_UPGRADE', 'CARD_CUSTOMIZE']
        assert day.inputs.taps[-12:] == [(150, 910), sg.CUSTOMIZE_TAP,
            *([(sg.MENU_COLS[2], sg.MENU_BLOCK_Y), sg.EXEC_TAP, sg.EXEC_CONFIRM_TAP, sg.TOAST_TAP] * 2),
            sg.BACK_TAP, end]


def _event_fields(labels):
    return dict(complete=True, choices=[dict(index=i, text=text, center=[240, 780+i*120], effect='体力+3')
                                       for i, text in enumerate(labels)])


@pytest.mark.parametrize('page', ['STUDY', 'ACTION_SELECT'])
def test_verified_menu_no_effect_returns_to_loop_without_losing_receipts(run, page):
    from agent.production.vision import classify as service_vision_classify
    from agent.production.vision import action_buttons
    from agent.production.produce import action_select

    with run() as (day, patch):
        if page == 'STUDY':
            fields = _event_fields(['朝の授業', '好きな一曲'])
            patch.setattr(service_vision_classify, 'option_regions',
                          lambda _: [Obj(center=(240, 780)), Obj(center=(240, 900))])
            day.actions[page] = day.contracts.Action.event_select(1)
            successor, presses = 'ACQUIRE', 2
        else:
            buttons = action_buttons
            gift = buttons.ActionButton('gift', None, None, buttons.Box(320, 955, 400, 1035), 'InProduce.ButtonIconGift')
            fields = dict(_menu(1), step=1, options=[dict(option='gift', center=(360, 995))])
            patch.setattr(buttons, 'available_actions', lambda _: [gift])
            patch.setattr(action_select, 'tpl', lambda _: Obj(exists=lambda _: day.after == page))
            day.actions[page] = day.contracts.Action.produce_next('gift')
            successor, presses = 'SELECT_DRINK', 3

        day.s.classify = lambda: (day.after if len(day.inputs.taps) >= presses * 4 else page, 'produce')
        assert day.observe(page, fields, after=page) == 'done'
        failed = day.recorded(page)[0]['execution']
        assert not failed['ok'] and failed['retries'] == 2 and failed['page_after'] == page
        assert len(day.inputs.taps) == presses * 3
        assert any((row.get('route_pending') or {}).get('job_id') == presses * 3 for row in day.inputs.writes)
        assert not day.inputs.route_receipts.pending
        assert day.observe(page, fields, after=successor) == 'done'
        assert day.recorded(page)[1]['execution']['ok']
        assert day.inputs.route_receipts.pending['job_id'] == presses * 4
        assert day.observe(page, fields, after=successor) == 'stay'
        assert day.decisions == [page, page] and len(day.inputs.taps) == presses * 4


def test_field_only_schedule_button_does_not_certify_a_transition_by_sleeping(run):
    from agent.production.vision import action_buttons

    with run('nia') as (day, patch):
        patch.setattr(action_buttons, 'available_actions', lambda _: [])
        day.actions['ACTION_SELECT'] = day.contracts.Action.produce_next('sales')
        assert day.observe('ACTION_SELECT', _menu(1, 'sales'), after='ACTION_SELECT') == 'done'
        result = day.recorded('ACTION_SELECT')[0]['execution']
        assert not result['ok'] and result['page_after'] == 'ACTION_SELECT'
        assert not day.inputs.route_receipts.pending and day.inputs.taps == [(150, 900)] * 3


def test_unchanged_event_uses_ordinary_repeat_limit_instead_of_waiting_for_idle_stop(run):
    from agent.production.vision import classify
    from agent.production.loop.repeat_guard import RepeatedNoEffect

    with run() as (day, patch):
        patch.setattr(classify, 'option_regions', lambda _: [Obj(center=(240, 780))])
        day.actions['STUDY'] = day.contracts.Action.event_select(0)
        day.show('STUDY', _event_fields(['朝の授業']), after='STUDY')
        assert day.step() == 'done'
        assert day.step() == 'done'
        with pytest.raises(RepeatedNoEffect, match='STUDY'):
            day.step()
        assert day.decisions == ['STUDY'] * 3 and day.inputs.taps == [(240, 780)] * 18
        assert not day.inputs.route_receipts.pending


@pytest.mark.parametrize('page', ['STUDY', 'OUTING'])
def test_selected_event_relocates_same_option_if_first_double_press_did_not_leave(run, page):
    from agent.production.vision import classify as service_vision_classify

    with run() as (day, patch):
        def buttons(_):
            y = 912 if day.inputs.taps else 900
            return [Obj(center=(240, 780)), Obj(center=(240, y))]

        patch.setattr(service_vision_classify, 'option_regions', buttons)
        patch.setattr(day.hif, 'tpl', lambda _: Obj(exists=lambda _: False))
        day.actions[page] = day.contracts.Action.event_select(1)
        day.s.classify = lambda: (page if len(day.inputs.taps) < 4 else 'ACQUIRE', 'produce')
        assert day.observe(page, _event_fields(['朝の授業', '好きな一曲'])) == 'done'
        assert day.inputs.taps == [(240, 900)] * 2 + [(240, 912)] * 2
        assert day.decisions == [page] and day.inputs.route_receipts.pending['job_id'] == 4
        result = day.recorded(page)[0]['execution']
        assert result['ok'] and result['retries'] == 1


def test_initial_choice_waits_for_selection_in_one_decision_and_one_receipt(run):
    from agent.production.vision import classify as service_vision_classify

    options = _event_fields(['授業のあと', '好きな一曲'])
    with run() as (day, patch):
        patch.setattr(service_vision_classify, 'option_regions',
                      lambda _: [Obj(center=(240, 780)), Obj(center=(240, 900))])
        patch.setattr(day.core, '_preview_event_effects', lambda _: 0)
        patch.setattr(day.hif.ops, 'ocr_boxes', lambda _: [(row['text'],) for row in options['choices']])
        selected = iter([780, 780, 900])
        patch.setattr(day.core, '_selected_y', lambda _: next(selected))
        day.actions['EVENT_CHOICE'] = day.contracts.Action.event_select(1)
        day.s.classify = lambda: ('EVENT_CHOICE' if len(day.inputs.taps) < 2 else 'ACQUIRE', 'produce')
        assert day.observe('INITIAL_CHOICE', options) == 'done'
        assert day.decisions == ['EVENT_CHOICE'] and day.inputs.taps == [(240, 900)] * 2
        assert day.inputs.route_receipts.pending['job_id'] == 2
        assert day.recorded('EVENT_CHOICE')[-1]['execution']['ok']
        report = day.inputs.writes[-1]
    with run(report=report) as (day, _):
        assert day.observe('INITIAL_CHOICE', options) == 'stay'
        assert not day.inputs.taps and not day.decisions


@pytest.mark.parametrize('page', ['STUDY', 'OUTING', 'INITIAL_CHOICE'])
def test_event_enters_handler_rechecks_options_and_returns_before_next_choice(run, page):
    from agent.production.vision import action_buttons

    scene = 'EVENT_CHOICE' if page == 'INITIAL_CHOICE' else page
    options = _event_fields(['授業のあと', '好きな一曲'])
    alternate = _event_fields(['美味しい紅茶', '今日のお仕事'])
    def setup(day, patch):
        from agent.production.vision import classify

        patch.setattr(classify, 'option_regions',
                      lambda _: [Obj(center=(240, 780)), Obj(center=(240, 900))])
        patch.setattr(day.hif, 'tpl', lambda _: Obj(exists=lambda _: False))
        day.actions[scene] = day.contracts.Action.event_select(1)
    with run() as (day, patch):
        setup(day, patch)
        before = []
        if page != 'INITIAL_CHOICE':
            kind = 'class' if page == 'STUDY' else 'outing'
            patch.setattr(action_buttons, 'available_actions', lambda _: [])
            day.actions['ACTION_SELECT'] = day.contracts.Action.produce_next(kind)
            assert day.observe('ACTION_SELECT', _menu(1, kind), after=page) == 'done'
            before = day.inputs.taps.copy()
            assert before and day.inputs.route_receipts.pending['page'] == 'ACTION_SELECT'
            assert day.observe('ACTION_SELECT', _menu(1, kind)) == 'stay'
            assert day.inputs.taps == before
        assert day.observe(page, options) == 'done'
        assert day.recorded(scene)[-1]['execution']['ok']
        assert day.inputs.taps == before + [(240, 900)] * 2  # select, confirm
        report = day.inputs.writes[-1]
    with run(report=report) as (day, patch):
        setup(day, patch)
        assert day.observe(page, options) == 'stay'
        assert not day.inputs.taps and not day.decisions
        assert day.observe(page, alternate) == 'done'
        assert day.inputs.taps == [(240, 900)] * 2


@pytest.mark.parametrize('page', ['NIA_SALES_PLACE', 'NIA_SALES_EVENT'])
def test_nia_unchanged_menu_returns_to_current_handler_after_its_own_wait(run, page):
    from agent.production.produce import nia as service_produce_nia

    with run('nia') as (day, _):
        day.actions[page] = day.contracts.Action.event_select(0)
        if page == 'NIA_SALES_PLACE':
            fields = dict(places=[dict(index=0, kind='cafe', center=[360, 640])],
                          expanded=True, selected=0, start=[348, 911])
            first, second = (348, 911), (358, 921)
            shifted = dict(fields, start=second)
        else:
            fields = _event_fields(['朝の授業', '好きな一曲'])
            first, second = (240, 780), (240, 804)
            shifted = deepcopy(fields)
            shifted['choices'][0]['center'] = second
        assert day.observe(page, fields) == 'done'
        assert day.step() == 'stay' and day.inputs.taps == [first]
        day.sleep(service_produce_nia.ACT_WAIT_S)
        assert day.observe(page, shifted) == 'done'
        assert day.inputs.taps == [first, second]
        assert day.inputs.route_receipts.pending['job_id'] == 2
        report = day.inputs.writes[-1]
    with run('nia', report) as (resumed, _):
        resumed.sleep(10)
        assert resumed.observe(page, shifted) == 'stay'
        assert not resumed.inputs.taps and not resumed.decisions


def test_nia_sales_place_expansion_start_and_two_distinct_topics_from_one_day(run):
    from agent.production.vision import action_buttons
    from agent.production.produce import nia as service_produce_nia

    places = [dict(index=i, kind=k, center=[360, 650+100*i]) for i, k in enumerate(['shop', 'cafe'])]
    collapsed = dict(expanded=False, places=places)
    chosen = dict(expanded=True, places=places, selected=1, start=[300, 980])
    event = _event_fields(['音楽イベント', 'アイドル合同'])
    with run('nia') as (day, patch):
        patch.setattr(action_buttons, 'available_actions', lambda _: [])
        day.actions['ACTION_SELECT'] = day.contracts.Action.produce_next('sales')
        assert day.observe('ACTION_SELECT', _menu(1, 'sales'), after='NIA_SALES_PLACE') == 'done'
        before = day.inputs.taps.copy()
        day.actions['NIA_SALES_PLACE'] = day.contracts.Action.event_select(1)
        assert day.observe('NIA_SALES_PLACE', collapsed) == 'done'
        assert day.inputs.taps == before + [(360, 750)] and not day.inputs.route_receipts.pending
        day.sleep(service_produce_nia.ACT_WAIT_S)
        assert day.observe('NIA_SALES_PLACE', chosen) == 'done'
        assert day.inputs.taps == before + [(360, 750), (300, 980)]
        report = day.inputs.writes[-1]
    with run('nia', report) as (day, _):
        assert day.observe('NIA_SALES_PLACE', chosen) == 'stay'
        assert not day.inputs.taps
        day.actions['NIA_SALES_EVENT'] = day.contracts.Action.event_select(0)
        # NIA pages are admitted by the normal observation reducer. Keep the
        # frame transition before any decision on the newly visible choices.
        assert day.observe('NIA_SALES_EVENT', event) == 'stay'
        assert not day.inputs.taps and day.step() == 'done'
        assert day.inputs.taps == [(240, 780)]
        report = day.inputs.writes[-1]
    with run('nia', report) as (day, _):
        day.actions['NIA_SALES_EVENT'] = day.contracts.Action.event_select(1)
        assert day.observe('NIA_SALES_EVENT', event) == 'stay'
        assert not day.inputs.taps
        assert day.observe('NIA_SALES_EVENT', _event_fields(['雪景色の撮影', '配信企画'])) == 'done'
        assert day.inputs.taps == [(240, 900)]


def test_rest_finishes_visible_confirmation_but_reentry_cancels_without_replaying_rest(run):
    from agent.production.vision import pages as service_vision_pages
    from agent.production.vision import action_buttons

    with run() as (day, patch):
        _rest(day, patch, lingering=True)
        assert day.observe('ACTION_SELECT', _menu(1), after='TRANSITION') == 'done'
        assert day.inputs.taps == [(150, 900), (510, 1150), (510, 1150)]
        report = day.inputs.writes[-1]
        assert report['route_pending']['job_id'] == 3
    with run(report=report) as (day, patch):
        pages = service_vision_pages
        patch.setattr(pages, 'dialog_header', lambda _: (90, 110))
        patch.setattr(pages, 'read_dialog', lambda _: dict(kind='other', title='休み確認'))
        day.show('DIALOG', {})
        day.rt.tick()
        assert day.inputs.taps == [(236, 1161)] and not day.decisions
        assert day.inputs.route_receipts.pending['cancel']['job_id'] == 1
        patch.setattr(pages, 'dialog_header', lambda _: None)
        patch.setattr(action_buttons, 'available_actions', lambda _: [])
        day.actions['ACTION_SELECT'] = day.contracts.Action.produce_next('shop')
        assert day.observe('ACTION_SELECT', _menu(1, 'consult')) == 'done'
        assert day.inputs.taps == [(236, 1161)] + [(150, 900)] * 3
        assert day.inputs.route_receipts.pending['option'] == 'shop'


def test_still_visible_rest_prompt_uses_last_decision_and_current_button(run):
    from agent.production.vision import ocr as service_vision_ocr
    from agent.production.vision import pages as service_vision_pages
    from agent.production.runtime import frame

    with run() as (day, patch):
        _rest(day, patch)
        assert day.observe('ACTION_SELECT', _menu(1), after='TRANSITION') == 'done'
        pages = service_vision_pages
        ocr = service_vision_ocr
        patch.setattr(pages, 'dialog_header', lambda _: (90, 110))
        patch.setattr(pages, 'read_dialog', lambda _: dict(kind='other', title='休み確認'))
        patch.setattr(frame, 'screen_texts',
                      lambda _: [ocr.Text('休む', ocr.Box(500, 1090, 540, 1130))])
        day.rt.tick()
        day.rt.tick()
        assert day.inputs.taps == [(150, 900), (510, 1150), (520, 1110)]
        day.sleep(1.5)
        day.rt.tick()
        assert day.inputs.taps[2:] == [(520, 1110)] * 2
        assert day.decisions == ['ACTION_SELECT']


def test_fresh_reward_continues_after_a_recovered_identical_offer(run):
    with run('nia') as (day, patch):
        assert day.observe('SELECT_CARD', _offers(day, patch)) == 'done'
        report = day.inputs.writes[-1]
    with run('nia', report) as (day, patch):
        assert day.observe('SELECT_CARD', _offers(day, patch)) == 'stay'
        distinct = _offers(day, patch, selected=2, ids=(OLD, NEW, 'p_card-03-act-2_067'))
        assert day.observe('SELECT_CARD', distinct) == 'done'
        assert day.inputs.taps == [(470, 935), day.hif.ops.RECEIVE_TAP]
        assert day.s.state.produce['deck'][-1]['card_id'] == 'p_card-03-act-2_067'


@pytest.mark.parametrize('page', ['SELECT_CARD', 'SKILL_CARD_CHANGE_1', 'SKILL_CARD_CHANGE_2',
                                  'SKILL_CARD_REMOVAL', 'SKILL_CARD_ENHANCE', 'SPECIAL_GUIDANCE',
                                  'PDRINK_MAX', 'PDRINK_MAX_CONFIRM'])
def test_open_exam_or_unresolved_exam_receipt_owns_all_similar_panels(run, page):
    from agent.live_decision import cultivation_maa_exam
    from agent.production.runtime import loop

    with run('qualify') as (day, patch):
        day.trace.open_exam = 'qualify-2'
        with pytest.raises(loop.ResumeBlocked, match='尚未交回'):
            day.observe(page, {})
        day.trace.open_exam = None
        day.trace.native_position.write_text('{"label":"qualify-2","pending":{"job":31}}', encoding='utf8')
        patch.setattr(cultivation_maa_exam, 'pending_exam_panel', lambda *_: None)
        with pytest.raises(loop.ResumeBlocked, match='pending_receipt_unresolved'):
            day.observe(page, {})
        assert not day.inputs.taps and not day.decisions and not day.s.state.ledger


def test_real_overflow_handler_unchecks_existing_before_taking_new_and_records_once(run):
    from agent.production.produce import drink_swap

    with run('qualify') as (day, patch):
        c = day.contracts
        swap = drink_swap
        resolve = swap.resolve_overflow
        original_tap = day.inputs.tap
        track = {461: False, 790: True, 931: True}
        complete = []
        def frame():
            image = np.full((1280, 720, 3), 248, np.uint8)
            if not complete:
                for y, selected in track.items():
                    image[y-13:y+14, 616:643] = (0, 120, 255) if selected else (200, 200, 200)
            return image

        def tap(x, y):
            original_tap(x, y)
            if y == 1155:
                assert [v for v in track.values()] == [True, True, False]
                complete.append(True)
            else:
                track[y] = not track[y]

        def rows(_):
            return [] if complete else [('手持ちのドリンク', 1., (80, 613, 310, 643)),
                                        ('残す', 1., (330, 1140, 390, 1170))]

        def use_pixels(discard, **options):
            return resolve(discard, **options, ocr=rows, clock=day.clock, sleep=day.sleep, calib=False)

        patch.setattr(day.hif, '_confirm_on_top', lambda _: False)
        patch.setattr(swap, 'resolve_overflow', use_pixels)
        patch.setattr(day.inputs, 'screenshot', frame)
        patch.setattr(day.inputs, 'tap', tap)
        day.s.shoot = frame
        held = [dict(index=i, drink_id=key, center=[100, y]) for i, (key, y) in enumerate([
            ('pdrink_00-2-010', 790), ('pdrink_00-2-008', 931)])]
        incoming = dict(index=0, drink_id='pdrink_01-2-005', center=[100, 461])
        day.actions['PDRINK_MAX'] = c.Action(c.ActionKind.DISCARD_DRINK, dict(
            discard=[1], receive_indexes=[0], receive=True))
        with route._reward_drink_button():
            assert day.observe('PDRINK_MAX', dict(held=held, incoming=incoming, complete=True)) == 'done'
        assert complete == [True] and [p[1] for p in day.inputs.taps] == [931, 461, 1155]
        event, = [e for e in day.s.state.ledger if e.kind == 'DRINK_DISCARD']
        assert event.args['index'] == 1
        assert day.recorded('PDRINK_MAX')[0]['execution']['ok']


@pytest.mark.parametrize('mode', ['qualify', 'main', 'hajime', 'nia'])
@pytest.mark.parametrize('ids', [(OLD, NEW, THIRD), (OLD, None, THIRD), (NEW,)])
def test_recent_reward_subset_dismisses_animation_without_another_decision(run, mode, ids):
    with run(mode) as (day, patch):
        offer = _offers(day, patch)
        assert day.observe('SELECT_CARD', offer) == 'done'
        receipt = day.inputs.route_receipts.pending
        original = day.inputs.taps.copy()
        assert day.observe('SELECT_CARD', _offers(day, patch, selected=0, ids=ids)) == 'done'
        assert day.inputs.taps == original + [day.core.RESIDUAL_TAP]
        assert day.inputs.route_receipts.pending is receipt and receipt['job_id'] == 2
        assert day.decisions == ['SELECT_CARD']
        assert [e.kind for e in day.s.state.ledger].count('CARD_ACQUIRE') == 1
        distinct = _offers(day, patch, ids=(OLD, 'p_card-03-act-2_067', THIRD))
        assert day.observe('SELECT_CARD', distinct) == 'done'
        assert day.inputs.taps[-2:] == original
        assert [e.kind for e in day.s.state.ledger].count('CARD_ACQUIRE') == 2


@pytest.mark.parametrize('expired', [True, False])
def test_unknown_or_expired_pending_offer_is_not_a_new_choice_or_animation(run, expired):
    with run('nia') as (day, patch):
        assert day.observe('SELECT_CARD', _offers(day, patch)) == 'done'
        if expired:
            day.sleep(day.core.RESIDUAL_PICK_S)
        ids = (OLD, NEW, THIRD) if expired else (None, None, None)
        assert day.observe('SELECT_CARD', _offers(day, patch, ids=ids)) == 'stay'
        assert day.inputs.taps == [(310, 935), day.hif.ops.RECEIVE_TAP]
        assert day.decisions == ['SELECT_CARD']


def test_reward_reader_can_resolve_a_new_offer_after_a_partial_classifier_hit(run):
    with run('qualify') as (day, patch):
        assert day.observe('SELECT_CARD', _offers(day, patch)) == 'done'
        partial = _offers(day, patch, ids=(OLD, None, THIRD))
        next_card = 'p_card-03-act-2_067'
        _offers(day, patch, ids=(OLD, next_card, THIRD))
        assert day.observe('SELECT_CARD', partial) == 'done'
        assert day.inputs.taps == [(310, 935), day.hif.ops.RECEIVE_TAP] * 2
        assert day.s.state.produce['deck'][-1]['card_id'] == next_card
        assert day.inputs.route_receipts.pending['job_id'] == 4


@pytest.mark.parametrize('slow', [False, True])
def test_submitted_new_claim_can_advance_its_own_animation_without_an_extra_award(run, slow):
    from agent.production.produce import card_ops

    with run('qualify') as (day, patch):
        assert day.observe('SELECT_CARD', _offers(day, patch)) == 'done'
        next_offer = _offers(day, patch, ids=(OLD, 'p_card-03-act-2_067', THIRD))
        fast = day.hif.ops.fast_acquire

        def pending(point):
            if slow:
                return False
            fast(point)
            return None

        patch.setattr(day.hif.ops, 'fast_acquire', pending)
        patch.setattr(day.core, '_settings_dialog', lambda _: False)
        patch.setattr(card_ops, 'card_select_commit', lambda rect: fast(rect.center))
        patch.setattr(day.core, '_confirm_acquire', lambda: 1)
        assert day.observe('SELECT_CARD', next_offer, after='SELECT_CARD') == 'done'
        receipt = day.inputs.route_receipts.pending
        assert receipt['job_id'] == 4 and not day.recorded('SELECT_CARD')[-1]['execution']['ok']
        assert day.core._last_pick[0] == (OLD, 'p_card-03-act-2_067', THIRD)
        assert day.observe('SELECT_CARD', _offers(day, patch, ids=(OLD, None, THIRD))) == 'done'
        assert day.inputs.route_receipts.pending is receipt
        assert day.inputs.taps == [(310, 935), day.hif.ops.RECEIVE_TAP] * 2 + [day.core.RESIDUAL_TAP]
        assert day.decisions == ['SELECT_CARD'] * 2
        assert [e.kind for e in day.s.state.ledger].count('CARD_ACQUIRE') == 1


def test_confirmed_reward_animation_is_advanced_without_another_choice(run):
    with run('nia') as (day, patch):
        assert day.observe('SELECT_CARD', _offers(day, patch)) == 'done'
        report = day.inputs.writes[-1]
    with run('nia', report) as (day, patch):
        offer = _offers(day, patch)
        patch.setattr(day.hif, '_acquire_overlay', lambda _: dict(name='obtained'))
        assert day.observe('SELECT_CARD', offer) == 'done'
        assert day.inputs.taps == [day.core.RESIDUAL_TAP]
        assert not day.decisions and not day.s.state.ledger


def test_drink_full_abandonment_and_confirmation_are_distinct_actions(run):
    from agent.production.produce import drink_swap

    with run('qualify') as (day, patch):
        c = day.contracts
        swap = drink_swap
        patch.setattr(swap, 'skip_incoming', lambda: day.inputs.tap(360, 1160) or True)
        patch.setattr(day.hif, '_confirm_on_top', lambda _: day.hit.name == 'PDRINK_MAX_CONFIRM')
        patch.setattr(day.hif, '_tap_reward_skip_confirm', lambda _: day.inputs.tap(518, 1152) or True)
        day.actions['PDRINK_MAX'] = c.Action(c.ActionKind.DISCARD_DRINK, dict(discard=[], receive=False))
        # The campaign's own skip survives until the real prompt is observed.
        day.actions['PDRINK_MAX_CONFIRM'] = c.Action(c.ActionKind.DIALOG, dict(kind='reward_skip', confirm=False))
        assert day.observe('PDRINK_MAX', dict(held=[dict(drink_id='pdrink_00-2-010')])) == 'done'
        assert day.inputs.taps == [(360, 1160)]
        assert day.observe('PDRINK_MAX_CONFIRM', {}, after='ACTION_SELECT') == 'done'
        assert day.inputs.taps == [(360, 1160), (518, 1152)]
        assert day.recorded('PDRINK_MAX_CONFIRM')[-1]['execution']['action']['args']['confirm'] is True
        assert not any(e.kind == 'DRINK_DISCARD' for e in day.s.state.ledger)


def test_unknown_reward_confirmation_survives_reentry_without_another_tap(run):
    from agent.production.devices import base as service_devices_base
    from agent.live_decision.live_core.device import DispatchReceipt

    with run('nia') as (day, patch):
        initial = _offers(day, patch)
        tap = day.inputs.tap
        def interrupted(x, y):
            from agent.production.devices import base

            tap(x, y)
            if (x, y) == day.hif.ops.RECEIVE_TAP:
                day.inputs.last_dispatch = DispatchReceipt('unknown', 2, 'post_click', (x, y), 11)
                raise base.DeviceError('missing game effect')
        patch.setattr(day.inputs, 'tap', interrupted)
        with pytest.raises(service_devices_base.DeviceError, match='missing game effect'):
            day.observe('SELECT_CARD', initial)
        assert day.s.state.produce['deck'] == [dict(card_id=OLD, upgrade=0)]
        assert day.inputs.taps == [(310, 935), day.hif.ops.RECEIVE_TAP]
        report = day.inputs.writes[-1]
        assert report['route_pending']['sdk_success'] is None
    with run('nia', report) as (day, patch):
        assert day.observe('SELECT_CARD', _offers(day, patch)) == 'stay'
        assert not day.inputs.taps and not day.decisions


def test_unowned_reward_skip_prompt_cannot_discard_a_drink(run):
    with run('qualify') as (day, patch):
        c = day.contracts
        patch.setattr(day.hif, '_confirm_on_top', lambda _: not day.inputs.taps)
        patch.setattr(day.hif, '_tap_reward_skip_confirm', pytest.fail)
        day.actions['PDRINK_MAX_CONFIRM'] = c.Action(c.ActionKind.DIALOG, dict(kind='reward_skip', confirm=False))
        assert day.observe('PDRINK_MAX_CONFIRM', {}) == 'done'
        assert day.inputs.taps == [day.hif.REWARD_SKIP_CANCEL]
        assert not any(e.kind == 'DRINK_DISCARD' for e in day.s.state.ledger)


def test_reading_the_missing_reward_slot_on_resume_is_not_a_new_offer(run):
    with run('nia') as (day, patch):
        offer = _offers(day, patch, selected=0, ids=(OLD, None, THIRD))
        assert day.observe('SELECT_CARD', offer) == 'done'
        report = day.inputs.writes[-1]
    with run('nia', report) as (day, patch):
        assert day.observe('SELECT_CARD', _offers(day, patch, selected=0)) == 'stay'
        assert not day.inputs.taps and not day.decisions
