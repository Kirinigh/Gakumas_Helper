"""Scripted Maa receipts and fresh OCR observations. Never connects to the game."""

import json
from types import SimpleNamespace as Obj

import pytest
from test_memory_result import word, quote, catalog, display, generated

from agent.production.runtime import guard, finish
from agent.production.loop.errors import ResumeBlocked
from agent.route.cultivation_dispatch import RouteReceipts
from agent.production.brain.memory_targets import parse_plan
from agent.production.runtime.memory_settlement import MemorySettlement


def paid(**overrides):
    return {'mode': 'all', 'inherited': '軌道修正+', 'keep': 'best', 'tickets': 2, 'attempts': 2, **overrides}


class Replay:
    name = 'scripted'

    def __init__(self, monkeypatch, options=None, prior=None, mode='main'):
        self.calls, self.writes, self.messages = [], [], []
        self.options, self.last_dispatch, self.fail = options or paid(), None, None
        self.frame = self.refresh = None
        self.now = 0.
        self.report = json.loads(json.dumps(prior)) if prior else {}
        self.route_receipts = RouteReceipts(self, self.report, self.persist)
        book = catalog()
        plan = parse_plan(self.options, book, hif=mode == 'main')
        self.memory_settlement = MemorySettlement(self.route_receipts, plan, book, 'ガラクタロード篠澤広', self.messages.append)
        monkeypatch.setattr(guard, 'word_at', lambda *_: None)
        self.rt = Obj(screen=self, raw_device=self, device=guard.GuardedDevice(self, self),
                      session=Obj(trace=Obj(mode=mode)), clock=self.clock, sleep=self.sleep)
        self.settle = finish._Settlement(self.rt, False)
        monkeypatch.setattr(finish.nav, 'at_home', lambda frame: False)

    @property
    def state(self):
        return self.report['memory_settlement']

    def persist(self):
        self.writes.append(json.loads(json.dumps(self.report)))

    def clock(self):
        return self.now

    def sleep(self, delay):
        self.now += delay

    def shot(self):
        if self.refresh:
            self.frame, self.refresh = self.refresh, None
        self.frame.t = self.now
        return self.frame

    def tap(self, x, y):
        # Emulate the actual Maa receipt and check the reservation predates it.
        row = self.writes[-1]['memory_settlement']['actions'][-1]
        assert row['dispatch'] == 'pending' and row['job_id'] is None
        self.calls.append((x, y))
        self.last_dispatch = Obj(receipt_id=len(self.calls), operation='post_click', point=(x, y),
                                 status=self.fail or 'succeeded')
        if self.fail:
            raise ResumeBlocked('simulated dispatch interruption')

    def see(self, frame):
        self.frame = frame
        self.frame.t = self.now
        return self.memory_settlement.handle(self.rt, frame)

    def reroll(self, name='アドリブ', *, index=1, left=1, owned=3, price=1):
        self.see(quote(price, owned))
        candidate = generated(name, index=index, left=left)
        self.see(candidate)
        self.see(candidate)


def after():
    return display(word('プロデュース完了', 359, 99))


def test_active_scope_does_not_change_cleanup_qualifier_or_photos(monkeypatch):
    run = Replay(monkeypatch, mode='qualify')
    assert run.settle.target is None
    run.rt.session.trace.mode = 'main'
    assert finish._Settlement(run.rt, True).target is None
    assert finish._Settlement(run.rt, False).target is run.memory_settlement
    assert not run.see(display(word('メモリーにするフォト', 360, 186), word('次へ', 360, 1158)))
    assert not run.see(display(word('メモリーとして保存しますか', 360, 530), word('決定', 480, 1144)))
    assert not run.see(display(word('獲得アイテム', 360, 180), word('メモリー再生成チケット', 310, 659)))
    assert not run.calls


@pytest.mark.parametrize('options, name, left', [
    (paid(), '軌道修正+', 2),
    (paid(attempts='0'), 'アドリブ', 2),
    (paid(tickets=0), 'アドリブ', 2),
    (paid(), 'アドリブ', 0),
    (paid(mode='any', hif='アドリブ'), 'アドリブ', 2),
])
def test_no_ticket_dialog_for_hit_or_zero_budget(monkeypatch, options, name, left):
    run = Replay(monkeypatch, options)
    assert run.see(generated(name, left=left))
    assert run.state['attempts'] == [] and run.calls == [(359, 1159)]
    assert run.state['phase'] == 'advancing' and 'retained' not in run.state
    run.see(generated(name, left=left))
    assert len(run.calls) == 1 and not run.see(after())
    assert run.state['retained'] == 0


def test_two_rerolls_keep_original_on_tie_and_record_only_verified_debits(monkeypatch):
    run = Replay(monkeypatch)
    run.see(generated('アドリブ'))
    assert run.calls == [(123, 1160)] and run.state['phase'] == 'quoting'
    run.reroll('やる気は満点')
    assert run.state['attempts'][0]['effective'] and run.state['attempts'][0]['charged'] is None
    run.reroll('軌道修正', index=2, left=0, owned=2)
    assert run.state['attempts'][0]['charged'] == 1
    assert run.state['attempts'][1]['charged'] is None
    assert run.state['wanted'] == 0 and run.state['phase'] == 'switching'
    run.see(generated('やる気は満点', index=1, left=0))
    run.see(generated('アドリブ', index=0, left=0))
    assert [row['action'] for row in run.state['actions']] == ['open', 'ticket', 'open', 'ticket', 'switch', 'switch', 'next']
    assert [row['job_id'] for row in run.state['actions']] == list(range(1, 8))
    assert not run.see(after()) and run.state['retained'] == 0


def test_second_result_wins_without_further_ticket_and_stale_taps(monkeypatch):
    run = Replay(monkeypatch)
    run.see(generated('アドリブ'))
    run.see(quote())
    run.see(quote())
    run.see(generated('アドリブ'))
    assert run.calls == [(123, 1160), (504, 890)]
    winner = generated(index=1, left=1)
    winner.texts.append(word('メモリー再生成チケット所持数:2枚', 326, 970))
    run.see(winner)
    winner.texts.pop()
    run.see(winner)
    assert run.state['attempts'][0]['charged'] == 1
    assert [r['hits'] for r in run.state['results']] == [0, 1]
    assert run.calls[-1] == (359, 1159)
    run.see(after())
    assert run.state['retained'] == 1


@pytest.mark.parametrize('reason', ['price', 'gems', 'missing', 'stock'])
def test_over_budget_or_paid_options_can_only_cancel(monkeypatch, reason):
    run = Replay(monkeypatch, paid(tickets=1))
    run.see(generated('アドリブ'))
    dialog = quote(2 if reason == 'price' else 1, 0 if reason == 'stock' else 2)
    if reason == 'gems':
        dialog.texts.append(word('ジュエル', 291, 760))
    if reason == 'missing':
        dialog.texts.pop(2)
    run.see(dialog)
    assert run.calls == [(123, 1160), (210, 891)]
    assert run.state['phase'] == 'cancelling' and not run.state['attempts'][0].get('cost')
    run.see(generated('アドリブ'))
    assert run.state['attempts'][0]['effective'] is False
    assert run.calls == [(123, 1160), (210, 891), (359, 1159)]


def test_unread_and_wrong_identity_never_enter_ticket_flow(monkeypatch):
    run = Replay(monkeypatch)
    wrong = generated()
    wrong.texts[1] = word('別人', 175, 535)
    with pytest.raises(ResumeBlocked, match='所属偶像'):
        run.see(wrong)
    weak = generated()
    weak.img[713:856, 47:190] = 200
    with pytest.raises(ResumeBlocked, match='没有读全'):
        run.see(weak)
    assert not run.calls and run.state['results'][0]['matches'] == [None]


@pytest.mark.parametrize('title', ['軌道修正++', 'アドリブ+++'])
def test_temporary_title_blocks_debits_even_with_nonzero_budgets(monkeypatch, title):
    run = Replay(monkeypatch, paid(grade='minimum'))
    with pytest.raises(ResumeBlocked, match='没有读全'):
        run.see(generated(title))
    assert not run.calls and not run.state['attempts'] and run.state['results'][0]['satisfied'] is None


@pytest.mark.parametrize('field,old', [('stage', ['アドリブ＋＋']), ('inherited', '軌道修正+++')])
def test_legacy_temporary_result_cannot_drive_selection_after_resume(monkeypatch, field, old):
    run = Replay(monkeypatch)
    run.see(generated('アドリブ'))
    previous = run.writes[-1]
    previous['memory_settlement']['results'][0]['memory'][field] = old
    with pytest.raises(ResumeBlocked, match='临时强化'):
        Replay(monkeypatch, prior=previous)


def test_stale_cost_and_unknown_modal_stop_without_generic_input(monkeypatch):
    run = Replay(monkeypatch)
    run.see(generated('アドリブ'))
    run.refresh = quote(2)
    with pytest.raises(ResumeBlocked, match='变化'):
        run.see(quote())
    assert run.calls == [(123, 1160)]
    lost = Replay(monkeypatch)
    lost.see(generated('アドリブ'))
    for _ in range(3):
        lost.see(display(word('OK', 481, 811)))
    lost.now += 20
    with pytest.raises(ResumeBlocked, match='确认框'):
        lost.see(display(word('はい', 481, 811)))
    assert lost.calls == [(123, 1160)]


@pytest.mark.parametrize('status', ['unknown', 'not_sent'])
def test_ambiguous_dispatch_is_not_replayed_even_after_restart(monkeypatch, status):
    run = Replay(monkeypatch)
    run.see(generated('アドリブ'))
    run.fail = status
    with pytest.raises(ResumeBlocked, match='interruption'):
        run.see(quote())
    resumed = Replay(monkeypatch, prior=run.writes[-1])
    assert resumed.state['phase'] == 'rerolling'
    assert resumed.state['actions'][-1]['dispatch'] == status
    resumed.see(quote())
    resumed.see(generated('アドリブ'))
    with pytest.raises(ResumeBlocked, match='派发回执'):
        resumed.see(generated(index=1, left=1))
    assert not resumed.calls


def test_successful_submission_recovers_from_new_candidate_without_recharging(monkeypatch):
    run = Replay(monkeypatch, paid(tickets=1))
    run.see(generated('アドリブ'))
    run.see(quote())
    resumed = Replay(monkeypatch, run.options, run.writes[-1])
    resumed.see(quote())
    new = generated('アドリブ', index=1, left=1)
    resumed.see(new)
    resumed.see(new)
    assert resumed.calls == [(240, 1054)]
    assert len(resumed.state['attempts']) == 1
    with pytest.raises(ResumeBlocked, match='同局'):
        Replay(monkeypatch, paid(tickets=2), run.writes[-1])
    with pytest.raises(ResumeBlocked, match='不一致'):
        resumed.see(generated('やる気は満点', index=0, left=1))
    assert resumed.calls == [(240, 1054)]


def test_outstanding_opener_and_unowned_dialog_do_not_authorize_payment(monkeypatch):
    run = Replay(monkeypatch)
    run.see(generated('アドリブ'))
    resumed = Replay(monkeypatch, prior=run.writes[-1])
    with pytest.raises(ResumeBlocked, match='再生成请求'):
        resumed.see(quote())
    other = Replay(monkeypatch)
    with pytest.raises(ResumeBlocked, match='没有本局申请记录'):
        other.see(quote())
    assert not resumed.calls and not other.calls


def test_manual_keep_does_not_auto_select_on_timeout(monkeypatch):
    run = Replay(monkeypatch, paid(attempts=1, keep='manual'))
    run.see(generated('アドリブ'))
    run.reroll('軌道修正+')
    assert run.state['phase'] == 'manual'
    run.now += 999
    assert run.see(generated('アドリブ', index=0, left=1))
    assert run.calls == [(123, 1160), (504, 890)]
    assert not run.see(after())
    assert run.state['manual'] and run.state['retained'] is None


def test_lost_receipt_write_stops_before_dispatch(monkeypatch):
    run = Replay(monkeypatch)

    def reject():
        if run.state['actions']:
            raise OSError('disk')
    run.route_receipts.persist = reject
    with pytest.raises(ResumeBlocked, match='无法保存'):
        run.see(generated('アドリブ'))
    assert run.calls == []


def test_new_result_may_require_one_visible_forward_arrow(monkeypatch):
    run = Replay(monkeypatch)
    run.see(generated('アドリブ'))
    run.see(quote())
    run.see(generated('アドリブ', index=0, left=1))
    assert run.calls[-1] == (480, 1054)
    assert run.state['phase'] == 'revealing'
    run.see(generated('アドリブ', index=0, left=1))
    assert len(run.calls) == 3 and run.state['attempts'][0]['effective'] is None
    run.see(generated(index=1, left=1))
    run.see(generated(index=1, left=1))
    assert not run.see(after()) and run.state['retained'] == 1
    assert [a['action'] for a in run.state['actions']] == ['open', 'ticket', 'switch', 'next']


def test_changed_count_or_conflicting_stock_stops_a_second_charge(monkeypatch):
    for wrong in ('count', 'balance', 'overlap'):
        run = Replay(monkeypatch)
        run.see(generated('アドリブ'))
        run.see(quote())
        page = generated(index=1, left=0 if wrong == 'count' else 1)
        if wrong != 'count':
            page.texts.append(word('メモリー再生成チケット所持数:3枚', 337, 961 if wrong == 'overlap' else 970))
        with pytest.raises(ResumeBlocked, match='次数|余额'):
            run.see(page)
        assert len(run.calls) == 2
        if wrong != 'count':
            resumed = Replay(monkeypatch, prior=run.writes[-1])
            with pytest.raises(ResumeBlocked, match='余额'):
                resumed.see(generated('アドリブ', index=1, left=1))
            assert not resumed.calls


def test_loading_or_partial_page_does_not_leak_into_generic_next(monkeypatch):
    run = Replay(monkeypatch)
    frame = generated('アドリブ')
    frame.texts.append(word('CONNECTING...', 544, 101))
    assert run.settle(frame) is None and not run.calls
    first = generated('アドリブ')
    first.texts.pop(2)
    assert run.settle(first) is None
    assert run.settle(display(word('次へ', 360, 1159))) is None
    assert not run.calls
    missing = generated('アドリブ')
    missing.texts = [r for r in missing.texts if 'あと' not in r.text]
    with pytest.raises(ResumeBlocked, match='剩余次数'):
        run.see(missing)
    assert not run.calls


def test_ticket_and_attempt_caps_are_independent(monkeypatch):
    run = Replay(monkeypatch, paid(attempts=2, tickets=2))
    run.see(generated('アドリブ'))
    run.reroll('アドリブ', price=2)
    assert run.state['phase'] == 'switching'
    assert [a['action'] for a in run.state['actions']] == ['open', 'ticket', 'switch']
    assert run.state['attempts'][0]['charged'] is None


@pytest.mark.parametrize('phase', ['quoting', 'rerolling', 'manual', 'advancing'])
def test_runtime_does_not_press_a_generic_retry_or_popup_during_selection(monkeypatch, phase):
    from agent.production.runtime import interrupts

    run = Replay(monkeypatch)
    generic = []
    original = run.rt.interrupts = (lambda frame, rt: generic.append(frame),)
    message = display(word('通信エラー', 348, 433), word('リトライ', 351, 808))
    message.has_dialog = True
    message.dialog = dict(title='通信エラー', danger=False)

    def drive(step, timeout, label):
        normal = display(word('フォト', 350, 260))
        assert interrupts.check(normal, run.rt, run.rt.interrupts) is None
        assert generic == [normal]
        run.state['phase'] = phase
        assert interrupts.check(quote(), run.rt, run.rt.interrupts) is None
        assert generic == [normal]
        interrupts.check(message, run.rt, run.rt.interrupts)

    run.rt.drive = drive
    with pytest.raises(ResumeBlocked, match='通信错误'):
        finish.finish_produce_end(run.rt)
    assert run.rt.interrupts is original and not run.calls


def test_initial_and_regeneration_tap_are_independently_one_shot(monkeypatch):
    run = Replay(monkeypatch)
    for name in ('メモリー生成完了', 'メモリー再生成完了'):
        flash = display(word(name, 355, 250), word('TAP', 360, 1101))
        run.see(flash)
        run.see(flash)
        if name == 'メモリー生成完了':
            run.see(generated('アドリブ'))
            run.see(quote())
    assert [a['action'] for a in run.state['actions']] == ['generated', 'open', 'ticket', 'completion']
    run.see(generated(index=1, left=1))
    run.see(generated(index=1, left=1))
    assert not run.see(after()) and run.state['retained'] == 1


def test_new_result_number_cannot_replenish_the_in_game_allowance(monkeypatch):
    run = Replay(monkeypatch)
    run.see(generated('アドリブ'))
    run.see(quote())
    run.see(generated('アドリブ', index=1, left=1))
    with pytest.raises(ResumeBlocked, match='剩余次数'):
        run.see(generated('アドリブ', index=1, left=2))
    assert len(run.calls) == 2


def test_incomplete_read_cannot_erase_previously_verified_fields(monkeypatch):
    run = Replay(monkeypatch, paid(hif='アドリブ'))
    page = generated('アドリブ')
    page.texts.pop()
    run.swipe = lambda *args, **kwargs: None
    with pytest.raises(ResumeBlocked, match='没有读全'):
        run.see(page)
    resumed = Replay(monkeypatch, run.options, run.writes[-1])
    with pytest.raises(ResumeBlocked, match='部分内容发生变化'):
        resumed.see(generated('軌道修正+'))
    assert not run.calls and not resumed.calls


def test_spent_time_at_frozen_next_is_not_permission_to_repeat(monkeypatch):
    run = Replay(monkeypatch)
    run.see(generated())
    with pytest.raises(ResumeBlocked, match='不重复点击'):
        for _ in range(44):
            run.sleep(.30)
            run.see(generated())
    assert run.calls == [(359, 1159)]
    assert 'retained' not in run.state


def test_second_quote_must_agree_with_verified_balance_after_first_reroll(monkeypatch):
    run = Replay(monkeypatch)
    run.see(generated('アドリブ'))
    run.see(quote(1, 3))
    frame = generated('やる気は満点', index=1, left=1)
    frame.texts.append(word('メモリー再生成チケット所持数:2枚', 337, 970))
    run.see(frame)
    assert run.state['attempts'][0]['balance_after'] == 2
    run.see(generated('やる気は満点', index=1, left=1))
    with pytest.raises(ResumeBlocked, match='余额'):
        run.see(quote(1, 3))
    assert run.state['phase'] == 'review'
    assert [r['action'] for r in run.state['actions']] == ['open', 'ticket', 'open']
