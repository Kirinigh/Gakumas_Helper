"""Drive a Maa cultivation segment and hand recognised battles to its local policy."""

import json
import time
import logging
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import partial
from contextlib import ExitStack, nullcontext, contextmanager
from dataclasses import replace

from agent.production import contracts
from agent.production.loop import date_change as date
from agent.production.runtime import nav, loop, finish
from agent.production.loop.errors import ResumeBlocked
from agent.production.devices.base import DeviceError, DeviceUnavailable
from agent.live_decision.hiro_maa_device import hiro_maa_route

from .chinai77 import shelf_scope, current_campaign
from .hiro_exam import recover_cultivation_title
from .hiro_exam_deck import grid_upgrade_is_ambiguous


def _capture_sink(log):
    import cv2
    from utils.local_data import LocalDataError, get_runtime_store, get_runtime_config

    mode = get_runtime_config().mode
    if mode == 'off':
        return None
    store = get_runtime_store()
    session = None
    disabled = False

    def save(kind, seq, image):
        nonlocal session, disabled
        if disabled or image is None or (kind == 'screenshot' and mode != 'screenshot'):
            return None
        try:
            ok, data = cv2.imencode('.jpg', image)
            if ok:
                if session is None:
                    session = store.start_session('hiro-maa-cultivation')
                return str(store.write_image('failure' if kind == 'failure_scene' else 'normal',
                    session, data.tobytes(), capture_kind=kind, suffix='.jpg', metadata={'sequence': seq}))
        except (LocalDataError, OSError, ValueError, cv2.error) as error:
            disabled = True
            log(dict(event='hiro_capture_unavailable', reason=str(error)))
        return None

    save.screenshots_enabled = mode == 'screenshot'
    return save


def nia_fallback(context, authorize):
    """Use the local Maa handlers for NIA pages uncovered by the router."""
    def advance(rt, frame, hit):
        if hit.name != 'unknown':
            return False
        for page, node in (('ProduceMirrorFlag', 'ProduceMirrorFlag'), ('ProduceGuideFlag', 'ProduceGuideExit')):
            recognized = context.run_recognition(page, frame.img)
            if not recognized or not recognized.hit:
                continue
            target = recognized if node == page else context.run_recognition(node, frame.img)
            if not target or not target.hit:
                return False
            if rt.screen.frame is not frame:
                return False
            if authorize() is False:
                raise DeviceUnavailable('Maa NIA input authorization changed')
            box = target.best_result.box
            action = None
            try:
                action = context.run_action(node, box=box)
            except (OSError, RuntimeError) as error:
                # An SDK action may have reached the game. Do not retry it as a handler fault.
                raise DeviceError('Maa NIA fallback outcome is unknown') from error
            finally:
                job = getattr(action, 'action_id', None)
                success = getattr(action, 'success', None) is True and type(job) is int and job > 0
                rt.raw_device.log(dict(event='hiro_maa_input', operation='run_action', node=node, box=list(box),
                                       frame=rt.raw_device.sequence, action_id=job,
                                       sdk_success=True if success else None))
            if not success:
                raise DeviceError('Maa NIA fallback outcome is unknown')
            return True
        return False

    return advance


def maa_next_nodes(context, name):
    """Maa expands each configured next target into a node descriptor."""
    targets = (context.get_node_data(name) or {}).get('next', ())
    return tuple(target['name'] if isinstance(target, dict) else target for target in targets)


def selected_reward_policy(context):
    settings = (context.get_node_data('ProduceHiroRewardSettings') or {}).get('attach') or {}
    policy = settings.get('policy', 'hiro')
    if policy not in ('hiro', 'recommended'):
        raise ValueError('unknown cultivation reward policy')
    return policy


def selected_hajime_final_rank(context, mode):
    if mode != 'hajime':
        return None
    settings = (context.get_node_data('ProduceHajimeFinalRankSettings') or {}).get('attach') or {}
    rank = settings.get('rank')
    if rank is not None and (type(rank) is not int or rank != 1):
        raise ValueError('cultivation_hajime_final_rank_invalid')
    return rank


def _hiro_title_loading(date, nia, rt=None):
    return date.title_loading(rt, connecting=nia._connecting)


@contextmanager
def _hiro_diagnostics(log):
    """Keep the existing Maa diagnostic event for local production handlers."""
    logger = logging.getLogger('agent.production')

    class Handler(logging.Handler):
        def emit(self, record):
            log(dict(event='hiro_runtime_diagnostic', source=record.name,
                     level=record.levelname, message=record.getMessage()))

    handler = Handler()
    propagate = logger.propagate
    logger.addHandler(handler)
    logger.propagate = False
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.propagate = propagate


@contextmanager
def _hiro_captures(trace):
    """Maa owns the capture policy and resets calibration state between segments."""
    from agent.production.produce import ops, card_ops
    from agent.live_decision.live_core.timing import schedule_scope

    with ops.capture_scope(trace), card_ops.segment_scope(), schedule_scope():
        yield


def _mark_deck_pending(state):
    # Pending decks are reviewed on a subsequent action page.
    if 'produce.deck' not in state.pending_review:
        state.pending_review.append('produce.deck')
    state.field_status['produce.deck'] = 'pending'


def _exact_deck_review(event):
    if event.kind != 'DECK_REVIEW' or event.confirmed is not True or event.args.get('guessed'):
        return None
    deck, size = event.args.get('deck'), event.args.get('deck_size')
    if not isinstance(deck, list) or not deck or type(size) is not int or len(deck) != size:
        return None
    if any(not isinstance(card, dict) or not isinstance(card.get('card_id'), str) or not card['card_id']
           or type(card.get('upgrade')) is not int or card['upgrade'] < 0 for card in deck):
        return None
    return json.dumps(deck, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


@contextmanager
def _hiro_card_changes():
    from agent.production.vision import deck
    from agent.production.produce import card_ops
    from agent.production.loop.events import exchange_scope

    # Locate the reward candidates with the same A/M letters used for tapping.
    # Ordinary deck pages retain their existing A/M/T reader.
    with exchange_scope(), deck.readers(change_marks=card_ops.find_card_marks):
        yield


@contextmanager
def _hiro_reward_drink_button():
    """The discard reader owns button detection. Only row counts belong to this visit."""
    from agent.production.produce.drink_swap import LAST_ROWS

    previous = LAST_ROWS.copy()
    LAST_ROWS.clear()
    try:
        yield
    finally:
        LAST_ROWS.clear()
        LAST_ROWS.update(previous)


_raw_card_inputs = None


def _sync_card_search():
    """Grid and SIFT share raw PNGs. Keep the trained index across unchanged segments."""
    import os

    from agent.production.vision import deck, assets, card_db

    global _raw_card_inputs
    try:
        source = assets.source()
        raw = source.game_data('skill_cards')
        extra = source.game_data_extra('skill_cards')
        files = []
        for folder in dict.fromkeys((raw, extra)):
            if folder is None:
                continue
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.name.lower().endswith('.png') and entry.is_file():
                        stat = entry.stat()
                        files.append((entry.path, stat.st_size, stat.st_mtime_ns))
        inputs = source.kaa, raw, extra, sorted(files)
    except OSError:
        # Leave optional gallery errors to the reader that actually needs it.
        inputs = None
    if inputs is None or inputs != _raw_card_inputs:
        deck._grid_art_index.cache_clear()
        card_db._db.cache_clear()
        card_db._MEMO.clear()
        _raw_card_inputs = inputs


def _clear_card_views():
    from agent.production import vision
    from agent.production.vision import deck, card_art, memory_icons

    memory_icons._art_index.cache_clear()
    memory_icons._render_index.cache_clear()
    card_art._index.cache_clear()
    # The rail loads exam layout on import. A segment may never have opened it.
    if hasattr(vision, 'status'):
        vision.status._card_index.cache_clear()
    if hasattr(deck, '_exam_cell_index'):
        deck._exam_cell_index.cache_clear()


@contextmanager
def _hiro_memory_indexes():
    """Bind the local gallery once at the cultivation boundary, never per frame."""
    _sync_card_search()
    _clear_card_views()
    try:
        yield
    finally:
        _clear_card_views()


class _Trace:
    """Keep segment state and events with the current Maa capture policy."""

    def __init__(self, directory, mode, log, save_frame):
        self.dir, self.log, self.save = Path(directory), log, save_frame
        self.mode = mode
        self.writer = self.open_exam = None
        self.produce_session = None
        self.seq = 0
        self._private_reviews = 0
        self.r1_recorded = False
        self.exam_retries = {}

    def next_seq(self):
        self.seq += 1
        return self.seq

    def save_frame(self, seq, image):
        if self.save and not self._private_reviews:
            return self.save('screenshot', seq, image)

    @contextmanager
    def private_review(self):
        """Observe and sequence the Hajime deck as usual without archiving those frames."""
        from agent.production.produce import ops

        with ops.capture_scope(None):
            self._private_reviews += 1
            try:
                yield
            finally:
                self._private_reviews -= 1

    def write(self, step):
        if self.writer is not None:
            self.writer.write(step)
        page = step.observation.page.name
        fields = step.observation.fields or {}
        if self.produce_session is not None:
            self.produce_session.observe(page, fields)
        if (advisor := current_campaign()) is not None:
            advisor.observe(step)
        if (page == 'HIF_FINALS_RANKING' and fields.get('kind') == 'round_result'
                and fields.get('round_result') != 2 and fields.get('finals_round') != 2):
            self.r1_recorded = True
        if step.events or step.decision is not None or step.execution is not None:
            events = []
            for observed in step.events:
                event = observed.to_dict()
                if observed.args.get('memory_effect'):
                    applied = [item for item in (step.state_after or step.state).ledger
                               if item.seq == observed.seq and item.kind == 'CARD_UPGRADE'
                               and item.args.get('source') == 'memory'
                               and item.args.get('card_id') == observed.args.get('card_id')]
                    if len(applied) == 1:
                        event['memory_upgrade_from'] = applied[0].args.get('upgrade')
                events.append(event)
            self.log(dict(event='hiro_cultivation_events', segment=self.mode, page=page, sequence=step.seq,
                          decision=step.decision.to_dict() if step.decision is not None else None,
                          execution=step.execution.to_dict() if step.execution is not None else None,
                          events=events))


def _retry_visible_failure(core, label, mode):
    """Use the visible failure and the current mode's retry rules."""
    from agent.production.vision.ocr import screen_texts
    from agent.production.produce.ops import button_text
    from agent.production.devices.active import device

    image = device.screenshot()
    texts = screen_texts(image)
    if not any('不合格' in ''.join(t.text.split()) and 20 <= t.rect.center.x <= 260
               and 120 <= t.rect.center.y <= 200 for t in texts):
        return False
    button = next((t for t in texts if button_text(t.text, '再挑戦') and t.rect.center.y > 900), None)
    if button is None or (mode == 'nia' and not core.retry_allowed()):
        return False
    kind = (core._click_retry(label, button, texts, require_cost=True) if mode == 'nia'
            else core._click_retry(label, button, texts))
    if kind is None:
        return False
    if mode == 'nia':
        if not core._retry_took_effect(label):
            if core._retry_interrupted:
                core._arm_rerun(label)
            return False
        core._arm_rerun(label)
    else:
        core._retry_used(label)
        core.exam_restarted = True
        core.exam_count -= 1
        type(core).exams_done = core.exam_count
    core.s.note(f'{label} 不合格，使用再挑戦（{kind}）')
    core.rec.log('exam_retry', exam=label, retry_kind=kind)
    return True


def _reject_hif_scenario_selection(frame):
    """Keep scenario selection out of resume using the opening-page template."""
    if nav.find(frame, 'Produce.LogoHif') is None:
        return
    # A resume dialog can cover the selector. Leave it to the resume flow.
    if (nav.find(frame, 'Produce.ButtonResume') is not None
            or any('プロデュース再開' in row.text.replace(' ', '') for row in frame.texts)):
        return
    raise ResumeBlocked('HIF 续跑回到剧本选择页，未显示「プロデュース再開」。')


def _resume_hiro_hif(rt):
    download = object()

    def downloading(frame):
        if loop.download_percent(frame) is None:
            return False
        rt._loading_download_moved(frame)
        return True

    def drive_resume(step, *args, **kwargs):
        def check(frame):
            _reject_hif_scenario_selection(frame)
            if _hif_defeat_exit_button(frame) is not None:
                return 'already'
            if date.pending_title(frame):
                return None
            if downloading(frame):
                # A loading comic may be classified as a produce TRANSITION.
                # It does not prove that the saved cultivation has reopened.
                return download
            return step(frame)

        while (outcome := rt.drive(check, *args, **kwargs)) is download:
            ready, _ = rt.wait_until(lambda f: not downloading(f), date.MAX_RECOVER_S)
            if not ready:
                raise ResumeBlocked('续跑时游戏数据仍在下载')
        return outcome

    return finish.resume_produce(rt, drive=drive_resume)


def _hif_defeat_exit_button(frame):
    if (getattr(frame, 'dialog', None) or {}).get('kind') != 'retry_confirm':
        return None
    # The same button appears after the result page has advanced to
    # "end cultivation or replay". It is distinct from a retry purchase.
    return nav.find(frame, 'InProduce.TextRechallengeEndProduce')


def _decision_state(core, page, state, advisor):
    if getattr(advisor, 'strict', False):
        from .chinai77_menu_review import review_menu

        state = review_menu(core, advisor, page, state)
    if page == 'CONSULT' and (services := state.page_fields.get('services')):
        # A visible 交換済 or an earlier receipt in this visit supersedes availability.
        done = getattr(core, '_consult_done', ())
        unavailable = {name for name, service in services.items() if service.get('used') or name in done}
        if unavailable:
            state.page_fields = {**state.page_fields, 'services': {
                name: {**service, 'available': False} if name in unavailable else service
                for name, service in services.items()
            }}
    return state


def _route_deciders(core, mode, reward_policy, profile, **options):
    from agent.production.brain.deciders import ProduceDeciders

    class Decisions(ProduceDeciders):
        def decide(self, page, state, **kwargs):
            if mode not in ('main', 'qualify'):
                return super().decide(page, state, **kwargs)
            advisor = current_campaign()
            state = _decision_state(core, page, state, advisor)
            decision = super().decide(page, state, **kwargs)
            if page == 'PDRINK_MAX' and advisor is not None and getattr(decision, 'plugin', None):
                # Plugin results still need the ordinary overflow bookkeeping.
                return self.drink_overflow(state, decision=decision)
            return decision

        def select_card(self, state, *, change=False):
            if reward_policy == 'recommended' and not change:
                choices = state.page_fields.get('candidates') or ()
                target = state.page_fields.get('recommended')
                if type(target) is int and 0 <= target < len(choices):
                    return contracts.Decision(contracts.Action.activate_effect(target), '游戏推荐奖励卡',
                                              'recommended', 1.0, decider='select_card')
            return super().select_card(state, change=change)

    return Decisions(profile, None, **options)


def _handle_purchase_overflow(rt, frame, hit):
    if hit.name not in ('PDRINK_MAX', 'PDRINK_MAX_CONFIRM'):
        return False
    outcome = rt.handlers[hit.name](rt, frame, hit)
    if outcome.kind == 'stop':
        raise ResumeBlocked(f'{hit.name}：{outcome.reason}')
    return True


def _hiro_purchase_runner(rt, runner):
    """Consultation and finals purchases share the same confirmation receipts."""
    from agent.production.vision import pages
    from agent.production.produce import shop
    from agent.production.runtime.frame import Frame

    receipts = getattr(getattr(rt, 'raw_device', None), 'route_receipts', None)

    class Purchase(runner):
        _exchange = None
        _cancel_observed = False
        _in_settlement = False

        def tap(self, point):
            tap = super().tap
            args = self.action.args or {}
            index = args.get('index')
            if (receipts is None or index is None or args.get('service') or tuple(point) != shop.CONFIRM_TAP
                    or list(shop.EXCHANGE_TAP) not in self.taps):
                return tap(point)
            if self._in_settlement and self._exchange is not None and self._exchange is receipts.pending:
                # Only this invocation of _buy can reach its retap.
                # It has already reread the item and the still-open dialog.
                before = receipts.device.last_dispatch
                result = tap(point)
                receipts.accept(self._exchange, before, point)
                return result
            fields = rt.session.state.page_fields
            if self.page == shop.PAGE:
                item = shop.shelf_item(fields.get('shelf') or (), index)
            else:
                from agent.production.produce.interval import find_item

                item = find_item(fields, index)
            result = receipts.submit(rt.session, self.page, lambda: tap(point), point=point, item=item)
            self._exchange = receipts.pending
            return result

        def until(self, check, timeout, *, tick=None, min_checks=1):
            def advance(img):
                # shop._buy normally taps the animation here. A full drink
                # rack puts a selectable row under that exact tap instead.
                if pages.dialog_header(img) is not None:
                    frame = Frame(img, rt.clock())
                    if _handle_purchase_overflow(rt, frame, rt.classify(img)):
                        return
                self._in_settlement = True
                try:
                    tick(img)
                finally:
                    self._in_settlement = False

            settling = tick and list(shop.CONFIRM_TAP) in self.taps
            ok, image = super().until(check, timeout, tick=advance if settling else tick, min_checks=min_checks)
            # Watch for late delivery after closing a stuck dialog.
            # The cancel tap alone cannot release the pending exchange.
            if (ok and settling and self._exchange is not None
                    and list(shop.CANCEL_TAP) in self.taps[self.taps.index(list(shop.CONFIRM_TAP)) + 1:]
                    and shop.shelf_shown(image)):
                self._cancel_observed = True
            return ok, image

        def result(self, ok, *args, **kwargs):
            result = super().result(ok, *args, **kwargs)
            if not ok and self._cancel_observed and self._exchange is receipts.pending:
                receipts.clear()
            return result

    return Purchase


def _hiro_interval_execution(rt, execute, *, runner=None):
    """Settle an interrupted interval step against the current transaction."""
    from agent.production.vision import pages
    from agent.production.produce import shop, interval

    kinds = contracts.ActionKind
    logger = logging.getLogger(__name__)

    def wait(predicate, timeout):
        def ready(frame):
            hit = rt.classify(frame.img)
            done = predicate(frame, hit)
            if hit.name == 'ACQUIRE':
                rt.advance(rt, frame, hit)
            return done

        return rt.wait_until(ready, timeout)

    def settle_purchase(result, item):
        acquired = False

        def purchased(frame, hit):
            nonlocal acquired
            if _handle_purchase_overflow(rt, frame, hit):
                return False
            if hit.name == 'ACQUIRE':
                fields = hit.fields or pages.acquire_over(frame.img) or {}
                acquired = acquired or any(item.get(key) and item[key] == fields.get(key)
                                           for key in ('card_id', 'drink_id'))
                return False
            return hit.name == interval.PAGE and shop.shelf_shown(frame.img)

        started = rt.clock()
        ok, frame = wait(purchased, interval.SETTLE_TIMEOUT)
        if not ok or not (acquired or shop.ocr_purchased(frame.img, item['center'])):
            return result
        elapsed = rt.clock() - started
        logger.info('轮间：原交换确认由后续画面核实，第 %s 格（%s）', item['index'], result.error)
        return replace(result, ok=True, error=None, page_after=interval.PAGE,
                       waited_s=result.waited_s + elapsed, seconds=(result.seconds or 0) + elapsed)

    def finish(action, fields, result, *, retry=True):
        end_point = list(shop.END_TAP)
        departure = list(result.taps)
        successor = {'commu', 'HIF_EXAM_BRIEFING', 'HIF_EXAM', 'HIF_FINALS_RANKING', 'HIF_EXAM_RESULT'}
        next_page = None

        def after_exit(frame, hit):
            nonlocal next_page
            if hit.name in successor:
                next_page = hit.name
                return True
            return hit.name == interval.PAGE and shop.shelf_shown(frame.img)

        started = rt.clock()
        previous = getattr(rt, 'interval_exit_wait', None)
        rt.interval_exit_wait = departure
        try:
            ok, _ = wait(after_exit, interval.LEAVE_TIMEOUT)
        finally:
            rt.interval_exit_wait = previous
        elapsed = rt.clock() - started
        result = replace(result, taps=departure, waited_s=result.waited_s + elapsed, seconds=result.seconds + elapsed)
        if next_page:
            return replace(result, ok=True, error=None, page_after=next_page)
        if not ok or not retry:
            return replace(result, ok=False, error=result.error or '尚未核实离开轮间')
        # A clean shop is visible with no previous 「本戦へ」 submission.
        resumed = execute(action, fields)
        if not resumed.ok or end_point not in resumed.taps:
            resumed = finish(action, fields, resumed, retry=False)
        return replace(resumed, taps=[*result.taps, *resumed.taps], waited_s=result.waited_s + resumed.waited_s,
                       seconds=result.seconds + resumed.seconds)

    def execute_current(action, fields):
        if action.kind is kinds.INTERVAL_BUY:
            if action.args.get('service') == 'change' and (advisor := current_campaign()) is not None:
                from agent.route.chinai77_execution import change_interval

                result = change_interval(rt, execute, action, fields, runner=runner)
                if not result.ok:
                    advisor.issue('interval', result.error)
                return result
            if action.args.get('service') == 'customize' and (advisor := current_campaign()) is not None:
                from agent.route.chinai77_execution import customize_interval

                result = customize_interval(rt, action, fields)
                if not result.ok:
                    advisor.interval_custom = False
                    advisor.issue('interval', result.error)
                return result
            result = execute(action, fields, runner=runner) if runner is not None else execute(action, fields)
        else:
            result = execute(action, fields)
        if action.kind is kinds.INTERVAL_END and (not result.ok or list(shop.END_TAP) not in result.taps):
            return finish(action, fields, result)
        if result.ok:
            return result
        if action.kind is kinds.INTERVAL_BUY and list(shop.CONFIRM_TAP) in result.taps:
            receipts = getattr(getattr(rt, 'raw_device', None), 'route_receipts', None)
            if receipts is not None and receipts.pending is None and list(shop.CANCEL_TAP) in result.taps:
                return result
            index = action.args.get('index')
            if index is not None and (item := interval.find_item(fields, int(index))) is not None:
                return settle_purchase(result, item)
        return result

    return execute_current


def _hiro_interval_loop(core, loop, *, rt=None):
    def with_decision_target(*args, hp_target, **kwargs):
        advisor = current_campaign()
        if advisor is not None:
            advisor.interval_end = False

        def target(max_hp):
            if advisor is not None and advisor.interval_end:
                # The menu has already budgeted healing explicitly. Do not
                # spend the remaining P again in the normal shop cleanup.
                return 0
            if (getattr(core.deciders, 'interval_target_hp', None) is not None
                    or getattr(core.profile, 'interval_hp_target', None)):
                return hp_target(max_hp)
            if not core.s.state.page_fields.get('interval'):
                return max_hp  # The unread-shelf rule asks for a full recovery.
            # The ordinary decider takes its budget and recovery target from the character rule.
            from agent.production.state.knowledge import interval_hp_target

            return interval_hp_target(getattr(core.profile, 'idol_id', None), max_hp)

        if rt is not None:
            from agent.production.produce import interval

            purchase = _hiro_purchase_runner(rt, interval.Run)
            kwargs['execute'] = _hiro_interval_execution(rt, kwargs['execute'], runner=purchase)
        if getattr(advisor, 'strict', False):
            from .chinai77_strict import shop_action

            kwargs['execute'] = shop_action(advisor, 'HIF_ROUND_INTERVAL', kwargs['execute'])
        return loop(*args, hp_target=target, **kwargs)

    return with_decision_target


def _is_next_goal_talk(frame):
    """Recognize the in-produce NEXT dialogue without tapping during resume."""
    from agent.production.runtime import scenes

    texts = [row.text.replace(' ', '') for row in frame.texts]
    return ('NEXT' in texts and any(scenes.NEXT_GOAL.search(row) for row in texts)
            and not any(word in row for row in texts for word in scenes.NEXT_GOAL_BLOCK)
            and not any(row in scenes.NEXT_GOAL_BUTTONS for row in texts))


def _advance_cultivation(advance, rt, frame, hit):
    from agent.production.runtime import play
    from agent.production.runtime.memory_settlement import current

    if hit.name in ('unknown', 'LOADING', 'DIALOG') and date.pending_title(frame):
        return False
    receipts = getattr(getattr(rt, 'raw_device', None), 'route_receipts', None)
    if receipts and receipts.pending and receipts.pending.get('manual'):
        raise ResumeBlocked('未确认 NIA 试镜手动接管已结束')
    if hit.name in ('unknown', 'DIALOG') and (target := current(rt)):
        from agent.production.vision.memory_result import resembles_result

        if target.active or resembles_result(frame.texts):
            from .cultivation_dispatch import finish_segment

            return finish_segment(rt)
    if (receipts and receipts.pending and receipts.pending['page'] == 'HIF_EXAM_RESULT'
            and hit.name in ('unknown', 'commu')):
        from .hiro_hif_exam import read_qualifier_result

        if found := read_qualifier_result(frame.img, title_only=True):
            result = SimpleNamespace(name='HIF_EXAM_RESULT', fields=dict(found, exam_no=found['exam']))
            return rt.handlers[result.name](rt, frame, result).kind == 'done'
    if receipts and receipts.pending and hit.name in ('commu', 'ACQUIRE', 'STAR_GAIN', 'UPGRADE_RESULT'):
        if receipts.pending['page'] not in ('HIF_ROUND_INTERVAL', 'CONSULT'):
            receipts.clear()
    if hit.name == 'unknown' and play._produce_finished(frame):
        from .cultivation_dispatch import finish_segment

        return finish_segment(rt)
    if hit.name == 'DIALOG':
        from agent.production.brain.farm import open_regen_dialog

        dialog = frame.dialog or {}
        texts = [row.text.replace(' ', '') for row in frame.texts]
        # A bright LIVE photo can supply a false dialog header. Regeneration
        # can obscure its title. Use the finisher's own spend/cancel detection
        # before allowing an ordinary dialog handler to press 決定.
        if (finish.photo_pick.is_photo_confirm(texts)
                or not dialog.get('danger') and finish.photo_pick.on_photo_page(texts, least=2)
                or finish.photo_pick.is_memory_result(texts)
                or open_regen_dialog(frame.texts)[0]):
            from .cultivation_dispatch import finish_segment

            return finish_segment(rt)
        if not dialog.get('danger') and 'サポートイベント効果' in dialog.get('title', '').replace(' ', ''):
            from agent.production.produce import special_guidance as guidance

            if guidance.dismiss_info_popup(SimpleNamespace(tap=lambda point: rt.device.tap(*point)), frame.boxes):
                return True
    return advance(rt, frame, hit)


def _new_runtime(rt, trace, *, mode, difficulty, skin, main_attr, play_exam, fallback, log, retry, reward_policy,
                 resume_exam_label=None, opening_submitted=None, review_hajime_deck=False, final_rank=None,
                 nia_auditions=None):
    from agent.production.loop import events
    from agent.production.produce import hif
    from agent.production.runtime import play
    from agent.production.runtime import nia_sample as nia
    from agent.production.loop.session import Session
    from agent.production.loop.landscape import LandscapeGuard

    from .chinai77_execution import ChinaiPages
    from .cultivation_dispatch import page_actions, route_handlers

    receipts = getattr(getattr(rt, 'raw_device', None), 'route_receipts', None)
    reward_reader = None
    if mode in ('qualify', 'main'):
        from .hiro_hif_exam import HifRanking, advance_ranking, read_ranking_page, record_hif_result, retry_ranked_result
        from .hiro_card_rewards import hif_reward_options

        classify = getattr(rt, 'classify', None)
        rankings = classify if isinstance(classify, HifRanking) else HifRanking(classify)
        if classify is not None:
            rt.classify = rankings
        seen = set()
        reward_reader = hif_reward_options(skin)

    class RouteSession(Session):
        _interval_origin = None
        _review_complete = False
        _review_certificate = None

        def emit(self, event):
            super().emit(event)
            if self._review_complete and event.kind == 'DECK_REVIEW':
                self._review_certificate = _exact_deck_review(event)

        def set_verified_deck(self, certificate):
            if mode == 'hajime':
                self.gkh_verified_hajime_deck = certificate
            elif mode == 'nia':
                self.gkh_verified_nia_deck = certificate

        def observe_complete(self, scene, required, **kwargs):
            observation = super().observe_complete(scene, required, **kwargs)
            if scene == 'HIF_ROUND_INTERVAL' and mode == 'main':
                self._interval_origin = (observation, self.state)
            if scene == 'ACTION_SELECT' and (current := self.left_page(scene, observation, ('options',))):
                raise hif.PageLeft(current)
            return observation

        def record(self, obs=None, *, execution=None, **kwargs):
            if execution is not None and kwargs.get('decision') is not None and current_campaign() is not None:
                from .chinai77_execution import record_actual

                kwargs['decision'] = record_actual(self, obs or self.last, kwargs['decision'], execution)
            if execution is not None and execution.action.args.get('confirm_late'):
                # This action is emitted only after the late confirmation was sent.
                # Its page transition may still be unverified.
                events._CHANGE_IN.clear()
                _mark_deck_pending(self.state)
                self.emit(contracts.Event(
                    seq=(obs or self.last).seq, kind='UNMODELED_CHANGE', origin='action',
                    args={'field': 'produce.deck'}, note='换卡已补发延迟确认，实际生效和实体待核'))
            if execution is not None and execution.page_before == 'HIF_ROUND_INTERVAL':
                from agent.live_decision.live_core.finals import interval_purchase_origin

                snapshot, self._interval_origin = self._interval_origin, None
                if self._decision_state is None:
                    self._decision_state = interval_purchase_origin(
                        snapshot, self.state, obs, kwargs.get('decision'), execution, receipts.pending if receipts else None)
            step = super().record(obs, execution=execution, **kwargs)
            if (receipts and receipts.pending and execution is not None
                    and execution.page_before == receipts.pending['page']
                    and execution.page_before in ('HIF_ROUND_INTERVAL', 'CONSULT')):
                if execution.ok:
                    receipts.clear()
                else:
                    receipts.release_store(self, execution.page_before)
            return step

    session = RouteSession(trace, clock=rt.clock, sleep=rt.sleep)
    rt.session = session

    failed_exam = qualifier_result = recorded_trial_result = None
    qualifier_next = False
    if mode == 'qualify' and receipts and (pending := receipts.pending) and pending['page'] == 'HIF_EXAM_RESULT':
        qualifier_result = pending['label'], pending['score'], pending['failed']
        qualifier_next = pending.get('phase') != 'returned'
        if pending['failed']:
            failed_exam = pending['label']
            if pending.get('ending') and pending.get('sdk_success') is True:
                log(dict(event='exam_failed', exam=pending['label'], restored=True))

    def finish_nia_attempt():
        try:
            core.next_exam_file.unlink(missing_ok=True)
        except OSError as error:
            logging.getLogger(__name__).warning('NIA 选档记录清理失败：%s', error)

    def battle(label, ended):
        nonlocal failed_exam, qualifier_result, qualifier_next, recorded_trial_result
        failed_exam = None
        qualifier_result = None
        qualifier_next = False
        recorded_trial_result = None
        trace.open_exam = label
        result = play_exam(rt, label, session, ended)
        if result is None:
            raise ResumeBlocked('Maa exam returned without a settlement')
        trace.open_exam = None
        actual = session.state.exam_session.label or label
        if mode == 'qualify' and actual.startswith('qualify-'):
            qualifier_result = (actual, result.score, getattr(result, 'failed', False))
            if receipts:
                receipts.returned_qualifier(actual, result)
        if mode == 'nia' or mode == 'hajime' and not label.startswith('hajime-lesson'):
            recorded_trial_result = (label, result.rank, result.score)
        if getattr(result, 'failed', False):
            if mode == 'qualify':
                failed_exam = session.state.exam_session.label or label
            elif mode == 'nia' or result.score is None:
                failed_exam = label
        elif mode == 'nia':
            finish_nia_attempt()
        return result

    if mode == 'hajime':
        from agent.production.runtime import hajime

        parent = hajime.hajime_core(hajime.MODES[difficulty])
        nia.set_mode(session, hajime.MODES[difficulty])
    elif mode == 'nia':
        parent = nia.nia_core(nia.MODES[difficulty])
        nia.set_mode(session, nia.MODES[difficulty])
    else:
        parent = hif.HifCore

    class Core(ChinaiPages, parent):
        _hajime_review_generation = None
        _allow_guess_upgrades = not (mode == 'hajime' and review_hajime_deck)

        def _seed_idol_item(self):
            # ProduceHistory first restores the previous segment. Only track
            # an initial item inferred by this call, never a restored copy.
            advisor = current_campaign() if mode in ('qualify', 'main') else None
            if advisor is None or (self.s.state.produce or {}).get('items'):
                return super()._seed_idol_item()
            result = super()._seed_idol_item()
            # A retry policy alone has no authority over the idol's inventory.
            idol = getattr(self.profile, 'idol_id', None)
            if not idol or getattr(advisor, 'idol', None) != idol or advisor.tracker.idol_id != idol:
                return result
            source = self.s.state.sources.get('produce.items')
            if source is not None and source.origin == 'infer' and source.seq == 0:
                advisor.remember_initial_item(self.s, source)
            return result

        def _make_deciders(self, profile, **kwargs):
            return _route_deciders(self, mode, reward_policy, profile, **kwargs)

        def _act(self, commit, action, *, page_before, **options):
            if receipts is None or page_before not in ('ACTION_SELECT', 'STUDY', 'OUTING', 'EVENT_CHOICE', 'SELECT_CARD'):
                return super()._act(commit, action, page_before=page_before, **options)

            chosen = getattr(self, 'last_action_choice', None) if page_before == 'ACTION_SELECT' else None
            if receipts.pending and not receipts.can_replace_cancelled(chosen):
                return super()._act(lambda: False, action, page_before=page_before, **options)

            if page_before == 'SELECT_CARD':
                def next_offer():
                    frame = rt.screen.frame
                    return (frame is not None and hif._acquire_overlay(frame.img) is None
                            and receipts.reward_changed(frame))

                options['same_page_changed'] = next_offer
                return super()._act(lambda: receipts.submit(self.s, page_before, commit),
                                    action, page_before=page_before, **options)

            # One decision owns the whole sequence, including same-page attempts.
            # A later invocation still sees the original outstanding receipt.
            run_action = super()._act

            def execute():
                return run_action(commit, action, page_before=page_before, **options)

            previous = receipts.pending
            target = {} if chosen is None else dict(option=chosen.option, attr=chosen.attr,
                                                    point=None if chosen.option == 'rest' else chosen.rect.center)
            result = receipts.submit(self.s, page_before, execute, **target)
            if not result.ok and result.page_after == page_before and receipts.pending is not previous:
                # A completed negative verification belongs to Hiro's repeat guard.
                # Keeping it pending here would turn all later menu reads into STAY.
                receipts.clear()
            return result

        def _reroll(self, obs, d, t0, *, page='SELECT_CARD', taps=None):
            advisor = current_campaign()
            if page == 'SELECT_CARD' and getattr(advisor, 'strict', False) and advisor.planned.get(page) != d.action:
                advisor.blocked('SELECT_CARD', '排除未完成，不替换为重抽')
            return super()._reroll(obs, d, t0, page=page, taps=taps)

        def on_select_card(self, ctx=None):
            if reward_reader is None:
                return super().on_select_card(ctx)
            # This reader is only for the visible three-card Produce reward.
            # Battle moves, upgrades, removals and deck review use their own readers.
            from agent.production.vision import extract

            with extract.readers(select_card_options=reward_reader):
                return super().on_select_card(ctx)

        def _pick_index(self, d, n, fallback):
            advisor = current_campaign()
            if getattr(advisor, 'strict', False) and d.action.kind is not contracts.ActionKind.ACTIVATE_EFFECT:
                advisor.blocked('SELECT_CARD', '未完成原选择，不替换为领取')
            return super()._pick_index(d, n, fallback)

        def on_exam_entered(self, ctx=None):
            from .cultivation_dispatch import play_audition

            return play_audition(self, rt, ctx, battle)

        def on_practice_entered(self, ctx=None):
            if mode != 'hajime':
                return super().on_practice_entered(ctx)
            from .cultivation_dispatch import play_lesson

            return play_lesson(self, rt, battle, produce_id)

        def _finish_exam(self, label):
            if mode != 'qualify' or not label.startswith('qualify-'):
                return super()._finish_exam(label)
            # The result handler owns the current Next sequence and its receipt.
            self.rec.log('exam_end', exam=label)
            on_qualifier_result(rt, rt.screen.shot(), None)

        def on_action_select(self, ctx=None):
            try:
                return super().on_action_select(ctx)
            except hif.PageLeft:
                return loop.STAY

        @property
        def MAX_SHOP_STEPS(self):
            from .consult_discard import enabled

            # A separate discard + purchase for each drink cell on the initial
            # and refreshed shelves, only for campaigns that permit discards.
            return super().MAX_SHOP_STEPS + (16 if enabled(current_campaign()) else 0)

        def _shop_executor(self):
            from agent.production.produce import shop

            advisor = current_campaign()
            execute = partial(super()._shop_executor(), runner=_hiro_purchase_runner(rt, shop.Run))
            if not getattr(advisor, 'strict', False):
                return execute
            from .chinai77_strict import shop_action
            from .consult_discard import enabled

            if enabled(advisor):
                from .consult_discard_ui import wrap_execute

                execute = wrap_execute(rt, advisor, execute)
            return shop_action(advisor, 'CONSULT', execute)

        def on_consult(self, ctx):
            if (advisor := current_campaign()) is None:
                return super().on_consult(ctx)
            with shelf_scope(advisor, 'CONSULT'):
                return super().on_consult(ctx)

        def _review_deck(self, **kwargs):
            if mode != 'nia' and not (mode == 'hajime' and review_hajime_deck):
                return super()._review_deck(**kwargs)
            self.s.set_verified_deck(None)
            if mode == 'hajime':
                state = self.s.state
                page = state.page if state.page.name == 'ACTION_SELECT' else state.pending_page
                self._hajime_review_generation = page.since_seq
                kwargs['save_dir'] = None
            result = super()._review_deck(**kwargs)
            grid = (result.get('page') or {}).get('cards') or ()
            self.s._review_complete = (result['opened'] and result['closed'] and result.get('deck') is not None
                                       and not any(grid_upgrade_is_ambiguous(card) for card in grid))
            return result

        def _maybe_review_deck(self):
            if (advisor := current_campaign()) is not None:
                from agent.production.vision import deck

                from .hiro_exam_deck import exam_deck_card_reader

                # A recovered session can retain the pre-story deck as an
                # inference but lose the outstanding review. Use its normal
                # once-per-day review, respecting the user's deck review setting.
                state = self.s.state
                if advisor.tracker.needs_story_review and state.field_status.get('produce.deck') not in ('verified', 'observed'):
                    _mark_deck_pending(state)
                reader = exam_deck_card_reader(deck.match_grid_card, advisor.tracker.idol['planType'])
                with deck.readers(match=reader):
                    super()._maybe_review_deck()
                if self.s.state.page.name == 'DECK_LIST':
                    # The review returned to the day menu, but the last
                    # committed observation can still describe the deck grid.
                    self.s.observe_complete('ACTION_SELECT', hif.ACTION_REQUIRED)

                return
            if mode != 'nia' and not (mode == 'hajime' and review_hajime_deck):
                return super()._maybe_review_deck()

            if mode == 'hajime':
                state = self.s.state
                page = state.page if state.page.name == 'ACTION_SELECT' else state.pending_page
                if page is None or page.name != 'ACTION_SELECT' or page.since_seq == self._hajime_review_generation:
                    return
                if (state.produce or {}).get('step') is None and 'produce.deck' in state.pending_review:
                    # Hajime may leave produce.step empty throughout the weeks
                    # before an audition. The accepted action page has a new epoch.
                    self._pending_reviewed_at = None

            # Keep ordinary ledger estimates. Only a closed, complete read with
            # an exact event may certify the next battle's starting deck.
            self.s._review_certificate = None
            try:
                with trace.private_review() if mode == 'hajime' else nullcontext():
                    super()._maybe_review_deck()
            finally:
                self.s._review_complete = False
            if self.s._review_certificate is not None:
                self.s.set_verified_deck(self.s._review_certificate)

        def _interval_loop(self, *args, **kwargs):
            run = _hiro_interval_loop(self, super()._interval_loop, rt=rt)
            return run(*args, **kwargs)

        def on_hif_round_interval(self, ctx=None):
            if (advisor := current_campaign()) is None:
                return super().on_hif_round_interval(ctx)
            with shelf_scope(advisor, 'HIF_ROUND_INTERVAL'):
                return super().on_hif_round_interval(ctx)

        def _result_label(self, *, hit=None):
            nonlocal recorded_trial_result
            label, basis = super()._result_label(hit=hit)
            if mode == 'nia' and hit is not None:
                fields = hit.fields or {}
                rank, score = fields.get('rank'), fields.get('score')
                key = (label, rank, score)
                # A fallback from the exam count alone cannot bind a visible score.
                if (type(score) is int and score >= 0 and key != recorded_trial_result
                        and not basis.startswith('画面读不到场次')):
                    log(dict(event='cultivation_exam_result', produce=nia.MODES[difficulty],
                             idol=skin.replace('i_card-skin-', 'i_card-', 1), label=label,
                             rank=rank, score=score, failed=bool(fields.get('failed')) or rank != 1,
                             algorithm=None, result_source='hiro-result-page', label_basis=basis))
                    recorded_trial_result = key
            return label, basis

        def on_exam_result_page(self, runtime, frame, hit):
            if mode == 'hajime':
                return on_hajime_result(runtime, frame, hit)
            return super().on_exam_result_page(runtime, frame, hit)


        def _battle_label(self, context):
            position = getattr(trace, 'native_position', None)
            label = None
            if getattr(rt, 'gkh_resume_exam', False) and position is not None and position.is_file():
                # A resumed task may have lost its exam counter. The native
                # callback verifies the same exam against a fresh frame.
                label = json.loads(position.read_bytes())['label']
                if label in ('r1', 'r2') or label.startswith('qualify-'):
                    from .hiro_hif_exam import require_hif_segment

                    require_hif_segment(mode, 'main' if label in ('r1', 'r2') else 'qualify')
                elif not label.startswith(f'{mode}-'):
                    raise ResumeBlocked('cultivation_exam_segment_mismatch')
            if mode == 'nia':
                selected = super()._battle_label(context)
                if not (label and label.startswith('nia-')):
                    label = selected
                stage, _, tier = label.partition('#audition-')
                if stage in nia.STAGES:
                    self.exam_count = type(self).exams_done = nia.STAGES.index(stage) + 1
                    # A confirmed retry skips the selection page. Keep this
                    # selection through the exam and the retry confirmation.
                    nia_pages._save_next_exam(choice=dict(stage=stage.removeprefix('nia-'),
                                                          audition_number=int(tier) if tier else None))
                return label
            if label and not label.startswith('hajime-lesson-') and (
                    label.startswith(('qualify-', 'hajime-')) or label in ('r1', 'r2')):
                if label in ('r1', 'r2'):
                    self.exam_count = type(self).exams_done = int(label[-1])
                elif label.startswith('qualify-'):
                    self.exam_count = type(self).exams_done = int(label.rsplit('-', 1)[1])
                else:
                    if mode == 'hajime' and label == hajime.FINAL_LABEL:
                        # The final is the last exam. Its binding supersedes an
                        # older action-page header for the rest of this save.
                        self.last_exam_next = 'final'
                        self.exam_count = 1
                    super()._battle_label(context)
                return label
            if mode in ('main', 'qualify'):
                from .hiro_hif_exam import hif_battle_label

                if mode == 'main' and getattr(rt, 'gkh_resume_exam', False) and resume_exam_label in ('r1', 'r2'):
                    self.exam_count = type(self).exams_done = int(resume_exam_label[-1])
                    return resume_exam_label
                return hif_battle_label(self, rt, opening_submitted=opening_submitted)
            return super()._battle_label(context)

        def _record_round_result(self, img, label, seen):
            if mode in ('main', 'qualify'):
                if label in ('r1', 'r2'):
                    record_hif_result(self, img, label, seen, rankings.page(img))
                return
            return super()._record_round_result(img, label, seen)

        def on_finals_ranking(self, ctx=None):
            if mode == 'main':
                return advance_ranking(self, rt, seen)
            return super().on_finals_ranking(ctx)

        def _r1_done_in_trace(self):
            if mode in ('qualify', 'main'):
                from agent.live_decision.live_core.finals import first_round_recorded

                return first_round_recorded(trace)
            return super()._r1_done_in_trace()

        def retry_allowed(self):
            return retry and super().retry_allowed()

        def _finals_retry(self, image, label, *, page=None):
            if not retry or mode == 'qualify':
                return False
            if mode != 'main':
                return super()._finals_retry(image, label)
            self._retry_comm_error = False
            start = len(session.notes)
            restarted = retry_ranked_result(self, image, label, page if page is not None else rankings.page(image))
            if self._retry_comm_error:
                # Both the finish loop and the recovered ranking must yield to
                # the interrupt handler, without tapping Next on the old image.
                self._retry_interrupted = True
            if getattr(trace, 'native_position', None) is not None and any(
                    '使用再挑戦' in note and label in note for note in session.notes[start:]):
                # The original Session.flush only commits buffered observations.
                # Save the budget note now, including a covered, uncertain charge.
                # The retry check observed a frame but did not identify its page.
                frame = getattr(rt.screen, 'frame', None)
                session.record(session.observe(scene='unknown', area='unknown', img=getattr(frame, 'img', None),
                                               fields=False, save_frame=False))
            return restarted

        def _retries_so_far(self, label):
            if getattr(trace, 'native_position', None) is not None:
                # The formal Produce trace keeps the notes across Maa restarts.
                return super()._retries_so_far(label)
            # The direct exam callback has no steps.jsonl after its notes are consumed.
            return trace.exam_retries.get(label, 0)

        def _guard_package_retry(self, label):
            # The result-page free hint is not a fresh price on the confirmation
            # frame. Package selection never authorizes spending retry tickets.
            if mode in ('qualify', 'main') and getattr(advisor := current_campaign(), 'package_mode', False) is True:
                advisor.blocked(label, '本机策略包不自动再挑战，请核对费用后手动决定是否重试。')

        def _retry_if_failed(self, label, **kwargs):
            nonlocal failed_exam
            if label == failed_exam:
                # Do not let a missing retry button turn a failed exam into an automatic exit.
                self._guard_package_retry(label)
            if mode == 'nia' and label == failed_exam:
                failed_exam = None
                self._retry_interrupted = self._retry_comm_error = False
                if retry and _retry_visible_failure(self, label, mode):
                    return True
                if not (self._retry_interrupted or self._retry_comm_error):
                    finish_nia_attempt()
                return False
            if retry and label == failed_exam:
                failed_exam = None
                if mode == 'hajime':
                    return _retry_visible_failure(self, label, mode)
                if mode == 'qualify' and label.startswith('qualify-'):
                    from agent.production.vision.hif import is_hif_result

                    from .hiro_hif_exam import read_qualifier_result

                    def same_result(image):
                        if is_hif_result(image):
                            return True
                        result = read_qualifier_result(image, title_only=True)
                        return result is not None and not result['passed'] and f"qualify-{result['exam']}" == label

                    return super()._retry_if_failed(label, is_result=same_result, **kwargs)
            return retry and super()._retry_if_failed(label, **kwargs)

        def _click_retry(self, label, button, texts, **kwargs):
            # Also covers the separate finals-ranking and recovered result paths.
            self._guard_package_retry(label)
            if mode == 'hajime' and self.final_rank is not None and label == hajime.FINAL_LABEL:
                # Retrying a passing result may use a ticket. Verify the cost in the live confirmation.
                kwargs['require_cost'] = True
            if mode == 'qualify' and receipts and receipts.pending and receipts.pending['page'] == 'HIF_EXAM_RESULT':
                # Remember the attempt *before* its potentially charged approval.
                # Only an observed restart may release this result for a new exam.
                row = receipts.pending
                if row.get('phase') != 'returned':
                    raise ResumeBlocked('选拔再挑战动作尚未核实')
                row['phase'] = 'retrying'
                receipts.persist()
                before = rt.raw_device.last_dispatch
                kind = super()._click_retry(label, button, texts, **kwargs)
                if 'retry_kind' in (receipts.pending or {}):
                    # The confirmation already owns its dispatch. A network
                    # error after that click cannot make the result reusable.
                    return kind
                if kind is None:
                    row['phase'] = 'returned'
                    receipts.persist()
                else:
                    after = rt.raw_device.last_dispatch
                    receipts.accept(row, before, getattr(after, 'point', ()))
                return kind
            if mode == 'main' and receipts and (receipts.pending or {}).get('phase') == 'retrying':
                self._retry_interrupted = True
                return None
            kind = super()._click_retry(label, button, texts, **kwargs)
            if mode == 'hajime' and kind is not None and not self._retry_took_effect(label):
                return None
            return kind

        def _retry_took_effect(self, label, **kwargs):
            restarted = super()._retry_took_effect(label, **kwargs)
            row = receipts.pending if receipts else None
            if row and row.get('phase') == 'retrying' and row.get('label') == label:
                if mode == 'main' and (restarted or not self._retry_interrupted or self._retry_title_reset):
                    receipts.clear()
                elif not restarted and not self._retry_comm_error and 'retry_kind' in row:
                    # A persistent covering dialog can already occupy the
                    # original budget. Never count that attempt again on resume.
                    row.pop('retry_kind')
                    receipts.persist()
            return restarted

    ranking_events = set()

    class Recorder:
        dir = trace.dir

        @staticmethod
        def log(event, *, image=None, **data):
            if event == 'finals_round_result':
                key = (data.get('exam'), trace.exam_retries.get(data.get('exam'), 0), data.get('page_kind'))
                if key in ranking_events:
                    return
                ranking_events.add(key)
                if data.get('exam') == 'r1' and data.get('page_kind') == 'round_result':
                    trace.r1_recorded = True
            if event == 'exam_retry':
                label = data['exam']
                trace.exam_retries[label] = trace.exam_retries.get(label, 0) + 1
                # The original finals note has no round. Its counter otherwise misses
                # the pending note and counts it for both rounds after restart.
                if data.get('finals') and session.notes and session.notes[-1].startswith('本战敗退'):
                    session.notes[-1] = label + ' ' + session.notes[-1].removeprefix('本战')
            log(dict(event=event, **data))

    Core.session = session
    Core.route_receipts = receipts
    Core.recorder = Recorder()
    Core.exams_done = 0
    Core.lessons_done = 0
    Core.op_failed = {}
    Core.retries_used = {}
    Core.main_attr = main_attr
    core = Core(scenario='main' if mode == 'main' else 'qualify', idol=skin)
    if main_attr in ('Vo', 'Da', 'Vi'):
        session.state.produce = {**(session.state.produce or {}), 'main_attr': main_attr}
    if mode == 'hajime':
        core.final_rank = final_rank if retry else None
    rt.handlers = page_actions(core, resume=_resume_hiro_hif if mode in ('main', 'qualify') else None)
    if mode == 'main':
        rt.handlers['HIF_EXAM_RESULT'] = lambda *_: loop.STAY
    if mode == 'qualify':

        def on_qualifier_result(runtime, frame, hit):
            nonlocal qualifier_result, qualifier_next
            from agent.live_decision.live_core.finals import qualifier_result as visible_result

            from .hiro_hif_exam import read_qualifier_result

            # A known native checkpoint belongs to the existing exam recovery.
            position = getattr(trace, 'native_position', None)
            if qualifier_next or position is not None and position.is_file():
                return loop.STAY
            observed = visible_result(hit.fields or {}) if hit is not None else None
            result = observed or read_qualifier_result(frame.img)
            if result is None or qualifier_result is None:
                return loop.STAY
            label, score, failed = qualifier_result
            rank = (receipts.pending or {}).get('rank') if receipts else None

            def matches(row):
                return (row is not None and f"qualify-{row['exam']}" == label
                        and (rank is None or row.get('rank') in (None, rank))
                        and (score is None or row['score'] == score) and row['passed'] is (not failed))

            if not matches(result):
                return loop.STAY
            session.state.exam_session.label = label
            core.exam_count = type(core).exams_done = int(label[-1])
            if failed:
                core._retry_interrupted = core._retry_comm_error = False
                if core._retry_if_failed(label):
                    qualifier_result = None
                    if receipts:
                        receipts.clear()
                    return loop.DONE
                if (core._retry_interrupted or core._retry_comm_error
                        or receipts and (receipts.pending or {}).get('phase') == 'retrying'):
                    return loop.STAY
                frame = runtime.screen.shot()
                if not matches(read_qualifier_result(frame.img)):
                    return loop.STAY
            button = nav.find(frame, 'Common.ButtonNext')
            ending = button is None and failed
            if ending:
                button = nav.find(frame, 'InProduce.TextRechallengeEndProduce')
                if button is not None and (why := core._end_produce_blocked(label, frame.img)):
                    core._stop('HIF_EXAM_RESULT', why)
            if button is None:
                return loop.STAY
            qualifier_next = True
            if receipts:
                target = getattr(button.rect, 'center', None) or getattr(button, 'center', None)
                try:
                    receipts.submit(session, 'HIF_EXAM_RESULT', lambda: nav.tap_match(runtime, button),
                                    point=target, ending=ending)
                finally:
                    qualifier_next = (receipts.pending or {}).get('phase') != 'returned'
            else:
                nav.tap_match(runtime, button)
            if ending:
                core.rec.log('exam_failed', exam=label)
                session.note(f'{label} 未通过，已选择结束培育')
            else:
                # Follow Hiro's exam finisher only inside this navigation. Never
                # restart the exam, re-evaluate a ticket or replay a saved Next.
                until = runtime.clock() + hif.EXAM_END_LOOP_TIMEOUT
                settle = dict(shoot=lambda: runtime.screen.shot().img, clock=runtime.clock,
                              sleep=hif.sleep, timeout=hif.EXAM_END_SETTLE)
                while True:
                    hif.ops.wait_change(frame.img, roi=button.rect.xywh, use_signature=False, **settle)
                    hif.ops.wait_stable(**settle)
                    hif.sleep(.3)
                    if runtime.clock() >= until:
                        break
                    frame = runtime.screen.shot()
                    button = nav.find(frame, 'Common.ButtonNext')
                    if button is None or not matches(read_qualifier_result(frame.img)):
                        break
                    before = receipts.device.last_dispatch if receipts else None
                    nav.tap_match(runtime, button)
                    if receipts:
                        receipts.accept(receipts.pending, before, button.rect.center)
            return loop.DONE

        rt.handlers['HIF_EXAM_RESULT'] = on_qualifier_result
    if mode == 'main':
        from agent.production.vision import pages

        record_ranking = rt.handlers.get('HIF_FINALS_RANKING')

        def record_final(runtime, frame, hit):
            fields = hit.fields or {}
            number = fields.get('round_result') or fields.get('finals_round')
            if fields.get('kind') in ('round_result', 'final') and number in (1, 2):
                record_hif_result(core, frame.img, f'r{number}', seen, fields)
            return record_ranking(runtime, frame, hit)

        if record_ranking is not None:
            rt.handlers['HIF_FINALS_RANKING'] = record_final
    advance_page = play.advance
    if mode in ('qualify', 'main'):
        from agent.production.runtime import opening

        defeat_exit_submitted = False

        if mode == 'main' and core.retry_cap() == 0:
            # The in-exam exit honours a zero retry cap. On resume the
            # generic interrupt runs before both resume_produce and advance.
            # Hand only this same end button back to the guarded exit below.
            from agent.production.runtime.interrupts import retry_end_confirm as end_prompt

            def route_end_prompt(frame, runtime):
                if frame.has_dialog and _hif_defeat_exit_button(frame) is not None:
                    return None
                return end_prompt(frame, runtime)

            rt.interrupts = tuple(route_end_prompt if fn is end_prompt else fn for fn in rt.interrupts)

        def advance_hif(runtime, frame, hit):
            nonlocal defeat_exit_submitted
            if hit.name == 'unknown':
                _reject_hif_scenario_selection(frame)
            # A resume dialog can hide either finals opening step during the
            # campaign's initial check. Apply that check to the uncovered page
            # before the ordinary unknown-page advance can tap the corner.
            if (mode == 'main' and hit.name in ('unknown', 'HIF_FINALS_START')
                    and getattr(runtime, 'gkh_hif_resumed_segment', False)
                    and opening_submitted and opening_submitted()
                    and opening.on_finals_page(frame)):
                raise ResumeBlocked('本战开始已提交，仍显示开局页面。')
            if mode == 'main' and hit.name == 'DIALOG' and (button := _hif_defeat_exit_button(frame)) is not None:
                if defeat_exit_submitted:
                    return False
                result = read_ranking_page(frame.img, pages._texts(frame.img))
                label = session.state.exam_session.label
                label = label if label in ('r1', 'r2') else None
                if result.get('kind') == 'round_result' and result.get('round_result') in (1, 2):
                    label = f"r{result['round_result']}"
                elif result.get('kind') == 'final' and (result.get('outcome') or result.get('round_score') is not None):
                    label = 'r2'
                if label == 'r2' and result.get('kind') == 'final' and result.get('score') is not None:
                    # The dialog covers only the footer of the already displayed ranking.
                    record_hif_result(core, frame.img, label, seen, result)
                if why := core._end_produce_blocked(label or 'H.I.F 本戦', frame.img):
                    if core._declined_why(label):
                        core._stop('HIF_EXAM_RESULT', why, tail=hif.STOP_TAIL_WAIT)
                    core._stop('HIF_EXAM_RESULT', why)
                nav.tap_match(runtime, button)
                defeat_exit_submitted = True
                core.rec.log('exam_failed', exam=label)
                if core.retry_cap() == 0:
                    # As in HifCore's exam exit, let the confirmation slide
                    # away before the generic interrupt reads its fading text.
                    hif.ops.wait_change(frame.img, roi=button.rect.xywh, timeout=hif.EXAM_END_SETTLE, use_signature=False)
                    hif.ops.wait_stable(timeout=hif.EXAM_END_SETTLE)
                return True
            return play.advance(runtime, frame, hit)

        advance_page = advance_hif
    rt.idle_stop_s = play.IDLE_STOP_S
    rt.landscape = LandscapeGuard(active=False)
    if mode in ('hajime', 'nia'):
        from agent.production.produce.nia import NiaPages as TrialPages

        def sample(image, _hit):
            return trace.save_frame(trace.next_seq(), image)

        screenshots = trace.save is not None and getattr(trace.save, 'screenshots_enabled', True)
        sampler = partial(nia.Sampler, out=trace.dir, clock=rt.clock, nia=mode == 'nia',
                          save_frame=sample if screenshots else None)
        classify = rt.classify
        if mode == 'hajime':
            from agent.production.state import modes
            from agent.production.vision import nia as nia_vision
            from agent.production.vision import hajime as hv
            from agent.production.vision.ocr import screen_texts
            from agent.production.vision.classify import PageHit

            produce_id = hajime.MODES[difficulty]
            idol_id = skin.replace('i_card-skin-', 'i_card-', 1)
            exam_labels = ('hajime-mid1', hajime.FINAL_LABEL)

            def last_trial_label():
                label = session.state.exam_session.label
                if label is not None:
                    return label if label in exam_labels else None
                for directory in reversed(core._prior_trace_dirs()):
                    try:
                        with (directory / 'steps.jsonl').open(encoding='utf-8') as steps:
                            last = None
                            for line in steps:
                                if line.strip():
                                    last = line
                        step = json.loads(last) if last is not None else None
                    except (OSError, ValueError):
                        return None
                    if step is not None:
                        page = (step.get('observation') or {}).get('page') or {}
                        state = step.get('state_after') or step.get('state') or {}
                        label = (state.get('exam_session') or {}).get('label')
                        if page.get('name') in ('EXAM', 'HIF_EXAM', 'HIF_EXAM_RESULT', 'HAJIME_EXAM_RESULT'):
                            return label if label in exam_labels else None
                        return None
                return None

            def classify_hajime(image):
                hit = classify(image)
                if hit.name not in ('TOWER_RANKING', 'HIF_EXAM_RESULT'):
                    return hit
                checkpoint = getattr(trace, 'native_position', None)
                if checkpoint is not None and checkpoint.is_file():
                    return hit  # Existing exam recovery owns the checkpoint and its result.
                label = last_trial_label()
                if label is not None and (result := nia_vision.read_exam_result(screen_texts(image), image)) is not None:
                    return PageHit('HAJIME_EXAM_RESULT', 'hajime_ocr', fields={**result, 'exam_label': label})
                return hit

            def on_hajime_result(runtime, frame, hit):
                nonlocal recorded_trial_result
                result = hit.fields
                label = result['exam_label']
                pass_rank = modes.mode(produce_id).pass_rank
                need = hajime.need_rank(label, pass_rank, getattr(core, 'final_rank', None))
                rank, score = result.get('rank'), result.get('score')
                key = (label, rank, score)
                if key != recorded_trial_result and (type(score) is int and score >= 0 or result.get('failed')):
                    log(dict(event='cultivation_exam_result', produce=produce_id, idol=idol_id, label=label,
                             rank=rank, score=score, failed=not hv.result_passed(result, pass_rank),
                             algorithm=None, result_source='hiro-result-page'))
                    recorded_trial_result = key
                if not hv.result_passed(result, need):
                    core._retry_interrupted = core._retry_comm_error = False
                    core.exam_count = type(core).exams_done = exam_labels.index(label) + 1
                    if core._retry_if_failed(label):
                        core.last_exam_next = label.removeprefix('hajime-')
                        return loop.DONE
                    if core._retry_interrupted or core._retry_comm_error:
                        return loop.STAY
                    if why := core._end_produce_blocked(label, frame.img):
                        core._stop('HAJIME_EXAM_RESULT', why)
                runtime.device.tap(*result['next'])
                return loop.DONE

            rt.handlers['HAJIME_EXAM_RESULT'] = TrialPages(core).on_exam_result
            rt.classify = sampler(classify_hajime)
        else:
            rt.classify = classifier = sampler(classify)
            core.next_exam_file = trace.dir / 'next-exam.json'
            core.restore_started_trial(receipts.pending if receipts else None)

            class NiaPages(TrialPages):
                def on_sales_place(self, runtime, frame, hit):
                    self.sales_fields = hit.fields or {}
                    return super().on_sales_place(runtime, frame, hit)

                def on_audition_select(self, runtime, frame, hit):
                    fields = hit.fields or {}
                    if nia_auditions is not None:
                        stage = nia_auditions.stage(frame, fields)
                        if nia_auditions.manual and not stage:
                            return loop.STAY
                        if stage and core.nia_stage and core.nia_stage != stage:
                            self.audition_choice = None
                        fields = dict(fields, stage=stage)
                        hit = SimpleNamespace(fields=fields)
                    self.audition_fields = fields
                    return super().on_audition_select(runtime, frame, hit)

                def _decide(self, runtime, page, fields):
                    if page != 'NIA_AUDITION_SELECT' or not nia_auditions or not nia_auditions.level:
                        return super()._decide(runtime, page, fields)
                    frame = runtime.screen.frame
                    observation = core.s.observe(scene=page, img=frame.img, fields=dict(fields), ready=True)
                    if core.s.state.page.name != page:
                        return None
                    votes = fields.get('votes')
                    if votes is None:
                        votes = (core.s.state.produce or {}).get('votes')
                    target = nia_auditions.lower(frame, fields, votes)
                    if target is None:
                        return None
                    action = contracts.Action(contracts.ActionKind.EVENT_SELECT,
                                              dict(select=target['index'], audition_number=target['number']))
                    decision = contracts.Decision(action, f"试镜降低 {nia_auditions.level} 档，选择第 {target['number']} 档",
                                                  'rule', .7, decider='audition_select')
                    core.s.record(observation, decision=decision)
                    return decision

                def _tap(self, runtime, page, pos):
                    tap = super()._tap
                    audition = page == 'NIA_AUDITION_SELECT'
                    fields = self.audition_fields if audition else getattr(self, 'sales_fields', {})
                    start = (fields or {}).get('start')
                    starting = start and tuple(pos) == tuple(start) and page in ('NIA_SALES_PLACE', 'NIA_AUDITION_SELECT')
                    manual = (core.nia_stage if starting and audition and nia_auditions
                              and core.nia_stage in nia_auditions.manual else None)
                    if receipts and (page == 'NIA_SALES_EVENT' or starting):
                        receipts.submit(core.s, page, lambda: tap(runtime, page, pos), point=pos, manual=manual)
                    else:
                        tap(runtime, page, pos)
                    if manual:
                        nia_auditions.pause(runtime, manual)
                        if receipts:
                            del receipts.pending['manual']
                            receipts.persist()

            nia_pages = NiaPages(core, persist=core.next_exam_file)
            rt.handlers.update(nia_pages.handlers())
            original = nia.make_advance(classifier)

            def advance(runtime, frame, hit):
                if (fallback and hit.name == 'unknown' and not nia._connecting(frame.img)
                        and fallback(runtime, frame, hit)):
                    return True
                return original(runtime, frame, hit)

            advance_page = advance
    rt.handlers = route_handlers(rt, core, trace, _resume_native_exam_page)
    rt.advance = partial(_advance_cultivation, advance_page)
    return battle, core


def _resume_native_exam_page(rt, trace, device, *, observed=None):
    """Return a known panel to the current exam before home recovery processes an unknown page."""
    from agent.live_decision.cultivation_maa_exam import pending_exam_panel

    path = getattr(trace, 'native_position', None)
    if path is None or not path.is_file():
        return False
    if observed is None:
        saved = json.loads(path.read_bytes())
        frame = rt.screen.shot()
        hit = rt.classify(frame.img)
    else:
        frame, hit, saved = observed
    if hit.name == 'home':
        # The route rechecks the checkpoint after opening the save from home.
        return False
    label = saved['label']
    result = hit.name == 'HIF_EXAM_RESULT'
    if label.startswith('qualify-') and hit.name in ('unknown', 'commu'):
        from .hiro_hif_exam import read_qualifier_result

        result = read_qualifier_result(frame.img, title_only=True) is not None
    if hit.name == 'HIF_FINALS_RANKING' and label in ('r1', 'r2'):
        from .hiro_hif_exam import finals_round_score

        result = finals_round_score(device.context, frame.img, int(label[1])) is not None
    if not result and saved.get('pending'):
        result = pending_exam_panel(device.context, frame.img, saved)
    nia_results = ('NIA_AUDITION_RESULT', 'NIA_EXAM_RESULT')
    if (not result and label.startswith(('nia-', 'hajime-'))
            and hit.name in (*nia_results, 'unknown', 'commu', 'DIALOG')):
        from agent.live_decision.exam_hud import read_exam_ranking, exam_failed_header
        from agent.live_decision.inventory import _inventory_ocr
        from agent.live_decision.cultivation_maa_exam import read_lesson_result

        def ocr(image, **kwargs):
            return _inventory_ocr(device.context, image, 'IdolRoadOCR', **kwargs)

        if label.startswith('hajime-lesson-'):
            from agent.production.runtime.hajime import lesson_kind

            attr, _ = lesson_kind(label)
            attribute = {'Vo': 'vocal', 'Da': 'dance', 'Vi': 'visual'}.get(attr)
            result = attribute and read_lesson_result(ocr(frame.img), attribute)
        else:
            stage = (hit.fields or {}).get('stage') if hit.name in nia_results else None
            if not stage or label.partition('#')[0] == f'nia-{stage}':
                result = read_exam_ranking(frame.img, ocr) or exam_failed_header(frame.img, ocr)
    if not result:
        return False
    rt.gkh_resume_exam = True
    rt.gkh_resume_panel_label = label
    try:
        rt.handlers['PRACTICE' if label.startswith('hajime-lesson-') else 'HIF_EXAM'](rt, frame, hit)
    finally:
        rt.gkh_resume_panel_label = None
    return True


def _resume_hajime_lesson_opening(trace, session, image, difficulty):
    """Reuse the committed course selection when resuming before the first play."""
    from agent.production.contracts.trace import read_steps

    path = getattr(trace, 'native_position', None)
    if path is None or path.is_file() or not (trace.dir / 'steps.jsonl').is_file():
        return None
    last = None
    try:
        for step in read_steps(trace.dir):
            last = step
    except (OSError, ValueError):
        return None
    if last is None or last.observation.page.name != 'ACTION_SELECT' or last.execution is None:
        return None
    execution = last.execution
    args = execution.action.args
    if not (execution.ok and execution.taps and execution.action.kind.value == 'ProduceNext'
            and args.get('option') == 'training' and args.get('attr') in ('Vo', 'Da', 'Vi')):
        return None
    from agent.production.vision import hajime as vision
    from agent.production.runtime import hajime

    attribute = vision.lesson_attr(image)
    produce = (last.state_after or last.state).produce or {}
    if attribute != args['attr'] or produce.get('mode') != hajime.MODES[difficulty]:
        return None
    # The confirmed action belongs to this save. Keep its opening inputs,
    # with the actual HUD still responsible for identifying the live lesson.
    observed = {key: produce[key] for key in ('mode', 'max_stamina', 'params') if key in produce}
    current = {key: value for key, value in (session.state.produce or {}).items() if value is not None}
    session.state.produce = {**observed, **current}
    options = (last.observation.fields or {}).get('options') or []
    return hajime.lesson_label(attribute, SimpleNamespace(sp=args.get('sp')), options)


def _run_cultivation_steps(rt, mode, log):
    while True:
        try:
            steps = rt.run(until=lambda: getattr(rt, 'finished', False))
            if not getattr(rt, 'finished', False):
                raise ResumeBlocked('培育尚未交回结算结果')
            return steps
        except DeviceUnavailable as error:
            rotation = getattr(error, 'maa_rotation_before_dispatch', None)
            if mode != 'main' or not rotation:
                raise
            # Keep the same runtime. Its next tick captures and classifies
            # the new orientation without repeating the rejected point.
            log(dict(event='hiro_maa_performance_rotated', before=rotation[0], after=rotation[1]))


def run_hiro_cultivation(device, read_ocr, *, mode, skin, difficulty=None, main_attr=None, enter=None,
                         play_exam, log, fallback=None, save_frame=None, retry=True,
                         opening_submitted=None, reward_policy='hiro', resume_saved=False, entered_save=False,
                         resume_exam_label=None, settled_finals_round=None, trace_root=None, review_hajime_deck=False,
                         final_rank=None, retry_hajime_lesson_opening=False, clock=time.monotonic, sleep=time.sleep,
                         nia_auditions=None, produce_policy=None):
    """Enter a mode and use its original handlers through settlement.

    The caller owns the confirmed opening and its AP receipt. An opening
    that reveals a live save returns 'resume' to use the same recovery path
    as a task launched in resume mode.
    """
    if mode not in ('qualify', 'main', 'hajime', 'nia'):
        raise ValueError('unknown Hiro cultivation mode')
    if reward_policy not in ('hiro', 'recommended'):
        raise ValueError('unknown cultivation reward policy')
    if mode == 'nia' and nia_auditions is None and hasattr(getattr(device, 'context', None), 'get_node_data'):
        from .nia_auditions import selected_nia_auditions

        nia_auditions = selected_nia_auditions(device.context)
    from agent.production.brain import plugin_gate
    from agent.production.state import finals_context
    from agent.production.runtime import nia_sample as nia
    from agent.production.contracts.trace import TraceWriter

    with ExitStack() as scope:
        directory = (scope.enter_context(TemporaryDirectory(prefix='gkh-hiro-')) if trace_root is None
                     else Path(trace_root) / mode)
        rt = scope.enter_context(hiro_maa_route(device, read_ocr, clock=clock, sleep=sleep))
        if hasattr(device, 'last_dispatch') and not hasattr(device, 'route_receipts'):
            from .cultivation_dispatch import RouteReceipts

            # Direct Produce nodes have no product report. Keep the same
            # in-session protection across title recovery, without a new file.
            device.route_receipts = RouteReceipts(device, {}, lambda: None)
        scope.enter_context(_hiro_diagnostics(log))
        scope.enter_context(_hiro_title_loading(date, nia, rt))
        trace = _Trace(directory, mode, log, save_frame)
        trace.r1_recorded = mode == 'main' and settled_finals_round in (1, 2)
        if trace_root is not None:
            # Reuse steps, finals context and exam memory when
            # a new Maa task resumes this cultivation. Keep screenshots on the
            # existing Maa capture sink, which observes the user's settings.
            writer = TraceWriter(Path(trace_root), mode)
            scope.callback(writer.close)
            trace.writer, trace.seq = writer, writer.seq
            trace.native_position = Path(directory) / 'native-exam.json'
            trace.produce_run_id = getattr(device, 'produce_run_id', None)
        # The interval simulator imports the dictionary itself. Isolate
        # runs without detaching that reference from the R1 recorder.
        context = finals_context.CONTEXT
        scope.callback(context.update, context.copy())
        scope.callback(context.clear)
        context.clear()
        scope.enter_context(_hiro_captures(trace))
        scope.enter_context(_hiro_reward_drink_button())
        scope.enter_context(_hiro_card_changes())
        scope.enter_context(_hiro_memory_indexes())
        # Keep the task's cultivation policy and retry ownership inside Maa.
        advisor = current_campaign() if mode in ('qualify', 'main') else None
        if advisor is not None:
            from agent.route.chinai77_execution import guidance, card_dialogs

            advisor.begin_segment(mode, trace=trace)
            scope.enter_context(card_dialogs(advisor))
            scope.enter_context(guidance(advisor))
        trace.produce_session = scope.enter_context(plugin_gate.bind(
            produce_decide=advisor.produce_decide if advisor else None, policy=produce_policy))
        resolve_main_attr = main_attr if callable(main_attr) else None
        starting_attr = resolve_main_attr() if resolve_main_attr else main_attr
        _, core = _new_runtime(rt, trace, mode=mode, difficulty=difficulty, skin=skin, main_attr=starting_attr,
                              play_exam=play_exam, fallback=fallback, log=log, retry=retry, reward_policy=reward_policy,
                              resume_exam_label=resume_exam_label, opening_submitted=opening_submitted,
                              review_hajime_deck=review_hajime_deck, final_rank=final_rank, nia_auditions=nia_auditions)
        # The final score can be the last buffered observation, with no next decision.
        def flush_observations():
            try:
                rt.session.flush()
            except Exception as error:
                logging.getLogger(__name__).warning('结束前补写观察失败：%s', error)

        scope.callback(flush_observations)
        if advisor is not None:
            from .chinai77_briefing import observe_briefing

            rt.classify = observe_briefing(rt.classify, advisor)
        started = enter is None
        resuming_after_title = False
        while True:
            try:
                if resuming_after_title:
                    recover_cultivation_title(rt)
                should_resume = started
                if not started:
                    should_resume = enter(rt) == 'resume'
                    if advisor is not None and not should_resume:
                        # Legacy campaigns may not have a separate roster preflight.
                        advisor.reconcile_initial_item()
                    # The decider receives main_attr before opening builds the formation.
                    if resolve_main_attr and (attribute := resolve_main_attr()) is not None:
                        core.main_attr = core.deciders.main_attr = attribute
                        state = core.s.state
                        core.s.state = replace(state, produce=dict(state.produce or {}, main_attr=attribute))
                    if should_resume:
                        resume_saved = True
                    started = True
                if should_resume:
                    from agent.production.runtime.memory_settlement import current

                    if (target := current(rt)) and target.active:
                        from .cultivation_dispatch import finish_segment

                        if finish_segment(rt):
                            return rt.screen.frame
                    position = getattr(trace, 'native_position', None)
                    from_saved = (resume_saved and not resuming_after_title
                                  or bool(resuming_after_title and position is not None and position.is_file()))
                    if mode in ('main', 'qualify') and (from_saved or resume_saved or resuming_after_title):
                        rt.gkh_hif_resumed_segment = True
                    resumed_exam = from_saved and _resume_native_exam_page(rt, trace, device)
                    resumed_interval = False
                    if from_saved and mode == 'main' and advisor is not None and not resumed_exam:
                        from agent.route.chinai77_execution import resume_interval_customization

                        resumed_interval = resume_interval_customization(rt, advisor)
                    if not resumed_exam and not resumed_interval and (resuming_after_title or not entered_save):
                        if mode == 'hajime' and _is_next_goal_talk(rt.screen.shot()):
                            # The current in-produce dialogue belongs to the original live loop.
                            opened = 'already'
                        else:
                            opened = (_resume_hiro_hif(rt) if mode in ('qualify', 'main') else finish.resume_produce(rt))
                        if from_saved and opened == 'resumed':
                            resumed_exam = _resume_native_exam_page(rt, trace, device)
                    if from_saved and not resumed_exam:
                        frame = rt.screen.shot()
                        scene = rt.classify(frame.img)
                        opening_lesson = None
                        if mode == 'hajime' and scene.name == 'PRACTICE':
                            opening_lesson = _resume_hajime_lesson_opening(trace, rt.session, frame.img, difficulty)
                            rt.gkh_resume_lesson_opening = opening_lesson
                        if retry_hajime_lesson_opening and opening_lesson is None:
                            raise ResumeBlocked('cultivation_hajime_resume_lesson_opening_unverified')
                        goal_dialogue = mode == 'hajime' and _is_next_goal_talk(frame)
                        rt.gkh_resume_exam = not goal_dialogue and (
                            scene.name in ('EXAM', 'HIF_EXAM', 'TOWER_EXAM', 'EXAM_CARD_MOVE', 'unknown')
                            or scene.name == 'PRACTICE' and position is not None and position.is_file())
                _run_cultivation_steps(rt, mode, log)
                return rt.screen.frame
            except date.DateChanged:
                # An interruption before the AP click may re-enter opening.
                # After a charged click, follow the same save.
                resuming_after_title = True
                if opening_submitted is not None:
                    started = started or opening_submitted()
            except date.DataLinkBlocked as error:
                raise ResumeBlocked(str(error)) from error
