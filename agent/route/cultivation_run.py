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
from agent.production.produce import hif
from agent.production.runtime import nav, loop, finish, hajime
from agent.production.loop.errors import ResumeBlocked
from agent.production.devices.base import DeviceError, DeviceUnavailable
from agent.live_decision.live_core.device import maa_route

from .chinai77 import shelf_scope, current_campaign
from .exam_deck import grid_upgrade_is_ambiguous
from .exam_handoff import recover_cultivation_title
from .cultivation_store import Purchase, IntervalExecution
from .chinai77_execution import ChinaiPages
from .cultivation_trials import NiaTrial, HajimeTrial
from .cultivation_session import RouteSession, RouteDeciders, SegmentRecorder, _mark_deck_pending


def _capture_sink(log):
    import cv2

    from agent.utils.local_data import LocalDataError, get_runtime_store, get_runtime_config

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
    """Handle both a single configured name and the expanded Maa descriptors."""
    targets = (context.get_node_data(name) or {}).get('next', ())
    if isinstance(targets, str):
        return (targets,)
    return tuple(target['name'] if isinstance(target, dict) else target for target in targets)


def selected_reward_policy(context):
    settings = (context.get_node_data('ProduceHiroRewardSettings') or {}).get('attach') or {}
    policy = settings.get('policy', 'hiro')
    if policy not in ('hiro', 'recommended'):
        raise ValueError('unknown cultivation reward policy')
    return policy


def selected_cultivation_policy(context, *, idol, arena):
    from agent.production.brain.cultivation_policy import build_cultivation_policy

    fields = dict((context.get_node_data('ProduceHiroRewardSettings') or {}).get('attach') or {})
    if fields.get('preset') == 'online':
        state = (context.get_node_data('ProduceHifOnlineSettings') or {}).get('attach') or {}
        fields['tuning'] = state.get('tuning')
    if fields.get('preset') == 'custom':
        outing = (context.get_node_data('ProduceHifPostExamOuting') or {}).get('attach') or {}
        fields['post_exam_outing'] = outing.get('enabled', True)
        for node, key in (('ProduceHifRouteOrder', 'route_order'), ('ProduceHifCardRule', 'cards'),
                          ('ProduceHifCardOrder', 'card_order'), ('ProduceHifIntervalRule', 'resources'),
                          ('ProduceHifScheduleSource', 'schedule'), ('ProduceHifValuation', 'valuation')):
            settings = (context.get_node_data(node) or {}).get('attach') or {}
            if key in settings:
                fields[key] = settings[key]
    return build_cultivation_policy(fields, idol=idol, arena=arena)


def selected_hajime_final_rank(context, mode):
    if mode != 'hajime':
        return None
    settings = (context.get_node_data('ProduceHajimeFinalRankSettings') or {}).get('attach') or {}
    rank = settings.get('rank')
    if rank is not None and (type(rank) is not int or rank != 1):
        raise ValueError('cultivation_hajime_final_rank_invalid')
    return rank


def _is_title_loading(date, nia, rt=None):
    return date.title_loading(rt, connecting=nia._connecting)


class _Diagnostics(logging.Handler):
    def __init__(self, log):
        super().__init__()
        self._log = log

    def emit(self, record):
        self._log(dict(event='hiro_runtime_diagnostic', source=record.name,
                       level=record.levelname, message=record.getMessage()))


@contextmanager
def _route_diagnostics(log):
    logger = logging.getLogger('agent.production')
    handler = _Diagnostics(log)
    propagate = logger.propagate
    logger.addHandler(handler)
    logger.propagate = False
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.propagate = propagate


@contextmanager
def _route_captures(trace):
    """Maa owns the capture policy and resets calibration state between segments."""
    from agent.production.produce import ops, card_ops
    from agent.live_decision.live_core.timing import schedule_scope

    with ops.capture_scope(trace), card_ops.segment_scope(), schedule_scope():
        yield


@contextmanager
def _record_card_changes():
    from agent.production.vision import deck
    from agent.production.produce import card_ops
    from agent.production.loop.events import exchange_scope

    # Locate the reward candidates with the same A/M letters used for tapping.
    # Ordinary deck pages retain their existing A/M/T reader.
    with exchange_scope(), deck.readers(change_marks=card_ops.find_card_marks):
        yield


@contextmanager
def _reward_drink_button():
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
def _memory_indexes():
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
    from agent.production.runtime.retry_handoff import failed_header

    image = device.screenshot()
    texts = screen_texts(image)
    if not failed_header(texts):
        return False
    button = next((t for t in texts if button_text(t.text, '再挑戦') and t.rect.center.y > 900), None)
    if button is None or (mode == 'nia' and not core.retry_allowed()):
        return False
    if mode == 'nia':
        if core._offer_retry(label, image, button, texts):
            return core._handoff_in_exam
        if fresh := core._handoff_page:
            button, texts = fresh.button, fresh.texts
            if button is None or (fresh.fields.get('retry') or {}).get('left') == 0:
                return False
        kind = core._click_retry(label, button, texts, require_cost=True)
    else:
        kind = core._click_retry(label, button, texts)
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


def _resume_hif_save(rt):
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


def _route_deciders(core, mode, reward_policy, profile, **options):
    return RouteDeciders(core, mode, reward_policy, profile, **options)


def _purchase_runner(rt, runner):
    return partial(Purchase, rt, runner)


def _interval_execution(rt, execute, *, runner=None):
    return IntervalExecution(rt, execute, runner=runner)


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
        from .hif_exam import read_qualifier_result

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


class _RoutePages(ChinaiPages):
    """An adapter over one mode core, one existing Session and its real receipts."""

    def __init__(self, rt, *, skin, main_attr, play_exam, log, retry, reward_policy,
                 resume_exam_label, opening_submitted, review_hajime_deck, produce_id):
        self.rt, self.log, self.skin = rt, log, skin
        self.idol_id = skin.replace('i_card-skin-', 'i_card-', 1)
        self.mode = rt.session.segment
        self.route_receipts = rt.session.receipts
        self.play_exam, self.retry, self.reward_policy = play_exam, retry, reward_policy
        self.resume_exam_label, self.opening_submitted = resume_exam_label, opening_submitted
        self.review_hajime_deck = review_hajime_deck
        self._hajime_review_generation = None
        self._arena_training = rt.session.arena
        self._allow_guess_upgrades = self._arena_training is None and not (self.mode == 'hajime' and review_hajime_deck)
        self.failed_exam = self.recorded_trial_result = self.qualifier_result = None
        self.qualifier_next = False
        device = getattr(rt, 'raw_device', None)
        self.accept_defeat = self.mode in ('qualify', 'main') and getattr(device, 'accept_hif_defeat', False) is True
        recorder = SegmentRecorder(rt.session, log, getattr(device, 'previous_final', None))
        super().__init__(scenario='main' if self.mode == 'main' else 'qualify', idol=skin,
                         session=rt.session, recorder=recorder, main_attr=main_attr, produce_id=produce_id)

    def checkpoint_label(self):
        position = getattr(self.s.trace, 'native_position', None)
        if not (getattr(self.rt, 'gkh_resume_exam', False) and position is not None and position.is_file()):
            return None
        # The exam callback still verifies the checkpoint against the current page.
        label = json.loads(position.read_bytes())['label']
        if label in ('r1', 'r2') or label.startswith('qualify-'):
            from .hif_exam import require_hif_segment

            require_hif_segment(self.mode, 'main' if label in ('r1', 'r2') else 'qualify')
        elif not label.startswith(f'{self.mode}-'):
            raise ResumeBlocked('cultivation_exam_segment_mismatch')
        return label

    def battle(self, label, ended):
        self.failed_exam = self.qualifier_result = None
        self.qualifier_next = False
        self.recorded_trial_result = None
        self.s.trace.open_exam = label
        result = self.play_exam(self.rt, label, self.s, ended)
        if result is None:
            raise ResumeBlocked('Maa exam returned without a settlement')
        self.s.trace.open_exam = None
        actual = self.s.state.exam_session.label or label
        if self.mode == 'qualify' and actual.startswith('qualify-'):
            self.qualifier_result = (actual, result.score, getattr(result, 'failed', False))
            if self.route_receipts:
                self.route_receipts.returned_qualifier(actual, result)
        if self.mode == 'nia' or self.mode == 'hajime' and not label.startswith('hajime-lesson'):
            self.recorded_trial_result = (label, result.rank, result.score)
        if getattr(result, 'failed', False):
            if self.mode == 'qualify':
                self.failed_exam = self.s.state.exam_session.label or label
            elif self.mode == 'nia' or result.score is None:
                self.failed_exam = label
        elif self.mode == 'nia':
            self.finish_nia_attempt()
        return result

    def _seed_idol_item(self):
        # ProduceHistory first restores the previous segment. Only track
        # an initial item inferred by this call, never a restored copy.
        advisor = current_campaign() if self.mode in ('qualify', 'main') else None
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
        return _route_deciders(self, self.mode, self.reward_policy, profile, **kwargs)

    def _act(self, commit, action, *, page_before, **options):
        receipts = self.route_receipts
        if receipts is None or page_before not in ('ACTION_SELECT', 'STUDY', 'OUTING', 'EVENT_CHOICE', 'SELECT_CARD'):
            return super()._act(commit, action, page_before=page_before, **options)

        chosen = getattr(self, 'last_action_choice', None) if page_before == 'ACTION_SELECT' else None
        if receipts.pending and not receipts.can_replace_cancelled(chosen):
            return super()._act(lambda: False, action, page_before=page_before, **options)

        if page_before == 'SELECT_CARD':
            def next_offer():
                frame = self.rt.screen.frame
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

    def _pick_index(self, d, n, fallback):
        advisor = current_campaign()
        if getattr(advisor, 'strict', False) and d.action.kind is not contracts.ActionKind.ACTIVATE_EFFECT:
            advisor.blocked('SELECT_CARD', '未完成原选择，不替换为领取')
        return super()._pick_index(d, n, fallback)

    def on_exam_entered(self, ctx=None):
        from .cultivation_dispatch import play_audition

        return play_audition(self, self.rt, ctx, self.battle)

    def on_action_select(self, ctx=None):
        try:
            return super().on_action_select(ctx)
        except hif.PageLeft:
            return loop.STAY

    def _shop_executor(self):
        from agent.production.produce import shop

        advisor = current_campaign()
        execute = partial(super()._shop_executor(), runner=_purchase_runner(self.rt, shop.Run))
        if not getattr(advisor, 'strict', False):
            return execute
        from .chinai77_strict import shop_action
        return shop_action(advisor, 'CONSULT', execute)

    def on_consult(self, ctx):
        if (advisor := current_campaign()) is None:
            return super().on_consult(ctx)
        with shelf_scope(advisor, 'CONSULT'):
            return super().on_consult(ctx)

    def _review_deck(self, **kwargs):
        if self.mode != 'nia' and not (self.mode == 'hajime' and self.review_hajime_deck):
            return super()._review_deck(**kwargs)
        self.s.set_verified_deck(None)
        if self.mode == 'hajime':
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
        if self._arena_training and self._arena_training.plan.goals and (
                not self._arena_training.state.get('reviewed') or self._arena_training.state.get('uncertain_deck')
                or self._reviewed_at_exam != self.exam_count):
            _mark_deck_pending(self.s.state)
        if (advisor := current_campaign()) is not None:
            from agent.production.vision import deck

            from .exam_deck import exam_deck_card_reader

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
        if self.mode != 'nia' and not (self.mode == 'hajime' and self.review_hajime_deck):
            return super()._maybe_review_deck()

        if self.mode == 'hajime':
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
            with self.s.trace.private_review() if self.mode == 'hajime' else nullcontext():
                super()._maybe_review_deck()
        finally:
            self.s._review_complete = False
        if self.s._review_certificate is not None:
            self.s.set_verified_deck(self.s._review_certificate)

    def _interval_loop(self, *args, hp_target, execute, **kwargs):
        from agent.production.produce import interval

        advisor = current_campaign()
        if advisor is not None:
            advisor.interval_end = False

        def target(max_hp):
            if advisor is not None and advisor.interval_end:
                # The menu has already budgeted healing explicitly. Do not
                # spend the remaining P again in the normal shop cleanup.
                return 0
            if (getattr(self.deciders, 'interval_target_hp', None) is not None
                    or getattr(self.profile, 'interval_hp_target', None)):
                return hp_target(max_hp)
            if not self.s.state.page_fields.get('interval'):
                return max_hp  # The unread-shelf rule asks for a full recovery.
            # The ordinary decider takes its budget and recovery target from the character rule.
            from agent.production.state.knowledge import interval_hp_target

            return interval_hp_target(getattr(self.profile, 'idol_id', None), max_hp)

        visit = _interval_execution(self.rt, execute, runner=_purchase_runner(self.rt, interval.Run))
        if getattr(advisor, 'strict', False):
            from .chinai77_strict import shop_action

            visit = shop_action(advisor, 'HIF_ROUND_INTERVAL', visit)
        return super()._interval_loop(*args, hp_target=target, execute=visit, **kwargs)

    def on_hif_round_interval(self, ctx=None):
        if (advisor := current_campaign()) is None:
            return super().on_hif_round_interval(ctx)
        with shelf_scope(advisor, 'HIF_ROUND_INTERVAL'):
            return super().on_hif_round_interval(ctx)

    def _manual_result(self, label, page):
        fields = page.fields
        failed = page.kind == 'failed'
        score, rank = fields.get('score'), fields.get('rank')
        if self.mode == 'qualify' and f"qualify-{fields.get('exam')}" == label:
            produce = 'produce-007'
            self.qualifier_result = label, score, failed
            self.qualifier_next = False
            self.failed_exam = label if failed else None
            if self.route_receipts:
                self.route_receipts.returned_qualifier(label, SimpleNamespace(rank=rank, score=score, failed=failed))
        elif self.mode == 'nia':
            produce = self.produce_id
            actual, basis = self._result_label()
            if not failed:
                self.finish_nia_attempt()
            if actual != label or basis.startswith('画面读不到场次'):
                return
            self.recorded_trial_result = label, rank, score
        elif self.mode == 'main':
            from agent.live_decision.live_core.finals import observed_finals_round_score

            # The cumulative ranking score is not the score for this exam.
            reading = observed_finals_round_score(fields, int(label[-1]))
            if reading is None:
                return
            from .hif_exam import record_hif_result

            record_hif_result(self, page.image, label, self.seen, fields)
            produce, score = 'produce-008', reading['score']
        else:
            return
        self.log(dict(event='cultivation_exam_result', produce=produce,
                 idol=self.idol_id, label=label,
                 rank=rank, score=score, failed=failed, algorithm=None, result_source='manual-retry'))

    def retry_allowed(self):
        return self.retry and super().retry_allowed()

    def _finals_retry(self, image, label, *, page=None):
        if not self.retry or self.mode == 'qualify':
            return False
        if self.mode != 'main':
            return super()._finals_retry(image, label, page=page)
        self._retry_comm_error = False
        start = len(self.s.notes)
        restarted = super()._finals_retry(image, label, page=page)
        if self._retry_comm_error:
            self._retry_interrupted = True
        # A confirmed or covered charge can precede the next traceable page.
        if getattr(self.s.trace, 'native_position', None) is not None and any(
                '使用再挑戦' in note and label in note for note in self.s.notes[start:]):
            frame = getattr(self.rt.screen, 'frame', None)
            self.s.record(self.s.observe(scene='unknown', area='unknown', img=getattr(frame, 'img', None),
                                         fields=False, save_frame=False))
        return restarted

    def _end_produce_blocked(self, label, img):
        # Only reached for the game's end button. Keep free retries,
        # the gap policy and the price/dispatch checks upstream of it.
        if self.accept_defeat:
            if self.route_receipts and (self.route_receipts.pending or {}).get('phase') == 'retrying':
                return '再挑战已提交，尚未确认结果。'
            return None
        return super()._end_produce_blocked(label, img)

    def _retries_so_far(self, label):
        if getattr(self.s.trace, 'native_position', None) is not None:
            # The formal Produce trace keeps the notes across Maa restarts.
            return super()._retries_so_far(label)
        # The direct exam callback has no steps.jsonl after its notes are consumed.
        return self.s.trace.exam_retries.get(label, 0)

    def _retry_if_failed(self, label, **kwargs):
        if self.mode == 'nia' and label == self.failed_exam:
            self.failed_exam = None
            self._retry_interrupted = self._retry_comm_error = False
            if self.retry and _retry_visible_failure(self, label, self.mode):
                return True
            if not (self._retry_interrupted or self._retry_comm_error):
                self.finish_nia_attempt()
            return False
        if self.retry and label == self.failed_exam:
            self.failed_exam = None
            if self.mode == 'hajime':
                return _retry_visible_failure(self, label, self.mode)
            if self.mode == 'qualify' and label.startswith('qualify-'):
                from agent.production.vision.hif import is_hif_result

                from .hif_exam import read_qualifier_result

                def same_result(image):
                    if is_hif_result(image):
                        return True
                    result = read_qualifier_result(image, title_only=True)
                    return result is not None and not result['passed'] and f"qualify-{result['exam']}" == label

                return super()._retry_if_failed(label, is_result=same_result, **kwargs)
        return self.retry and super()._retry_if_failed(label, **kwargs)

    def _click_retry(self, label, button, texts, **kwargs):
        receipts = self.route_receipts
        if self.mode == 'hajime' and self.final_rank is not None and label == hajime.FINAL_LABEL:
            # Retrying a passing result may use a ticket. Verify the cost in the live confirmation.
            kwargs['require_cost'] = True
        if self.mode == 'qualify' and receipts and receipts.pending and receipts.pending['page'] == 'HIF_EXAM_RESULT':
            # Remember the attempt *before* its potentially charged approval.
            # Only an observed restart may release this result for a new exam.
            row = receipts.pending
            if row.get('phase') != 'returned':
                raise ResumeBlocked('选拔再挑战动作尚未核实')
            row['phase'] = 'retrying'
            receipts.persist()
            before = self.rt.raw_device.last_dispatch
            kind = super()._click_retry(label, button, texts, **kwargs)
            if 'retry_kind' in (receipts.pending or {}):
                # The confirmation already owns its dispatch. A network
                # error after that click cannot make the result reusable.
                return kind
            if kind is None:
                row['phase'] = 'returned'
                receipts.persist()
            else:
                after = self.rt.raw_device.last_dispatch
                receipts.accept(row, before, getattr(after, 'point', ()))
            return kind
        if self.mode == 'main' and receipts and (receipts.pending or {}).get('phase') == 'retrying':
            self._retry_interrupted = True
            return None
        kind = super()._click_retry(label, button, texts, **kwargs)
        if self.mode == 'hajime' and kind is not None and not self._retry_took_effect(label):
            return None
        return kind

    def _retry_took_effect(self, label, **kwargs):
        receipts = self.route_receipts
        restarted = super()._retry_took_effect(label, **kwargs)
        row = receipts.pending if receipts else None
        if row and row.get('phase') == 'retrying' and row.get('label') == label:
            if self.mode == 'main' and (restarted or not self._retry_interrupted or self._retry_title_reset):
                receipts.clear()
            elif not restarted and not self._retry_comm_error and 'retry_kind' in row:
                # A persistent covering dialog can already occupy the
                # original budget. Never count that attempt again on resume.
                row.pop('retry_kind')
                receipts.persist()
        return restarted


class _HajimeRun(_RoutePages, HajimeTrial):
    """Final ranking and practice use the same trial history as ordinary retries."""


class _NiaRun(_RoutePages, NiaTrial):
    """Sales, auditions and their persisted tier belong to one segment."""


class _HifRun(_RoutePages, hif.HifCore):
    def configure_pages(self):
        from .hif_exam import HifRanking
        from .card_reward_reader import hif_reward_options

        rt = self.rt
        classify = getattr(rt, 'classify', None)
        self.rankings = classify if isinstance(classify, HifRanking) else HifRanking(classify)
        if classify is not None:
            rt.classify = self.rankings
        self.seen = set()
        self.reward_reader = hif_reward_options(self.skin)
        if self.mode == 'qualify':
            self._restore_qualifier()
            rt.handlers['HIF_EXAM_RESULT'] = self.on_qualifier_result
        else:
            rt.handlers['HIF_EXAM_RESULT'] = lambda *_: loop.STAY
            self._record_ranking = rt.handlers.get('HIF_FINALS_RANKING')
            if self._record_ranking is not None:
                rt.handlers['HIF_FINALS_RANKING'] = self.record_final
        if self.accept_defeat or self.mode == 'main' and self.retry_cap() == 0:
            # Route only this specific end button through the receipt owner below.
            from agent.production.runtime.interrupts import retry_end_confirm

            rt.interrupts = tuple(_route_end_prompt if fn is retry_end_confirm else fn for fn in rt.interrupts)
        return self.advance_hif

    def _restore_qualifier(self):
        pending = self.route_receipts.pending if self.route_receipts else None
        if pending and pending['page'] == 'HIF_EXAM_RESULT':
            self.qualifier_result = pending['label'], pending['score'], pending['failed']
            self.qualifier_next = pending.get('phase') != 'returned'
            if pending['failed']:
                self.failed_exam = pending['label']
                if pending.get('ending') and pending.get('sdk_success') is True:
                    self.log(dict(event='exam_failed', exam=pending['label'], restored=True))

    def _battle_label(self, context):
        from .hif_exam import hif_battle_label

        label = self.checkpoint_label()
        if label is not None:
            self.exam_count = int(label[-1]) if label in ('r1', 'r2') else int(label.rsplit('-', 1)[1])
            return label
        if (self.mode == 'main' and getattr(self.rt, 'gkh_resume_exam', False)
                and self.resume_exam_label in ('r1', 'r2')):
            self.exam_count = int(self.resume_exam_label[-1])
            return self.resume_exam_label
        return hif_battle_label(self, self.rt, opening_submitted=self.opening_submitted)

    def _ranking(self, image):
        return self.rankings.page(image)

    def on_select_card(self, ctx=None):
        if self.reward_reader is None:
            return super().on_select_card(ctx)
        # This reader is only for the visible three-card Produce reward.
        # Battle moves, upgrades, removals and deck review use their own readers.
        from agent.production.vision import extract

        with extract.readers(select_card_options=self.reward_reader):
            return super().on_select_card(ctx)

    def _finish_exam(self, label):
        if self.mode != 'qualify' or not label.startswith('qualify-'):
            return super()._finish_exam(label)
        # The result handler owns the current Next sequence and its receipt.
        self.rec.log('exam_end', exam=label)
        self.on_qualifier_result(self.rt, self.rt.screen.shot(), None)

    def on_finals_ranking(self, ctx=None):
        if self.mode == 'main':
            from .hif_exam import advance_ranking

            return advance_ranking(self, self.rt, self.seen)
        return super().on_finals_ranking(ctx)

    def on_qualifier_result(self, runtime, frame, hit):
        from agent.live_decision.live_core.finals import qualifier_result as visible_result

        from .hif_exam import read_qualifier_result

        receipts = self.route_receipts
        # A known native checkpoint belongs to the existing exam recovery.
        position = getattr(self.s.trace, 'native_position', None)
        if self.qualifier_next or position is not None and position.is_file():
            return loop.STAY
        observed = visible_result(hit.fields or {}) if hit is not None else None
        result = observed or read_qualifier_result(frame.img)
        if result is None or self.qualifier_result is None:
            return loop.STAY
        label, score, failed = self.qualifier_result
        rank = (receipts.pending or {}).get('rank') if receipts else None

        def matches(row):
            return (row is not None and f"qualify-{row['exam']}" == label
                    and (rank is None or row.get('rank') in (None, rank))
                    and (score is None or row['score'] == score) and row['passed'] is (not failed))

        if not matches(result):
            return loop.STAY
        self.s.state.exam_session.label = label
        self.exam_count = int(label[-1])
        if failed:
            self._retry_interrupted = self._retry_comm_error = False
            if self._retry_if_failed(label):
                self.qualifier_result = None
                if receipts:
                    receipts.clear()
                return loop.DONE
            if (self._retry_interrupted or self._retry_comm_error
                    or receipts and (receipts.pending or {}).get('phase') == 'retrying'):
                return loop.STAY
            frame = runtime.screen.shot()
            if not matches(read_qualifier_result(frame.img)):
                return loop.STAY
        button = nav.find(frame, 'Common.ButtonNext')
        ending = button is None and failed
        if ending:
            button = nav.find(frame, 'InProduce.TextRechallengeEndProduce')
            if button is not None and (why := self._end_produce_blocked(label, frame.img)):
                self._stop('HIF_EXAM_RESULT', why)
        if button is None:
            return loop.STAY
        self.qualifier_next = True
        if receipts:
            target = getattr(button.rect, 'center', None) or getattr(button, 'center', None)
            try:
                receipts.submit(self.s, 'HIF_EXAM_RESULT', lambda: nav.tap_match(runtime, button),
                                point=target, ending=ending)
            finally:
                self.qualifier_next = (receipts.pending or {}).get('phase') != 'returned'
        else:
            nav.tap_match(runtime, button)
        if ending:
            self.rec.log('exam_failed', exam=label)
            self.s.note(f'{label} 未通过，已选择结束培育')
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

    def record_final(self, runtime, frame, hit):
        fields = hit.fields or {}
        number = fields.get('round_result') or fields.get('finals_round')
        if fields.get('kind') in ('round_result', 'final') and number in (1, 2):
            from .hif_exam import record_hif_result

            record_hif_result(self, frame.img, f'r{number}', self.seen, fields)
        return self._record_ranking(runtime, frame, hit)

    def advance_hif(self, runtime, frame, hit):
        from agent.production.vision import pages
        from agent.production.runtime import play, opening

        from .hif_exam import read_ranking_page, record_hif_result

        receipts = self.route_receipts
        if hit.name == 'unknown':
            _reject_hif_scenario_selection(frame)
        # A resume dialog can hide either finals opening step during the
        # campaign's initial check. Apply that check to the uncovered page
        # before the ordinary unknown-page advance can tap the corner.
        if (self.mode == 'main' and hit.name in ('unknown', 'HIF_FINALS_START')
                and getattr(runtime, 'gkh_hif_resumed_segment', False)
                and self.opening_submitted and self.opening_submitted()
                and opening.on_finals_page(frame)):
            raise ResumeBlocked('本战开始已提交，仍显示开局页面。')
        if (self.mode == 'main' or self.accept_defeat) and hit.name == 'DIALOG' and (
                button := _hif_defeat_exit_button(frame)) is not None:
            if self.rec.defeat_exit_submitted:
                return False
            label = self.s.state.exam_session.label
            if self.mode == 'main':
                result = read_ranking_page(frame.img, pages._texts(frame.img))
                label = label if label in ('r1', 'r2') else None
                if result.get('kind') == 'round_result' and result.get('round_result') in (1, 2):
                    label = f"r{result['round_result']}"
                elif result.get('kind') == 'final' and (result.get('outcome') or result.get('round_score') is not None):
                    label = 'r2'
                if label == 'r2' and result.get('kind') == 'final' and result.get('score') is not None:
                    from .hif_exam import covered_final_score

                    if saved := covered_final_score(self.rec.previous_final, result):
                        self.rec.log(**saved)
                    else:
                        record_hif_result(self, frame.img, label, self.seen, result)
            elif self.qualifier_result:
                label = self.qualifier_result[0]
            if why := self._end_produce_blocked(label or self.mode, frame.img):
                if self._declined_why(label):
                    self._stop('HIF_EXAM_RESULT', why, tail=hif.STOP_TAIL_WAIT)
                self._stop('HIF_EXAM_RESULT', why)
            if self.mode == 'qualify' and receipts and receipts.pending:
                pending = receipts.pending
                if pending.get('ending'):
                    return False
                if pending.get('phase') == 'returned':
                    receipts.submit(self.s, 'HIF_EXAM_RESULT', lambda: nav.tap_match(runtime, button),
                                    point=button.rect.center, ending=True)
                else:
                    # Next was already acknowledged. The dialog is its successor.
                    if pending.get('phase') != 'advancing' or pending.get('sdk_success') is not True:
                        return False
                    before = receipts.device.last_dispatch
                    nav.tap_match(runtime, button)
                    pending['ending'] = True
                    receipts.accept(pending, before, button.rect.center)
            else:
                nav.tap_match(runtime, button)
            self.rec.log('exam_failed', exam=label)
            if self.accept_defeat or self.retry_cap() == 0:
                # As in HifCore's exam exit, let the confirmation slide
                # away before the generic interrupt reads its fading text.
                hif.ops.wait_change(frame.img, roi=button.rect.xywh, timeout=hif.EXAM_END_SETTLE, use_signature=False)
                hif.ops.wait_stable(timeout=hif.EXAM_END_SETTLE)
            return True
        return play.advance(runtime, frame, hit)


def _route_end_prompt(frame, runtime):
    from agent.production.runtime.interrupts import retry_end_confirm

    if frame.has_dialog and _hif_defeat_exit_button(frame) is not None:
        return None
    return retry_end_confirm(frame, runtime)


def _new_runtime(rt, trace, *, mode, difficulty, skin, main_attr, play_exam, fallback, log, retry, reward_policy,
                 resume_exam_label=None, opening_submitted=None, review_hajime_deck=False, final_rank=None,
                 nia_auditions=None):
    """Bind one mode to its existing device, journal and receipt owner."""
    from agent.production.runtime import play
    from agent.production.runtime import nia_sample as nia
    from agent.production.loop.landscape import LandscapeGuard

    from .cultivation_dispatch import page_actions, route_handlers

    device = getattr(rt, 'raw_device', None)
    is_hif = mode in ('qualify', 'main')
    rt.session = RouteSession(trace, mode=mode, clock=rt.clock, sleep=rt.sleep,
                              receipts=getattr(device, 'route_receipts', None),
                              arena=getattr(device, 'arena_training', None) if is_hif else None)
    core_type = {'hajime': _HajimeRun, 'nia': _NiaRun, 'qualify': _HifRun, 'main': _HifRun}[mode]
    produce_id = None
    if not is_hif:
        produce_id = (hajime.MODES if mode == 'hajime' else nia.MODES)[difficulty]
        nia.set_mode(rt.session, produce_id)
    core = core_type(rt, skin=skin, main_attr=main_attr, play_exam=play_exam, log=log, retry=retry,
                     reward_policy=reward_policy, resume_exam_label=resume_exam_label,
                     opening_submitted=opening_submitted, review_hajime_deck=review_hajime_deck, produce_id=produce_id)
    if main_attr in ('Vo', 'Da', 'Vi'):
        state = rt.session.state
        state.produce = {**(state.produce or {}), 'main_attr': main_attr}
    rt.handlers = page_actions(core, resume=_resume_hif_save if is_hif else None)
    rt.idle_stop_s = play.IDLE_STOP_S
    rt.landscape = LandscapeGuard(active=False)
    if is_hif:
        advance = core.configure_pages()
    else:
        if mode == 'hajime':
            core.final_rank = final_rank if retry else None
        else:
            core.nia_auditions, core.fallback = nia_auditions, fallback

        def sample(image, _hit):
            return trace.save_frame(trace.next_seq(), image)

        screenshots = trace.save is not None and getattr(trace.save, 'screenshots_enabled', True)
        sampler = partial(nia.Sampler, out=trace.dir, clock=rt.clock, nia=mode == 'nia',
                          save_frame=sample if screenshots else None)
        advance = core.configure_pages(sampler)
    rt.handlers = route_handlers(rt, core, trace, _resume_native_exam_page)
    rt.advance = partial(_advance_cultivation, advance)
    return core.battle, core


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
        from .hif_exam import read_qualifier_result

        result = read_qualifier_result(frame.img, title_only=True) is not None
    if hit.name == 'HIF_FINALS_RANKING' and label in ('r1', 'r2'):
        from .hif_exam import finals_round_score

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
            if mode not in ('qualify', 'main') or not rotation:
                raise
            # Keep the same runtime. Its next tick captures and classifies
            # the new orientation without repeating the rejected point.
            log(dict(event='hiro_maa_performance_rotated', before=rotation[0], after=rotation[1]))


def run_cultivation_segment(device, read_ocr, *, mode, skin, difficulty=None, main_attr=None, enter=None,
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
        raise ValueError('unknown cultivation mode')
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
        rt = scope.enter_context(maa_route(device, read_ocr, clock=clock, sleep=sleep))
        if hasattr(device, 'last_dispatch') and not hasattr(device, 'route_receipts'):
            from .cultivation_dispatch import RouteReceipts

            # Direct Produce nodes have no product report. Keep the same
            # in-session protection across title recovery, without a new file.
            device.route_receipts = RouteReceipts(device, {}, lambda: None)
        scope.enter_context(_route_diagnostics(log))
        scope.enter_context(_is_title_loading(date, nia, rt))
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
        scope.enter_context(_route_captures(trace))
        scope.enter_context(_reward_drink_button())
        scope.enter_context(_record_card_changes())
        scope.enter_context(_memory_indexes())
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
                            opened = (_resume_hif_save(rt) if mode in ('qualify', 'main') else finish.resume_produce(rt))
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
