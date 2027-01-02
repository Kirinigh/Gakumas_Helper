"""Segment-local handoff between the recognised Produce page and the Maa exam."""

import json
from functools import partial

from agent.production.loop.errors import ResumeBlocked

_CHOICES = {'INITIAL_CHOICE', 'STUDY', 'OUTING', 'NIA_SALES_EVENT'}
_NIA_MENUS = {'NIA_SALES_PLACE', 'NIA_SALES_EVENT', 'NIA_AUDITION_SELECT'}
_STORES = {'HIF_ROUND_INTERVAL', 'CONSULT'}
_EXAM = {'EXAM', 'HIF_EXAM', 'PRACTICE', 'EXAM_CARD_MOVE'}
_RESULTS = {'HIF_EXAM_RESULT', 'HAJIME_EXAM_RESULT', 'NIA_EXAM_RESULT', 'HIF_FINALS_RANKING'}


def _choices(fields):
    texts = [''.join((row.get('text') or '').split()) for row in fields.get('choices') or ()]
    return texts if all(texts) else []


def _reward_cards(fields):
    cards = fields.get('options') or fields.get('candidates') or ()
    result = []
    for card in cards:
        grade = card.get('upgrade')
        if grade is None and type(card.get('upgraded')) is bool:
            grade = int(card['upgraded'])
        result.append([card.get('card_id'), grade])
    return result


def _changed_offer(previous, current):
    """A newly legible slot is not a new offer. A changed known slot is."""
    if not previous or not current:
        return False
    if len(previous) != len(current):
        # In a partial row card positions can no longer be lined up reliably.
        known = {card_id for card_id, _ in previous}
        return None not in known and any(card_id and card_id not in known for card_id, _ in current)
    return any(first and second and (first != second or before is not None and after is not None and before != after)
               for (first, before), (second, after) in zip(previous, current, strict=True))


class RouteReceipts:
    """Only the existing Produce report owns the segment's outstanding inputs."""

    def __init__(self, device, report, persist):
        self.device, self.report, self.persist = device, report, persist
        self.reconsidering = None

    @property
    def pending(self):
        return self.report.get('route_pending')

    def clear(self):
        if self.report.pop('route_pending', None) is not None:
            self.persist()

    def returned_qualifier(self, label, result):
        # Keep only the unconsumed handoff in the existing result file.
        # A fresh task can land on either side of the Next click.
        self.report['route_pending'] = dict(segment='qualify', page='HIF_EXAM_RESULT', phase='returned',
                                            label=label, score=result.score, rank=result.rank,
                                            failed=getattr(result, 'failed', False))
        self.persist()

    def submit(self, session, page, perform, *, point=None, item=None, ending=False, manual=None, option=None, attr=None, retry=None):
        """Reserve the action in this save, then bind the actual SDK receipt to it."""
        from agent.production.devices import active

        previous = self.pending
        advancing = (not retry and page == 'HIF_EXAM_RESULT' and previous and previous['page'] == page
                     and previous.get('phase') == 'returned')
        confirming = (retry and previous and previous['page'] == page == 'HIF_EXAM_RESULT'
                      and previous.get('phase') == 'retrying' and previous.get('label') == retry[0]
                      and 'retry_kind' not in previous)
        replacing = page == 'ACTION_SELECT' and previous is not None and previous is self.reconsidering
        continuing = (previous is not None and previous is getattr(session, '_nia_menu_receipt', None)
                      and page == previous['page'])
        if previous and not (advancing or replacing or confirming or continuing):
            raise ResumeBlocked('上一笔培育操作仍待核实')
        fields = session.state.page_fields or {}
        page = 'INITIAL_CHOICE' if page == 'EVENT_CHOICE' else page
        row = dict(segment=session.trace.mode, page=page, step=(session.state.produce or {}).get('step'),
                   job_id=None, sdk_success=None)
        if retry:
            row = dict(previous or row, phase='retrying', label=retry[0], retry_kind=retry[1],
                       job_id=None, sdk_success=None)
        elif advancing:
            row = dict(previous, phase='advancing', ending=ending, job_id=None, sdk_success=None)
        if manual:
            row['manual'] = manual
        if option is not None:
            row['option'] = option
        if attr is not None:
            row['attr'] = attr
        if page == 'ACTION_SELECT':
            row['header'] = {key: fields[key] for key in ('exam_next', 'weeks_left', 'days_left')
                             if fields.get(key) is not None}
        if page in _CHOICES:
            row['choices'] = _choices(fields)
        if page == 'SELECT_CARD':
            row['offer'] = _reward_cards(fields)
        if item:
            row['item'] = {key: item[key] for key in ('center', 'index', 'card_id', 'drink_id', 'price', 'upgrade')
                           if key in item}
        self.report['route_pending'] = row
        self.persist()

        def not_sent():
            if previous:
                if confirming:
                    previous['phase'] = 'returned'
                self.report['route_pending'] = previous
                self.persist()
            else:
                self.clear()

        before = self.device.last_dispatch
        sent = []
        try:
            if (page == 'ACTION_SELECT' or page in _CHOICES) and active.active():
                with active.record_click(lambda *_: sent.append(self.device.last_dispatch)):
                    result = perform()
            else:
                result = perform()
        except BaseException:
            after = self.device.last_dispatch
            if after is not None and after is not before and after.status == 'not_sent':
                # A rejected later press does not undo earlier input in this action.
                if sent:
                    self.accept(row, before, point or sent[-1].point, receipt=sent[-1])
                else:
                    not_sent()
            elif after is not None and after is not before and after.status == 'succeeded':
                self.accept(row, before, point or after.point)
            raise
        after = self.device.last_dispatch
        if (page == 'SELECT_CARD' and result is False) or (not advancing and point is None and after is before):
            # Selection taps alone do not reserve an unclaimed reward on every later frame.
            not_sent()
        else:
            self.accept(row, before, point or getattr(after, 'point', ()))
            if page in _NIA_MENUS and not manual:
                # The current NiaPages owns ACT_WAIT_S and re-reads the visible option.
                # A restored session must never inherit permission to repeat an old start.
                session._nia_menu_receipt = row
        return result

    def cancel_action(self, runtime, option, point, *, reselect=False):
        """Keep the original day choice until a fresh menu confirms its cancellation."""
        row = self.pending
        # The interrupt has already observed this same dialog again after TAP_GAP_S.
        if 'cancel' in row and (not _acknowledged(row['cancel']) or row.get('option') != option):
            return False
        if (row['segment'] != runtime.session.trace.mode or row.get('option') != option
                or not _acknowledged(row)):
            # Legacy records lack the chosen button. The usual safe cancellation
            # is still available, but it cannot retire that action receipt.
            runtime.device.tap(*point)
            return True
        cancel = row['cancel'] = dict(job_id=None, sdk_success=None)
        if reselect:
            # A resumed rest/lesson prompt is cancelled to decide again, not to ban that option.
            cancel['reselect'] = True
        self.persist()
        before = self.device.last_dispatch
        runtime.device.tap(*point)
        after = self.device.last_dispatch
        if before is not None and after is not None and after.receipt_id == before.receipt_id:
            raise ResumeBlocked('行动取消仍是上一次点击的回执')
        self.accept(cancel, before, point)
        return True

    def can_replace_cancelled(self, choice):
        # A policy may still return its first choice or find the original icon.
        # Keep the cancelled pair across restarts until a different action is ready.
        row = self.reconsidering
        if not row or row is not self.pending or choice is None:
            return False
        return _different_choice(row, choice.option, choice.attr)

    def reward_changed(self, frame=None, fields=None):
        """Compare the original offer with this frame, including a same-page successor."""
        from agent.production.vision import extract as vision_extract

        row = self.pending
        if not row or row['page'] != 'SELECT_CARD':
            return False
        if not fields or not (fields.get('options') or fields.get('candidates')):
            if frame is None:
                return False
            fields, _ = vision_extract.extract('SELECT_CARD', frame.img)
        return _changed_offer(row.get('offer'), _reward_cards(fields or {}))

    @staticmethod
    def _review_store_card(session, row, *, on_return=False):
        if (row.get('item') or {}).get('drink_id'):
            return
        from .chinai77 import current_campaign
        from .cultivation_run import _mark_deck_pending

        _mark_deck_pending(session.state)
        advisor = current_campaign()
        # A resumed sale can already show 交換済 before entering the shop handler.
        if getattr(advisor, 'strict', False) and (on_return or advisor.shelf == row['page']):
            advisor.store_review = row

    def release_store(self, session, page):
        """Give the unconfirmed slot to Hiro's visit-local exclusion list, never to the ledger."""
        row = self.pending
        if not row or row['page'] != page or page not in _STORES:
            return None
        item = row.get('item') or {}
        self._review_store_card(session, row)
        session.note(f"{page} 第 {item.get('index')} 格交换结果未知，保留原派发 {row.get('job_id')}，不重复购买")
        self.clear()
        return item.get('index')

    def awaiting(self, session, frame, hit):
        """A title, login or transient frame is never proof of a transaction."""
        from agent.production.produce import hif as produce_hif

        row = self.pending
        if not row:
            return False
        if row.get('manual'):
            raise ResumeBlocked('未确认 NIA 试镜手动接管已结束')
        if hit.name == 'home':
            return False
        if row['segment'] != session.trace.mode:
            raise ResumeBlocked('上一段培育操作尚未核实')
        if row.get('phase') == 'retrying' and hit.name in _RESULTS:
            return True  # A fading result can alternate between the ranking and result classifiers.
        if row['page'] == 'HIF_EXAM_RESULT':
            if hit.name == row['page']:
                return row.get('phase') != 'returned'
            if hit.name in _EXAM:
                return True  # Residual exam frame, not a confirmed retry.
        if row['page'] in _STORES:
            if hit.name in ('PDRINK_MAX', 'PDRINK_MAX_CONFIRM'):
                return False  # Finish the overflow before checking the shelf.
            item = row.get('item') or {}
            from agent.production.produce import shop
            if row['page'] != hit.name:
                self.release_store(session, row['page'])
                return False
            if not shop.shelf_shown(frame.img) or not item.get('center') or not shop.ocr_purchased(frame.img, item['center']):
                # The next shop visit can still use all other slots.
                return False
            # Do not post a synthetic SHOP_BUY or debit P again. The trace
            # may already contain the original receipt. Reread the deck.
            self._review_store_card(session, row, on_return=True)
        elif hit.name == row['page']:
            if row is getattr(session, '_nia_menu_receipt', None):
                return False
            previous = row.get('step')
            fields = hit.fields or {}
            current = fields.get('step')
            cancel = row.get('cancel') if hit.name == 'ACTION_SELECT' else None
            if cancel is not None and getattr(frame, 'has_dialog', None) is not False:
                return True
            if cancel and cancel.get('reselect') and _acknowledged(cancel):
                self.clear()
                return False
            if hit.name == 'ACTION_SELECT' and current is None:
                # A fast classification often has only the page name. A new
                # day can return directly to this menu, especially after rest.
                observed = session.observe(scene=hit.name, img=frame.img, save_frame=False)
                fields = observed.fields or {}
                current = (session.state.produce or {}).get('step')
            if any(fields.get(k) is not None and fields[k] != v for k, v in (row.get('header') or {}).items()):
                self.clear()
                return False
            if previous is None or current is None or current == previous:
                if cancel is not None:
                    # The state's inferred step can still be the old day. Require
                    # this frame's step or its matching audition/week header.
                    header = row.get('header') or {}
                    same_day = (previous is not None and fields.get('step') == previous
                                or 'weeks_left' in header and all(fields.get(k) == v for k, v in header.items()))
                    # Dispatch consumes this pair together with the same-day decline.
                    return not (same_day and row.get('option') in ('shop', 'training')
                                and _acknowledged(row) and _acknowledged(cancel))
                if hit.name == 'SELECT_CARD':
                    if produce_hif._acquire_overlay(frame.img) is not None:
                        # The ordinary handler has a dedicated animation tap.
                        return False
                    # A later reward on this same day can have a different hand.
                    # A partial read of an already claimed offer cannot be claimed again.
                    if not self.reward_changed(frame, fields):
                        return True
                    self.clear()
                    return False
                if hit.name not in _CHOICES or not row.get('choices'):
                    return True
                if not fields.get('choices') and hit.name != 'NIA_SALES_EVENT':
                    from agent.production.vision import event as events
                    read = events.read_event_choice_page if hit.name == 'INITIAL_CHOICE' else events.read_event_choices
                    fields = read(frame.img)
                observed = _choices(fields)
                # Match the existing event preview rule. A partial OCR miss
                # while the selected effect obscures a row is not a new event.
                same = sum(any(text[:4] in current for current in observed) for text in row['choices'])
                if not observed or fields.get('complete') is False or 2 * same >= len(row['choices']):
                    return True
        self.clear()
        return False

    def refill(self, segment):
        from agent.production.loop.ap_refill import recorded_refill

        return recorded_refill(self, segment)

    def accept(self, row, before, point, *, receipt=None):
        from agent.live_decision.live_core.receipts import checked_job

        if receipt is None:
            receipt = self.device.last_dispatch
        if (receipt is None or receipt is before or receipt.operation != 'post_click'
                or tuple(receipt.point) != tuple(point) or receipt.status != 'succeeded'):
            raise ResumeBlocked('培育输入已提交，未收到本次 Maa 点击回执')
        try:
            job = checked_job(receipt.receipt_id)
        except ValueError as error:
            raise ResumeBlocked(str(error)) from error
        row.update(sdk_success=True, job_id=job)
        self.persist()


def _acknowledged(row):
    return isinstance(row, dict) and row.get('sdk_success') is True and type(row.get('job_id')) is int and row['job_id'] > 0


def _different_choice(row, option, attr):
    return bool(option and (option != row['option'] or attr and row.get('attr') and attr != row['attr']))


def finish_segment(rt):
    """A claimed reward or a returned home screen alone is not settlement."""
    from agent.production.runtime import finish as runtime_finish

    trace = rt.session.trace
    if getattr(trace, 'open_exam', None):
        raise ResumeBlocked(f'{trace.open_exam} 尚未交回结果')
    path = getattr(trace, 'native_position', None)
    if path is not None and path.is_file() and json.loads(path.read_bytes()).get('pending') is not None:
        raise ResumeBlocked('cultivation_exam_pending_receipt_unresolved')
    receipts = getattr(rt.raw_device, 'route_receipts', None)
    if runtime_finish.finish_produce_end(rt) is not True:
        return False
    if receipts:
        if receipts.pending and receipts.pending['page'] in _STORES:
            receipts.release_store(rt.session, receipts.pending['page'])
        else:
            receipts.clear()
    rt.finished = True
    trace.log(dict(event='cultivation_segment_returned', segment=trace.mode, sequence=trace.seq))
    return True


def page_actions(core, *, resume=None):
    """Use the existing recognition and nonbattle actions, with a per-segment exam gate."""
    from agent.production.produce import handlers as ongoing
    from agent.production.runtime import loop, finish

    from .card_reward_reader import REWARD_PAGES

    def act(method, runtime, frame, hit):
        result = method(None)
        return result if isinstance(result, loop.Outcome) else loop.DONE

    def home(runtime, frame, hit):
        area = ongoing._ongoing_box()
        if not any(ongoing._in_ongoing_box(t, area) and ongoing._is_ongoing_text(t.text) for t in frame.texts):
            return loop.STAY
        (resume or finish.resume_produce)(runtime)
        if core.s.trace.mode in ('main', 'qualify'):
            runtime.gkh_hif_resumed_segment = True
        position = getattr(core.s.trace, 'native_position', None)
        if position is not None and position.is_file():
            runtime.gkh_resume_exam = True
        return loop.DONE

    def claim(runtime, frame, hit):
        observed = core.s.observe(scene=hit.name, img=frame.img)
        result = finish.on_allowance(runtime, frame, hit)
        core.s.record(observed)
        return result

    def end(runtime, frame, hit):
        core.s.record(core.s.observe(scene=hit.name, img=frame.img, fields=False))
        return finish.END if finish_segment(runtime) else loop.STAY

    methods = {
        'EXAM': core.on_exam_entered, 'HIF_EXAM': core.on_exam_entered,
        'EXAM_CARD_MOVE': core.on_exam_entered, 'PRACTICE': core.on_practice_entered,
        'INITIAL_CHOICE': core.on_event_choice, 'HIF_FINALS_RANKING': core.on_finals_ranking,
        'PITEM_CUSTOMIZE': partial(core.on_select_pitem, custom=True),
        'SKILL_CARD_CHANGE_1': partial(core.on_skill_card_change, stage=1),
        'SKILL_CARD_CHANGE_2': partial(core.on_skill_card_change, stage=2),
    }
    for page in REWARD_PAGES | _STORES | {'ACTION_SELECT', 'STUDY', 'OUTING', 'OUTING_STAMINA_MAX'}:
        if page not in methods:
            methods[page] = getattr(core, f'on_{page.lower()}')
    return {'home': home, 'ALLOWANCE': claim, 'PRODUCE_END': end,
            **{page: partial(act, method) for page, method in methods.items()}}


def route_handlers(rt, core, trace, resume_panel):
    """Receive the page classifier's result before handing off to a mode handler."""
    from agent.production.runtime import loop
    from agent.production.runtime import interrupts as runtime_interrupts

    from .card_reward_reader import REWARD_PAGES
    device = getattr(rt, 'raw_device', None)
    receipts = getattr(device, 'route_receipts', None)
    guard_pages = set(rt.handlers) - _EXAM - {'home'}
    returned = False

    def reconsider(runtime, handler, frame, hit, row):
        # A restart may have lost the cancellation's in-memory effect. Keep the
        # actual rejected button out of this decision, including its rereads.
        session = runtime.session
        option, attr = row['option'], row.get('attr')

        def omit_cancelled(state):
            if state.page.name != 'ACTION_SELECT' or receipts.pending is not row:
                return
            step = (state.produce or {}).get('step')
            if step is not None and row.get('step') is not None and step != row['step']:
                return
            runtime_interrupts.apply_action_cancel(runtime, option, attr)
            fields = state.page_fields
            fields['options'] = [entry for entry in fields.get('options') or ()
                                 if _different_choice(row, entry.get('option'), entry.get('attr'))]

        runtime_interrupts.apply_action_cancel(runtime, option, attr)
        receipts.reconsidering = row
        session.listeners.append(omit_cancelled)
        try:
            return handler(runtime, frame, hit)
        finally:
            receipts.reconsidering = None
            session.listeners.remove(omit_cancelled)

    def dispatch(page, handler, runtime, frame, hit):
        nonlocal returned
        if page in ('HIF_FINALS_RANKING', 'HIF_ROUND_INTERVAL'):
            from .hif_exam import require_hif_segment

            require_hif_segment(trace.mode, 'main', scene=page)
        if page == 'HIF_EXAM_RESULT' and trace.mode == 'main':
            from .hif_exam import require_hif_segment, read_qualifier_result

            if (hit.fields or {}).get('exam_no') in (1, 2, 3) or read_qualifier_result(frame.img):
                require_hif_segment(trace.mode, 'qualify', scene=page)
        # The requested handler can differ from hit.name when a native
        # receipt recognises its own result or a partially covered panel.
        if page in guard_pages or page == 'EXAM_CARD_MOVE':
            position = getattr(trace, 'native_position', None)
            if position is not None and position.is_file():
                saved = json.loads(position.read_bytes())
                if saved.get('pending') is not None:
                    if (page == hit.name == 'HIF_FINALS_RANKING' and saved.get('label') in ('r1', 'r2')
                            and (hit.fields or {}).get('kind') == 'standings' and not hit.fields.get('next')):
                        # 現在順位 and the scores fade in before the badges, outcome
                        # and ログ. Like Hiro, revisit this page on the next tick.
                        # Advancing it now would lose the pending play's result.
                        return loop.STAY
                    if resume_panel(runtime, trace, device, observed=(frame, hit, saved)):
                        return loop.DONE
                    raise loop.ResumeBlocked('cultivation_exam_pending_receipt_unresolved')
            if page == 'EXAM_CARD_MOVE':
                label = core.exam_resume_label or getattr(trace, 'open_exam', None)
                if not label and trace.mode in ('main', 'qualify'):
                    from agent.live_decision.live_core.memory import ExamJournal

                    label = ExamJournal.unfinished_label(runtime.session)
                    if not label:
                        raise loop.ResumeBlocked('cultivation_exam_pending_receipt_unresolved：找不到这一局没打完的考试记录。')
                if not label:
                    raise loop.ResumeBlocked('cultivation_exam_pending_receipt_unresolved')
                if label in ('r1', 'r2', 'qualify-1', 'qualify-2', 'qualify-3'):
                    from .hif_exam import require_hif_segment

                    require_hif_segment(trace.mode, 'main' if label in ('r1', 'r2') else 'qualify')
                    core.exam_count = int(label[-1])
                elif trace.mode in ('main', 'qualify'):
                    kind, _, number = label.partition('-')
                    if kind != 'lesson' or not number.isdecimal():
                        raise loop.ResumeBlocked('cultivation_exam_segment_mismatch')
                    core.lesson_count = int(number)
                # The visible move grid still covers the round strip. Forward
                # the resolved identity without classifying a hidden page.
                core.exam_resume_label = label
                if label.startswith('hajime-lesson'):
                    return runtime.handlers['PRACTICE'](runtime, frame, hit)
            if page in REWARD_PAGES and getattr(trace, 'open_exam', None):
                # A hand-back can also belong to a screen-only lesson.
                raise loop.ResumeBlocked(f'{trace.open_exam} 尚未交回，不能按培育奖励处理 {page}')
        if (receipts and receipts.pending and receipts.pending.get('phase') == 'retrying'
                and receipts.pending['segment'] == trace.mode and page == 'HIF_EXAM'):
            # A reboot may interrupt the wait after retry confirmation.
            # Only a matching exam can release the already submitted result.
            from agent.production.vision import hif as vision
            row = receipts.pending
            label = row['label']
            if trace.mode == 'qualify':
                if (vision.is_finals_strip(frame.img) or vision.read_hif_exam(frame.img).get('participants')
                        != {'qualify-1': 128, 'qualify-2': 64, 'qualify-3': 32}.get(label)):
                    return loop.STAY
            elif trace.mode == 'main' and vision.is_finals_strip(frame.img):
                number = vision.read_hif_exam(frame.img).get('finals_round')
                if number is None and core._r1_done_in_trace():
                    number = 2
                if number not in (1, 2) or label != f'r{number}':
                    return loop.STAY
            else:
                return loop.STAY
            core.exam_resume_label = label
            core.exam_restarted = True
            core.exam_count = int(label[-1])
            kind = row.get('retry_kind')
            if _acknowledged(row) and kind in ('free', 'ticket'):
                core._retry_pending = (label, kind, '免费' if kind == 'free' else '再挑戦チケット')
                core._retry_used(label)
                core.s.note(f'{label} 已核实考试重开，使用再挑戦（{kind}）')
                core.rec.log('exam_retry', exam=label, retry_kind=kind, finals=trace.mode == 'main')
            receipts.clear()
        if receipts and receipts.awaiting(runtime.session, frame, hit):
            row = receipts.pending
            if (page == 'SELECT_CARD' and row['page'] == page and _acknowledged(row)
                    and getattr(core, '_last_pick', None)):
                # Let the normal reader recognise fading subsets, never resubmit a pending pick.
                return handler(runtime, frame, hit)
            return loop.STAY
        if page != 'ACTION_SELECT':
            core.reset_no_action_wait()
        audition = page in _EXAM and page != 'PRACTICE'
        if audition:
            if returned and not core.exam_restarted:
                return loop.STAY
            core.exam_restarted = False
        elif page != 'PRACTICE' and page != 'home':
            core.exam_resume_label = None
        row = receipts.pending if receipts else None
        if page == 'ACTION_SELECT' and row and row.get('cancel'):
            outcome = reconsider(runtime, handler, frame, hit, row)
        else:
            outcome = handler(runtime, frame, hit)
        if outcome.kind == 'stop':
            raise loop.ResumeBlocked(f'{page}：{outcome.reason}')
        if audition:
            returned = not core.exam_restarted
        elif outcome.kind != 'stay' and page not in _RESULTS and page != 'home':
            returned = False
        return outcome

    return {page: partial(dispatch, page, handler) for page, handler in rt.handlers.items()}


def play_audition(core, rt, context, play):
    """Keep the exam identity through an interruption without installing a global runner."""
    from agent.production.produce import hif
    from agent.production.runtime import loop
    label = core.exam_resume_label or core._battle_label(context)
    core.exam_resume_label = core._last_final_page = None
    core.s.state.exam_session.label = label
    core.rec.log('exam_enter', image=rt.screen.frame.img, exam=label)

    def ended(image):
        # A public lesson uses this predicate. Both observations belong to
        # the callback frame, even if the result page is already fading.
        return hif.tpl('Common.ButtonNext').exists(image) and hif.find_text(
            image, '残りターン', rect=hif.box('InProduce.BoxExamTop')) is None

    try:
        play(label, ended)
        label = core._fix_exam_label(label)
        core._finish_exam(label)
    except loop.HandBack:
        core.exam_resume_label = core._fix_exam_label(label)
        raise
    except loop._pass_through():
        raise
    except Exception as error:
        # Runtime.step otherwise invokes the whole handler again, including
        # an already submitted action or an already returned settlement.
        raise loop.ResumeBlocked(f'{label}：{error}') from error


def _lesson_label(core, rt, image, vision, hajime):
    label = hajime.lesson_label(vision.lesson_attr(image), core.last_action_choice, core.last_action_options)
    attr = hajime.lesson_kind(label)[0]
    position = getattr(core.s.trace, 'native_position', None)
    if getattr(rt, 'gkh_resume_exam', False) and position is not None and position.is_file():
        saved = json.loads(position.read_bytes())['label']
        if saved.startswith('hajime-lesson-'):
            previous, kind = hajime.lesson_kind(saved)
            if (getattr(rt, 'gkh_resume_panel_label', None) == saved or previous == attr
                    or kind == 'hard' and vision.lesson_goal(image) == 'perfect'):
                return saved  # The rainbow PERFECT panel can replace the attribute icon.
    opening = getattr(rt, 'gkh_resume_lesson_opening', None)
    if opening:
        rt.gkh_resume_lesson_opening = None
        if hajime.lesson_kind(opening)[0] == attr:
            return opening
    return label


def play_lesson(core, rt, play, produce_id):
    """Hajime keeps its existing lesson rules and invokes this task's exam callback."""
    from agent.production.vision import hajime as vision
    from agent.production.runtime import loop, hajime
    from agent.live_decision.live_core.cultivation import lesson_turns, lesson_hud_visible
    if core._lesson_done:
        if rt.clock() - core._lesson_done_at < hajime.LESSON_REENTER_S:
            return loop.STAY
        if getattr(core, '_lesson_reentries', 0) >= hajime.LESSON_REENTER_MAX:
            return loop.stop('练习课结束后仍停留在课程画面')
        core._lesson_reentries = getattr(core, '_lesson_reentries', 0) + 1
        core.s.recover('page_misjudged', '课程画面仍在，沿用本节读数')
    image = rt.screen.frame.img
    label = _lesson_label(core, rt, image, vision, hajime)
    same = core._lesson_done or core.exam_resume_label == label
    core._lesson_done, core.exam_resume_label = False, None
    counts = core.__dict__.setdefault('_lesson_counts', {})
    if not same:
        core.lesson_count += 1
        counts[label] = counts.get(label, 0) + 1
    state = core.s.state
    produce = state.produce or {}
    info = hajime.LessonInfo(label, counts.get(label, 1), produce.get('mode') or produce_id,
                             produce.get('idol_card_id') or getattr(core.profile, 'idol_id', None))
    if (prior := core._lesson_from_trace(label, reenter=same)) is not None:
        info.restore(prior)
    core._lessons_entered = getattr(core, '_lessons_entered', 0) + 1
    state.exam_session.label, state.exam_session.lesson = label, dict(info.d)
    core.rec.log('exam_enter', image=image, exam=label)
    absent_since = None

    def ended(frame):
        nonlocal absent_since
        goal = vision.lesson_goal(frame)
        if goal is not None and info.needs(goal):
            turns = lesson_turns(frame) if info.d['turns_total'] is None else None
            if info.feed(goal, vision.read_lesson_hud(frame), turns):
                core.s.state.exam_session.lesson = dict(info.d)
        if goal is not None or lesson_hud_visible(frame):
            absent_since = None
        elif absent_since is None:
            absent_since = rt.clock()
        return absent_since is not None and rt.clock() - absent_since >= hajime.LESSON_END_S

    try:
        play(label, ended)
    except loop.HandBack:
        core.exam_resume_label = label
        raise
    except loop._pass_through():
        raise
    except Exception as error:
        raise loop.ResumeBlocked(f'{label}：{error}') from error
    core._lesson_done, core._lesson_done_at = True, rt.clock()
    core.rec.log('exam_end', exam=label, lesson=info.d)
    core.s.note(f'初练习课 {label}：{info.d}')
