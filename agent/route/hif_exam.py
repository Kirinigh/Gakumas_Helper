"""Read and return HIF exam results within the current Maa cultivation session."""

import re
import json
import time
from copy import deepcopy
from dataclasses import replace

from agent.production.exec import schedule_probe
from agent.production.vision import hif as vision
from agent.production.vision import ocr, pages, digits
from agent.live_decision.exam_hud import EXAM_STAMINA_ROI
from agent.production.loop.errors import ResumeBlocked
from agent.live_decision.exam_loop import ExamSettlement
from agent.live_decision.live_core import finals
from agent.live_decision.hif_upstream_ui import HIF_SKIP_RECOGNITION
from agent.live_decision.idol_road_digits import read_ranking_digits
from agent.live_decision.live_core.device import maa_ocr
from agent.live_decision.live_core.finals import HIF_STAGES, observed_finals_round_score
from agent.live_decision.live_core.timing import schedule_probed
from agent.live_decision.cultivation_maa_exam import CultivationEntry, CultivationMaaExam, bind_audition, close_observed_schedule
from agent.live_decision.cultivation_maa_exam import read_opening_schedule as _read_hif_schedule_panel
from agent.live_decision.live_core.cultivation import sync_audition_rates
from agent.live_decision.live_core.hif_ranking import HifRanking as HifRanking
from agent.live_decision.live_core.hif_ranking import read_ranking_page

from .exam_handoff import ExamHandoff, recover_exam_interrupt


def _confirmed_deck(session):
    if 'produce.deck' in session.state.pending_review:
        return None
    return (session.state.produce or {}).get('deck')


def _qualifier_score_box(image, vision):
    """Use the same border and player plate as the initial ranking observation."""
    return vision.qualifier_score_box(image)


def _qualifier_ranking(image, vision):
    """Recheck only an unread score on the player's own qualifier plate."""
    ranking = vision.read_ranking(image)
    if (ranking.get('my_score') is not None or ranking.get('my_rank_index') is None
            or 'finals_round' in ranking or 'tower' in ranking):
        return ranking
    box = _qualifier_score_box(image, vision)
    if box is None:
        return ranking
    x, y, right, bottom = box
    text, _ = digits.read_text(image, box)
    glyphs = int(text) if text.isdecimal() else None
    outlined = read_ranking_digits(image, (x, y, right - x, bottom - y))
    score, votes = vision.vote_truncated([vision._ocr_int(image, box), glyphs, outlined])
    if votes < 2:
        return ranking
    info = dict(method='vote', confidence=round(votes / 3, 2), note=None)
    return dict(ranking, my_score=score, my_score_read=info)


def finals_opening_round(image):
    """Identify a visible finals opening without relying on a rival's OCR score."""
    if not vision.is_finals_strip(image) or (left := vision._finals_me_left(image)) is None:
        return None
    top, bottom = vision.FINALS_SCORE_Y
    score = read_ranking_digits(image, (left, top, vision.FINALS_ME_W, bottom - top))
    if score != 0:
        return None
    turns = vision.read_hif_hud(image)['remaining_turns']
    return {9: 1, 12: 2}.get(turns)


def require_hif_segment(mode, observed_segment, *, scene=None):
    """Only the full campaign may resume a different, positively identified segment."""
    if mode == observed_segment:
        return
    names = {'main': '本战', 'qualify': '选拔'}
    error = ResumeBlocked(
        f'HIF 场次不符，当前任务为{names.get(mode, mode)}，识别到{names.get(observed_segment, observed_segment)}。')
    # A saved label by itself does not demonstrate that the game has changed
    # segments. A full campaign can rebind a visible main save in its own trace.
    if mode == 'qualify' and observed_segment == 'main' and scene in (
            'HIF_EXAM', 'HIF_FINALS_RANKING', 'HIF_ROUND_INTERVAL'):
        error.hif_finals_scene = scene
    raise error


def hif_battle_label(core, rt, *, opening_submitted):
    """Bind one visible admission. Positions and explicit resume labels run first."""
    from agent.production.produce import hif
    from agent.production.vision.scene import classify_current

    def admit(label, number=None):
        core.exam_count = core.exam_count + 1 if number is None else number
        return label

    if core.scenario == 'main' and core._r1_done_in_trace():
        return admit('r2')
    # starts.main survives a task restart. It proves an earlier charge but
    # cannot make a nine-turn R2 position a fresh R1 opening, even at zero.
    resumed = getattr(rt, 'gkh_resume_exam', False) or getattr(rt, 'gkh_hif_resumed_segment', False)

    scene = classify_current().scene
    if scene != 'HIF_EXAM' and core._settle_exam_scene(scene) != 'HIF_EXAM':
        core.lesson_count += 1
        return f'lesson-{core.lesson_count}'

    image = hif.device.screenshot()
    if core.scenario == 'qualify' and vision.is_finals_strip(image):
        require_hif_segment(core.scenario, 'main', scene='HIF_EXAM')
    try:
        fields = vision.read_hif_exam(image)
    except (LookupError, ValueError, OSError, RuntimeError):
        # Missing optional card art should not prevent using the visible
        # ranking, the briefing or the result of a previous admission.
        fields = {}
    if core.scenario == 'qualify':
        brief = getattr(core.s.state.exam_session, 'brief_exam_no', None)
        number = finals.qualifier_number(core.exam_count + 1, fields.get('participants'), brief)
        return admit(f'qualify-{number}', number)
    if fields.get('participants') in (128, 64, 32):
        require_hif_segment(core.scenario, 'qualify')

    turns, number = fields.get('remaining_turns'), fields.get('finals_round')
    if turns is not None and turns > 9:
        return admit('r2')
    # R2 can also show nine turns. Only a fresh paid opening can contradict
    # a misread rival, and only when the player's own strip confirms it.
    if (not resumed and turns == 9 and number == 2 and fields.get('my_score') in (None, 0)
            and opening_submitted and opening_submitted()
            and finals_opening_round(image) == 1):
        return admit('r1')
    if number in (1, 2):
        return admit(f'r{number}')
    if not resumed and turns == 9 and fields.get('my_score') in (None, 0):
        return admit('r1')
    return admit('r2' if vision.is_final_exam(image) else 'r1')


def covered_final_score(previous, page):
    """The exit dialog can obscure the player's increment but leave the total readable."""
    if (not previous or previous.get('event') != 'finals_round_result' or previous.get('exam') != 'r2'
            or previous.get('page_kind') != 'final' or previous.get('finals_round') != 2
            or previous.get('outcome') != 'defeat' or type(previous.get('round_score')) is not int
            or page.get('kind') != 'final' or page.get('finals_round') != 2 or page.get('outcome') != '敗退'
            or page.get('round_score') is not None or type(page.get('score')) is not int
            or type(page.get('rank')) is not int or page['rank'] != previous.get('rank')
            or page['score'] != previous.get('score')):
        return None
    return dict(previous, result_source='same-save-ranking')


def record_hif_result(core, image, label, seen, page):
    """Record a ranking once per actual attempt, without triggering advancement."""
    if label not in ('r1', 'r2') or not page:
        return
    number = int(label[1])
    reading = observed_finals_round_score(page, number)
    if reading is None:
        return
    trace = core.s.trace
    attempt = getattr(trace, 'exam_retries', {}).get(label, 0)
    key = (label, attempt, page['kind'])
    if key in seen:
        return
    seen.add(key)
    if key == getattr(core, 'gkh_last_hif_result', None):
        return
    observation = core.s.observe(scene='HIF_FINALS_RANKING', img=image, fields=page, save_frame=True)
    core.s.record(observation)
    core.gkh_last_hif_result = key
    core.rec.log('finals_round_result', image=image, exam=label, page_kind=page['kind'],
                 finals_round=number, rank=reading['rank'], score=page.get('score'), round_score=reading['score'],
                 entries=page.get('entries'), outcome=reading.get('outcome'))


def read_finals_result(context, image):
    from .hif_campaign import _read_ocr

    with maa_ocr(lambda frame: _read_ocr(context, frame)):
        boxes = pages._texts(image)
        result = read_ranking_page(image, boxes)
        # The standalone resume reader can be called before scene recognition.
        # Hiro treats any ログ as a final if it cannot find a round number.
        if (result.get('kind') == 'final' and not result.get('outcome')
                and pages._has(boxes, '現在順位', (100, 300)) is None):
            return {}
        return result


def _too_far_to_retry(core, page, key):
    gap = core._gap_to_first(page)
    if gap is not None and gap[1] > core._retry_gap_max():
        reason = f'距第 1 名 {gap[0]:,} 分，占本轮分的 {gap[1]:.0%}，超过再挑战上限 {core._retry_gap_max():.0%}'
        core.s.note(reason)
        core._decline_retry(key, reason)
        return True
    return False


def retry_ranked_result(core, image, label, page):
    """Apply the original retry rules to the same score used by the session."""
    if not page or page.get('kind') != 'final':
        return False
    key = (label, page.get('score'), page.get('round_score'))
    core._last_final_page = key
    success = page.get('outcome') and '敗退' not in page['outcome'] and page.get('passed') is not False
    if success or page.get('rank') == 1 or key == core._retry_declined:
        return False
    from agent.production.produce import hif
    from agent.production.runtime import retry_handoff
    from agent.production.produce.hif_retry import _retry_button

    # Automatic play still skips a distant result without reading any buttons.
    manual = retry_handoff.enabled()
    if not manual and _too_far_to_retry(core, page, key):
        return False
    texts = hif.screen_texts(image)
    button = _retry_button(texts)
    refreshed = False
    if button is not None:
        if core._offer_retry(label, image, button, texts):
            if core._handoff_in_exam:
                return True
            if not core._retry_interrupted:
                core._decline_retry(key, '再挑战已交给玩家处理')
            return False
        if fresh := core._handoff_page:
            core._handoff_page = None
            # Do not act on the old Next on any return path, including a
            # cancelled or ineffective retry on the new result.
            refreshed = core._retry_interrupted = True
            if fresh.fields.get('kind') != 'final':
                return False
            page, texts, button = fresh.fields, fresh.texts, fresh.button
            key = (label, page.get('score'), page.get('round_score'))
            core._last_final_page = key
            if button is None or (page.get('retry') or {}).get('left') == 0:
                core._decline_retry(key, '再挑战不可用')
                return False
    if manual and _too_far_to_retry(core, page, key):
        return False
    if button is None:
        return False
    # The existing owner verifies the price, retry budget, confirmation and actual restart.
    core._retry_comm_error = False
    kind = core._click_retry(label, button, texts)
    if kind is None:
        if not core._retry_comm_error:
            core._decline_retry(key, '再挑战不可用或已取消')
        return False
    if not core._retry_took_effect(label):
        if not core._retry_interrupted:
            core._decline_retry(key, '再挑战未生效', decided=False)
        if refreshed:
            core._retry_interrupted = True
        return False
    # Recorder and _retries_so_far consume this note after a task restart.
    core.s.note(f"本战敗退（第 {page.get('rank')} 名，总分 {page.get('score')}），使用再挑戦（{kind}）")
    core.rec.log('exam_retry', exam=label, retry_kind=kind, finals=True)
    core.exam_restarted = True
    return True


def advance_ranking(core, rt, seen):
    """Recheck the visible ranking before advancing through the guarded device."""
    image = rt.screen.shot().img
    hit = rt.classify(image)
    if hit.name != 'HIF_FINALS_RANKING' or not hit.fields:
        return
    page = hit.fields
    key = page.get('kind'), page.get('finals_round')
    same = getattr(core, '_last_ranking', None) == key
    core._ranking_repeats = core._ranking_repeats + 1 if same else 0
    core._last_ranking = key
    if core._ranking_repeats > core.RANKING_REPEAT_MAX:
        return
    number = page.get('round_result') or page.get('finals_round')
    if observed_finals_round_score(page, number) is not None:
        record_hif_result(core, image, f'r{number}', seen, page)
    elif not same:
        obs = core.s.observe(scene=hit.name, img=image, fields=page, save_frame=True)
        core.s.record(obs)
    if page.get('kind') == 'final':
        core._retry_interrupted = False
        if core._finals_retry(image, 'r2', page=page) or core._retry_interrupted:
            return
    from agent.production.produce import hif

    texts = hif.screen_texts(image)
    button = next((t for t in texts if t.rect.center.y > 900 and hif.button_text(t.text, '次へ')), None)
    target = button or next((t for t in texts if 'タップして' in t.text), None)
    if target is not None:
        rt.device.tap(*target.rect.center)


def read_qualifier_result(image, *, title_only=False):
    if title_only or not vision.is_hif_result(image):
        # Keep the existing title route when the upstream result template misses.
        texts = ocr.screen_texts(image, (0, 0, image.shape[1], 230))
        title = ''.join(row.text.replace(' ', '') for row in texts)
        if '選抜試験' not in title or '結果' not in title:
            return None
    return finals.qualifier_result(vision.read_hif_result(image))


def finals_round_score(context, image, number):
    return observed_finals_round_score(read_finals_result(context, image), number)


def resume_open_finals_schedule(device, ocr, before):
    """Recover the R2 opening only after the already open schedule closes."""
    from agent.production.vision import schedule

    if not schedule.panel_open(before):
        return before, None
    with maa_ocr(ocr):
        panel = _read_hif_schedule_panel(before)
        permil = (panel or {}).get('permil') or {}
        if (not panel or panel.get('current_turn') != 1 or 'ラウンド2' not in (panel.get('pass_text') or '')
                or not all(type(permil.get(attr)) is int and permil[attr] > 0 for attr in ('Vo', 'Da', 'Vi'))):
            return before, None
        def closed(image):
            return not schedule.panel_open(image) and (
                schedule_probe.back_in_exam(image) or schedule_probe.screen_diff(before, image) < schedule_probe.CHANGED_MIN)

        result = close_observed_schedule(before, expect=closed,
                                         shoot=device.screenshot, tap=device.tap, clock=time.monotonic, sleep=time.sleep)
        if not result.ok:
            raise ValueError('未确认第二轮日程面板已经关闭')
        return result.img, panel


class HifMaaExam(CultivationMaaExam):
    def __init__(self, context, verify_input, *, entry, label, session, **kwargs):
        produce, phase = HIF_STAGES[label]
        super().__init__(context, verify_input, entry=replace(entry, produce=produce, round_key=phase), **kwargs)
        self.label, self.session = label, session
        self.result_exam = None
        self.opening_bonus = None

    def can_resume_opening(self):
        """Use the selected policy with a verified checkpoint or a readable opening."""
        if getattr(self, 'recovered_position', None) is not None:
            # run_cultivation binds the checkpoint to a current frame before input.
            return True
        if self.label not in ('r1', 'r2') or not self._visible_opening(self.capture()):
            return False
        finals.restore_opening_briefing(self.session, self.label)
        return True

    def run_cultivation(self, *, exam_session=None):
        recovered = getattr(self, 'recovered_position', None)
        if recovered is None:
            return super().run_cultivation(exam_session=exam_session)
        from agent.live_decision.high_score.decision_box import open_native_decision_box

        schedule_probed().add(self.label)
        self.opening_bonus = tuple(recovered['multipliers'])
        self.entry.max_stamina = recovered['max_stamina']
        state = self.session.state
        state.produce = {**(state.produce or {}), 'max_stamina': self.entry.max_stamina}
        image = self.capture()
        exam = self.bind_opening(image)
        if exam is None:
            raise ValueError('HIF resumed exam master binding is unavailable')
        saved = recovered['position']
        public = saved['public']['state']
        self._recovered_hand = ((public['turns_remaining'], public['stamina'], public['genki'], public['score']),
                                tuple(recovered['hand']))
        fresh = self.observe_live(image)
        if fresh is None or fresh.observation.hand != tuple(recovered['hand']):
            raise ValueError('HIF resumed hand does not match the verified deck review')
        self._restored_exam_box, self.native_session = open_native_decision_box(
            self.algorithm, self.native_rules, None, self.loadout, self.observed_types,
            item_uses={}, statuses=(), exam=exam, resumed=(saved, fresh.observation),
            label=self.label, multiplier_sources=getattr(self, 'multiplier_sources', None))
        self.live_screen = fresh
        sync_audition_rates(self, fresh, box=self._restored_exam_box)
        self.log(dict(event='hiro_hif_resumed_position', exam=self.label, prior_job=recovered['drink_job'],
                      hand=fresh.observation.hand, drinks=fresh.observation.drinks))
        return self.run_live_exam(exam=exam, exam_label=self.label, exam_session=exam_session)

    def _visible_opening(self, image):
        return (finals_opening_round(image) == int(self.label[-1])
                and bool(self.target('ProduceRecognitionSkipRound', image, HIF_SKIP_RECOGNITION)))

    def apply_opening_schedule(self, panel):
        corrected = finals.schedule_label(self.label, panel)
        if corrected != self.label:
            self.log(dict(event='exam_label_fixed', exam=self.label, fixed=corrected, pass_text=panel['pass_text']))
            self.label = corrected
            self.entry.produce, self.entry.round_key = HIF_STAGES[corrected]
            self.session.state.exam_session.label = corrected
        super().apply_opening_schedule(panel)
        if self.opening_bonus is None:
            values, _ = finals.observed_multipliers(self.label, self.session.state, panel)
            if len(values) == 3:
                self.opening_bonus = tuple(values[key] for key in finals.ATTRS)

    def _opening_stamina(self, image, hud):
        if self.entry.max_stamina is None:
            full = dict(HIF_SKIP_RECOGNITION, template=['produce/skip_round_3.png'])
            if self.target('ProduceRecognitionSkipRound', image, full):
                value = hud['hp']
                if value is None:
                    value = self.numbers(image, EXAM_STAMINA_ROI, only_rec=True)
                if type(value) is int and value > 0:
                    self.entry.max_stamina = value
                    state = self.session.state
                    state.produce = {**(state.produce or {}), 'max_stamina': value}
        if self.entry.max_stamina is None:
            raise ValueError('cultivation_exam_max_stamina_unread')

    def _read_opening_bonus(self, image):
        hud = vision.read_hif_hud(image)
        self._opening_stamina(image, hud)
        panel = self.probe_opening_schedule(image, hud['remaining_turns'], reader=_read_hif_schedule_panel)
        if panel.get('current_turn') != 1 or self.opening_bonus is None:
            raise ValueError('cultivation_exam_audition_configuration_unread')
        self.log(dict(event='hiro_exam_opening_screen', exam=self.label, multipliers=list(self.opening_bonus),
                      max_stamina=self.entry.max_stamina))
        return self.capture()

    def bind_opening(self, image):
        from .battle_policy import CHINAI_PROFILE

        chinai = getattr(self, 'algorithm', None) == CHINAI_PROFILE
        fresh = (chinai and getattr(self, 'recovered_position', None) is None
                 and getattr(self, 'opening_panel', None) is None)
        if fresh and self.label in ('r1', 'r2') and self.entry.max_stamina is None:
            if not self._visible_opening(image):
                return None
            self._opening_stamina(image, vision.read_hif_hud(image))
        if fresh and self.label not in schedule_probed() and schedule_probe.should_probe(self.label):
            turns = self.remaining_turns(image)
            if turns is None:
                return None
            self.probe_opening_schedule(image, turns, reader=_read_hif_schedule_panel)
            image = self.capture()
        if not chinai and self.label in ('r1', 'r2') and self.opening_bonus is None and (
                self.entry.parameters is None or self.entry.max_stamina is None):
            if not self._visible_opening(image):
                return None
            image = self._read_opening_bonus(image)
        exam = super().bind_opening(image)
        if exam is None:
            return None
        local = []
        for card in _confirmed_deck(self.session) or ():
            candidates = self.native_rules.cards.get((card.get('card_id'), card.get('upgrade') or 0), ())
            if len(candidates) == 1:
                local.append(candidates[0])
        self.deck_ids = tuple(local)
        if chinai:
            from .chinai77_review import opening_review

            self._opening_review = opening_review(self)
        return exam

    def run_live_exam(self, **kwargs):
        from agent.live_decision.live_core.hif_memory import bind_opening

        from .battle_policy import CHINAI_PROFILE

        if (review := getattr(self, '_opening_review', None)) is not None:
            self._opening_review = None
            review.apply(self)
        elif getattr(self, '_restored_exam_box', None) is not None:
            if self.algorithm == CHINAI_PROFILE:
                from .chinai77_review import review_unplayed_opening

                review_unplayed_opening(self)
        elif self.algorithm != CHINAI_PROFILE and (inventory := _confirmed_deck(self.session)):
            # Copy-specific guidance comes from the same reviewed deck for all
            # native networks. A resumed or ChinAI-owned deck is already bound.
            from agent.live_decision.high_score.exam_models import bind_hif_inventory

            bind_hif_inventory(self, inventory)
        if getattr(self, '_restored_exam_box', None) is None:
            bind_opening(self)
        return super().run_live_exam(**kwargs)

    def native_legal_reader(self):
        from .battle_policy import CHINAI_PROFILE

        read = super().native_legal_reader()
        if self.algorithm != CHINAI_PROFILE:
            return read
        from agent.live_decision.high_score.chinai77_battle import sync_observed_customizations

        from .chinai77_review import hand_badge

        def legal(request):
            changed = sync_observed_customizations(self.native_session, request,
                                                   lambda slot: hand_badge(self, request, slot))
            if changed:
                self.log(dict(event='chinai77_observed_customizations', frame_id=self.frame_id, copies=changed))
            return read(request)

        return legal

    def configure_resources(self, image, plan, turns, bonus, gimmick):
        from .battle_policy import CHINAI_PROFILE

        if image is None:  # Exact native binding restored by restore_committed_exam.
            self.multiplier_sources = ('checkpoint',) * 3
        elif getattr(self, 'recovered_position', None) is not None:
            turns = self._opening_turn_limit
        super().configure_resources(image, plan, turns, bonus, gimmick)
        if self.algorithm == CHINAI_PROFILE:
            # Both normal entry and committed-position recovery pass here.
            # Numeric model IDs alone lose customization and copy identity.
            from .chinai77 import current_campaign

            rows = _confirmed_deck(self.session) or ()
            advisor = current_campaign()
            if advisor is not None:
                from agent.live_decision.high_score.chinai77_battle import prepare_opening_deck

                self.native_rules.start_enchants = advisor.tracker.start_enchants
                self.native_rules.prepare_opening_deck = prepare_opening_deck
            self.native_rules.chinai77_deck = tuple(advisor.tracker.confirmed_deck(rows) if advisor
                                                    else (dict(c) for c in rows))

    def read_lesson_goal(self, image):
        return None

    def bind_audition_opening(self, image, turns, tables, upstream, audition_row):
        from .chinai77 import current_campaign
        from .battle_policy import CHINAI_PROFILE

        chinai = getattr(self, 'algorithm', None) == CHINAI_PROFILE
        recovered = getattr(self, 'recovered_position', None)
        if recovered is not None:
            self._opening_turn_limit = turns = json.loads(recovered['position']['native'])['limit_turn']
        elif chinai and (advisor := current_campaign()) is not None:
            from .chinai77_briefing import opening_inputs

            opening_inputs(self, advisor)
        state = getattr(getattr(self, 'session', None), 'state', None)
        produce = getattr(state, 'produce', None) or {}
        observed, sources = finals.observed_multipliers(self.label, state, getattr(self, 'opening_panel', None))
        supplied = self.opening_bonus
        if recovered is None and not chinai and len(observed) == 3:
            # With known parameters and star, retain the base curve as well
            # for the account cross-check. The three actual values still win.
            supplied = (None if self.entry.parameters is not None and type(produce.get('star')) is int
                        else tuple(observed[key] for key in finals.ATTRS))
        exam, bonus, row = bind_audition(self.entry, turns, tables, upstream.master(), audition_row,
                                        upstream.score_bonus_permils, observed_bonus=supplied)
        self._base_multipliers = tuple(bonus) if supplied is None and not chinai else None
        correction = None
        if recovered is not None:
            self.multiplier_sources = ('checkpoint',) * 3
        elif supplied is None and not chinai:
            bonus, self.multiplier_sources, correction = finals.resolve_multipliers(
                self.label, produce, bonus, observed, sources)
        else:
            self.multiplier_sources = tuple(sources.get(key, 'bound') if observed.get(key) == value else 'bound'
                                            for key, value in zip(finals.ATTRS, bonus, strict=True))
        if hasattr(self, 'log'):
            self.log(dict(event='hif_exam_multipliers', exam=self.label, multipliers=list(bonus),
                          sources=self.multiplier_sources, parameters=self.entry.parameters,
                          star=produce.get('star'), account_correction=correction))
        # R2 uses the final master row but both UINet encoders expect MID2.
        if self.label == 'r2':
            exam['step'] = 'AUDITION_MID2'
        exam.update(produce=self.entry.produce, idol=self.entry.idol, plan=None)
        return exam, bonus, row

    def _audition_attribute(self, image):
        from agent.live_decision.upgrade import compact_ocr_text
        from agent.live_decision.live_core.hud import Reading, current_hud, note_multiplier

        left, top, right, bottom = vision.BOX_ATTR
        text = compact_ocr_text(''.join(word for word, _ in vision.ocr(image[top:bottom, left:right])))
        values = {int(number) * 10 for number in re.findall(r'(?<!\d)(\d{1,4})%', text)}
        if not values and (hud := current_hud(self, image)) is not None:
            # A missed percent sign is only a candidate until the number crop agrees.
            if pct := vision._parse_attr(text)['multiplier_pct']:
                hud.fields['percent_without_unit'] = Reading(pct * 10, 'attribute_text')
        note_multiplier(self, image, values.pop() if len(values) == 1 else None)
        # Keep the tail match when the animated dial hides the first glyph.
        for names in (vision.ATTRS, vision.ATTR_TAILS):
            if attributes := {value for name, value in names.items() if name in text}:
                return attributes.pop() if len(attributes) == 1 else None
        return None

    def _with_hand_support(self, image, screen):
        """Split a fully visible grade using only the already read title strip."""
        frame = screen.observation
        if not frame.explicit_upgrade_slots:
            return screen
        marks = tuple((e.slot, e.title, *grade) for e in self.hand_evidence(image)
                      if e.slot in frame.explicit_upgrade_slots and not e.clipped and e.title == e.resolved
                      and (grade := e.visible_upgrades) and grade[1])
        return replace(screen, observation=replace(frame, support_marks=marks)) if marks else screen

    def _read_live(self, image, blocked_drink_slot):
        screen = super()._read_live(image, blocked_drink_slot)
        if screen is None or self.label not in ('r1', 'r2', 'qualify-1', 'qualify-2', 'qualify-3'):
            return screen
        screen = self._with_hand_support(image, screen)
        state = self.session.state
        prior_label = getattr(getattr(state, 'exam_session', None), 'label', None)
        if self.label.startswith('qualify-') and prior_label and prior_label != self.label:
            return screen
        prior = (state.exam or {}).get('score')
        hud = screen.observation
        if prior is None or hud.score == prior:
            return screen
        # Native reconciliation runs before the shared exam loop records this
        # frame. Apply the session's score check before handing it to Rust too.
        from agent.production.loop import events
        from agent.production.vision.observe import observation

        obs = observation(state.seq, 0, 'HIF_EXAM', {'score': hud.score, 'remaining_turns': hud.turns}, ready=True)
        if 'score' not in events.gate(obs, events.check(state, obs, []), state).fields:
            return replace(screen, observation=replace(hud, score=prior, rejected_score=hud.score))
        return screen

    def read_exam_position(self, image):
        from agent.live_decision.live_core.hud import note_ranking

        bars = _qualifier_ranking(image, vision) if self.label.startswith('qualify-') else vision.read_ranking(image)
        score = bars.get('my_score')
        if score is None and self.label in ('r1', 'r2') and bars.get('my_rank_index') is not None:
            left = vision._finals_me_left(image)
            if left is None and (right := vision._finals_me_right(image)) is not None:
                left = right - vision.FINALS_ME_W
            if left is not None:
                top, bottom = vision.FINALS_SCORE_Y
                # Like Hiro's ranking reader, retain the final digit that can
                # extend past the player's white border.
                width = vision.FINALS_ME_W + vision.FINALS_SCORE_OVERHANG
                score = read_ranking_digits(image, (left, top, width, bottom - top))
                if score is None:
                    # Keep Hiro's left inset from the neighboring NPC and trim
                    # the top of the strip where bright artwork joins the glyphs.
                    score = read_ranking_digits(image, (left + 5, top + 3, width - 5, bottom - top - 3))
                if score is None or (bars.get('my_score_read') or {}).get('method') == 'vote':
                    # A bright border can leave Hiro's glyphs uncertain even
                    # when they agree with its enlarged OCR. Use the same two
                    # crops as read_finals_ranking, keeping the last digit.
                    right = left + width
                    text, _ = digits.read_text(image, (left + 6, top, right - 1, bottom - 2))
                    if (text.isdecimal() and (score is None or int(text) // 10 == score)
                            and vision._ocr_int(image, (left + 5, top, right, bottom)) == int(text)):
                        score = int(text)
        if score is None:
            score = self.score_reader(self.context, image)
        note_ranking(self, image, bars, score=score, source='hif_ranking')
        return self._audition_attribute(image), score

    def read_result_page(self, image):
        if self.label.startswith('qualify-'):
            with maa_ocr(self.ocr):
                result = read_qualifier_result(image)
            if result is not None:
                self.result_exam = f"qualify-{result['exam']}"
                return dict(rank=result.get('rank'), score=result['score'], failed=result['passed'] is False)
        else:
            result = finals_round_score(self.context, image, int(self.label[-1]))
            if result is not None:
                # Native action feedback takes the displayed round score. The
                # cumulative score and result title belong to the finals page.
                receipt = dict(rank=result['rank'], score=result['score'])
                if result.get('outcome') == 'defeat':
                    receipt['failed'] = True
                return receipt
        return None

    def read_unscored_failure(self, image):
        if self.label.startswith('qualify-'):
            result = self.read_result_page(image)
            if result and result['score'] is None and result['failed']:
                return result
        return None

    def exam_label(self, exam):
        return self.label


def play_hif_exam(context, idol, *, log, play_finals=None, qualifier_policy='uinet-2.1',
                  finals_policy='uinet-2.1', recovered_position=None, resume_max_stamina=None, resume_schedule=None,
                  memory_plan=None):
    """Dispatch selection exams and the chosen finals policy."""
    entry = CultivationEntry('produce-007', idol, None)

    def make_battle(*args, **kwargs):
        battle = HifMaaExam(*args, **kwargs)
        battle.memory_plan = memory_plan
        return battle

    new_battle = make_battle if memory_plan is not None else HifMaaExam
    qualifier = ExamHandoff(context, entry, qualifier_policy, log=log, battle_type=new_battle)

    def finals_battle(*args, **kwargs):
        nonlocal recovered_position, resume_schedule
        battle = new_battle(*args, **kwargs)
        if recovered_position is not None and battle.label == recovered_position['exam']:
            battle.recovered_position = recovered_position
            recovered_position = None
        if resume_schedule is not None and battle.label == 'r2':
            battle.apply_opening_schedule(resume_schedule)
            resume_schedule = None
        return battle

    battle_type = finals_battle if recovered_position is not None or resume_schedule is not None else new_battle
    finals = ExamHandoff(context, replace(entry, produce='produce-008', max_stamina=resume_max_stamina),
                                  finals_policy, log=log,
                                  battle_type=battle_type, transaction=play_finals)
    lesson = ExamHandoff(context, entry, 'recommended', log=log)

    def play(rt, label, session, ended):
        if label in HIF_STAGES:
            require_hif_segment(session.trace.mode, 'qualify' if label.startswith('qualify-') else 'main')
        log(dict(event='hiro_exam_deck', label=label, segment=session.trace.mode,
                 through_step=session.trace.seq, cards=deepcopy(_confirmed_deck(session))))
        if label.startswith('lesson-'):
            from .chinai77 import current_campaign

            if getattr(advisor := current_campaign(), 'strict', False):
                advisor.blocked(label, '当前千奈模型没有课程出牌输入，未使用游戏推荐')
            return lesson(rt, label, session, ended)
        battle = finals if label in ('r1', 'r2') else qualifier
        return battle(rt, label, session, ended)

    return play


def play_formal_hif_finals(context, *, runtime, trace_run, game, profile, authorize, log):
    """Reuse the HIF factory, observations, execution and durable action receipts."""
    from agent.utils import diagnostic_only
    from agent.live_decision.hif_battle_entry import run_current_page_battle
    from agent.live_decision.hif_current_battle_session import formal_attempt_state, latest_formal_attempt

    completed = {1: 0, 2: 0}
    path = runtime / f'result-{trace_run}.battle.json'

    def current_task():
        authorize()
        return True

    def run(rt, number, attempt):
        from agent.production.runtime.play import MAX_DATE_CHANGES

        # The campaign owns the in-game retry decision and reaches another opening
        # before calling back. Only that new exam gets a new receipt identity.
        for recovery in range(MAX_DATE_CHANGES + 1):
            try:
                with diagnostic_only():
                    result = run_current_page_battle(context, path=path, runtime=runtime,
                        run_id=f'{trace_run}-r{number}-exam{attempt}', game_pid=game['pid'],
                        client_size=tuple(game['observed_client_size']),
                        policy_profile=profile, authorise_task=current_task, expected_round=number,
                        result_reader=lambda image: finals_round_score(context, image, number))
            except (OSError, RuntimeError, ValueError) as error:
                result = dict(status='STOP', stop_reason=str(error))
            terminal = result.get('terminal_settlement') or {}
            log(dict(event='hiro_formal_hif_attempt', round_number=number, attempt=attempt, policy_profile=profile,
                status=result['status'], record=result.get('last_record'), input_count=result.get('input_count'),
                score=terminal.get('score'), cumulative_score=terminal.get('cumulative_score'),
                outcome=terminal.get('outcome'), rank=terminal.get('rank'), stop_reason=result.get('stop_reason')))
            if (result['status'] == 'TERMINAL_VERIFIED' and result.get('current_battle_finished') is True
                    and terminal.get('round_number') == number):
                if number == 1 and (session := getattr(rt, 'session', None)) is not None:
                    report = result['terminal_report']
                    permil = (report.get('automatic_battle') or {}).get('observed_attr_permil') or {}
                    finals.save_interval(session, drinks=result.get('interval_drinks'), permil=permil,
                                         max_hp=(report.get('observed_live_context') or {}).get('max_stamina'))
                completed[number] = attempt
                return ExamSettlement(terminal.get('rank'), terminal['score'], None,
                                      failed=terminal.get('outcome') == 'defeat')
            if recovery == MAX_DATE_CHANGES or not recover_exam_interrupt(rt, rt.screen.shot()):
                raise ResumeBlocked(result.get('stop_reason') or 'HIF finals not settled')

    def play(rt, label, battle, *, resume):
        number = {'r1': 1, 'r2': 2}[label]
        prefix = f'{trace_run}-r{number}-exam'
        # The cultivation retains this trace across tasks. A new in-game
        # challenge gets the next attempt only after the last one settled.
        latest = latest_formal_attempt(runtime, trace_run, number)
        if latest > completed[number]:
            previous, settled, dispatched = formal_attempt_state(path, runtime, f'{prefix}{latest}', game['pid'], number)
            if not settled:
                if not previous or previous == profile:
                    return run(rt, number, latest)
                if dispatched:
                    raise ResumeBlocked(f'当前考试仍有 {previous} 的未结算记录，请用该策略续跑。')
                # An abandoned pre-dispatch attempt belongs to its original
                # policy. Reuse the visible opening, with a fresh attempt ID.
                resume = True
        if resume and not battle.can_resume_opening():
            raise ResumeBlocked('本战缺少当前场次的策略回执，画面也未确认是开场。')
        return run(rt, number, max(completed[number], latest) + 1)

    return play
