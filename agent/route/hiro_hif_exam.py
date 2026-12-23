"""Hiro's HIF exam labels and result pages over the existing Maa exam host."""

import re
import json
import time
from copy import deepcopy
from itertools import pairwise
from contextlib import contextmanager
from dataclasses import replace

from agent.live_decision.exam_hud import EXAM_STAMINA_ROI
from agent.live_decision.exam_loop import ExamSettlement
from agent.live_decision.hif_result import HIF_FINAL_OUTCOMES
from agent.live_decision.hiro_runtime import hiro_module
from agent.live_decision.idol_road_maa import read_ranking_digits
from agent.live_decision.hif_upstream_ui import HIF_SKIP_RECOGNITION
from agent.live_decision.hiro_maa_device import hiro_maa_ocr
from agent.live_decision.cultivation_maa_exam import CultivationEntry, CultivationMaaExam, bind_audition
from agent.live_decision.cultivation_maa_exam import read_opening_schedule as _read_hif_schedule_panel

from .hiro_exam import play_cultivation_exam, recover_exam_interrupt

_HIF_STAGES = {
    'qualify-1': ('produce-007', 'mid1'),
    'qualify-2': ('produce-007', 'mid2'),
    'qualify-3': ('produce-007', 'final'),
    'r1': ('produce-008', 'mid1'),
    'r2': ('produce-008', 'final'),
}
_RANKING_TOTAL = re.compile(r'\d{1,3}(?:[,、，.]\d{3})+')
_RANKING_SCORE_PAIR = re.compile(rf'{_RANKING_TOTAL.pattern}[+＋](?:{_RANKING_TOTAL.pattern}|\d{{1,7}})')


def _confirmed_deck(session):
    if 'produce.deck' in session.state.pending_review:
        return None
    return (session.state.produce or {}).get('deck')


def _qualifier_ranking(image, vision):
    """Keep Hiro's moving player frame. Use its finals vote if the outlined font is noisy."""
    from agent.live_decision.hiro_runtime import _RUNTIME_OWNER

    from .hiro_cultivation import _replace

    def read(frame, box):
        score, info = original(frame, box)
        if score is not None:
            return score, info
        x, y, right, bottom = box
        # Unlike the HUD, the first/last glyph may touch the white border.
        # Keep the complete glyph string and use the existing Maa reader as
        # the third vote when ddddocr is not installed.
        text, _ = hiro_module('vision.digits').read_text(frame, box)
        glyphs = int(text) if text.isdecimal() else None
        outlined = read_ranking_digits(frame, (x, y, right - x, bottom - y))
        value, votes = vision.vote_truncated([vision._ocr_int(frame, box), glyphs, outlined])
        if votes < 2:
            return score, info
        return value, dict(method='vote', confidence=round(votes / 3, 2), note=None)

    with _RUNTIME_OWNER:
        original = vision.read_score
        with _replace(vision, 'read_score', read):
            return vision.read_ranking(image)


def finals_opening_round(image):
    """Identify a visible finals opening without relying on a rival's OCR score."""
    vision = hiro_module('vision.hif')
    if not vision.is_finals_strip(image) or (left := vision._finals_me_left(image)) is None:
        return None
    top, bottom = vision.FINALS_SCORE_Y
    score = read_ranking_digits(image, (left, top, vision.FINALS_ME_W, bottom - top))
    if score != 0:
        return None
    turns = vision.read_hif_hud(image)['remaining_turns']
    return {9: 1, 12: 2}.get(turns)


def read_finals_result(context, image):
    from .hiro_hif import _read_ocr

    with hif_result_anchors(), hiro_maa_ocr(lambda frame: _read_ocr(context, frame)):
        pages = hiro_module('vision.pages')
        return pages.read_finals_ranking_page(image, pages._texts(image))


def _merge_split_result_gains(boxes, split_gain_box):
    # Hiro already pairs the two OCR boxes. When the gain is also inside the
    # score column, pass the pair as a single row so the gain cannot rank twice.
    scores = [(index, text, box) for index, (text, box) in enumerate(boxes)
              if 200 <= box[0] <= 420 and _RANKING_TOTAL.fullmatch(text)]
    merged, consumed = {}, set()
    for index, text, box in sorted(scores, key=lambda row: row[2][0]):
        if index in consumed:
            continue
        gain, bounds = split_gain_box(boxes, box)
        if gain is None:
            continue
        for right_index, right_text, right in scores:
            if right_index in consumed or right[2] != bounds[2]:
                continue
            if split_gain_box([(right_text, right)], box) == (gain, bounds):
                merged[index] = (f'{text}+{gain}', bounds)
                consumed.add(right_index)
                break
    return [merged.get(index, row) for index, row in enumerate(boxes) if index not in consumed]


def _read_missing_final_row(image, boxes, pages):
    player_rows = [rank for text, bounds in boxes if text.startswith('ログ') and bounds[0] > 420
                   if (rank := pages._rank_by_row_y((bounds[1] + bounds[3]) // 2)) is not None]
    if len(player_rows) != 1:
        return None
    y = pages.RESULT_ROW_Y[player_rows[0] - 1]
    fragments = [row for row in boxes if 200 <= row[1][0] <= 570
                 and abs((row[1][1] + row[1][3]) // 2 - y) <= 36 and re.match(r'^[+＋]?\d', row[0])]
    if not fragments:
        return None
    left = min(box[0] for _, box in fragments)
    top = min(box[1] for _, box in fragments)
    right = max(box[2] for _, box in fragments)
    bottom = max(box[3] for _, box in fragments)
    # Keep Hiro's own rank-row and score vote. Only reread the row whose
    # total and gain were fragmented in the original whole-frame OCR.
    candidates = {text.replace(' ', '') for text, _ in
                  hiro_module('vision.ocr').ocr(image[top - 4:bottom + 4, left - 4:right + 4], scale=3)}
    scores = [text for text in candidates if _RANKING_SCORE_PAIR.fullmatch(text)]
    if len(scores) != 1:
        return None
    return [row for row in boxes if row not in fragments] + [(scores[0], (left, top, right, bottom))]


@contextmanager
def hif_result_anchors():
    """Share the ranking header across Hiro's standings and result handlers."""
    from agent.live_decision.hiro_runtime import _RUNTIME_OWNER

    from .hiro_cultivation import _replace

    def find(boxes, word, y_range=(0, 1280)):
        hit = original(boxes, word, y_range)
        if hit is not None or word != '現在順位':
            return hit
        # Pre-exam standings place the heading, NEXT row and tap prompt in that order.
        # All three can be read even when the whole heading falls outside Hiro's title band.
        tip = next((b for t, b in boxes if 'タップして' in t and (b[1] + b[3]) // 2 > 900), None)
        if tip:
            for text, bounds in boxes:
                if text == word and original(boxes, 'NEXT', (bounds[3], tip[1])) is not None:
                    return bounds
        # Only a result heading and the player's log in a result row identify this layout.
        if not any(b[1] < 160 and (t in HIF_FINAL_OUTCOMES or ('ラウンド' in t and '結果' in t)) for t, b in boxes):
            return None
        if not any(t.startswith('ログ') and b[0] > 420 and pages._rank_by_row_y((b[1] + b[3]) // 2) for t, b in boxes):
            return None
        labels = sorted(((t, b) for t, b in boxes if t in word and b[2] <= 200
                         and y_range[0] <= (b[1] + b[3]) // 2 <= y_range[1]), key=lambda part: part[1][0])
        for (prefix, left), (suffix, right) in pairwise(labels):
            # As in Hiro's split score boxes, neighboring OCR rectangles may overlap.
            if (prefix + suffix == word and right[1] <= (left[1] + left[3]) // 2 <= right[3]
                    and left[0] < right[0] and left[2] < right[2] and right[0] - left[2] <= left[3] - left[1]):
                return left[0], min(left[1], right[1]), right[2], max(left[3], right[3])
        return None

    def read_result(image, boxes, title):
        if title is None:
            boxes = _merge_split_result_gains(boxes, pages._split_gain_box)
        result = original_result(image, boxes, title)
        if title is None and result['score'] is None and (reread := _read_missing_final_row(image, boxes, pages)):
            restored = original_result(image, reread, title)
            if restored['score'] is not None and restored['round_score'] is not None:
                return restored
        return result

    # Like hiro_binding, scope module changes to the owner of the running Hiro task.
    with _RUNTIME_OWNER:
        pages = hiro_module('vision.pages')
        original = pages._has
        original_result = pages._read_round_result
        # A previous task can have classified the unchanged frame with different anchors.
        with (_replace(pages, '_has', find), _replace(pages, '_last', None),
              _replace(pages, '_read_round_result', read_result)):
            yield


def read_qualifier_result(image, *, title_only=False):
    vision = hiro_module('vision.hif')
    if title_only or not vision.is_hif_result(image):
        # Keep the existing title route when the upstream result template misses.
        texts = hiro_module('vision.ocr').screen_texts(image, (0, 0, image.shape[1], 230))
        title = ''.join(row.text.replace(' ', '') for row in texts)
        if '選抜試験' not in title or '結果' not in title:
            return None
    result = vision.read_hif_result(image)
    if (result['exam_no'] not in (1, 2, 3) or result['passed'] is None
            or result['score'] is None and result['passed']):
        return None
    return dict(exam=result['exam_no'], rank=result['rank'], score=result['score'], passed=result['passed'])


def finals_round_score(context, image, number):
    return observed_finals_round_score(read_finals_result(context, image), number)


def observed_finals_round_score(page, number):
    final = number == 2 and page.get('kind') == 'final' and page.get('finals_round') == 2
    if not final and not (page.get('kind') == 'round_result' and page.get('round_result') == number):
        return None
    score = page.get('round_score')
    if score is None:
        return None
    result = dict(rank=page.get('rank'), score=score)
    if final:
        if page.get('score') is not None:
            result['cumulative_score'] = page['score']
        outcome = HIF_FINAL_OUTCOMES.get(page.get('outcome'))
        if outcome:
            result['outcome'] = outcome
    return result


def resume_open_finals_schedule(device, ocr, before):
    """Consume an already open R2 schedule using Hiro's reader and close operation."""
    vision = hiro_module('vision.schedule')
    schedule = hiro_module('exec.schedule_probe')
    if not vision.panel_open(before):
        return before, None
    with hiro_maa_ocr(ocr):
        panel = _read_hif_schedule_panel(before)
        permil = (panel or {}).get('permil') or {}
        if (not panel or panel.get('current_turn') != 1 or 'ラウンド2' not in (panel.get('pass_text') or '')
                or not all(type(permil.get(attr)) is int and permil[attr] > 0 for attr in ('Vo', 'Da', 'Vi'))):
            return before, None
        device.tap(*schedule.CLOSE_X)
        closed, image = schedule._wait(lambda img: schedule._closed(img, before, schedule.back_in_exam),
                                      schedule.CLOSE_WAIT, device.screenshot, time.monotonic, time.sleep)
        if not closed:
            raise ValueError('Hiro did not confirm closing the existing R2 schedule')
        return image, panel


class HifMaaExam(CultivationMaaExam):
    def __init__(self, context, verify_input, *, entry, label, session, **kwargs):
        produce, phase = _HIF_STAGES[label]
        super().__init__(context, verify_input, entry=replace(entry, produce=produce, round_key=phase), **kwargs)
        self.label, self.session = label, session
        self.result_exam = None
        self.opening_bonus = None

    def _v3_policy(self):
        from .chinai77 import current_campaign

        policy = getattr(current_campaign(), 'battle', None)
        if getattr(policy, 'v3', False) is True and policy.session is self.native_session:
            return policy

    def write_pending_record(self):
        super().write_pending_record()
        if policy := self._v3_policy():
            policy.dispatched(self.pending_record)

    def bind_dispatched_exam_action(self, before, saved):
        super().bind_dispatched_exam_action(before, saved)
        if policy := self._v3_policy():
            policy.restored_dispatch(saved, self._restored_exam_box.request)

    def can_resume_opening(self):
        """Use the selected policy with a verified checkpoint or a readable opening."""
        if getattr(self, 'recovered_position', None) is not None:
            # run_cultivation binds the checkpoint to a current frame before input.
            return True
        return self.label in ('r1', 'r2') and self._visible_opening(self.capture())

    def run_cultivation(self, *, hiro_session=None):
        recovered = getattr(self, 'recovered_position', None)
        if recovered is None:
            return super().run_cultivation(hiro_session=hiro_session)
        from agent.live_decision.high_score.decision_box import open_native_decision_box

        hiro_module('exec.exam').SCHEDULE_PROBED.add(self.label)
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
            item_uses={}, statuses=(), exam=exam, resumed=(saved, fresh.observation))
        self.live_screen = fresh
        self.log(dict(event='hiro_hif_resumed_position', exam=self.label, prior_job=recovered['drink_job'],
                      hand=fresh.observation.hand, drinks=fresh.observation.drinks))
        return self.run_live_exam(exam=exam, hiro_label=self.label, hiro_session=hiro_session)

    def _visible_opening(self, image):
        return (finals_opening_round(image) == int(self.label[-1])
                and bool(self.target('ProduceRecognitionSkipRound', image, HIF_SKIP_RECOGNITION)))

    def apply_opening_schedule(self, panel):
        corrected = hiro_module('exec.schedule_probe').exam_from_panel(self.label, panel)
        if corrected:
            self.log(dict(event='exam_label_fixed', exam=self.label, fixed=corrected, pass_text=panel['pass_text']))
            self.label = corrected
            self.entry.produce, self.entry.round_key = _HIF_STAGES[corrected]
            self.session.state.exam_session.label = corrected
        super().apply_opening_schedule(panel)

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
        hud = hiro_module('vision.hif').read_hif_hud(image)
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
            self._opening_stamina(image, hiro_module('vision.hif').read_hif_hud(image))
        if (fresh and self.label not in hiro_module('exec.exam').SCHEDULE_PROBED
                and hiro_module('exec.schedule_probe').should_probe(self.label)):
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
        if (review := getattr(self, '_opening_review', None)) is not None:
            self._opening_review = None
            review.apply(self)
        elif getattr(self, '_restored_exam_box', None) is not None:
            from .battle_policy import CHINAI_PROFILE

            if self.algorithm == CHINAI_PROFILE:
                from .chinai77_review import review_unplayed_opening

                review_unplayed_opening(self)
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

        if (recovered := getattr(self, 'recovered_position', None)) is not None:
            turns = json.loads(recovered['position']['native'])['limit_turn']
        elif getattr(self, 'algorithm', None) == CHINAI_PROFILE and (advisor := current_campaign()) is not None:
            from .chinai77_briefing import opening_inputs

            opening_inputs(self, advisor)
        exam, bonus, row = bind_audition(self.entry, turns, tables, upstream.master(), audition_row,
                                        upstream.score_bonus_permils, observed_bonus=self.opening_bonus)
        # R2 uses the final master row, while both UINet encoders use Hiro's
        # AUDITION_MID2 label for this mode's second round.
        fields = hiro_module('bench_bridge.screen').exam_fields(
            self.label, idol=self.entry.idol, plan=None, crit=exam['crit'], produce=self.entry.produce)
        return fields, bonus, row

    def _audition_attribute(self, image):
        return hiro_module('vision.hif')._round_attr(image).get('attr')

    def _read_live(self, image, blocked_drink_slot):
        screen = super()._read_live(image, blocked_drink_slot)
        if screen is None or self.label not in ('r1', 'r2'):
            return screen
        state = self.session.state
        prior = (state.exam or {}).get('score')
        hud = screen.observation
        if prior is None or hud.score == prior:
            return screen
        # Native reconciliation runs before the shared exam loop records this
        # frame. Apply Hiro's same score check before handing it to Rust too.
        obs = hiro_module('vision.observe').observation(state.seq, 0, 'HIF_EXAM',
            {'score': hud.score, 'remaining_turns': hud.turns}, ready=True)
        events = hiro_module('loop.events')
        if 'score' not in events.gate(obs, events.check(state, obs, []), state).fields:
            return replace(screen, observation=replace(hud, score=prior, rejected_score=hud.score))
        return screen

    def read_exam_position(self, image):
        vision = hiro_module('vision.hif')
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
                    text, _ = hiro_module('vision.digits').read_text(
                        image, (left + 6, top, right - 1, bottom - 2))
                    if (text.isdecimal() and (score is None or int(text) // 10 == score)
                            and vision._ocr_int(image, (left + 5, top, right, bottom)) == int(text)):
                        score = int(text)
        if score is None:
            score = self.score_reader(self.context, image)
        return self._audition_attribute(image), score

    def read_result_page(self, image):
        if self.label.startswith('qualify-'):
            with hiro_maa_ocr(self.ocr):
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
                  finals_policy='uinet-2.1', recovered_position=None, resume_max_stamina=None, resume_schedule=None):
    """Dispatch selection exams and the chosen finals policy."""
    entry = CultivationEntry('produce-007', idol, None)
    qualifier = play_cultivation_exam(context, entry, qualifier_policy, log=log, battle_type=HifMaaExam)
    def finals_battle(*args, **kwargs):
        nonlocal recovered_position, resume_schedule
        battle = HifMaaExam(*args, **kwargs)
        if recovered_position is not None and battle.label == recovered_position['exam']:
            battle.recovered_position = recovered_position
            recovered_position = None
        if resume_schedule is not None and battle.label == 'r2':
            battle.apply_opening_schedule(resume_schedule)
            resume_schedule = None
        return battle

    battle_type = finals_battle if recovered_position is not None or resume_schedule is not None else HifMaaExam
    finals = play_cultivation_exam(context, replace(entry, produce='produce-008', max_stamina=resume_max_stamina),
                                  finals_policy, log=log,
                                  battle_type=battle_type, transaction=play_finals)
    lesson = play_cultivation_exam(context, entry, 'recommended', log=log)

    def play(rt, label, session, ended):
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
    from utils import diagnostic_only
    from live_decision.hif_battle_entry import run_current_page_battle
    from live_decision.hif_current_battle_session import formal_attempt_state, latest_formal_attempt

    completed = {1: 0, 2: 0}
    path = runtime / f'result-{trace_run}.battle.json'

    def current_task():
        authorize()
        return True

    def run(rt, number, attempt):
        # Hiro owns the in-game retry decision and reaches another opening
        # before calling back. Only that new exam gets a new receipt identity.
        recoveries = hiro_module('runtime.play').MAX_DATE_CHANGES
        blocked = hiro_module('runtime.loop').ResumeBlocked
        for recovery in range(recoveries + 1):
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
                score=terminal.get('score'), stop_reason=result.get('stop_reason')))
            if (result['status'] == 'TERMINAL_VERIFIED' and result.get('current_battle_finished') is True
                    and terminal.get('round_number') == number):
                if number == 1 and (session := getattr(rt, 'session', None)) is not None:
                    finals = hiro_module('state.finals_context')
                    report = result['terminal_report']
                    permil = (report.get('automatic_battle') or {}).get('observed_attr_permil') or {}
                    deck = (hiro_module('exec.exam').r1_deck_to_note('r1', session, finals.CONTEXT)
                            if _confirmed_deck(session) else None)
                    drinks = result.get('interval_drinks')
                    if drinks is None:
                        finals.CONTEXT.pop('drinks', None)  # A previous attempt can have different bottles.
                    finals.note_exam('r1', deck=deck, drinks=drinks,
                        permil={**permil, **(finals.CONTEXT.get('permil') or {})},
                        max_hp=(report.get('observed_live_context') or {}).get('max_stamina'),
                        trace_dir=session.trace.dir)
                completed[number] = attempt
                return ExamSettlement(terminal.get('rank'), terminal['score'], None,
                                      failed=terminal.get('outcome') == 'defeat')
            if recovery == recoveries or not recover_exam_interrupt(rt, rt.screen.shot()):
                raise blocked(result.get('stop_reason') or 'HIF finals not settled')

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
                    raise hiro_module('runtime.loop').ResumeBlocked(f'当前考试仍有 {previous} 的未结算记录，请用该策略续跑。')
                # An abandoned pre-dispatch attempt belongs to its original
                # policy. Reuse the visible opening, with a fresh attempt ID.
                resume = True
        if resume and not battle.can_resume_opening():
            raise hiro_module('runtime.loop').ResumeBlocked('本战缺少当前场次的策略回执，画面也未确认是开场。')
        return run(rt, number, max(completed[number], latest) + 1)

    return play
