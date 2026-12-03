"""Hiro's cultivation scenario fields over Maa's shared live exam executor."""
from __future__ import annotations

import re
import csv
import json
from types import SimpleNamespace
from collections import defaultdict
from dataclasses import asdict, dataclass

from .upgrade import compact_ocr_text
from .exam_hud import read_lesson_goal, read_exam_ranking, exam_failed_header, lesson_turns_shown
from .item_hud import COMPACT, REGULAR, observe_frame, load_hud_references
from .drink_icons import EVENT_GREEN_JUICE_ID, load_default_drink_icons
from .hiro_runtime import hiro_module
from .idol_road_maa import TowerScreen, IdolRoadMaaBattle, _data, read_exam_card_catalog
from .hif_upstream_ui import HIF_SKIP_RECOGNITION
from .idol_road_battle import read_idol_road_live_ranking
from .idol_road_native import ChoiceReceipt, NativeTowerRules
from .idol_road_status import VisibleStatus
from .high_score.kernel import PythonNiaProKernel
from .idol_road_runtime import ATTRIBUTES, TowerFrame
from .idol_road_timeline import TowerTurnHint
from .idol_road_formation import FormationIdol
from .high_score.contracts import PlanType, ActionKind
from .high_score.catalog_v2 import compile_item_catalog, compile_drink_catalog
from .high_score.tower_gnrpa import load_native_tower
from .high_score.gkms_master_forms import PLAN_CODES

_MODES = {'produce-001', 'produce-002', 'produce-003', 'produce-004', 'produce-005'}
_PHASES = {'mid1': 'AUDITION_MID1', 'mid2': 'AUDITION_MID2', 'final': 'AUDITION_FINAL'}
_MASTER_PHASES = {'mid1': 'ProduceStepType_AuditionMid1', 'mid2': 'ProduceStepType_AuditionMid2',
                  'final': 'ProduceStepType_AuditionFinal'}
_ATTRS = {'ボーカル': 'vocal', 'ダンス': 'dance', 'ビジュアル': 'visual'}
_PLANS = {f'ProducePlanType_Plan{code - 1}': PlanType(name) for name, code in PLAN_CODES.items()}


@dataclass
class CultivationEntry:
    produce: str
    idol: str
    max_stamina: int | None
    parameters: tuple[int, int, int] | None = None
    round_key: str | None = None
    audition_number: int | None = None
    lesson_kind: str | None = None


def cultivation_master():
    _, upstream = load_native_tower()
    master = upstream.master()
    return {name: master.rows(name) for name in
            ('Character', 'IdolCard', 'ProduceStepAuditionDifficulty', 'ProduceExamBattleConfig')}


def _text(row):
    return compact_ocr_text(row.text)


def _y(row):
    return row.box[1] + row.box[3] // 2


def read_cultivation_briefing(rows):
    """Hiro's stage and vote tier from the expanded, selected audition."""
    head = ''.join(_text(row) for row in rows if _y(row) < 290)
    if not re.search(r'オーディション|試験', head):
        return None, None
    phase = ('final' if '最終' in head else 'mid2' if re.search(r'[2２]次|中間[2２]', head)
             else 'mid1' if re.search(r'[1１]次|中間', head) else None)
    start = next((row for row in rows if 'オーディション開始' in _text(row)), None)
    if start is None:
        return phase, None
    votes = []
    for row in rows:
        if _y(row) < 700 or not 250 <= row.box[0] + row.box[2] // 2 <= 470:
            continue
        label = _text(row)
        match = re.search(r'([0-9,]+)以上', label)
        if match or '条件なし' in label:
            votes.append((_y(row), int(match[1].replace(',', '')) if match else 0))
    chosen = {n for y, n in votes if 0 < y - _y(start) < 120}
    order = sorted({n for _, n in votes})
    return phase, order.index(chosen.pop()) + 1 if len(chosen) == 1 and (0 in order or len(order) > 1) else None


def _stamina(rows):
    labels = [row for row in rows if '体力' in _text(row)]
    values = set()
    for row in rows:
        if '体力' not in _text(row) and not any(abs(_y(row) - _y(label)) <= 28 for label in labels):
            continue
        match = re.search(r'(?:最大体力|体力)[+：:]?(\d{2,3})$|\d{1,3}[/／](\d{2,3})$', _text(row))
        if match:
            values.add(int(match[1] or match[2]))
    return next(iter(values)) if len(values) == 1 else None


def _parameters(rows):
    values = {}
    for label, attr in _ATTRS.items():
        found = set()
        for row in rows:
            match = re.fullmatch(label + r'[:：]?(\d{1,5})', _text(row))
            if match:
                found.add(int(match[1]))
            elif label == _text(row):
                found.update(int(_text(value)) for value in rows if value.box[0] > row.box[0]
                    and abs(_y(value) - _y(row)) <= 16 and re.fullmatch(r'\d{1,5}', _text(value)))
        if len(found) == 1:
            values[attr] = found.pop()
    return tuple(values[attr] for attr in ATTRIBUTES) if len(values) == 3 else None


def read_cultivation_entry(rows, produce, tables):
    if produce not in _MODES:
        raise ValueError('cultivation_exam_scenario_unknown')
    return CultivationEntry(produce, cultivation_idol(rows, tables), _stamina(rows), _parameters(rows))


def cultivation_idol(rows, tables):
    names = {_text(row).strip('[]【】') for row in rows}
    text = ' '.join(names)
    people = {row['id'] for row in tables['Character']
              if ''.join((row['lastName'] + row['firstName']).split()) in text}
    idols = {row['id'] for row in tables['IdolCard']
             if row['characterId'] in people and any(
                 name == (title := compact_ocr_text(row['name']))
                 or f'({title})' in name or f'「{title}」' in name or f'[{title}]' in name for name in names)}
    if len(idols) != 1:
        raise ValueError('cultivation_exam_launch_idol_unread')
    return idols.pop()


def bind_audition(entry, turns, tables, master, audition_row, score_bonus_permils, *, observed_bonus=None):
    """Bind the selected idol, mode and exam in Hiro's engine master."""
    idol, = [row for row in tables['IdolCard'] if row['id'] == entry.idol]
    rows = [row for row in tables['ProduceStepAuditionDifficulty']
            if row['id'] == idol['produceStepAuditionDifficultyId'] and row['produceId'] == entry.produce]
    configs = {row['id']: row for row in tables['ProduceExamBattleConfig']}
    phases = (entry.round_key,) if entry.round_key else tuple(_PHASES)
    candidates = []
    for phase in phases:
        for row in rows:
            config = configs.get(row['produceExamBattleConfigId'])
            if (row['stepType'] == _MASTER_PHASES[phase] and config and int(config['turn']) == turns
                    and (entry.audition_number is None or int(row['number']) == entry.audition_number)):
                candidates.append((phase, row))
    if len(candidates) != 1:
        raise ValueError('cultivation_exam_audition_binding_ambiguous')
    phase, local = candidates[0]
    row = audition_row(entry.idol, entry.produce, phase, int(local['number']))
    config = master.battle_config(row['produceExamBattleConfigId'])
    if not config or config['turn'] != turns or (observed_bonus is None and entry.parameters is None):
        raise ValueError('cultivation_exam_audition_configuration_unread')
    bonus = (observed_bonus if observed_bonus is not None
             else score_bonus_permils(row['produceExamBattleConfigId'], entry.parameters))
    if isinstance(bonus, dict):
        bonus = tuple(int(bonus.get(i, bonus.get(str(i)))) for i in (1, 2, 3))
    return dict(step=_PHASES[phase], crit=[int(config[k]) for k in ATTRIBUTES]), tuple(bonus), row


def _lesson_attribute(image):
    attr = hiro_module('vision.hajime').lesson_attr(image)
    return {'Vo': 'vocal', 'Da': 'dance', 'Vi': 'visual'}.get(attr)


def read_lesson_result(rows, attribute):
    """Close a lesson on its actual gained value, including a split score row."""
    headers = sorted((row for row in rows if _y(row) < 450), key=lambda row: row.box[0])
    titles = (''.join(_text(part) for part in headers if abs(_y(part) - _y(row)) <= 16)
              for row in headers if re.search(r'レッスン|PERFECT|CLEAR', _text(row)))
    if not any(re.search(r'レッスン(?:結果|完了)|(?:PERFECT|CLEAR)(?!まで)', text) for text in titles):
        return None
    label = next((name for name, value in _ATTRS.items() if value == attribute), None)
    gain = r'獲得スコア[+:：]?|獲得値[+:：]?'
    if label is not None:
        gain += rf'|{label}\+'
    output = set()
    names = ('獲得スコア', '獲得値', label)
    for row in rows:
        text = _text(row)
        if match := re.fullmatch(rf'(?:{gain})([0-9,]+)', text):
            output.add(int(match[1].replace(',', '')))
        if text in names:
            pattern = r'\+[0-9,]+' if text == label else r'\+?[0-9,]+'
            output.update(int(_text(value).lstrip('+').replace(',', ''))
                          for value in rows if value.box[0] > row.box[0] and abs(_y(value) - _y(row)) <= 16
                          and re.fullmatch(pattern, _text(value)))
    return dict(rank=None, score=output.pop()) if len(output) == 1 else None


def pending_exam_panel(context, image, saved):
    from .exam_hud import battle_choice_buttons
    from .inventory import _inventory_ocr
    from .hiro_maa_exam import read_action_overlay, skill_card_confirm_button
    from .hif_upstream_ui import upstream_drink_actions

    pending = saved.get('pending')
    if not pending:
        return None
    kind = ActionKind(pending['action']['kind'])
    if kind is ActionKind.PLAY_CARD and skill_card_confirm_button(image) is not None:
        return 'confirmation'
    choice = battle_choice_buttons(image) is not None
    overlay = read_action_overlay(image, kind, lambda frame, **kw: _inventory_ocr(context, frame, 'IdolRoadOCR', **kw),
                                  restoring=not choice)
    if overlay is not None:
        return 'cancel' if overlay[0] == 'auxiliary' else 'confirmation'
    if kind is ActionKind.USE_DRINK and upstream_drink_actions(context, image).get('use'):
        return 'drink'
    if choice:
        return 'choice'
    if kind is ActionKind.PLAY_CARD and any(
            IdolRoadMaaBattle._hif_has_select(context, image, tuple(box)) for box in saved['boxes']):
        return 'select'
    return None


class CultivationMaaExam(IdolRoadMaaBattle):
    """Reuse the actual card, drink, secondary-choice and receipt loop."""

    hiro_policy_route = True
    opening_bonus = None

    def __init__(self, context, verify_input, *, log, entry, algorithm, client_size, score_reader):
        super().__init__(context, verify_input, log=log)
        self.entry, self.algorithm, self.client_size = entry, algorithm, client_size
        self.score_reader = score_reader
        self.lesson = None
        self.lesson_base = None
        self.position_path = None
        self.position_owner = None

    def exam_position_cache(self):
        return self if getattr(self, 'position_path', None) is not None else None

    def _write_position(self, record):
        from agent.route.ownership import write_hif_record

        try:
            write_hif_record(self.position_path, record, retry_publication=True)
        except OSError as error:
            # These records identify dispatched inputs across Maa tasks. A
            # failed write cannot be treated as an optional tower cache miss.
            raise RuntimeError(f'cultivation_exam_record_write_failed: {error}') from error

    def record_position(self, position):
        if position is None:
            # A communication or stage-animation tap does not spend an action.
            # The ordinary fresh-frame check still applies on restart.
            return
        self.pending_record = None
        stage = self.native_rules.stage
        binding = dict(exam=self.native_session.exam, plan=self.loadout.idol.plan.value,
                       turns=self.loadout.overview.turns, multipliers=self.multipliers,
                       max_stamina=self.entry.max_stamina, lesson=self.lesson, lesson_base=self.lesson_base,
                       stage=stage.identity if stage else None, items=self.item_uses, deck=self.deck_ids,
                       timeline=[asdict(row) for row in self.timeline.values()])
        frame = self.live_screen.observation
        self._write_position(dict(position, binding=binding, label=self.exam_label(binding['exam']),
            frame_id=frame.frame_id, run=self.position_owner, skip_recovery=frame.skip_recovery, end_available=frame.end_available,
            boxes=self.live_screen.boxes,
            faint_slots=[row.slot for row in frame.status_slots if row.faint],
            explicit_upgrade_slots=sorted(frame.explicit_upgrade_slots)))

    def click(self, point, *, purpose):
        action = getattr(self, 'dispatched_exam_action', None)
        phase = getattr(self, 'exam_tap_phase', None) or ('primary' if action is not None else None)
        saved_frame = getattr(self, '_saved_exam_frame', None)
        if saved_frame is not None and action is not None:
            raw = json.loads(self.position_path.read_bytes())
            raw['pending'] = dict(action=asdict(action), job=None, confirmed=False, run=self.position_owner, taps=[])
            if target := getattr(self, 'dispatched_card_target', None):
                raw['pending']['card_target'] = tuple(target)
            self.pending_record = raw
        raw = getattr(self, 'pending_record', None)
        if raw is not None and phase:
            raw['pending']['sending'] = phase
            self.write_pending_record()
        job = super().click(point, purpose=purpose)
        if raw is not None and phase:
            record = raw['pending']
            record['taps'].append(dict(phase=record.pop('sending'), job=job, run=self.position_owner))
            if record['job'] is None:
                record['job'] = job
            if phase == 'card-confirm':
                record['confirmed'] = job
            self.write_pending_record()
        elif saved_frame is not None:
            self._saved_exam_frame = saved_frame
        return job

    def write_pending_record(self):
        self._write_position(self.pending_record)

    def record_card_confirmation(self, job):
        if (raw := getattr(self, 'pending_record', None)) is not None and raw['pending']['confirmed'] != job:
            raw['pending']['confirmed'] = job
            self.write_pending_record()

    def record_native_choice(self, menu, receipt):
        super().record_native_choice(menu, receipt)
        if (raw := getattr(self, 'pending_record', None)) is not None:
            raw['pending'].setdefault('choices', []).append(asdict(receipt))
            raw['pending'].pop('choice_progress', None)
            raw['pending'].pop('choice_scrolls', None)
            raw['pending']['awaiting_choice_close'] = True
            self.write_pending_record()

    def choice_closed(self):
        if (raw := getattr(self, 'pending_record', None)) is not None and raw['pending'].pop('awaiting_choice_close', None):
            self.write_pending_record()

    @staticmethod
    def _prior_frame(saved):
        turns, attr, score, hp, genki, hand, drinks, playable, bottles, statuses, slots = saved['frame']
        return TowerFrame(f"{saved['run']}:{saved['frame_id']}", turns, attr, score, hp, genki, tuple(hand),
            tuple(map(tuple, drinks)), tuple(playable), None if bottles is None else tuple(bottles),
            saved['end_available'], saved['skip_recovery'], tuple(map(tuple, statuses)),
            tuple(VisibleStatus(*row[:7], tuple(row[7]), row[8], row[0] in saved['faint_slots']) for row in slots),
            frozenset(saved['explicit_upgrade_slots']), frozenset(saved['estimated_upgrade_slots']))

    def restore_committed_exam(self, label):
        from .exam_loop import ExamSettlement
        from .hiro_maa_exam import _settled_exam_frame
        from .idol_road_navigation import TowerLoadoutCache
        from .high_score.decision_box import open_native_decision_box

        if not self.position_path.is_file():
            return False
        saved = json.loads(self.position_path.read_bytes())
        binding = saved['binding']
        exam = binding['exam']
        if (saved['label'] != label or self.algorithm != saved['algorithm']
                or exam['produce'] != self.entry.produce or exam['idol'] != self.entry.idol):
            return False
        self.entry.max_stamina = binding['max_stamina']
        self.lesson, self.lesson_base = binding['lesson'], binding['lesson_base']
        self.timeline = {row['turn']: TowerTurnHint(**row) for row in binding['timeline']}
        self.item_uses = binding['items']
        self.configure_resources(None, PlanType(binding['plan']), binding['turns'], tuple(binding['multipliers']),
                                 binding['stage'])
        self.deck_ids = tuple(binding['deck'])
        state = saved['public']['state']
        self._recovered_hand = ((state['turns_remaining'], state['stamina'], state['genki'], state['score']),
                                tuple(saved['frame'][5]))
        pending = saved.get('pending')
        image = self.capture()
        fresh = self.observe_live(image)
        panel = None
        for reread in (False, True):
            if pending and pending['job'] and (fresh is None or
                    saved['frame'][:7] == TowerLoadoutCache._opening_key(fresh.observation)[:7]):
                panel = pending_exam_panel(self.context, image, saved)
                if (not panel and fresh is not None and pending['action']['kind'] == ActionKind.PLAY_CARD.value
                        and not pending['confirmed'] and pending['taps']
                        and all(tap['phase'] == 'card-open' for tap in pending['taps'])):
                    # A first tap without SELECT is observed by the same loop as an uninterrupted play.
                    panel = 'first-card-tap'
            if panel:
                break
            if fresh is not None:
                break
            if self.result_page_ready(image):
                result = self.read_result_page(image)
                if result and (result['score'] is not None or result.get('failed')):
                    self.recovered_result = ExamSettlement(result['rank'], result['score'], None,
                                                           failed=result.get('failed', False))
                    return True
            if not reread:
                # Use the running exam's read-only settle for a transition.
                image = _settled_exam_frame(self.capture)
                fresh = self.observe_live(image)
        fresh_key = TowerLoadoutCache._opening_key(fresh.observation) if fresh is not None else None
        if (fresh_key is None and not panel) or (not pending and saved['frame'][:7] != fresh_key[:7]):
            raise ValueError('当前考试画面与上次已结算的手牌或状态不符。')
        if pending and (not pending['job'] or pending.get('sending')):
            raise ValueError('上次考试输入的 Maa 回执缺失，无法核销。')
        before = self._prior_frame(saved) if pending else fresh.observation
        self._restored_exam_box, self.native_session = open_native_decision_box(
            self.algorithm, self.native_rules, None, self.loadout, self.observed_types, item_uses={}, statuses=(),
            exam=exam, resumed=(saved, before))
        if pending:
            self.bind_dispatched_exam_action(before, saved)
            if panel:
                box = self._restored_exam_box
                self.pending_record = saved
                if (panel == 'choice' and not pending.get('awaiting_choice_close')
                        and self.native_session.pending_choice(box.request, box.pending_action) is None
                        and self.observed_move_choice(image, box.request, box.pending_action, saved) is None):
                    raise ValueError('当前选择页与上次已派发的效果不符。')
                self._saved_exam_frame = None
                self.pending_record = self.resume_panel = saved
                self.log(dict(event='cultivation_exam_pending_panel_restored', exam=label, panel=panel,
                              prior_job=pending['job']))
                return True
            self.observe_dispatched_exam_action(image, fresh, before, pending)
        else:
            # The live masks choose today's legal moves. OCR of a faint buff
            # can also change; reconcile its current value through the normal
            # idle observation instead of requiring an identical status row.
            if saved['frame'][9:] != fresh_key[9:]:
                box = self._restored_exam_box
                observed = self.reobserve_visible(image, box.request, fresh)
                if observed is None:
                    raise ValueError('上次考试的状态效果与当前画面无法对账。')
                current, fresh = observed
                box.reobserve_idle(current)
            self.live_screen = fresh
        self._saved_exam_frame = None
        self.save_committed_exam(self._restored_exam_box.request, self.live_screen.observation)
        self.log(dict(event='cultivation_exam_position_restored', exam=label, algorithm=self.algorithm))
        return True

    def bind_dispatched_exam_action(self, before, saved):
        from .high_score.hif_mcts_cache import action_from_json

        pending = saved['pending']
        box = self._restored_exam_box
        request, action = box.request, action_from_json(pending['action'])
        self.live_screen = TowerScreen(before, tuple(map(tuple, saved['boxes'])), None, {})
        box.bind_host_action(request, action, self.native_session.legal_actions(request, before))
        if action.kind is ActionKind.USE_DRINK and any(t['phase'] == 'drink-use' and t['job'] for t in pending['taps']):
            self.native_session.confirmed_drink = request.snapshot_id, action
        if pending.get('move_cards'):
            self.native_session.bind_observed_move_cards(request, action, pending['move_cards'])
        for raw in pending.get('choices', ()):
            menu = self.native_session.pending_choice(request, action)
            if menu is None:
                raise ValueError('存档的选牌回执与当前待结算效果不符。')
            receipt = ChoiceReceipt(**{**raw, 'slots': tuple(map(tuple, raw['slots']))})
            self.native_session.record_choice(menu, receipt)
        progress = pending.get('choice_progress')
        if progress and (confirm := progress['steps'].get('confirm')) and confirm['job']:
            menu = self.native_session.pending_choice(request, action)
            if menu is None or progress['effect'] != menu.effect:
                raise ValueError('存档的选牌回执与当前待结算效果不符。')
            self.pending_record = saved
            slots = tuple((slot, guid) for slot, _, guid in progress['targets'])
            self.record_native_choice(menu, ChoiceReceipt(menu.effect, slots, confirm['frame'], confirm['job'],
                                                          confirm['owner']))

    def observe_dispatched_exam_action(self, image, fresh, before, pending):
        from .exam_loop import ExamReobserved

        box = self._restored_exam_box
        request, action = box.request, box.pending_action
        observed = None
        if not self.same_live(fresh, self.live_screen):
            if action.kind is ActionKind.PLAY_CARD and not pending['confirmed']:
                observed = self.reobserve_pending(image, request, action, first_tap=True)
            else:
                observed = self.observe_native_successor(image, request, action, fresh, before,
                                                         confirmed=bool(pending['confirmed']))
        if observed is None:
            raise ValueError(f"上次考试输入 {pending['job']} 已派发，当前后态尚不能核销。")
        if isinstance(observed, ExamReobserved):
            box.reobserve_unsubmitted(request, action, observed.request)
        else:
            box.observe_transition(request.state, action, observed)

    def apply_opening_schedule(self, panel):
        vision = hiro_module('vision.schedule')
        if 'turn_types' not in panel:
            panel = {**panel, 'turn_types': vision.turn_types([panel], None),
                     'turn_effects': vision.turn_effects([panel], None)}
        self.opening_panel = panel
        hiro_module('exec.exam').SCHEDULE_PROBED.add(self.label)
        hiro_module('exec.schedule_probe').apply_panel(panel, self.session, None)
        attrs = dict(zip(('Vo', 'Da', 'Vi'), ATTRIBUTES, strict=True))
        self.timeline = {turn: TowerTurnHint(turn, attrs[attr])
                         for turn, attr in enumerate(panel.get('turn_types') or (), 1) if attr in attrs}
        permil = panel.get('permil') or {}
        if all(type(permil.get(attr)) is int and permil[attr] > 0 for attr in attrs):
            self.opening_bonus = tuple(permil[attr] for attr in attrs)

    def probe_opening_schedule(self, image, turns, *, reader=None):
        schedule = hiro_module('exec.schedule_probe')
        active = hiro_module('devices.active')
        device = active.device
        hiro_module('exec.exam').SCHEDULE_PROBED.add(self.label)
        result = schedule.probe(image, exam=self.label, shoot=device.screenshot, click=device.click,
            ocr_boxes=hiro_module('produce.ops').ocr_boxes, is_exam=schedule.back_in_exam,
            read_panel=reader or hiro_module('vision.schedule').read_schedule_panel,
            swipe=device.swipe, total_turns=turns, sleep=active.sleep,
            log=lambda event, *, image=None, **details: self.log(dict(event=event, **details)))
        panel = result.get('panel') or {}
        self.log(dict(event='hiro_exam_opening_schedule', exam=self.label,
                      opened=result.get('opened'), closed=result.get('closed'), current_turn=panel.get('current_turn'),
                      multipliers=panel.get('permil') or {}))
        if panel:
            self.apply_opening_schedule(panel)
        return panel

    def bind_opening(self, image):
        _, upstream = load_native_tower()
        from hiro.search.exam_env import audition_row, lesson_levels_by_clear

        tables = cultivation_master()
        idol, = [row for row in tables['IdolCard'] if row['id'] == self.entry.idol]
        plan = _PLANS[idol['planType']]
        turns = self.remaining_turns(image)
        if turns is None:
            return None
        label = getattr(self, 'label', None)
        schedule = hiro_module('exec.schedule_probe')
        if (schedule.enabled() and schedule.should_probe(label)
                and label not in hiro_module('exec.exam').SCHEDULE_PROBED
                and getattr(self, 'recovered_position', None) is None):
            self.probe_opening_schedule(image, turns)
            image = self.capture()
        if self.entry.max_stamina is None:
            self.entry.max_stamina = _stamina(self.ocr(image, roi=(480, 130, 240, 135)))
            if self.entry.max_stamina is None:
                raise ValueError('cultivation_exam_max_stamina_unread')
        self.lesson = self.read_lesson_goal(image)
        gimmick = None
        if self.lesson is not None:
            attr = _lesson_attribute(image)
            if attr is None or self.lesson['goal'] != 'clear' or self.lesson['left'] is None:
                return None
            kinds_to_read = (self.entry.lesson_kind,) if self.entry.lesson_kind else ('normal', 'sp', 'hard')
            levels = [(kind, row) for kind in kinds_to_read
                      for row in lesson_levels_by_clear(self.entry.produce, self.entry.idol, kind, self.lesson['left'], turns)
                      if row['limitTurn'] == turns]
            kinds = {kind for kind, _ in levels}
            if len(kinds) != 1:
                raise ValueError('cultivation_exam_lesson_master_ambiguous')
            kind = kinds.pop()
            step = 1 + ATTRIBUTES.index(attr) * 3 + ('normal', 'sp', 'hard').index(kind)
            exam = dict(step=step, lesson=True, crit=[0, 0, 0])
            bonus = (1000, 1000, 1000)
            self.timeline = {turn: TowerTurnHint(turn, attr) for turn in range(1, turns + 1)}
            self.lesson_base = self.lesson['parameter']
            if self.lesson_base is None:
                return None
        else:
            if self._audition_attribute(image) is None:
                return None
            binding = self.bind_audition_opening(image, turns, tables, upstream, audition_row)
            if binding is None:
                return None
            exam, bonus, row = binding
            observed = (getattr(self, 'opening_panel', None) or {}).get('permil') or {}
            bonus = tuple(observed.get(attr) or value for attr, value in zip(('Vo', 'Da', 'Vi'), bonus, strict=True))
            gimmick = row.get('produceExamGimmickEffectGroupId') or None
        exam.update(produce=self.entry.produce, idol=self.entry.idol, plan=PLAN_CODES[plan.value])
        self.configure_resources(image, plan, turns, bonus, gimmick)
        return exam

    def configure_resources(self, image, plan, turns, bonus, gimmick):
        self.loadout = SimpleNamespace(idol=FormationIdol(self.entry.idol, plan, None),
            overview=SimpleNamespace(turns=turns, multiplier_permils=bonus, max_stamina=self.entry.max_stamina),
            exam_type=0 if self.lesson is not None else 1)
        self.multipliers = bonus
        drinks_path = _data('p_drinks.csv')
        items_path = _data('p_items.csv')
        cards = read_exam_card_catalog(plan, native=True)
        drinks = compile_drink_catalog(drinks_path, plan_type=plan).drinks
        self.item_catalog = compile_item_catalog(items_path, plan_type=plan)
        self.kernel = PythonNiaProKernel(cards, drinks, self.item_catalog.items)
        observed_items = self._native_item_bindings(image, plan, items_path)
        self.native_rules = NativeTowerRules(self.kernel, SimpleNamespace(identity=gimmick) if gimmick else None,
                                              items=observed_items)
        self.art = self._art()
        self.drink_reader = load_default_drink_icons(_data('hif_drink_icons'),
            (*tuple(row['id'] for row in self._csv(drinks_path)), EVENT_GREEN_JUICE_ID))
        self.deck_ids = ()
        self.unread_formation_cards = None

    def read_lesson_goal(self, image):
        return read_lesson_goal(image, self.ocr)

    def bind_audition_opening(self, image, turns, tables, upstream, audition_row):
        return bind_audition(self.entry, turns, tables, upstream.master(), audition_row,
                             upstream.score_bonus_permils, observed_bonus=self.opening_bonus)

    @staticmethod
    def _csv(path):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return tuple(csv.DictReader(stream))

    def _native_item_bindings(self, image, plan, items_path):
        _, upstream = load_native_tower()
        official = {row['id']: row for row in upstream.master().rows('ProduceItem')
                    if not row['id'].startswith('pitem_tower_')}
        by_name = defaultdict(list)
        for wire, row in official.items():
            by_name[row['name'].removesuffix('+'), row.get('isUpgraded', False)].append(wire)
        forms = {row['id']: wires[0] for row in self._csv(items_path) if row['mode'] == 'stage'
                 and row['plan'] in {'free', plan.value.lower()}
                 and len(wires := by_name[row['name'].removesuffix('+'), row['upgraded'] == 'TRUE']) == 1}
        if image is not None:
            state = getattr(getattr(self, 'session', None), 'state', None)
            produce = getattr(state, 'produce', None) or {}
            owned = ()
            if produce and produce.get('mode', self.entry.produce) == self.entry.produce:
                loadout, _ = hiro_module('search.loadout').run_loadout(produce, None)
                owned = tuple(wire for wire in loadout['items'] if wire in official)
            self._items(image, forms, owned)
            visible_wires = {forms.get(cid, cid) for cid in self.item_uses}
            for wire in owned:
                if wire not in visible_wires:
                    ids = [cid for cid, form in forms.items() if form == wire]
                    self.item_uses[ids[0] if len(ids) == 1 else wire] = None  # use the Rust master limit
                    visible_wires.add(wire)
        # A checkpoint's item keys belong to that exam. Bind them without importing new acquisitions.
        return {cid: forms.get(cid, cid) for cid in self.item_uses}

    def _items(self, image, metadata, owned=()):
        refs, crosswalk = load_hud_references(_data('hif_item_icons'), frozenset())
        layouts = [observe_frame(self.context, image, layout, refs, crosswalk) for layout in (REGULAR, COMPACT)]
        best = max(layouts, key=lambda rows: sum(bool(row['accepted_asset']) for row in rows))
        for row in best:
            found = set(row['candidates']) & metadata.keys()
            if len(found) > 1 and (same_run := {cid for cid in found if metadata[cid] in owned}):
                found = same_run
            if row['accepted_asset'] and len(found) == 1:
                cid, = found
                self.item_uses[cid] = row['remaining_uses']
        return {cid: metadata.get(cid, cid) for cid in self.item_uses}

    def _audition_attribute(self, image):
        return self.read_audition_attribute(image, (95, 38, 172, 62))

    def read_exam_position(self, image):
        if self.lesson is not None:
            lesson = read_lesson_goal(image, self.ocr)
            if lesson is None or lesson['parameter'] is None:
                return None, None
            return self.timeline[1].attribute, lesson['parameter'] - self.lesson_base
        rank = read_idol_road_live_ranking(image, self.ranking_number)
        score = rank['score'] if rank and rank['score'] is not None else self.score_reader(self.context, image)
        return self._audition_attribute(image), score

    def result_page_ready(self, image):
        return not (self.recognition('ProduceRecognitionHealthFlag', image)
                    or (self.lesson is not None and lesson_turns_shown(image, self.remaining_turns)))

    def read_result_page(self, image):
        if self.lesson is None:
            return read_exam_ranking(image, self.ocr) or self.read_unscored_failure(image)
        return read_lesson_result(self.ocr(image), self.timeline[1].attribute)

    def read_unscored_failure(self, image):
        if (self.lesson is None and self.entry.produce in _MODES
                and exam_failed_header(image, self.ocr)):
            return dict(rank=None, score=None, failed=True)
        return None

    def run_cultivation(self, *, hiro_session=None):
        if (result := getattr(self, 'recovered_result', None)) is not None:
            return result
        if getattr(self, '_restored_exam_box', None) is not None:
            exam = self.native_session.exam
            label = self.exam_label(exam)
            hiro_module('exec.exam').SCHEDULE_PROBED.add(label)
            if hiro_session is not None:
                state = hiro_session.state
                state.produce = {**(state.produce or {}), 'max_stamina': self.entry.max_stamina}
            return self.run_live_exam(exam=exam, hiro_label=label, hiro_session=hiro_session)

        def can_open(image):
            if not self.target('ProduceRecognitionSkipRound', image, HIF_SKIP_RECOGNITION):
                return None
            return self.bind_opening(image)

        exam = self.poll(can_open, 'cultivation-opening-master')
        self.live_screen = self.poll(self.observe_live, 'cultivation-opening-hud')
        return self.run_live_exam(exam=exam, hiro_label=self.exam_label(exam), hiro_session=hiro_session)

    def exam_label(self, exam):
        if exam.get('lesson'):
            attr, kind = divmod(exam['step'] - 1, 3)
            code = ('Vo', 'Da', 'Vi')[attr]
            options = [{'oikomi': True}] if kind == 2 else []
            return hiro_module('runtime.hajime').lesson_label(code, SimpleNamespace(sp=kind == 1), options)
        phase = next(phase for phase, key in _PHASES.items() if key == exam['step'])
        if self.entry.produce in hiro_module('runtime.nia_sample').MODES.values():
            suffix = f'#audition-{self.entry.audition_number}' if self.entry.audition_number is not None else ''
            return f'nia-{phase}{suffix}'
        return f'hajime-{phase}'
