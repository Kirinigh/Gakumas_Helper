"""One Maa input chain for all native exams. Hosts only choose the existing record store."""

from dataclasses import asdict

from ..high_score.contracts import ActionKind


def _committed_input(host, record):
    """Notify the owning session only after a successful save or validated rebind."""
    session = getattr(host, 'native_session', None)
    observer = getattr(session, 'on_committed_input', None)
    if observer is not None:
        observer(session, record)


class ExamCheckpoint:
    @staticmethod
    def needs_reobservation(saved, current):
        # Slots 7 and 8 are the availability masks. The fresh frame supplies
        # those directly. Other changes must start from the saved position.
        previous = saved['frame']
        return previous[:7] != current[:7] or previous[9:] != current[9:]

    def restore_idle_screen(self, box, saved, before, image, fresh, *, grades=None, exchange=None):
        """Give the live observer the same prior screen it would have without a restart."""
        from .maa_host import ExamScreen

        self.live_screen = ExamScreen(before, tuple(map(tuple, saved.get('boxes', ()))), None, {})
        if grades:
            request = self.native_session.observed_grades(
                box.request, fresh.observation, grades, visible_titles=fresh.visible_titles)
            if request is None:
                return False
            corrected = fresh
        else:
            # A replacement that lost a retained card needs an actual
            # preceding effect. Never explain it via a free hand reorder.
            observed = (exchange(image, box.request, before, fresh) if exchange is not None else
                        self.reobserve_visible(image, box.request, fresh))
            if observed is None:
                return False
            request, corrected = observed
        box.reobserve_idle(request)
        self.accept_live_screen(corrected, request)
        return True

    def _read_position(self):
        return self.exam_position_cache().committed_position()

    def _write_position(self, position):
        self.exam_position_cache().record_position(position)

    def _begin_tap(self, point, purpose):
        from .receipts import tap_intent, begin_exam_tap, require_bound_action

        action = getattr(self, 'dispatched_exam_action', None)
        if action is None or self.exam_position_cache() is None:
            return
        phase = getattr(self, 'exam_tap_phase', None) or 'primary'
        saved_frame = getattr(self, '_saved_exam_frame', None)
        if saved_frame is not None:
            raw = self._read_position()
            if not raw or raw.get('pending') or raw['frame_id'] != saved_frame or raw['run'] != self.position_owner:
                raise ValueError('考试输入前态已变化，保留原有回执。')
            require_bound_action(raw, action)
            raw['pending'] = dict(action=asdict(action), job=None, confirmed=False, run=self.position_owner, taps=[])
            if target := getattr(self, 'dispatched_card_target', None):
                raw['pending']['card_target'] = tuple(target)
            self.pending_record = raw
        raw = getattr(self, 'pending_record', None)
        if raw is None:
            raise ValueError('考试输入缺少已提交的前态。')
        tap = tap_intent(phase=phase, frame=self.frame_id, point=point, purpose=purpose, run=self.position_owner)
        begin_exam_tap(raw['pending'], action, tap)
        self.write_pending_record()
        self._saved_exam_frame = None
        return raw['pending']

    def _finish_tap(self, pending, job):
        from .receipts import finish_exam_tap

        if pending is not None:
            job = finish_exam_tap(pending, job)
            self.write_pending_record()
        return job

    def write_pending_record(self):
        if lifecycle := getattr(getattr(self, 'native_session', None), 'strategy_session', None):
            self.pending_record['strategy'] = lifecycle.checkpoint()
        self._write_position(self.pending_record)
        _committed_input(self, self.pending_record)

    def record_card_confirmation(self, job):
        from .receipts import verify_card_confirmation

        if (raw := getattr(self, 'pending_record', None)) is not None:
            job = verify_card_confirmation(raw['pending'], job)
            if raw['pending']['confirmed'] is False:
                raw['pending']['confirmed'] = job
                self.write_pending_record()

    def record_native_choice(self, menu, receipt):
        from .receipts import verify_choice_confirmation

        raw = getattr(self, 'pending_record', None)
        progress = raw['pending'].get('choice_progress') if raw is not None else None
        if progress is not None:
            verify_choice_confirmation(menu, progress, receipt)
        self.native_session.record_choice(menu, receipt)
        self.log(dict(event='idol_road_native_choice_receipt', **vars(receipt)))
        if raw is not None:
            raw['pending'].setdefault('choices', []).append(asdict(receipt))
            if progress is not None:
                raw['pending'].setdefault('choice_steps', []).append(progress['steps'])
            if menu.effect_type == 9 and 0 < len(receipt.slots) < menu.maximum:
                raw['pending']['move_limit'] = {'move_job': receipt.job_id}
            else:
                raw['pending'].pop('move_limit', None)
            raw['pending'].pop('choice_progress', None)
            raw['pending'].pop('choice_scrolls', None)
            raw['pending']['awaiting_choice_close'] = True
            self.write_pending_record()

    def choice_closed(self):
        if (raw := getattr(self, 'pending_record', None)) is not None and raw['pending'].pop('awaiting_choice_close', None):
            self.write_pending_record()

    @staticmethod
    def _prior_frame(saved):
        from ..idol_road_status import VisibleStatus
        from ..idol_road_runtime import TowerFrame

        turns, attr, score, hp, genki, hand, drinks, playable, bottles, statuses, slots = saved['frame']
        key = f"{saved.get('run', 'committed')}:{saved.get('frame_id', 'before')}"
        return TowerFrame(key, turns, attr, score, hp, genki, tuple(hand),
            tuple(map(tuple, drinks)), tuple(playable), None if bottles is None else tuple(bottles),
            saved.get('end_available', True), saved.get('skip_recovery'), tuple(map(tuple, statuses)),
            tuple(VisibleStatus(*row[:7], tuple(row[7]), row[8], row[0] in saved.get('faint_slots', ())) for row in slots),
            frozenset(saved.get('explicit_upgrade_slots', ())), frozenset(saved.get('estimated_upgrade_slots', ())))

    def bind_dispatched_exam_action(self, before, saved):
        from .maa_host import ExamScreen
        from .policies import confirmed_dispatch
        from ..idol_road_native import ChoiceReceipt
        from ..high_score.hif_mcts_cache import action_from_json

        pending = saved['pending']
        box = self._restored_exam_box
        request, action = box.request, action_from_json(pending['action'])
        self.live_screen = ExamScreen(before, tuple(map(tuple, saved['boxes'])), None, {})
        box.bind_restored_action(request, action, self.native_session.legal_actions(request, before),
                                 confirmed=confirmed_dispatch(pending))
        if pending.get('confirmed') and getattr(self, 'algorithm', None) == 'gakumas-engine':
            tap = next(row for row in pending['taps'] if row['phase'] == 'card-confirm')
            self.native_session.confirm_engine_card(
                request, action, tap['job'], before, f"{tap['run']}:{tap['frame']}")
        if action.kind is ActionKind.USE_DRINK and any(t['phase'] == 'drink-use' and t['job'] for t in pending['taps']):
            self.native_session.confirmed_drink = request.snapshot_id, action
        if pending.get('move_cards'):
            self.native_session.bind_observed_move_cards(request, action, pending['move_cards'],
                                                         confirmed_card=bool(pending.get('confirmed')))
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
        _committed_input(self, saved)
