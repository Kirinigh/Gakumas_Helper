"""Bind an independently observed opening choice before the first proposal."""

from agent.route.battle_policy import CHINAI_PROFILE

from .memory import ExamJournal
from .dialogs import battle_dialog_header
from .session import TargetChanged
from ..exam_hud import battle_choice_buttons
from .visible_moves import VisibleMoves
from .screen_receipt import snapshot


class OpeningHold:
    """The normal first deal has one direct hand-entry move, from deck to Hold.

    A choice can precede both SKIP and the first DecisionBox. Keep the original
    owner's sub-jobs until the HUD and opening inventory have both been bound.
    """

    def __init__(self, host, label, *, session=None, cache=None, saved=None):
        from .ports import TurnMemory

        self.host, self.label, self.cache = host, label, cache
        self.moves = VisibleMoves(self, self._tap, check_targets=self._check_copies)
        self.ocr, self.log = host.ocr, host.log
        self.position_owner = getattr(host, 'position_owner', None)
        self.journal = ExamJournal(session, label, self.log)
        self.memory = self.journal.open(TurnMemory(label))
        if self.journal.screen_pending is not None and saved is None:
            raise ValueError('screen_exam_resume_pending')
        if saved is not None:
            self.moves.restore(saved['moves'])

    @property
    def frame_id(self):
        return self.host.frame_id

    def save_screen_pending(self):
        record = snapshot(None, self.moves.snapshot())
        if record is not None:
            record['moves']['opening_hold'] = True
        if self.cache is not None:
            self.cache.record_opening_hold(record)
        else:
            self.journal.save(self.memory, screen_pending=record)

    def _tap(self, x, y, *, phase):
        def revalidate(image):
            return self.moves.same_target(image, (x, y), phase)

        return self.host.click((x, y), purpose=phase, revalidate=revalidate,
                               prepare=lambda: self.moves.before_dispatch(self.frame_id))

    def _check_copies(self, targets):
        loadout = getattr(self.host, 'loadout', None)
        if not getattr(loadout, 'mixed_instances', None):
            return
        # The visible slot is in the choice grid, not the original formation.
        # Reuse the same mixed-form check as the ordinary engine hand.
        for slot, (wire, grade, _) in targets.items():
            forms = self.host.native_rules.cards.get((wire, grade), ())
            loadout.check_visible_instances((f'formation:{i}', slot)
                                            for i, cid in enumerate(self.host.deck_ids) if cid in forms)

    def read(self, image):
        from ..hiro_maa_exam import hiro_maa_vision, _guard_exam_clicks

        try:
            with hiro_maa_vision(self.host.ocr), _guard_exam_clicks(self.host, self.label, opening_frame=image):
                return self.moves.handle(image, from_action=False, opening_hold=True)
        except TargetChanged:
            return True

    def selected(self, rules, *, binding=False, reviewed=None):
        panel = self.moves.panel
        if not panel or not self.moves.receipts:
            return ()
        confirmed = ('confirm-move-choice', None) in panel.sent
        if not confirmed and not binding:
            return ()
        if (panel.move.destination != 7 or len(panel.targets) != 1 or not self.moves.independent
                or confirmed and self.moves.receipts[-1]['phase'] != 'confirm-move-choice'):
            raise ValueError('screen_move_receipt_mismatch')
        self._check_copies(panel.targets)
        wire, grade, _ = next(iter(panel.targets.values()))
        choices = rules.cards.get((wire, grade), ())
        if len(choices) != 1:
            raise ValueError('idol_road_opening_held_card_unverified')
        # A selection job can be a preview. The HUD alone does not attest
        # the destination. An actual Hold zone read can settle that gap.
        if (not confirmed or reviewed is not None) and tuple(choices) != reviewed:
            raise ValueError('idol_road_opening_held_card_unverified')
        return tuple(choices)

    def finish(self):
        self.moves.finish()
        self.save_screen_pending()


def observe_opening_hold(host, image, *, session=None, cache=None):
    """Read the actual independent prompt only while awaiting the first playable HUD."""
    if (getattr(host, 'native_session', None) is not None or getattr(host, 'pending_record', None) is not None
            or getattr(host, 'algorithm', None) in ('recorded', CHINAI_PROFILE)):
        return False
    label = getattr(host, 'label', None)
    if not label and getattr(host, 'native_rules', None) is not None:
        label = f'tower-{host.loadout.overview.layer}'
    if not label or label.startswith('tops-'):
        return False
    current = getattr(host, 'opening_hold', None)
    if current is None:
        saved = None
        if not getattr(host, '_opening_hold_checked', False):
            saved = (cache.read_opening_hold() if cache is not None else ExamJournal.opening_hold(session, label))
            host._opening_hold_checked = True
        if saved is not None:
            current = host.opening_hold = OpeningHold(host, label, session=session, cache=cache, saved=saved)
    if (getattr(image, 'shape', None) != (1280, 720, 3) or battle_choice_buttons(image) is None
            or battle_dialog_header(image) is not None):
        return False
    if current is None:
        current = OpeningHold(host, label, session=session, cache=cache)
    if current.read(image):
        if current.moves.panel is not None:
            host.opening_hold = current
        return True
    return False


def opening_held_cards(host, *, binding=False):
    move = getattr(host, 'opening_hold', None)
    reviewed = getattr(host, 'reviewed_holds', None)
    if move is not None:
        picked = move.selected(host.native_rules, binding=binding, reviewed=reviewed)
        if picked:
            return picked
    return reviewed or ()


def _hold_on_draw(master, card):
    from gakumas_exam.effects import ET, MOVE
    from gakumas_exam.difftrig import MOVE_TRIGGER

    row = card.row()
    if row.get('moveEffectTriggerType') not in (MOVE_TRIGGER['Hand'], MOVE_TRIGGER['Draw']):
        return False
    for key in row.get('moveProduceExamEffectIds') or ():
        effect = master.effect(key)
        if (effect and effect.get('effectType') == ET['ExamCardMove'] and effect.get('pickRangeType') == 1
                and effect.get('movePositionType') == MOVE['Hold']):
            return True
    return False


def align_opening_hold(exam, deck):
    """Discard only the trial deal's automatic choice, never another item's grant.

    Hiro's setup can draw a different opening hand and automatically move a
    card to Hold before control returns to the native host. Reconcile the
    same physical copies as the public opening and leave the suffix unordered.
    """
    held = [ref.instance_id for ref in deck.held]
    hand = {ref.instance_id for ref in deck.hand}
    cards = {c.guid: c for zone in ('hand', 'deck', 'hold') for c in exam.zones[zone]}
    sources = [c for c in cards.values() if _hold_on_draw(exam.master, c)]
    if not held and not any(c.move_used_in_turn for c in sources):
        return
    if any(key not in cards for key in held):
        raise ValueError('idol_road_native_zone_mismatch')
    for source in sources:
        source.move_used_in_turn = bool(held) and source.guid in hand
    pool = exam.zones['deck'] + exam.zones['hold']
    exam.zones['deck'] = [c for c in pool if c.guid not in held]
    exam.zones['hand'] = [c for c in exam.zones['hand'] if c.guid not in held]
    exam.zones['hold'] = [cards[key] for key in held]
