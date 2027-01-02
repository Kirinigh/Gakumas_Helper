"""Screen-only exam observation and advice. The caller owns every input and receipt."""

import time
from functools import cached_property
from dataclasses import dataclass
from collections.abc import Callable

from .hand import hand_or_empty
from ..exam_hand import anchor_exam_hand
from ..hif_card_retry import read_exam_select_markers
from ..high_score.policy_factory import build_battle_policy


def game_recommendation(host, *, opening_drinks=False):
    """Keep game recommendations usable even when no card name or deck is known."""
    policy = build_battle_policy('recommended', backend='visible', opening_drinks=opening_drinks)
    started = time.monotonic()

    def choose(frame, state):
        # The detector centres a full card on the letter. Its left-half tap
        # rectangle is 57 px wide and centred 29 px away (outside half of 57).
        cards = [(slot, (getattr(card, 'letter', None) or card.rect).center.x, card.rect.x2 - card.rect.x1)
                 for slot, card in enumerate(frame.cards) if card is not None and card.available]
        visible = dict(cards=cards, drinks=[drink.slot for drink in state.drinks], blocked=state.blocked)
        early = policy.before_cards(**visible)
        if early is not None or not any(f'play:{slot}' not in state.blocked for slot, _, _ in cards):
            return early
        match = host.context.run_recognition('ProduceRecognitionCards', frame.img)
        rows = getattr(match, 'all_results', ()) if getattr(match, 'hit', False) else ()
        anchored = anchor_exam_hand(frame.img, rows, host) or rows
        return policy.choose(**visible, wait_elapsed=time.monotonic() - started >= 15.,
                             rows=((row.label, row.score, row.box[0], row.box[2]) for row in anchored))

    return choose


def _hud(image, host):
    from agent.production.vision import hif
    from agent.production.vision import ui_templates as vision_ui_templates
    from agent.production.perception import lesson as perception_lesson
    fields = hif.read_hif_hud(image, fallback=True)
    for key, name in (('remaining_turns', 'RemainingTurns'), ('hp', 'Hp'), ('genki', 'Genki')):
        if fields[key] is not None:
            continue
        box = vision_ui_templates.box(f'InProduce.InLesson.Box{name}')
        value = perception_lesson._read_int(image, box)
        if value is not None and key == 'remaining_turns':
            fields['turn_dial'] = value
            extra = hif.read_extra_turns(image, hif.EXAM_CACHE)
            value = value + extra if extra is not None else None
        fields[key] = value
    turns, hp, genki = fields['remaining_turns'], fields['hp'], fields['genki']
    if turns is None:
        return (turns, hp, genki), None
    # The native reader keeps the last digit at the right viewport edge.
    # A conflicting value without evidence of truncation remains unknown.
    read_genki = getattr(host, 'read_genki', None)
    if callable(read_genki) and (genki is None or 100 <= genki < 1000):
        wide = read_genki(image)
        if type(wide) is int and wide >= 0 and wide != genki:
            genki = wide if genki is None or wide // 10 == genki else None
    # A screen resume need not have an opening loadout. The native stamina
    # reader requires its real maximum to validate the digits.
    overview = getattr(getattr(host, 'loadout', None), 'overview', None)
    if hp is None and getattr(overview, 'max_stamina', None) and callable(getattr(host, 'read_stamina', None)):
        hp = host.read_stamina(image)
    return (turns, hp, genki), fields.get('turn_dial')


def _ranking(host, label, image, raw):
    """Bind only the player's live column. A short finals strip keeps its own rivals."""
    read_number = getattr(host, 'ranking_number', None)
    if not callable(read_number) or label.startswith(('lesson-', 'hajime-lesson')):
        return raw
    six = label.startswith('tower-') or raw.get('tower') is not None
    prior_rank, prior_score = raw.get('my_rank_index'), raw.get('my_score')
    if not six and (prior_rank is None or prior_score is not None):
        return raw
    from ..idol_road_battle import read_idol_road_live_ranking

    bar = read_idol_road_live_ranking(image, read_number, hiro=True, include_columns=True)
    if bar is None:
        return raw
    rank, score = bar['rank'], bar['score']
    columns = bar.get('scores')
    if (type(rank) is not int or not 1 <= rank <= 6 or (prior_rank is not None and rank != prior_rank)
            or type(score) is not int or score < 0 or not columns or len(columns) != 6
            or columns[rank - 1] != score):
        return dict(raw, my_score=None, my_score_read={'note': 'player_column_unresolved'})
    # A single OCR fragment such as 29 can be the tail of 8629. Unrelated
    # digits in two reads of the same column cannot establish a score.
    if (prior_score is not None and prior_score != score
            and not (prior_score and str(score).endswith(str(prior_score)))):
        return dict(raw, my_score=None, my_score_read={'note': 'player_score_conflict'})
    updated = dict(raw, my_score=score, my_rank_index=rank, my_score_read={'note': bar['source']})
    if six:
        updated['npc_scores'] = [value for i, value in enumerate(columns, 1) if i != rank]
        updated['tower'] = dict(my_rank=rank, my_score=score, scores=columns, top_score=columns[0])
    return updated


@dataclass(frozen=True)
class _CardRect:
    """Preserve Hiro's left-half tap box and expose the host's width convention."""
    x1: int
    y1: int
    x2: int
    y2: int
    center: object

    @property
    def width(self):
        return self.x2 - self.x1


def _read_drinks(image, cache, weak_points):
    """Only an observed empty slot can prove a bottle disappeared after use."""
    from agent.production import master
    from agent.production.vision import items
    rows = items.read_drink_slots(image, cache=cache)
    bottles, observed = {}, {}
    for slot, (cx, _) in enumerate(items.DRINK_CENTERS):
        matches = [row for row in rows if row.get('slot') == slot]
        if len(matches) != 1:
            observed[slot] = None
            continue
        row, = matches
        if row['state'] == 'empty':
            continue
        observed[slot] = None
        if row['state'] == 'unknown':
            from ..drink_icons import weak_slot_point

            if point := weak_slot_point(image, slot, row):
                weak_points[slot] = point
            continue
        if row['state'] != 'drink' or not row.get('asset'):
            continue
        drink = master.drink_by_asset(row['asset'])
        if drink is None or not drink.id or row.get('drink_id', drink.id) != drink.id:
            continue
        x, y, width, height = row['rect']
        if row['center'][0] != cx or (x + width // 2, y + height // 2) != tuple(row['center']):
            continue
        observed[slot] = drink.id
        if row.get('available') is True:
            bottles[slot] = drink, tuple(row['rect'])
    return bottles, tuple(observed.items())


@dataclass
class ScreenFrame:
    img: object
    t: float
    remaining: int | None
    hp: int | None
    genki: int | None
    cards: list
    bottles: dict
    drink_slots: tuple
    empty_hand: bool | None = None
    read_ranking: Callable | None = None
    weak_points: dict | None = None
    turn_dial: int | None = None

    @cached_property
    def floating(self):
        from agent.production.vision import hand_slots as vision_hand_slots

        return vision_hand_slots.played_card_floating(self.img)

    @property
    def drinks(self):
        """The advisor's compact list. Physical slot lookup always uses bottles."""
        return list(self.bottles.values())

    @cached_property
    def raw(self):
        # Full status and card reads are unnecessary for stability checks.
        from agent.production.defaults import exam_state as defaults_exam_state

        raw = defaults_exam_state.read_screen(self.img)
        if self.read_ranking is None or raw.get('error') or raw.get('hand_layout') == 'overlay':
            return raw
        return self.read_ranking(self.img, dict(raw, genki=self.genki))

    @property
    def score(self):
        return self.raw.get('my_score')

    @property
    def hand(self):
        rows = self.raw.get('hand')
        return rows if rows is not None and len(rows) == len(self.cards) else None

    def hand_views(self):
        from agent.production.vision import observe as vision_observe

        return vision_observe.battle_observation({'hand': self.hand})['hand']

    @property
    def signature(self):
        hand = tuple((card.card.name if card and card.card else None, card.available if card else None)
                     for card in self.cards)
        return self.remaining, self.hp, self.genki, hand, self.drink_slots


class ScreenReader:
    """One visible exam. No rule engine, controller or hidden deck is required."""

    def __init__(self, host, *, policy, opening_drinks=False):
        from agent.production.brain import battle as brain_battle

        self.host = host
        self._label, self._hud_frame = '', None
        self.session = self.last_state = self._proposal = self._decision_turn = None
        self._cache = getattr(host, '_screen_attempt_cache', None)
        if policy == 'recommended':
            self._recommend = game_recommendation(host, opening_drinks=opening_drinks)
            self._brain = brain_battle.BattleBrain(None)
        elif policy == 'hiro-screen':
            self._brain, self._advisor, self._recommend = build_battle_policy(
                policy, backend='screen', host=host, opening_drinks=opening_drinks)
        else:
            raise ValueError('decision_box_unknown_profile')

    def new_memory(self, label):
        self._label, self._hud_frame = label, None
        self.last_state = self._proposal = self._decision_turn = None
        return self._brain.new_memory(label)

    def _ranking(self, image, raw):
        return _ranking(self.host, self._label, image, raw)

    def frame(self, image):
        observed = time.monotonic()
        from agent.production.vision import hif
        hud, dial = _hud(image, self.host)
        self._hud_frame = image, hud
        cards = [hif.HandCard(_CardRect(*c.rect, c.rect.center), c.letter, c.available, c.card)
                 if c is not None else None for c in hif.hand_cards(image, cache=hif.EXAM_CACHE)]
        weak_points = {}
        return ScreenFrame(image, observed, *hud, cards, *_read_drinks(image, hif.EXAM_CACHE, weak_points),
                           read_ranking=self._ranking, weak_points=weak_points, turn_dial=dial)

    def signature(self, image):
        from agent.production.vision import hand_slots as vision_hand_slots

        letters = vision_hand_slots.card_letters(image)
        if not letters:
            return None
        hud = (self._hud_frame[1] if self._hud_frame is not None and self._hud_frame[0] is image
               else _hud(image, self.host)[0])
        positions = tuple(sorted((int(r.x1) // 8, int(r.y1) // 8) for r in letters))
        return (hud, positions) if hud[0] is not None else None

    def _selection(self, image):
        return read_exam_select_markers(self.host.context, image, read_strip=getattr(self.host, 'read_hand_strip', None))

    def selects(self, image):
        marks, _ = self._selection(image)
        return tuple((x + w // 2, y + h // 2) for x, y, w, h in marks)

    def usable(self, frame):
        return frame.remaining is not None and hand_or_empty(self.host, frame)

    def drink_point(self, frame, slot):
        visible = frame.bottles.get(slot)
        # The port can wait for a quiet frame before opening. The same bottle
        # on the next turn no longer belongs to the original decision.
        if self.last_state is None or frame.remaining != self._decision_turn or frame.floating:
            return None
        expected = [d.drink_id for d in self.last_state.drinks if d.slot == slot]
        if visible is None:
            return (frame.weak_points or {}).get(slot) if len(expected) == 1 else None
        drink, (x, y, width, height) = visible
        return (x + width // 2, y + height // 2) if expected == [drink.id] else None

    def physical_slot(self, frame, token):
        """Validate an already physical slot. Do not search by title, ID or list index."""
        if (self.last_state is None or token in self.last_state.blocked
                or frame.remaining != self._decision_turn or frame.floating):
            return None
        for slot, card in enumerate(frame.cards):
            if token == f'play:{slot}' and card is not None and card.available:
                return slot if sum(c.slot == slot for c in self.last_state.hand) == 1 else None
        for drink in self.last_state.drinks:
            if token == f'drink:{drink.slot}' and self.drink_point(frame, drink.slot) is not None:
                return drink.slot
        return None

    def decide(self, frame, memory, *, advisor=None, force_skip=False):
        from agent.production import contracts
        from agent.production.brain import cards as brain_cards
        from agent.production.brain import rules as brain_rules

        self.last_state = self._proposal = self._decision_turn = None
        if not self.usable(frame) or frame.floating:
            return None
        frame.raw = self.host.fill_hiro_hand_slots(frame.img, frame.raw, frame.cards)
        from agent.production.defaults import exam_state as source
        layout = frame.raw.get('hand_layout')
        if layout in source.OVERLAY_LAYOUTS or (layout in ('partial', 'shifted') and self._selection(frame.img)[1]):
            return None
        fields = source.screen_fields(frame.raw, self.session, img=frame.img)
        conflicts = self.session.state.conflicts if self.session is not None else None
        state = source.screen_state(memory, None, fields, frame, conflicts=conflicts)
        if self._cache is not None:
            self._cache.screen_exam_opened()
            self._cache = None
        drink_view = brain_cards.drink_view
        state.drinks = [drink_view(slot, drink) for slot, (drink, _) in frame.bottles.items()]
        self.last_state = state
        self._decision_turn = frame.remaining
        if force_skip:
            # Hiro's three-miss recovery is independent of a card suggestion.
            # Retain the observed turn without creating a proposal for a different action.
            return 'skip' if 'skip' not in state.blocked else None
        pick = None
        if advisor is not None:
            from .advisor_view import screen_view

            # The game-recommended route can legally play an unnamed card.
            # Do not collapse an unread hand into a forced skip for the advisor.
            allowed = state.legal_actions()
            if self._recommend is not None:
                allowed = [f'play:{i}' for i in range(len(frame.cards))] + [
                    key for key in allowed if not key.startswith('play:')]
            keys = tuple(key for key in allowed if key == 'skip' or self.physical_slot(frame, key) is not None)
            produce = getattr(getattr(self.host, 'entry', None), 'produce', None)
            pick = advisor.decide(self._label, keys, lambda: screen_view(frame, state, keys), produce=produce)
        if pick is not None:
            token = keys[pick]
            choice = brain_rules.Decision(token, '', 'plugin')
        elif self._recommend is not None:
            token = self._recommend(frame, state)
            if token is None:
                return None
            choice = brain_rules.Decision(token, '', 'game-recommended')
        else:
            action = contracts.Action
            legal = [action.from_legal(key) for key in state.legal_actions()]
            if not legal:
                return None
            choice = self._advisor.decide(state, memory, None, legal).to_battle()
            token = choice.action
        if token in state.blocked or (token != 'skip' and self.physical_slot(frame, token) is None):
            return None
        self._proposal = memory, choice
        return token

    def retract(self, memory):
        """A click lost during settlement invalidates the plan, not the prior play."""
        self._proposal = None
        memory.plan = []

    def commit(self, memory, token):
        """The caller has observed the effect. Consume only this proposal, once."""
        if self._proposal is None or self._proposal[0] is not memory or self._proposal[1].action != token:
            raise ValueError('screen_exam_action_mismatch')
        _, choice = self._proposal
        self._proposal = None
        self._brain.commit(self.last_state, memory, choice)
