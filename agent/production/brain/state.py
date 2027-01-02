"""GKH 屏幕考试的单帧决策状态和可续接记忆。

字段、观测判定与道具语义参照 matto49/hiro-gakumas-hero df0d2ae9
brain/state.py (AGPL-3.0-or-later)。由宿主在获得动作回执后记账。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from dataclasses import field, asdict, fields, replace, dataclass

if TYPE_CHECKING:
    from .cards import CardView, DrinkView

REMAINING_MAX = 28  # 最长塔题 25 回合，开局允许 3 个追加回合
SCORE_MAX = 10_000_000
_ATTR = {'vocal': 'Vo', 'dance': 'Da', 'visual': 'Vi', 'Vo': 'Vo', 'Da': 'Da', 'Vi': 'Vi'}
EXAM_FIELDS = (
    'remaining_turns', 'hp', 'genki', 'motivation', 'impression', 'score', 'buffs', 'attr',
    'multiplier_permil', 'npc_scores', 'my_rank_index', 'deck_count', 'pitem_charges', 'statuses', 'stance',
)


def plausible_remaining(last, new, pending, *, resync=False, unread=0, left_exam=False, cap=REMAINING_MAX):
    """返回本拍采信值、下拍待确认值和冲突说明。缺读不消耗待确认值。"""
    if new is None:
        return None, pending, None
    if cap is not None and new > cap:
        return None, pending, f'剩余回合读数 {new} 超过上限 {cap}，按未识别处理'
    if last is None or resync or last - max(unread, 0) - 1 <= new <= last + 1:
        return new, None, None
    if new > last and (left_exam or last <= 2):
        return new, None, f'剩余回合从 {last} 跳到 {new}，按新的一场采信'
    if pending is not None and abs(pending - new) <= 1:
        return new, None, f'上次采信 {last}，剩余回合连续两拍对得上（{pending} → {new}），采信'
    return None, new, f'剩余回合读数 {new} 与上次采信的 {last} 不符，本拍按未识别处理，下一拍再确认'


@dataclass
class IdolProfile:
    idol_id: str
    name: str
    playbook: str | None
    item_trigger_card: str | None = None
    item_charges: int = 0
    item_needs_high_hp: bool = False
    known_max_hp: dict = field(default_factory=dict)

    @staticmethod
    def is_half_hp(hp, max_hp):
        return None if hp is None or not max_hp else hp * 2 <= max_hp


CAMPUS_HIRO = IdolProfile('i_card-shro-3-007', 'Campus mode!! 広', 'campus_hiro',
                          'p_card-02-men-1_031', 5, True, {'hif': 33})
IDOLS = {CAMPUS_HIRO.idol_id: CAMPUS_HIRO}


def profile_from_master(idol_card_id: str) -> IdolProfile | None:
    import sqlite3

    from agent.production.state.context import catalog

    try:
        row = catalog().one('IdolCard', idol_card_id)
    except (LookupError, RuntimeError, OSError, ValueError, sqlite3.Error):
        return None
    if not row:
        return None
    display = f"{row.get('name') or idol_card_id}（{row.get('characterId') or '?'}）"
    return IdolProfile(idol_card_id, display, None)


def profile_for(idol: str | None) -> IdolProfile | None:
    if not idol:
        return None
    card_id = idol.replace('i_card-skin-', 'i_card-')
    return IDOLS.get(card_id) or profile_from_master(card_id)


def _triggers(item, card, charges, hp, maximum):
    if not (charges and item and item.item_trigger_card and card.card_id and card.card_id.startswith(item.item_trigger_card)):
        return False
    return not item.item_needs_high_hp or IdolProfile.is_half_hp(hp, maximum) is False


@dataclass
class Installed:
    name: str
    kind: str
    turns_left: int | None
    note: str = ''

    def advance(self, elapsed):
        if self.turns_left is None:
            return True
        if self.kind in ('sustained', 'delayed'):
            self.turns_left -= elapsed
        return self.turns_left > 0


@dataclass
class ExamMemory:
    exam: str
    turn: int = 0
    last_remaining: int | None = None
    installed: list[Installed] = field(default_factory=list)
    item_charges_left: int | None = None
    used_once: list[str] = field(default_factory=list)
    this_turn: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    plan: list[dict] = field(default_factory=list)
    expected_hand: list[str] | None = None
    actions_left: int = 1
    blocked: list[str] = field(default_factory=list)
    last_score: int | None = None
    repeat_pending: bool = False
    repeat_target: str | None = None
    attr_permil: dict = field(default_factory=dict)
    turn_genki: dict = field(default_factory=dict)
    max_hp: int | None = None
    max_hp_source: str | None = None
    hp_over: int | None = None
    resync_turn: bool = False
    pending_remaining: int | None = None
    unread_remaining: int = 0

    def to_dict(self):
        record = asdict(self)
        # 0 是有效的待确认回合数。
        for key, default in (('resync_turn', False), ('pending_remaining', None), ('unread_remaining', 0)):
            if record[key] == default:
                del record[key]
        return record

    @classmethod
    def from_dict(cls, d):
        record = {f.name: d[f.name] for f in fields(cls) if f.name in d}
        record['installed'] = [Installed(**value) for value in record.get('installed') or ()]
        return cls(**record)

    def set_max_hp(self, value, source):
        maximum = int(value or 0)
        if maximum <= 0:
            return False
        self.max_hp, self.max_hp_source = maximum, source
        return True

    def observe_hp(self, hp):
        previous, self.hp_over = self.hp_over, None
        maximum = self.max_hp
        if hp is None or maximum is None or hp <= maximum:
            return None
        if 2 * hp > 3 * maximum:
            return f'考试体力 {hp} 远超最大体力 {maximum}，按读错处理'
        if previous != hp:
            self.hp_over = int(hp)
            return f'考试体力 {hp} 超过最大体力 {maximum}，等下一帧确认'
        self.set_max_hp(hp, 'exam_hp_floor')
        return f'考试体力连续两帧为 {hp}，将最大体力从 {maximum} 调至 {hp}'

    def check_score(self, score):
        if score is not None:
            if score > SCORE_MAX:
                return None, f'分数读数 {score} 超过上限 {SCORE_MAX:,}，按未识别处理'
            if self.last_score is not None and score < self.last_score:
                return None, f'分数读数 {score} 比上一次的 {self.last_score} 还小，疑为识别掉位，按未识别处理'
            self.last_score = score
        return score, None

    def genki_gain_per_turn(self, remaining):
        current = self.turn_genki.get(str(remaining)) if remaining is not None else None
        if current is not None:
            for distance in (2, 1):
                previous = self.turn_genki.get(str(remaining + distance))
                if previous is not None:
                    return max(0., (current - previous) / distance)
        return None

    def observe_turn(self, remaining, *, deal_observed=False):
        if remaining is None:
            return False
        before, resync = self.last_remaining, self.resync_turn
        self.last_remaining, self.resync_turn = remaining, False
        if before is not None and remaining >= before and not deal_observed:
            return False  # 单独增加剩余回合不代表已换手。
        elapsed = before - remaining if resync and before is not None and not deal_observed else 1
        if self.turn > 0:
            self.installed = [effect for effect in self.installed if effect.advance(elapsed)]
        self.turn += elapsed
        self.plan, self.blocked, self.this_turn = [], [], []
        self.actions_left, self.expected_hand = 1, None
        return True

    def block(self, action):
        if action not in self.blocked:
            self.blocked.append(action)

    def _log(self, what):
        self.this_turn.append(what)
        self.history.append(f'T{self.turn} {what}')
        del self.history[:-30]

    def record_play(self, card: CardView, *, hp_before, profile: IdolProfile | None):
        tag = card.tags
        for active, kind, duration, note in (
            (tag.sustained_turns, 'sustained', tag.sustained_turns, ''),
            (tag.permanent_trigger, 'permanent', None, card.text),
            (tag.delayed_turns, 'delayed', tag.delayed_turns, ''),
        ):
            if active:
                self.installed.append(Installed(card.name, kind, duration, note))
        if tag.once:
            self.used_once.append(card.name)
        if card.category == 'active' and self.repeat_pending:
            self.repeat_pending, self.repeat_target = False, None
        bonus = _triggers(profile, card, self.item_charges_left, hp_before, self.max_hp)
        if bonus:
            self.item_charges_left -= 1
        self.actions_left += tag.extra_actions + int(bonus) - 1
        self._log(f'打 {card.name}')

    def record_drink(self, drink: DrinkView):
        if 'スキルカード使用数追加' in drink.text:
            self.actions_left += 1
        if drink.repeats_card:
            self.repeat_pending = True
            for step in self.plan:
                if step.get('action') == 'play' and step.get('card'):
                    self.repeat_target = step['card']
                    break
        self._log(f'喝 {drink.name}')

    def record_skip(self):
        self._log('跳过回合')

    def pending_genki_output(self, remaining):
        if remaining is not None and remaining <= 1:
            return []
        return [e for e in self.installed if e.kind == 'permanent' or (e.turns_left or 0) > 0]


def exam_kwargs(exam: dict | None):
    from .cards import CardView, DrinkView

    raw = exam or {}
    values = {name: raw.get(name) for name in EXAM_FIELDS}
    values['attr'] = _ATTR.get(raw.get('attr'))
    values['buffs'] = dict(raw.get('buffs') or {})
    if raw.get('attr_permil'):
        values['attr_permil'] = {_ATTR.get(key, key): value for key, value in raw['attr_permil'].items() if value}
    if values['multiplier_permil'] is None and raw.get('multiplier_pct') is not None:
        values['multiplier_permil'] = 10 * int(raw['multiplier_pct'])
    for key, view in (('hand', CardView), ('drinks', DrinkView)):
        values[key] = [view.from_dict(entry) for entry in raw.get(key) or ()]
    return values


def _multipliers(memory, profile, observed):
    current = observed.get('attr')
    rates = memory.attr_permil
    panel = observed.pop('attr_permil', None)
    # 说明页的倍率表不能被同帧残留的旧倍率覆盖。
    if panel:
        rates.update((name, int(value)) for name, value in panel.items() if value)
    elif current and observed.get('multiplier_permil'):
        rates[current] = observed['multiplier_permil']
    if current and rates.get(current) and (panel or observed.get('multiplier_permil') is None):
        observed['multiplier_permil'] = rates[current]
    observed.setdefault('attr_permils', rates.copy())
    if profile and ('trend' not in observed or observed.get('final_turn_permil') is None):
        from agent.production.state.knowledge import idol_trend

        try:
            order = tuple(idol_trend(profile.idol_id)[1])
        except LookupError:
            return
        observed.setdefault('trend', order)
        if order and observed.get('final_turn_permil') is None:
            observed['final_turn_permil'] = rates.get(order[0])


@dataclass
class BattleState:
    exam: str
    turn: int
    remaining_turns: int | None
    hp: int | None
    max_hp: int | None
    genki: int | None
    hand: list[CardView]
    drinks: list[DrinkView] = field(default_factory=list)
    motivation: int | None = None
    impression: int | None = None
    score: int | None = None
    buffs: dict = field(default_factory=dict)
    target_score: int | None = None
    public_info: str | None = None
    action_previews: list[dict] | None = None
    item_charges_left: int | None = None
    actions_left: int | None = None
    installed: list[Installed] = field(default_factory=list)
    this_turn: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)
    attr: str | None = None
    multiplier_permil: int | None = None
    npc_scores: list | None = None
    my_rank_index: int | None = None
    deck_count: int | None = None
    pitem_charges: int | None = None
    statuses: list | None = None
    stance: dict | None = None
    source: str = 'screen'
    repeat_pending: bool = False
    repeat_target: str | None = None
    score_note: str | None = None
    max_hp_note: str | None = None
    item_trigger_card: str | None = None
    item_needs_high_hp: bool = False
    final_turn_permil: int | None = None
    now_turn_permil: int | None = None
    genki_gain: float | None = None
    badge_notes: list = field(default_factory=list)
    attr_permils: dict = field(default_factory=dict)
    trend: tuple | None = None
    piles: dict | None = None
    hidden: dict = field(default_factory=dict)

    CORE = ('remaining_turns', 'hp', 'genki', 'motivation', 'impression', 'score')

    @classmethod
    def build(cls, memory: ExamMemory, profile: IdolProfile | None, **observed):
        if observed.get('pitem_charges') is not None:
            memory.item_charges_left = observed['pitem_charges']
        memory.set_max_hp(observed.pop('max_hp', None), 'observed')
        if note := memory.observe_hp(observed.get('hp')):
            observed['max_hp_note'] = note
        if 'score' in observed:
            observed['score'], note = memory.check_score(observed['score'])
            observed.setdefault('score_note', note)
        rem = observed.get('remaining_turns')
        if rem is not None and observed.get('genki') is not None:
            memory.turn_genki.setdefault(str(rem), observed['genki'])
        observed.setdefault('genki_gain', memory.genki_gain_per_turn(rem))
        _multipliers(memory, profile, observed)

        state = cls(
            exam=memory.exam, turn=memory.turn, max_hp=memory.max_hp, actions_left=memory.actions_left,
            item_charges_left=memory.item_charges_left, item_trigger_card=profile.item_trigger_card if profile else None,
            item_needs_high_hp=bool(profile and profile.item_needs_high_hp),
            installed=[replace(e) for e in memory.installed if e.kind == 'permanent' or not memory.resync_turn],
            repeat_pending=memory.repeat_pending, repeat_target=memory.repeat_target,
            this_turn=list(memory.this_turn), history=list(memory.history), blocked=list(memory.blocked), **observed,
        )
        for card in state.hand:
            value, badge = state.cash_formula(card), card.badge_score
            if value and badge is not None and not value / 2 <= badge <= 4 * value:
                state.badge_notes.append(f'{card.name} 徽章读数 {badge:,} 与公式估算 {value:,} 对不上（位数读错），按公式')
                card.badge_score = None
        return state

    def to_dict(self):
        data = asdict(replace(self, hidden={}))
        del data['hidden']
        if isinstance(self.trend, tuple):
            data['trend'] = list(self.trend)
        return data

    def unknown_fields(self):
        return [key for key in self.CORE if getattr(self, key) is None]

    def legal_actions(self):
        cards = [f'play:{c.slot}' for c in self.hand if c.card_id and c.available]
        drinks = [f'drink:{d.slot}' for d in self.drinks]
        return [token for token in (*cards, *drinks, 'skip') if token not in self.blocked]

    def gives_action(self, card):
        return bool(card.tags.extra_actions) or _triggers(self, card, self.item_charges_left, self.hp, self.max_hp)

    @property
    def copy_pending(self):
        return self.repeat_pending or any('追加発動' in str(name) for name in self.buffs or ())

    @property
    def half_hp(self):
        return IdolProfile.is_half_hp(self.hp, self.max_hp)

    def half_line(self):
        return self.max_hp // 2 if self.max_hp else None

    def item_trigger_in_hand(self):
        prefix = self.item_trigger_card
        return [c for c in self.hand if prefix and c.available and c.card_id and c.card_id.startswith(prefix)]

    def troubles_in_hand(self):
        return sum(card.category == 'trouble' or card.tags.is_sleep for card in self.hand)

    def turn_permil(self, rem):
        if self.trend and rem in (1, 2, 3):
            return (self.attr_permils or {}).get(self.trend[rem - 1])
        return None

    def cash_formula(self, card):
        tag = card.tags
        pct = tag.genki_score_pct or tag.impression_score_pct
        amount = self.genki if tag.genki_score_pct else self.impression
        rate = self.multiplier_permil or self.now_turn_permil
        if pct and rate and amount is not None:
            return math.ceil(amount * pct / 100 * rate / 1000)
        return None


def _miss(total, matches, draws):
    if min(matches, draws, total) <= 0:
        return 1.
    n = min(total, draws)
    return math.comb(total - matches, n) / math.comb(total, n)


def redraw_chance(piles, name, hand, future_turns):
    """仅按公开牌区计算。先从当前山札无放回抽取，再从洗回的牌池抽取。"""
    if future_turns <= 0:
        return 0.
    title = (name or '').rstrip('+')

    def matches(card):
        return (card or '').rstrip('+') == title

    deck = piles.get('deck') or ()
    draws = future_turns * int(piles.get('draw') or 3)
    miss = _miss(len(deck), sum(map(matches, deck)), draws)
    if draws > len(deck):
        pool = [*deck, *(piles.get('grave') or ())]
        targets = 1 + sum(map(matches, pool))  # 包括这次选择保留的目标牌
        lost = set(piles.get('once') or ())
        for card, once in hand:
            pool.append(card)
            if once:
                lost.add(card)
        others = sum(not matches(card) and card not in lost for card in pool)
        miss *= _miss(targets + others, targets, draws - len(deck))
    return 1. - miss
