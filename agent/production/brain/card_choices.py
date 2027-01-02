"""培育奖励选牌和同页次数。只给出意图，由宿主执行并确认实际结果。

行为、预算上限和决策说明对照 matto49/hiro-gakumas-hero df0d2ae9
brain/deciders.py L1061–1570、L4631–4652 (AGPL-3.0-or-later)。
"""

from __future__ import annotations

from collections import Counter

from agent.production import preferences

from . import deck_value as values
from .pick import IdolRanking
from ..contracts import Action, Decision, Candidate, GameState, ActionKind
from ..state.produce import FINALS, SELECTION, ProduceState
from ..state.knowledge import YARUKI_CARDS, LOW_PICK_NO_DELETE, is_once

SENOBI = 'p_card-02-act-3_186'
HAJIME_NIA_CARD_PICK = True
SELECT_NONE_LEAN = True
SELECTION_LEAN_PICK = False
_COUNTERS = {'reroll': 'rerolls_left', 'exclude': 'excludes_left'}


def _budget_ok(budget: dict, kind: str) -> bool:
    return budget.get(kind, 0) > 0


def _budget_text(budget: dict) -> str:
    if budget.get('stuck'):
        return '上次刷新后候选没变（刷新没生效，次数应已用完）：不再刷新，直接拿卡'
    parts = []
    for kind, title in (('reroll', '刷新'), ('exclude', '禁用')):
        count = budget.get(kind + '_left')
        parts.append(f"{title}本页还可 {budget[kind]} 次（剩 {'未识别' if count is None else count}）")
    reserve = budget.get('reserve')
    if budget.get('other'):
        hint = '全是强化卡，可以用光' if budget.get('high') else f'每页最多 1 次，留 {reserve} 次备用'
    elif budget.get('high'):
        hint = '确定强化页，可以用光 [もなみ]'
    elif budget.get('cap') == 2:
        hint = '还缺 せのびの魔法：刷新每页最多 2 次（第 5 天前留 1 次给确定强化页）；禁用每页 1 次、照常留预留（决策-11）'
    else:
        hint = f'每页最多 1 次，预留 {reserve} 次给第 5 天确定强化 / 本战（次数随回忆带进本战 [wiki]）'
    return '，'.join(parts) + '；' + hint


def _page(state):
    return state.page.since_seq if state.page else None


def _remaining(ps, unknown):
    return {key: None if key in unknown else getattr(ps, key) for key in _COUNTERS.values()}


def _choice(cands, action, reason, confidence, source='rule'):
    return Decision(action, reason, source, confidence, cands, decider='select_card')


def _candidates(ps, raw, known, change, unknown):
    from ..state.context import to_previews, preview_card_pick

    # 只预演识别出的牌。恢复页面上的原槽号，留空位不能前移后续动作。
    cards = [dict(card_id=raw[i]['card_id'], upgrade=raw[i].get('upgrade') or 0) for i in known]
    rows = preview_card_pick(ps, cards, change=change, unknown=unknown)['候选']
    indexed = [dict(row, index=slot) for slot, row in zip(known, rows)]
    return [Candidate(item.action, preview=item.summary) for item in to_previews(indexed, 'card_pick')]


def _cull_order(card):
    return values.cull_key(card['card_id'], card.get('upgrade') or 0)


def _lean_choice(raw, known, bad, budget, cands, *, stage=None, recommended=None):
    """本战和显式精简选拔先刷。常规选拔仅在没有干净的一次性牌时刷。"""
    if stage:
        lead = f'{stage}瘦牌组：候选里没有必拿 / S·A / 核心卡'
        if _budget_ok(budget, 'reroll'):
            return _choice(cands, Action(ActionKind.REROLL), lead + '，先刷新', 0.85)
        index = min(known, key=lambda i: values._pollution_key(raw[i]['card_id'], i in bad))
        prefix, confidence = lead + '、刷新用完', 0.8
    else:
        lead = '兜底：必拿已齐、候选都是社区没提到的卡'
        clean = [i for i in known if i not in bad and not values.conflict_like(raw[i]['card_id']) and is_once(raw[i]['card_id']) is True]
        if not clean and _budget_ok(budget, 'reroll'):
            return _choice(cands, Action(ActionKind.REROLL), lead + '：候选都会污染牌组，先刷新', 0.8)
        index = min(clean or known, key=lambda i: (values._pollution_key(raw[i]['card_id'], i in bad), i != recommended))
        prefix, confidence = lead + '：这一页不能不拿', 0.75
    card = raw[index]
    note = '一次性' if is_once(card['card_id']) else '可复用'
    if values._makes_sleep(card['card_id']):
        note += '、会生成眠気'
    return _choice(cands, Action.activate_effect(index), f'{prefix}，拿最不污染的 {values._card_label(card)}（{note}）', confidence)


class CardChoices:
    """由同一培育会话持有选牌记录。换页重算预算，换局由宿主新建会话。"""

    def _pick_budget(self, state: GameState, ps: ProduceState, unknown: set[str], raw: list[dict]) -> dict:
        from .decision_common import _is_hajime_nia

        page = _page(state)
        used = dict(self._page_spend.get(page, dict.fromkeys(_COUNTERS, 0)))
        stuck = self._last_reroll.get(page) == [card.get('card_id') for card in raw]
        levels = [card.get('upgrade') or 0 for card in raw if card.get('card_id')]
        high = bool(levels) and min(levels) >= 1
        early = ps.mode == SELECTION and ps.step < 5
        finals = ps.mode == FINALS
        other = _is_hajime_nia(ps.mode) or (not finals and self._hif_other(state, ps))
        reserve = 0 if high or finals else 1 + int(early)
        seek = not finals and not other and SENOBI not in self.picked_musts and all(c.card_id != SENOBI for c in ps.deck)
        cap = 2 if seek else 1
        budget = dict(high=high, reserve=reserve, used=used, stuck=stuck, cap=cap, other=other)
        left = _remaining(ps, unknown)
        for kind, key in _COUNTERS.items():
            count = budget[kind + '_left'] = left[key]
            if high:
                available = count if count is not None else 3 - used[kind]
            else:
                # 缺必拿时只放宽刷新，禁用仍保留原先额度。
                boosted = kind == 'reroll' and seek
                available = (cap if boosted else 1) - used[kind]
                if count is not None:
                    available = min(available, count - (int(early) if boosted else reserve))
            budget[kind] = max(0, available)
        if stuck:
            budget['reroll'] = 0
        return budget

    def _sudden_zero(self, state: GameState, ps: ProduceState, unknown: set[str]) -> str | None:
        page = _page(state)
        prior = self._last_left.get(page)
        current = self._last_left[page] = _remaining(ps, unknown)
        if not prior or page in self._zero_waited:
            return None
        used = self._page_spend.get(page, {})
        for kind, key in _COUNTERS.items():
            if current[key] == 0 and (prior.get(key) or 0) > used.get(kind, 0):
                self._zero_waited.add(page)
                return f'{key} 上一帧 {prior[key]}、这一帧 0'
        return None

    def _note_spend(self, state: GameState, d: Decision) -> None:
        action = d.action.kind
        if action not in (ActionKind.REROLL, ActionKind.EXCLUDE_CARD):
            return
        page = _page(state)
        used = self._page_spend.setdefault(page, dict.fromkeys(_COUNTERS, 0))
        if action == ActionKind.EXCLUDE_CARD:
            used['exclude'] += 1
        else:
            used['reroll'] += 1
            self._last_reroll[page] = [c.get('card_id') for c in state.page_fields.get('candidates') or ()]

    def select_card(self, state: GameState, *, change: bool = False) -> Decision:
        raw = list(state.page_fields.get('candidates') or ())
        recommended = state.page_fields.get('recommended')
        known = [slot for slot, card in enumerate(raw) if card.get('card_id')]
        if not known:
            if isinstance(recommended, int):
                return _choice([], Action.activate_effect(recommended), '候选都没识别出来，跟随游戏推荐', 0.2, 'fallback')
            wait = Action.ui(ActionKind.WAIT, why='选卡候选未识别')
            return _choice([], wait, '候选和推荐都没识别出来：停下等重新识别（不选第 0 张）', 0.1, 'fallback')

        from .decision_common import _empty_state, _is_hajime_nia

        ps = self.produce_state(state)
        specialised = preferences.enabled('GKH_HAJIME_NIA_CARD_PICK', HAJIME_NIA_CARD_PICK)
        if ps is None and specialised:
            ps = self._loose_hajime_nia_state(state)
        ps = ps or _empty_state(self._idol(state), (state.produce or {}).get('mode'))
        unknown = self.unknown_fields(state, ps)
        cands = _candidates(ps, raw, known, change, unknown)
        if warning := self._sudden_zero(state, ps, unknown):
            wait = Action.ui(ActionKind.WAIT, why=warning)
            return _choice(cands, wait, f'剩余次数突然变 0（{warning}），按钮可能还没画出来：等一帧再定', 0.6)

        budget = self._pick_budget(state, ps, unknown, raw)
        seen = getattr(self, 'seen_deck', None) or {}
        deck = Counter(c.card_id for c in ps.deck)
        counted = bool(deck) and 'deck' not in unknown
        copies = deck or dict(seen)
        from .cultivation_policy import current

        policy = current()
        preferred = None
        if policy and policy.preferred:
            preferred = max((i for i in known if raw[i].get('available') is not False and not raw[i].get('disabled')
                             and policy.preference(raw[i]['card_id'])),
                            key=lambda i: (policy.preference(raw[i]['card_id']), raw[i].get('upgrade') or 0), default=None)
        if preferred is not None:
            result = _choice(cands, Action.activate_effect(preferred),
                             f'按自选顺序拿 {values._card_label(raw[preferred])}', 0.9)
        elif (specialised and not change and _is_hajime_nia(ps.mode)) or self._hif_other(state, ps):
            result = self._select_card_hajime_nia(ps, raw, known, copies if counted or seen else None, budget, cands)
        else:
            result = self._select_hif_offer(ps, raw, known, budget, cands, recommended, copies, counted, seen)
        self._note_spend(state, result)
        return result

    def _select_card_hajime_nia(self, ps: ProduceState, raw: list[dict], known: list[int], copies: dict | None,
                                budget: dict, cands: list[Candidate]) -> Decision:
        ranking = IdolRanking(ps, copies)
        scores = {i: ranking.rate(raw[i]) for i in known}
        best = max(known, key=lambda i: (scores[i].order, -i))
        winner = scores[best]
        cites = winner.citations(ps.mode)
        if not winner.wanted:
            if _budget_ok(budget, 'reroll'):
                why = f'选卡：候选里没有一次性的卡或还缺的循环卡，先刷新（{_budget_text(budget)}；{cites}）'
                return _choice(cands, Action(ActionKind.REROLL), why, 0.8)
            if len(known) > 1 and _budget_ok(budget, 'exclude'):
                worst = min(known, key=lambda i: (scores[i].order, i))
                why = f'选卡：没有一次性的卡或还缺的循环卡、刷新用完，禁用 {values._card_label(raw[worst])}（{scores[worst].reason}）换一张'
                return _choice(cands, Action.exclude_card(worst), f'{why}（{_budget_text(budget)}；{cites}）', 0.75)
        prefix = '选卡' if winner.wanted else '选卡：三张都不理想、刷新和禁用用完，拿最不污染的'
        why = f'{prefix} {values._card_label(raw[best])}（{winner.reason}）（{cites}）'
        return _choice(cands, Action.activate_effect(best), why, 0.85 if winner.wanted else 0.6)

    def _select_hif_offer(self, ps, raw, known, budget, cands, recommended, copies, counted, seen):
        ids = {i: raw[i]['card_id'] for i in known}
        owned = set(copies) | self.picked_musts | set(seen)
        needed = {i for i, cid in ids.items() if cid not in owned or (counted and values.wants_copy(cid, copies.get(cid, 0)))}
        for i, cid in ids.items():
            info = YARUKI_CARDS.get(cid)
            if i in needed and info and info.get('must'):
                self.picked_musts.add(cid)
                return _choice(cands, Action.activate_effect(i), f"社区必拿：{info['name']}（{info['note']}）", 1.0)

        bad = {i for i, cid in ids.items() if values.unwanted(cid, copies.get(cid, 0))}
        finals = ps.mode == FINALS
        # 只有对话框里看过部分牌时，不能据此推断本战缺必拿牌。
        if not finals or ps.deck:
            if option := self._fish_for_musts(raw, known, budget, owned, cands, bad):
                return option
        if option := self._avoid_conflict(raw, known, budget, cands, bad):
            return option

        rated = [i for i, cid in ids.items() if values._tier_rank(cid)]
        if len(rated) == 1:
            i = rated[0]
            cid = ids[i]
            if i not in bad and cid not in owned and values._tier_rank(cid) >= values.TIER_RANK['A']:
                meta = YARUKI_CARDS[cid]
                reason = f"候选里只有 {meta['name']} 是高价值卡（{meta.get('tier') or '实机核心'}），其余社区没提到：拿它"
                return _choice(cands, Action.activate_effect(i), reason, 0.9)

        if finals:
            core = [i for i, cid in ids.items() if i in needed and values._is_core_card(cid, copies.get(cid, 0) if counted or seen else None)]
            if core:
                best = max(core, key=lambda i: (values._card_priority(ids[i]), -i))
                return _choice(cands, Action.activate_effect(best), f'本战：拿核心卡 {values._card_label(raw[best])}（社区优先级）', 0.9)
            return _lean_choice(raw, known, bad, budget, cands, stage='本战')

        if counted and all(cid in copies for cid, entry in YARUKI_CARDS.items() if entry.get('must')):
            if SELECTION_LEAN_PICK and not any(cid not in copies and values._is_core_card(cid, 0) for cid in ids.values()):
                return _lean_choice(raw, known, bad, budget, cands, stage='选拔')
            if SELECT_NONE_LEAN and len(known) > 1 and not any(YARUKI_CARDS.get(cid) for cid in ids.values()):
                return _lean_choice(raw, known, bad, budget, cands, recommended=recommended)
        best, reason = self._card_fallback(raw, known, recommended, bad)
        if len(known) == 1:
            return _choice(cands, Action.activate_effect(best), reason, 0.8)
        return _choice(cands, Action.activate_effect(best), reason, 0.3, 'fallback')

    @staticmethod
    def _fish_for_musts(raw: list[dict], known: list[int], budget: dict, owned: set[str],
                        cands: list[Candidate], bad: set = frozenset()) -> Decision | None:
        if budget.get('exclude_left') is None and budget.get('reroll_left') is None:
            return None
        missing = '、'.join(info['name'] for cid, info in YARUKI_CARDS.items() if info.get('must') and cid not in owned)
        if not missing:
            return None
        if _budget_ok(budget, 'reroll') and all(values._tier_rank(raw[i]['card_id']) < values.TIER_RANK['A'] for i in known):
            why = f'必拿还缺 {missing}，候选里没有 S / A 级卡：刷新（{_budget_text(budget)}）'
            return _choice(cands, Action(ActionKind.REROLL), why, 0.8)
        if not _budget_ok(budget, 'exclude'):
            return None
        junk = [i for i in known if i in bad or values.conflict_like(raw[i]['card_id']) or values._is_trouble_card(raw[i]['card_id'])]
        if not junk:
            return None
        # 相同删牌优先级时，追必拿分支取最后一格，避免冲突分支取第一格。
        worst = min(reversed(junk), key=lambda i: _cull_order(raw[i]))
        name = raw[worst].get('name') or raw[worst]['card_id']
        if len(junk) < len(known):
            why = f'必拿还缺 {missing}：禁用不该拿的 {name}，保留其余候选、换一张新的'
            confidence = 0.8
        else:
            why = f'必拿还缺 {missing}、本页刷新预算用完：禁用 {name} 换一张'
            confidence = 0.7
        return _choice(cands, Action.exclude_card(worst), f'{why}（{_budget_text(budget)}）', confidence)

    @staticmethod
    def _avoid_conflict(raw: list[dict], known: list[int], budget: dict,
                        cands: list[Candidate], bad: set = frozenset()) -> Decision | None:
        if not known or any(i not in bad for i in known):
            return None
        names = '、'.join(raw[i].get('name') or raw[i]['card_id'] for i in known)
        if budget.get('exclude_left') is not None and _budget_ok(budget, 'exclude'):
            worst = min(known, key=lambda i: _cull_order(raw[i]))
            why = f"候选全是不该拿的牌（{names}；小牌组：冲突牌、可复用的非核心牌不拿）：禁用一张换新的（禁用还剩 {budget['exclude']}）"
            return _choice(cands, Action.exclude_card(worst), why, 0.8)
        if budget.get('reroll_left') is not None and _budget_ok(budget, 'reroll'):
            why = f"候选全是不该拿的牌（{names}）：刷新（还剩 {budget['reroll']}）"
            return _choice(cands, Action(ActionKind.REROLL), why, 0.8)
        return None

    @staticmethod
    def _card_fallback(raw: list[dict], known: list[int], recommended, bad: set | None = None) -> tuple[int, str]:
        def key(i):
            cid = raw[i]['card_id']
            rejected = i in bad if bad is not None else values.unwanted(cid)
            if rejected:
                rank = -2 if is_once(cid) is False else -1
            elif cid in LOW_PICK_NO_DELETE:
                rank = -0.5
            else:
                rank = values._tier_rank(cid) or (0.5 if YARUKI_CARDS.get(cid) else 0)
            return rank, i == recommended

        index = max(known, key=key)
        info = YARUKI_CARDS.get(raw[index]['card_id'])
        label = f"{info['name']} {info['tier'] or '—'}" if info else '均未提及，取推荐'
        return index, f'兜底：社区评级最高（{label}）'
