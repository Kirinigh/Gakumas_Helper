"""培育选项、P 道具和考试移牌。选项编号沿用识别结果，动作交给调用方执行。

行为及既有诊断文本参考 matto49/hiro-gakumas-hero df0d2ae9
brain/deciders.py (AGPL-3.0-or-later)，仅用本地规则。
"""

from agent.production.state import modes
from agent.production.contracts import Action, Decision, Candidate, GameState, ActionKind
from agent.production.state.produce import FINALS, SELECTION
from agent.production.state.knowledge import EFFECT_JA, STUDY_LAYOUT, OUTING_LAYOUT

from . import pitem
from . import event_choice as ev

_FIXED = "识别未提供 choices，按实机核实的位置选择"
_MOVE_LABELS = {"lost": "除外", "grave": "弃牌", "hold": "保留", "hand": "手牌", "deck_top": "山札顶"}


def _is_trouble(text: str) -> bool:
    return any(word in text for word in ("眠気", "トラブル追加")) or ("トラブル" in text and "トラブルカード以外" not in text)


def _event_roles(choices: list[dict]) -> dict:
    """结构化的零代价和无异常标志也是有效读数。"""
    plain = []
    trouble = paid = None
    for row in sorted(choices, key=lambda c: c["index"]):
        index, text = row["index"], row.get("text") or ""
        penalty = row.get("trouble")
        if trouble is None and (penalty if penalty is not None else _is_trouble(text)):
            trouble = index
            continue
        cost = row.get("cost_p", "Pポイント" in text or "-50" in text or "P-50" in text.replace(" ", ""))
        if paid is None and cost:
            paid = index
        plain.append(index)
    return dict(trouble=trouble, paid=paid, plain=plain)


def _from_selected_effect(fields: dict, plain: list[int], effect: str | None) -> int | None:
    current, detail = fields.get("selected"), fields.get("effect") or ""
    if effect is None or current is None or current not in plain or len(plain) != 2 or not detail:
        return None
    if effect in detail:
        return current
    if "関係" in detail:
        return next(i for i in plain if i != current)
    return None


def _event(decider, index, reason, confidence, warnings=None):
    return Decision(Action.event_select(index), reason, "rule", confidence, warnings=warnings or [], decider=decider)


def _wait(decider, reason, warnings, *, why=None, confidence=0.1, candidates=None):
    return Decision(
        Action.ui(ActionKind.WAIT, why=why or reason), reason, "fallback", confidence,
        candidates=candidates or [], warnings=warnings, decider=decider,
    )


def _has_change(*parts):
    return "セレクトチェンジ" in "".join("".join(str(text or "").split()) for text in parts)


def _pitem_candidates(items):
    """定制页没读出玩偶或装饰时，不能拿底色当作背包阶段参与排序。"""
    parsed = [pitem.parse(item) for item in items]
    advanced = any(part and part["stage"] != "pouch" for part in parsed)
    for i, (item, part) in enumerate(zip(items, parsed)):
        named = item.get("name") or item.get("item_id")
        if not (named or item.get("id")) and (advanced or item.get("custom")):
            part = None
        action = Action.activate_effect(item.get("index", item.get("slot", i)))
        preview = {"名称": item.get("name"), "阶段": part["stage"], "社区": pitem.reason(part)} if part else None
        yield Candidate(action, note=named, preview=preview), part


def _move_rank(card, out):
    from .deck_value import cull_tier, card_value, _is_core_card

    code = card.get("card_id")
    core = bool(code and _is_core_card(code))
    value = card_value(code, card.get("upgrade") or 0) if code else 0.0
    if out:
        return (not (code and cull_tier(code) == 0), core, value), value
    return (not core, -value), value


class EventChoices:
    MOVE_OUT = ("lost", "grave")
    MOVE_KEEP = ("hold", "hand", "deck_top")

    def _study_effect(self) -> tuple[str | None, str]:
        from agent.production.state.context import catalog

        from .hif_rules import PLAN_EFFECTS

        card = catalog().one("IdolCard", self.profile.idol_id) if self.profile else None
        if not card:
            return None, "B"
        effect = card["examEffectType"].split("_", 1)[1]
        return EFFECT_JA.get(effect), "A" if effect == PLAN_EFFECTS[card["planType"]][0] else "B"

    def study(self, state: GameState) -> Decision:
        if (decision := self._hajime_nia_choice(state, "study")) is not None:
            return decision
        choices = state.page_fields.get("choices") or []
        ps = self.produce_state(state)
        effect, slot = self._study_effect()
        roles = _event_roles(choices)
        trouble = roles["trouble"] if choices else STUDY_LAYOUT.index("trouble")
        if ps is not None and ps.stamina < 5 and trouble is not None:
            return _event("study", trouble, "体力不足 5，只能选眠気档", 0.8)
        fixed = STUDY_LAYOUT.index(slot)
        goal = f"选{effect}关系那档"
        if not choices:
            return _event("study", fixed, f"{goal}：按固定位置第 {fixed + 1} 项（识别未提供选项）", 0.8, [_FIXED])
        plain = roles["plain"]
        hit = next((row["index"] for row in choices if effect and effect in (row.get("text") or "")), None)
        if hit is None:
            hit = _from_selected_effect(state.page_fields, plain, effect)
        if hit is not None:
            why = f"{goal}（本人おすすめ効果，按效果名）"
            return self._study_change_cost(state, choices, hit, trouble, why) or _event("study", hit, why, 0.9)
        if len(plain) == 2:
            pos = ("A", "B").index(slot)
            return _event("study", plain[pos], f"{goal}：非眠気两项里的第 {pos + 1} 项（{slot} 档）", 0.85)
        return _event("study", fixed, f"{goal}：选项识别不全，按固定位置第 {fixed + 1} 项", 0.6,
                      [f"choices 不完整（非眠気项 {plain}），按固定位置选择"])

    def _study_change_cost(
        self, state: GameState, choices: list[dict], hit: int, trouble: int | None, base: str = "选本人おすすめ効果档"
    ) -> Decision | None:
        from .decision_common import CHANGE_STUDY_DAYS

        def swaps(index):
            row = next((c for c in choices if c.get("index") == index), {})
            return _has_change(row.get("text"), row.get("effect"))

        ps = self.produce_state(state)
        fields = state.page_fields
        scheduled = ps is not None and (ps.mode, ps.step) in CHANGE_STUDY_DAYS
        selected = fields.get("selected") == hit and _has_change(fields.get("effect"))
        if not (scheduled or selected or swaps(hit)):
            return None

        finals = ps is not None and ps.mode == FINALS
        can_avoid = trouble is not None and not swaps(trouble)
        if not self.change_controlled:
            if not finals:
                return _event("study", hit, f"{base}；セレクトチェンジ：执行侧不换核心卡，换入的卡若是冲突牌，之后相談再删",
                              0.8, ["换卡未受控：换入候选按第 0 张，可能换进冲突牌（第 4 局本战换进了 ハイテンション）"])
            if can_avoid:
                return _event("study", trouble, "这一档是セレクトチェンジ，换入 / 换出还不由决策器按价值指定（执行侧只做核心卡保护；"
                              "第 4 局本战盲换第 0 张换走了 デイドリーミング）；改选眠気档：眠気 费用 0、可打掉除外，代价小得多",
                              0.8, ["换卡未受控：授業セレクトチェンジ 改选眠気档"])
            return _event("study", hit, "三档都会换卡，选本人おすすめ効果档", 0.6, ["换卡未受控，可能换走核心卡（执行侧应先读阶段 2 的牌组）"])

        from .deck_value import CHANGE_JUNK_VALUE, cull_tier, _removable, _card_label

        deck = [dict(card_id=c.card_id, upgrade=c.upgrade) for c in ps.deck] if ps and ps.deck else []
        worst = _removable(deck, self._deck_counts(state)[0], finals=finals) if deck else None
        junk = worst is not None and (worst[0] <= CHANGE_JUNK_VALUE or cull_tier(worst[1]["card_id"]) <= 2)
        # 没读到牌组可在换出页再选。已读且全受保护时不能把它当空牌组。
        if junk or not deck or (finals and worst is not None):
            if junk:
                why = f"牌组里有可换的废牌 {_card_label(worst[1])}（价值 {worst[0]:g}）"
            else:
                why = "本战按手册换掉最弱的卡（另一档会加 眠気）" if finals else "选拔期牌组里通常还有基础卡可换"
            return _event("study", hit, f"{base}；セレクトチェンジ：{why}，换入 / 换出由换卡决策器按卡牌价值指定", 0.85)
        if not can_avoid:
            return _event("study", hit, f"{base}；三档都会换卡，按卡牌价值换", 0.6)
        why = f"牌组里最差的可换卡也有价值 {worst[0]:g}（{_card_label(worst[1])}），没有废牌" if worst else "牌组未知（本战开局还没读牌组页）"
        return _event("study", trouble, f"这一档是セレクトチェンジ，开始后取消不了、必须换掉一张；{why}，换亏风险大。"
                      "改选眠気档：眠気 费用 0、打出后除外", 0.8)

    def outing(self, state: GameState) -> Decision:
        if (decision := self._hajime_nia_choice(state, "outing")) is not None:
            return decision
        choices = state.page_fields.get("choices") or []
        ps = self.produce_state(state)
        warnings = []
        free = OUTING_LAYOUT.index("free")
        if choices:
            roles = _event_roles(choices)
            paid, trouble = roles["paid"], roles["trouble"]
            other = next((index for index in roles["plain"] if index != paid), None)
            if other is None:
                warnings.append("没认出免费档，按固定位置")
            else:
                free = other
        else:
            paid, trouble = OUTING_LAYOUT.index("paid"), OUTING_LAYOUT.index("trouble")
            warnings.append(_FIXED)
        if ps and ps.mode == SELECTION and ps.step == 5 and trouble is not None:
            return _event("outing", trouble, "社区：选拔第 5 天外出选中间的眠気档，之后在相談花 100P 删掉——"
                          "比当场花 50P 避开多拿一次获得 / 删卡收益 [ep07]", 0.8, warnings)
        if ps and paid is not None and ps.produce_point >= 150:
            return _event("outing", paid, f"P 点 {ps.produce_point} 充裕，付 50P 多拿一张强化卡", 0.6, warnings)
        if ps is None:
            warnings.append("局面不全（P 点 / 日程未知），选「なし」")
        return _event("outing", free, "不加眠気、不花 P 点", 0.5, warnings)

    def select_pitem(self, state: GameState) -> Decision:
        items = state.page_fields.get("pitems") or []
        produce = state.produce or {}
        if items and modes.family(produce.get("mode")) == modes.NIA:
            from .hajime_nia import choose_nia_pitem

            idol = produce.get("idol_card_id") or (self.profile.idol_id if self.profile else "")
            try:
                plan = modes.master().one("IdolCard", idol)["planType"]
            except Exception:
                plan = None
            pos, reason, _ = choose_nia_pitem(self._hajime_nia_status(state), items, plan)
            if pos is not None:
                action = Action.activate_effect(items[pos].get("index", pos))
                return Decision(action, reason, "rule", 0.7, decider="select_pitem")

        candidates = []
        recognized = []
        for candidate, part in _pitem_candidates(items):
            if part:
                recognized.append((len(candidates), part))
            candidates.append(candidate)
        if not recognized:
            return _wait("select_pitem", "P 道具候选名称未识别", ["识别未提供 pitems 或无法解析"],
                         why="P 道具候选未识别", confidence=0.2, candidates=candidates)
        i, best = max(recognized, key=lambda pair: pitem.score(pair[1]))
        source, confidence, warnings = "rule", 0.9 if pitem.score(best) >= 3 else 0.6, []
        if len(recognized) > 1 and all(part == best for _, part in recognized):
            observation = f"{len(recognized)} 个候选识别成一样的（{items[i].get('name')}）"
            if any(row.get("custom") for row in items):
                why = f"P 道具定制 {observation}：候选像是还没出来 / 没认出，重读"
                return _wait("select_pitem", why, [why], candidates=candidates)
            source, confidence = "fallback", 0.3
            warnings.append(f"P 道具 {observation}：多半是第二段装饰没认出，按第 1 个选")
        return Decision(candidates[i].action, pitem.reason(best), source, confidence, candidates,
                        warnings=warnings, decider="select_pitem")

    def card_move(self, state: GameState) -> Decision:
        from .deck_value import _card_label

        fields = state.page_fields
        cards = sorted(fields.get("candidates") or [], key=lambda c: c.get("index", 0))
        count = max(1, int(fields.get("count") or 1))
        dest = fields.get("destination")
        if not cards:
            return _wait("card_move", "技能卡移动：候选没读出来，停下等重新识别", ["EXAM_CARD_MOVE candidates 为空"],
                         why="技能卡移动候选未识别")

        def name(card):
            return _card_label(card) if card.get("card_id") else "未识别"

        slots = [card.get("index", i) for i, card in enumerate(cards)]
        if dest not in self.MOVE_OUT + self.MOVE_KEEP:
            names = "、".join(map(name, cards[-count:]))
            return Decision(Action.activate_effect(*slots[-count:]),
                            f"技能卡移动：目的地没认出（{dest}），按原来的做法选最后 {count} 张（{names}）",
                            "fallback", 0.3, warnings=["EXAM_CARD_MOVE destination 未识别"], decider="card_move")
        out = dest in self.MOVE_OUT
        ranked = []
        for slot, card in zip(slots, cards):
            key, value = _move_rank(card, out)
            label = name(card)
            preview = {"名字": label, "价值估计": round(value, 2) if card.get("card_id") else None}
            ranked.append((key, slot, Candidate(Action.activate_effect(slot), note=label, preview=preview)))
        ranked.sort(key=lambda row: row[0])
        selected = ranked[:count]
        labels = "、".join(c.note for _, _, c in selected)
        policy = "移走选最该丢的：トラブル优先、再按价值从低到高、核心卡最后" if out else "留着用选价值最高的、核心卡优先"
        action = Action.activate_effect(*(slot for _, slot, _ in selected))
        return Decision(action, f"技能卡移动到{_MOVE_LABELS[dest]}：{labels}（{policy}）", "rule", 0.8,
                        [c for _, _, c in ranked], decider="card_move")

    def event_choice(self, state: GameState) -> Decision:
        fields = state.page_fields
        choices = sorted(fields.get("choices") or [], key=lambda c: c.get("index", 0))
        title = fields.get("title") or ""
        intro = f"事件「{title or '未识别'}」："
        if choices and fields.get("dialogue_only") is True:
            return _event("event_choice", choices[0]["index"], f"{intro}{len(choices)} 个选项都是纯台词（没有效果），选第一个", 0.9)
        if len(choices) < 2:
            return _wait("event_choice", "事件选项没读出来（少于 2 个）：停下等人", ["EVENT_CHOICE choices 缺失"])
        if all(row.get("no_effect") or (row.get("effect") == "" and not any(row.get(k) for k in ("cost_hp", "cost_p", "trouble")))
               for row in choices):
            return _event("event_choice", choices[0]["index"], f"{intro}每个选项都没有效果（纯台词），选第一个", 0.9)

        ps = self.produce_state(state)
        raw = state.produce or {}
        context = dict(
            stamina=ps.stamina if ps else raw.get("stamina"),
            max_stamina=ps.max_stamina if ps else raw.get("max_stamina"),
            growth=ps.growth_permil if ps else raw.get("growth_permil"),
            main_attr=(ps.main_attr if ps else raw.get("main_attr")) or self.main_attr,
        )
        candidates, vectors, unread = [], [], set()
        for i, row in enumerate(choices):
            vector, known = ev.parse(row)
            vectors.append(vector)
            if not known:
                unread.add(i)
            score = ev.score(vector, **context)
            preview = {"选项": row.get("text"), "效果": ev.describe(vector), "粗估分": round(score, 1)}
            candidates.append(Candidate(Action.event_select(row["index"]), preview=preview, expected=score, note=row.get("text")))

        head = intro if title else "事件："
        if not unread and (winner := ev.dominant(vectors)) is not None:
            best = candidates[winner]
            reason = f"{head}{best.note}（{best.preview['效果']}）在每一项上都不差于其他选项"
            return Decision(best.action, reason, "rule", 0.9, candidates, decider="event_choice")

        def priority(i):
            value = candidates[i].expected
            return value == float("-inf"), i in unread, -value

        pos = min(range(len(candidates)), key=priority)
        best = candidates[pos]
        # 沿用规则决策与最终兜底各自记录的告警。
        warnings = [f"事件选项有 {len(unread)} 个效果没解析出来"] * 2 if unread else []
        if best.expected == float("-inf"):
            return _wait("event_choice", f"{head}每个选项都付不起，LLM 没给出答案：停下等人", warnings)
        if unread:
            if fields.get("page_kind") != "INITIAL_CHOICE":
                return _wait("event_choice", f"{head}有选项效果没解析出来，LLM 没给出答案：停下等人", warnings)
            label = best.note or f"第 {pos + 1} 项"
            reason = f"{head}{len(unread)} 个选项的效果没读出来 / 解析不了，没有 LLM 答案：按默认项选「{label}」"
            warnings.append(f"事件选项有 {len(unread)} 个效果没解析出来，没有 LLM：按默认项选（N222）")
            confidence = 0.3
        else:
            reason = f"{head}没有哪个选项全面更好，按粗估分选 {best.note}（{best.preview['效果']}，{best.expected:.0f}）"
            confidence = 0.4
        return Decision(best.action, reason, "fallback", confidence, candidates, warnings=warnings, decider="event_choice")
