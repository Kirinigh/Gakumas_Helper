"""GKH 培育行动、试镜和重试的规则决策，只产生当前页面的意图。

行为、选项字段及兼容提示语参照 matto49/hiro-gakumas-hero df0d2ae9
brain/deciders.py (AGPL-3.0-or-later)。不接入远程决策或刷回忆模式。
"""

from __future__ import annotations

import logging
from dataclasses import replace

from agent.production.state import modes, context, schedule_templates
from agent.production.contracts import Action, Decision, Candidate, GameState, ActionKind
from agent.production.state.produce import ATTRS, FINALS, ProduceState

from .decision_common import _is_hajime_nia, _r1_requirements

log = logging.getLogger(__name__)
STEP_SEARCH = (1, 2, -1, 3)
SPEND_MIN_P = 100
_SHOPS = ('shop', 'special_guidance')
_DEFAULT_ORDER = {name: i for i, name in enumerate(('training', 'class', 'outing', 'gift', 'shop', 'rest'))}


def _step_for_options(ps: ProduceState, available: list[dict]) -> int | None:
    """只校正预演输入，不回写本局的实际日程。休息不参与日期匹配。"""
    kinds = {row['option'] for row in available if row.get('option')} - {'rest'}
    try:
        calendar = context.schedule(ps.mode)
        count = len(calendar.export()['stages'])
    except Exception:
        # 无日程表时维持原步数，由原预演路径决定是否可用。
        return ps.step
    for shift in (0, *STEP_SEARCH):
        day = ps.step + shift
        if 1 <= day <= count:
            stage = calendar.stage(day)
            if kinds.issubset(stage.get('options') or ()) and ('training' not in kinds or stage.get('open_lesson_ids')):
                return day
    return None


def _schedule_safe(mode, step, *, builtin_only: bool = False, **kw):
    """用户层解析失败只重读一次内置模板。正常的空匹配保留原意。"""
    for use_defaults in ((True,) if builtin_only else (False, True)):
        try:
            layer = schedule_templates.builtin() if use_defaults else None
            return schedule_templates.resolve(mode, step, templates=layer, **kw)
        except Exception:
            log.exception('第 %s 步%s日程模板解析失败', step, '内置' if use_defaults else '用户')
    return None


def _schedule(ps: ProduceState, *, builtin_only: bool = False):
    return _schedule_safe(ps.mode, ps.step, builtin_only=builtin_only, idol=ps.idol_card_id,
                          stamina=ps.stamina, max_stamina=ps.max_stamina, produce_point=ps.produce_point)


def _builtin_outing_line() -> int:
    from agent.production.state.knowledge import OUTING_HP_LINE

    return OUTING_HP_LINE


def _rest_blocked(ps: ProduceState, rows: list[dict], i: int) -> str | None:
    if i is None or not 0 <= i < len(rows) or rows[i]['option'] != 'rest' or len(rows) == 1:
        return None
    _, before, after = context.rest_real_gain(ps)
    alternatives = {row['option'] for row in rows} - {'rest'}
    if before == after and alternatives:
        return f'零收益：明天开考自动回复后不休息也是 {before} 体力'
    if ps.produce_point < SPEND_MIN_P or not alternatives.intersection(_SHOPS):
        return None
    plan = _schedule(ps)
    if plan and plan.primary in _SHOPS and before >= plan.params.get('outing_hp_line', _builtin_outing_line()):
        shop = '相談' if 'shop' in alternatives else '特別指導'
        return f'社区模板今天去{shop}，P {ps.produce_point} 不带进本战，不休息开考体力也有 {before}'
    return None


def _template_miss(ps: ProduceState, rows: list[dict], legal: list[int], res) -> str | None:
    if res is None or res.builtin or not res.specs or res.exec != 'rule':
        return None
    main = context.main_attr(ps)
    spec, _, skipped = schedule_templates.pick(res, rows, legal, main)
    if spec is None:
        return f'日程模板（{res.source}）第 {ps.step} 天要 {res.describe(main)}：{"、".join(skipped)}，交回内置规则'
    return None


def _template_hint(ps: ProduceState, res) -> dict:
    note = ('使用者要求按这份模板直接执行，但今天模板里的动作都不可选或不合法，请在合法候选里选最接近的' if res.exec == 'rule'
            else '使用者自定义的日程模板（优先级从前往后），按它的意图选；只能在合法候选里选，局面明显不合适时可以不跟')
    return {'今天': [spec.text for spec in res.specs] or None, '来源': res.source,
            '怎么用': res.describe(context.main_attr(ps)), '说明': note}


def _partial_plan(raw, options, profile):
    """缺字段时只允许模板直接指定无需再判定属性的行动。"""
    if not raw.get('mode') or not raw.get('step'):
        return None
    stamina = raw.get('stamina')
    visible = {o['option'] for o in options}
    for builtin in (False, True):
        plan = _schedule_safe(raw['mode'], raw['step'], builtin_only=builtin,
                              idol=raw.get('idol_card_id') or (profile.idol_id if profile else None),
                              stamina=33 if builtin and stamina is None else stamina,
                              max_stamina=raw.get('max_stamina'), produce_point=raw.get('produce_point'))
        if plan is None or (not builtin and (plan.builtin or (plan.exec == 'hint' and not plan.auto))):
            continue
        if not plan.specs:
            return None  # 明确写空表示跳过当天模板。
        for spec in plan.specs:
            if spec.option in visible:
                return None if spec.option in ('class', 'training') else spec.option
    return None


def _wait(decider='action_select', why='没有可用行动'):
    reason = '没有可选的行动' if decider == 'action_select' else why
    return Decision(Action.ui(ActionKind.WAIT, why=why), reason, 'fallback', 0.1, decider=decider)


def _event(decider, index, reason):
    return Decision(Action.event_select(index), reason, 'rule', 0.7, decider=decider)


def _indexed(state, key):
    return [row for row in state.page_fields.get(key) or () if 'index' in row]


def _weekly_plan(status, options, plan):
    """只用没取消过的可见行动匹配模板。未命中时保留原因给本周规则。"""
    from .hajime_nia import choose_by_template

    if not plan or not plan.specs:
        return None, None
    if plan.exec != 'rule':
        return None, f'日程模板（{plan.source}）建议 {plan.describe(status.main())}；初 / N.I.A 选行动不调 LLM，按内置规则'
    if not options:
        return None, '可选项都取消过，日程模板不参与'
    try:
        return choose_by_template(status, options, plan)
    except Exception:
        log.exception('第 %s 周选项无法匹配日程模板', status.step)
        return None, '日程模板选择出错，交回内置规则'


class DailyChoices:
    """由宿主提供本局配置、状态补全和未观测字段，决策不持有设备。"""

    EXAM_RETRY_MAX = 3
    LESSON_MIN_STAMINA = 8
    RULE_TEMPLATE_OPTIONS = ('gift', 'outing', *_SHOPS)

    def _hajime_nia_status(self, state: GameState):
        from .hajime_nia import Status, exam_criteria

        raw, fields = state.produce or {}, state.page_fields or {}
        idol = raw.get('idol_card_id') or (self.profile.idol_id if self.profile else None)
        stage, criteria = fields.get('exam_next'), fields.get('criteria')
        if stage and not criteria:
            criteria = exam_criteria(raw['mode'], idol, stage)
        return Status(
            mode=raw['mode'], step=int(raw.get('step') or 0), stamina=int(raw.get('stamina') or 0),
            max_stamina=int(raw.get('max_stamina') or raw.get('stamina') or 1),
            produce_point=int(raw.get('produce_point') or 0), params=dict(raw.get('params') or {}),
            rest_left=raw.get('rest_left'), main_attr=raw.get('main_attr') or self.main_attr, criteria=criteria,
            stage=stage, idol=idol, business_vote_permil=int(raw.get('business_vote_permil') or 0),
            consult_price=raw.get('consult_delete_price'),
        )

    def _loose_hajime_nia_state(self, state: GameState) -> ProduceState | None:
        raw = dict(state.produce or {})
        if not _is_hajime_nia(raw.get('mode')):
            return None
        # 只给选牌补全空值，原观测仍用于判断字段可信度。初和 NIA 没有星星。
        for name in ('step', 'stamina', 'max_stamina', 'produce_point', 'params', 'growth_permil'):
            if raw.get(name) is None:
                raw[name] = {} if name in ('params', 'growth_permil') else 0
        return self.produce_state(replace(state, produce=raw))

    def _action_select_hajime_nia(self, state: GameState) -> Decision:
        from .hajime_nia import choose_action

        self.consult_used = set()
        fields, raw = state.page_fields, state.produce or {}
        declined = set(fields.get('declined_options') or ())
        shown = [row for row in fields.get('options') or () if row.get('option') and row['option'] not in self.unavailable_options]
        if not shown:
            return _wait()
        fresh = [row for row in shown if row['option'] not in declined]
        options = fresh or shown
        candidates = [Candidate(Action.produce_next(o['option'], attr=o.get('attr'), sp=o.get('sp'))) for o in options]
        missing = [key for key in ('stamina', 'max_stamina') if raw.get(key) is None]
        status = self._hajime_nia_status(state)
        plan = _schedule_safe(status.mode, status.step or None, idol=status.idol, produce_point=raw.get('produce_point'),
                              stamina=raw.get('stamina'), max_stamina=None if missing else status.max_stamina)
        warnings = [f'状态缺 {missing}，按默认值选'] if missing else []
        index, reason = _weekly_plan(status, fresh, plan)
        confidence = 0.85
        if index is None:
            if reason:
                warnings.append(reason)
            index, reason, _ = choose_action(status, options)
            confidence = 0.8
        return Decision(candidates[index].action, reason, 'fallback' if missing else 'rule', 0.5 if missing else confidence,
                        candidates, warnings=warnings, decider='action_select')

    def _hajime_nia_choice(self, state: GameState, decider: str) -> Decision | None:
        from .hajime_nia import choose_study, choose_outing

        if not _is_hajime_nia((state.produce or {}).get('mode')):
            return None
        choices = _indexed(state, 'choices')
        if not choices:
            return Decision(Action.event_select(1), f'{decider}：识别没给选项，选中间那项', 'fallback', 0.3,
                            warnings=['没有 page_fields.choices'], decider=decider)
        choose = choose_outing if decider == 'outing' else choose_study
        index, reason, _ = choose(self._hajime_nia_status(state), choices)
        return _event(decider, index, reason)

    def sales_place(self, state: GameState) -> Decision:
        from .hajime_nia import choose_sales_place

        if not (places := _indexed(state, 'places')):
            return _wait('sales_place', '营业场所没读到')
        index, reason, _ = choose_sales_place(self._hajime_nia_status(state), places, (state.produce or {}).get('drinks'))
        return _event('sales_place', index, reason)

    def sales_event(self, state: GameState) -> Decision:
        from .hajime_nia import choose_sales_event

        if not (choices := _indexed(state, 'choices')):
            return _wait('sales_event', '营业选项没读到')
        index, reason, _ = choose_sales_event(self._hajime_nia_status(state), choices)
        return _event('sales_event', index, reason)

    def audition_select(self, state: GameState) -> Decision:
        from agent.production.state import nia_tiers

        from .hajime_nia import choose_audition

        if not (tiers := _indexed(state, 'tiers')):
            return _wait('audition_select', '试镜档位没读到')
        status, fields = self._hajime_nia_status(state), state.page_fields
        avoid = nia_tiers.failing(status.mode, fields.get('stage') or status.stage) if nia_tiers.enabled() else set()
        votes = fields.get('votes')
        if votes is None:
            votes = (state.produce or {}).get('votes')
        index, number, reason, _ = choose_audition(status, votes, tiers, failed=int(fields.get('failed') or 0), avoid=avoid)
        action = Action(ActionKind.EVENT_SELECT, dict(select=int(index), audition_number=number))
        return Decision(action, reason, 'rule', 0.7, decider='audition_select')

    def exam_retry(self, state: GameState) -> Decision:
        """结果页的再挑战只用于查看费用，确认框另按实际费用判定。"""
        fields = state.page_fields
        used = int(fields.get('attempts') or 0)
        left, cost = fields.get('retries_left'), fields.get('cost')
        allowed, confidence = False, 0.9
        if used >= self.EXAM_RETRY_MAX:
            reason = f'这一场已经再挑戦 {used} 次（上限 {self.EXAM_RETRY_MAX}），不再挑戦'
        elif left is not None and int(left) <= 0:
            reason = '画面上没有剩余的再挑戦次数'
        elif (fields.get('stage') or 'result') == 'result':
            allowed, reason = True, f'没过，第 {used + 1} 次再挑戦（先看确认框花什么）'
        elif cost in ('free', 'ticket'):
            currency = '免费次数' if cost == 'free' else '已有的再挑戦チケット'
            allowed, reason = True, f'再挑戦花的是{currency}，确认（第 {used + 1} 次）'
        else:
            confidence = 0.7
            reason = '确认框要花ジュエル，取消' if cost == 'jewel' else '确认框读不出花什么，取消（不冒险花ジュエル）'
        args = dict(kind='exam_retry', confirm=allowed)
        if allowed and modes.family((state.produce or {}).get('mode')) == modes.NIA:
            args['reselect'] = True
            reason += '；N.I.A 回选档页降一档再打'
        return Decision(Action(ActionKind.DIALOG, args), reason, 'rule', confidence, decider='exam_retry')

    def action_select(self, state: GameState) -> Decision:
        if _is_hajime_nia((state.produce or {}).get('mode')):
            return self._action_select_hajime_nia(state)
        ps = self.produce_state(state)
        options = state.page_fields.get('options') or ()
        available = [row for row in options if row.get('option') not in self.unavailable_options] or None
        if ps is None:
            return self._action_select_without_state(available, state.produce)

        day = _step_for_options(ps, available) if available else ps.step
        if day is None:
            why = f'日程第 {ps.step} 步的选项和页面对不上，附近也找不到对得上的一步'
            return self._stale_step_fallback(available, state.produce, why)
        preview_state = ps if day == ps.step else replace(ps, step=day)
        unknown = self.unknown_fields(state, preview_state)
        try:
            preview = context.preview_action_select(preview_state, available, unknown)
            rows = [row for row in preview if row['option'] not in self.unavailable_options]
        except (KeyError, IndexError, StopIteration, TypeError) as error:
            why = f'选行动预览失败（{type(error).__name__}: {error}）'
            return self._stale_step_fallback(available, state.produce, why)

        decision = self._action_select_decide(preview_state, state, available, unknown, rows)
        if day == ps.step:
            return decision
        warning = f'日程第 {ps.step} 步的选项和页面对不上，按第 {day} 步预览（页头可能读偏）'
        source = 'fallback' if decision.source in ('rule', 'llm') else decision.source
        return replace(decision, source=source, warnings=[*decision.warnings, warning])

    def _stale_step_fallback(self, available: list[dict] | None, produce: dict | None, why: str) -> Decision:
        raw = dict(produce or {})
        raw.pop('step', None)
        choice = self._action_select_without_state(available, raw)
        return replace(choice, source='fallback', warnings=[*choice.warnings, why])

    def _action_select_without_state(self, available: list[dict] | None, produce: dict | None = None) -> Decision:
        if not available:
            return _wait()
        candidates = [Candidate(Action.produce_next(row['option'], attr=row.get('attr'))) for row in available]
        want = _partial_plan(produce or {}, available, self.profile)
        if want:
            action = Action.produce_next(want)
            confidence, reason = 0.5, f'状态不全，按日程模板第 {produce["step"]} 天选 {want}'
        else:
            pick = min(available, key=lambda row: (_DEFAULT_ORDER.get(row['option'], 99), -(row.get('hp_cost') or 0)))
            sp = context.LESSON_HP.get(pick.get('hp_cost')) if pick['option'] == 'training' else None
            action = Action.produce_next(pick['option'], attr=pick.get('attr'), sp=sp)
            confidence, reason = 0.3, '状态不全，按固定顺序兜底'
        return Decision(action, reason, 'fallback', confidence, candidates,
                        warnings=['ProduceState 字段不全，没有预演'], decider='action_select')

    def _action_select_decide(self, ps: ProduceState, state: GameState, available, unknown, rows: list[dict]) -> Decision:
        if not rows:
            return _wait()
        # 过滤不可用项后下标可能已变化，摘要、动作和模板使用同一组下标。
        indexed = [dict(row, index=i) for i, row in enumerate(rows)]
        candidates = [Candidate(p.action, preview=p.summary) for p in context.to_previews(indexed)]
        affordable = [i for i, row in enumerate(indexed) if ps.stamina + row.get('delta', {}).get('stamina', 0) >= 0]
        blocked = {i: why for i in range(len(indexed)) if (why := _rest_blocked(ps, indexed, i))}
        legal = [i for i in affordable if i not in blocked] or affordable
        if len(legal) == 1:
            why = f'只剩一个可选行动（休息被拦：{next(iter(blocked.values()))}）' if blocked else '只有一个体力够的行动'
            return Decision(candidates[legal[0]].action, why, 'rule', 1.0, candidates, decider='action_select')

        from .cultivation_policy import current

        policy = current()
        preferred = policy.route_options(indexed, legal, ps) if policy else []
        if preferred:
            # Keep the existing per-attribute, SP and R1 evaluation within a preferred activity.
            index, why = preferred[0], ''
            if len(preferred) > 1:
                answer = self._action_select_rule(ps, indexed, preferred)
                index, why = answer or self._action_select_fallback(ps, indexed, preferred, None)
            reason = f'日程优先 {indexed[index]["选项"]}' + (f'（{why}）' if why else '')
            return Decision(candidates[index].action, reason, 'rule', 0.9, candidates, decider='action_select')

        plan = _schedule(ps)
        warning = _template_miss(ps, indexed, legal, plan)
        if warning:
            plan = _schedule(ps, builtin_only=True)
        answer = self._action_select_rule(ps, indexed, legal, plan)
        if answer is None:
            answer = self._action_select_fallback(ps, indexed, legal, plan.primary if plan else None, plan)
            source, confidence = 'fallback', 0.3
        else:
            source, confidence = 'rule', 0.9
        index, reason = answer
        return Decision(candidates[index].action, reason, source, confidence, candidates,
                        warnings=[warning] if warning else [], decider='action_select')

    def _action_select_rule(self, ps: ProduceState, rows: list[dict], legal: list[int], res=None) -> tuple[int, str] | None:
        if res is not None:
            selected = self._template_rule(ps, rows, legal, res)
            if selected is not None:
                return selected
            if not res.builtin and res.specs and res.exec == 'hint':
                return None
        # 选拔课程可以直取主属性。本战沿用首轮倍率预演，不套用主属性优先。
        if ps.mode == FINALS or ps.stamina < self.LESSON_MIN_STAMINA:
            return None
        kinds = {rows[i]['option'] for i in legal}
        if 'training' not in kinds or kinds - {'training', 'rest'}:
            return None
        main, basis = context.main_attr_basis(ps)
        if main is None:
            return None
        matches = [i for i in legal if rows[i]['option'] == 'training' and rows[i].get('attr') == main]
        if not matches:
            return None
        chosen = max(matches, key=lambda i: bool(rows[i].get('sp')))
        special = '，SP' if rows[chosen].get('sp') else ''
        return chosen, f'只能上课程：只上主属性 {main}（{basis}）{special} [もりし]（规则直接定，不调 LLM）'

    def _template_rule(self, ps: ProduceState, rows: list[dict], legal: list[int], res) -> tuple[int, str] | None:
        if res.exec != 'rule' or not res.specs:
            return None
        spec, matches, skipped = schedule_templates.pick(res, rows, legal, context.main_attr(ps))
        if spec is None or (res.builtin and res.auto and len(matches) > 1):
            return None
        chosen = matches[0]
        if len(matches) > 1:
            chosen, _ = self._action_select_fallback(ps, rows, matches, spec.option, None)
        title = '社区模板' if res.builtin else f'日程模板（{res.source}）'
        reason = f'{title}：第 {ps.step} 天 {rows[chosen]["选项"]}'
        if not res.builtin:
            notes = [res.branch, res.note, '跳过 ' + '、'.join(skipped) if skipped else None]
            if detail := '；'.join(filter(None, notes)):
                reason += f'（{detail}）'
        return chosen, reason + '（规则直接定，不调 LLM）'

    def _action_select_fallback(
        self, ps: ProduceState, rows: list[dict], legal: list[int], template: str | None, res=None
    ) -> tuple[int, str]:
        main = context.main_attr(ps)
        secondary = [a for a in ATTRS if a != main]
        try:
            targets = _r1_requirements(ps)
            weakest = min(secondary, key=lambda a: ps.params[a] / targets[a])
        except context.ExamRequirementsUnavailable:
            weakest = min(secondary, key=lambda a: ps.params.get(a) or 0)

        # 玩家按顺序列出的第一组可行动作优先，仅在该组内部比较收益。
        custom = res is not None and not res.builtin and bool(res.specs)
        if custom:
            spec, matches, _ = schedule_templates.pick(res, rows, legal, main)
            if spec is not None:
                legal = matches
        gains = {i: rows[i]['R1倍率增量'] for i in legal if ps.mode == FINALS and rows[i].get('R1倍率增量') is not None}
        peak = max(gains.values(), default=0) or 1

        def value(i):
            row = rows[i]
            option = row['option']
            preference = 10.0 if not custom and template == option else 0.0
            if i in gains:
                return preference + 3 * gains[i] / peak
            if option == 'training':
                return preference + 3 * (main is not None and row.get('attr') == main) + 1.5 * bool(row.get('sp'))
            if option == 'class':
                return preference + 2 * (row.get('attr') == weakest)
            if option in _SHOPS and template in _SHOPS:
                return preference + 8
            if option == 'rest':
                if _rest_blocked(ps, rows, i):
                    return preference - 20
                return preference + (4 if ps.stamina < 8 else -5)
            return preference

        best = max(legal, key=value)
        label = f'日程模板（{res.source}）：{res.describe(main)}' if custom else f'社区模板：{template or "无"}'
        why = f'本战按 R1 倍率增量 {gains[best]}' if best in gains else f'主属性 {main or "未知"}，授業补 {weakest}'
        return best, f'兜底（{label}；{why}）→ {rows[best]["选项"]}'
