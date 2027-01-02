"""培育局面和单步结果。日程、计算及字段约定参考 matto49/hiro-gakumas-hero
df0d2ae9 的 state/context.py 与 brain/hif_rules.py (AGPL-3.0-or-later)。

只预演当前选项。事件记账与实测状态不在这里修改，预演结果不能作为动作回执。
"""

from __future__ import annotations

from threading import local
from collections import Counter
from dataclasses import dataclass

from agent.production import preferences
from agent.production.brain import hif_rules as rules

from .produce import ATTRS, FINALS, SELECTION, LessonOption, ProduceState

UNKNOWN = '未识别'
LESSON_HP = {8: True, 6: False}
EXAMS = {
    SELECTION: {7: ('选拔①', 's1'), 13: ('选拔②', 's2'), 20: ('选拔③', 's3')},
    FINALS: {7: ('本战R1', 'r1'), 9: ('本战R2', 'r2')},
}
OPTION_CN = {
    'class': '授業', 'training': '公開レッスン', 'shop': '相談', 'outing': '外出', 'gift': '差し入れ',
    'special_guidance': '特別指導', 'interval': '轮间', 'exam': '考试', 'round1': 'R1', 'round2': 'R2', 'rest': '休息',
}
TIER = {'Great': '◎', 'Good': '○', 'Normal': '△', 'Bad': '×'}
ASSESS_PERMIL = 110
_ENUM = {'Vo': 'Vocal', 'Da': 'Dance', 'Vi': 'Visual'}
SUPPORT_TYPE = {f'SupportCardType_{name}': attr for attr, name in _ENUM.items()}
R1_TURN_PROXY = False
_LOCAL = local()


def catalog():
    from .catalog import catalog as current

    return current()


def _scale(value: int, permil: int) -> int:
    return (permil * value) // 1000


def card_name(card_id: str, upgrade: int = 0) -> str:
    return f"{catalog().card(card_id, 0)['name']}{'+' * upgrade}"


def drink_name(drink_id: str | None) -> str:
    if not drink_id:
        return '未知饮料'
    try:
        return catalog().one('ProduceDrink', drink_id)['name']
    except (LookupError, TypeError, RuntimeError):
        return f'未知饮料（{drink_id}）'


@dataclass
class Schedule:
    stages: list[dict]

    def stage(self, position: int) -> dict:
        return self.stages[position - 1]

    def export(self) -> dict:
        return dict(stages=self.stages)


class ScheduleUnavailable(RuntimeError):
    """缺少本模式的日程。"""


class ExamRequirementsUnavailable(RuntimeError):
    """主表或考试规则不可用。"""


def schedule(mode: str) -> Schedule:
    cache = _LOCAL.__dict__.setdefault('schedules', {})
    if mode not in cache:
        from agent.production.defaults.assets import source

        stages = source().schedule(mode)
        if not stages:
            raise ScheduleUnavailable(f'缺少 {mode} 的培育日程')
        cache[mode] = Schedule(stages)
    return cache[mode]


def _requirements() -> dict:
    if not preferences.rules_enabled():
        raise ExamRequirementsUnavailable('本局不使用考试模拟')
    if getattr(_LOCAL, 'requirements', None) is None:
        from agent.production.paths import prepare_rules
        from agent.production.defaults.assets import source

        try:
            prepare_rules()
            _LOCAL.requirements = source().exam_requirements('hif') or {}
        except (ImportError, OSError, ValueError) as exc:
            raise ExamRequirementsUnavailable('考试主表或规则库不可用') from exc
    if not _LOCAL.requirements:
        raise ExamRequirementsUnavailable('未取得 HIF 审查要求及倍率规则')
    return _LOCAL.requirements


def hif_preview(mode: str, position: int, params: dict, *, idol_card_id=None, catalog=None) -> dict:
    # 所用连接由主表层按线程提供，保留调用方的 catalog 关键字。
    return _requirements()['preview'](mode, position, params, idol_card_id)


def assessment(value: int, requirement: int, *_permil) -> str:
    return _requirements()['assessment'](value, requirement)


def tier_gap(value: int, requirement: int) -> dict:
    grade = assessment(value, requirement)
    row = {'值': value, '基准': requirement, '评定': TIER[grade]}
    if grade != 'Great':
        target, floor = {
            'Bad': ('△', (requirement * (1000 - ASSESS_PERMIL) + 999) // 1000),
            'Normal': ('○', requirement + 1),
            'Good': ('◎', (requirement * (1000 + ASSESS_PERMIL) + 999) // 1000),
        }[grade]
        row[f'到{target}还差'] = max(1, floor - value)
    return row


def support_counts(state: ProduceState) -> dict | None:
    if not state.supports:
        return None
    counts = dict.fromkeys(ATTRS, 0)
    for item in state.supports:
        try:
            attr = SUPPORT_TYPE.get(catalog().one('SupportCard', item.support_card_id)['type'])
        except (LookupError, TypeError, RuntimeError):
            continue
        if attr:
            counts[attr] += 1
    return counts


def growth(state: ProduceState, attr: str) -> int:
    return (state.growth_permil or {}).get(attr) or 1000


def main_attr_basis(state: ProduceState) -> tuple[str | None, str]:
    if state.main_attr in ATTRS:
        return state.main_attr, '运行配置指定'
    counts = support_counts(state)
    if counts and any(counts.values()):
        top = [a for a, n in counts.items() if n == max(counts.values())]
        reason = '支援卡编成 ' + ' / '.join(f'{a} {counts[a]}' for a in ATTRS)
        incomplete = reason + '并列、成长率没读全，主属性未知'
    else:
        top = ATTRS
        reason = '支援卡未识别，按成长率最高推测，可能不准'
        incomplete = '支援卡未识别、成长率也没读全，主属性未知'
    # 缺成长时可按无加成预演，但不能用该占位值打破支援卡数量的平局。
    if len(top) > 1 and not all((state.growth_permil or {}).get(a) for a in top):
        return None, incomplete
    return max(top, key=lambda a: growth(state, a)), reason


def main_attr(state: ProduceState) -> str | None:
    return main_attr_basis(state)[0]


def params_complete(params: dict | None) -> bool:
    return all(isinstance((params or {}).get(a), (int, float)) for a in ATTRS)


def upcoming_exams(state: ProduceState) -> list[tuple[str, int]]:
    left = [(state.mode, p) for p in EXAMS.get(state.mode, ()) if p >= state.step]
    if state.mode == SELECTION:
        left.extend((FINALS, p) for p in EXAMS[FINALS])
    return left


def exam_tomorrow(state: ProduceState) -> bool:
    pos = state.step + 1
    return pos in EXAMS.get(state.mode, {}) and (state.mode, pos) != (FINALS, 9)


def rest_real_gain(state: ProduceState) -> tuple[int, int, int]:
    cap, hp = state.max_stamina, state.stamina
    recovered = min(cap - hp, cap // 2)
    next_hp = hp + (cap // 2 if exam_tomorrow(state) else 0)
    return recovered, min(cap, next_hp), min(cap, next_hp + recovered)


def spending_days(state: ProduceState) -> list[int]:
    try:
        days = schedule(state.mode).stages
    except ScheduleUnavailable:
        return []
    return [n for n, day in enumerate(days, 1) if n >= state.step and {'shop', 'special_guidance'}.intersection(day['options'])]


def _trend_or_none(idol_card_id):
    from .knowledge import idol_trend

    try:
        return idol_trend(idol_card_id)
    except (LookupError, AttributeError, TypeError):
        return None


def _apply_params(state: ProduceState, gains: dict) -> tuple[dict, dict]:
    start = state.params or {}
    end = start.copy()
    effective = {}
    for a, amount in gains.items():
        if isinstance(start.get(a), (int, float)):
            end[a] = min(start[a] + amount, state.param_cap)
            effective[a] = end[a] - start[a]
    return end, effective


def _r1_gain(state, delta, *, approximate):
    from .knowledge import TURN_SPLIT

    if state.mode != FINALS or not params_complete(state.params):
        return None
    trend = _trend_or_none(state.idol_card_id)
    gains = {a: delta[a] for a in ATTRS if delta.get(a)}
    if not trend or not gains:
        return None
    kind, order = trend
    turns = dict(zip(order, TURN_SPLIT[kind]['r1']))
    if approximate:
        _, actual = _apply_params(state, gains)
        return sum(turns[a] * change for a, change in actual.items())
    end = {a: min(state.param_cap, state.params[a] + gains.get(a, 0)) for a in ATTRS}

    def bonus(params):
        return hif_preview(FINALS, 7, params, idol_card_id=state.idol_card_id)['parameter_bonus_permil']

    try:
        before, after = bonus(state.params), bonus(end)
    except ExamRequirementsUnavailable:
        return None
    return sum(turns[a] * (after[a] - before[a]) for a in ATTRS)


def r1_bonus_gain(state: ProduceState, delta: dict) -> int | None:
    return _r1_gain(state, delta, approximate=False)


def r1_turn_weighted_gain(state: ProduceState, delta: dict) -> int | None:
    return _r1_gain(state, delta, approximate=True)


def _criteria(state, mode, position):
    preview = hif_preview(mode, position, state.params, idol_card_id=state.idol_card_id)
    config = preview['source']['battle_config']
    return preview, {a: config[name.lower()] for a, name in _ENUM.items()}


def _tier_changes(state, after):
    if not params_complete(state.params) or not params_complete(after):
        return []
    upcoming = upcoming_exams(state)[:1]
    if state.mode == SELECTION:
        upcoming.append((FINALS, 7))
    changes = []
    for mode, pos in upcoming:
        try:
            _, requirements = _criteria(state, mode, pos)
        except ExamRequirementsUnavailable:
            return []
        for a, floor in requirements.items():
            previous, new = (TIER[assessment(values[a], floor)] for values in (state.params, after))
            if previous != new:
                changes.append(f'{EXAMS[mode][pos][0]} {a} {previous}→{new}')
    return changes


def _hp_note(state, after):
    note = f'体力 {after}/{state.max_stamina}'
    next_exam = next(iter(upcoming_exams(state)), None)
    if next_exam and next_exam[0] == state.mode and next_exam != (FINALS, 9):
        mode, pos = next_exam
        days = pos - state.step - 1
        note += f'，距{EXAMS[mode][pos][0]}还有 {days} 天行动，考前预计恢复 {state.max_stamina // 2}'
    return note


def _likely_sub(state, main):
    trend = _trend_or_none(state.idol_card_id)
    weights = rules.sub_parameter_weights(main, trend[1] if trend else ATTRS)
    attr = max(weights, key=weights.get)
    basis = f'按流行顺序估计约 {weights[attr]:.0%}' if trend else '缺流行顺序，按 Vo、Da、Vi 顺序假设'
    return attr, f'副属性未读到，{basis}为 {attr}'


def _preview_gains(state, row, gains, unknown):
    after, effective = _apply_params(state, gains)
    row['属性'] = ' '.join(f'{attr}+{value}' for attr, value in effective.items()) or UNKNOWN
    row['delta'] = effective | row['delta']
    if row['option'] == 'training' and any(effective[a] < gains[a] for a in effective):
        row['注意'] = '上限未读到，按 3000 估计有溢出' if 'param_cap' in unknown else '属性已达上限，存在溢出'
    if changes := _tier_changes(state, after):
        row['评定变化'] = changes
    return row


def preview_lessons(state: ProduceState, lessons: list[LessonOption], unknown=frozenset()) -> list[dict]:
    stage = schedule(state.mode).stage(state.step)
    table = [catalog().one('ProduceStepOpenLesson', key) for key in stage['open_lesson_ids']]
    points = stage['base_p_points']
    previews = []
    for lesson in lessons:
        main = lesson.main
        sub, sub_note = (lesson.sub, None) if lesson.sub else _likely_sub(state, main)
        for sp in (True, False) if lesson.sp is None else (lesson.sp,):
            level = next(r for r in table if r['subParameterType'].endswith(_ENUM[sub]) and ('-sp-' in r['id']) == sp)
            cost = level['stamina']
            stars = _scale(level['star'], state.star_permil)
            raw = {
                a: _scale(level[key], growth(state, a))
                for a, key in ((main, 'mainParameter'), (sub, 'subParameter'))
            }
            row = {
                'option': 'training', 'attr': main, 'sp': sp,
                '选项': f"{main} 课程（副 {sub}，{'SP' if sp else '非 SP'}）" + ('〔SP 待读取〕' if lesson.sp is None else ''),
                '星星': f'+{stars}' + (f' → {state.star + stars}' if state.star is not None else ''),
                'P点': f'+{points}', '体力': f'-{cost}' + ('（不够）' if cost > state.stamina else ''),
                '之后': _hp_note(state, state.stamina - cost),
                'delta': {'star': stars, 'stamina': -cost, 'produce_point': points},
            }
            if sub_note:
                row['副属性'] = sub_note
            if 'star_permil' in unknown:
                row['星星'] += '（获得倍率未读到，按 1× 估算）'
            previews.append(_preview_gains(state, row, raw, unknown))
    return previews


def _class_entry(state, stage, attr, unknown):
    if not isinstance((state.params or {}).get(attr), (int, float)):
        # 与缺当日日程同样交回已有页面兜底，不能把缺读当作该课收益为零。
        raise KeyError(attr)
    key = state.mode, stage['day']
    effect = '获得未强化卡' if key in rules.CLASS_GAIN_DAYS else '换卡，继承强化并清除定制'
    row = {
        'option': 'class', 'attr': attr, 'sp': None, '选项': f'授業 {attr}',
        '卡': f'A、B 选择扣 5 体力并{effect}，眠気不扣体力',
        '之后': _hp_note(state, state.stamina - 5), 'delta': {'stamina': -5},
    }
    return _preview_gains(state, row, {attr: rules.CLASS_PARAMETER[key]}, unknown)


def _card_stars(state, unknown):
    if state.wappen_left or 'wappen_left' in unknown:
        return _scale(10, state.star_permil)
    return 0


def _simple_entry(state, option, unknown):
    row = {'option': option, '选项': OPTION_CN.get(option, option), 'delta': {}}
    if option in ('exam', 'round1', 'round2'):
        row['说明'] = '进入考试'
    elif option == 'special_guidance':
        row['说明'] = '定制卡牌，价格以画面为准'
    elif option == 'shop':
        upgrade, delete = (rules.service_price(n) for n in (state.upgrades_done, state.deletes_done))
        row['P点'] = state.produce_point
        row['价格'] = f'强化 {upgrade}P、删除 {delete}P，卡 R+100/SR 50/SR+110/SSR 100/SSR+150，饮料 50/75/100，首格七折'
    elif option == 'rest':
        recovery, skip, rest = rest_real_gain(state)
        row.update(体力=f'+{recovery}', 代价='不获得属性、星星和卡', delta=dict(stamina=recovery))
        if exam_tomorrow(state):
            row['实际收益'] = f'开考体力由 {skip} 增至 {rest}，实际多 {rest - skip}' + ('（零收益）' if skip == rest else '')
    elif option in ('outing', 'gift'):
        stars = _card_stars(state, unknown)
        note = f'ワッペン 星星 +{stars}'
        if 'wappen_left' in unknown:
            note += '（次数未识别）'
        if 'star_permil' in unknown:
            note += '（倍率未识别，按 1× 估）'
        if option == 'outing':
            recovery = min(state.max_stamina - state.stamina, _scale(state.max_stamina, rules.OUTING_RECOVER_PERMIL))
            row.update(体力=f'+{recovery}', 获得=f'饮料和主效果卡（{note}）', 之后=_hp_note(state, state.stamina + recovery),
                       加码=f'付 50P 或加入眠気可再选一张强化卡（再加 {stars} 星星）', delta=dict(stamina=recovery, star=stars))
        else:
            row.update(P点=f'+{rules.PRESENT_POINTS}', 获得=f'SR/SSR 饮料和技能卡（{note}）',
                       delta=dict(produce_point=rules.PRESENT_POINTS, star=stars))
    return row


def _calendar_options(state, stage):
    options = stage['options']
    choices = [dict(option=kind, attr=a) for kind in ('training', 'class') if kind in options for a in ATTRS]
    choices.extend(dict(option=kind) for kind in options if kind not in ('training', 'class'))
    if stage['kind'] == 'choice' and state.stamina < state.max_stamina:
        choices.append(dict(option='rest'))
    return choices


def preview_action_select(state: ProduceState, available: list[dict] | None = None, unknown=frozenset()) -> list[dict]:
    """已有可见行时按原顺序处理，只有缺帧才用日程展开候选。"""
    stage = schedule(state.mode).stage(state.step)
    known = {lesson.main: lesson for lesson in state.lessons.get(state.step) or ()}
    rows = []
    for item in _calendar_options(state, stage) if available is None else available:
        option, attr = item.get('option'), item.get('attr')
        if option == 'training' and attr:
            saved = known.get(attr, LessonOption(attr))
            cost = item.get('hp_cost')
            sp = saved.sp if cost is None else LESSON_HP.get(cost)
            rows.extend(preview_lessons(state, [LessonOption(attr, saved.sub, sp)], unknown))
        elif option == 'class' and attr and option in stage['options']:
            rows.append(_class_entry(state, stage, attr, unknown))
        else:
            rows.append(_simple_entry(state, option, unknown))
    for i, row in enumerate(rows):
        row['index'] = i
        if row['option'] in ('class', 'training') and state.mode == FINALS:
            gain = r1_bonus_gain(state, row['delta'])
            if gain is None and preferences.get('GKH_R1_TURN_PROXY', str(int(R1_TURN_PROXY))) == '1':
                gain = r1_turn_weighted_gain(state, row['delta'])
                if gain is not None:
                    row['R1倍率增量说明'] = '按各属性的回合数与属性增量估算，仅比较本步选项'
            if gain is not None:
                row['R1倍率增量'] = gain
    return rows


def _rating(info):
    if not info:
        return '攻略未提及'
    return (info['tier'] or '—') + ('·必拿' if info.get('must') else '')


def _is_hajime_nia(mode):
    from .modes import NIA, HAJIME, family

    return family(mode) in (HAJIME, NIA)


def preview_card_pick(state: ProduceState, candidates: list[dict], *, change=False, unknown=frozenset()) -> dict:
    from agent.production import master
    from agent.production.brain import flows
    from agent.production.brain.cards import card_view
    from agent.production.brain.cultivation_policy import active_flow

    from .knowledge import YARUKI_CARDS

    hif = not _is_hajime_nia(state.mode)
    flow = active_flow() if hif else None
    amount = int(not change)
    stars = _card_stars(state, unknown) if hif and not change else 0
    owned = Counter(c.card_id for c in state.deck)
    rows = []
    for index, card in enumerate(candidates):
        cid, level = card['card_id'], card.get('upgrade') or 0
        exact = catalog().card(cid, level)
        view = card_view(index, master.card(cid, level), available=True)
        cost = f"{exact['stamina']}（先扣元气，不够扣体力）"
        if extra := exact.get('forceStamina'):
            cost += f'，另直接扣体力 {extra}'
        if flow:
            rule = flows.priority(state.idol_card_id, cid)
            rating = f"流派权重 {rule['weight']}（{rule['role']}）" if rule else '流派表未收录'
        else:
            info = YARUKI_CARDS.get(cid)
            rating = _rating(info) + ('：' + info['note'] if info else '')
        delta = dict(deck_size=amount)
        if hif:
            delta['star'] = stars
        row = {'index': index, '卡': card_name(cid, level), '效果': view.text, '费用': cost,
               '社区评级': rating, 'delta': delta}
        if view.tags.extra_actions:
            row['压缩'] = '增加技能卡使用数'
        if view.tags.once:
            row['用后除外'] = True
        if owned[cid]:
            row['已持有'] = owned[cid]
        rows.append(row)
    other = []
    result = {
        '方式': 'セレクトチェンジ（换掉一张，不触发获得）' if change else '获得',
        '拿后牌组张数': len(state.deck) + amount if state.deck else '未知（牌组未识别）',
        '候选': rows, '也可以': other,
    }
    if hif:
        result['ワッペン星星'] = (f'未识别（还有次数的话 +{stars}）' if 'wappen_left' in unknown else f'+{stars}') if stars else '无'
    for key, label, name in (('excludes_left', '禁用剩余', '禁用一张（补新候选）'), ('rerolls_left', '刷新剩余', '刷新全部')):
        result[label] = UNKNOWN if key in unknown else getattr(state, key)
        if result[label]:
            other.append(name + ('（次数未识别，以画面为准）' if key in unknown else ''))
    if not change:
        other.append('不拿')
    return result


MACHINE_KEYS = ('option', 'attr', 'sp', 'delta')


def for_llm(rows: list[dict]) -> list[dict]:
    return [{key: value for key, value in row.items() if key not in MACHINE_KEYS} for row in rows]


def to_previews(rows: list[dict], page='action_select') -> list:
    from agent.production.contracts import Action, Preview

    previews = []
    for row, summary in zip(rows, for_llm(rows)):
        if page == 'action_select':
            action = Action.produce_next(row['option'], attr=row.get('attr'), sp=row.get('sp'))
        else:
            action = Action.activate_effect(row['index'])
        previews.append(Preview(action, dict(row.get('delta') or {}), summary=summary, engine='formula'))
    return previews
