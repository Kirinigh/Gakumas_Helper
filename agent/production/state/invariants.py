"""观测检查与收支核对。规则依据 matto49/hiro-gakumas-hero df0d2ae9 state/invariants.py (AGPL-3.0-or-later)。"""

from collections import Counter, defaultdict

from agent.production.contracts import Check
from agent.production.loop.reduce import SECTION

from .produce import ATTRS

DEFAULT_PARAM_CAP = 3000
DEFAULT_DRINK_SLOTS = 4
MULT_TOL = 0.01
NPC_JUMP = 3.0
SPEND_KINDS = {'SHOP_BUY', 'SHOP_UPGRADE', 'SHOP_DELETE', 'CARD_DELETE', 'INTERVAL_BUY', 'INTERVAL_UPGRADE',
               'INTERVAL_RECOVER', 'OUTING_PAID', 'CUSTOMIZE', 'CARD_UPGRADE', 'CARD_CUSTOMIZE', 'ROUND_INTERVAL_BUY'}
_EQUIVALENTS = {'SHOP_DELETE': 'CARD_DELETE', 'SHOP_UPGRADE': 'CARD_UPGRADE', 'CUSTOMIZE': 'CARD_CUSTOMIZE',
                'ROUND_INTERVAL_BUY': 'INTERVAL_BUY'}
_ACTIONS = {'read_error': 'discard_reread', 'model_gap': 'mark_pending', 'consistent': 'accept'}


def provisional(event):
    """未定的交换、删卡、换瓶提示不能证明本步发生了收支。"""
    row = event if isinstance(event, dict) else vars(event)
    if row.get('confirmed') is False:
        return True
    if row.get('origin') != 'observed' or row.get('confirmed') is not None:
        return False
    return ((row.get('ref') or {}).get('page') in ('DIALOG', 'SKILL_CARD_REMOVAL', 'PDRINK_MAX')
            or bool((row.get('args') or {}).get('overflow')))


def _rows(events, *, cost):
    """按物品、强化和来源分别计数。同源两次购买仍算两次，不再叠加同笔的弹窗。"""
    records = defaultdict(lambda: defaultdict(list))
    for event in events:
        row = event if isinstance(event, dict) else event.to_dict()
        if provisional(row):
            continue
        kind = row.get('kind')
        facts = row.get('args') or {}
        if cost:
            if kind not in SPEND_KINDS:
                continue
            key = _EQUIVALENTS.get(kind, kind)
        elif kind == 'CARD_ACQUIRE' or (kind == 'SHOP_BUY' and facts.get('card_id')):
            key = 1
        elif kind in ('SHOP_DELETE', 'CARD_DELETE'):
            key = -1
        else:
            continue
        item = facts.get('card_id') or facts.get('drink_id') or facts.get('pitem_id')
        origin = row.get('origin') or ('observed' if row.get('basis') == 'observe_only' else 'action')
        records[key, item, facts.get('upgrade')][origin, kind].append(facts)

    def rank(entry):
        (origin, _), facts = entry
        return len(facts), all(row.get('price') is not None for row in facts), origin != 'observed'

    for (key, _, _), choices in records.items():
        for facts in max(choices.items(), key=rank)[1]:
            yield key, facts


def deck_delta(events):
    rows = [e if isinstance(e, dict) else e.to_dict() for e in events]
    exchanges = {(row.get('seq'), (row.get('args') or {}).get('card_id')) for row in rows
                 if row.get('kind') == 'CARD_CHANGE' and not provisional(row)}
    counted = (row for row in rows if row.get('kind') != 'CARD_ACQUIRE'
               or ((row.get('ref') or {}).get('paired'), (row.get('args') or {}).get('card_id')) not in exchanges)
    return sum(sign for sign, _ in _rows(counted, cost=False))


def p_spend(events):
    return sum(int(row.get('price') or 0) for _, row in _rows(events, cost=True))


def _result(seq, path, expected, got, rule, verdict, note=None):
    return Check(seq=seq, field=path, predicted=expected, observed=got, rule=rule, verdict=verdict,
                 action=_ACTIONS[verdict], note=note)


def _pct_diff(actual, expected):
    diff = actual - expected
    return f'差 {diff:+d}‰（{diff / expected:+.1%}）'


def model_permil_checks(seq, label, model, brief):
    checks = []
    for attr in ATTRS:
        rate, target = (model or {}).get(attr), (brief or {}).get(attr)
        if rate and target:
            actual = int(rate)
            verdict = 'model_gap' if abs(actual - target) > target * MULT_TOL else 'consistent'
            checks.append(_result(seq, f'exam.model_permil.{attr}', target, actual, 'model_permil', verdict,
                                  f'{label} 模型 {actual}，说明页 {target}，{_pct_diff(actual, target)}'))
    return checks


def _multiplier(fields, brief, judge):
    attr, rate = fields.get('attr'), fields.get('multiplier_permil')
    target = (brief or {}).get(attr)
    if not target or rate is None:
        return
    bad = abs(target - rate) > target * MULT_TOL
    matches = [key for key in brief if brief[key] == rate]
    if bad and len(matches) == 1 and list(brief.values()).count(target) == 1:
        judge(True, 'exam.attr', matches[0], attr, 'attr_multiplier', note=f'倍率 {rate} 对应 {matches[0]}')
    else:
        judge(bad, 'exam.multiplier_permil', {'attr': attr, 'value': target} if bad else target, rate, 'attr_multiplier',
              note=_pct_diff(rate, target) if rate != target else None)


def _rank(fields, previous, judge):
    rank, score, rivals = (fields.get(key) for key in ('my_rank_index', 'score', 'npc_scores'))
    if rank is None or score is None:
        return
    if rivals and None not in rivals:
        if rivals != sorted(rivals, reverse=True):
            judge(True, 'exam.npc_scores', '按名次不增', rivals, 'rank_consistency')
            return
        lower = rivals[rank-1] if 1 <= rank <= len(rivals) else 0
        upper = rivals[rank-2] if 2 <= rank <= len(rivals)+1 else None
        if score < lower or (upper is not None and score > upper):
            # 玩家分数连续而对手分数出现数量级跳变时，应舍弃对手读数。
            old_score, old = previous.get('score'), previous.get('npc_scores') or ()
            if old_score is not None and score >= old_score and len(old) == len(rivals) and any(
                    a is not None and a >= 100 and max(a, b) > NPC_JUMP * min(a, b) for a, b in zip(old, rivals)):
                judge(True, 'exam.npc_scores', dict(rank=rank, score=score), rivals, 'rank_consistency')
            else:
                judge(True, 'exam.score', dict(min=lower, max=upper), score, 'rank_consistency')
            return
    judge(False, 'exam.score', '名次自洽', score, 'rank_consistency')


def _digits(old, current, *, prefix=False):
    a, b = str(old), str(current)
    return current < old and len(b) < len(a) and (a.startswith(b) if prefix else b in a)


def _exam(fields, previous, brief, judge):
    before, now = previous.get('remaining_turns'), fields.get('remaining_turns')
    same = now is not None and before is not None and now <= before + 1
    history = previous if same else {}
    old, score = history.get('score'), fields.get('score')
    if old is not None and score is not None:
        a, b = str(old), str(score)
        extra = old >= 100 and len(b) == len(a) + 1 and (b.startswith(a) or b.endswith(a))
        judge(_digits(old, score), 'exam.score', old, score, 'digit_count', note='掉位')
        judge(extra, 'exam.score', old, score, 'digit_count', note='多读一位')
        judge(score < old, 'exam.score', {'min': old}, score, 'score_monotonic')
    genki, prior = fields.get('genki'), history.get('genki')
    if genki is not None and prior is not None:
        lost = prior >= 1000 and genki < 1000 and genki in (int(str(prior)[1:]), int(str(prior)[2:]))
        judge(lost, 'exam.genki', prior, genki, 'digit_count', note='四位数首位掉位')
    _rank(fields, history, judge)
    if same:
        # 加回合与漏帧只作提示，是否采信由剩余回合逻辑决定。
        judge(not 0 <= before - now <= 1, 'exam.remaining_turns', {'min': before - 1} if now < before - 1 else before,
              now, 'turn_step', verdict='model_gap')
    _multiplier(fields, brief, judge)


def _day(fields, prod, events, judge):
    cap = fields.get('param_cap') or prod.get('param_cap') or DEFAULT_PARAM_CAP
    params, previous = fields.get('params') or {}, prod.get('params') or {}
    for key in ATTRS:
        value, old = params.get(key), previous.get(key)
        if value is None:
            continue
        name = f'produce.params.{key}'
        judge(not 0 <= value <= cap, name, dict(min=0, max=cap), value, 'range')
        if old is not None:
            judge(_digits(old, value), name, old, value, 'digit_count', note='掉位')
            judge(value < old, name, {'min': old}, value, 'param_monotonic')
    hp, maximum = fields.get('stamina'), fields.get('max_stamina') or prod.get('max_stamina')
    if hp is not None and maximum:
        judge(not 0 <= hp <= maximum, 'produce.stamina', dict(min=0, max=maximum), hp, 'range')
    for key in ('star', 'produce_point'):
        value, old = fields.get(key), prod.get(key)
        if value is None:
            continue
        name = f'produce.{key}'
        judge(value < 0, name, {'min': 0}, value, 'range')
        if old is None:
            continue
        judge(_digits(old, value, prefix=key == 'produce_point'), name, old, value, 'digit_count', note='掉位')
        if key == 'star':
            judge(value < old, name, {'min': old}, value, 'star_monotonic')
        elif events:
            gain = sum(int((e.get('args') or {}).get('points') or 0) for e in events)
            spend = p_spend(events)
            expected = old + gain - spend
            judge(expected != value, name, expected, value, 'p_delta', verdict='model_gap', note=f'花费 {spend}、获得 {gain}')


def check_invariants(prev, obs, *, events=None, debug=False):
    errors, verified = [], []

    def judge(bad, path, expected, value, rule, *, verdict='read_error', note=None):
        if bad or debug:
            target = errors if bad else verified
            target.append(_result(obs.seq, path, expected, value, rule, verdict if bad else 'consistent', note))

    page, fields = obs.page.name, obs.fields or {}
    prod = getattr(prev, 'produce', None) or {}
    rows = [e if isinstance(e, dict) else e.to_dict() for e in events or () if not provisional(e)]
    if page == 'ACTION_SELECT':
        _day(fields, prod, rows, judge)
    if page == 'HIF_EXAM':
        _exam(fields, getattr(prev, 'exam', None) or {}, prev.exam_session.brief_permil if prev else None, judge)
    if isinstance(fields.get('drinks'), list):
        held = sum(item is not None for item in fields['drinks'])
        cap = prod.get('drink_capacity') or DEFAULT_DRINK_SLOTS
        section = SECTION.get(page) or 'page_fields'
        judge(held > cap, f'{section}.drinks', {'max': cap}, held, 'drink_capacity')
    if page in ('SELECT_CARD', 'SKILL_CARD_CHANGE_1'):
        before = prev.page_fields if prev and prev.page.name == page else {}
        for key in ('rerolls_left', 'excludes_left'):
            old = before.get(key) if before.get(key) is not None else prod.get(key)
            if old is not None and fields.get(key) is not None:
                judge(fields[key] > old, f'page_fields.{key}', {'max': old}, fields[key], 'counters')
    if rows and page == 'DECK_LIST' and prod.get('deck') is not None and fields.get('deck') is not None:
        expected = len(prod['deck']) + deck_delta(rows)
        judge(len(fields['deck']) != expected, 'produce.deck', expected, len(fields['deck']), 'deck_delta', verdict='model_gap')
    return errors + verified


def filter_observation(obs, checks, prev=None):
    from agent.production.loop.events import gate

    return gate(obs, checks, prev)


def summarize(checks):
    return dict(Counter(f'{row.rule}:{row.verdict}' for row in checks))
