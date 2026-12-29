"""用事件发生前的局面推算下一次可核对的字段，不向当前局面写入消耗和奖励。

事件、收益边界与日程示例依据 matto49/hiro-gakumas-hero df0d2ae9 state/events.py
(AGPL-3.0-or-later)。社区数值与支援卡效果由固定的 gakumas_produce 规则库计算。
"""
from __future__ import annotations

from functools import partial

from agent.production.brain import hif_rules
from agent.production.paths import prepare_rules
from agent.production.contracts import EVENT_KINDS, Event, Expect, Prediction

from .context import _scale, catalog, schedule
from .produce import ATTRS, SELECTION, ProduceState, card_position

IDOL_START_CHANGE = {
    'i_card-shro-3-007': (('p_card-00-act-0_001', 'p_card-02-men-0_039'), 'p_card-02-men-1_031', 1),
}
UNIQUE_CARD_PLUS_RANK = 3
SUPPORT_SLACK = {'lesson_sp': 60, 'lesson': 40, 'class': 25, 'outing': 25, 'gift': 25,
                 'shop': 25, 'card': 15, 'drink': 15, 'rest': 15, 'exam': 25}
SUPPORT_HP_SLACK = {'lesson': 8}
_TRIGGER_PHASE = {'LessonEnd': 'EndLesson', 'StepEventEnd': 'EndStepEventSchool'}


def _get(record, key, default=None):
    return record.get(key, default) if isinstance(record, dict) else getattr(record, key, default)


def make_event(kind, args=None, *, seq=0, origin='action', basis=None):
    if kind not in EVENT_KINDS:
        raise ValueError(kind)
    return Event(seq, kind, origin, dict(args or {}), 'observe_only' if basis in (None, 'observe', 'action') else basis)


def expect(value=None, *, min=None, max=None, exact=None, tolerance=None, note=None):
    if exact is None:
        exact = value is not None and min is None and max is None
    return Expect(value=value, min=min, max=max, exact=exact, tolerance=tolerance, note=note)


def check_value(exp, observed):
    if observed is None:
        return False
    if isinstance(exp, dict):
        exp = Expect(**{key: value for key, value in exp.items() if key in Expect.__dataclass_fields__})
    return exp.admits(observed)


def _bounds(low, high):
    return expect(low) if low == high else expect(min=low, max=high)


def _forecast(seq, fields, due='any', expires=3):
    known = {key: value for key, value in fields.items() if value is not None}
    return [Prediction(seq=seq, event_seq=seq, fields=known, due=due, expires_after=expires)] if known else []


def item_id(args):
    ids = [key for key in args.get('pitem_ids') or () if key]
    return args.get('item_id') or args.get('pitem_id') or (ids[0] if len(ids) == 1 else None)


def _form(card_id, level):
    return f'{card_id}+{level or 0}'


def deck_keys(deck):
    return sorted(_form(_get(row, 'card_id'), _get(row, 'upgrade')) for row in deck or ())


def initial_deck(idol_card_id, produce_id=SELECTION, *, limit_rank=6, memories=None):
    data = catalog()
    idol = data.one('IdolCard', idol_card_id.replace('i_card-skin-', 'i_card-'))
    decks = (r['examInitialDeckId'] for r in data.rows('ProduceInitialDeck')
             if (r['produceId'], r['examEffectType']) == (produce_id, idol['examEffectType']))
    spec = data.by_id('ExamInitialDeck', next(decks, idol.get('examInitialDeckId')))[0]
    levels = spec.get('produceCardUpgradeCounts') or []
    deck = [dict(card_id=cid, upgrade=levels[i] if i < len(levels) else 0, customized=False)
            for i, cid in enumerate(spec['produceCardIds'])]
    if card := idol.get('produceCardId'):
        deck.append(dict(card_id=card, upgrade=int(limit_rank >= UNIQUE_CARD_PLUS_RANK), customized=False))
    if change := IDOL_START_CHANGE.get(idol['id']):
        sources, card, level = change
        for row in deck:
            if row['card_id'] in sources:
                row.update(card_id=card, upgrade=level)
                break
    for memory in memories or ():
        deck.append(dict(card_id=memory['card_id'], upgrade=memory.get('upgrade') or 0,
                         customized=bool(memory.get('customizations'))))
    return deck


def _start(prod, args, seq):
    idol = args.get('idol_card_id') or prod.get('idol_card_id')
    if not idol:
        return []
    cards = initial_deck(idol, args.get('produce_id') or prod.get('mode') or SELECTION,
                         limit_rank=args.get('limit_rank', 6), memories=args.get('memories'))
    return _forecast(seq, {'produce.step': expect(1), 'produce.drinks': expect([]),
                           'produce.deck': expect(deck_keys(cards)), 'produce.deck_size': expect(len(cards))}, expires=None)


def support_bonus(prod, phase, context=None):
    supports = prod.get('supports')
    if not supports or any(_get(s, field) is None for s in supports for field in ('level', 'limit_rank')):
        return None
    prepare_rules()
    from gakumas_produce import supports as effects

    from .modes import master

    # 旧预测接口沿用事件名。主表 ProduceTrigger.phaseType 使用动作在前的名称。
    trigger_phase = 'ProducePhaseType_' + _TRIGGER_PHASE.get(phase, phase)
    bonus = dict.fromkeys(ATTRS, 0)
    # compile_card 需要主表的 commit，使用与考试一致的规则库目录。
    data = master()
    plan = data.one('IdolCard', prod['idol_card_id'])['planType']
    for row in supports:
        card = _get(row, 'card_id') or _get(row, 'support_card_id')
        try:
            skills = effects.compile_card(data, card, _get(row, 'level'), _get(row, 'limit_rank'), plan)['skills']
            for skill in skills:
                trigger = skill['trigger']
                effect = skill['effect']
                attr = effects.SCALARS.get(effect['produceEffectType'])
                if (attr and trigger['phaseType'] == trigger_phase
                        and effects.trigger_matches(trigger, context or {}, data)):
                    bonus[attr] += effect['effectValueMin']
        except (LookupError, ValueError, TypeError):
            return None
    return bonus


def _params(prod, gains, category, support=None):
    values = prod.get('params') or {}
    cap = prod.get('param_cap') or 3000
    slack = SUPPORT_SLACK[category] if support is None else 0
    result = {}
    for attr in ATTRS:
        if values.get(attr) is None:
            continue
        base = values[attr] + (support or {}).get(attr, 0)
        possible = [base + option.get(attr, 0) for option in gains]
        result[f'produce.params.{attr}'] = _bounds(min(cap, min(possible)), min(cap, max(possible) + slack))
    return result


def _star(prod, gain):
    before = prod.get('star')
    if before is None:
        return None
    if rate := prod.get('star_permil'):
        return expect(before + _scale(gain, rate))
    return expect(min=before + gain, max=before + 2 * gain)


def _next_day(prod, fields, seq):
    if prod.get('step') is not None:
        fields['produce.step'] = expect(prod['step'] + 1)
    return _forecast(seq, fields, 'ACTION_SELECT')


def _lesson(prod, args, seq):
    main, special, sub = (args.get(key) for key in ('attr', 'sp', 'sub'))
    if main not in ATTRS or special is None or not prod.get('step') or not prod.get('mode'):
        return []
    try:
        day = schedule(prod['mode']).stage(prod['step'])
    except (IndexError, KeyError, RuntimeError):
        return []
    db = catalog()
    options = [db.one('ProduceStepOpenLesson', key) for key in day.get('open_lesson_ids', ()) if ('-sp-' in key) == bool(special)]
    rates, gains, lesson = prod.get('growth_permil') or {}, [], None
    for attribute, suffix in zip(ATTRS, ('Vocal', 'Dance', 'Visual')):
        if attribute == main or sub and attribute != sub:
            continue
        row = next((item for item in options if item['subParameterType'].endswith(suffix)), None)
        if row:
            lesson = lesson or row
            gains.append({main: _scale(row['mainParameter'], rates.get(main, 1000)),
                          attribute: _scale(row['subParameter'], rates.get(attribute, 1000))})
    if not lesson:
        return []
    support = support_bonus(prod, 'LessonEnd', dict(attribute=main, sp=bool(special)))
    fields = _params(prod, gains, 'lesson_sp' if special else 'lesson', support)
    if prod.get('stamina') is not None:
        remaining = max(0, prod['stamina'] - lesson['stamina'])
        extra = SUPPORT_HP_SLACK['lesson'] if support is None else 0
        fields['produce.stamina'] = _bounds(remaining, min(prod.get('max_stamina') or 99, remaining + extra))
    fields['produce.star'] = _star(prod, lesson['star'])
    if prod.get('produce_point') is not None:
        fields['produce.produce_point'] = expect(prod['produce_point'] + day['base_p_points'])
    return _next_day(prod, fields, seq)


def _activity(kind, prod, args, seq):
    hp, maximum, points = (prod.get(key) for key in ('stamina', 'max_stamina', 'produce_point'))
    if kind == 'DAY_ADVANCE':
        return _next_day(prod, {}, seq)
    if kind == 'REST':
        if hp is None or not maximum:
            return []
        return _next_day(prod, {'produce.stamina': expect(min(maximum, hp + maximum // 2))}, seq)
    if kind == 'ALLOWANCE':
        if points is None or args.get('produce_point') is None:
            return []
        return _forecast(seq, {'produce.produce_point': expect(points + int(args['produce_point']))}, 'ACTION_SELECT')
    if kind == 'STUDY':
        date = prod.get('mode'), prod.get('step')
        attr, choice = args.get('attr'), args.get('choice')
        if attr not in ATTRS or date not in hif_rules.CLASS_PARAMETER:
            return []
        fields = _params(prod, [{attr: hif_rules.CLASS_PARAMETER[date]}], 'class', support_bonus(prod, 'StepEventEnd'))
        if choice in ('A', 'B', 'trouble') and hp is not None:
            fields['produce.stamina'] = expect(max(0, hp - (0 if choice == 'trouble' else 5)))
        if prod.get('deck'):
            fields['produce.deck_size'] = expect(len(prod['deck']) + (date in hif_rules.CLASS_GAIN_DAYS) + (choice == 'trouble'))
    elif kind == 'OUTING':
        fields = _params(prod, [{}], 'outing')
        if hp is not None and maximum:
            fields['produce.stamina'] = expect(min(maximum, hp + _scale(maximum, hif_rules.OUTING_RECOVER_PERMIL)))
        if points is not None and args.get('tier') is not None:
            fields['produce.produce_point'] = expect(points - (50 if args['tier'] == 'paid' else 0))
    else:
        fields = _params(prod, [{}], 'gift')
        if points is not None:
            fields['produce.produce_point'] = expect(points + hif_rules.PRESENT_POINTS)
    return _next_day(prod, fields, seq)


def _deck(prod, *, remove=None, add=None):
    if not prod.get('deck'):
        return {}
    forms = deck_keys(prod['deck'])
    if remove:
        if remove not in forms:
            return {'produce.deck_size': expect(len(forms) - 1 + int(add is not None))}
        forms.remove(remove)
    if add:
        forms.append(add)
    return {'produce.deck': expect(sorted(forms)), 'produce.deck_size': expect(len(forms))}


def _wappen(prod, gain=None):
    if prod.get('star') is None:
        return {}
    times = prod.get('wappen_left')
    result = {}
    if times is not None:
        result['produce.wappen_left'] = expect(max(0, times - 1))
        result['produce.star'] = _star(prod, 10 if times > 0 else 0)
    if gain is not None:
        result['produce.star'] = expect(prod['star'] + int(gain))
    return result


def _inventory(kind, prod, args, seq):
    if kind == 'WAPPEN_TRIGGER':
        return _forecast(seq, _wappen(prod, args.get('gain', args.get('star_gain'))))
    if kind in ('PITEM_CUSTOMIZE', 'PITEM_ACQUIRE'):
        item = item_id(args)
        if not item:
            return []
        items = list(prod.get('items') or ())
        if args.get('replaces') in items:
            items.remove(args['replaces'])
        if item not in items:
            items.append(item)
        return _forecast(seq, {'produce.items': expect(sorted(items))})
    if kind == 'CARD_ACQUIRE':
        if not args.get('card_id'):
            return []
        fields = _deck(prod, add=_form(args['card_id'], args.get('upgrade')))
        if not args.get('change'):
            fields.update(_wappen(prod))
        return _forecast(seq, fields)
    hand = list(prod.get('drinks') or ())
    drink = args.get('drink_id')
    if kind == 'DRINK_ACQUIRE':
        if not drink:
            return []
        if len(hand) < (prod.get('drink_capacity') or 4):
            hand.append(drink)
    elif kind == 'DRINK_USE':
        index = args.get('slot')
        if index is None and drink in hand:
            index = hand.index(drink)
        if type(index) is not int or not 0 <= index < len(hand):
            return []
        hand.pop(index)
    else:
        discard = args.get('discard')
        if discard is None and args.get('index') is not None:
            discard = [args['index']]
        if discard:
            if not 0 <= discard[0] < len(hand):
                return []
            hand.pop(discard[0])
            if args.get('receive_drink_id'):
                hand.append(args['receive_drink_id'])
    return _forecast(seq, {'produce.drinks': expect(sorted(hand))})


def _counter(kind, prod, args, seq):
    exclude = kind == 'CARD_EXCLUDE'
    key = 'excludes_left' if exclude else 'rerolls_left'
    fields = {}
    if prod.get(key) is not None:
        fields[f'produce.{key}'] = expect(max(0, prod[key] - 1))
    if exclude and args.get('card_id'):
        fields['produce.excluded'] = expect(sorted(set(prod.get('excluded') or ()) | {args['card_id']}))
    elif not exclude and args.get('candidates'):
        fields['page_fields.candidates'] = expect(note='重抽后候选应变化')
    return _forecast(seq, fields, 'SELECT_CARD')


def _edit(kind, prod, args, seq):
    card, level = args.get('card_id'), args.get('upgrade') or 0
    price, balance = args.get('price'), prod.get('produce_point')
    fields = {}
    if kind == 'CARD_CHANGE':
        if card_position(prod.get('deck'), args, exchange=True) is None:
            return []
        level = args['remove_upgrade']
        fields = _deck(prod, remove=_form(args['remove_card_id'], level), add=_form(card, level))
    elif kind == 'CARD_CUSTOMIZE':
        if price and balance is not None:
            fields['produce.produce_point'] = expect(balance - int(price))
        index = args.get('deck_index')
        if type(index) is int and 0 <= index < len(prod.get('deck') or ()):
            fields[f'produce.deck.{index}.customized'] = expect(True)
    elif kind == 'CARD_AUTO_PROCESS':
        prepare_rules()
        from gakumas_produce import community_rules as rules

        quota = rules.SELECTION_BASIC_REMOVALS.get(args.get('exam'))
        if quota and prod.get('deck'):
            data = catalog()
            available = sum('基本' in data.card(_get(c, 'card_id'), 0)['name'] for c in prod['deck'])
            fields['produce.deck_size'] = expect(len(prod['deck']) - min(quota, available))
        return _forecast(seq, fields, 'DECK_LIST', None)
    else:
        upgrade = kind == 'CARD_UPGRADE'
        if card:
            fields = _deck(prod, remove=_form(card, level), add=_form(card, level + 1) if upgrade else None)
        source = args.get('source', 'consult')
        if balance is not None and (source == 'consult' or source == 'interval' and upgrade):
            counter = 'upgrades_done' if upgrade else 'deletes_done'
            count = prod.get(counter) or 0
            if price is None:
                if source == 'consult':
                    price = hif_rules.service_price(count)
                else:
                    prepare_rules()
                    from gakumas_produce.community_rules import interval_upgrade_price

                    price = interval_upgrade_price(count)
            fields['produce.produce_point'] = expect(balance - int(price))
            if source == 'consult':
                fields[f'produce.{counter}'] = expect(count + 1)
    return _forecast(seq, fields)


def _purchase(kind, prod, args, seq):
    interval = kind == 'ROUND_INTERVAL_BUY'
    service = args.get('service' if interval else 'kind')
    balance, price = prod.get('produce_point'), args.get('price')
    fields = {}
    if service == 'recover' and interval and prod.get('stamina') is not None and prod.get('max_stamina'):
        hp = min(prod['max_stamina'], prod['stamina'] + (args.get('hp_gain') or 2))
        fields['produce.stamina'] = expect(hp)
        if price is None:
            price = hif_rules.interval_recover_price(hp - prod['stamina'])
    if balance is not None and price is not None:
        fields['produce.produce_point'] = expect(balance - int(price))
    if service in ('card', 'drink'):
        for detail in _inventory('CARD_ACQUIRE' if service == 'card' else 'DRINK_ACQUIRE', prod, args, seq):
            fields.update(detail.fields)
    return _forecast(seq, fields, 'HIF_ROUND_INTERVAL' if interval else 'any')


def _exam_start(prod, args, seq):
    label = args.get('exam_label')
    fields = {'exam.score': expect(0)}
    hp, cap = prod.get('stamina'), prod.get('max_stamina')
    if hp is not None and cap:
        fields['exam.hp'] = expect(hp if label == 'r2' else min(cap, hp + cap // 2))
    if turns := args.get('turns') or {'r1': 9, 'r2': 12}.get(label):
        fields['exam.remaining_turns'] = expect(turns)
    return _forecast(seq, fields, 'HIF_EXAM', 2)


def _exam_result(prod, args, seq):
    exam, score = args.get('exam'), args.get('score')
    if score is None or exam not in (1, 2, 3, 'r1', 'r2'):
        return []
    prepare_rules()
    from gakumas_produce import community_rules as rules

    fields = {}
    star, rate = prod.get('star'), prod.get('star_permil') or 1000
    if exam in ('r1', 'r2'):
        if star is not None:
            base = rules.finals_star_base(int(exam[1]), score)
            fields['produce.star'] = expect(min=star + rules.star_gain(max(0, base - 3), rate),
                                            max=star + rules.star_gain(base + 3, rate))
        if exam == 'r1' and prod.get('produce_point') is not None:
            points = rules.r1_points(score)
            fields['produce.produce_point'] = expect(min=prod['produce_point'] + max(0, points - 5),
                                                     max=prod['produce_point'] + points + 5)
    else:
        if star is not None:
            fields['produce.star'] = expect(star + rules.star_gain(rules.selection_star_base(exam, score), rate))
        growth = prod.get('growth_permil') or {}
        if args.get('turn_scores'):
            split = rules.selection_param_split(exam, args['turn_scores'])
            gains = [{attr: _scale(value, growth.get(attr, 1000)) for attr, value in split.items()}]
        else:
            # 缺少回合分配时只知道总额。每一项可能从零到全部，不能平分冒充读数。
            total = rules.selection_param_base(exam, score)
            gains = [{}, {attr: _scale(total, growth.get(attr, 1000)) for attr in ATTRS}]
        fields.update(_params(prod, gains, 'exam'))
    return _forecast(seq, fields, 'ACTION_SELECT', None)


def _observed_only(prod, args, seq):
    return []


PREDICTORS = {
    'PRODUCE_START': _start, 'LESSON': _lesson, 'EXAM_START': _exam_start, 'EXAM_RESULT': _exam_result,
    'UNMODELED_CHANGE': _observed_only, 'PITEM_TRIGGER': _observed_only, 'DECK_REVIEW': _observed_only,
}
for _family, _names in (
    (_activity, 'DAY_ADVANCE STUDY OUTING GIFT ALLOWANCE REST'),
    (_inventory, 'CARD_ACQUIRE PITEM_ACQUIRE PITEM_CUSTOMIZE DRINK_ACQUIRE DRINK_USE DRINK_DISCARD WAPPEN_TRIGGER'),
    (_edit, 'CARD_DELETE CARD_CHANGE CARD_UPGRADE CARD_AUTO_PROCESS CARD_CUSTOMIZE'),
    (_counter, 'CARD_REROLL CARD_EXCLUDE'),
    (_purchase, 'SHOP_BUY ROUND_INTERVAL_BUY'),
):
    PREDICTORS.update({name: partial(_family, name) for name in _names.split()})


def predict(state, event):
    kind = _get(event, 'kind')
    predictor = PREDICTORS.get(kind)
    if not predictor:
        return []
    prod = state if isinstance(state, ProduceState) else _get(state, 'produce') or {}
    args = _get(event, 'args') or {}
    if _get(event, 'origin') == 'observed' and not args.get('source'):
        if kind == 'CARD_UPGRADE':
            args = dict(args, upgrade=max(0, int(args.get('upgrade') or 1) - 1), source='result')
        elif kind == 'CARD_DELETE' and args.get('price') is None:
            args = dict(args, source='result')
    return predictor(prod.to_dict() if isinstance(prod, ProduceState) else prod, args, _get(event, 'seq') or 0)
