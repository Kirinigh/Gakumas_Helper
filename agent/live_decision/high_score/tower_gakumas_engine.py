"""One public-information search for the current, committed Hiro tower position."""

import os
import json
from functools import lru_cache
from collections import Counter

from agent.idol_road_search import worker
from agent.idol_road_search.stage import catalog
from agent.idol_road_search.engine import action_index, action_token

from .contracts import DeckKnowledge
from .gkms_master_forms import PLAN_CODES

_BUDGET_MS = 800
_WORLDS = 8
# Hiro's RPC floor includes starting the local worker and loading its master.
_TIMEOUT_SECONDS = 12
_ATTRIBUTES = ('vocal', 'dance', 'visual')
_ZONES = ('hand', 'deck', 'grave', 'lost', 'hold')


def _identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('偶像之路公开局面缺少实例或主表标识')
    return value


def _number(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'偶像之路公开局面数值无效 {field}')
    return value


@lru_cache(maxsize=None)
def _names(enum):
    from gakumas_exam.master import E

    return {value: name for name, value in E(enum).items()}


def _stage(rules, formation, stage):
    """Use the bound floor and the same weight rounding and star rules as PR #5."""
    from gakumas_exam.newgame import turn_counts

    from agent.production.search.tower import objective

    if not stage:
        raise ValueError('gakumas-engine 缺少当前楼层绑定')
    source = catalog()
    idol = formation.idol.idol_card_id
    tower, mechanic, _ = source.idol_key(idol)
    plan = PLAN_CODES[formation.idol.plan.value]
    # Hiro's bench runner uses 1..3, the shared Maa live rules use 2..4.
    # Bind the public string to the actual IdolCard row, never infer it from a number alone.
    if source.idols[idol]['planType'] != 'ProducePlanType_' + _names('ProducePlanType')[plan]:
        raise ValueError('gakumas-engine 编成流派与偶像卡不符')
    exam = stage['exam']
    gimmick = _identifier(exam['produce_exam_gimmick_effect_group_id'])
    config = source.master.battle_config(exam['produce_exam_battle_config_id'])
    if (stage['tower_id'] != tower or stage['mechanic'] != mechanic
            or stage['layer'] != formation.overview.layer or not stage['rivals']
            or not config or config['turn'] != formation.overview.turns
            or config['turn'] <= 3 or config['isStaticTurnParameterType']
            or rules.stage is None or rules.stage.identity != gimmick):
        raise ValueError('gakumas-engine 编成与楼层条件不符')
    weights = {i: config[key] for i, key in enumerate(_ATTRIBUTES, 1)}
    order, counts = turn_counts(config['turn'], weights)
    targets = objective(stage, rivals=[_number(high, 'rival') for _, high in stage['rivals']])
    return dict(gimmick=gimmick, order=order, counts=counts, objective=targets), config


def _observed_types(exam, turn):
    # Native turn_types includes placeholders for future turns. Only the host's
    # actual observations are evidence, also after resuming an exam.
    types = exam['types'][:turn]
    if len(types) != turn or not types or not types[-1]:
        raise ValueError('gakumas-engine 缺少当前回合的实际属性')
    result = []
    for attr in types:
        if attr is None or attr == '' or type(attr) is int and attr == 0:
            result.append('')
        elif type(attr) is int and 1 <= attr <= 3:
            result.append(_ATTRIBUTES[attr - 1])
        else:
            raise ValueError('gakumas-engine 回合属性无效')
    return result


def _growth_progress(master, se):
    # Hiro increments both stance counters (35/36) on a transition. GE
    # restores only the count for this enchant's trigger, separately from
    # charges spent. Ignore unrelated counters even if they are the only ones.
    key = _identifier(se['_id'])
    trigger = master.one('ProduceCardStatusEnchant', key)['produceExamTriggerId']
    rule = master.trigger(_identifier(trigger))
    if (se.get('_produceExamTriggerId', trigger) != trigger or not rule or len(rule['phaseTypes']) != 1):
        raise ValueError(f'gakumas-engine 卡牌成长触发器不唯一 {key}')
    phase, = rule['phaseTypes']
    active = [_number(n, 'phaseCount') for kind, n in se['phase_count'] if kind == phase]
    if len(active) > 1:
        raise ValueError(f'gakumas-engine 卡牌成长阶段计数不唯一 {key}')
    return dict(id=key, spendCount=_number(se['_spendCount'], 'spendCount'),
                phaseCount=active[0] if active else None)


def _card(rules, card):
    """Use Hiro's physical instance, including each customization at its final tier."""
    master = rules.master
    cid = _identifier(card['card_id'])
    base = _number(card['base_upgrade'], 'base_upgrade')
    temporary = _number(card['tmp_upgrade'], 'tmp_upgrade')
    support = [_identifier(key) for key in card['support_upgrades']]
    grade = base + temporary + len(support)
    row = master.card(cid, grade)
    branches = row['produceCardCustomizeIds']
    spec = rules.uiobs.card_spec(card, lambda *_: branches)
    custom = spec.get('c', ())
    total = sum(_number(n, 'customize', 1) for _, n in custom)
    if total > (row['maxCustomizeCount'] or 1):
        raise ValueError('gakumas-engine 卡牌定制总次数超出上限')
    if not card['custom_override'] and sum(card['customize_counts']) != total:
        raise ValueError('gakumas-engine 卡牌定制分支不完整')
    if len({key for key, _ in custom}) != len(custom):
        raise ValueError('gakumas-engine 卡牌定制分支重复')
    grows = []
    for branch, count in custom:
        entry = master.customize(branch, count)
        if branch not in branches or entry is None:
            raise ValueError(f'gakumas-engine 卡牌定制未绑定 {cid}')
        grows.extend(entry['produceCardGrowEffectIds'])
    dynamic = []
    for grow in card['grow_after']:
        # Hiro merges opposite effects in place. The original row identifies
        # the source, while the observed type and value carry the resulting sign.
        key = master.grow_effect(_identifier(grow['id']))['id']
        dynamic.append(dict(id=key, effectType=_names('ProduceCardGrowEffectType')[grow['effectType']],
                            value=grow['value']))
    data = dict(id=cid, guid=_identifier(card['guid']), upgradeCount=grade, baseUpgradeCount=base,
                effectUpgradeLevels=temporary, supportUpgradeIds=support,
                isMoveEffectUsedInTurn=card['move_used_in_turn'],
                customizeCount=total, customizeGrowEffectIds=grows,
                dynamicGrowEffectIds=[g['id'] for g in dynamic], dynamicGrowEffects=dynamic)
    if se := card['se']:
        data['growthProgress'] = _growth_progress(master, se)
    return data


def _played_guids(state):
    # Hiro appends the physical instance in after_play. Counts reset per turn,
    # but this log keeps earlier plays, including replays of the same card.
    log, cards = state['play_log'], state['cards']
    if (not isinstance(log, list) or len(log) != _number(state['exam_card_play_count'], 'exam_card_play_count')
            or _number(state['turn_card_play_count'], 'turn_card_play_count') > len(log)):
        raise ValueError('gakumas-engine 已出牌历史与出牌次数不符')
    return [_identifier(cards[_number(i, 'play_log')]['guid']) for i in log]


def _piles(rules, state, legal):
    # A card may also appear in play_log, never twice in the active zones.
    seen = set()
    result = {}
    cards, zones = state['cards'], state['zones']
    for name in _ZONES:
        rows = result[name] = []
        for i, index in enumerate(zones[name]):
            card = cards[_number(index, name)]
            if card['guid'] in seen:
                raise ValueError('gakumas-engine 重复的牌区实例')
            seen.add(card['guid'])
            row = _card(rules, card)
            if name == 'hand':
                row['playable'] = i in legal
            rows.append(row)
    result['deck'].sort(key=lambda row: row['guid'])
    return result


def _timer(master, trig, payload):
    # Hiro synthesizes an anonymous trigger. GE otherwise guesses the earliest
    # matching timer when several durations share a payload.
    from gakumas_exam.master import E

    phase, = trig['trigger']['phaseTypes']
    delay, = trig['trigger']['phaseValues']
    timer = {'ExamTurnTimer': 'ExamEffectTimer', 'ExamEndTurnTimer': 'ExamEffectTimerEndTurn'}[
        _names('ProduceExamPhaseType')[phase]]
    matches = []
    for effect in master.table('ProduceExamEffect'):
        if effect['effectType'] != E('ProduceExamEffectType')[timer] or effect['effectValue1'] != delay:
            continue
        chain = effect['chainProduceExamEffectIds'] or [effect['chainProduceExamEffectId']]
        if chain == payload:
            matches.append(effect['id'])
    direct = set(trig['from_effect_ids']).intersection(matches)
    if len(direct or matches) != 1:
        raise ValueError('gakumas-engine 定时效果来源无法唯一绑定')
    return list(direct or matches)


def _trigger(master, trig):
    keys = [_identifier(effect['id']) for effect in trig['effects']]
    trigger = trig['trigger']['id']
    sources = [_identifier(key) for key in trig['from_effect_ids']] if trigger else _timer(master, trig, keys)
    phases = {'ProduceExamPhaseType_' + _names('ProduceExamPhaseType')[k]: n for k, n in trig['phase_count']}
    left, limit = trig['limit_count'], trig['limit_in_turn']
    return dict(triggerId=trigger, effects=[{'id': key} for key in keys], fromExamEffectIds=sources,
                fromItem=bool(trig['source'].get('item')), isEncoreEnchant=trig['encore'],
                isCountLimited=left >= 0, uses=left, isCountInTurnLimited=limit >= 0,
                limitCountInTurn=limit, limitCountInTurnRemain=trig['limit_in_turn_remain'],
                initialPhaseCounts=phases, turnCount=trig['turn_count'])


# These classes exist in Hiro but have no corresponding status hydration in
# engine-core 0.6.0. Do not silently drop an active rule.
_UNSUPPORTED = {
    'GetCardUpgrade', 'GrowEffectLessonAddAdditive', 'HandHold', 'LessonChangeSpecifyLessThan',
    'LessonChangeSpecifyMoreThan', 'ParameterBuffTurnEndReduceLock', 'PlayCardLimitPlayableValueAdd',
    'ReviewTurnEndReduceLock', 'SearchPlayCardBuffConsumptionChange', 'StaminaRecoverAdd',
}


def _statuses(rules, status):
    from gakumas_exam.status import TYPE_OF

    values, effects = {}, []
    power = 0
    for entry in status['effects']:
        cls, extra = entry['cls'], entry['extra']
        value = entry['value']
        turns = rules.uiobs._turns(entry)
        if cls == 'SearchPlayCardLimitStatusEffect':
            # All three GE limit variants use the actual searchId for targeting.
            categories = rules.master.search(_identifier(extra['_searchId']))['cardCategories']
            kind = 'SearchPlayCardLimitLesson' if categories == [1] else 'SearchPlayCardLimitSkill'
        elif cls == 'MetamorphoseStatusEffect':
            kind = 'Metamorphose'
        else:
            kind = _names('ExamStatusEffectType')[TYPE_OF[cls]]
        if kind in _UNSUPPORTED:
            raise ValueError(f'gakumas-engine 暂不能还原状态 {kind}')
        if kind in ('Review', 'ParameterBuff', 'Metamorphose'):
            # Preserve the raw stack counters and the -1 post-transformation marker.
            turns = entry['turn']
        if kind in ('Review', 'LessonBuff', 'Aggressive', 'Enthusiastic'):
            name = kind[0].lower() + kind[1:]
            values[name] = values.get(name, 0) + (turns if kind == 'Review' else value)
        elif kind == 'FullPowerPoint':
            power += value
        row = dict(className=cls, type=kind, value=value, turn=turns,
                   isTurnLimited=entry['limited'], isPassingTurnStart=entry['passing'])
        if entry['trig']:
            row.update(_trigger(rules.master, entry['trig']))
        elif kind == 'TriggerEffect':
            raise ValueError('gakumas-engine 触发状态缺少绑定')
        elif kind == 'AntiDebuff':
            row['uses'] = value
        elif kind in ('PlayCountBuff', 'SearchPlayCardCostChange'):
            # Hiro uses an explicit empty ID for all cards. An unknown ID
            # must not turn into the same global rule in the other engine.
            search = extra['_searchId']
            if search != '':
                rules.master.search(_identifier(search))
            row.update(searchId=search, uses=extra['_count'])
        elif kind.startswith('SearchPlayCardLimit'):
            row['searchId'] = extra['_searchId']
        effects.append(row)
    return dict(stanceType=_names('ExamIdolStatusType')[status['idol_type']], stanceStep=status['idol_step'],
                fullPowerPoint=power, statusValues=values, statusEffects=effects, statusEffectsCaptured=True)


def _legal(native, observation):
    actions = [tuple(row) for row in observation['legal']]
    codes = [action_index(row) for row in actions]
    if not codes or len(codes) != len(set(codes)) or not set(actions) <= set(map(tuple, native.legal_actions())):
        raise ValueError('gakumas-engine 当前可用动作不明确')
    return codes


def _snapshot(rules, state, observation, legal, stage, config, idol, plan):
    from ..idol_road_native import native_v2

    exam, num = observation['exam'], observation['num']
    played = _played_guids(state)
    # The session exports twice. Project the committed copy through the same
    # Hiro encoder, including sorted unseen piles. Never compare its future turns.
    view = native_v2(rules.uiobs, state, exam, observation['legal'],
                     customize_ids=lambda cid, up: rules.master.card(cid, up)['produceCardCustomizeIds'])
    if any(view[k] != observation[k] for k in ('v', 'num', 'drinks', 'stance', 'status', 'ench',
                                                'timers', 'pcount', 'costs', 'played', *_ZONES)):
        raise ValueError('gakumas-engine 观测与待搜索的牌区或效果不符')
    turn = _number(state['current_turn'], 'current_turn', 1)
    targets = _observed_types(exam, turn)
    permils = dict(state['bonus_permil'])
    limit = state['limit_turn'] + state['extra_turn']
    if (exam['produce'] != 'tower' or exam['idol'] != idol or state['plan_type'] != plan
            or state['ended'] or state['pending_start'] or state['playing'] is not None
            or exam['turn'] != turn or state['limit_turn'] != config['turn'] or exam['limit'] != limit
            or turn > limit or state['turn_types'][turn - 1] != _ATTRIBUTES.index(targets[-1]) + 1
            or exam['permil'] != [permils[i] for i in (1, 2, 3)]):
        raise ValueError('gakumas-engine 现场与当前规则局面不一致')
    if Counter(key for key, _ in state['items']) != Counter(wire for _, wire in rules.items):
        raise ValueError('gakumas-engine 当前道具身份不完整')
    items = [dict(id=key, fireCount=count, fireLimit=rules.master.item(key)['fireLimit'])
             for key, count in state['items']]
    drinks = [dict(id=_identifier(key), canUse=(-2 - slot in legal))
              for slot, key in enumerate(state['drinks'])]
    supports = [dict(supportCardId=key, permil=rate,
                     filterParameterType=_ATTRIBUTES[_number(attr, 'support_attribute', 1) - 1] if attr else None)
                for key, attr, rate in state['supports']]
    counts = state['counters']
    # Whitelist only fields the committed rules and visible exam establish.
    # In particular Hiro's RNG, hidden deck order, projected turns and simulated
    # random per-card Panic costs are not observations.
    return dict(
        settingId=_identifier(state['setting_id']), produceId='tower', idolCardId=idol,
        planType=catalog().idols[idol]['planType'], currentTurn=turn, limitTurn=limit,
        turnTargets=targets, turnCardPlayCount=num['plays'], playedGuids=played,
        playableValueAddCount=max(0, num['playable'] - 1),
        isTurnCardPlayEnd=num['playable'] == 0, score=num['score'], block=num['block'],
        stamina=num['stamina'], maxStamina=num['max_stamina'], totalConsumeStamina=counts['totalConsumeStamina'],
        fullPowerPointSum=counts['fullPowerPointGetSumCount'], stanceChangeCount=counts['stanceChangeCount'],
        stanceConcentrationCount=counts['stanceConcentrationChangeCount'],
        stancePreservationCount=counts['stancePreservationChangeCount'],
        stanceFullPowerCount=counts['stanceFullPowerChangeCount'], gimmickIds=[stage['gimmick']],
        drinks=drinks, items=items, supportCards=supports, turnUsedSupportCards=state['turn_used_supports'],
        **{attr + 'ConfigParameter': config[attr] for attr in _ATTRIBUTES},
        **{attr + 'BonusPermil': _number(permils[i], attr, 1) for i, attr in enumerate(_ATTRIBUTES, 1)},
        **_piles(rules, state, legal), **_statuses(rules, state['status']))


def _decide(payload, preload=None):
    options = {'preload': preload} if preload is not None and preload.started else {}
    replies = list(worker.events(payload, timeout=_TIMEOUT_SECONDS, **options))
    if len(replies) != 1 or not isinstance(replies[0], dict):
        raise ValueError('gakumas-engine 公开局面应答数量或格式不符')
    reply = replies[0]
    if (set(reply) != {'action', 'worlds', 'rollouts'} or type(reply['worlds']) is not int
            or reply['worlds'] != _WORLDS or type(reply['rollouts']) is not int or reply['rollouts'] <= 0
            or type(reply['action']) is not int or reply['action'] not in payload['legal']):
        raise ValueError('gakumas-engine 公开局面搜索无有效合法动作')
    return action_token(reply['action'])


def open_search(rules, formation, initial, stage):
    """Open a tower-only blind policy. The host alone advances the original exam."""
    if initial.deck.knowledge is not DeckKnowledge.KNOWN_COMPOSITION:
        raise ValueError('gakumas-engine 缺少完整的塔牌组身份')
    try:
        settings, config = _stage(rules, formation, stage)
        idol = formation.idol.idol_card_id
        plan = PLAN_CODES[formation.idol.plan.value]
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f'gakumas-engine 楼层绑定不完整 {error}') from error

    preload = worker.PublicPreload() if os.environ.get('GKH_TOWER_PRELOAD') == '1' else None

    def search(native, observation):
        try:
            legal = _legal(native, observation)
            snapshot = _snapshot(rules, json.loads(native.export_json()), observation, legal,
                                 settings, config, idol, plan)
        except (KeyError, TypeError, IndexError, AttributeError) as error:
            raise ValueError(f'gakumas-engine 公开局面缺失或不支持 {error}') from error
        return _decide(dict(command='public', snapshot=snapshot, stage=settings, legal=legal,
                            budget_ms=_BUDGET_MS, worlds=_WORLDS), preload)

    search.preload = preload
    return search
