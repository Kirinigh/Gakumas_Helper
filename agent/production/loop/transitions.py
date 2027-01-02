"""培育判页与执行后检查共用的转移关系。对照 Hiro df0d2ae9 loop/transitions.py (AGPL-3.0-or-later)。"""

TRANSIENT = {'unknown', 'LOADING', 'TRANSITION'}
WEAK = {'IDLE'}
EXAM_PAGES = {'HIF_EXAM', 'HIF_EXAM_RESULT', 'EXAM_CARD_MOVE'}
HUB = {'IDLE', 'commu', 'MENU', 'DIALOG', 'PRODUCE_LOG', 'DELETE_RESULT', 'CUSTOMIZE_RESULT', 'INITIAL_CHOICE', 'EVENT_CHOICE'}
SELECTS = {'SELECT_CARD', 'SELECT_DRINK', 'SELECT_PITEM'}
CARD_OPS = {'SKILL_CARD_ENHANCE', 'SKILL_CARD_REMOVAL', 'SKILL_CARD_CHANGE_1', 'SKILL_CARD_CHANGE_2'}
DRINK_FULL = {'PDRINK_MAX', 'PDRINK_MAX_CONFIRM'}


def _graph():
    # 同类页面共用后继。所持一览、移动选牌和获得演出可以返回进入时的页。
    rewards = SELECTS | DRINK_FULL
    choices = rewards | CARD_OPS
    edges = {
        'home': SELECTS | {'PRODUCE_START_CONFIRM', 'INITIAL_DRINK_OR_CARD_SELECT', 'ACTION_SELECT', 'HIF_EXAM',
                           'HIF_EXAM_RESULT', 'HIF_ROUND_INTERVAL', 'CONSULT', 'STUDY', 'OUTING', 'PRODUCE_END', 'HIF_FINALS_START'},
        'PRODUCE_START_CONFIRM': SELECTS | {'home', 'INITIAL_DRINK_OR_CARD_SELECT', 'ACTION_SELECT'},
        'INITIAL_DRINK_OR_CARD_SELECT': SELECTS | {'ACTION_SELECT'},
        'ACTION_SELECT': choices | {'CONSULT', 'STUDY', 'OUTING', 'PRACTICE', 'ALLOWANCE', 'OUTING_STAMINA_MAX', 'HIF_EXAM',
                                    'HIF_EXAM_BRIEFING', 'HIF_FINALS_RANKING', 'SPECIAL_GUIDANCE', 'GIFT'},
        'ALLOWANCE': SELECTS | {'ACTION_SELECT'},
        'CONSULT': CARD_OPS | DRINK_FULL | {'ACTION_SELECT', 'UPGRADE_RESULT', 'STAR_GAIN'},
        'STUDY': SELECTS | CARD_OPS | {'ACTION_SELECT', 'OUTING_STAMINA_MAX', 'UPGRADE_RESULT', 'STAR_GAIN'},
        'OUTING': choices | {'ACTION_SELECT', 'OUTING_STAMINA_MAX', 'UPGRADE_RESULT', 'STAR_GAIN'},
        'OUTING_STAMINA_MAX': SELECTS | {'ACTION_SELECT', 'STUDY', 'OUTING'},
        'PRACTICE': rewards | {'ACTION_SELECT', 'STAR_GAIN'},
        'GIFT': rewards | {'ACTION_SELECT', 'ACQUIRE'},
        'STAR_GAIN': SELECTS | {'ACTION_SELECT', 'ACQUIRE', 'STUDY', 'OUTING', 'CONSULT', 'PDRINK_MAX'},
        'SPECIAL_GUIDANCE': {'ACTION_SELECT', 'UPGRADE_RESULT'},
        'UPGRADE_RESULT': {'CONSULT', 'SKILL_CARD_ENHANCE', 'STUDY', 'OUTING', 'ACTION_SELECT', 'SPECIAL_GUIDANCE', 'HIF_ROUND_INTERVAL'},
        'PITEM_CUSTOMIZE': {'PITEM_CUSTOMIZE_DONE', 'ACTION_SELECT', 'HIF_ROUND_INTERVAL'},
        'PITEM_CUSTOMIZE_DONE': {'ACTION_SELECT', 'HIF_ROUND_INTERVAL'},
        'EXAM': rewards | {'ACTION_SELECT', 'PRODUCE_END', 'HIF_ROUND_INTERVAL'},
        'HIF_EXAM_BRIEFING': {'HIF_EXAM', 'HIF_FINALS_RANKING'},
        'HIF_EXAM': {'HIF_EXAM_RESULT', 'HIF_FINALS_RANKING', 'TOWER_EXAM_RESULT'},
        # 塔结算可直接重进考试。培育结算回到上一考试画面仍需防抖。
        'TOWER_EXAM_RESULT': {'HIF_EXAM'},
        'HIF_EXAM_RESULT': rewards | {'ACTION_SELECT', 'HIF_ROUND_INTERVAL', 'PRODUCE_END', 'home', 'PITEM_CUSTOMIZE', 'HIF_FINALS_RANKING'},
        'HIF_FINALS_START': {'ACTION_SELECT', 'DIALOG', 'home'},
        'HIF_FINALS_RANKING': {'HIF_EXAM', 'ACTION_SELECT', 'HIF_ROUND_INTERVAL', 'PRODUCE_END'},
        'HIF_ROUND_INTERVAL': choices | {'HIF_EXAM', 'ACTION_SELECT', 'UPGRADE_RESULT'},
        'PRODUCE_END': {'home', 'HIF_FINALS_START'},
    }
    for page in SELECTS:
        edges[page] = choices | {'ACTION_SELECT', 'STUDY', 'OUTING', 'HIF_ROUND_INTERVAL', 'HIF_EXAM', 'PRODUCE_END',
                                 'OUTING_STAMINA_MAX', 'GIFT'}
    edges['SELECT_CARD'].add('STAR_GAIN')
    edges['SELECT_PITEM'].add('PITEM_CUSTOMIZE')
    for page in CARD_OPS:
        edges[page] = SELECTS | CARD_OPS | {'CONSULT', 'ACTION_SELECT', 'HIF_ROUND_INTERVAL', 'STUDY', 'OUTING'}
    for page in DRINK_FULL:
        edges[page] = rewards | {'CONSULT', 'ACTION_SELECT', 'HIF_ROUND_INTERVAL', 'OUTING', 'PRACTICE', 'EXAM', 'HIF_EXAM_RESULT'}
    for page in ('INITIAL_CHOICE', 'EVENT_CHOICE'):
        edges[page] = choices | {'ACTION_SELECT', 'ACQUIRE', 'STAR_GAIN'}
    overlays = {
        'DECK_LIST': {'ACTION_SELECT', 'SELECT_CARD', 'SELECT_DRINK', 'CONSULT', 'STUDY', 'OUTING', 'HIF_EXAM'},
        'EXAM_CARD_MOVE': {'EXAM', 'HIF_EXAM'},
        'ACQUIRE': SELECTS | {'ACTION_SELECT', 'STUDY', 'OUTING', 'CONSULT', 'PRACTICE', 'EXAM', 'HIF_EXAM_RESULT',
                              'ALLOWANCE', 'HIF_ROUND_INTERVAL'},
    }
    for page, entrances in overlays.items():
        edges[page] = entrances
        for origin in entrances:
            edges[origin].add(page)
    edges['ACQUIRE'].update({'STAR_GAIN', 'PDRINK_MAX'})
    return edges


_NEXT = _graph()
PRODUCE_PAGES = (_NEXT.keys() | HUB) - {'home', 'commu', 'PRODUCE_START_CONFIRM', 'TOWER_EXAM_RESULT'}
ALL_PAGES = PRODUCE_PAGES | {'home', 'commu', 'unknown'}


def is_transient(page):
    return page in TRANSIENT


def mode_of(page, prev='unknown'):
    if page == 'home':
        return 'home'
    return 'produce' if page in PRODUCE_PAGES else prev


def allowed(src, dst):
    """状态归并可从任意过渡/覆盖页回到稳定页。"""
    return src == dst or src in HUB or dst in HUB or is_transient(src) or dst in _NEXT.get(src, ())


def successors(page):
    """动作回执记录明确允许的后继。未知去向由下一次识别处理。"""
    if is_transient(page):
        return ALL_PAGES.copy()
    return {page, *HUB, *_NEXT.get(page, ())}
