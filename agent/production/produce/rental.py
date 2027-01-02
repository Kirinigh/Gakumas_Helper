"""开局支援卡租借。扫描阶段仅记录卡身份，重定位成功后才使用当前坐标。

页面协议与节拍对照 matto49/hiro-gakumas-hero df0d2ae9 produce/rental.py
（含 kotones-auto-assistant 派生的 GPL-3.0 逻辑，其余 AGPL-3.0-or-later）。
候选与回找条件沿用 GKH 640642cd agent/route/cultivation_formation.py。
"""

import logging
from functools import cache
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from agent.production import preferences
from agent.production.devices import active
from agent.production.runtime.loop import _pass_through
from agent.production.devices.active import sleep as _sleep
from agent.production.devices.active import device

from .ops import dispatch

logger = logging.getLogger(__name__)
WANT_ATTR, TOP_LEVEL = 'Da', 60
RENTAL_SLOT = 588, 906
SWIPE = 360, 1000, 360, 780, .8
SWIPE_BACK = 360, 780, 360, 1000, .8
MAX_SCREENS, TOP_MAX_SWIPES, SEEK_MAX_SWIPES = 18, 30, 48
REFRESH_COOLDOWN_WAITS = 3., 5.
PAGE_SETTLE_TRIES, PAGE_SETTLE_WAIT = 4, 2.
DECIDE_TRIES = 3
_observer = ContextVar('rental_selection', default=None)
_LAST_FAILURE = None


def _env_int(name, default, *, minimum=0):
    try:
        return max(minimum, int(preferences.get(name, default)))
    except ValueError:
        return default


FALLBACK_ON = True
RENTAL_REFRESHES = 10


@contextmanager
def observe_selection(callback):
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def last_failure():
    return _LAST_FAILURE.copy() if _LAST_FAILURE else None


def progress(why):
    session = getattr(active.current(), 'session', None)
    if guard := getattr(session, 'guard', None):
        guard.touch()
    logger.debug('%s', why)


def _rows():
    from agent.production.vision.support_screens import read_rental_list

    return read_rental_list(device.screenshot()) or {'rows': [], 'controls': {}}


def _card_sig(row):
    card = row.get('card') or {}
    identity = card.get('support_card_id') or card.get('name')
    return identity, card.get('level'), card.get('breaks'), card.get('attr')


def _row_keys(rows):
    # 列表位置判断使用所有行，含遮挡或未认出姓名的行。
    return [(row.get('player'), _card_sig(row)) for row in rows]


@cache
def _names():
    from agent.production.state.catalog import catalog

    return {r['id']: r['name'] for r in catalog().rows('SupportCard')}


def _candidates(rows, exclude=None):
    for row in rows:
        if row.get('covered'):
            continue
        card = row.get('card') or {}
        name = card.get('name')
        if not (name or '').strip():
            cid = card.get('support_card_id')
            if not cid or not (name := _names().get(cid)):
                continue
            row = dict(row, card=dict(card, name=name))
        if not exclude or name not in exclude:
            yield row


def _find_row(rows, player, sig):
    """同名玩家可能换卡。同卡同等级、突破和属性可由其他玩家提供。"""
    equivalent = None
    for row in _candidates(rows):
        if sig[0] and _card_sig(row) == sig:
            if player and player == row.get('player'):
                return row
            if equivalent is None:
                equivalent = row
    return equivalent


def _rank(row, score):
    card = row['card']
    return score, card.get('level') or 0, card.get('breaks') or 0


def best_row(rows, attr=WANT_ATTR, exclude=None):
    viable = (r for r in _candidates(rows, exclude) if r['card'].get('attr') == attr and r['card'].get('level'))
    return max(viable, default=None, key=lambda r: _rank(r, 0))


def scored_best(rows, scorer, exclude=None):
    scored = ((row, value) for row in _candidates(rows, exclude) if (value := scorer(row)) is not None)
    return max(scored, default=None, key=lambda pair: _rank(*pair))


def fallback_scorer(ok):
    def score(row):
        card = row.get('card') or {}
        if card.get('level') and ok(card.get('attr')):
            return float(card['level'] * 10 + (card.get('breaks') or 0))
        return None

    return score


def _ensure_plan_fit():
    from agent.production.vision.ui_templates import tpl, checkbox_checked

    img = device.screenshot()
    try:
        checkbox = tpl('Produce.Step2.Rent.CheckboxPlan').find(img)
        enable = checkbox is not None and checkbox_checked(img, checkbox) is False
    except _pass_through():
        raise
    except Exception as exc:
        logger.warning('未能读取プラン適正，沿用决定后的不一致检查。%s', exc)
        return
    if enable:
        dispatch(device.click, checkbox.center)
        _sleep(1.5)


def rental_mismatch():
    from agent.production.produce.ops import ocr_boxes

    return any(
        '不一致' in text and (x1 + x2) // 2 > 480 and 600 <= (y1 + y2) // 2 <= 900
        for text, _, (x1, y1, x2, y2) in ocr_boxes(device.screenshot())
    )


def _list_still_open():
    from agent.production.vision.ocr import screen_texts

    img = device.screenshot()
    try:
        labels = [t.text.replace(' ', '') for t in screen_texts(img) if t.rect.center.y > 1080]
    except _pass_through():
        raise
    except Exception:
        return False
    return '決定' in labels and any('キャンセル' in s for s in labels)


def _tap_and_decide(row, ctrl):
    dispatch(device.click, row['center'])
    _sleep(1.)
    for _ in range(DECIDE_TRIES):
        dispatch(device.click, ctrl.get('decide') or (497, 1157))
        _sleep(2.5)
        if not _list_still_open():
            if (notify := _observer.get()) is not None:
                notify(row)
            return True
    return False


def _to_top():
    last = _row_keys(_rows()['rows'])
    unchanged = 0
    for _ in range(TOP_MAX_SWIPES):
        device.swipe(360, 640, 360, 1000, .5)
        _sleep(.8)
        current = _row_keys(_rows()['rows'])
        unchanged = unchanged + 1 if current == last else 0
        if unchanged >= 2:
            break
        last = current
    _sleep(.5)


def _goto_page(page, pager):
    for _ in range(3):
        now = (_rows().get('pager') or {}).get('page')
        if now is None or now == page:
            return
        dispatch(device.click, pager['next' if page > now else 'prev'])
        _sleep(1.5)


def _next_list(page, pager, first):
    """页码可能属于上半部的详情面板。真实翻页时列表有可能迟于页码刷新。"""
    _goto_page(page, pager)
    _to_top()
    if _row_keys(_rows()['rows']) == first:
        for _ in range(PAGE_SETTLE_TRIES):
            _sleep(PAGE_SETTLE_WAIT)
            if _row_keys(_rows()['rows']) != first:
                _to_top()
                break
    return _row_keys(_rows()['rows']) != first


def _try_refresh(ctrl, pager, pages, detail_pager):
    if not ctrl.get('refresh'):
        return False
    if pages > 1 and not detail_pager:
        _goto_page(1, pager)
    _to_top()
    before = _row_keys(_rows()['rows'])
    for delay in (0., *REFRESH_COOLDOWN_WAITS):
        if delay:
            progress(f'租借：刷新冷却，等待 {delay:.0f}s')
            _sleep(delay)
        dispatch(device.click, ctrl['refresh'])
        _sleep(2.5)
        current = _row_keys(_rows()['rows'])
        if current and current != before:
            return True
    return False


@dataclass(frozen=True)
class _Offer:
    page: int
    rank: tuple
    player: str | None
    identity: tuple


def _scan(pager, pages, attr, scorer, exclude):
    """返回需要回找的候选、可原地确认的满级卡、以及页码是否仅指向详情。"""
    first = _row_keys(_rows()['rows'])
    best = None
    for page in range(1, pages + 1):
        if page > 1 and not _next_list(page, pager, first):
            return best, None, True
        last = None
        for screen in range(1, MAX_SCREENS + 1):
            progress(f'租借：第 {page} 页第 {screen} 屏')
            rows = _rows()['rows']
            keys = _row_keys(rows)
            if keys == last:
                break
            last = keys
            if scorer is None:
                row = best_row(rows, attr, exclude)
                if row and row['card']['level'] >= TOP_LEVEL:
                    return None, row, False
                hit = (row, 0.) if row else None
            else:
                hit = scored_best(rows, scorer, exclude)
            if hit:
                row, value = hit
                rank = _rank(row, value)
                if best is None or rank > best.rank:
                    best = _Offer(page, rank, row.get('player'), _card_sig(row))
            device.swipe(*SWIPE)
            _sleep(1.2)
    return best, None, False


def _seek(match, scorer=None, exclude=None, max_swipes=SEEK_MAX_SWIPES):
    """惯性导致同样的滑动次数无法复原原屏。上下逐屏搜索，共用原有滑动预算。"""
    best, players, latest = None, [], {'rows': []}
    for motion in (SWIPE_BACK, SWIPE):
        previous, unchanged = None, 0
        while True:
            latest = _rows()
            rows = latest['rows']
            if (found := match(rows)) is not None:
                return found, latest, best, players
            if scorer is not None:
                hit = scored_best(rows, scorer, exclude)
                if hit and (best is None or hit[1] > best[1]):
                    best = hit
            keys = _row_keys(rows)
            players.extend(p for p, _ in keys if p not in players)
            if max_swipes <= 0:
                # 最后一屏仍可按原规则择优。不要在用它的行坐标前再滑离这一屏。
                return None, latest, best, players
            unchanged = unchanged + 1 if keys == previous else 0
            if unchanged >= 2:
                break
            previous = keys
            device.swipe(*motion)
            _sleep(1.2)
            max_swipes -= 1
    return None, latest, best, players


def _relocate(target, scorer, attr, exclude):
    found, latest, reserve, _ = _seek(lambda rows: _find_row(rows, target.player, target.identity), scorer, exclude)
    if not found and reserve:
        row, _ = reserve
        found, latest, _, _ = _seek(lambda rows: _find_row(rows, row.get('player'), _card_sig(row)))
    if found:
        return found
    if scorer is None:
        return best_row(latest['rows'], attr, exclude)
    hit = scored_best(latest['rows'], scorer, exclude)
    return hit[0] if hit else None


def _pick_once(attr, exclude, scorer=None, refreshes=None, fallback=None, *, _record_failure=True):
    global _LAST_FAILURE
    limit = _env_int('GKH_RENTAL_REFRESHES', RENTAL_REFRESHES) if refreshes is None else max(0, refreshes)
    allow_fallback = preferences.enabled('GKH_RENTAL_FALLBACK', FALLBACK_ON)
    count, secondary = 0, False
    while True:
        dispatch(device.click, RENTAL_SLOT)
        _sleep(2.5)
        _ensure_plan_fit()
        first = _rows()
        controls, pager = first.get('controls') or {}, first.get('pager') or {}
        cancel = controls.get('cancel') or (220, 1157)
        pages = pager.get('pages') or 1
        target, row, detail = _scan(pager, pages, attr, scorer, exclude)
        if target:
            if pages > 1 and not detail:
                _goto_page(target.page, pager)
            row = _relocate(target, scorer, attr, exclude)
        if row:
            if _tap_and_decide(row, controls):
                return row['card']['name']
            reason = 'decide_failed'
        elif target:
            reason = 'refind_failed'
        else:
            if not secondary and count < limit and controls.get('refresh'):
                desired = '推荐的卡' if scorer is not None else f' {attr} 卡'
                progress(f'租借：没找到{desired}，换一批再找（第 {count + 1}/{limit} 次）')
                if _try_refresh(controls, pager, pages, detail):
                    count += 1
                    dispatch(device.click, cancel)
                    _sleep(1.5)
                    continue
            if not secondary and scorer is not None and fallback is not None and allow_fallback:
                logger.warning('租借：刷新 %s 次未找到推荐卡，按对应属性的等级、突破选择', count)
                dispatch(device.click, cancel)
                _sleep(1.5)
                scorer, secondary = fallback_scorer(fallback), True
                continue
            reason = 'no_card'
        dispatch(device.click, cancel)
        if _record_failure:
            _LAST_FAILURE = {'reason': reason}
            if secondary or reason != 'decide_failed':
                _LAST_FAILURE.update(refreshes=count, max_refreshes=limit)
        return None


def pick_rental(attr=WANT_ATTR, tries=3, scorer=None, fallback=None) -> bool:
    global _LAST_FAILURE
    _LAST_FAILURE = None
    exclude = set()
    for _ in range(tries):
        selected = _pick_once(attr, exclude, scorer, fallback=fallback)
        if selected is None:
            return False
        if not rental_mismatch():
            return True
        exclude.add(selected)
    _LAST_FAILURE = {'reason': 'mismatch', 'tries': tries}
    return False
