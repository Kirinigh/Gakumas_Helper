"""Opening verification and rental selection for the active Maa run.

Opening behavior from matto49/hiro-gakumas-hero df0d2ae9 produce/formation_steps.py
(AGPL-3.0-or-later). The plan belongs to the caller, including any in-memory write marks.
"""

import os
import logging
from contextlib import contextmanager
from collections import Counter
from contextvars import ContextVar

from agent.production.runtime.loop import _pass_through
from agent.production.produce.formation_check import (
    FormationMismatch,
    memory_set_number,
    check_memory_cards,
    check_memory_step3,
    check_support_step2,
)

logger = logging.getLogger(__name__)
SUPPORT_SETTLE_READS, SUPPORT_SETTLE_GAP_S = 12, .5
STEP3_SETTLE_READS, STEP3_SETTLE_GAP_S = 12, .5
_check = ContextVar('opening_support_observer', default=None)
_score = ContextVar('opening_rental_scorer', default=None)


@contextmanager
def bind(*, check_support=None, rental_scorer=None):
    """Scope ChinAI observations and ranking to this task and restore any enclosing task."""
    tokens = [(var, var.set(value)) for var, value in ((_check, check_support), (_score, rental_scorer)) if value is not None]
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def _other_set(plan, what, set_no):
    expected = (plan.get(what) or {}).get('set')
    if set_no is None or expected is None:
        return False
    try:
        if int(set_no) == int(expected):
            return False
    except (TypeError, ValueError):
        pass
    logger.warning('指定编成 %s 与方案 %s 不同，不按方案核对', set_no, expected)
    return True


def _card_problems(problems):
    return not any('编成号' in p for p in problems) and any('都认不出' not in p for p in problems)


def _forget_written(plan, what):
    # Never remove the ownership record of a partially written slot or touch a CLI plan file.
    marks = plan.get('written')
    if not marks:
        return
    from agent.production.state.modes import family

    mode = plan.get('mode')
    key = plan.get('family') or family(mode) or mode
    record = marks.get(key) or {}
    done = record.get('what') or ()
    if what in done:
        remaining = [part for part in done if part != what]
        if remaining:
            marks[key] = dict(record, what=remaining)
        else:
            del marks[key]


def _report(plan, kind, errors, warnings):
    label = '支援卡' if kind == 'support' else '回忆'
    for message in warnings:
        logger.warning('%s编成核对：%s', label, message)
    if errors:
        if _card_problems(errors):
            _forget_written(plan, kind)
        hint = '。请在编成菜单中修改回忆。' if kind == 'memory' else ''
        raise FormationMismatch(f"{label}编成和方案对不上：{'；'.join(errors)}{hint}")


def _read_support(img, shoot, sleep):
    from agent.production.vision.support_screens import read_support_formation

    page, previous = read_support_formation(img), None
    if shoot is not None:
        for _ in range(SUPPORT_SETTLE_READS):
            ids = None
            if (page or {}).get('view') == 'step2':
                ids = [s.get('support_card_id') for s in page.get('slots') or ()]
                if all(ids) or (ids == previous and any(ids)):
                    break
            previous = ids
            if sleep is not None:
                sleep(SUPPORT_SETTLE_GAP_S)
            page = read_support_formation(shoot())
    return page


def check_support(img, plan, set_no=None, *, shoot=None, sleep=None):
    observer = _check.get()
    if observer is not None:
        token = _check.set(None)
        try:
            return observer(img, plan, set_no, shoot=shoot, sleep=sleep)
        finally:
            _check.reset(token)
    if not ((plan or {}).get('support') or {}).get('own') or _other_set(plan, 'support', set_no):
        return
    try:
        page = _read_support(img, shoot, sleep)
        result = check_support_step2(page, plan)
    except _pass_through():
        raise
    except Exception as exc:
        logger.warning('支援卡编成核对失败（不拦开局）：%s', exc)
        return
    _report(plan, 'support', *result)
    if (page or {}).get('view') != 'step2':
        if shoot is not None:
            raise FormationMismatch('没认出第 2 步支援卡页面，核对不了支援卡编成，没有开局')
        return
    slots = page.get('slots') or ()
    unknown = sum(not slot.get('support_card_id') for slot in slots)
    if unknown and unknown == len(slots):
        raise FormationMismatch(f'支援卡编成 {unknown} 格都认不出，核对不了')
    if unknown:
        logger.warning('支援卡编成核对不完整（编成 %s）：%d 格认不出', set_no, unknown)
    else:
        logger.info('支援卡编成核对通过（编成 %s）', set_no)


def autofix_on(plan):
    return bool(plan) and os.getenv('GKH_FORMATION_AUTOFIX') == '1'


def autofix_support(dev, plan):
    if not autofix_on(plan):
        return
    from agent.production.vision import support_screens
    from agent.production.produce.formation_writer import FormationWriteError, fix_support

    try:
        changes = fix_support(dev, plan, read_formation=support_screens.read_support_formation, read_list=support_screens.read_support_list)
    except FormationWriteError as exc:
        raise FormationMismatch(f'开局自动编成（支援卡）失败：{exc}') from exc
    if changes:
        logger.info('开局自动编成（支援卡）：改了 %d 格', len(changes))


def _hif_rental_shares(plan, support):
    # Only ordinary HIF plans use a team-wide floor. Imported teams keep
    # their five specified cards and can still improve the borrowed slot.
    if 'total' not in (support.get('sp_need') or {}) and support.get('method') != 'import':
        return None
    from agent.production.state.modes import HIF, MODES

    scenario = MODES.get(plan.get('mode'))
    if not scenario or scenario.family != HIF:
        return None
    from agent.production import preferences
    from agent.production.brain import support_rank

    idol = (plan.get('idol') or {}).get('idol_card_id')
    if not idol or support.get('method') not in ('rate', 'import') or preferences.get('GKH_PLAN_METHOD') == 'value':
        return {}
    # Resolve once from the same guide snapshot used to build this plan.
    shares, _ = support_rank.ranking_shares(scenario.family, scenario.difficulty, idol)
    return shares


def rental_pick(plan, attr, main_attr=None):
    from agent.production.produce import rental

    plan = plan or {}
    support = plan.get('support') or {}
    own = support.get('own') or ()
    scorer = fallback = None
    if own:
        from agent.production.brain import support_select

        main = attr or main_attr or plan.get('main_attr')
        any_attr = support.get('method') in ('rate', 'import')
        bound = _score.get()
        shares = _hif_rental_shares(plan, support) if bound is None else None
        idol_plan = (plan.get('idol') or {}).get('plan')
        if shares is not None:
            scorer = support_select.rental_scorer(own, main, idol_plan, any_attr=any_attr, hif_shares=shares)
        else:
            cards = [dict(support_card_id=c['support_card_id'], level=c.get('level')) for c in own]
            scorer = (bound or support_select.rental_scorer)(cards, main, idol_plan, any_attr=any_attr)
        if main:
            need_main = sum(c.get('attr') == main for c in own) < support_select.MAIN_COUNT

            def fallback(candidate):
                return (candidate == main) == need_main

    return rental.pick_rental(attr=attr or rental.WANT_ATTR, scorer=scorer, fallback=fallback)


def _planned_icons(img, plan):
    from agent.production.vision import memory_icons
    from agent.production.state.produce import SELECTION

    expected = list((plan.get('memory') or {}).get('cards') or ())
    reads = memory_icons.read_step3_icons(img, expect=expected)
    if plan.get('mode') != SELECTION or not expected:
        return reads
    from agent.route.hif_memory_icons import observe

    # 只补选拔编成的卡名核对。格序可不同，不能用计划或缓存位置证明是哪一份回忆。
    planned = Counter(memory_icons.card_key(card) for card in expected)
    seen = Counter(row.get('card') for row in reads)
    checked = list(reads)
    for i, row in enumerate(reads):
        card = row.get('card')
        if row.get('known') or not card or seen[card] > planned[card]:
            continue
        # 手选已有的同格对齐与图案复核不接收目标卡。保留原图标读数供库存及详情核验。
        match = observe(img, row, memory_icons)
        if match.get('known') and match.get('card') == card and not match.get('plan_mismatch'):
            checked[i] = match
            logger.info('回忆第 %d 格同帧复核通过（%s），初读分 %s，分差 %s', i + 1, card, row.get('score'), row.get('margin'))
    return checked


def memory_card_problems(img, plan):
    mode = (os.getenv('GKH_MEMORY_CARD_CHECK') or 'block').lower()
    if mode == 'off':
        return [], []
    try:
        errors, warnings = check_memory_cards(_planned_icons(img, plan), plan)
    except _pass_through():
        raise
    except Exception as exc:
        return [], [f'回忆卡面核对失败（不拦开局）：{exc}']
    if mode == 'warn':
        return [], warnings + [f'{message}（GKH_MEMORY_CARD_CHECK=warn，不拦）' for message in errors]
    return errors, warnings


def settled_step3(shoot, plan, sleep=None):
    from agent.production.devices import active
    from agent.production.vision.memory_icons import card_key, read_step3_icons

    wanted = {card_key(c) for c in (plan.get('memory') or {}).get('cards') or ()} - {None}
    previous = None
    for i in range(STEP3_SETTLE_READS):
        if i:
            (sleep or active.sleep)(STEP3_SETTLE_GAP_S)
        img = shoot()
        keys = [r.get('card') if r.get('known') else None for r in read_step3_icons(img)]
        if (wanted and all(keys) and set(keys) <= wanted) or (any(keys) and keys == previous):
            break
        previous = keys
    return img


def check_memory_set(img, plan, set_no=None, *, shoot=None, sleep=None):
    """Step 3 only reads the selected set. Writes use the full menu grid."""
    memory = (plan or {}).get('memory') or {}
    if not (memory.get('cards') and memory.get('set')) or _other_set(plan, 'memory', set_no):
        return
    from agent.production.vision.ocr import screen_texts

    if shoot is not None:
        try:
            img = settled_step3(shoot, plan, sleep)
        except _pass_through():
            raise
        except Exception as exc:
            logger.warning('第 3 步等回忆图标停稳失败，用当前帧核对：%s', exc)
    try:
        number = memory_set_number((row.text, tuple(row.rect)) for row in screen_texts(img))
    except _pass_through():
        raise
    except Exception as exc:
        logger.warning('回忆编成核对失败（不拦开局）：%s', exc)
        return
    _report(plan, 'memory', *check_memory_step3(number, plan))
    _report(plan, 'memory', *memory_card_problems(img, plan))
    logger.info('回忆编成核对通过（メモリー編成 %s）', set_no)
