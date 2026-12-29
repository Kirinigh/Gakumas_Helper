"""培育和考试共用的牌组查看。牌名、强化与分区归并仍由调用方的读牌器负责。

页面布局和时序依据 matto49/hiro-gakumas-hero df0d2ae9 的
produce/deck_review.py (AGPL-3.0-or-later) 和 GKH 的考试牌区复核。
"""

import time
import logging
from pathlib import Path

import cv2

from agent.production.devices.active import clock as _clock
from agent.production.devices.active import sleep as _sleep

from . import ops

CLOSE_TEXTS = ('閉じる',)
CLOSE_TAP = (360, 1160)
LIST_SWIPE = (360, 950, 360, 650)
MAX_SCREENS, END_SWIPES, ROWS_PER_SCREEN = 6, 8, 3
OPEN_TIMEOUT, RETAP_AFTER, LATE_WATCH = 12., 5., 4.
SWIPE_SETTLE, STILL_EVERY, STILL_MAX, SAME_SCREEN_DIFF = .8, .3, 2.5, 2.
SAVE_DIR = None
_DEFAULT = object()


def _save(imgs, save_dir=_DEFAULT):
    if save_dir is _DEFAULT:
        save_dir = SAVE_DIR
    if save_dir is None:
        for image in imgs:
            ops.save_frame(image)
        return
    directory = Path(save_dir)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for index, image in enumerate(imgs):
            ok, data = cv2.imencode('.jpg', image)
            if ok:
                (directory / f'{stamp}-{index:02d}.jpg').write_bytes(data.tobytes())
    except (OSError, cv2.error) as error:
        logging.getLogger(__name__).warning('牌组截图存档失败 %s', error)


def _view_diff(a, b):
    from agent.production.vision.deck import LIST_VIEW

    left, top, right, bottom = LIST_VIEW
    return ops.roi_diff(a, b, (left, top, right-left, bottom-top), pad=0)


def _still(shoot, sleep, clock):
    """排除上下栏动画，等待卡格回弹停止。"""
    sleep(SWIPE_SETTLE)
    image = shoot()
    end = clock() + STILL_MAX
    while clock() < end:
        sleep(STILL_EVERY)
        previous, image = image, shoot()
        if image is None or previous is None or _view_diff(previous, image) < SAME_SCREEN_DIFF:
            break
    return image


def _to_end(shoot, swipe, sleep, clock, *, up):
    gesture = LIST_SWIPE[2:] + LIST_SWIPE[:2] if up else LIST_SWIPE
    frame = _still(shoot, sleep, clock)
    for _ in range(END_SWIPES):
        swipe(*gesture, .6)
        previous, frame = frame, _still(shoot, sleep, clock)
        if _view_diff(previous, frame) < SAME_SCREEN_DIFF:
            break
    return frame


def _top_and_bottom(shoot, swipe, sleep, clock):
    return tuple(_to_end(shoot, swipe, sleep, clock, up=up) for up in (True, False))


def merge_screens(imgs):
    from agent.production.vision.deck import merge_deck_list

    return merge_deck_list(imgs)


def _scan(shoot, swipe, sleep, clock, problems, *, read_page, merge_pages, max_screens, save_dir):
    from agent.production.vision import deck

    sleep(.6)
    frames = [shoot()]
    page = read_page(frames[0])
    reads = [page]
    while page.get('deck') is None and len(reads) < max_screens:
        swipe(*LIST_SWIPE, .6)
        frame = _still(shoot, sleep, clock)
        if _view_diff(frames[-1], frame) < SAME_SCREEN_DIFF:
            break
        frames.append(frame)
        reads.append(read_page(frame))
        page = merge_pages(reads)

    # 首尾两屏只能覆盖六行。核对最初读到的总张数，避免重读后误认一副较短的牌组。
    size = page.get('deck_size')
    if page.get('deck') is None and size and size <= ROWS_PER_SCREEN * 2 * 4:
        top, bottom = _top_and_bottom(shoot, swipe, sleep, clock)
        frames.extend((top, bottom))
        retry = deck.merge_deck_pages(read_page(top), read_page(bottom))
        cause = '；'.join(page.get('problems') or ())
        if retry.get('deck') is not None and len(retry['deck']) == size:
            problems.append(f'逐屏拼接不对（{cause}），按标签 {size} 张回到顶 / 滑到底重读，按行号拼对了')
            page = retry
        else:
            reason = '；'.join(retry.get('problems') or ())
            problems.append(f'逐屏拼接不对（{cause}），按标签重读也没拼对（{reason}），不写牌组')
    _save(frames, save_dir)
    problems.extend(page.get('problems') or ())
    return dict(deck=page.get('deck'), deck_size=page.get('deck_size'), page=page, screens=len(frames))


def _close(shoot, click, ocr_texts, sleep, clock, is_deck_list):
    end = clock() + OPEN_TIMEOUT
    while clock() < end:
        frame = shoot()
        if not is_deck_list(frame):
            return True
        point = next((xy for text, xy in ocr_texts(frame) if text.strip() in CLOSE_TEXTS), CLOSE_TAP)
        ops.dispatch(click, point)
        sleep(.8)
    return not is_deck_list(shoot())


def review_deck(*, shoot, click, swipe, ocr_texts, sleep=_sleep, clock=_clock, find_button=None, read_page=None,
                merge_pages=None, close=None, max_screens=None, save_dir=_DEFAULT):
    """晚开的列表只确认关闭，不用迟到的帧重建牌组。"""
    from agent.production.vision import deck

    problems = []
    result = dict(deck=None, deck_size=None, opened=False, closed=False, problems=problems)
    locate = find_button or deck.find_deck_button
    button = locate(shoot())
    if button is None:
        problems.append('选行动页底栏没找到牌组按钮')
        return result
    ops.dispatch(click, button)
    start = clock()
    retried = False
    for late, timeout in ((False, OPEN_TIMEOUT), (True, LATE_WATCH)):
        deadline = start + timeout if not late else clock() + timeout
        while clock() < deadline:
            sleep(.5)
            frame = shoot()
            if deck.is_deck_list(frame):
                result['opened'] = True
                if late:
                    problems.append('一览晚出来了，读牌已放弃，直接关掉')
                else:
                    result.update(_scan(shoot, swipe, sleep, clock, problems, read_page=read_page or deck.read_deck_list,
                                        merge_pages=merge_pages or merge_screens, max_screens=max_screens or MAX_SCREENS,
                                        save_dir=save_dir))
                result['closed'] = (close or _close)(shoot, click, ocr_texts, sleep, clock, deck.is_deck_list)
                if not late and not result['closed']:
                    problems.append('牌组一览没关掉')
                return result
            if not late and not retried and clock() - start >= RETAP_AFTER and locate(frame) == button:
                ops.dispatch(click, button)
                retried = True
                problems.append('一览没出来，再点了一次牌组按钮')
        if not late:
            problems.append('点了牌组按钮，没看到「所持スキルカード」一览')
    return result
