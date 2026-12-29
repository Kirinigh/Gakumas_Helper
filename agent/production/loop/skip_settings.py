"""开局设置的识别和操作。行为依据为 Hiro df0d2ae9 loop/skip_settings.py (AGPL-3.0-or-later)。"""

import time
import logging

logger = logging.getLogger(__name__)
TITLE = '演出スキップ設定'
ITEMS = {
    'support_commu': ('サポートイベントの', 'コミュスキップ'),
    'start_commu': ('各プロデュース開始時の', '説明コミュスキップ'),
    'hajime_commu': ('気になる', '様子」コミュスキップ'),
    'affection_movie': ('親愛度コミュ内の', '映像スキップ'),
}
STORY_TOGGLES = tuple(ITEMS)
DIALOGS = {
    TITLE: dict(toggles=ITEMS, option=None),
    '早送り設定': dict(toggles={'unread_ff': ('未読コミュでも早送り',)}, option=('早送りする', ('未読', 'しない'))),
    'ボイス再生確認': dict(toggles={}, option=('ボイスありで再生', ('なし',))),
    '獲得ガイド表示設定': dict(toggles={}, option=('獲得ガイドを表示しない', ())),
}
SWITCH_X, SWITCH_DY = 480, 60
OK_TEXT, OK_ICON_JUNK = '決定', 'く<〈✓✔√レ'
ROUNDS = 3


def _norm(text):
    return text.replace(' ', '').replace('　', '')


def is_ok_text(t):
    label = _norm(t)
    return label == OK_TEXT or (len(label) == 3 and label[0] in OK_ICON_JUNK and label[1:] == OK_TEXT)


def kind_of(texts):
    labels = tuple(map(_norm, texts))
    return next((title for title in DIALOGS if any(title in label for label in labels)), None)


def is_skip_settings(texts):
    return kind_of(texts) is not None


def desired(stop_story=None):
    if stop_story is None:
        from ..runtime.unread_story import stopping

        stop_story = stopping()
    # 需要停在未读剧情时，关闭未读快进，保留玩家的四项演出开关。
    return dict.fromkeys(STORY_TOGGLES) | {'unread_ff': 'OFF'} if stop_story else {}


def _switch_for(phrases, labels, switches):
    for text, (_, y), _ in labels:
        if any(phrase in text for phrase in phrases):
            matches = ((abs(pos[1] - y), value, pos) for value, pos in switches if abs(pos[1] - y) <= SWITCH_DY)
            nearest = min(matches, default=None)
            if nearest:
                return nearest[1:]
    return None, None


def read(boxes, stop_story=None):
    labels = [(_norm(t), ((x + right) // 2, (y + bottom) // 2), x) for t, _, (x, y, right, bottom) in boxes]
    kind = kind_of(t for t, *_ in labels)
    if not kind:
        return None
    switches = [(t, point) for t, point, left in labels if left > SWITCH_X and t in ('ON', 'OFF')]
    goals = desired(stop_story)
    items, moves = {}, []
    for key, words in DIALOGS[kind]['toggles'].items():
        value, point = _switch_for(words, labels, switches)
        items[key] = value
        wanted = goals.get(key, 'ON')
        if point and wanted and value != wanted and point not in moves:
            moves.append(point)
    selection = None
    if spec := DIALOGS[kind]['option']:
        include, exclude = spec
        selection = next((xy for t, xy, _ in labels if include in t and not any(word in t for word in exclude)), None)
    ok = next((xy for t, xy, _ in labels if is_ok_text(t)), None)
    return dict(kind=kind, items=items, off=moves, option=selection, ok=ok)


def handle(boxes, *, shoot, ocr, click, sleep=time.sleep, stop_story=None):
    page = read(boxes, stop_story)
    if page is None:
        return None
    kind = page['kind']
    result = dict(kind=kind, items=page['items'], option=bool(page['option']), clicked=0, ok=False)
    if result['option']:
        click(*page['option'])
        sleep(.4)
    elif DIALOGS[kind]['option']:
        logger.warning('%s 未读到指定选项，保持原值', kind)
    for _ in range(ROUNDS):
        if not page['off']:
            break
        for point in page['off']:
            click(*point)
            result['clicked'] += 1
            sleep(.4)
        sleep(.4)
        image = shoot()
        page = read(ocr(image), stop_story) if image is not None else None
        if not page or page['kind'] != kind:
            return result
        result['items'] = page['items']
    goals = desired(stop_story)
    if page['off'] or any(value is None and goals.get(key, 'ON') for key, value in page['items'].items()):
        logger.warning('%s 部分开关未能调整，按已有状态继续 %s', kind, page['items'])
    if page['ok']:
        click(*page['ok'])
        sleep(1.)
        result['ok'] = True
    else:
        logger.warning('%s 未读到「決定」，本次未确认', kind)
    return result
