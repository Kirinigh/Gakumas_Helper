"""只读识别再开、返回和领奖提示。判据对照 Hiro df0d2ae9 loop/resume_rules.py (AGPL-3.0-or-later)。"""

HOME_MOVE_OK = (500, 1160)
END_BUTTON_TEXTS = ('次へ', '閉じる', 'OK', 'スキップ', '決定', '完了する')
REWARD_TAP = (360, 1180)
REWARD_HINTS = ('ログインボーナス', 'ガシャチケット', '獲得', '開催期間', '受け取りました', 'プレゼント', 'TAP', 'タップ')


def _matches(boxes, hints, forbidden):
    from agent.production.vision.textnorm import contains

    texts = [box.text.replace(' ', '') for box in boxes]
    return any(hint in text for text in texts for hint in hints) and not any(
        contains(text, word) for text in texts for word in forbidden)


def resume_title(boxes):
    return _matches(boxes, ('プロデュース再開',), ('破棄', '開始する'))


def resume_button(boxes):
    boxes = tuple(boxes)
    if resume_title(boxes):
        for box in boxes:
            label = box.text.replace(' ', '').strip()
            # OCR 偶尔把左边的勾读成一个字符。
            if label.endswith('再開する') and len(label) <= len('再開する') + 1:
                return box
    return None


def reward_tap(boxes):
    boxes = tuple(boxes)
    if not _matches(boxes, REWARD_HINTS, ('購入', 'ジュエル', '有償', '課金')):
        return None
    x, y = REWARD_TAP
    for box in boxes:
        center = box.rect.center
        if abs(center.x - x) <= 200 and abs(center.y - y) <= 60:
            return None
    return REWARD_TAP


def is_home_move_confirm(texts):
    line = ''.join(texts).replace(' ', '')
    return 'ホーム移動' in line or 'ホームに移動' in line or ('ホーム' in line and '本戦」から開始' in line)
