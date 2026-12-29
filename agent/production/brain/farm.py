"""培育结算中识别回忆再生成弹窗。只交回是否拦截和当前帧的取消位置。

画面词表、判定条件与 720 × 1280 坐标参考 matto49/hiro-gakumas-hero
df0d2ae9 brain/farm.py (AGPL-3.0-or-later)。指定目标的再生成由局末结算单独处理。
"""

import re

from agent.production.vision.textnorm import contains, contains_any

DETAIL_WORDS = ('メモリー変換', 'メモリー一覧')
CONFIRM_BUTTONS = ('決定', 'はい', '再生成する')
_BUTTON_ICONS = '→＞>›»➡︎'
_JEWELS = re.compile(r'[ジシ][ュユ][エェ]ル')
_REMAINING = re.compile(r'あと\d+回')


def is_detail_page(texts) -> bool:
    return any(contains_any(text, DETAIL_WORDS) for text in texts)


def has_confirm_button(texts) -> bool:
    """确认须命中整个按钮。只写 OK 的奖励通知单独处理。"""
    return any(text.replace(' ', '').lstrip(_BUTTON_ICONS) in CONFIRM_BUTTONS for text in texts)


def _dialog_mentions_regen(rows, cancel_y):
    # 从取消行向上读框，避免把底部露出的「再生成」按钮归给照片保存等其他弹窗。
    for box, label in rows:
        if '再生成' not in label:
            continue
        offset = box.rect.center.y - cancel_y
        if -650 <= offset <= 40 and (label != '再生成' or abs(offset) < 40):
            return True
    return False


def _question(label, confirm):
    if '再生成' not in label or label in ('再生成', '再生成する'):
        return False
    if '可能' in label or 'しました' in label or _REMAINING.search(label):
        return False
    return confirm or 'チケット' not in label


def _spends(label):
    return '消費' in label or '使用' in label


def open_regen_dialog(boxes, guarded: bool = False) -> tuple[bool, tuple[int, int] | None]:
    """路由和收尾共用。guarded 表示刚到过回忆页，尚无离开证据。

    返回值的第一项决定是否交给收尾处理。第二项只有实际读到取消才有值，
    即便认出花费也不根据确认键推算取消位置。
    """
    rows = [(box, (box.text or '').replace(' ', '').strip()) for box in boxes]
    labels = [text.lstrip(_BUTTON_ICONS) for _, text in rows]
    cancel = next((box.rect.center for box, text in rows if contains(text, 'キャンセル')), None)
    position = None if cancel is None else (int(cancel.x), int(cancel.y))
    confirm = has_confirm_button(labels)
    detail = guarded or is_detail_page(labels)

    if detail and (confirm or cancel is not None):
        return True, position
    if cancel is None and not confirm and '次へ' in labels and '再生成' in labels:
        return False, None

    jewels = any(_JEWELS.search(text) for text in labels)
    if cancel is not None and (jewels or _dialog_mentions_regen(rows, cancel.y)):
        return True, position
    if (confirm or detail) and any(_question(text, confirm) for text in labels):
        return True, position

    # 券名本身也会出现在领奖页。券与使用说明须在同一行，钻石图文可分行。
    spending = [text for text in labels if _spends(text)]
    ticket_cost = confirm and any('チケット' in text for text in spending)
    jewel_cost = jewels and bool(spending) and (confirm or (detail and 'OK' in labels))
    return ticket_cost or jewel_cost, position
