"""奖励层与首页横幅的关闭条件，对照 Hiro df0d2ae9 loop/rescue.py (AGPL-3.0-or-later)。"""

from .advance import EXAM_MARKS

# 与本机 Maa 路线的开关一致。没有远程请求或附加输入通道。
LLM_UNKNOWN = False
SCREEN_DANGER = ("購入", "ジュエル", "破棄", "リタイア", "開始する", "課金", "有償", "開始確認")
TARGET_DANGER = (*SCREEN_DANGER, "タイトルへ", "本戦へ", "選抜試験へ", "除去する", "削除する")
CHOICE_HINTS = ("選んでください", "選択してください", "選んで下さい")
CLOSE_TAP = (360, 1195)
CLOSE_ZONE = (280, 1080, 440, 1270)
CLOSE_CLEAR = 30
CLOSE_FACE = (22, 200, 0.55)


def close_face(img, xy) -> bool:
    """只看浅色圆面。调用方还须核实横幅或奖励标题和文字位置。"""
    if img is None:
        return False
    x, y = xy
    radius, brightness, fraction = CLOSE_FACE
    area = img[max(0, y - radius): y + radius, max(0, x - radius): x + radius]
    # HSV 的亮度就是 BGR 三个通道中的最大值。
    return bool(area.size and (area[:, :, :3].max(axis=2) >= brightness).mean() >= fraction)


def _blocked_close(boxes):
    from agent.production.vision.pages import close_glyph_box
    from agent.production.vision.textnorm import contains_any

    labels = [text.replace(" ", "").replace("　", "") for text, _, _ in boxes]
    if any(mark in text for mark in EXAM_MARKS for text in labels):
        return "考试中由考试处理器决定动作"
    if any(contains_any(text, SCREEN_DANGER) for text in labels):
        return "画面含有购买、放弃或开局确认操作"
    if all(any(term in text for text in labels) for term in ("不合格", "再挑戦")):
        return "再挑战选项仍可用"
    x, y = CLOSE_TAP
    left, top, right, bottom = CLOSE_ZONE
    for label, box in zip(labels, boxes):
        x1, y1, x2, y2 = box[2]
        if x1 - CLOSE_CLEAR <= x <= x2 + CLOSE_CLEAR and y1 - CLOSE_CLEAR <= y <= y2 + CLOSE_CLEAR:
            if not close_glyph_box([box]):
                return f"关闭位置有文字框「{label}」"
        if x1 < right and y1 < bottom and x2 > left and y2 > top and contains_any(label, TARGET_DANGER):
            return f"关闭区域含有危险操作「{label}」"
    if any(hint in text for hint in CHOICE_HINTS for text in labels):
        return "选择仍待处理"
    return None


def check(reply, boxes):
    """只接受本机奖励处理器发出的固定关闭请求，返回判断，实际点击留给调用方。"""
    if not isinstance(reply, dict) or reply.get("action") != "tap_close":
        return {"action": "stop"}, "不支持的关闭请求"
    if reason := _blocked_close(boxes):
        return {"action": "stop"}, reason
    return {"action": "tap_close", "xy": CLOSE_TAP}, None
