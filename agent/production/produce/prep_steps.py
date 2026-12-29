"""支援与回忆共用的编成翻页。

位置和确认节拍参考 matto49/hiro-gakumas-hero df0d2ae9
produce/prep_steps.py（AGPL-3.0-or-later，KAA 派生部分 GPL-3.0）。
"""

import re
import time


def set_number(img) -> int | None:
    from agent.production.vision.ocr import screen_texts
    from agent.production.vision.ui_templates import box

    area = box('Produce.BoxSetCountIndicator').xywh
    found = re.search(r'\d+', ''.join(row.text for row in screen_texts(img, area)))
    return int(found[0]) if found else None


def select_set(index: int, *, shoot, tap, sleep=None, clock=time.monotonic) -> bool:
    """按编号差点翻页键。翻完以画面回读为准，不把发送成功当成编成已选。"""
    from agent.production.vision.ui_templates import point

    if sleep is None:
        from agent.production.devices.active import sleep

    def read():
        deadline = clock() + 5
        while (value := set_number(shoot())) is None and clock() < deadline:
            sleep(.2)
        return value

    for _ in range(3):
        current = read()
        if current is None:
            return False
        delta = index - current
        if not delta:
            return True
        arrow = point('Produce.PointProduceNextSet' if delta > 0 else 'Produce.PointProducePrevSet')
        for _ in range(abs(delta)):
            tap(*arrow)
            sleep(.1)
        sleep(.6)
        if read() == index:
            return True
    return False
