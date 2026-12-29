"""一份 Maa 画面及其延迟读取的文字、弹窗。

接口对照 matto49/hiro-gakumas-hero df0d2ae9 runtime/frame.py
（AGPL-3.0-or-later，KAA 派生部分 GPL-3.0）。
"""

from functools import cached_property
from dataclasses import dataclass

import numpy as np

from agent.production.vision.ocr import screen_texts


@dataclass(eq=False)
class Frame:
    img: np.ndarray
    t: float

    @cached_property
    def texts(self):
        return screen_texts(self.img)

    @property
    def boxes(self):
        return [(row.text, row.conf, tuple(row.rect)) for row in self.texts]

    @cached_property
    def has_dialog(self):
        from agent.production.vision.pages import dialog_header

        return dialog_header(self.img) is not None

    @cached_property
    def dialog(self):
        if self.has_dialog:
            from agent.production.vision.pages import read_dialog

            return read_dialog(self.img)
        return None


class Screen:
    def __init__(self, device, clock):
        self.device = device
        self.clock = clock
        self.frame: Frame | None = None

    def shot(self):
        pixels = self.device.screenshot()
        self.frame = Frame(pixels, self.clock())
        return self.frame
