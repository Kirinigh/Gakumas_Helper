"""Maa 截图的坐标系。尺寸、裁切和重截规则对照 matto49/hiro-gakumas-hero
df0d2ae9 的 devices/base.py（AGPL-3.0-or-later，KAA 派生部分 GPL-3.0）。
"""

import time
from typing import Protocol, runtime_checkable
from dataclasses import dataclass

import cv2
import numpy as np

PORTRAIT = 720, 1280
LANDSCAPE = 1280, 720
RESIZE_RETRY_S = .2
RESIZE_SETTLE_S = 3.


class DeviceError(RuntimeError):
    """设备不可用或请求回执不确定。"""


class DeviceGone(DeviceError):
    """连接已丢失。"""


class DeviceUnavailable(DeviceError):
    """当前没有可用的设备、授权或坐标映射。"""


@runtime_checkable
class Device(Protocol):
    """Maa 任务借出的接口。成功输入交回原作业号。"""

    name: str

    def screenshot(self) -> np.ndarray: ...
    def tap(self, x: int, y: int) -> int: ...
    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration: float = .3, *, hold: float = 0.) -> int: ...
    def connect(self) -> None: ...
    def alive(self) -> bool: ...
    def close(self) -> None: ...


def logical_size(width, height):
    return PORTRAIT if width <= height else LANDSCAPE


def crop_box(width, height):
    """返回原图中的有效矩形。常规宽高比优先于横屏居中裁切。"""
    if min(width, height) <= 0:
        return None
    ratio = max(width, height) / min(width, height)
    if abs(ratio - 16 / 9) <= .1:
        return 0, 0, width, height
    if width > height and 1.5 <= ratio <= 1.7:
        rows = round(width * 9 / 16)
        return 0, (height - rows) // 2, width, rows
    return None


def _required_crop(width, height):
    area = crop_box(width, height)
    if area is None:
        cols, rows = logical_size(width, height)
        raise DeviceUnavailable(f'画面尺寸 {width}x{height} 和 9:16 差太多，不能缩放到 {cols}x{rows}')
    return area


def check_aspect(width, height):
    _required_crop(width, height)


@dataclass(slots=True)
class LogicalScreen:
    """MaaFrame 复制本对象后，即使窗口再变化，已有帧仍保留原映射。"""

    native: tuple[int, int] | None = None
    crop: tuple[int, int, int, int] | None = None

    @property
    def orientation(self):
        return 'landscape' if self.native and self.native[0] > self.native[1] else 'portrait'

    def frame(self, image):
        if not isinstance(image, np.ndarray) or image.ndim != 3 or not image.size or image.shape[2] != 3:
            raise DeviceUnavailable(f'截图不是 BGR 三通道图像：{getattr(image, "shape", None)}')
        height, width = image.shape[:2]
        area = _required_crop(width, height)
        left, top, cols, rows = area
        target = logical_size(cols, rows)
        view = image if (cols, rows) == (width, height) else image[top:top + rows, left:left + cols]
        pixels = cv2.resize(view, target) if (cols, rows) != target else np.ascontiguousarray(view)
        self.native, self.crop = (width, height), area
        return pixels

    def to_native(self, x, y):
        if self.native is None:
            raise DeviceUnavailable('还没截过图，不知道原生分辨率')
        left, top, cols, rows = self.crop or (0, 0, *self.native)
        w, h = logical_size(cols, rows)
        px, py = left + round(x * cols / w), top + round(y * rows / h)
        return max(0, min(px, self.native[0] - 1)), max(0, min(py, self.native[1] - 1))


def settled_frame(grab, screen, *, settle_s=None, sleep=None, clock=None):
    """只在转屏的无效宽高比期间重截。Maa 授权、连接及截图失败原样交回。"""
    now = clock or time.monotonic
    until = now() + (RESIZE_SETTLE_S if settle_s is None else settle_s)
    while True:
        image = grab()
        shape = getattr(image, 'shape', ())
        if not shape or len(shape) < 2 or crop_box(shape[1], shape[0]) is not None or now() >= until:
            return screen.frame(image)
        (sleep or time.sleep)(RESIZE_RETRY_S)
