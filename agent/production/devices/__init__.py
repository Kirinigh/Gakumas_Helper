"""培育和考试只借用当前 Maa 任务已有的设备。"""

from . import active
from .base import PORTRAIT, LANDSCAPE, Device, DeviceGone, DeviceError, LogicalScreen, DeviceUnavailable

__all__ = ['active', 'PORTRAIT', 'LANDSCAPE', 'Device', 'DeviceGone', 'DeviceError', 'LogicalScreen', 'DeviceUnavailable']
