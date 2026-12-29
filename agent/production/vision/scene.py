# 旧执行接口与页名映射参考 matto49/hiro-gakumas-hero df0d2ae9
# vision/scene.py (AGPL-3.0-or-later)。
"""给会话核验和轮间处理提供单次观察结果。"""
from time import perf_counter_ns
from dataclasses import dataclass

from .classify import classify_scene
from ..devices.active import device


@dataclass
class SceneResult:
    area: str
    scene: str
    elapsed_ms: float


def classify_current() -> SceneResult:
    start = perf_counter_ns()
    image = device.screenshot()
    observed = classify_scene(image)
    # 已进入执行阶段时，二选一由主循环接管，横屏不做竖屏推断。
    scene = {"INITIAL_CHOICE": "IDLE", "LIVE": "unknown"}.get(observed.name, observed.name)
    area = observed.area if scene != "unknown" else "unknown"
    return SceneResult(area, scene, (perf_counter_ns() - start) / 1_000_000)
