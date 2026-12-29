"""DMM 演出期间的进展判定，依据 Hiro df0d2ae9 loop/landscape.py (AGPL-3.0-or-later)。"""

from .game_app import is_landscape


class LandscapeGuard:
    """DMM 不切换宿主窗口。LIVE 时限仍由培育主循环执行。"""

    def __init__(self, *, active: bool = False):
        self.active = active
        self.fullscreen = False

    def in_live(self, img) -> bool:
        if self.fullscreen or is_landscape(img):
            return True
        if img is None:
            return False
        height, width = img.shape[:2]
        # 渲染转场时边缘可能仍有亮色的窗口边框。
        center = img[height // 8 : height * 7 // 8, width // 8 : width * 7 // 8]
        return bool(center.size and center.mean() < 3.0)

    def tick(self, img, texts=None) -> bool:
        """该返回值仅表示本拍是否操作过窗口。在 Maa 始终保留本拍分发。"""
        return False
