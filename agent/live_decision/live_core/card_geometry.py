# SPDX-License-Identifier: AGPL-3.0
# Geometry and SELECT crops from miyu1019/MaaGakumasu fb8fd00cfcab031d9a968888ac2fa48b299b241b
# extensions/hif/agent/hif/action/battle_recognition.py
"""Only card geometry and visual recognition. No controller or tap methods."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from maa.context import Context


class CardGeometry:
    CARD_Y_MIN = 840
    CARD_Y_MAX = 1000
    HIF_PREVIEW_X_TOLERANCE = 45

    def _in_range(self, box: list) -> bool:
        """校验卡牌Y轴坐标，超出范围视为识别异常，不点击。"""
        return self.CARD_Y_MIN <= box[1] <= self.CARD_Y_MAX

    def _hif_card_boxes(self, results: list) -> list:
        """建议是手牌属性；牌框在 cards/suggestions 间切换时不丢掉该牌。"""
        candidates = [(r.box, r.score) for r in results
                      if r.label in ("cards", "suggestions") and r.score >= 0.5 and self._in_range(r.box)
                      and 0 <= r.box[0] < 720 and r.box[2] >= 90
                      and 180 <= r.box[3] <= 330 and r.box[1] + r.box[3] <= 1170]
        kept = []
        for box, score in sorted(candidates, key=lambda item: item[0][2] * item[0][3], reverse=True):
            if not any(self._hif_duplicate_box(box, other) for other, _ in kept):
                kept.append((box, score))
        return sorted(kept, key=lambda item: item[0][0] + item[0][2] // 2)

    def _hif_duplicate_box(self, box: list, other: list) -> bool:
        # 选中牌抬起后会遮住邻牌；只去掉至少半数落在另一框内的重复框/窄条。
        area, other_area = box[2] * box[3], other[2] * other[3]
        iou = self._iou(box, other)
        intersection = iou * (area + other_area) / (1 + iou)
        return intersection >= min(area, other_area) * 0.50

    @staticmethod
    def _hif_geometry(boxes: list) -> tuple:
        return tuple(box[0] + box[2] // 2 for box, _ in boxes)

    @staticmethod
    def _hif_card_is_raised(box) -> bool:
        # A raised card ends above the regular hand row. The recommended
        # card halo may start high but still extends below the ordinary row.
        return box[1] <= 875 and box[1] + box[3] <= 1130

    @staticmethod
    def _hif_has_select(context: Context, image, box: list) -> bool:
        cx = box[0] + box[2] // 2
        # 两个局部裁剪覆盖九张实测样本，避免整条手牌 OCR 与邻卡名字连读。
        for left, top, width, height in ((cx - 70, 1106, 140, 40), (cx - 60, 1110, 120, 35)):
            reco = context.run_recognition("ProduceHIF__ProduceIdentitySelected", image, pipeline_override={
                "ProduceHIF__ProduceIdentitySelected": {"recognition": "OCR", "expected": "SELECT",
                                            "roi": [max(0, left), top, width, height]}})
            if reco and reco.hit:
                return True
        return False

    @staticmethod
    def _iou(a: list, b: list) -> float:
        """两框交集/并集(IOU)。"""
        ax0, ay0, aw, ah = a
        bx0, by0, bw, bh = b
        ax1, ay1 = ax0 + aw, ay0 + ah
        bx1, by1 = bx0 + bw, by0 + bh
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0
