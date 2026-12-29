"""首页资源读数。计数位置参考 matto49/hiro-gakumas-hero df0d2ae9
vision/home_values.py (AGPL-3.0-or-later)。本模块只读取所给图像。
"""

import re

import cv2

TOP = 115


def read_home_values(img):
    from agent.production.vision.ocr import ocr_boxes

    height, width = img.shape[:2]
    if width != 720:
        img = cv2.resize(img, (720, round(720 * height / width)))
    header = ocr_boxes(img[:TOP])
    values = dict(plv=None, ap=None, ap_max=None, jewel=None)
    seen = False
    for raw, _, (left, top, right, bottom) in header:
        label = raw.replace(' ', '')
        x = (left + right) / 2
        if label.upper() in ('PLV', 'PLV.'):
            seen = True
        elif 30 <= x <= 130 and top + bottom >= 140 and label.isdigit():
            values['plv'] = int(label)
        elif 330 <= x <= 510 and (m := re.search(r'(\d{1,3})\s*/\s*(\d{2,3})', label)):
            values.update(ap=int(m[1]), ap_max=int(m[2]))
        elif 540 <= x <= 710 and (m := re.search(r'\d[\d,]*', label)):
            values['jewel'] = int(m[0].replace(',', ''))
    return values if seen else None
