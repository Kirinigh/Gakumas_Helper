"""编成导航内共用的下载和读取预算。

进度文本和计时参照 matto49/hiro-gakumas-hero df0d2ae9
produce/download_wait.py (AGPL-3.0-or-later)。
"""

import re
from dataclasses import dataclass

DOWNLOAD_WORDS = ('ダウンロード中',)
POLL_S, STALL_POLLS, MAX_POLLS = 3., 60, 600
_PROGRESS = re.compile(r'\d{1,3}(?:[.,]\d{1,2})?%')
_LOADING = str.maketrans('', '', ' .…')


def is_download(texts):
    return any(word in line.replace(' ', '') for line in texts for word in DOWNLOAD_WORDS)


def is_loading(texts):
    for line in texts:
        if is_download((line,)) or 'NOWLOADING' in line.upper().translate(_LOADING):
            return True
    return False


def percent(texts):
    lines = [text.replace(' ', '') for text in texts]
    if not is_download(lines):
        return None
    for line in lines:
        if _PROGRESS.fullmatch(line):
            value = float(line[:-1].replace(',', '.'))
            if value <= 100:
                return value
        # 游戏显示两位小数，识别可能丢失小数点。
        if re.fullmatch(r'\d{3,5}%', line) and (digits := int(line[:-1])) <= 10000:
            return digits / 100
    return None


@dataclass
class Budget:
    polls: int = 0
    stall: int = 0
    best: float | None = None

    @property
    def spent(self):
        return self.stall >= STALL_POLLS or self.polls >= MAX_POLLS

    def see(self, p):
        if p is None or self.best is not None and p <= self.best:
            self.stall += 1
        else:
            self.best = p
            self.stall = 0


def wait_out(shoot, read, sleep, img=None, texts=None, budget=None):
    """只观察，读取页上的按钮和底层页面都不能接收点按。"""
    budget = budget if budget is not None else Budget()
    if img is None:
        img = shoot()
    if texts is None:
        texts = read(img)
    if budget.spent or not is_loading(texts):
        return img, texts
    start = percent(texts)
    if start is not None and (budget.best is None or start > budget.best):
        budget.best = start
    while not budget.spent:
        sleep(POLL_S)
        budget.polls += 1
        img = shoot()
        texts = read(img)
        if not is_loading(texts):
            budget.stall = 0
            break
        budget.see(percent(texts))
    return img, texts


def wait_marks(shoot, ocr, marks, *, sleep, tries=8, gap=.8, seen=None):
    budget = Budget()
    for _ in range(tries):
        # 只复用本次拍摄的结果，下一次拍摄可能复用同一块图像缓冲区。
        rows = None

        def read(frame):
            nonlocal rows
            rows = ocr(frame)
            return [row[0] for row in rows]

        image, labels = wait_out(shoot, read, sleep, budget=budget)
        if seen is not None:
            found = seen(image, lambda frame: rows if frame is image else ocr(frame))
        else:
            found = any(mark in label for label in labels for mark in marks)
        if found:
            return True
        sleep(gap)
    return False
