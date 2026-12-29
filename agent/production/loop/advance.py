"""普通培育过场的空白推进，对照 Hiro df0d2ae9 loop/advance.py (AGPL-3.0-or-later，KAA 派生部分 GPL-3.0)。"""

import time

ADVANCE_TAP = (12, 12)
ADVANCE_EVERY = 0.4
ADVANCE_BURST = 3
EXAM_MARKS = ("残りターン", "ターン目")
BLOCK_WORDS = (
    "購入", "ジュエル", "破棄", "リタイア", "キャンセル", "決定", "使う", "受け取る", "はい", "いいえ", "閉じる",
    "次へ", "終了", "交換", "強化", "削除", "チェンジ", "実行", "リトライ", "タイトルへ", "選択してください", "開始確認",
)


def blocked(texts: list[str]) -> str | None:
    from agent.production.vision.textnorm import contains

    for word in BLOCK_WORDS:
        if any(contains(line, word) for line in texts):
            return word
    return None


def burst(texts, *, shoot, click, sleep=time.sleep, in_live=None, quick=None, header=None, n=ADVANCE_BURST):
    """每次在新画面上核对边界，沿用已绑定的 Maa 派发和等待。"""
    if blocked(texts):
        return 0
    sent = 0
    while sent < n:
        img = shoot()
        if img is None or (in_live and in_live(img)):
            break
        if header and header(img) is not None:
            break
        if quick and quick(img) is not None:
            break
        click(*ADVANCE_TAP)
        sent += 1
        sleep(ADVANCE_EVERY)
    return sent
