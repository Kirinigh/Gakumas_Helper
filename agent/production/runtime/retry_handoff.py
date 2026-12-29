"""重试由 GKH 的本局考试和结果处理器决定。

接口对照 matto49/hiro-gakumas-hero df0d2ae9 runtime/retry_handoff.py
(AGPL-3.0-or-later)。沿用 GKH 培育路由固定禁止外部接管的设置。
"""


def enabled(env=None) -> bool:
    return False
