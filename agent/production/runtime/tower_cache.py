"""塔的编成、每次挑战的回执和游戏日。保留已有的进程绑定与结算去重。

换日接口对照 matto49/hiro-gakumas-hero df0d2ae9 runtime/tower_cache.py
（AGPL-3.0-or-later）。不按文件修改时间猜测当前编成，不创建另一份进度记录。
"""

from pathlib import Path
from datetime import timezone, timedelta

from agent.live_decision import idol_road_navigation
from agent.production.paths import user_root
from agent.live_decision.idol_road_navigation import TowerAttempts, TowerLoadoutCache

__all__ = ['TowerAttempts', 'TowerLoadoutCache', 'cache_dir', 'game_day']


def cache_dir() -> Path:
    return user_root() / 'idol-road'


def game_day(now=None) -> str:
    """无时区的测试时刻按日本当地时间解释。生产时刻与重放均走既有换日规则。"""
    if now is not None and now.tzinfo is None:
        now = now.replace(tzinfo=timezone(timedelta(hours=9)))
    return idol_road_navigation.tower_game_day(now)
