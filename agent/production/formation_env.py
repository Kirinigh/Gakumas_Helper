"""GKH 的编成参数，环境变量对应 matto49/hiro-gakumas-hero
df0d2ae9 formation_env.py (AGPL-3.0-or-later)。

开始培育时由宿主传入本局方案，不在这里加载其他客户端的方案文件。
HIF 续局和选卡使用同一份初始技能卡。
"""

import os


def _set_env(name):
    value = os.getenv(name, '').strip()
    if not value or value.lower() == 'auto':
        return value.lower() or None
    try:
        return int(value)
    except ValueError:
        raise ValueError(f'{name} 应为编成号（整数）或 auto，收到 {value!r}') from None


SUPPORT_SET = _set_env('HIRO_SUPPORT_SET')
MEMORY_SET = _set_env('HIRO_MEMORY_SET')
MEMORY_CARDS = tuple(filter(None, map(str.strip, os.getenv('HIRO_MEMORY_CARDS', '').split(','))))
