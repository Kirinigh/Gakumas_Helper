"""初和 N.I.A 培育规则索引。

规则数据和引用格式来自 matto49/hiro-gakumas-hero df0d2ae9
defaults/hajime_nia_rules.json、brain/hajime_nia_rules.py (AGPL-3.0-or-later)。
"""

import json
from functools import cache


@cache
def load() -> dict:
    from agent.production.paths import resource

    return json.loads(resource("defaults/hajime_nia_rules.json").read_bytes())


@cache
def rule(rule_id: str) -> dict:
    for row in load()["rules"]:
        if row["id"] == rule_id:
            return row
    raise KeyError(rule_id)


def applies(rule_id: str, family: str | None, difficulty: str | None) -> bool:
    row = rule(rule_id)
    if family not in row["families"]:
        return False
    allowed = row["difficulties"]
    return allowed is None or difficulty in allowed


def cite(rule_id: str) -> str:
    return "{rule} [{source}]".format_map(rule(rule_id))


def guide(family: str | None, difficulty: str | None) -> str:
    """按规则原顺序展示本难度的适用条目。"""
    title = {"hajime": "初", "nia": "N.I.A"}.get(family, family or "")
    if difficulty:
        title += " " + difficulty.upper()
    keys = (row["id"] for row in load()["rules"])
    lines = ("- " + cite(key) for key in keys if applies(key, family, difficulty))
    return f"## {title} 的社区规则\n\n" + "\n".join(lines)
