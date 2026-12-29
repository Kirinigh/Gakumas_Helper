"""培育事件的效果分解和估分。

数值权重、日文词表与解析边界参考 matto49/hiro-gakumas-hero
df0d2ae9 brain/event_choice.py (AGPL-3.0-or-later)。
"""

import re
import unicodedata

ATTR = {"ボーカル": "Vo", "ダンス": "Da", "ビジュアル": "Vi", "vo": "Vo", "da": "Da", "vi": "Vi"}
_NAMES = dict(Vo="Vo", Da="Da", Vi="Vi", hp="体力", p="P", card="获得卡", drink="获得饮料", upgrade="强化", delete="删卡", trouble="眠気")
KEYS = tuple(_NAMES)
_VALUES = dict(p=1.5, card=30, drink=25, upgrade=30, delete=20, trouble=-40)
# 先取出带符号的属性变化，避免把属性和体力之间的单个 P 当作 P 点。
_NUMERIC = (
    (None, re.compile(r"(ボーカル|ダンス|ビジュアル|vo|da|vi)[^\d+\-｜|、/]{0,6}([+-]\s*\d+)", re.I)),
    ("hp", re.compile(r"体力[^\d+\-｜|、/]{0,4}([+-]\s*\d+)")),
    ("p", re.compile(r"(?:Pポイント|Ppt|P)[^\d+\-｜|、/]{0,3}([+-]\s*\d+)")),
)
_ACTIONS = {
    "card": r"スキルカード.{0,12}(?:獲得|入手)|カード.{0,6}獲得",
    "drink": r"ドリンク.{0,8}(?:獲得|入手)",
    "upgrade": "強化",
    "delete": "削除",
    "trouble": r"トラブル(?!カード以外)|眠気",
}


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").replace("−", "-")


def parse(choice: dict) -> tuple[dict, bool]:
    """未读到说明和确实没有效果分开处理。输出分量及可否据此比较。"""
    text = _norm(f"{choice.get('text') or ''} {choice.get('effect') or ''}").strip()
    values = dict.fromkeys(KEYS, 0)
    understood = not text
    for field, pattern in _NUMERIC:
        found = list(pattern.finditer(text))
        if found:
            understood = True
            for match in found:
                key = field or ATTR[match[1].lower()]
                values[key] += int(match[match.lastindex].replace(" ", ""))
            if field != "p":
                text = pattern.sub(" ", text)
        elif field == "hp" and re.search(r"体力を?回復", text):
            values["hp"] = 1
            understood = True

    for key, pattern in _ACTIONS.items():
        if re.search(pattern, text) or (key == "trouble" and choice.get("trouble")):
            values[key] = 1
            understood = True
    for key in ("hp", "p"):
        if cost := choice.get(f"cost_{key}"):
            values[key] -= abs(int(cost))
            understood = True
    return values, understood and not choice.get("effect_unread")


def _better(a: dict, b: dict) -> tuple[bool, bool]:
    gain = [b[k] - a[k] if k == "trouble" else a[k] - b[k] for k in KEYS]
    return min(gain) >= 0, max(gain) > 0


def dominant(vecs: list[dict]) -> int | None:
    """所有分量均为最优且至少有一项严格领先。并列时沿用画面顺序。"""
    if not vecs or all(v == vecs[0] for v in vecs):
        return None
    best = {k: (min if k == "trouble" else max)(v[k] for v in vecs) for k in KEYS}
    return next((i for i, v in enumerate(vecs) if _better(v, best)[0]), None)


def score(v: dict, *, stamina: int | None, max_stamina: int | None, growth: dict | None, main_attr: str | None) -> float:
    """折成属性点作权衡。体力不足时该项排在所有能支付的项后。"""
    delta, weight = v["hp"], 5
    if max_stamina and stamina is not None:
        if delta < 0 and -delta > stamina:
            return float("-inf")
        if delta > 0:
            delta = min(delta, max_stamina - stamina)
        weight = 8 if stamina * 2 < max_stamina else 3
    params = 0.0
    for key in ("Vo", "Da", "Vi"):
        growth_rate = (growth or {}).get(key, 1000) / 1000
        params += v[key] * (growth_rate * (1.2 if key == main_attr else 1.0))
    return params + (delta * weight + sum(v[key] * value for key, value in _VALUES.items()))


def describe(v: dict) -> str:
    parts = []
    for key, label in _NAMES.items():
        if count := v[key]:
            parts.append(f"{label}×{count}" if key in _ACTIONS else f"{label}{count:+d}")
    return "、".join(parts) or "无变化"
