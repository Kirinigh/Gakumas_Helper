"""本地攻略包的读取、条件匹配和编成占比。只读已存在的 v1 文件。

字段、优先级及同流派统计口径参照 matto49/hiro-gakumas-hero
df0d2ae9 brain/guides.py (AGPL-3.0-or-later)。
"""

import os
import json
import math
import logging
from pathlib import Path
from functools import cache, lru_cache
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import field, dataclass

from agent.production import preferences

HIRO_IDOL = 'i_card-shro-3-007'
PLAN_OF = {'ProducePlanType_Plan1': 'sense', 'ProducePlanType_Plan2': 'logic', 'ProducePlanType_Plan3': 'anomaly'}
STYLE_OF_EFFECT = {
    'ProduceExamEffectType_ExamReview': 'review',
    'ProduceExamEffectType_ExamCardPlayAggressive': 'aggressive',
    'ProduceExamEffectType_ExamLessonBuff': 'lesson_buff',
    'ProduceExamEffectType_ExamParameterBuff': 'parameter_buff',
    'ProduceExamEffectType_ExamConcentration': 'concentration',
    'ProduceExamEffectType_ExamFullPower': 'full_power',
}
_RANK = {'live': 1, 'ranking': 2, 'decision': 3, 'guide': 3}
_BY_SCOPE = ('mode', 'difficulty', 'plan', 'style', 'idol_card')
_CAN_AVERAGE = {'formation.support', 'formation.memory', 'formation.main_attr', 'formation.pitem'}
_log = logging.getLogger(__name__)


def norm_idol(idol_card: str | None) -> str | None:
    return idol_card.replace('i_card-skin-', 'i_card-') if idol_card else None


@cache
def idol_spec(idol_card: str | None) -> tuple[str | None, str | None]:
    """编成与选卡共用 GKH 固定主表。只缓存字段，不保留数据库连接。"""
    from agent.production.state.context import catalog

    cid = norm_idol(idol_card)
    if cid:
        try:
            row = catalog().one('IdolCard', cid)
        except (LookupError, ValueError, RuntimeError, OSError):
            pass
        else:
            return row.get('planType'), row.get('examEffectType')
    return None, None


def idol_traits(idol_card: str | None) -> tuple[str | None, str | None]:
    plan, effect = idol_spec(idol_card)
    return PLAN_OF.get(plan), STYLE_OF_EFFECT.get(effect)


@dataclass
class Ctx:
    deck: list[str] | None = None
    p_point: int | None = None
    stamina: int | None = None
    week: int | None = None
    pitems: list[str] | None = None
    next_exam: str | None = None


@dataclass
class Pool:
    support: dict[str, tuple[int | None, int | None]] = field(default_factory=dict)
    others: set[str] = field(default_factory=set)


def eval_when(cond, ctx: Ctx | None) -> bool | None:
    """条件缺少观测时返回未知。复合条件由能确定结果的分支优先。"""
    if not isinstance(cond, dict) or len(cond) != 1:
        return None
    key, arg = next(iter(cond.items()))
    if key == 'not':
        result = eval_when(arg, ctx)
        return not result if result is not None else None
    if key in ('any', 'all'):
        decisive = key == 'any'
        values = {eval_when(term, ctx) for term in arg or ()}
        if decisive in values:
            return decisive
        return None if None in values else not decisive
    if ctx is None:
        return None
    if ctx.deck is not None:
        if key == 'deck_count':
            selected = set(arg.get('ids') or ())
            count = sum(card in selected for card in ctx.deck)
            lower, upper = arg.get('gte'), arg.get('lte')
            return (lower is None or lower <= count) and (upper is None or count <= upper)
        if key in ('deck_has_any', 'deck_has_all'):
            check = any if key == 'deck_has_any' else all
            return check(cid in ctx.deck for cid in arg or ())
        if key == 'deck_size_lte':
            return len(ctx.deck) <= arg
        if key == 'deck_size_gte':
            return len(ctx.deck) >= arg
    if key == 'has_pitem' and ctx.pitems is not None:
        return any(item in ctx.pitems for item in arg or ())
    if key == 'p_point_lt' and ctx.p_point is not None:
        return ctx.p_point < arg
    if key == 'stamina_lt' and ctx.stamina is not None:
        return ctx.stamina < arg
    if key == 'week_gte' and ctx.week is not None:
        return ctx.week >= arg
    if key == 'next_exam' and ctx.next_exam is not None:
        return ctx.next_exam == arg
    return None


def pool_ok(requires, pool: Pool | None) -> bool | None:
    for required in requires:
        if pool is None:
            return None
        spec = required if isinstance(required, dict) else {'id': required}
        cid = spec.get('id')
        if cid in pool.support:
            for value, key in zip(pool.support[cid], ('min_limit', 'min_level')):
                minimum = spec.get(key)
                if minimum is not None and (value is None or value < minimum):
                    return False
        elif cid not in pool.others:
            return False
    return True


class Entry:
    """各决策点共用的索引字段，其余字段保留包内原值。"""

    def __init__(self, raw: dict):
        self.raw = raw
        self.id = raw.get('id') or '?'
        self.scope = raw.get('scope') or {}
        self.content = raw.get('content') or {}
        self.decision = raw.get('decision')
        evidence = raw.get('evidence') or ()
        self.level = max((_RANK.get(e.get('kind'), 0) for e in evidence if e), default=0)
        self.layer = max((n for n, key in enumerate(_BY_SCOPE, 1) if self.scope.get(key) is not None), default=0)


@dataclass
class Hit:
    entry: Entry
    note: str | None = None


@dataclass
class Item:
    id: str
    side: str
    fields: dict
    entry: Entry


def _priority(hit: Hit):
    return hit.entry.level, hit.entry.layer


def select(entries, *, mode, difficulty, idol_card, decision, pool=None, ctx=None, layer=None) -> list[Hit]:
    plan, style = idol_traits(idol_card)
    current = dict(mode=mode, difficulty=difficulty, idol_card=norm_idol(idol_card), plan=plan, style=style, layer=layer)
    hits = []
    for entry in entries:
        scope = entry.scope
        if entry.decision != decision or any(scope.get(key) not in (None, value) for key, value in current.items()):
            continue
        if pool_ok((scope.get('pool') or {}).get('requires') or (), pool) is not True:
            continue
        unless = entry.content.get('unless') or {}
        skip = eval_when(unless.get('when'), ctx)
        if skip is not True:
            hits.append(Hit(entry, unless.get('text') if skip is None else None))
    return sorted(hits, key=_priority, reverse=True)


def merge(hits: list[Hit]) -> list[Item]:
    """先匹配的条目决定同一个 id 的去留，也保留同一条目中的顺序。"""
    chosen = {}
    for hit in hits:
        for side in ('prefer', 'avoid'):
            for raw in hit.entry.content.get(side) or ():
                fields = {'id': raw} if isinstance(raw, str) else dict(raw)
                cid = fields.get('id')
                if cid and cid not in chosen:
                    chosen[cid] = Item(cid, side, fields, hit.entry)
    return list(chosen.values())


def enabled() -> bool:
    return preferences.get('GKH_GUIDES') != '0'


def cache_dir() -> Path:
    # 兼容用户已指定的本地攻略目录和既有公共攻略缓存。此处不创建、不更新文件。

    from agent.production.paths import user_root

    if directory := preferences.get('GKH_GUIDES_DIR'):
        return Path(directory)
    local = user_root() / 'guides'
    old = Path.home() / '.cache' / 'hiro' / 'guides'
    return old if not (local / 'manifest.json').is_file() and (old / 'manifest.json').is_file() else local


@lru_cache(maxsize=8)
def _load_pack(mode: str, root: str) -> tuple[Entry, ...]:
    directory = Path(root)
    try:
        manifest = json.loads((directory / 'manifest.json').read_bytes())
        stem = manifest['packs'][mode]['name']
        if not stem or Path(stem).name != stem:
            return ()
        data = json.loads((directory / f'{stem}.json').read_bytes())
        if int(data.get('schema') or 0) > 1:
            return ()
        return tuple(Entry(row) for row in data.get('entries') or ())
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return ()


_online_hif = ContextVar('online_hif', default=None)


@contextmanager
def hif_snapshot(snapshot):
    token = _online_hif.set(snapshot)
    try:
        yield
    finally:
        _online_hif.reset(token)


def bound_snapshot():
    return _online_hif.get()


def entries(mode: str) -> tuple[Entry, ...]:
    if mode == 'hif' and (snapshot := _online_hif.get()) is not None:
        return snapshot.rows
    return _load_pack(mode, str(cache_dir()))


def style_average(pool_entries, *, mode, difficulty, idol_card, decision) -> Entry | None:
    """同流派每个偶像卡各占一票，未列出的卡贡献 0。样本量只作出处，不能拿来加权。"""
    traits = idol_traits(idol_card)
    style = traits[1]
    if not style:
        return None
    current = norm_idol(idol_card)
    voters = set()
    totals = {}
    samples = 0
    for entry in pool_entries:
        scope = entry.scope
        if entry.decision != decision or entry.raw.get('kind') != 'stat':
            continue
        if scope.get('mode') not in (None, mode) or scope.get('difficulty') not in (None, difficulty):
            continue
        other = scope.get('idol_card')
        if not other or other == current or other in voters or idol_traits(other) != traits:
            continue
        voters.add(other)
        samples += max((int(ev.get('n') or 0) for ev in entry.raw.get('evidence') or ()), default=0)
        shares = {str(row['id']): (row.get('stat') or {}).get('share')
                  for row in entry.content.get('prefer') or () if isinstance(row, dict) and row.get('id')}
        for cid, share in shares.items():
            totals[cid] = totals.get(cid, 0.0) + float(share or 0)
    if not voters:
        return None
    ordered = sorted(totals, key=totals.get, reverse=True)
    items = [dict(id=cid, stat=dict(share=round(totals[cid] / len(voters), 4))) for cid in ordered]
    why = f'这张卡在这个模式没有攻略条目，按同流派（{style}）{len(voters)} 张偶像卡的排行榜占比取平均'
    return Entry(dict(id=f'derived.{mode}.style-{style}.{decision}', kind='derived', decision=decision,
                      scope=dict(mode=mode, style=style), content=dict(prefer=items, avoid=[], why=why),
                      evidence=[dict(kind='ranking', mode=mode, n=samples)]))


def lookup(*, mode, difficulty, idol_card, decision, pool=None, ctx=None, extra=None) -> list[Hit]:
    if not mode or not enabled() or (norm_idol(idol_card) == HIRO_IDOL and os.getenv('GKH_GUIDES_SHRO_007') != '1'):
        return []
    rows = entries(mode) + tuple(extra or ())
    if not rows:
        return []
    query = dict(mode=mode, difficulty=difficulty, idol_card=idol_card, decision=decision)
    hits = select(rows, **query, ctx=ctx, pool=pool)
    if decision in _CAN_AVERAGE and not any(hit.entry.layer == 5 for hit in hits):
        if derived := style_average(rows, **query):
            hits.append(Hit(derived))
            hits.sort(key=_priority, reverse=True)
    return hits


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def ranking_stats(mode, difficulty, idol_card, decision) -> tuple[dict[str, dict], str]:
    """编成只按排行榜数据。培育和校园广的选牌开关不影响排行榜。"""
    if not mode or not enabled() or preferences.get('GKH_PLAN_GUIDES') == '0':
        return {}, ''
    query = dict(mode=mode, difficulty=difficulty, idol_card=idol_card, decision=decision)
    try:
        rows = entries(mode)
        if not rows:
            return {}, ''
        hits = [hit for hit in select(rows, **query) if hit.entry.raw.get('kind') == 'stat']
        source = '排行榜前 100（这张偶像卡）'
        if not hits:
            derived = style_average(rows, **query)
            if derived is None:
                return {}, ''
            hits = [Hit(derived)]
            source = '排行榜前 100（同流派偶像卡的平均）'
        rates = {}
        for item in merge(hits):
            if item.side != 'prefer':
                continue
            fields = dict(item.fields.get('stat') or {})
            if isinstance(fields.get('share'), str):
                try:
                    fields['share'] = float(fields['share'])
                except ValueError:
                    continue
            if _number(fields.get('share')) and fields['share'] > 0:
                rates[item.id] = {k: round(float(v), 4) for k, v in fields.items() if _number(v)}
        return rates, source
    except (AttributeError, LookupError, TypeError, ValueError, OverflowError):
        _log.warning('编成排行榜数据无法读取，沿用估值法。', exc_info=True)
        return {}, ''
