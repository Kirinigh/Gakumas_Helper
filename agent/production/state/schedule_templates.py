"""GKH 选行动日程。模板格式和判断语义参照 matto49/hiro-gakumas-hero
df0d2ae9 state/schedule_templates.py、strategy.py (AGPL-3.0-or-later)。
内置选拔和本战动作依据该版 defaults/schedule_templates.json 的 [もりし] 日程。
"""

from __future__ import annotations

import os
import re
import json
import logging
from pathlib import Path
from functools import lru_cache
from dataclasses import field, dataclass

from agent.production import preferences
from agent.production.paths import resource

from . import modes, idol_locks
from .produce import ATTRS, FINALS, SELECTION

logger = logging.getLogger(__name__)
ENV = 'GKH_SCHEDULE_TEMPLATES'
USER_FILE = 'schedule-templates.json'
BUILTIN_PATH = resource('defaults/schedule_templates.json')
VERSION = 1
OPTION_LABEL = {
    'training': '课程', 'class': '授業', 'outing': '外出', 'gift': '差し入れ', 'shop': '相談',
    'special_guidance': '特別指導', 'rest': '休息', 'allowance': '活動支給', 'sales': '営業',
}
OPTIONS = tuple(OPTION_LABEL)
ATTR_OPTIONS = ('training', 'class')
ATTR_ALIASES = {name.lower(): name for name in (*ATTRS, 'main')}
EXECS = ('auto', 'rule', 'hint')
PLANS = ('sense', 'logic', 'anomaly')
_READINGS = {'stamina': '体力', 'stamina_pct': '体力百分比', 'produce_point': 'P 点'}
CONDITIONS = {
    f'{prefix}_{op}': (target, op)
    for prefix, target in (('stamina', 'stamina'), ('stamina_pct', 'stamina_pct'), ('p', 'produce_point'))
    for op in ('lt', 'gte')
}


def scope_of(produce_id: str | None) -> tuple[str, str] | None:
    info = modes.MODES.get(produce_id)
    if info is None:
        return None
    return info.family, {SELECTION: 'qualify', FINALS: 'main'}.get(produce_id, info.difficulty)


_SCOPES = tuple(scope_of(pid) for pid in modes.MODES)
DIFFICULTIES = {family: tuple(d for f, d in _SCOPES if f == family) for family in (modes.HIF, modes.HAJIME, modes.NIA)}


def _mode_key_ok(k):
    group, dot, name = k.partition('.')
    return group in DIFFICULTIES and (not dot or name in DIFFICULTIES[group])


def _identity(value):
    if isinstance(value, str):
        return idol_locks.card_key(value.strip()) or None
    return None


@dataclass(frozen=True)
class Spec:
    option: str
    attr: str | None = None
    sp: bool | None = None

    @property
    def exact(self):
        return self.attr is not None or self.option not in ATTR_OPTIONS

    @property
    def text(self):
        return ':'.join(filter(None, (self.option, self.attr, 'sp' if self.sp else None)))

    def label(self, main=None):
        attr = (main or '主属性') if self.attr == 'main' else self.attr
        return ' '.join(filter(None, (OPTION_LABEL[self.option], attr, 'SP' if self.sp else None)))

    def matches(self, row, main):
        if self.option != row.get('option') or (self.sp and not row.get('sp')):
            return False
        desired = main if self.attr == 'main' else self.attr
        return self.attr is None or (desired is not None and desired == row.get('attr'))


@dataclass(frozen=True)
class Leaf:
    specs: tuple[Spec, ...]
    exec: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class Branch:
    cond: tuple[tuple[str, float | str], ...]
    then: Node
    other: Node
    note: str | None = None


Node = Leaf | Branch


@dataclass(frozen=True)
class Resolved:
    mode: str
    step: int | None
    specs: tuple[Spec, ...]
    exec: str
    auto: bool
    builtin: bool
    layer: str
    file: str
    step_key: str
    note: str | None = None
    branch: str | None = None
    params: dict = field(default_factory=dict)

    @property
    def primary(self):
        return self.specs[0].option if self.specs else None

    @property
    def source(self):
        return '内置' if self.builtin else f'{self.layer}（{Path(self.file).name}）'

    def describe(self, main=None):
        sequence = ' > '.join(choice.label(main) for choice in self.specs) or '交回内置规则'
        detail = '；'.join(filter(None, (self.branch, self.note)))
        return f'{sequence}（{detail}）' if detail else sequence


def pick(res: Resolved, rows: list[dict], legal: list[int], main: str | None) -> tuple[Spec | None, list[int], list[str]]:
    """只在本帧已确认合法的候选中挑选。并列候选留给模式策略处理。"""
    skipped = []
    for action in res.specs:
        matches = [i for i, row in enumerate(rows) if action.matches(row, main)]
        if allowed := [i for i in matches if i in legal]:
            return action, allowed, skipped
        skipped.append(action.label(main) + ('不合法' if matches else '今天没有'))
    return None, [], skipped


def parse_spec(raw) -> Spec:
    if not isinstance(raw, str):
        raise ValueError(f'动作格式错误 {raw!r}')
    option, *qualifiers = [part.strip().lower() for part in raw.split(':')]
    if option not in OPTION_LABEL:
        raise ValueError(f'未知动作 {option!r}')
    attr = sp = None
    for part in qualifiers:
        if part == 'sp' and option == 'training':
            sp = True
        elif attr is None and option in ATTR_OPTIONS and part in ATTR_ALIASES:
            attr = ATTR_ALIASES[part]
        else:
            raise ValueError(f'动作属性错误 {raw!r}')
    return Spec(option, attr, sp)


def parse_entry(raw, where='') -> Node:
    execution = note = None
    if isinstance(raw, dict):
        note = raw.get('note')
        if note is not None and not isinstance(note, str):
            raise ValueError(f'{where} note 必须是文字')
        if 'if' in raw:
            conditions = raw['if']
            if 'then' not in raw or raw.keys() - {'if', 'then', 'else', 'note'} or not isinstance(conditions, dict) or not conditions:
                raise ValueError(f'{where} 条件分支格式错误')
            for key, number in conditions.items():
                ref = isinstance(number, str) and number.startswith('$') and len(number) > 1
                if key not in CONDITIONS or not (ref or type(number) in (int, float)):
                    raise ValueError(f'{where} 条件错误 {key}={number!r}')
            return Branch(tuple(conditions.items()), parse_entry(raw['then'], where), parse_entry(raw.get('else'), where), note)
        execution = raw.get('exec')
        if 'do' not in raw or raw.keys() - {'do', 'note', 'exec'} or execution not in (None, *EXECS):
            raise ValueError(f'{where} 动作条目格式错误')
        raw = raw['do']
    if raw is None or (isinstance(raw, str) and raw.strip().lower() == 'builtin'):
        return Leaf((), execution, note)
    values = raw if isinstance(raw, list) else [raw]
    if not values:
        raise ValueError('动作列表为空')
    return Leaf(tuple(map(parse_spec, values)), execution, note)


@dataclass
class Block:
    exact: dict[int, Node] = field(default_factory=dict)
    ranges: list[tuple[int, int, Node]] = field(default_factory=list)
    star: Node | None = None
    exec: str = 'auto'
    params: dict = field(default_factory=dict)
    note: str | None = None
    source: str | None = None

    def add(self, key, value):
        key = str(key).strip()
        if key == '*':
            self.star = value
        elif key.isdigit() and int(key) > 0:
            self.exact[int(key)] = value
        elif span := re.fullmatch(r'(\d+)\s*-\s*(\d+)', key):
            first, last = map(int, span.groups())
            if not 0 < first <= last:
                raise ValueError('周数范围错误')
            self.ranges.append((first, last, value))
        else:
            raise ValueError('未知周数')

    def node(self, step):
        if step:
            if step in self.exact:
                return self.exact[step], str(step)
            spans = [span for span in self.ranges if span[0] <= step <= span[1]]
            if spans:
                start, end, chosen = min(spans, key=lambda span: span[1] - span[0])
                return chosen, f'{start}-{end}'
        return (self.star, '*') if self.star is not None else None


@dataclass
class TemplateFile:
    path: str
    builtin: bool
    name: str | None = None
    params: dict = field(default_factory=dict)
    blocks: dict[tuple[str, str, str], Block] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def numbers(self, obj, label):
        params = obj.get('params')
        result = {}
        if isinstance(params, dict):
            for key, value in params.items():
                if type(value) in (float, int):
                    result[str(key)] = value
                else:
                    self.warnings.append(f'{label} params.{key} 不是数字')
        elif params is not None:
            self.warnings.append(f'{label} params 格式错误')
        return result

    def register(self, entries, scope='', key=''):
        if not isinstance(entries, dict):
            self.warnings.append(f'{scope}[{key}] 缺少有效的 modes')
            return
        for mode, obj in entries.items():
            mk = str(mode).strip().lower()
            at = f'{scope}[{key}] modes[{mode}]'
            if not _mode_key_ok(mk) or not isinstance(obj, dict):
                self.warnings.append(f'{at} 不认识的模式或格式错误')
                continue
            for unknown in obj.keys() - {'steps', 'exec', 'params', 'note', 'source'}:
                self.warnings.append(f'{at} 未知字段 {unknown}')
            block = Block(params=self.numbers(obj, at))
            self.blocks[scope, key, mk] = block
            for text in ('note', 'source'):
                if isinstance(obj.get(text), str):
                    setattr(block, text, obj[text])
            if obj.get('exec', 'auto') in EXECS:
                block.exec = obj.get('exec', 'auto')
            else:
                self.warnings.append(f'{at} exec 未识别，沿用 auto')
            entries_by_step = obj.get('steps', {})
            if not isinstance(entries_by_step, dict):
                self.warnings.append(f'{at} steps 格式错误')
                continue
            for position, value in entries_by_step.items():
                try:
                    block.add(position, parse_entry(value))
                except ValueError as exc:
                    self.warnings.append(f'{at} steps[{position}] {exc}')


def parse(data, path: str = '', *, builtin: bool = False) -> TemplateFile:
    result = TemplateFile(path or ('builtin' if builtin else '?'), builtin)
    if not isinstance(data, dict) or data.get('version', VERSION) != VERSION:
        result.errors.append('日程格式或版本不支持')
        return result
    if isinstance(data.get('name'), str):
        result.name = data['name']
    result.params = result.numbers(data, '')
    for name in data.keys() - {'version', 'name', 'author', 'description', '$schema', 'modes', 'params', 'plans', 'idols'}:
        result.warnings.append(f'未知日程字段 {name}')
    try:
        result.register(data.get('modes', {}))
        for scope in ('plans', 'idols'):
            group = data.get(scope, {})
            if not isinstance(group, dict):
                result.warnings.append(f'{scope} 格式错误')
                continue
            for name, body in group.items():
                key = _identity(name) if scope == 'idols' else name if name in PLANS else None
                if not key or not isinstance(body, dict):
                    result.warnings.append(f'{scope}[{name}] 无效')
                    continue
                result.register(body.get('modes'), scope, key)
    except RecursionError:
        return TemplateFile(result.path, builtin, errors=['日程嵌套过深'])
    return result


def read_file(path: Path | str, *, builtin=False) -> TemplateFile:
    try:
        return parse(json.loads(Path(path).read_text(encoding='utf-8')), str(path), builtin=builtin)
    except (OSError, ValueError, RecursionError) as exc:
        return TemplateFile(str(path), builtin, errors=[str(exc)])


@dataclass
class Templates:
    files: list[TemplateFile]

    @property
    def user_files(self):
        return [document for document in self.files if not document.builtin]

    @property
    def warnings(self):
        return [f'{Path(file.path).name}：{msg}' for file in self.files for msg in file.warnings]

    @property
    def errors(self):
        return [f'{Path(file.path).name}：{msg}' for file in self.files for msg in file.errors]

    @property
    def needs_plan(self):
        return any(scope == 'plans' for file in self.files for scope, _, _ in file.blocks)

    def layers(self, mode, idol=None, plan=None):
        scope = scope_of(mode)
        if not scope:
            return []
        family, difficulty = scope
        audience = [('', '')]
        if plan:
            audience.append(('plans', plan))
        if identity := _identity(idol):
            character = identity.split('-')[1] if identity.startswith('i_card-') else None
            if character:
                audience.append(('idols', character))
            audience.append(('idols', identity))
        result = []
        for doc in self.files:
            for group, key in audience:
                for match in (family, f'{family}.{difficulty}'):
                    if block := doc.blocks.get((group, key, match)):
                        label = f'{group}.{key} · {match}' if group else match
                        result.append((label, doc, block))
        return result[::-1]

    def parameters(self, layers):
        # 后一个文件的全局值也能覆盖前一个文件的具体值。
        merged = {}
        for doc in self.files:
            merged.update(doc.params)
            for _, source, block in reversed(layers):
                if source is doc:
                    merged.update(block.params)
        return merged


def user_paths() -> list[Path]:
    value = preferences.get(ENV, '').strip()
    if value.lower() in ('off', 'none', '0', 'builtin'):
        return []
    if value:
        return [Path(path).expanduser() for path in value.split(os.pathsep) if path.strip()]
    default = idol_locks._home() / USER_FILE
    return [default] if default.is_file() else []


def _stamp(path):
    try:
        return path, path.stat().st_mtime_ns
    except OSError:
        return path, None


@lru_cache(maxsize=8)
def _load(stamps):
    documents = [read_file(path, builtin=i == 0) for i, (path, _) in enumerate(stamps)]
    templates = Templates(documents)
    for message in templates.errors + templates.warnings:
        logger.warning('日程模板 %s', message)
    return templates


def load(paths: list[Path] | None = None) -> Templates:
    overrides = user_paths() if paths is None else paths
    return _load(tuple(_stamp(Path(path)) for path in (BUILTIN_PATH, *overrides)))


def builtin() -> Templates:
    return load([])


def builtin_table():
    document = builtin().files[0]
    result = {}
    for mode in (SELECTION, FINALS):
        block = document.blocks.get(('', '', '.'.join(scope_of(mode))))
        if block:
            result[mode] = {
                index: node.specs[0].option if isinstance(node, Leaf) and node.specs else None
                for index, node in sorted(block.exact.items())
            }
    return result, float(document.params.get('outing_hp_line', 21))


def _plan_of(idol):
    if idol:
        try:
            from agent.production.brain.guides import idol_traits

            return idol_traits(idol)[0]
        except Exception:
            return None
    return None


def param(name: str, default: float, *, mode=None, idol=None):
    templates = load()
    plan = _plan_of(idol) if templates.needs_plan else None
    return templates.parameters(templates.layers(mode, idol, plan)).get(name, default)


def undefined_refs(node, params):
    missing = set()
    remaining = [node]
    while remaining:
        current = remaining.pop()
        if isinstance(current, Branch):
            remaining.extend((current.then, current.other))
            for _, value in current.cond:
                if isinstance(value, str) and params.get(value[1:]) is None:
                    missing.add(value[1:])
    return sorted(missing)


@lru_cache(maxsize=128)
def _warn_once(text):
    logger.warning('%s', text)


def reset():
    _load.cache_clear()
    _warn_once.cache_clear()


def _eval(node, ctx, params, trail):
    """同一个条件组须先读齐所需字段。即使已有不满足项也不能猜 else。"""
    while isinstance(node, Branch):
        checks = []
        for test, value in node.cond:
            name, op = CONDITIONS[test]
            actual = ctx.get(name)
            limit = params.get(value[1:]) if isinstance(value, str) else value
            if actual is None or limit is None:
                missing = _READINGS[name] if actual is None else f'参数 {value}'
                trail.append(f'条件要的{missing}没有')
                return None
            sign = '<' if op == 'lt' else '≥'
            meets = actual < limit if op == 'lt' else actual >= limit
            checks.append((meets, f'{_READINGS[name]} {actual:g} {sign} {limit:g}'))
        for meets, summary in checks:
            trail.append(summary + (' 成立' if meets else ' 不成立'))
            if not meets:
                node = node.other
                break
        else:
            node = node.then
    return node


def resolve(
    mode: str | None, step: int | None, *, idol: str | None = None, plan: str | None = None,
    stamina: float | None = None, max_stamina: float | None = None, produce_point: float | None = None,
    templates: Templates | None = None,
) -> Resolved | None:
    """无条目返回 None。主动交还规则或读数不足保留命中层，返回空动作集合。"""
    book = templates if templates is not None else load()
    if plan is None and book.needs_plan:
        plan = _plan_of(idol)
    layers = book.layers(mode, idol, plan)
    params = book.parameters(layers)
    for label, doc, block in layers:
        found = block.node(step)
        if found is None:
            continue
        node, step_key = found
        if missing := undefined_refs(node, params):
            refs = '、'.join('$' + name for name in missing)
            _warn_once(f'日程模板 {doc.path} {label} 第 {step} 步缺少 {refs}，跳过此层')
            continue
        trail = []
        pct = 100 * stamina / max_stamina if stamina is not None and max_stamina else None
        context = dict(stamina=stamina, stamina_pct=pct, produce_point=produce_point)
        leaf = _eval(node, context, params, trail) or Leaf((), note='条件判断不了，交回内置')
        execution = leaf.exec or block.exec
        automatic = execution == 'auto'
        if automatic:
            needs_choice = not leaf.specs or any(not action.exact for action in leaf.specs)
            execution = 'hint' if modes.family(mode) == modes.HIF and needs_choice else 'rule'
        note = leaf.note or node.note or (block.note if step_key == '*' else None)
        return Resolved(
            mode, step, leaf.specs, execution, automatic, doc.builtin, label, doc.path, step_key,
            note=note, branch='，'.join(trail) or None, params=params,
        )
    return None
