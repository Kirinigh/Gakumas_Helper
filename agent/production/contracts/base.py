"""GKH 记录读写，兼容 Hiro df0d2ae9 contracts/base.py 的 1.3 存档格式 (AGPL-3.0-or-later)。"""

import json
import math
from enum import Enum
from types import UnionType, MappingProxyType
from typing import Any, Self, Union, get_args, get_origin, get_type_hints
from functools import cache
from dataclasses import MISSING, fields, is_dataclass

VERSION = '1.3'
OMIT = 'omit_default'
OPTIONAL = MappingProxyType({OMIT: True})


class SchemaError(ValueError):
    """记录无法按指定版本的字段恢复或未通过显式校验。"""


@cache
def _layout(cls):
    hints = get_type_hints(cls)
    return {item.name: hints[item.name] for item in fields(cls)}


def _encode(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return list(map(_encode, value))
    if isinstance(value, float) and math.isnan(value):
        return None
    if is_dataclass(value) and not isinstance(value, type):
        record = {}
        for item in fields(value):
            part = getattr(value, item.name)
            if item.metadata.get(OMIT):
                default = item.default if item.default_factory is MISSING else item.default_factory()
                if part == default:
                    continue
            record[item.name] = _encode(part)
        return record
    return value


def _decode(hint, value, path):
    # 保留 None 和任意业务字段的原值，读档与主动校验是两件事。
    if value is None or hint is Any:
        return value
    origin, args = get_origin(hint), get_args(hint)
    if origin in (Union, UnionType):
        choices = [kind for kind in args if kind is not type(None)]
        if len(choices) == 1:
            return _decode(choices[0], value, path)
        for kind in choices:
            try:
                return _decode(kind, value, path)
            except (ValueError, TypeError):
                pass
        raise SchemaError(f'{path}: 无法按 {hint} 解析 {value!r}')
    if origin in (tuple, list):
        return [_decode(args[0], part, f'{path}[{index}]') for index, part in enumerate(value)]
    if origin is dict:
        return {key: _decode(args[1], part, f'{path}.{key}') for key, part in value.items()}
    if is_dataclass(hint):
        return build(hint, value, path)
    if isinstance(hint, type) and issubclass(hint, Enum):
        return hint(value)
    return value


def build(cls, d: dict, path: str = '$'):
    if not isinstance(d, dict):
        raise SchemaError(f'{path}: 期望对象，得到 {type(d).__name__}')
    layout = _layout(cls)
    extra = d.keys() - layout.keys()
    if extra:
        raise SchemaError(f'{path}: {cls.__name__} 未知字段 {sorted(extra)}')
    return cls(**{key: _decode(layout[key], value, f'{path}.{key}') for key, value in d.items()})


_TYPES = {int: 'integer', str: 'string', float: 'number', bool: 'boolean', type(None): 'null', dict: 'object', list: 'array', tuple: 'array'}
_SCALARS = {name: kind for kind, name in _TYPES.items() if kind is not tuple}
_SCALARS['number'] = (int, float)


def _describe(hint):
    if hint in (Any, object):
        return {}
    if hint in _TYPES:
        return {'type': _TYPES[hint]}
    origin, args = get_origin(hint), get_args(hint)
    if origin in (Union, UnionType):
        branches = [_describe(t) for t in args if t is not type(None)]
        if type(None) in args:
            if len(branches) == 1 and 'type' in branches[0]:
                return {**branches[0], 'type': [branches[0]['type'], 'null']}
            branches.append({'type': 'null'})
        return {'anyOf': branches}
    if origin in (list, tuple):
        return {'type': 'array', 'items': _describe(args[0])}
    if origin is dict:
        return {'type': 'object', 'additionalProperties': _describe(args[1])}
    if is_dataclass(hint):
        return _object_schema(hint)
    if isinstance(hint, type) and issubclass(hint, Enum):
        return {'type': 'string', 'enum': [entry.value for entry in hint]}
    raise TypeError(f'不支持的注解类型：{hint!r}')


def _object_schema(cls):
    properties = {name: _describe(hint) for name, hint in _layout(cls).items()}
    required = [item.name for item in fields(cls) if not item.metadata.get(OMIT)]
    return dict(title=cls.__name__, type='object', properties=properties, required=required, additionalProperties=False)


def schema_for(cls) -> dict:
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', **_object_schema(cls)}


def _matches(value, name):
    return isinstance(value, _SCALARS[name]) and not (name in ('integer', 'number') and isinstance(value, bool))


def check(value, schema: dict, path: str = '$') -> list[str]:
    if 'anyOf' in schema:
        if any(not check(value, branch, path) for branch in schema['anyOf']):
            return []
        return [f'{path}: 不匹配 anyOf 的任何分支']
    kinds = schema.get('type', [])
    if isinstance(kinds, str):
        kinds = [kinds]
    if kinds and not any(_matches(value, kind) for kind in kinds):
        return [f"{path}: 期望 {'/'.join(kinds)}，得到 {type(value).__name__}"]
    errors = []
    if 'enum' in schema and value not in schema['enum']:
        errors.append(f"{path}: {value!r} 不在 {schema['enum']}")
    if isinstance(value, list) and 'items' in schema:
        for index, part in enumerate(value):
            errors.extend(check(part, schema['items'], f'{path}[{index}]'))
    if isinstance(value, dict):
        errors.extend(f'{path}: 缺少字段 {name}' for name in schema.get('required', ()) if name not in value)
        properties = schema.get('properties', {})
        other = schema.get('additionalProperties')
        for name, part in value.items():
            child = properties.get(name, other)
            if child is False:
                errors.append(f'{path}: 未知字段 {name}')
            elif isinstance(child, dict) and child:
                errors.extend(check(part, child, f'{path}.{name}'))
    return errors


class Contract:
    @classmethod
    @cache
    def schema(cls) -> dict:
        return schema_for(cls)

    def to_dict(self) -> dict:
        return _encode(self)

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        return build(cls, d)

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), **{'ensure_ascii': False, **kw})

    @classmethod
    def from_json(cls, s: str | bytes) -> Self:
        return cls.from_dict(json.loads(s))

    def problems(self) -> list[str]:
        return check(self.to_dict(), self.schema())

    def validate(self) -> Self:
        errors = self.problems()
        if errors:
            raise SchemaError(f"{type(self).__name__} 不符合契约：{'；'.join(errors[:10])}")
        return self
