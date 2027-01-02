"""Local policy declarations shared by production and exam factories.

Providers are installed by trusted Python imports only. Describing a policy never
loads a model or opens a controller. The host, not a registration, owns progress.
"""
from __future__ import annotations

from types import MappingProxyType
from collections import ChainMap
from dataclasses import field, dataclass
from collections.abc import Mapping, Callable


@dataclass(frozen=True)
class ProviderSpec:
    providers: Mapping[str, Callable]
    modes: frozenset[str] = frozenset()
    version: int | None = None
    label: str | None = None
    preflight: Callable | None = None
    label_hant: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, 'providers', MappingProxyType(dict(self.providers)))
        object.__setattr__(self, 'modes', frozenset(self.modes))


class Registration:
    """Usable as a context manager for trials. Otherwise it stays registered."""

    def __init__(self, providers, key, spec):
        self._providers, self.key, self.spec = providers, key, spec

    def __enter__(self):
        return self.spec

    def __exit__(self, *_):
        if self._providers.get(self.key) is self.spec:
            del self._providers[self.key]


# Maa and the command-line tools use both short and fully qualified imports.
# Store each extension once in this canonical module. Factories keep their
# own built-in functions, whose type identity must match their caller.
_extensions = {'battle': {}, 'cultivation': {}}


class PolicyRegistry:
    def __init__(self, family, builtins, *, reserved=()):
        self.family = family
        self.extensions = _extensions[family]
        self.providers = ChainMap(self.extensions, MappingProxyType(builtins))
        self.reserved = frozenset(reserved) | {'recorded', 'inherit', 'default'}

    def _require_available(self, key):
        if (not isinstance(key, str) or not key or key.strip() != key
                or key in self.reserved or key in self.providers):
            raise ValueError(f'{self.family}_policy_id_reserved')

    def register(self, key, spec):
        self._require_available(key)
        if (not spec.providers or not all(map(callable, spec.providers.values()))
                or spec.preflight is not None and not callable(spec.preflight)
                or spec.label_hant is not None and spec.label is None
                or any(s is not None and (not isinstance(s, str) or not s.strip()) for s in (spec.label, spec.label_hant))):
            raise ValueError(f'{self.family}_policy_registration_invalid')
        if self.extensions.setdefault(key, spec) is not spec:
            raise ValueError(f'{self.family}_policy_id_reserved')
        return Registration(self.extensions, key, spec)

    def describe(self, key):
        return self.providers.get(key) if isinstance(key, str) else None

    def prepare(self, key):
        spec = self.describe(key)
        if hook := getattr(spec, 'preflight', None):
            hook()

    def options(self):
        return tuple(self.providers.items())
