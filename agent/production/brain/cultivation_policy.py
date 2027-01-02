"""Per-run non-combat strategy selection. No controller, account or economy permissions here."""

from __future__ import annotations

import re
import json
import base64
import unicodedata
from contextlib import nullcontext, contextmanager
from collections import Counter
from contextvars import ContextVar
from dataclasses import replace, dataclass
from collections.abc import Callable

from agent.production import preferences
from agent.strategy_registry import ProviderSpec, PolicyRegistry
from agent.route.battle_policy import CHINAI_PROFILE

from . import flows, guides
from . import deck_value as values

# Match the stable option codes that preview_action_select and the page executor share.
_DAY = {
    '训练': 'training', '訓練': 'training', '课程': 'training', '課程': 'training', 'レッスン': 'training',
    '授业': 'class', '授業': 'class', '外出': 'outing', 'お出かけ': 'outing', '休息': 'rest', '休む': 'rest',
    '咨询': 'shop', '諮詢': 'shop', '相談': 'shop', '差入': 'gift', '差し入れ': 'gift',
    '特别指导': 'special_guidance', '特別指導': 'special_guidance',
}


def _words(value):
    # The gallery terminates entries with ； so that punctuation inside a
    # Japanese title is preserved even if only one card was selected.
    text = value or ''
    parts = text.split('；') if '；' in text else re.split('[,、，>＞]', text)
    return tuple(dict.fromkeys(word.strip() for word in parts if word.strip()))


def _name(value):
    return ''.join(unicodedata.normalize('NFKC', value).split()).rstrip('+')


@dataclass(frozen=True)
class CultivationPolicy:
    key: str
    idol: str | None = None
    route: tuple[str, ...] = ()
    cards: str = 'flow'
    preferred: tuple[str, ...] = ()
    resources: str = 'balanced'
    arena: bool = False
    post_exam_outing: bool = True
    schedule: str = 'auto'
    valuation: str = 'simulate'
    tuned: bool = False
    base_version: str = ''
    days: tuple[tuple[str, str], ...] = ()
    weights: tuple[tuple[str, int], ...] = ()

    @property
    def flow(self):
        # Unknown effects must not be labelled as a confirmed yaruki build.
        from ..state.memory_priority import EFFECT_PROFILE

        return EFFECT_PROFILE.get(flows.exam_effect(self.idol)) if self.idol else None

    @property
    def adaptive(self):
        return self.flow not in (None, 'yaruki')

    @property
    def use_guides(self):
        return self.adaptive and self.cards != 'flow_builtin'

    def describe(self):
        result = dict(preset=self.key, purpose='arena' if self.arena else 'produce', idol=self.idol,
                      flow=self.flow, card_table=self.flow, cards=self.cards,
                      route=list(self.route), preferred=list(self.preferred), resources=self.resources,
                      post_exam_outing=self.post_exam_outing, guides=self.use_guides,
                      schedule=self.schedule, valuation=self.valuation)
        if self.key == 'online':
            package = guides.bound_snapshot()
            result.update(tuned=self.tuned, base_version=self.base_version, days=dict(self.days),
                          weights=dict(self.weights), guide_version=package.version if package else '',
                          guide_source=package.source if package else None)
        return result

    def route_options(self, rows, legal, ps):
        from ..state.produce import SELECTION
        from ..state.knowledge import OUTING_HP_LINE

        if self.days:
            action = dict(self.days).get(f'{ps.mode}/{ps.step}')
            if action and (chosen := [i for i in legal if rows[i].get('option') == action]):
                return chosen
        order = self.route
        if (self.key == 'custom' or (self.tuned and not self.post_exam_outing)) and ps.mode == SELECTION and ps.step in (8, 14):
            if self.post_exam_outing and ps.stamina is not None and ps.stamina < OUTING_HP_LINE:
                order = ('outing', *order)
            elif not self.post_exam_outing:
                # Without the conditional outing, the normal post-exam activity is a gift.
                order = (*order, 'gift')
        for option in order:
            choices = [i for i in legal if rows[i].get('option') == option]
            if choices:
                return choices
        return []

    def preference(self, cid):
        if not self.preferred or not cid:
            return 0
        name = _name(values._base(cid).get('name') or '')
        return len(self.preferred) - self.preferred.index(name) if name in self.preferred else 0

    def weight_override(self, cid):
        return dict(self.weights).get(cid) if self.weights else None

    def weight(self, cid):
        if (override := self.weight_override(cid)) is not None:
            return override
        row = flows.priority(self.idol, cid) if self.adaptive else None
        return int((row or {}).get('weight') or 0)

    def rank(self, cid, copies=0):
        """One shared ordering for known cards. No changes to actual grades or quantities."""
        if not cid or values._is_trouble_card(cid):
            return None
        custom = self.preference(cid)
        if not self.adaptive:
            return (custom, 0, 0, 0, 0) if custom else None
        buff = values._signature_buff(self.idol)
        if not custom and flows.conflicts(cid, buff):
            return None
        loop = cid in flows.loop_parts(self.idol) and not copies
        same = bool(buff and (values._gives_buff(cid, buff) or flows.buff_main(cid, buff)))
        weight = self.weight(cid)
        return custom, loop, weight >= flows.STRONG_WEIGHT, same, weight

    def core(self, cid, copies=0):
        rank = self.rank(cid, copies)
        return rank is not None and not copies and any(rank[:3])

    def upgrade_score(self, cid):
        rank = self.rank(cid)
        if not rank:
            return 0
        custom, loop, strong, _, weight = rank
        return custom + 1 if custom else max(0.5 if loop else 0, weight / 100 if strong else 0)

    def fill_order(self, card_ids, deck):
        from ..state.knowledge import is_once

        copies = Counter(card[0] for card in deck)
        choices = []
        for cid in card_ids:
            rank = self.rank(cid, copies[cid])
            if rank is None:
                continue
            spare = int(not (rank[0] or rank[1] or is_once(cid) is True))
            choices.append((cid, spare, rank))
        choices.sort(key=lambda row: (-row[1], row[2]), reverse=True)
        return [(cid, tier) for cid, tier, _ in choices]


def _custom(settings):
    route = tuple(dict.fromkeys(_DAY[s] for s in _words(settings.get('route_order')) if s in _DAY))
    names = tuple(dict.fromkeys(filter(None, map(_name, _words(settings.get('card_order'))))))
    cards = 'flow_builtin' if settings.get('cards') == 'flow_builtin' else 'flow'
    return CultivationPolicy('custom', route=route, preferred=names,
                             cards=cards, resources=settings.get('resources', 'balanced'),
                             post_exam_outing=settings.get('post_exam_outing') is not False,
                             schedule=settings.get('schedule', 'auto'), valuation=settings.get('valuation', 'simulate'))


def _online(settings):
    """Only explicit edits for this task and idol override the live base."""
    base = CultivationPolicy('online')
    idol = guides.norm_idol(settings.get('idol'))
    if not idol or not settings.get('tuning'):
        return base
    try:
        drafts = json.loads(base64.b64decode(settings['tuning'], validate=True))
        draft = drafts.get(idol) or {}
        if draft.get('active') is not True:
            return base
        days = tuple((k, v) for k, v in draft.get('days', {}).items()
                     if re.fullmatch(r'produce-00[78]/[1-9][0-9]?', k) and v in _DAY.values())
        weights = tuple((k, v) for k, v in draft.get('weights', {}).items()
                        if k.startswith('p_card-') and type(v) is int and 0 <= v <= 100)
        options = {k: draft[k] for k, choices in (
            ('resources', ('balanced', 'recover', 'core')), ('schedule', ('auto', 'builtin')),
            ('valuation', ('simulate', 'rules', 'estimate'))) if draft.get(k) in choices}
        return replace(base, tuned=True, base_version=str(draft.get('version') or ''), days=days, weights=weights,
                       preferred=_custom({'card_order': draft.get('card_order')}).preferred,
                       post_exam_outing=draft.get('post_exam_outing') is not False, **options)
    except (TypeError, ValueError, AttributeError, RecursionError):
        return base


@dataclass(frozen=True)
class CultivationSpec(ProviderSpec):
    activation: Callable | None = None


_HIF = frozenset({'qualify', 'main'})


def _campaign77(**options):
    # Loading the optional actor is deliberately deferred until a campaign
    # actually selects it. Menu registration never imports a model runtime.
    from agent.route.chinai77 import prepare

    return prepare(**options)


def _preset(builder):
    return CultivationSpec({'menu': builder}, _HIF)


_CATALOG = PolicyRegistry('cultivation', {
    'auto': _preset(lambda _: CultivationPolicy('auto')),
    'training': _preset(lambda _: CultivationPolicy('training', route=('training', 'class'))),
    'recommended': _preset(lambda _: CultivationPolicy('recommended', cards='recommended')),
    'custom': _preset(_custom),
    'online': _preset(_online),
    # The paired campaign owns menus and exams together. It must not appear
    # as an independent menu switch on an unrelated character.
    CHINAI_PROFILE: CultivationSpec({'campaign': _campaign77}, _HIF),
})


def register_policy(key, *, menu, label=None, label_hant=None, preflight=None, activation=None):
    """Register a local menu builder. The task supplies settings, never a controller.

    A builder returns an immutable CultivationPolicy. Optional activation(policy)
    is a context manager for resources retained across both HIF segments.
    """
    if activation is not None and not callable(activation):
        raise ValueError('cultivation_policy_registration_invalid')
    return _CATALOG.register(key, CultivationSpec(
        {'menu': menu}, _HIF, label=label, label_hant=label_hant, preflight=preflight, activation=activation))


def describe_policy(key):
    return _CATALOG.describe(key)


def policy_options():
    return tuple(key for key, spec in _CATALOG.options() if 'menu' in spec.providers)


def prepare_campaign(*, full, idol, qualifier, finals, settings):
    """Use the original campaign's pair check for direct, inherited and full entries."""
    for selected in (finals, qualifier):
        spec = describe_policy(selected)
        if spec is not None and (builder := spec.providers.get('campaign')) is not None:
            _CATALOG.prepare(selected)
            return builder(full=full, idol=idol, qualifier=qualifier, finals=finals, settings=settings)
    return None


def build_cultivation_policy(settings, *, idol, arena=False):
    chosen = settings.get('preset') or ('recommended' if settings.get('policy') == 'recommended' else 'auto')
    spec = describe_policy(chosen)
    if spec is None or 'menu' not in spec.providers:
        chosen, spec = 'auto', describe_policy('auto')
    _CATALOG.prepare(chosen)
    # Always bind the actual task identity. No menu can switch the active idol.
    policy = spec.providers['menu'](dict(settings, idol=idol, arena=arena))
    if not isinstance(policy, CultivationPolicy):
        raise ValueError('cultivation_policy_contract_invalid')
    return replace(policy, key=chosen, idol=idol, arena=arena)

_current: ContextVar[CultivationPolicy | None] = ContextVar('cultivation_policy', default=None)


def current() -> CultivationPolicy | None:
    return _current.get()


def active_flow() -> CultivationPolicy | None:
    """The HIF flow profile, outside the dedicated yaruki and unknown-idol paths."""
    policy = current()
    return policy if policy and policy.adaptive else None


def active_deck():
    policy = current()
    return policy if policy and (policy.adaptive or policy.preferred) else None


def fill_enabled(default):
    policy = current()
    return policy.resources != 'core' if policy else default


def recover_first(default):
    policy = current()
    return policy.resources == 'recover' if policy else default


@contextmanager
def bind(policy, *, refresh=True):
    # Rules and support-card data stay available when the user disables estimates.
    # A manual schedule still outranks a template, for the current game only.
    values = {'GKH_SIM': '0' if policy.valuation == 'rules' else '1',
              'GKH_GUIDES': '1', 'GKH_R1_TURN_PROXY': '1' if policy.valuation == 'estimate' else '0'}
    if policy.schedule == 'builtin':
        values['GKH_SCHEDULE_TEMPLATES'] = 'builtin'
    # The same client can start another run after local packs are added or replaced.
    # Drop even a cached miss at the outer boundary, never poll files on each menu.
    if current() is None:
        guides._load_pack.cache_clear()
    package = nullcontext()
    if policy.key == 'online':
        from .guide_updates import bind_online

        values['GKH_GUIDES_FETCH'] = '1'
        package = bind_online(refresh=refresh)
    spec = describe_policy(policy.key)
    with preferences.bind(values), package:
        token = _current.set(policy)
        try:
            with spec.activation(policy) if spec and spec.activation else nullcontext():
                yield policy
        finally:
            _current.reset(token)
