"""Optional local weights. Only an explicit selection resolves these files."""
import os
from pathlib import Path

from .. import hif_gkms_runtime as runtime
from .gkms_continuous_policy import verify_model_output

SHUKI_REVISION = 'c2d1cf3a2053aebf20e9d0650aa00ca75c7c0695'
SHUKI_SHA256 = '3e6d6e97e8a249da23862521f8d7965b0e48396151f515f27319601674220a58'
HN_REVISION = '58127593cbde3c7c538d1ebdec3e639597cffa1e'
HN_SHA256 = '990f23ce1565e1b8c5b655e3c76f210f33806ca1cb8642b93ec0401ab2539583'
HN_MODES = ('produce-001', 'produce-002', 'produce-003', 'produce-004', 'produce-005', 'produce-006')


def _bundle(revision):
    from agent.utils.runtime_paths import resolve_packaged_runtime_path

    return resolve_packaged_runtime_path(Path('.local/task275-exam-models') / revision,
                                         Path('data/hif_fast/exam_models') / revision)


def require_shuki():
    # Hiro's ensure_model also cleans up other tags in its own cache. User
    # cache management and network access have no place in a Maa invocation.
    model = _bundle(SHUKI_REVISION) / 'model/shuki_uinet.onnx'
    runtime._verify_resources(((model, SHUKI_SHA256),))
    return model


def require_hn():
    model = _bundle(HN_REVISION) / 'model/gkms_uinet_2.1hn.onnx'
    runtime._verify_resources(((model, HN_SHA256),))
    return model


def _complete_arch(known, rows):
    """As in MaaGakumasu, infer an absent ID only from an unambiguous plan/effect pair."""
    by_type = {}
    pending = []
    for row in rows:
        card = row.get('id')
        group = row.get('planType'), row.get('examEffectType')
        if not card or not all(group):
            continue
        if card in known:
            by_type.setdefault(group, set()).add(known[card])
        else:
            pending.append((card, group))
    return {**known, **{card: next(iter(by_type[group])) for card, group in pending
                        if len(by_type.get(group, ())) == 1}}


def fill_archetypes(policy, exam):
    """Only the new local model instance may receive missing, already trained classes."""
    from agent.production.bench_bridge import tower as bench_bridge_tower

    idol = exam.get('idol')
    features = getattr(policy, 'f', None)
    if not idol or features is None or features.arch(idol) is not None:
        return
    # The encoders, tensors and vocabularies match. Use the existing master
    # rather than loading a different revision into a live exam.
    rows = bench_bridge_tower.master().rows('IdolCard')
    features._arch = _complete_arch(features._arch, rows)


def _public_turns(session, exam, normal_turns):
    """Merge only absolute, observed cells. A guessed native suffix is not a schedule."""
    from agent.production.search import turn_align as search_turn_align
    from agent.production.bench_bridge import uiobs as bench_bridge_uiobs

    if session.exam.get('lesson'):
        return []
    turn, limit = exam['turn'], exam['limit']
    known = getattr(session.rules, 'public_turn_types', ())
    labels = search_turn_align.align_known_types(known, limit, actual=True)
    numbers = bench_bridge_uiobs.ATTR_TYPE
    cells = [numbers.get(label) for label in labels] if labels else [None] * limit
    seen = session.observed_types[:turn]
    # Hiro's screen_source ignores an inconsistent row on that turn. A second
    # conflicting turn establishes that the whole panel was misaligned.
    conflicts = {i for i, attr in enumerate(seen) if attr and i < limit and cells[i] and cells[i] != attr}
    if turn - 1 in conflicts or len(conflicts) >= 2:
        cells = [None] * limit
    for i, attr in enumerate(seen):
        if attr in (1, 2, 3) and i < limit:
            cells[i] = attr
    # UIObs v2 encodes extra turns via limit, never by extending the colour
    # table with a copy of the last normal turn. Keep unknown gaps in place.
    del cells[normal_turns:]
    return cells


def model_view(session, view, normal_turns):
    return dict(view, exam=dict(view['exam'], types=_public_turns(session, view['exam'], normal_turns)))


def with_start_enchants(view, fired):
    """Hiro keeps spent opening enchants in the network's input, not in active rules."""
    if not fired:
        return view
    existing = {row[0] for row in view['ench']}
    start = [[key, -1, -1] for key in fired if key not in existing]
    return dict(view, ench=start + view['ench'])


def bind_hif_inventory(battle, inventory):
    """Bind the existing Hiro ledger only when its copies agree with the opening hand."""
    from collections import Counter

    screen = battle.live_screen.observation
    ids = battle.deck_ids
    # Rebinding the opener must not inherit a prior inference of completeness.
    battle.unread_formation_cards = None
    battle.loadout.opening_customizations = {}
    observed = battle.opening_base_hand if getattr(battle, 'opening_support_grades', None) else screen.hand
    ledger = battle.session.state
    size = (ledger.produce or {}).get('deck_size')
    if Counter(observed) - Counter(ids):
        # The old estimate and the drawn form may be the same physical
        # card. Do not append a 23rd card to a confirmed 22-card formation.
        battle.deck_ids = ()
        return
    if ('produce.deck_size' in ledger.pending_review or len(ids) != len(inventory)
            or (size is not None and size != len(ids)) or screen.estimated_upgrade_slots):
        return

    # The same shape is already used for verified lesson customizations.
    # Never transfer a branch to another indistinguishable physical copy.
    counts = Counter(ids)
    custom = {}
    for cid, card in zip(ids, inventory, strict=True):
        marks = card.get('customize')
        if not marks:
            if card.get('customized'):
                return
            continue
        if counts[cid] != 1:
            return
        form = card['card_id'], card.get('upgrade') or 0
        try:
            custom[form] = battle.native_rules._opening_customization(*form, marks)
        except ValueError:
            return
    battle.loadout.opening_customizations = custom
    battle.unread_formation_cards = 0


class PublicModel:
    """Keep only the observable schedule and model, never a back-reference to the live host."""

    def __init__(self, session):
        self.model, self.exam = session.model, session.exam
        self.rules, self.observed_types = session.rules, session.observed_types

    def view(self, native, observation):
        return model_view(self, observation, native.limit_turn)

    def __call__(self, native, observation):
        view = self.view(native, observation)
        return verify_model_output(self.model.decide(view), view)


class HifModel(PublicModel):
    def __init__(self, session):
        from agent.production.search import net_search as search_net_search

        super().__init__(session)
        self.fired = search_net_search.fired_at_start(
            [wire for _, wire in self.rules.items], getattr(self.rules, 'start_enchants', ()))

    def view(self, native, observation):
        return with_start_enchants(super().view(native, observation), self.fired)


def bind_model(session):
    """Use the native session's action map, physical slots, receipts and result handling."""
    session.search = HifModel(session)
    return session


class HajimeNiaModel(PublicModel):
    def view(self, native, observation):
        view = super().view(native, observation)
        # The 2.1hn capability sheet specifies a masked additive gauge feature.
        # Do not change its real amount, lifetime, or the visible gauge itself.
        view['status'] = [[row[0], 0., -1] if row[0] == 'full_power_point_add' else row
                          for row in view['status']]
        return view


def bind_hn(session):
    session.search = HajimeNiaModel(session)
    return session


def hn_policy(*, model=None, exam=None):
    from .policy_factory import NativePolicy, _check_version

    if not isinstance(exam, dict) or exam.get('produce') not in HN_MODES:
        raise ValueError('uinet21hn_requires_hajime_or_nia')
    if model is None:
        model = runtime.load_uinet21(require_hn(), model_sha256=HN_SHA256, native_rules=True)
        fill_archetypes(model, exam)
    _check_version(model, 2)
    return NativePolicy(model, 2, open_session_strategy=bind_hn)


def shuki_policy(profile, *, model=None, exam=None):
    from agent.route.battle_policy import DAISHUKI

    from .policy_factory import NativePolicy, _check_version

    if not isinstance(exam, dict) or exam.get('produce') not in ('produce-007', 'produce-008') or exam.get('lesson'):
        raise ValueError('shuki_requires_hif_audition')
    if model is None:
        # Keep the trial local to paired rollouts. Both profiles use the same
        # weights, so selecting by model path would also change single-pass play.
        threads = 8 if profile == DAISHUKI and os.environ.get('GKH_DAISHUKI_THREADS') == '8' else 4
        model = runtime.load_uinet21(require_shuki(), model_sha256=SHUKI_SHA256, native_rules=True, threads=threads)
        fill_archetypes(model, exam)
    _check_version(model, 2)
    if profile == DAISHUKI:
        from .shuki_search import bind_search

        return NativePolicy(model, 2, open_session_strategy=bind_search)
    return NativePolicy(model, 2, open_session_strategy=bind_model)
