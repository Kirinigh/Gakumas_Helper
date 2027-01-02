"""Product callback lifecycle with inert SDK/production endpoints, no Maa/model."""
import sys
import copy
import json
import importlib.util
from types import SimpleNamespace
from pathlib import Path
from dataclasses import dataclass

import pytest

from agent import utils
from agent.route import host
from agent.route import bootstrap as boot
from agent.route import production as real_production
from agent.route import cultivation as real_cultivation
from agent.utils import maa_input, local_data
from agent.route.hif import HifConfig
from agent.route.engine import Outcome, Decision
from agent.route.new_run import _start_candidate
from agent.route.battle_policy import FAST_PROFILE
from agent.route.input_receipt import persist_input_event
from agent.route.cultivation_factory import NativeCultivationTask, CultivationRecordBinding


def configure_product(p, monkeypatch, tmp_path):
    monkeypatch.delenv('GKH_HIF_RESUME_CLI', raising=False)
    monkeypatch.setattr(local_data, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(local_data, 'DEFAULT_RUNTIME_ROOT', tmp_path / '.local/runtime-data')
    p.path, p.runtime_path, maa = boot._product_paths()
    assert maa == tmp_path / 'MaaGakumasu.exe'
    assert p.path == tmp_path / '.local/runtime-data/hif/current-hif-host.json'
    p.runtime_path.mkdir(parents=True)
    for key, row in p.endpoint.items():
        row.update(created_at_100ns=row['pid'] * 100,
                   executable=str(maa if key == 'maa' else tmp_path / ('gakumas.exe' if key == 'game' else key + '.exe')))

    def instance(pid):
        row, = [item for item in p.endpoint.values() if item['pid'] == pid]
        return {key: row[key] for key in ('executable', 'created_at_100ns')}

    monkeypatch.setattr(boot, '_process_instance', instance)
    clock = host.RouteClock('bootstrap-real', lambda: 1000)
    monkeypatch.setattr(host, 'windows_route_clock', lambda: clock)
    task = NativeCultivationTask(p.context, p.argv, expected_maa=maa, runtime=p.runtime_path)
    pid = task.original['game']['pid']
    run_id = 'hif-' + 'a' * 32
    record = _start_candidate(run_id=run_id, game_pid=pid, epoch=clock.epoch, profile=FAST_PROFILE,
        creation_task=task.original, customization_selection=None, start_origin='native_produce')
    task.close()
    record['handoff']['cultivation_start']['status'] = 'complete'
    record['ownership'].update(revision=2, phase='nonbattle')
    record['ledger'] = dict(pending=None, state=dict(revision=10, run_id=run_id))
    record['handoff']['nonbattle_context'] = dict(automatic_cultivation=dict(
        schema_version=1, run_id=run_id, game_pid=pid, clock_epoch=clock.epoch, started_at_ms=10, last_at_ms=800,
        status='running', windows_used=9, max_windows=64, max_elapsed_ms=21600000, process_ids=[30]))
    p.record = record
    p.path.write_text(json.dumps(record), encoding='utf-8')


def retain_successful_dispatch(p, clock, ledger, gate):
    # A new Maa task can resume an issued action only with its original receipt.
    pending = gate.pending
    previous = SimpleNamespace(path=p.path, run_id=p.record['run_id'], game_pid=p.record['ownership']['game_pid'],
        ownership=p.record['ownership'], handoff=p.record['handoff'], clock=clock, ledger=ledger, _active=True,
        hooks=SimpleNamespace(transition_gate=gate), _input_source=None,
        _page=SimpleNamespace(observation=pending.source, frame_ids=('source-a',)))
    event = dict(target_key=pending.target.key, target_kind=pending.target.kind,
        source_revision=pending.source.revision, issued_at_ms=gate.issued_at_ms)
    persist_input_event(previous, event)
    persist_input_event(previous, dict(event, dispatch_attempted=True, success=True, uncertain=False), complete=True)
    p.record = json.loads(p.path.read_bytes())


def test_packaged_bootstrap_requires_its_native_factory(product):
    assert {'_ROOT', '_RUN_ID', '_GAME_PID', '_CLI_FROZEN', '_AcceptanceTaskScope',
            'bind_hif_acceptance_resume'}.isdisjoint(vars(boot))
    p = product
    with pytest.raises(ValueError, match='factory_binding_invalid'):
        boot._TaskScope(p.context, p.argv, p.path)
    binding = p.bind()
    factory = binding.scope._factory
    assert type(factory) is CultivationRecordBinding and type(factory.task) is NativeCultivationTask
    assert factory.task.original == p.record['handoff']['cultivation_start']['creation_task']
    assert factory.plan.additional_ap == 0 and not factory.plan.allocated
    binding.close()
    assert not factory.task.active and p.actions == []


@pytest.mark.parametrize('cli', [False, True])
def test_packaged_maacli_selects_only_the_executable_and_never_grants_engineering_access(product, monkeypatch, cli):
    p = product
    if cli:
        monkeypatch.setenv('GKH_HIF_RESUME_CLI', '1')
    for key in ('GKH_HIF_AUTHORISED_ROUTE_RUN_ID', 'GKH_HIF_AUTHORISED_CULTIVATION_RUN_ID'):
        monkeypatch.setenv(key, p.record['run_id'])
    executable = 'runtimes/win-x64/native/MaaPiCli.exe' if cli else 'MaaGakumasu.exe'
    assert boot._product_paths() == (p.path, p.runtime_path, local_data.PROJECT_ROOT / executable)
    before = p.path.read_bytes()
    p.context.detail.entry = p.argv.node_name = p.argv.custom_action_name = 'HifAcceptance'
    with pytest.raises(ValueError, match='requires the real native Produce callback'):
        p.bind()
    assert p.path.read_bytes() == before and not p.assemblies and not p.actions


@pytest.mark.parametrize('change', ['run', 'owner', 'game', 'policy', 'ap', 'limit', 'ledger', 'budget', 'unproved', 'missing'])
def test_packaged_reentry_preserves_unverified_state_and_never_allocates(product, change):
    p = product
    start = p.record['handoff']['cultivation_start']
    if change == 'run': p.record['run_id'] = 'foreign-run'
    elif change == 'owner': p.record['ownership']['owner'] = 'other'
    elif change == 'game': p.record['ownership']['game_pid'] += 1
    elif change == 'policy': start['policy_profile'] = 'unknown'
    elif change == 'ap': start['ap_cost'] += 1
    elif change == 'limit': start['maximum_cultivations'] += 1
    elif change == 'ledger': p.record['ledger']['state']['run_id'] = 'foreign-run'
    elif change == 'budget': p.record['handoff']['nonbattle_context'].pop('automatic_cultivation')
    elif change == 'unproved': p.endpoint['game']['created_at_100ns'] += 1
    if change == 'missing':
        p.path.unlink()
    else:
        p.path.write_text(json.dumps(p.record), encoding='utf-8')
    before = p.path.read_bytes() if p.path.exists() else None
    with pytest.raises(ValueError):
        p.bind()
    assert (p.path.read_bytes() if p.path.exists() else None) == before
    assert not p.assemblies and not p.actions


@pytest.mark.parametrize('change', ['missing', 'uncertain', 'foreign_frame', 'detached'])
def test_packaged_cross_task_reentry_rejects_unconfirmed_receipt(real_product, change):
    p = real_product
    history = p.record['handoff']['nonbattle_context']
    receipt = history['route_input_receipt']
    if change == 'missing': history.pop('route_input_receipt')
    elif change == 'uncertain': receipt['dispatch_state'] = 'uncertain'
    elif change == 'foreign_frame': receipt['report']['frames'] = []
    else: receipt['report']['route']['input_events'][0]['target_key'] = 'other'
    p.path.write_text(json.dumps(p.record), encoding='utf-8')
    p.context = p.Context(task_id=8)
    p.argv = p.Arg(p.context.detail)
    before = p.path.read_bytes()
    with pytest.raises(ValueError, match='pending route input|persisted route input receipt'):
        p.bind()
    assert p.path.read_bytes() == before and not p.actions and not p.assemblies


@pytest.fixture
def checked_scope(product):
    binding = product.bind()
    product.scope, product.proxy = binding.scope, binding.context
    try:
        yield product
    finally:
        binding.close()


def test_packaged_unknown_budget_stops_before_runtime_or_action(real_product):
    p = real_product
    p.record['handoff']['nonbattle_context']['automatic_cultivation'].pop('clock_epoch')
    p.path.write_text(json.dumps(p.record), encoding='utf-8')
    before = p.path.read_bytes()
    assert p.action.ProduceHifAdvance().run(p.context, p.argv) is False
    reason = json.loads(p.diagnostics[-1])['reason']
    assert reason == 'automatic cultivation budget cannot be refreshed or reconstructed'
    assert not hasattr(p.context, 'gkh_hif_cultivation_runtime')
    assert p.path.read_bytes() == before and not p.actions


REAL_ENDPOINT = boot._endpoint


@pytest.fixture
def product(monkeypatch, tmp_path):
    actions, assemblies, messages = [], [], []

    class SdkContext:
        def __init__(self, task_id=7):
            self.detail = SimpleNamespace(task_id=task_id, entry='Produce', status=SimpleNamespace(running=True))
            self.job = SimpleNamespace(job_id=task_id, status=SimpleNamespace(running=True))
            controller = SimpleNamespace(info=dict(type='win32', hwnd=123, mouse_method=32), cached_image=object(),
                post_click=lambda *a, **kw: actions.append('click'),
                post_swipe=lambda *a, **kw: actions.append('swipe'),
                post_screencap=lambda *a, **kw: actions.append('capture'))
            self.tasker = SimpleNamespace(controller=controller, running=True, stopping=False,
                get_task_detail=lambda task_id: self.detail if task_id == self.detail.task_id else None)

        def get_task_job(self):
            return self.job

        def run_action(self, *args, **kwargs):
            actions.append('action')

        def run_recognition(self, *args, **kwargs):
            actions.append('recognition')

        run_recognition_direct = run_recognition

    @dataclass
    class RunArg:
        task_detail: object
        node_name: str = boot._ENTRY
        custom_action_name: str = boot._ACTION
        custom_action_param: str = '{"schema_version":1,"mode":"advance","preset":"hif-main-current-v1"}'

    class CustomAction:
        pass
    CustomAction.RunArg = RunArg
    monkeypatch.setitem(sys.modules, 'maa.context', SimpleNamespace(Context=SdkContext))
    monkeypatch.setitem(sys.modules, 'maa.custom_action', SimpleNamespace(CustomAction=CustomAction))
    monkeypatch.setitem(sys.modules, 'maa.agent.agent_server', SimpleNamespace(
        AgentServer=SimpleNamespace(custom_action=lambda name: lambda cls: cls)))
    from produce_action_stub import load_produce_module
    logger = SimpleNamespace(info=messages.append, error=messages.append)
    diagnostics = []
    produce = load_produce_module()
    monkeypatch.setattr(produce, 'logger', logger)
    monkeypatch.setattr(produce, 'log_diagnostic', diagnostics.append)
    monkeypatch.setitem(sys.modules, '_product_hif.produce', produce)
    # The real runtime imports more utils submodules lazily during its budget checks.
    monkeypatch.setattr(utils, 'logger', logger)
    monkeypatch.setattr(utils, 'log_diagnostic', diagnostics.append)
    endpoint = dict(game=dict(pid=10, integrity_rid=0x3000, observed_client_size=(479, 852)),
        maa=dict(pid=20, integrity_rid=0x3000), agent=dict(pid=30, integrity_rid=0x3000),
        input_child_1=dict(pid=40, integrity_rid=0x3000))
    monkeypatch.setattr(boot, '_endpoint', lambda context, **kwargs: copy.deepcopy(endpoint))

    class Runtime:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.bound = None
            self.report = {'status': 'STOP', 'input_count': 0}

        def run(self, config):
            assert all(self.kwargs[name]() for name in ('authorise_capture', 'authorise_input', 'authorise_battle'))
            assert config == HifConfig(mode='advance')
            return Decision(Outcome.STOP, 'synthetic_runtime_finished')

    monkeypatch.setitem(sys.modules, 'agent.route.cultivation', SimpleNamespace(HifCultivationRuntime=Runtime,
        _budget_container=real_cultivation._budget_container))

    def bind_nonbattle(context, **kwargs):
        assemblies.append((context, kwargs))
        return context
    monkeypatch.setitem(sys.modules, 'agent.route.production', SimpleNamespace(bind_hif_nonbattle_runtime=bind_nonbattle))
    spec = importlib.util.spec_from_file_location('_product_hif.action', Path(__file__).resolve().parents[1] / 'agent/custom/action/hif.py')
    action = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(action)
    context = SdkContext()
    p = SimpleNamespace(context=context, argv=RunArg(context.detail), actions=actions, assemblies=assemblies, messages=messages,
        endpoint=endpoint, Runtime=Runtime, Context=SdkContext, Arg=RunArg, action=action, diagnostics=diagnostics)
    p.bind = lambda: bind(p)
    configure_product(p, monkeypatch, tmp_path)
    return p


def bind(p):
    return boot.bind_hif_product_resume(p.context, p.argv, HifConfig(mode='advance'))


def test_normal_native_action_assembles_existing_run_then_revokes_all_grants(product):
    p = product
    before = p.path.read_bytes()
    assert p.action.ProduceHifAdvance().run(p.context, p.argv) is False
    assert len(p.assemblies) == 1
    bound, args = p.assemblies[0]
    runtime = bound.gkh_hif_cultivation_runtime
    assert runtime.bound is bound and runtime.kwargs['context'] is bound
    assert args['path'] == p.path and runtime.kwargs['runtime'] == p.runtime_path
    assert args['run_id'] == p.record['run_id'] and args['game_pid'] == p.record['ownership']['game_pid']
    assert 'approved_budget_migration' not in runtime.kwargs and 'new_verified_run' not in args
    assert all(runtime.kwargs[key]() is False for key in ('authorise_capture', 'authorise_input', 'authorise_battle'))
    assert p.path.read_bytes() == before and p.actions == []


@pytest.mark.parametrize('mode', ['off', 'observe'])
def test_off_and_observe_never_create_scope(product, monkeypatch, mode):
    monkeypatch.setattr(boot, '_product_paths', lambda: pytest.fail('disabled mode inspected storage'))
    assert boot.bind_hif_product_resume(product.context, product.argv, HifConfig(mode=mode)) is None
    assert product.assemblies == []


@pytest.mark.parametrize('field', ['path', 'runtime', 'run_id', 'authorise_input', 'battle', 'ap', 'approved_budget_migration'])
def test_task_json_cannot_create_or_expand_grants(product, field):
    p = product
    p.argv.custom_action_param = json.dumps(dict(mode='advance', **{field: True}))
    before = p.path.read_bytes()
    p.action.ProduceHifAdvance().run(p.context, p.argv)
    assert p.assemblies == [] and p.actions == [] and p.path.read_bytes() == before


@pytest.mark.parametrize('change', ['job_id', 'entry', 'node', 'action', 'status', 'fake_context', 'fake_arg'])
def test_wrong_sdk_identity_cannot_bind(product, change):
    p = product
    if change == 'job_id': p.context.job.job_id += 1
    elif change == 'entry': p.context.detail.entry = 'OtherTask'
    elif change == 'node': p.argv.node_name = 'OtherNode'
    elif change == 'action': p.argv.custom_action_name = 'OtherAction'
    elif change == 'status': p.context.detail.status.running = False
    elif change == 'fake_context': p.context = SimpleNamespace(**vars(p.context), get_task_job=lambda: p.context.job)
    else: p.argv = SimpleNamespace(**vars(p.argv))
    with pytest.raises(ValueError):
        bind(p)
    assert p.assemblies == [] and p.actions == []


@pytest.mark.parametrize('missing', [None, 'gkms_uinet.onnx', 'ProduceExamBattleConfig.json'])
def test_product_callback_allocates_a_clean_hif_run_once(product, monkeypatch, tmp_path, missing):
    from shutil import copy2

    from agent.route import cultivation_factory
    from agent.utils import runtime_paths
    from agent.live_decision import hif_gkms_runtime

    factory = SimpleNamespace(**vars(cultivation_factory))
    monkeypatch.delattr(factory, 'completed_native_task_for_next_run', raising=False)
    monkeypatch.setattr(sys.modules['agent.route'], 'cultivation_factory', factory)
    monkeypatch.setitem(sys.modules, 'agent.route.cultivation_factory', factory)
    monkeypatch.setitem(sys.modules, 'agent.utils.runtime_paths', runtime_paths)

    runtime = tmp_path / 'clean-install' / '.local' / 'runtime-data' / 'hif'
    path = runtime / 'current-hif-host.json'
    maa = tmp_path / 'clean-install' / 'MaaGakumasu.exe'
    monkeypatch.setattr(boot, '_product_paths', lambda: (path, runtime, maa))
    monkeypatch.setattr(factory, 'completed_terminal_report',
                        lambda *_: pytest.fail('first use loaded a prior game'))
    endpoints = {kind: dict(row, created_at_100ns=row['pid'] * 100,
                             executable=str(maa) if kind == 'maa' else str(runtime / f'{kind}.exe'))
                 for kind, row in product.endpoint.items()}

    def endpoint(_, *, expected_maa=None, **_ignored):
        assert expected_maa == maa
        return copy.deepcopy(endpoints)

    monkeypatch.setattr(boot, '_endpoint', endpoint)
    monkeypatch.setattr(boot, '_instance_endpoint', lambda result: result)
    config = HifConfig(mode='advance', battle_policy='fast')

    if missing == 'gkms_uinet.onnx':
        original = runtime_paths.resolve_packaged_runtime_path
        monkeypatch.setattr(runtime_paths, 'resolve_packaged_runtime_path', lambda source, installed:
            tmp_path / missing if installed.name == missing else original(source, installed))
    elif missing:
        master = tmp_path / 'fast-master'
        master.mkdir()
        for file in hif_gkms_runtime._master_path().glob('*.json'):
            if file.name != missing:
                copy2(file, master / file.name)
        monkeypatch.setattr(hif_gkms_runtime, '_master_path', lambda: master)
    if missing:
        error = ('fast_runtime_frozen_resource_missing:gkms_uinet.onnx' if missing == 'gkms_uinet.onnx'
                 else 'battle_identity_master_missing:ProduceExamBattleConfig')
        with pytest.raises(ValueError, match=error):
            boot.bind_hif_product_resume(product.context, product.argv, config)
        assert not path.exists() and product.assemblies == [] and product.actions == []
        return

    first = boot.bind_hif_product_resume(product.context, product.argv, config)
    saved = path.read_bytes()
    record = json.loads(saved)
    assert record['handoff']['cultivation_start']['start_origin'] == 'native_produce'
    assert record['handoff']['cultivation_start']['maximum_cultivations'] == 1
    assert record['handoff']['cultivation_start']['status'] == 'available'
    assert first.runtime.kwargs['runtime'] == runtime
    first.close()

    second = boot.bind_hif_product_resume(product.context, product.argv, config)
    assert second.scope.run_id == record['run_id']
    assert path.read_bytes() == saved
    assert product.actions == []
    second.close()


@pytest.mark.parametrize('change', ['stop', 'done', 'task_changed', 'controller_changed', 'process_changed', 'missing_game'])
def test_live_revocation_blocks_callbacks_and_actual_sdk_dispatch(product, monkeypatch, change):
    p = product
    binding = bind(p)
    before = p.path.read_bytes()
    if change == 'stop': p.context.tasker.stopping = True
    elif change == 'done': p.context.job.status.running = False
    elif change == 'task_changed': p.context.job.job_id += 1
    elif change == 'controller_changed': p.context.tasker.controller.info['hwnd'] += 1
    elif change == 'process_changed': p.endpoint['agent']['pid'] += 1
    else:
        def gone(context, **kwargs): raise OSError('game process no longer exists')
        monkeypatch.setattr(boot, '_endpoint', gone)
    assert all(fn() is False for fn in (binding.scope.authorise_capture,
        binding.scope.authorise_input, binding.scope.authorise_battle))
    with pytest.raises(ValueError):
        binding.context.tasker.controller.post_click(10, 20)
    with pytest.raises(ValueError):
        binding.context.run_action('click')
    assert p.actions == [] and p.path.read_bytes() == before


def test_each_permission_is_independent_and_cannot_use_other_grant(product):
    binding = bind(product)
    binding.scope.permissions = frozenset(('capture',))
    assert binding.scope.authorise_capture() is True
    assert binding.scope.authorise_input() is False and binding.scope.authorise_battle() is False
    with pytest.raises(ValueError): binding.context.tasker.controller.post_click(1, 1)
    assert product.actions == []


@pytest.mark.parametrize('when', ['before_binding', 'after_binding'])
def test_current_endpoint_cannot_adopt_a_different_game_process(product, when):
    p = product
    before = p.path.read_bytes()
    binding = bind(p) if when == 'after_binding' else None
    p.endpoint['game']['pid'] += 1
    if binding is None:
        reason = 'current_save_proof_required'
        with pytest.raises(ValueError, match=reason):
            bind(p)
        assert p.assemblies == []
    else:
        with pytest.raises(ValueError, match='input_endpoint_changed'):
            binding.context.tasker.controller.post_click(1, 2)
        assert binding.scope.authorise_capture() is False
        assert binding.scope.authorise_battle() is False
    assert p.path.read_bytes() == before and p.actions == []


def test_runtime_error_still_revokes_retained_callbacks(product, monkeypatch):
    def fail(self, config): raise ValueError('runtime failure')
    monkeypatch.setattr(product.Runtime, 'run', fail)
    product.action.ProduceHifAdvance().run(product.context, product.argv)
    bound = product.assemblies[0][0]
    runtime = bound.gkh_hif_cultivation_runtime
    assert all(runtime.kwargs[key]() is False for key in ('authorise_capture', 'authorise_input', 'authorise_battle'))
    assert product.actions == []


def test_sdk_input_forwarding_uses_only_existing_controller(product):
    binding = bind(product)
    controller = binding.context.tasker.controller
    controller.post_screencap()
    controller.post_click(1, 2)
    controller.post_swipe(1, 2, 3, 4, 100)
    binding.context.run_recognition('image', object())
    binding.context.run_action('click')
    assert product.actions == ['capture', 'click', 'swipe', 'recognition', 'action']
    with pytest.raises(ValueError): binding.context.tasker.post_task('Produce')
    with pytest.raises(ValueError): binding.context.run_task('Produce')
    with pytest.raises(ValueError): controller.post_key('X')
    binding.close()


@pytest.mark.parametrize('row', ['maa', 'agent', 'input_child_1', 'game'])
def test_every_real_input_endpoint_must_be_high(product, monkeypatch, tmp_path, row):
    import ctypes

    p = product
    exe = tmp_path / 'MaaGakumasu.exe'
    exe.touch()
    p.endpoint['maa']['executable'] = str(exe)

    class GetRect:
        def __call__(self, hwnd, target):
            target._obj.right, target._obj.bottom = 479, 852
            return 1

    monkeypatch.setattr(ctypes, 'WinDLL', lambda *a, **kw: SimpleNamespace(GetClientRect=GetRect()), raising=False)
    monkeypatch.setattr(maa_input, 'verify_maa_input_endpoints', lambda *a, **kw: copy.deepcopy(p.endpoint))
    monkeypatch.setattr(boot, '_endpoint', REAL_ENDPOINT)
    scope = bind(p).scope
    assert scope.capture_endpoint()['game']['pid'] == p.record['ownership']['game_pid']
    p.endpoint[row]['integrity_rid'] = 0x2000
    with pytest.raises(ValueError, match='input_endpoint_changed'):
        scope.capture_endpoint()
    assert scope.active is False and p.actions == []


def test_valid_battle_handoff_reentry_keeps_the_same_owner_and_scope(product):
    p = product
    p.record['ownership'].update(owner='task275', phase='battle', revision=3)
    p.record['handoff'] = dict(to_owner='task275', handoff_id='invented-handoff',
        policy_profile='hif-gkms-fast-trial-v1', idol=boot.SUPPORTED_IDOL, plan='sense', nonbattle_context=p.record['handoff'])
    p.path.write_text(json.dumps(p.record), encoding='utf-8')
    before = p.path.read_bytes()
    binding = bind(p)
    assert binding.scope.authorise_battle() is True
    binding.scope.permissions = frozenset(('capture', 'input'))
    with pytest.raises(ValueError): binding.context.tasker.controller.post_click(1, 2)
    assert p.actions == [] and p.path.read_bytes() == before
    binding.close()


@pytest.fixture
def real_product(product, monkeypatch):
    """Real binder/runtime/catalog/checkpoints; only OS/SDK and time are inert."""
    from agent.route import host as host_module
    from agent.route.host import RouteClock
    from agent.route.engine import Target, Proposal, Observation, TransitionGate
    from agent.route.ledger import HifLedger, CardInstance, LedgerEffect, HifLedgerState
    from agent.route.checkpoint import transition_checkpoint
    from agent.live_decision.catalog import SkillCardFeatureCatalog

    p = product
    monkeypatch.setitem(sys.modules, 'agent.route.production', real_production)
    monkeypatch.setitem(sys.modules, 'agent.route.cultivation', real_cultivation)
    monkeypatch.setattr(maa_input, 'verify_maa_input_endpoints', lambda *a, **kw: copy.deepcopy(p.endpoint))
    clock = RouteClock('bootstrap-real', lambda: 1000)
    monkeypatch.setattr(real_production, 'windows_route_clock', lambda: clock)
    monkeypatch.setattr(host_module, 'windows_route_clock', lambda: clock)
    catalog = SkillCardFeatureCatalog.load('assets/data/skill_cards.csv')
    state = HifLedgerState(p.record['run_id'], 10, 3, 'outing',
        (CardInstance('first-card', '111', True),), 1, (), 0, 200, 40, 42, ())
    ledger = HifLedger(state, card_catalog=catalog, drink_ids=())
    target = Target('outing', 'outing', available=True)
    seen = Observation(p.record['run_id'], 900, 'outing', 'day3', 3, boot.SUPPORTED_IDOL,
        'sense', 0, 1, 'HIF', (target,))
    gate = TransitionGate()
    gate.mark_issued(Proposal(target, seen, 'existing choice', ('event_choice',)), 900)
    ledger = ledger.prepare(LedgerEffect('already-submitted', target.key, stamina_delta=1),
        frame_ids=('source-a',))
    p.record.update(transition=transition_checkpoint(gate, clock.epoch), ledger=ledger.record())
    retain_successful_dispatch(p, clock, ledger, gate)
    p.context.tasker.controller.set_screenshot_target_long_side = lambda size: size == 1280
    return p


def test_real_assembly_and_cold_reentry_preserve_pending_budget_and_object_links(real_product):
    p = real_product
    before = p.path.read_bytes()
    first = bind(p)
    for binding in (first,):
        runtime, bound = binding.runtime, binding.context
        host, producer = bound.gkh_hif_route_host, bound.gkh_hif_route_producer
        assert type(runtime) is real_cultivation.HifCultivationRuntime
        assert type(producer) is real_production.HifRecoveryProducer
        assert runtime.bound is bound and bound.gkh_hif_cultivation_runtime is runtime
        assert producer.host is host and producer.context is bound
        assert host.path == runtime.path == p.path and runtime.runtime == p.runtime_path
        assert host.ledger.pending.effect.transaction_id == 'already-submitted'
        assert host.hooks.transition_gate.issued_at_ms == 900
        assert runtime.approved_budget_migration is None and runtime.battle_service is None
    first.close()
    p.context = p.Context(task_id=8)
    p.context.tasker.controller.set_screenshot_target_long_side = lambda size: size == 1280
    p.argv = p.Arg(p.context.detail)
    second = bind(p)
    assert second.runtime is not first.runtime
    assert second.context.gkh_hif_route_host.ledger.record() == first.context.gkh_hif_route_host.ledger.record()
    assert second.context.gkh_hif_route_host.hooks.transition_gate.pending == first.context.gkh_hif_route_host.hooks.transition_gate.pending
    assert first.scope.authorise_capture() is False and second.scope.authorise_capture() is True
    assert p.path.read_bytes() == before and p.actions == [] and p.assemblies == []
    second.close()
    assert all(callback() is False for callback in (
        second.runtime.authorise_capture, second.runtime.authorise_input, second.runtime.authorise_battle))


@pytest.mark.parametrize('failure', [None, 'open', 'path', 'times', 'empty_path', 'zero_time'])
def test_process_instance_uses_normal_metadata_or_stops_without_fallback(monkeypatch, failure):
    import ctypes

    calls = []

    class Function:
        def __init__(self, body): self.body = body
        def __call__(self, *args): return self.body(*args)

    def open_process(access, inherit, pid):
        assert (access, inherit, pid) == (0x1000, False, 123)
        calls.append('open')
        return 0 if failure == 'open' else 456

    def query_path(handle, flags, path, length):
        assert handle == 456 and flags == 0
        calls.append('path')
        path.value = '' if failure == 'empty_path' else 'Game/gakumas.exe'
        return failure != 'path'

    def query_times(handle, created, *rest):
        assert handle == 456
        calls.append('times')
        if failure != 'zero_time':
            created._obj.dwHighDateTime, created._obj.dwLowDateTime = 1, 5
        return failure != 'times'

    kernel = SimpleNamespace(OpenProcess=Function(open_process), QueryFullProcessImageNameW=Function(query_path),
        GetProcessTimes=Function(query_times), CloseHandle=Function(lambda handle: calls.append('close')))
    monkeypatch.setattr(ctypes, 'WinDLL', lambda *args, **kwargs: kernel, raising=False)
    if failure is None:
        assert boot._process_instance(123) == dict(executable='Game/gakumas.exe', created_at_100ns=(1 << 32) + 5)
    else:
        with pytest.raises(ValueError, match='process_metadata_'):
            boot._process_instance(123)
    assert calls.count('open') == 1
    assert calls.count('close') == (0 if failure == 'open' else 1)


@pytest.mark.parametrize('case', ['success', 'stale_after_scope', 'not_true', 'missing', 'stopped', 'sdk_error'])
def test_route_final_guard_runs_after_fresh_scope_but_before_sdk(product, monkeypatch, case):
    from agent.route.maa_bridge import RouteInputNotDispatched

    p = product
    order, now = [], [900]
    # Factory scopes recheck both the immediate endpoint and native creation task.
    checks = ['fresh_endpoint', 'native_task']
    arguments = ('ProduceHifAdvanceClick',)
    overrides = dict(pipeline_override={arguments[0]: dict(action='Click', target=[10, 20, 30, 40])})

    def endpoint(context, **kwargs):
        order.append('fresh_endpoint' if kwargs.get('controller_info') else 'native_task')
        if len(order) == len(checks):
            now[0] += 101 if case == 'stale_after_scope' else 100
        return copy.deepcopy(p.endpoint)

    def validate(args, kwargs):
        order.append('validate')
        assert args == arguments and kwargs == overrides
        assert order == [*checks, 'validate']
        if now[0] > 1000:
            raise ValueError('inert_original_frames_expired_during_scope_check')
        return {} if case == 'not_true' else True

    def sdk(*args, **kwargs):
        order.append('sdk')
        p.actions.append('action')
        if case == 'sdk_error':
            raise RuntimeError('SDK dispatch outcome unknown')
        return SimpleNamespace(success=True)

    monkeypatch.setattr(boot, '_endpoint', endpoint)
    # NativeCultivationTask captures its endpoint reader when it is constructed.
    binding = bind(p)
    order.clear()
    now[0] = 900
    p.context.run_action = sdk
    if case != 'missing':
        p.context.gkh_hif_route_host = SimpleNamespace(validate_dispatch=validate)
    if case == 'stopped':
        p.context.tasker.stopping = True
    if case == 'success':
        assert binding.context.run_action(*arguments, **overrides).success is True
        assert order == [*checks, 'validate', 'sdk']
    elif case == 'sdk_error':
        with pytest.raises(RuntimeError, match='outcome unknown'):
            binding.context.run_action(*arguments, **overrides)
        assert order == [*checks, 'validate', 'sdk']
        assert binding.scope.active is True and p.actions == ['action']
    else:
        with pytest.raises(RouteInputNotDispatched):
            binding.context.run_action(*arguments, **overrides)
        if case == 'stale_after_scope':
            assert binding.scope.reason == 'inert_original_frames_expired_during_scope_check'
        assert binding.scope.active is False and 'sdk' not in order and p.actions == []
    binding.close()


@pytest.mark.parametrize('outer', ['scope', 'adapter'])
def test_guarded_capture_preserves_both_wrapper_orders_and_frame_time(product, monkeypatch, outer):
    import numpy as np

    from agent.live_decision import hif_capture_adapter as capture
    from agent.production.devices import base as geometry

    p = product
    reads, guards = [], []
    raw_image = np.zeros((1280, 718, 3), dtype=np.uint8)
    # Inject the padded screen at the current capture adapter's geometry boundary.
    frames = []

    class Screen:
        def frame(self, image):
            assert image is raw_image
            frames.append(geometry.__name__)
            return np.pad(image, ((0, 0), (1, 1), (0, 0)))

    monkeypatch.setattr(geometry, 'LogicalScreen', Screen)
    job = SimpleNamespace(succeeded=True, get=lambda: raw_image)
    job.wait = lambda: job
    p.context.tasker.controller.post_screencap = lambda: (p.actions.append('capture'), job)[1]
    native_endpoint = boot._endpoint

    def endpoint(context, **kwargs):
        reads.append('endpoint' if kwargs.get('controller_info') else 'native_task')
        return native_endpoint(context, **kwargs)

    def guard(endpoints):
        assert endpoints == p.endpoint and not guards
        assert reads == ['endpoint', 'native_task']
        guards.append(endpoints)
        return True

    monkeypatch.setattr(boot, '_endpoint', endpoint)
    scope = bind(p).scope
    context = (boot._Context(capture.adapt_hif_context(scope.context), scope) if outer == 'scope'
        else capture.adapt_hif_context(boot._Context(scope.context, scope)))
    reads.clear()
    ticks = iter((10., 20.))
    monkeypatch.setattr(capture.time, 'perf_counter', lambda: next(ticks))
    image = context.tasker.controller.capture_with_guard(guard).wait().get()
    assert frames == ['agent.production.devices.base']
    assert image.shape == (1280, 720, 3) and p.actions == ['capture']
    assert capture.captured_at(context.tasker.controller, image) == 20.
    assert len(guards) == 1
    # Pure pixels do not inspect the new window, but the next capture must.
    monkeypatch.setattr(capture.time, 'perf_counter', lambda: 30.)
    p.endpoint['game']['pid'] += 1
    with pytest.raises(ValueError, match='endpoint_changed'):
        context.tasker.controller.capture_with_guard(guard)
    assert p.actions == ['capture'] and scope.active is False and len(guards) == 1


@pytest.mark.parametrize('change', ['capture_permission', 'native_stop', 'window', 'pid_creation'])
def test_combined_capture_check_observes_each_call_and_revokes(checked_scope, change):
    p = checked_scope
    before = p.path.read_bytes()
    assert p.scope.capture_endpoint() == p.endpoint
    if change == 'capture_permission': p.scope.permissions = frozenset()
    elif change == 'native_stop': p.context.tasker.stopping = True
    elif change == 'window': p.context.tasker.controller.info['hwnd'] += 1
    else: p.endpoint['game']['created_at_100ns'] += 1
    with pytest.raises(ValueError):
        p.scope.capture_endpoint()
    assert p.scope.active is False and p.scope.reason
    assert p.actions == [] and p.path.read_bytes() == before


@pytest.mark.parametrize('result', [False, {}, 'exception'])
def test_guarded_capture_rejects_unapproved_business_before_maa(checked_scope, result):
    p = checked_scope

    def guard(endpoints):
        assert endpoints == p.endpoint
        if result == 'exception': raise ValueError('business changed')
        return result

    with pytest.raises(ValueError):
        p.proxy.tasker.controller.capture_with_guard(guard)
    assert p.actions == [] and p.scope.active is False


@pytest.mark.parametrize('mode', ['entry', 'direct'])
@pytest.mark.parametrize('change', ['none', 'permission', 'stop', 'owner', 'run', 'game', 'business'])
def test_existing_pixel_recognition_rechecks_task_and_binding_without_os(checked_scope, monkeypatch, mode, change):
    import numpy as np

    p = checked_scope
    image = np.zeros((3, 4, 3), dtype=np.uint8)
    monkeypatch.setattr(boot, '_endpoint', lambda *a, **kw: pytest.fail('pixel recognition queried OS endpoint'))
    monkeypatch.setattr(p.scope._factory.task, 'endpoint', lambda: pytest.fail('pixel recognition queried native task endpoint'))
    if change == 'permission': p.scope.permissions = frozenset()
    elif change == 'stop': p.context.tasker.stopping = True
    elif change == 'owner': p.record['ownership']['owner'] = 'other'
    elif change == 'run': p.record['run_id'] = 'foreign-run'
    elif change == 'game': p.record['ownership']['game_pid'] += 1
    elif change == 'business': p.record['handoff']['cultivation_start']['ap_cost'] += 1
    if change in ('owner', 'run', 'game', 'business'):
        p.path.write_text(json.dumps(p.record), encoding='utf-8')
    call = (lambda: p.proxy.run_recognition_direct('OCR', {}, image=image)) if mode == 'direct' else (
        lambda: p.proxy.run_recognition('OCR', image))
    if change == 'none':
        call()
        assert p.actions == ['recognition'] and p.scope.active is True
    else:
        with pytest.raises(ValueError): call()
        assert p.actions == [] and p.scope.active is False
