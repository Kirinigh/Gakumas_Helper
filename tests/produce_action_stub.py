"""Load the production action with isolated Maa and logging interfaces."""

import sys
import importlib.util
from types import ModuleType, SimpleNamespace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def forbid_services(monkeypatch, *names):
    """Catch both direct and late imports, even if the module is already cached."""
    import builtins

    direct, late = builtins.__import__, importlib.import_module

    def check(name):
        if any(name == key or name.startswith(key + '.') for key in names):
            raise AssertionError('Unexpected service: ' + name)

    def require(name, globals=None, locals=None, fromlist=(), level=0):
        if not level:
            check(name)
            for child in fromlist or ():
                check(name + '.' + child)
        return direct(name, globals, locals, fromlist, level)

    def load(name, package=None):
        check(importlib.util.resolve_name(name, package) if name.startswith('.') else name)
        return late(name, package)

    monkeypatch.setattr(builtins, '__import__', require)
    monkeypatch.setattr(importlib, 'import_module', load)


def stub_services(monkeypatch, modules):
    """Replace the exact local imports made in production, scoped to this test."""
    # A later direct import of an uninitialised submodule would reassign
    # the parent attribute between two otherwise identical observations.
    for path in modules:
        importlib.import_module('agent.production.' + path)
    for path, substitute in modules.items():
        package, name = path.rsplit('.', 1)
        parent = importlib.import_module('agent.production.' + package)
        monkeypatch.setattr(parent, name, substitute, raising=False)


def load_produce_module():
    maa = ModuleType("maa")
    maa_agent = ModuleType("maa.agent")
    maa_context = ModuleType("maa.context")
    maa_custom_action = ModuleType("maa.custom_action")
    maa_agent_server = ModuleType("maa.agent.agent_server")
    maa_context.Context = object

    class CustomAction:
        class RunArg:
            pass

    class AgentServer:
        @staticmethod
        def custom_action(_name):
            return lambda value: value

    maa_custom_action.CustomAction = CustomAction
    maa_agent_server.AgentServer = AgentServer
    from agent import utils as real_utils

    utils = ModuleType("agent.utils")
    utils.__dict__.update(vars(real_utils))
    from agent.utils import task_control

    utils.task_control = task_control
    utils.log_diagnostic = lambda *_args, **_kwargs: None
    utils.logger = SimpleNamespace(
        success=lambda *_args, **_kwargs: None,
        info=lambda *_args, **_kwargs: None,
        warning=lambda *_args, **_kwargs: None,
        error=lambda *_args, **_kwargs: None,
        exception=lambda *_args, **_kwargs: None,
    )
    aliases = {
        "maa": maa,
        "maa.agent": maa_agent,
        "maa.context": maa_context,
        "maa.custom_action": maa_custom_action,
        "maa.agent.agent_server": maa_agent_server,
        "agent.utils": utils,
    }
    path = ROOT / "agent/custom/action/produce.py"
    spec = importlib.util.spec_from_file_location(
        "agent.custom.action.produce_param_gate_under_test",
        path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load ProduceCardsAuto action module")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, aliases):
        spec.loader.exec_module(module)
    return module
