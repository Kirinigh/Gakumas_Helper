"""Load the production action with isolated Maa and logging interfaces."""

import sys
import importlib.util
from types import ModuleType, SimpleNamespace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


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
    utils = ModuleType("utils")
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
        "utils": utils,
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
