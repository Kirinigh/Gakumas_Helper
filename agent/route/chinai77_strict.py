"""Signal a missing ChinAI decision through Hiro's existing resumable stop."""
from agent.production.loop.errors import ResumeBlocked
from agent.live_decision.live_core.chinai import menu_action


class ChinaiAcceptanceError(ResumeBlocked):
    """The current choice was not delegated to a different policy."""


def shop_action(advisor, page, execute):
    """Hiro's recovery can synthesize an end or a heal. Keep only the model's action."""
    if not getattr(advisor, 'strict', False):
        return execute
    advisor.planned.pop(page, None)

    def dispatch(action, *args, **kwargs):
        menu_action(advisor, page, action, mismatch=f'没有对应的 ChinAI 指令，未执行 {action.kind.value}')
        return execute(action, *args, **kwargs)

    return dispatch
