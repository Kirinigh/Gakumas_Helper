"""Read the current game account for Hiro's inventory store."""

from agent.live_decision.hiro_runtime import hiro_module


def formation_account(rt) -> str | None:
    """Read the profile P-ID on the active Maa session and return home."""
    nav = hiro_module('runtime.nav')
    account = hiro_module('daily.account_scan')
    nav.goto_home(rt)
    rt.device.tap(*account.MENU_TAP)
    rt.sleep(1.5)

    producer_id = None

    def read_profile(frame):
        nonlocal producer_id
        boxes = frame.boxes
        if (profile := account.parse_profile(boxes)) is not None:
            producer_id = profile['producer_id']
            return True
        if (position := account._menu_profile(boxes)) is not None:
            rt.device.tap(*position)
            rt.sleep(1.5)
        return False

    rt.wait_until(read_profile, account.TIMEOUT, every=0.5)
    nav.goto_home(rt)
    return producer_id
