"""Read the active Maa profile. P-ID grammar, menu and timing follow
matto49/hiro-gakumas-hero df0d2ae9 daily/account_scan.py (AGPL-3.0-or-later).
"""

import re

_ID = re.compile(r'\b[A-Z0-9]{8}\b')


def _profile_account(boxes):
    """Use the pinned P-ID grammar but do not bind the first of two different IDs."""
    labels = [b for b in boxes if re.match('P-?ID', b[0].replace(' ', ''), re.I)]
    found = set()
    for text, _, (x, y, _, bottom) in boxes:
        if any(x >= box[0] and abs((y + bottom) - (box[1] + box[3])) < 30 for _, _, box in labels):
            value = re.sub('^P-?ID', '', text.replace(' ', '').upper())
            found.update(_ID.findall(value))
    return next(iter(found)) if len(found) == 1 else None


def _profile_menu(boxes):
    if any('名刺' in text for text, _, _ in boxes):
        for text, _, (left, top, right, bottom) in boxes:
            if text.strip().endswith('プロフィール'):
                return (left + right) // 2, (top + bottom) // 2
    return None


def formation_account(rt) -> str | None:
    """Read the profile P-ID on the active Maa session and return home."""
    from agent.production.runtime import nav
    from agent.production.produce.ops import dispatch

    nav.goto_home(rt)
    dispatch(rt.device.tap, (652, 1212))
    rt.sleep(1.5)

    producer_id = None
    profile_opened = False

    def read_profile(frame):
        nonlocal producer_id, profile_opened
        boxes = frame.boxes
        if (producer_id := _profile_account(boxes)) is not None:
            return True
        if not profile_opened and (position := _profile_menu(boxes)) is not None:
            profile_opened = True
            dispatch(rt.device.tap, position)
            rt.sleep(1.5)
        return False

    rt.wait_until(read_profile, 30., every=0.5)
    nav.goto_home(rt)
    return producer_id
