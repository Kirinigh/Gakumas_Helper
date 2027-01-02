"""Read the active Maa profile. P-ID grammar, menu and timing follow
matto49/hiro-gakumas-hero df0d2ae9 daily/account_scan.py (AGPL-3.0-or-later).
"""

import re
import unicodedata
from contextlib import closing, contextmanager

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


def profile_level(boxes):
    """Use the PLv row of the active profile, never followers, grades or a rental listing."""
    labels = [(unicodedata.normalize('NFKC', ''.join(t.split())).upper(), score, rect) for t, score, rect in boxes]
    if not any(t == 'プロフィール' and s >= .85 and y < 110 for t, s, (_, y, _, _) in labels):
        return None
    levels = []
    for text, score, (x, y, right, bottom) in labels:
        if score < .85 or not (25 <= x <= 130 and 600 <= y <= 780 and right < 240):
            continue
        match = re.fullmatch(r'PLV\.?([1-9][0-9]{0,2})?', text)
        if not match:
            continue
        if match[1]:
            levels.append(int(match[1]))
        else:
            levels.extend(int(t) for t, s, (xx, yy, end, low) in labels
                          if s >= .85 and right - 6 <= xx <= right + 36 and end < 220
                          and abs(yy + low - y - bottom) < 22 and re.fullmatch('[1-9][0-9]{0,2}', t))
    return levels[0] if len(levels) == 1 else None


def formation_account(rt) -> str | None:
    """Read the profile P-ID on the active Maa session and return home."""
    return formation_profile(rt, level=False)[0]


def formation_profile(rt, *, level=True):
    """Switch writes additionally need two matching reads of account and level."""
    from agent.production.runtime import nav
    from agent.production.loop.errors import ResumeBlocked
    from agent.production.produce.ops import dispatch

    nav.goto_home(rt)
    dispatch(rt.device.tap, (652, 1212))
    rt.sleep(1.5)

    producer_id = None
    profile_opened = False
    seen = None
    confirmed = None

    def read_profile(frame):
        nonlocal producer_id, profile_opened, seen, confirmed
        boxes = frame.boxes
        if (producer_id := _profile_account(boxes)) is not None:
            if not level:
                return True
            plv = profile_level(boxes)
            if plv is not None:
                if seen is None:
                    seen = producer_id, plv
                elif seen == (producer_id, plv):
                    confirmed = plv
                    return True
                else:
                    raise ResumeBlocked('竞技场练卡：个人资料的账号或 PLv 前后不一致。')
            return False
        if not profile_opened and (position := _profile_menu(boxes)) is not None:
            profile_opened = True
            dispatch(rt.device.tap, position)
            rt.sleep(1.5)
        return False

    rt.wait_until(read_profile, 30., every=0.5)
    nav.goto_home(rt)
    if level and not confirmed:
        raise ResumeBlocked('竞技场练卡：未能确认个人资料中的账号与 PLv，不更改 Switch。')
    return producer_id, confirmed


@contextmanager
def account_inventory(account, root):
    """Bind only the profile observed for this run. The connection ends before preset writing."""
    from agent.production.paths import inventory_database
    from agent.production.store import Store, bind_store
    from agent.production.state.idol_locks import remember_profile

    remember_profile(account)
    if account is None:
        with bind_store(None):
            yield None
        return
    store = Store(inventory_database(root))
    with closing(store.db):
        store.switch_account(account)
        with store.bound():
            yield store
