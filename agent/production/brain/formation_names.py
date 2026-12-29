"""Checks used by the formation menu when it reads a preset label.

Names and OCR equivalence rules from matto49/hiro-gakumas-hero df0d2ae9
brain/formation_names.py (AGPL-3.0-or-later).
"""

import re

MAX_LEN = 14
MODE_LABEL = {'hif': 'HIF', 'nia': 'NIA', 'hajime': 'Hajime'}
IDOL_NAMES = {
    'hski': 'Saki', 'ttmr': 'Temari', 'fktn': 'Kotone', 'amao': 'Mao', 'kllj': 'Lilja', 'kcna': 'China',
    'ssmk': 'Sumika', 'shro': 'Hiro', 'hrnm': 'Rinami', 'hume': 'Ume', 'hmsz': 'Misuzu', 'jsna': 'Sena',
    'atbm': 'Tsubame', 'hkne': 'Kanae',
}
_CONFUSABLE = str.maketrans('o1i', '0ll')
_DEFAULT = re.compile(r'(?:サポートカード|サポート|メモリー|プロデュース)?編成\d{1,2}')
_PROGRAM = re.compile(r'([a-z]+?)(?:hajime|nia|hif)(?:vo|da|vi)?')


def idol_code(idol_card_id):
    m = re.match(r'i_card-(?:skin-)?([a-z]{4})-', idol_card_id or '')
    return m[1] if m else None


def auto_name(idol_card_id, fam, main_attr=None):
    code = idol_code(idol_card_id) or 'idol'
    suffix = ' '.join(filter(None, (MODE_LABEL.get(fam, fam.upper()), main_attr)))
    prefix = IDOL_NAMES.get(code, code.capitalize())[:max(1, MAX_LEN - len(suffix) - 1)]
    return f'{prefix} {suffix}'.strip()[:MAX_LEN]


def check_name(name):
    if not name or not name.strip():
        return '编成名是空的'
    if len(name) > MAX_LEN:
        return f'编成名最多 {MAX_LEN} 个字（现在 {len(name)} 个）'
    if not re.fullmatch(r'[a-zA-Z0-9 ._-]+', name):
        return '编成名只能用英文字母、数字、空格和 . _ -（中文、日文程序打不进游戏）'
    return None


def _compact(name):
    return ''.join(name.split()).casefold()


def same_name(read, want):
    return bool(read) and _compact(read).translate(_CONFUSABLE) == _compact(want).translate(_CONFUSABLE)


def typed_matches(read, want):
    """The editor's icon sometimes adds extra OCR characters after the input."""
    if not read:
        return False
    found, expected = (_compact(label).translate(_CONFUSABLE) for label in (read, want))
    return found.startswith(expected) and len(found) - len(expected) <= 3


def overwritable(current, ours=()):
    if not current or not current.strip():
        return False
    compact = _compact(current)
    if _DEFAULT.fullmatch(compact) or any(same_name(current, name) for name in ours if name):
        return True
    match = _PROGRAM.fullmatch(compact)
    return bool(match and any(name.casefold().startswith(match[1]) for name in (*IDOL_NAMES.values(), 'Idol')))
