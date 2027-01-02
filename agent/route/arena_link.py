"""Parse the local simulator URL format. Neither caller fetches the link."""

import re
from urllib.parse import parse_qs, urlsplit


def simulator_query(text, *, allow_ris=False):
    if not isinstance(text, str) or not 0 < len(text) <= 16384:
        raise ValueError('请粘贴 GKTools 模拟器链接。')
    # Accept a copied Markdown table cell as well as the address bar.
    lines = text.strip().splitlines()
    if any(re.search(r'[^|:\s-]', row) for row in lines[1:]):
        raise ValueError('请一次粘贴一个卡组链接。')
    address = lines[0].strip('| ').strip() if lines else ''
    address = address.replace(r'\:', ':')
    if match := re.fullmatch(r'\[[^]]+\]\((https://[^)\s]+)\)', address):
        address = match[1]
    address = address.replace(r'\&', '&').replace(r'\_', '_')
    try:
        url = urlsplit(address)
        params = parse_qs(url.query, keep_blank_values=True, max_num_fields=64, errors='strict')
    except ValueError as error:
        raise ValueError('无法解析 GKTools 链接。') from error
    hosts = ('gktools.unoeins.org', 'gktools.ris.moe') if allow_ris else ('gktools.unoeins.org',)
    if (url.scheme != 'https' or url.netloc.lower() not in hosts
            or not re.fullmatch(r'/(?:[A-Za-z-]+/)?simulator/?', url.path)):
        raise ValueError('请使用 GKTools 或 RIS 的模拟器链接。' if allow_ris else '请使用 gktools.unoeins.org 的模拟器链接。')
    return url.netloc.lower(), params


def card_cells(params):
    # Preserve the original side and slot even when a zero or an entire half is absent.
    cards = params.get('cards', [])
    customs = params.get('customizations', [''])
    if len(cards) != 1 or len(customs) != 1:
        raise ValueError('缺少卡组或链接包含重复的卡组、定制参数。')
    halves = cards[0].split('_')
    effects = customs[0].split('_') if customs[0] else [''] * len(halves)
    if len(halves) not in (1, 2) or len(halves) != len(effects):
        raise ValueError('主副卡组与定制的分组不一致。')
    for side, (group, options) in enumerate(zip(halves, effects, strict=True)):
        ids = group.split('-')
        levels = options.split('-') if options else [''] * len(ids)
        if len(ids) > 6 or len(ids) != len(levels):
            raise ValueError('每面最多 6 格，卡片和定制必须逐格对应。')
        for index, (value, payload) in enumerate(zip(ids, levels, strict=True), 1):
            if value == '0' and not payload:
                continue
            if not re.fullmatch('[1-9][0-9]{0,8}', value):
                raise ValueError(f'{"主副"[side]}面第 {index} 格卡号无效或空格带定制。')
            yield side, index - 1, int(value), _levels(payload) if payload else {}


def _levels(payload):
    levels = {}
    for value in payload.split('e'):
        match = re.fullmatch('([1-9][0-9]{0,8})x([1-3])', value)
        if not match or match[1] in levels:
            raise ValueError('定制编号不匹配、重复或等级无效。')
        levels[match[1]] = int(match[2])
    return levels
