"""Read a badge for an already owned form missing from the cultivation icon pack."""

import re
from functools import lru_cache
from collections import defaultdict

import cv2
import numpy as np

from agent.p_item_recognition import PItemReferenceError, PItemRenderedReferenceGallery, focus_p_item_art
from agent.p_item_recognition.icons import IconTemplates, _colour_grid

from .item_panel import _item_limit_semantics
from .item_assets import file_version
from .item_catalog import _artwork, _indexed, _official, _item_rows, _same_form, _classification, _master_version
from .status_panel import _normalize_status_text


def _version(icons):
    data = icons.parent
    root = data.parent / 'resource/base/model/embedding/p_item_reference'
    paths = (icons / 'crosswalk.json', data / 'p_item_classification.json', data / 'p_item_detail_text.json',
             root / 'manifest.json', root / 'p_item_rendered_reference_gallery.npz')
    return root, _master_version(), *(file_version(path) for path in paths)


def counter_rule(item, reference, native):
    """Return the verified single limit or explain why no single count exists."""
    active = reference.get('active')
    lines = reference.get('paragraphs')
    if (not isinstance(active, dict) or not isinstance(lines, list) or not lines
            or not all(isinstance(line, str) and line.strip() for line in lines)):
        return None
    source = item['source']
    local = dict(id=str(item['business_id']), mode=source.get('catalog_mode'), plan=source.get('catalog_plan'),
                 sourceType=source.get('catalog_source_type'), upgraded=str(item['upgraded']).upper())
    if (not _same_form(local, item, native) or active.get('upgraded') is not item['upgraded']
            or type(active.get('id')) is not int or active['id'] != item['business_id']
            or any(active.get(key) != local[key] for key in ('mode', 'plan', 'sourceType'))
            or active.get('pIdolId') != source.get('catalog_p_idol_id')
            or active.get('rarity') != source.get('catalog_rarity')
            or active.get('welfare') is not source.get('catalog_welfare')
            or reference.get('source_id') != native['id']
            or not native['name'] == item.get('name') == active.get('name') == reference.get('name')
            or not isinstance(active.get('effects'), str)):
        return None
    effects = active['effects']
    limits = re.findall(r'\blimit\s*:\s*(\d+)\b', effects)
    events = re.findall(r'\bat\s*:\s*\w+', effects)
    scope = _item_limit_semantics(_normalize_status_text(lines[-1]))
    if not events or len(limits) != len(re.findall(r'\blimit\s*:', effects)):
        return None
    if not limits and scope is None and not any('ステージ内' in s for s in lines):
        return 'no_fixed_counter'
    if len(events) > 1 and len(limits) > 1:
        return 'multiple_schedules'
    if len(events) == len(limits) == 1 and scope == ('試験・ステージ内', int(limits[0])) and scope[1] > 0:
        return scope[1]
    return None


@lru_cache(maxsize=1)
def _supplements(icons, version):
    # Neither a missing local number nor a name match authorizes a new item.
    # Use the immutable artwork only when both grade crops agree without "+".
    root, master, mapping, classification, text, manifest, pixels = version
    if None in (mapping, classification, text, manifest, pixels):
        return {}, {}
    existing = _artwork(icons, mapping)
    used = set(existing.values())
    source = _classification(icons.parent)
    rows = _indexed(icons.parent / 'p_item_detail_text.json', text, 'rows', 'id')
    groups = defaultdict(list)
    for key, item in source.items():
        official = _official(item)
        if (isinstance(official.get('assetId'), str) and isinstance(official.get('id'), str)
                and official['assetId'] and official['id'] and item.get('reference_available') is True
                and item['source'].get('catalog_mode') == 'stage'
                and key not in existing and official.get('id') not in existing and official.get('assetId') not in used):
            groups[official['assetId']].append(item)
    if not groups:
        return {}, {}
    gallery = PItemRenderedReferenceGallery.load(root)
    images = dict(zip(gallery.p_item_ids, gallery.rendered_bgr, strict=True))
    native = _item_rows(master)
    forms, art = {}, {}
    for asset, pair in groups.items():
        if len(pair) != 2:
            continue
        a, b = pair
        if (a.get('paired_business_id') != b['business_id'] or b.get('paired_business_id') != a['business_id']
                or type(a.get('upgraded')) is not bool or type(b.get('upgraded')) is not bool
                or a['upgraded'] == b['upgraded'] or a.get('plan') != b.get('plan')
                or any(i['business_id'] not in images or i['business_id'] in gallery.provisional_p_item_ids for i in pair)):
            continue
        left, right = [np.asarray(focus_p_item_art(images[i['business_id']][:, :, ::-1])) for i in pair]
        if not np.array_equal(left, right):
            continue
        art[asset] = left[:, :, ::-1].copy()
        # A pair absent from the pinned master can compete but cannot supply a badge.
        limits = {wire: counter_rule(i, rows.get(str(i['business_id']), {}), native.get(wire))
                  for i in pair if (wire := _official(i)['id'])}
        if len(limits) == 2 and all(type(limit) is int for limit in limits.values()):
            forms.update({wire: (asset, limit) for wire, limit in limits.items()})
    if not forms or len(art) < 2 or version != _version(icons):
        return {}, {}

    @lru_cache(maxsize=2)
    def templates(size):
        entries = []
        interiors = {}
        for key, bgr in art.items():
            mask = np.any(bgr != 255, axis=2).astype(np.float32)
            alpha = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA)
            opaque = cv2.erode((alpha > .71).astype(np.uint8), np.ones((3, 3), np.uint8))
            # The sidebar counter extends past the small "+" excluded by
            # focus_p_item_art. Mask its footprint before *both* comparisons.
            opaque[:size//3, -size//3:] = 0
            resized = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
            inside = cv2.erode(opaque, np.ones((3, 3), np.uint8)).astype(bool)
            interiors[key] = inside, resized[inside].astype(np.int16)
            entries.append((key, resized, opaque))
        bank = IconTemplates(entries)
        bank.interiors = interiors
        return bank
    return forms, templates


def _available(icons):
    try:
        return _supplements(icons, _version(icons))
    except (PItemReferenceError, OSError, ValueError, cv2.error):
        return {}, {}


def supplemental_keys(icons, missing):
    return missing & _available(icons)[0].keys() if missing else set()


def _confirmed(frame, layout, y, extra, base, selected):
    from .item_hud import rank_icons

    size = layout.icon_size
    (score, asset, box), (other, _, _) = rank_icons(frame, extra, layout.left, y, size)
    if asset not in selected or not .80 <= score <= 1 or score - other < .15:
        return None
    original = rank_icons(frame, base, layout.left, y, size)
    if score - original[0][0] < .15 or asset in base.by_asset:
        return None
    x, top = box[:2]
    tile = frame[top:top+size, x:x+size]
    i = extra.by_asset[asset]
    if extra.counts[i] < 32 or extra.is_transition(tile, asset):
        return None
    # Two different outlines can overlap in a fade. Even a 90% blend
    # sometimes passes the mean colour and edge tests. These supplemental
    # renders have no confirmed live alpha, so require a clean interior.
    mask, expected = extra.interiors[asset]
    if len(expected) < 64 or np.percentile(np.abs(tile[mask] - expected).max(axis=1), 95) > 6:
        return None
    grid = _colour_grid(tile)
    _, errors = extra._colour_errors(grid)
    _, existing = base._colour_errors(grid)
    error = errors[i]
    if error <= 12 and min(np.min(np.delete(errors, i)), existing.min()) - error >= 5:
        return asset
    return None


def read_supplemental_uses(context, frame, icons, missing, layouts, references):
    """Never create ownership, infer a grade from pixels, or use an absent badge as zero."""
    from .item_hud import read_badge

    if not missing or getattr(frame, 'shape', ()) != (1280, 720, 3):
        return {}
    forms, templates = _available(icons)
    choices = defaultdict(set)
    for key in missing & forms.keys():
        choices[forms[key][0]].add(key)
    selected = {asset: next(iter(keys)) for asset, keys in choices.items() if len(keys) == 1}
    if not selected:
        return {}
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hits = defaultdict(list)
    for layout in layouts:
        size = layout.icon_size
        extra = templates(size)
        for slot in range(layout.slots):
            y = layout.top + round(layout.pitch*slot)
            asset = _confirmed(frame, layout, y, extra, references[size], selected)
            if asset:
                value = read_badge(context, frame, gray, y+2)['value']
                hits[selected[asset]].append(value)
    return {key: values[0] for key, values in hits.items()
            if len(values) == 1 and type(values[0]) is int and 0 <= values[0] <= forms[key][1]}
