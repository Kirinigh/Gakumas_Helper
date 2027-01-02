"""Single-frame item sidebar observation and reconciliation with the detail panel."""

import math
import time
import logging
from dataclasses import dataclass

import cv2
import numpy as np

try:
    from agent.p_item_recognition.icons import highpass
    from agent.live_decision.item_assets import ItemHudCatalogCoverageError as ItemHudCatalogCoverageError
    from agent.live_decision.item_assets import load_hud_references
except ModuleNotFoundError:
    from agent.p_item_recognition.icons import highpass
    from agent.live_decision.item_assets import ItemHudCatalogCoverageError as ItemHudCatalogCoverageError
    from agent.live_decision.item_assets import load_hud_references

from .inventory import _inventory_ocr
from .item_panel import resolve_item_descriptions, observe_item_description_transaction
from .status_panel import StatusInspectionError, _normalize_status_text
from .item_matching import shortlist, confirms_thin_art, conflicts_with_art, recover_badged_icon
from .hif_capture_adapter import captured_at as frame_captured_at


@dataclass(frozen=True)
class ArchivedLayout:
    slots: int
    left: int
    icon_size: int
    pitch: float
    top: int = 244


REGULAR = ArchivedLayout(4, 634, 66, 69.33)
COMPACT = ArchivedLayout(5, 647, 52, 55.8)
# The lesson HUD places the same item rail above the audition rail.
HAJIME_LESSON_LAYOUTS = (ArchivedLayout(4, 634, 66, 69.33, 232), ArchivedLayout(5, 647, 52, 55.8, 232))


def rank_icons(image, references, left, top, size):
    pad = 4
    search = highpass(image[top-pad:top+size+pad, left-pad:left+size+pad])
    scores = []
    if size in (REGULAR.icon_size, COMPACT.icon_size):
        references = shortlist(search, references, size)
    for asset, template, mask in references:
        values = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED, mask=mask)
        values[~np.isfinite(values)] = -1
        _, score, _, (x, y) = cv2.minMaxLoc(values)
        scores.append((float(score), asset, (left-pad+x, top-pad+y, size, size)))
    return sorted(scores, reverse=True)[:2]


def _confirmed_icon(frame, templates, ranked, *, bound=False, unbadged=False):
    """Return the supported asset; leave identity, grade and uses to the caller."""
    score, asset, box = ranked[0]
    if not .50 <= score <= 1:
        return None
    other, rival, rival_box = ranked[1] if len(ranked) > 1 else (-1, None, None)
    if not -1 <= other < score:
        return None
    if not hasattr(templates, "confirms_colour"):
        return asset if score - other >= .15 else None
    if not box:
        return None
    x, y, width, height = box
    crop = frame[y:y+height, x:x+width]
    if templates.is_transition(crop, asset):
        return None
    if score - other >= .15:
        # A small part of an unrelated icon can match the only bound
        # template. A restricted ranking must agree with the full gallery.
        if bound and not templates.supports_bound_icon(crop, asset):
            return None
        return asset
    # When the same rim and badge skew both high-pass scores, require a
    # separate strong interior match and full-gallery colour agreement.
    same_outline = rival in templates.siblings[asset] and box == rival_box and other >= .50
    if same_outline:
        leader = templates.interior_leader(crop, asset)
        if (unbadged and not bound and leader in (None, asset)
                and templates.confirms_translucent(crop, asset)):
            return asset
        if leader not in (asset, rival):
            return None
        if leader == rival:
            asset, rival = rival, asset
    return asset if templates.confirms_colour(crop, asset, rival, interior_confirmed=same_outline) else None


def _badge_rim_contrasts(gray, x, y):
    """Sample outer minus inner brightness on the unobstructed badge rim.

    The translucent badge can be lighter than a saturated dark backdrop.
    """
    angles = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    contrasts = []
    for angle in angles:
        if .32 < angle < 2.55:
            continue
        dx, dy = math.cos(angle), math.sin(angle)
        inner = [gray[round(y + r*dy), round(x + r*dx)] for r in (8, 9, 10)]
        outer = [gray[round(y + r*dy), round(x + r*dx)] for r in (13, 14, 15)]
        contrasts.append(float(np.median(outer) - np.median(inner)))
    return contrasts


def read_badge(context, frame, gray, y):
    rim = _badge_rim_contrasts(gray, 697, y)
    edge_support = max(sum(value >= 9 for value in rim), sum(value <= -9 for value in rim))
    # A translucent badge can lose contrast on part of its rim. Do not
    # accept five isolated edges: the rest of the sampled rim must still
    # trace the boundary in the same direction, and all glyph views must agree.
    faint_rim = edge_support == 5 and (min(rim) >= 5 or max(rim) <= -5)
    if edge_support < 6 and not faint_rim:
        return dict(value=None, edge_support=edge_support, reads=[])
    reads = []
    glyph_views = ((686, 709, 12, 220), (691, 704, 10, 210), (690, 705, 10, 185))
    for left, right, radius, light in glyph_views:
        crop = frame[y-radius:y+radius+1, left:right]
        glyph = np.where(crop.min(axis=2) >= light, 0, 255).astype(np.uint8)
        if cv2.countNonZero(255 - glyph) < 8:
            continue
        glyph = cv2.copyMakeBorder(glyph, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
        glyph = cv2.cvtColor(cv2.resize(glyph, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        rows = _inventory_ocr(context, glyph, "Task086HudDigit", only_rec=True)
        if len(rows) == 1:
            reads.append((rows[0].text, rows[0].score))
    # Same-frame rereads only. Multi-character/ambiguous/weak data stay unknown.
    strong = [int(text) for text, score in reads if len(text) == 1 and text in "0123456789" and .95 <= score <= 1]
    agreed = len(set(strong)) == 1
    value = strong[0] if agreed and (not faint_rim or len(strong) == len(glyph_views)) else None
    return dict(value=value, edge_support=edge_support, reads=reads)


def observe_frame(context, frame, layout, references, crosswalk):
    if frame.shape != (1280, 720, 3):
        raise ValueError("unsupported archived HUD shape")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rows = []
    for ordinal in range(layout.slots):
        shift = round(layout.pitch * ordinal)
        ranked = rank_icons(frame, references[layout.icon_size], layout.left, layout.top + shift, layout.icon_size)
        (score, first, box), (second, _, _) = ranked
        badge = read_badge(context, frame, gray, layout.top + 2 + shift)
        unbadged = badge["value"] is None and badge.get("edge_support", 99) <= 4 and not badge.get("reads")
        asset = _confirmed_icon(frame, references[layout.icon_size], ranked, unbadged=unbadged)
        if asset and score - second >= .15 and conflicts_with_art(
                frame, references[layout.icon_size], layout.left, layout.top + shift, asset, box):
            asset = None
        if not asset and 0 < score < .50 and badge["value"] is not None:
            recovered = recover_badged_icon(frame, references[layout.icon_size], layout.left, layout.top + shift, layout.icon_size)
            if recovered:
                asset, box = recovered
        ids = list(crosswalk.get(asset or first, ()))
        # A colour corroboration may locate the artwork, but the direct
        # inventory path still needs its original margin and counter.
        artwork_only = asset is not None and (score < .50 or score - second < .15)
        item_id = ids[0] if asset and not artwork_only and len(ids) == 1 else None
        rows.append(dict(slot=ordinal + 1, slot_evidence=asset is not None or badge["value"] is not None,
            icon_box=box, top_assets=ranked, candidates=ids, accepted_asset=asset,
            artwork_only=artwork_only, p_item_id=item_id, remaining_uses=badge["value"], badge=badge))
    return rows


def read_bound_item_uses(context, frame, directory, limited, *, layouts=(REGULAR, COMPACT), cultivation=False):
    """Read numeric badges only on artwork already bound to the loadout."""
    if not limited or getattr(frame, 'shape', ()) != (1280, 720, 3):
        return {}
    if cultivation:
        from .item_catalog import check_cultivation_gallery

        check_cultivation_gallery(directory)
    # A reload may have removed one of two local grades between turns.
    # Never let the remaining grade inherit the missing one's counter.
    required = frozenset(key for key in limited if key.isdecimal()) if cultivation else frozenset()
    references, crosswalk = load_hud_references(directory, required)
    assets = {asset: keys for asset, ids in crosswalk.items() if len(keys := limited.intersection(ids)) == 1}
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    counts = {}
    for layout in layouts:
        gallery = references[layout.icon_size]
        siblings = getattr(gallery, "siblings", {})
        competitors = set(assets)
        for asset in assets:
            competitors.update(siblings.get(asset, ()))
        templates = [row for row in gallery if row[0] in competitors]
        if not templates:
            continue
        for ordinal in range(layout.slots):
            shift = round(layout.pitch * ordinal)
            ranked = rank_icons(frame, templates, layout.left, layout.top + shift, layout.icon_size)
            asset = _confirmed_icon(frame, gallery, ranked, bound=True)
            if cultivation and not asset and 0 < ranked[0][0] < .50:
                recovered = recover_badged_icon(frame, gallery, layout.left, layout.top + shift, layout.icon_size)
                if recovered:
                    asset, _ = recovered
            if asset not in assets:
                continue
            value = read_badge(context, frame, gray, layout.top + 2 + shift)['value']
            if value is not None:
                item, = assets[asset]
                counts.setdefault(item, set()).add(value)
    result = {item: values.pop() for item, values in counts.items() if len(values) == 1}
    if cultivation:
        missing = (limited - required).difference(*crosswalk.values())
        if missing:
            from .item_supplements import read_supplemental_uses

            result.update(read_supplemental_uses(context, frame, directory, missing, layouts, references))
    return result


def confirm_compact_art(frame, rows, references, crosswalk, metadata, run, directory):
    """Confirm the idol illustration only on an already established compact rail."""
    from .item_catalog import matches_idol_pair

    plan = getattr(run, 'plan', None)
    if (plan not in ('sense', 'logic', 'anomaly') or not getattr(run, 'idol', None)
            or len(rows) != COMPACT.slots or rows[0]['accepted_asset'] or len(rows[0].get('candidates', ())) != 2):
        return rows
    row = rows[0]
    badge = row['badge']
    reads = badge.get('reads', ())
    if (type(badge['value']) is not int or row['remaining_uses'] != badge['value']
            or badge.get('edge_support', 0) < 6 or len(reads) < 2
            or not any(.95 <= confidence <= 1 for _, confidence in reads)
            or any(text != str(badge['value']) for text, _ in reads)):
        return rows
    (score, first, box), (second, rival, other) = row['top_assets']
    x, y, n = COMPACT.left, COMPACT.top, COMPACT.icon_size
    # The rival must peak outside the two-pixel pose tolerance but inside
    # the search window. A peak clipped by the search boundary is unresolved.
    if (not .50 <= second < score <= 1 or score - second >= .15 or tuple(box) != (x, y, n, n)
            or not 2 < max(abs(other[0] - x), abs(other[1] - y)) < 4):
        return rows
    stage = {r['id']: r for r in metadata if r.get('mode') == 'stage'}
    anchors = set()
    for i, anchor in enumerate(rows[1:], 1):
        key = anchor.get('p_item_id')
        if not key:
            continue
        known = stage.get(key, {}).get('plan')
        if known not in (plan, 'free'):
            return rows
        if known == plan and tuple(anchor['icon_box']) == (x, y + round(i * COMPACT.pitch), n, n):
            anchors.add(key)
    rivals = {stage.get(k, {}).get('plan') for k in crosswalk.get(rival, ())}
    if len(anchors) < 2 or not rivals or not rivals <= {'sense', 'logic', 'anomaly'} - {plan}:
        return rows
    forms = [stage.get(k, {}) for k in row['candidates']]
    if (confirms_thin_art(frame[y:y+n, x:x+n], references[n], first, rival)
            and matches_idol_pair(run, directory.parent, forms, first, badge['value'])):
        row.update(accepted_asset=first, artwork_only=True)
    return rows


def observe_default_item_slots(context, frame, *, directory, metadata):
    """Identify the layout by the different downstream icon positions."""
    if getattr(frame, "shape", ()) != (1280, 720, 3) or not (directory / "crosswalk.json").is_file():
        return None
    try:
        from .item_catalog import check_cultivation_gallery

        metadata = tuple(metadata)
        check_cultivation_gallery(directory, metadata)
        required_ids = frozenset(row["id"] for row in metadata if row["mode"] == "stage")
        references, crosswalk = load_hud_references(directory, required_ids)
    except (OSError, ValueError, cv2.error) as error:
        logging.getLogger(__name__).warning("Live item HUD references unavailable: %s", error)
        return None

    candidates = []
    for layout in (REGULAR, COMPACT):
        rows = observe_frame(context, frame, layout, references, crosswalk)
        # The first slot starts at the same height in both layouts. Use
        # positively matched icons in distinct later positions to bind slots.
        if sum(bool(row["accepted_asset"]) for row in rows[1:]) >= 2:
            candidates.append(rows)
    if len(candidates) != 1:
        return None
    if getattr(context, 'gkh_hif_client_size', None) != (359, 638):
        return candidates[0]
    run = getattr(context, 'gkh_hif_live_context', None)
    return confirm_compact_art(frame, candidates[0], references, crosswalk, metadata, run, directory)


def resolve_item_inventory(observed, metadata, compiled_catalog, *, plan, confirm):
    """Preserve sufficient HUD rows and confirm the ordered inventory at most once.

    The caller supplies a calibrated, complete slot layout and a same-state
    confirmation path. The confirmation returns the full native panel result.
    """
    slots = tuple(observed)
    if not slots or any(type(row["slot"]) is not int or row["slot"] != index
                        for index, row in enumerate(slots, 1)):
        raise ValueError("HUD item slots are not a complete ordered observation")
    available = {}
    for row in metadata:
        if row.get("mode") == "stage" and row.get("plan") in ("free", plan):
            available.setdefault(row["id"], []).append(row)

    direct = []
    for row in slots:
        item_id, remaining = row.get("p_item_id"), row.get("remaining_uses")
        matches = available.get(item_id, ())
        definition = compiled_catalog.items.get(item_id)
        effects = definition.persistent_effects if definition is not None else ()
        if (row.get("slot_evidence") is not True or not row.get("accepted_asset") or row.get("artwork_only")
                or list(row.get("candidates", ())) != [item_id]
                or len(matches) != 1 or type(remaining) is not int
                or len(effects) != 1 or type(effects[0].schedule_limit) is not int
                or not 0 <= remaining <= effects[0].schedule_limit
                or matches[0]["upgraded"] not in ("TRUE", "FALSE")):
            direct.append(None)
            continue
        badge_confidence = [score for text, score in row["badge"]["reads"]
                            if text == str(remaining) and .95 <= score <= 1]
        tops = row["top_assets"]
        if not badge_confidence or len(tops) != 2:
            direct.append(None)
            continue
        score, asset, _ = tops[0]
        if (asset != row["accepted_asset"] or not .50 <= score <= 1
                or not -1 <= tops[1][0] <= 1 or score - tops[1][0] < .15):
            direct.append(None)
            continue
        direct.append(dict(item_id=item_id, name=_normalize_status_text(matches[0]["name"]),
                           upgraded=matches[0]["upgraded"] == "TRUE", remaining_uses=remaining,
                           use_limit=effects[0].schedule_limit, confidence=min(score, max(badge_confidence)),
                           definition_effect_index=0))

    if all(row is not None for row in direct):
        _require_unique_inventory(direct)
        return tuple(direct), ["hud"] * len(direct), None

    confirmed, events = confirm()
    if (len(confirmed) != len(slots) or not events or events[-1].get("accepted") is not True
            or events[-1].get("complete_list") is not True or events[-1].get("returned_unchanged") is not True):
        raise ValueError("item detail did not confirm the full HUD layout")
    _require_unique_inventory(confirmed)
    for hud, strong, detail in zip(slots, direct, confirmed, strict=True):
        item_id = hud.get("p_item_id")
        aliases = hud.get("candidates")
        remaining = hud.get("remaining_uses")
        forms = available.get(detail["item_id"], ())
        # A complete panel may include an opening-only item outside the
        # counted catalog when the sidebar supplied no identity evidence.
        check_form = forms or hud.get("accepted_asset") or detail["remaining_uses"] is not None
        if (item_id is not None and item_id != detail["item_id"]
                or hud.get("accepted_asset") and aliases and detail["item_id"] not in aliases
                or remaining is not None and remaining != detail["remaining_uses"]
                or check_form and (len(forms) != 1 or forms[0].get("upgraded") not in ("TRUE", "FALSE")
                                   or (forms[0]["upgraded"] == "TRUE") is not detail.get("upgraded"))):
            raise ValueError(f"HUD and item detail disagree at physical slot {hud['slot']}")
    return tuple(strong if strong is not None else detail
                 for strong, detail in zip(direct, confirmed, strict=True)), [
        "detail" if row is None else "hud" for row in direct], events


def _require_unique_inventory(rows):
    if len({row["item_id"] for row in rows}) != len(rows):
        raise ValueError("item inventory does not have unique identities")


def observe_hud_first_item_inventory(context, *, hud_reader, capture_frames, checkpoint,
                                     frame_identifier, maximum_age_ms, metadata, compiled_catalog, plan):
    """Read one Live frame and use the original panel at most once."""
    status = dict(phase="item_hud_inventory", accepted=False, complete_list=False,
                  returned_unchanged=False, input_click_count=0, strategy_state_bound=False)
    detail_events = []
    initial = None

    def confirm():
        pages, events = observe_item_description_transaction(
            context, capture_frames=capture_frames, checkpoint=checkpoint,
            frame_identifier=frame_identifier, maximum_age_ms=maximum_age_ms,
            complete_list=True, expected_live=initial)
        detail_events.extend(events)
        return resolve_item_descriptions(pages, metadata, compiled_catalog, plan=plan), events

    def result_events(events):
        if not events:
            return [status]
        events[-1]["item_hud_observation"] = dict(frame_ids=status["before_frame_ids"],
                                                 slots=status.get("hud_slots", ()))
        return events

    try:
        if type(maximum_age_ms) not in (int, float) or not 0 < maximum_age_ms <= 1000:
            raise ValueError("item HUD freshness gate is invalid")
        controller = context.tasker.controller
        frame = controller.post_screencap().wait().get()
        upstream = getattr(context, "gkh_hif_upstream_card_ui", False) is True
        captured = None if upstream else frame_captured_at(controller, frame)
        frame_id = frame_identifier(frame)
        status["before_frame_ids"] = [frame_id]
        detected = hud_reader(context, frame)
        observed = () if detected is None else tuple(detected)
        status["hud_slots"] = observed
        if observed:
            initial = checkpoint((frame,))
            if tuple(initial["frame_ids"]) != (frame_id,):
                raise ValueError("item HUD checkpoint did not certify the observed frame")
            items, sources, _ = resolve_item_inventory(
                observed, metadata, compiled_catalog, plan=plan, confirm=confirm)
        else:
            items, events = confirm()
            if (not events or events[-1].get("accepted") is not True
                    or events[-1].get("complete_list") is not True
                    or events[-1].get("returned_unchanged") is not True):
                raise ValueError("item detail did not confirm the inventory")
            sources = ["detail"] * len(items)
        if not detail_events:
            if captured is not None and not 0 <= (time.perf_counter() - captured) * 1000 <= maximum_age_ms:
                raise ValueError("item HUD observation is stale")
            status.update(accepted=True, complete_list=True, returned_unchanged=True, after_frame_ids=[frame_id])
        events = result_events(detail_events)
        events[-1].update(item_slot_sources=sources, item_hud_frame_id=frame_id)
        return items, events
    except StatusInspectionError as error:
        raise StatusInspectionError(str(error), result_events(error.events)) from error
    except ValueError as error:
        events = result_events(detail_events)
        events[-1].update(accepted=False, identity_count_resolution_error=str(error))
        raise StatusInspectionError(str(error), events) from error
