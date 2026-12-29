"""Anomaly's first status slot and gauge, from the same image as the hand."""

import cv2

from ..idol_road_status import VisibleStatus

_GAUGE = 'FullPowerPointRoot/FullPowerPointBase/FullPowerGauge/Value'


def read_stance(image, slots, *, cache, lesson):
    """Keep Hiro's recognizer, thresholds and cache. Lessons have a higher rail."""
    from agent.production.vision import stance as vision
    from agent.production.vision import region_cache as vision_region_cache
    x1, y1, x2, y2 = vision.REGION
    shift = 0
    if lesson:
        from agent.production.vision import layout
        try:
            shift = round(layout.center(layout.EXAM, _GAUGE)[1] - layout.center('ExamTypeView', _GAUGE)[1])
        except KeyError:
            return None, slots

    def recognize():
        # Translate only the corner read by Hiro. Leave the source pixels and
        # all other HUD readers, including the separate lesson counter, alone.
        aligned = (cv2.copyMakeBorder(image[:y2 - shift, :x2], shift, 0, 0, 0, cv2.BORDER_CONSTANT)
                   if shift else image)
        return vision.read_stance(aligned)

    region = image[y1 - shift:y2 - shift, x1:x2]
    raw = vision_region_cache.cached(cache, 'stance', region, recognize)
    if raw is None:
        return None, slots
    shown = {key: raw[key] for key in ('type', 'step', 'full_power_point')}
    # A covered icon beside a visible gauge also displaces a spurious
    # slot-zero enchant. The other slots keep their GKH metadata and order.
    first = tuple(VisibleStatus(row['slot'], row['kind'], row['type'], None, row['value'],
                                row['unit'], None, (), False, False) for row in vision.merge_slot([], raw))
    return shown, first + tuple(slot for slot in slots if slot.slot != 0)


def overlay_stance(observation, shown):
    """Project only observed values into the policy view, leaving the native state intact."""
    if not shown or observation['exam'].get('plan') in (2, 3):  # Sense and Logic. Tower uses 0.
        return observation
    view = observation.copy()
    # A missing digit does not establish a new (kind, step) pair. A visible
    # reset, in contrast, is explicitly (None, 0).
    if shown.get('step') is not None:
        view['stance'] = [shown['type'], shown['step']]
    points = shown.get('full_power_point')
    if points is not None:
        view['status'] = [row for row in observation['status'] if row[0] != 'full_power_point']
        if points:
            view['status'].append(['full_power_point', float(points), -1])
    return view
