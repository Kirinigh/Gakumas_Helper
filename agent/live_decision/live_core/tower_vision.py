"""Tower page and score readers. Every crop belongs to the supplied image."""

import cv2

from ..hif_upstream_ui import HIF_SKIP_RECOGNITION


def overview_stars(hsv):
    """Count the centre of each floor badge, excluding the idol's coloured background."""
    stars = 0
    for x in (394, 471, 549):
        hue, saturation, value = hsv[779:815, x - 18:x + 18].transpose(2, 0, 1)
        pink = ((hue >= 150) | (hue <= 8)) & (saturation >= 90) & (value >= 150)
        stars += int(pink.mean() >= .2)
    return stars


def ranking_number(image, roi, *, numbers, outlined, player_score=None):
    """Use one physical column in both Maa's battle host and the six-player exam reader."""
    x, y, width, height = roi
    if width > 100 and player_score is not None:
        try:
            result, _ = player_score(image, (x, y, x + width, y + height))
        except (ImportError, RuntimeError):
            result = None
        if result is not None:
            # Portraits can split the leading glyphs. Restore them only when
            # both the outline and single-line read agree in the same column.
            full = outlined(image, roi)
            if (full is not None and full > result and str(full).endswith(str(result))
                    and numbers(image, roi, only_rec=True) == full):
                return full
            return result
    score = outlined(image, roi)
    if score is not None and score >= 100_000 and width > 100:
        extended = outlined(image, (x, y, min(width + 8, image.shape[1] - x), height))
        if extended is not None and extended // 10 == score:
            return extended
        # A bright edge can obscure one trailing digit even in the wider crop.
        single_line = numbers(image, roi, only_rec=True)
        if single_line is not None and single_line // 10 == score:
            return single_line
    return score if score is not None else numbers(image, roi)


def _rank_layout(image, vision):
    """Prefer the observed qualifying divider over the ordinary tower layout."""
    strip = cv2.cvtColor(image[:170], cv2.COLOR_BGR2HSV)
    first = None
    for cut in vision.CUTS:
        rank, _ = vision._frame_rank(strip, cut)
        if rank is None:
            # Only the wide player cell is relevant in each candidate layout.
            cells = (vision.layout(i, cut)[i - 1] for i in range(1, vision.ROWS + 1))
            strength, rank = max((vision._cyan(strip, left, right), i) for i, left, right in cells)
            if strength < vision.ME_CYAN_MIN:
                continue
        columns = vision.layout(rank, cut)
        first = first or (rank, columns)
        if vision._divider_line(strip, columns[cut - 1][2], columns[cut][1]):
            return rank, columns
    return first


def read_ranked_columns(image, read_number):
    """Apply the pinned column geometry directly to the host's digit reader."""
    from agent.production.vision import tower as vision
    layout = _rank_layout(image, vision)
    if layout is None:
        return None
    player, columns = layout
    y, bottom = vision.SCORE_Y
    scores = []
    for rank, left, right in columns:
        # The last player glyph can protrude through the right outline.
        x, end = (left + 2, right + 8) if rank == player else (left + 6, left + 80)
        score = read_number(image, (x, y, min(image.shape[1], end) - x, bottom - y))
        if scores and scores[-1] is not None and score is not None and scores[-1] < score:
            scores[-1] = None
        scores.append(score)
    return dict(rank=player, score=scores[player - 1], scores=scores, source='hiro_ranking')


def _has_player(image, vision, in_tower):
    if vision.my_rank(image, white_frame=in_tower)[0] is not None:
        return True
    if not in_tower:
        # Hajime LEGEND also has a six-player strip with a white outline.
        return False
    from ..idol_road_battle import read_idol_road_live_ranking

    return read_idol_road_live_ranking(image, lambda *_: None) is not None


def tower_exam_visible(image, *, in_tower, context, classify):
    """Use the turn disk and Maa controls only for an already known tower run."""
    from agent.production.vision import pages as vision_pages
    from agent.production.vision import hajime as vision_hajime

    if getattr(image, 'shape', ()) != (1280, 720, 3):
        return False
    from agent.production.vision import hif
    from agent.production.vision import tower as vision
    title = hif._match(image, 'hif_exam_remaining_turns', (0, 0, 160, 45))[0] >= vision.TURNS_MIN
    if not title and (not in_tower or not callable(getattr(context, 'run_recognition', None))):
        return False
    if (hif.is_finals_strip(image)
            or hif._match_white(image, 'hif_exam_breakthrough', hif.TOP_STRIP)[0] >= hif.BREAKTHROUGH_MIN
            or not _has_player(image, vision, in_tower)):
        return False
    if title:
        return True
    if (not vision_hajime.lesson_turns_shown(image)
            or vision_pages.dialog_header(image) is not None):
        return False
    health = context.run_recognition('ProduceRecognitionHealthFlag', image)
    if health is None or not health.hit:
        return False
    node = 'ProduceRecognitionSkipRound'
    skip = context.run_recognition(node, image, pipeline_override={node: HIF_SKIP_RECOGNITION})
    return skip is not None and skip.hit and classify(image) in ('EXAM', 'TOWER_EXAM', 'unknown')
