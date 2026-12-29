"""Idol Road opening and results for the Maa battle decision interface."""

import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .exam_hud import read_exam_rank_label
from .idol_road_formation import (
    FormationCard,
    FormationIdol,
    FormationOverview,
    read_formation_deck,
    formation_deck_at_edge,
    resolve_formation_idol,
    read_formation_overview,
    has_fourth_formation_memory,
)
from .live_core.tower_vision import read_ranked_columns as _read_hiro_live_ranking
from .high_score.decision_box import open_decision_box
from .high_score.gkms_master_forms import PLAN_CODES, card_form
from .high_score.gkms_shadow_adapter import ExamContext, TurnPlayHistory
from .high_score.gkms_shadow_mappings import CARD_FORMS


def _ranking_columns(player_rank):
    right = 710
    columns = []
    for rank in range(6, 0, -1):
        width = 127 if rank == player_rank else 69
        columns.append((right - width, right))
        right -= width + 2 + (13 if rank == 4 else 0)
    return columns[::-1]


def read_idol_road_live_ranking(image, read_number, *, hiro=False, include_columns=False):
    """Read the player's live score, with the fixed-layout Maa reader as fallback."""
    if image.shape != (1280, 720, 3):
        return None
    official = _read_hiro_live_ranking(image, read_number) if hiro else None
    result = official
    if official is None or official['score'] is None:
        fallback = _read_maa_live_ranking(image, read_number)
        if official is None or (fallback is not None and fallback['rank'] == official['rank']):
            result = fallback
    if include_columns or result is None:
        return result
    return {'rank': result['rank'], 'score': result['score']}


def _read_maa_live_ranking(image, read_number):
    layouts = [_ranking_columns(rank) for rank in range(1, 7)]
    # DMM outlines the player's wide column even while its fill changes.
    # A cyan animation can briefly fill two adjacent rival columns.
    white = (image[50:120].min(axis=2) >= 230).mean(axis=0)
    framed = []
    for index, columns in enumerate(layouts):
        left, right = columns[index]
        if white[left - 3:left + 11].max() >= .9 and white[right - 4:right + 5].max() >= .9:
            framed.append(index)
    if len(framed) == 1:
        player, = framed
    else:
        lane = cv2.cvtColor(image[50:120], cv2.COLOR_BGR2HSV)
        hue, saturation, value = (lane[..., channel] for channel in range(3))
        cyan = (85 <= hue) & (hue <= 105) & (saturation >= 120) & (value >= 150)
        ratios = [np.mean(cyan[:, columns[i][0] + 4:columns[i][1] - 40])
                  for i, columns in enumerate(layouts)]
        player = int(np.argmax(ratios))
        if ratios[player] < .15:
            return None
    scores = []
    for index, (left, right) in enumerate(layouts[player]):
        start, end = (left + 2, right + 8) if index == player else (left + 6, left + 80)
        scores.append(read_number(image, (start, 126, min(720, end) - start, 42)))
    if scores[player] is None and not any(scores):
        left = layouts[player][player][0]
        if read_number(image, (left + 7, 128, 41, 35)) == 0:
            scores[player] = 0
    for index in range(len(scores) - 1):
        score, following = scores[index:index + 2]
        if score is not None and following is not None and score < following:
            scores[index] = None
    return {'rank': player + 1, 'score': scores[player], 'scores': scores, 'source': 'maa_ranking'}


def read_idol_road_result(rows, *, idol_name=None, confirmed_next=False, allow_unscored=False, context_rows=()):
    """Bind a score to the player's badge or a unique named row on a tower ranking."""
    from .live_core.tower import is_result_overlay

    def fields(observations):
        return [(''.join(row.text.split()), row.box[0] + row.box[2] / 2, row.box[1] + row.box[3] / 2)
                for row in observations]

    points_column, context = fields(rows), fields(context_rows)
    tokens = points_column + context
    if any(is_result_overlay(text) for text, _, _ in tokens):
        return None
    badges = {int(match[1]) for text, x, y in tokens if x < 200 and 130 <= y <= 260
              and (match := re.fullmatch(r'([1-6])位?', text))}
    scores = sorted((y, int(match[1].replace(',', ''))) for text, _, y in points_column if 260 < y < 1080
                    and (match := re.fullmatch(r'(\d+|\d{1,3}(?:,\d{3})+)[Pp][tTlI1|]{0,2}', text)))
    if not scores or len(badges) > 1:
        return None
    labels = [(y, rank) for text, x, y in tokens if x < 150 and 260 < y < 1080
              and (rank := read_exam_rank_label(text)) is not None]
    failed = any('不合格' in text and x < 230 and 100 <= y <= 260 for text, x, y in tokens)
    # A light badge may be read as "R" or "8". Only an in-tower Next
    # button and the left ranking column establish this alternative layout.
    next_visible = confirmed_next or any('次へ' in text and 1080 <= y <= 1260 for text, _, y in tokens)
    has_place = any('位' in text and x < 200 and 130 <= y <= 260 for text, x, y in tokens)
    passed_page = next_visible and len(scores) >= 3 and (has_place or len({rank for _, rank in labels}) >= 3)
    if (failed and (badges or next_visible)) or (next_visible and any(rank > 3 for rank in badges)):
        return None
    own = None
    if idol_name:
        name = re.sub(r'\s+', '', idol_name)
        own_rows = {y for text, x, y in tokens if text == name and 180 < x < 500 and 300 < y < 1080}
        if own_rows:
            # The name can be cut off entirely in the narrow Pt crop. A
            # contradiction on the full image vetoes both score readers,
            # even if the Next button's text or the other ranks are missing.
            if max(own_rows) - min(own_rows) >= 52:
                return None
            own = sum(own_rows) / len(own_rows)
            ranks = {rank for y, rank in labels if abs(y - own) < 52}
            if (len(ranks) > 1 or (badges and ranks and badges != ranks)
                    or any(rank in badges and abs(y - own) >= 70 for y, rank in labels)):
                return None
            points = [score for y, score in scores if 0 < y - own < 70]
            if (passed_page or failed) and len(ranks) == len(points) == 1:
                rank, = ranks
                if (rank > 3) != failed:
                    return None
                result = dict(rank=rank, score=points[0])
                if failed:
                    result['failed'] = True
                return result
    if not badges:
        return dict(rank=None, score=None) if passed_page and allow_unscored else None
    rank, = badges
    rank_rows = [y for y, found in labels if found == rank]
    bound = [(y, score) for y, score in scores if any(abs(y - ry) < 55 for ry in rank_rows)]
    if len(bound) == 1 and (own is None or 0 < bound[0][0] - own < 70):
        return {'rank': rank, 'score': bound[0][1]}
    if (not rank_rows and len(scores) == 6 and len({y for y, _ in scores}) == 6
            and (own is None or 0 < scores[rank - 1][0] - own < 70)):
        # With all six entries present, the game lists them in rank order.
        return {'rank': rank, 'score': scores[rank - 1][1]}
    if allow_unscored and next_visible and len(scores) >= 3 and rank <= 3:
        return dict(rank=rank, score=None)
    return None


def read_idol_road_result_frame(ocr, image, *, idol_name=None, hiro=False, confirmed_next=None, allow_unscored=False):
    """Use the same player score columns in every Tower strategy."""
    labels = tuple(ocr(image, roi=(0, 130, 200, 950)))
    scores = tuple(ocr(image, roi=(206, 304, 153, 781)))
    buttons = tuple(ocr(image, roi=(0, 1080, 720, 168))) if hiro else ()
    narrow = labels + scores + buttons
    page = tuple(ocr(image, roi=(0, 0, 720, 1280))) if idol_name or confirmed_next is not None else ()
    if (result := read_idol_road_result(narrow, idol_name=idol_name, context_rows=page,
                                      confirmed_next=confirmed_next)) is not None:
        return result
    page = page or tuple(ocr(image))
    return read_idol_road_result(page, idol_name=idol_name, context_rows=narrow,
                                 confirmed_next=confirmed_next, allow_unscored=allow_unscored)


@dataclass(frozen=True)
class IdolRoadLoadout:
    overview: FormationOverview
    idol: FormationIdol
    cards: tuple[FormationCard, ...]


def read_idol_road_loadout(image, *, ocr, show_page, scroll_deck, identify, characters, idol_cards, initial_decks,
                          on_overview=None, resolve_idol=None):
    """Follow Hiro's two-page formation read inside the existing Maa task.

    ``show_page(point, number)`` uses the task's normal input and waits for
    that page, returning its current image. The final page is challenge-ready.
    With a fourth memory, ``scroll_deck(toward_bottom, swipe=...)`` waits for
    stable rows at each edge, swiping only when needed.
    Card art is identified in the actual plan, independently of the policy.
    ``resolve_idol`` may recover the identity from the main memory's unique card.
    """
    overview = read_formation_overview(ocr(image))
    if overview is None:
        raise ValueError('idol_road_formation_not_visible')
    if overview.page == 2:
        image = show_page(overview.previous_page, 1)
        overview = read_formation_overview(ocr(image))
    if overview is None or overview.page != 1:
        raise ValueError('idol_road_overview_not_visible')
    idol = resolve_formation_idol(overview, characters=characters, idol_cards=idol_cards,
                                  initial_decks=initial_decks)
    if idol is None and resolve_idol is None:
        raise ValueError('idol_road_formation_idol_unresolved')
    if on_overview is not None:
        on_overview(image, overview, idol)
    image = show_page(overview.next_page, 2)
    deck_page = read_formation_overview(ocr(image))
    if (deck_page is None or deck_page.page != 2
            or (overview.layer is not None and deck_page.layer is not None and overview.layer != deck_page.layer)):
        raise ValueError('idol_road_formation_deck_not_visible')
    plan = deck_page.recommended_plan or overview.recommended_plan
    if plan is None:
        if idol is None:
            idol = resolve_idol(overview, None, None)
            if idol is None:
                raise ValueError('idol_road_formation_idol_unresolved')
        plan = idol.plan

    def identify_card(frame, box, upgraded, column):
        return identify(frame, box, upgraded, plan, column)

    if has_fourth_formation_memory(image):
        if formation_deck_at_edge(image, True):
            bottom = scroll_deck(True, swipe=False)
            top = scroll_deck(False)
        else:
            top = scroll_deck(False, swipe=not formation_deck_at_edge(image, False))
            bottom = scroll_deck(True)
        cards = (read_formation_deck(top, identify_card, with_fourth=True)
                 + read_formation_deck(bottom, identify_card, after_scroll=True))
    else:
        cards = read_formation_deck(image, identify_card)
    if idol is None:
        main = next((card for card in cards if (card.row, card.column) == (0, 0) and card.card_id), None)
        idol = resolve_idol(overview, main, plan)
        if idol is None:
            raise ValueError('idol_road_formation_idol_unresolved')
    return IdolRoadLoadout(overview, idol, cards)


def _wire_card(kernel, card_id, upgraded, *, native=False):
    form = CARD_FORMS.get(card_id) or card_form(kernel.cards.get(card_id), upgraded, native=native)
    if form is None or bool(form[1]) != upgraded:
        raise ValueError(f'idol_road_card_form_unresolved:{card_id}')
    return form[:2]


class TowerExamContext(ExamContext):
    """UINet accepts an observed prefix; the planner can use a forecast."""

    use_host_legality = True

    def __init__(self, *args, observed_types, formation, rust_stage=None, **kwargs):
        super().__init__(*args, **kwargs)
        object.__setattr__(self, 'observed_types', observed_types)
        object.__setattr__(self, 'formation', formation)
        object.__setattr__(self, 'rust_stage', rust_stage)

    def observation(self, state, plan_type):
        from dataclasses import replace

        prefix = tuple(self.observed_types)
        if len(prefix) != state.turn:
            raise ValueError('idol_road_missing_observed_turn_attribute')
        attrs = {'vocal': 1, 'dance': 2, 'visual': 3}
        forecast = tuple(attrs[value] for value in state.turn_attributes)
        round_types = prefix[:-1] + forecast
        result = ExamContext.observation(replace(self, turn_types=round_types, observed_types=self.observed_types,
            formation=self.formation, rust_stage=self.rust_stage), state, plan_type)
        if prefix[-1] != forecast[0]:
            raise ValueError('idol_road_attribute_changed_before_decision')
        result['types'] = list(prefix)
        return result


def open_idol_road_battle(algorithm, *, loadout, kernel, opening, planning_seed, deadline, model=None,
                         observed_types=None, rust_stage=None):
    """Bind that formation to the live first HUD and open the chosen algorithm."""
    state = opening.state
    info = loadout.overview
    if (opening.plan_type is not loadout.idol.plan or state.turn != 1
            or state.turns_remaining != info.turns or state.max_stamina != info.max_stamina):
        raise ValueError('idol_road_opening_differs_from_formation')
    if (info.multiplier_permils is None or len(state.turn_attributes) != info.turns
            or loadout.idol.initial_cards is None
            or any(card.card_id is None for card in loadout.cards)):
        raise ValueError('idol_road_opening_data_incomplete')
    # The formation cards and the two off-page basic cards are separate
    # physical instances. The first hand removes instances from this inventory.
    expected = Counter(_wire_card(kernel, card.card_id, card.upgraded) for card in loadout.cards)
    expected.update(loadout.idol.initial_cards)
    observed = Counter(_wire_card(kernel, card.card_id, card.upgraded) for card in state.deck.all_cards)
    if observed != expected:
        raise ValueError('idol_road_opening_deck_differs_from_formation')
    attrs = {'vocal': 1, 'dance': 2, 'visual': 3}
    context_type = ExamContext if observed_types is None else TowerExamContext
    extra = {} if observed_types is None else dict(observed_types=observed_types, formation=loadout, rust_stage=rust_stage)
    context = context_type('tower', None, PLAN_CODES[opening.plan_type.value],
        tuple(attrs[value] for value in state.turn_attributes), info.multiplier_permils, (0, 0, 0),
        loadout.idol.idol_card_id, f'Idol Road formation and opening {opening.snapshot_id}', **extra)
    context.observation(state, opening.plan_type)
    upgrades = {card_id: card.upgrade_card_id for card_id, card in kernel.cards.items()
                if card.upgrade_card_id in kernel.cards}
    return open_decision_box(algorithm, kernel=kernel, opening=opening, context=context,
        history=TurnPlayHistory(state, (), context.source, upgrade_ids=upgrades), planning_seed=planning_seed, deadline=deadline,
        model=model)
