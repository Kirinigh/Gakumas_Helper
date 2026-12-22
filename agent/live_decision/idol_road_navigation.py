"""Choose a floor from the visible Idol Road tower overview."""

import re
import json
from uuid import uuid4
from difflib import SequenceMatcher
from pathlib import Path
from datetime import datetime, timezone, timedelta
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .exam_hud import battle_dialog_header


@dataclass(frozen=True)
class FloorOverview:
    number: int
    stars: int
    challenge: tuple[int, int] | None


def read_floor_overview(image, rows, challenge_box, *, idol=None):
    labels = [(''.join(row.text.split()), row.box[0] + row.box[2] // 2,
               row.box[1] + row.box[3] // 2) for row in rows]
    if not any('ステージ別ランキング' in label for label, _, _ in labels):
        return None
    if idol is not None and not any(label == ''.join(idol.split()) and x < 220 and y < 200
                                    for label, x, y in labels):
        return None
    # The stage printed in the left reward panel does not change with the carousel.
    centered = {int(label) for label, x, y in labels
                if label.isascii() and label.isdecimal() and 380 <= x <= 560 and 690 <= y <= 745}
    if len(centered) != 1:
        return None
    number = centered.pop()
    if number == 0:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    stars = 0
    for x in (382, 462, 540):
        hue, saturation, value = hsv[765:825, x - 30:x + 30].transpose(2, 0, 1)
        pink = ((hue >= 150) | (hue <= 8)) & (saturation >= 90) & (value >= 150)
        stars += int(pink.mean() >= .2)

    challenge = None
    if challenge_box is not None:
        left, top, width, height = challenge_box
        x, y = left + width // 2, top + height // 2
        hue, saturation = hsv[y - 20:y + 20, max(0, x - 100):x + 100, :2].transpose(2, 0, 1)
        orange = (hue >= 5) & (hue <= 22) & (saturation >= 150)
        if orange.mean() >= .55:
            challenge = (x, y)
    return FloorOverview(number, stars, challenge)


def tower_entry_header(image):
    """An orange strip ending at the bottom edge cannot have a dialog body."""
    band = battle_dialog_header(image)
    if band is not None and band[1] == image.shape[0]:
        # A real dialog can still be visible above the footer.
        return battle_dialog_header(image[:band[0]])
    return band


def read_tower_navigation(rows, idol, *, home_visible):
    """Hiro's home → contest → named idol route, using Maa OCR positions."""
    labels = [(''.join(row.text.split()).replace('ヘの道', 'への道'), row.box[0] + row.box[2] // 2,
               row.box[1] + row.box[3] // 2) for row in rows]
    if any('アイドルへの道' in text and y <= 120 for text, _, y in labels):
        progress = [(x, y) for text, x, y in labels if y > 600 and re.fullmatch(r'\d+/\d+', text)]
        names = {(text, x, y) for text, x, y in labels if len(text) >= 2 and not re.search(r'\d', text)
                 and any(abs(px - x) < 90 and 30 <= py - y <= 100 for px, py in progress)}
        key = ''.join(idol.split())
        scored = sorted((SequenceMatcher(None, text, key).ratio(), x, y) for text, x, y in names)
        if scored and scored[-1][0] >= .75 and (len(scored) == 1 or scored[-1][0] > scored[-2][0]):
            return 'idols', scored[-1][1:]
        if progress:
            return 'idol-list', tuple(sorted((text, x // 10, y // 10) for text, x, y in names))
        return None
    if (any('コンテスト' in text and 840 <= y <= 950 for text, _, y in labels)
            and any(y < 1000 and ('への道' in text or text == 'アイドル') for text, _, y in labels)):
        return 'contest', (148, 925)
    if home_visible():
        contest = {(x, y) for text, x, y in labels if text == 'コンテスト' and 430 <= x <= 570 and y > 1100}
        return 'home', contest.pop() if len(contest) == 1 else (496, 1177)
    return None


def tower_resume_button(image, ocr):
    """Hiro resumes the interrupted stage only from its own dialog."""
    if (band := battle_dialog_header(image)) is None:
        return None
    top, bottom = band
    start = max(0, top - 4)
    titles = ocr(image, roi=(20, start, 540, min(image.shape[0], bottom + 4) - start))
    title = ''.join(''.join(row.text.split()) for row in titles)
    if not re.search(r'[へヘ]の道再[開开]', title):
        return None
    return next((tuple(row.box) for row in ocr(image, roi=(0, 1000, 720, 280))
                 if row.box[1] > 1000 and row.text.strip() == '再開する'), None)


def tower_date_button(image, ocr, *, header=battle_dialog_header):
    from .hiro_runtime import hiro_module

    if header(image) is None:
        return None
    boxes = [(row.text, row.score, (x, y, x + w, y + h))
             for row in ocr(image) for x, y, w, h in (row.box,)]
    return hiro_module('loop.date_change').date_change_button(boxes)


def next_unseen_floor(origin, inspected):
    """Search toward higher floors up to the first locked one, then look below."""
    first_locked = min((number for number, floor in inspected.items() if floor.challenge is None),
                       default=max(inspected) + 2)
    for numbers in (range(origin + 1, first_locked), range(origin - 1, 0, -1)):
        for number in numbers:
            if number not in inspected:
                return number
    return None


def tower_game_day(now=None):
    """Hiro's 05:00 JST daily reset, independent of the computer's time zone."""
    jst = timezone(timedelta(hours=9))
    current = datetime.now(jst) if now is None else now.astimezone(jst)
    return (current - timedelta(hours=5)).date().isoformat()


# The large floor number below the result heading (Hiro's result LAYER_BOX).
TOWER_RESULT_LAYER_ROI = (280, 385, 160, 85)


def read_tower_clear_title(rows):
    titles = set()
    for row in rows:
        x, y, w, h = row.box
        x, y = x + w / 2, y + h / 2
        text = ''.join(row.text.split()).upper()
        if 180 <= x <= 540 and 150 <= y <= 320 and text in ('CLEAR', 'PERFECT'):
            titles.add(text)
    return next(iter(titles)) if len(titles) == 1 else None


def read_tower_clear_result(image, rows, *, ocr, layer=None):
    """Bind the result title and floor before interpreting the stars."""
    if getattr(image, 'shape', ()) != (1280, 720, 3) or (title := read_tower_clear_title(rows)) is None:
        return None
    # Read the complete number in one crop. Full-page detection can split its
    # digits into separate boxes or return them out of reading order.
    floor_pattern = r'[1-9][0-9]?'
    number_rows = tuple(ocr(image, roi=TOWER_RESULT_LAYER_ROI, expected=floor_pattern, only_rec=True))
    if len(number_rows) != 1:
        return None
    number = number_rows[0].text.strip()
    if not re.fullmatch(floor_pattern, number) or (layer is not None and int(number) != layer):
        return None
    # Hiro identifies PERFECT as the three-star result. Stars can still be
    # animating when that authoritative title has already appeared.
    if title == 'PERFECT':
        return int(number), 3
    # Sample the inside of each badge. A wide window shifted toward the center
    # also picks up the neighboring pink badge and the artwork around the gray one.
    hsv = cv2.cvtColor(image[550:615], cv2.COLOR_BGR2HSV)
    stars = 0
    for x in (210, 360, 510):
        hue, saturation, value = hsv[:, x - 36:x + 36].transpose(2, 0, 1)
        pink = ((hue >= 150) | (hue <= 8)) & (saturation >= 80) & (value >= 150)
        stars += int(pink.mean() >= .2)
    return (int(number), stars) if stars in (1, 2) else None


def read_tower_clear_stars(image, rows, *, ocr, layer=None):
    result = read_tower_clear_result(image, rows, ocr=ocr, layer=layer)
    return result[1] if result is not None else None


def tower_exam_menu(image):
    """Find the three white menu bars on a normalized, unobscured exam frame."""
    if getattr(image, 'shape', ()) != (1280, 720, 3):
        return None
    white = image[1176:1225, 640:666].min(axis=2) >= 215
    rows = np.flatnonzero(white.mean(axis=1) >= .85)
    if rows.size == 0:
        return None
    bars = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    if len(bars) != 3 or any(not 2 <= len(bar) <= 6 for bar in bars):
        return None
    centers = [int(bar.mean()) for bar in bars]
    if any(not 11 <= gap <= 15 for gap in np.diff(centers)):
        return None
    return 653, 1176 + centers[1]


def tower_exam_retry(image, ocr):
    """The in-exam sheet places retry immediately to the right of retire."""
    if getattr(image, 'shape', ()) != (1280, 720, 3):
        return None
    # Check the white X strokes, not the animated artwork behind the sheet.
    offsets = np.arange(-18, 19)
    for direction in (-1, 1):
        stroke = image[1216 + offsets, 624 + direction * offsets]
        if (stroke.min(axis=1) >= 210).mean() < .85:
            return None
    rows = ocr(image, roi=(32, 890, 656, 257))
    labels = [(''.join(row.text.split()), row.box) for row in rows]
    if not any(text in ('クリア条件', '最高スコア') and 985 <= y + h // 2 <= 1045
               for text, (_, y, _, h) in labels):
        return None
    matches = [box for text, box in labels if text == '再挑戦']
    if len(matches) != 1:
        return None
    x, y, width, height = matches[0]
    if 360 <= x and x + width <= 525 and 1064 <= y and y + height <= 1144:
        return x + width // 2, y + height // 2
    return None


def tower_retry_selected(image, label):
    """Read the radio itself. OCR can include it in the text box or leave it out."""
    x, y, width, height = label
    center = y + height // 2
    if not 980 <= center <= 1090:
        return False
    radio = 83 if x + width // 2 < 360 else 389
    crop = image[center - 14:center + 15, radio - 12:radio + 13]
    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    orange = (hue >= 7) & (hue <= 26) & (saturation >= 165) & (value >= 190)
    return int(np.count_nonzero(orange)) >= 75


def sample_retry_target(image, ocr, *, rebuild, confirm, ok_box):
    """Recognize only the free in-exam restart sheet, including its discard warning."""
    roi = tower_retry_dialog_roi(image)
    if roi is None or ok_box is None or type(rebuild) is not bool or type(confirm) is not bool:
        return None
    x, y, w, h = ok_box
    ok_center = x + w // 2, y + h // 2
    if not (380 <= ok_center[0] <= 630 and 1120 <= ok_center[1] <= 1200):
        return None
    # This exact warning refers to the current sample attempt. Other dialogs
    # mentioning discard, retirement or additional costs must never qualify.
    expected = {'再挑戦確認', 'ステージを再挑戦しますか?', '進行中のデータは破棄されます',
                '編成して再挑戦', '同じ編成で再挑戦'}
    fields = {}
    left_edge, top, width, height = roi
    for row in ocr(image, roi=roi):
        x, y, w, h = row.box
        if x + w <= left_edge or x >= left_edge + width or y + h <= top or y >= top + height:
            continue
        text = ''.join((row.text or '').split()).replace('？', '?').lstrip('※')
        if y >= 1110 and text in ('OK', 'キャンセル', '戻る'):
            continue
        if text not in expected or text in fields:
            return None
        fields[text] = row.box
    if fields.keys() != expected:
        return None
    left, right = fields['編成して再挑戦'], fields['同じ編成で再挑戦']
    if not (left[0] < 187 < left[0] + left[2] < 360 < right[0] < 505 < right[0] + right[2]
            and abs(left[1] - right[1]) < 15):
        return None
    label = left if rebuild else right
    if not confirm:
        center = label[1] + label[3] // 2
        if 980 <= center <= 1090:
            return (187 if rebuild else 505), center
        return None
    if not tower_retry_selected(image, label) or tower_retry_selected(image, right if rebuild else left):
        return None
    return ok_center


def tower_retry_dialog_roi(image):
    """Locate the orange header and the attached white body before reading it."""
    if getattr(image, 'shape', ()) != (1280, 720, 3):
        return None
    header = battle_dialog_header(image)
    if header is None:
        return None
    top, band_end = header
    # The right inner edge remains uncovered by the text and footer buttons.
    edge = image[band_end:, 665:685]
    white = ((edge.min(axis=2) >= 226) & (np.ptp(edge, axis=2) <= 32)).mean(axis=1) >= .8
    starts = np.flatnonzero(white[:24])
    if not starts.size:
        return None
    start = int(starts[0])
    ends = np.flatnonzero(~white[start:])
    if not ends.size or not 140 <= int(ends[0]) <= 450:
        return None
    bottom = band_end + start + int(ends[0])
    return 27, top, 666, bottom - top


@dataclass(frozen=True)
class TowerLoadoutCache:
    """Hiro's saved formation, bound to the game instance showing the result."""

    directory: Path
    game_created_at: int

    @property
    def path(self):
        return self.directory / f'loadout-{self.game_created_at}.json'

    def save(self, loadout, timeline, item_ids, stage):
        from route.ownership import write_hif_record

        write_hif_record(self.path, dict(version=2, loadout=asdict(loadout),
            timeline=[asdict(row) for row in timeline.values()],
            items=list(item_ids), stage=stage.identity if stage else None))

    def save_engine(self, loadout):
        from route.ownership import write_hif_record

        # Version 2 has no per-instance customization evidence.
        write_hif_record(self.path, dict(version=3, day=loadout.day, formation=loadout.document,
                                         observed_formation=loadout.observed))

    def reserve_engine_retry(self, loadout, attempts):
        # Consume this result before OK, even if its receipt is lost.
        from route.ownership import write_hif_record, locked_hif_record

        with locked_hif_record(self.path):
            raw = json.loads(self.path.read_bytes())
            if (raw.get('version') != 3 or raw.get('day') != loadout.day or loadout.day != tower_game_day()
                    or raw.get('formation') != loadout.document or raw.get('retry_pending')):
                raise ValueError('idol_road_engine_resume_unverified')
            attempts.require_engine_retry(loadout, raw.get('retry_series'), raw.get('active'))
            raw['retry_pending'] = True
            raw.pop('opening', None)
            raw.pop('committed_position', None)
            write_hif_record(self.path, raw)

    @staticmethod
    def _opening_key(frame):
        return [frame.turns, frame.attribute, frame.score, frame.stamina, frame.genki,
                list(frame.hand), [list(row) for row in frame.drinks], list(frame.playable),
                None if frame.available_drinks is None else list(frame.available_drinks),
                [list(row) for row in frame.statuses],
                [[slot.slot, slot.kind, slot.effect_type, slot.card_id, slot.value, slot.unit, slot.turns,
                  list(slot.alternatives), slot.debuff] for slot in frame.status_slots]]

    def opening_matches(self, frame):
        return json.loads(self.path.read_bytes()).get('opening') == self._opening_key(frame)

    def has_opening(self):
        return self.path.is_file() and json.loads(self.path.read_bytes()).get('opening') is not None

    def has_verified_formation(self):
        return self.path.is_file() and json.loads(self.path.read_bytes()).get('version') in (2, 3)

    def require_active_strategy(self, algorithm):
        # Older native policies would drop the per-card evidence. Recommended
        # play (no algorithm) would use an independent screen retry counter.
        if algorithm != 'gakumas-engine' and self.path.is_file():
            raw = json.loads(self.path.read_bytes())
            if raw.get('version') == 3 and raw.get('active'):
                raise ValueError('idol_road_engine_active_strategy_mismatch')

    def committed_position(self):
        if self.path.is_file():
            raw = json.loads(self.path.read_bytes())
            if raw.get('active'):
                return raw.get('committed_position')
        return None

    def record_position(self, position):
        from route.ownership import write_hif_record, locked_hif_record

        with locked_hif_record(self.path):
            raw = json.loads(self.path.read_bytes())
            if position is None:
                if raw.pop('committed_position', None) is None:
                    return
            elif raw.get('active'):
                if raw.get('version') == 3 and position.get('algorithm') == 'gakumas-engine':
                    if raw.get('retry_pending') or raw.get('day') != tower_game_day():
                        raise ValueError('idol_road_engine_resume_unverified')
                    position = dict(position, receipt=raw['active'])
                raw['committed_position'] = position
            else:
                return
            write_hif_record(self.path, raw)

    def active_id(self):
        if self.path.is_file():
            return json.loads(self.path.read_bytes()).get('active')
        return None

    def retry_series_id(self):
        if self.path.is_file():
            return json.loads(self.path.read_bytes()).get('retry_series')
        return None

    def active_loadout(self):
        if self.active_id() is not None:
            return self.load()[0]
        return None

    def _edit_screen_challenge(self, update):
        from route.ownership import write_hif_record, locked_hif_record

        with locked_hif_record(self.path):
            raw = json.loads(self.path.read_bytes()) if self.path.is_file() else {}
            stored = raw.get('screen_challenge')
            day = tower_game_day()
            current = stored if stored is not None and stored['day'] == day else None
            progress = update(current)
            if progress is not None:
                progress = {**progress, 'day': day}
            if progress != stored:
                if progress is None:
                    raw.pop('screen_challenge', None)
                else:
                    raw['screen_challenge'] = progress
                write_hif_record(self.path, raw)
        return progress

    def start_screen_challenge(self, layer, idol=None, *, sample_id=None, require_new=False):
        def start(prior):
            current = dict(layer=layer, idol=idol, count=0, best=0, result=None)
            if sample_id is None and not require_new:
                return current
            if not isinstance(sample_id, str) or not sample_id or not idol or type(layer) is not int or layer <= 0:
                raise ValueError('采样局身份不完整')
            if prior is not None:
                identity = prior.get('sample_id'), prior.get('idol'), prior.get('layer')
                if require_new or identity != (sample_id, idol, layer):
                    raise ValueError('当前挑战尚未结束，不能替换为采样局')
                return prior
            return {**current, 'sample_id': sample_id}

        progress = self._edit_screen_challenge(start)
        if require_new:
            return progress

    def cancel_sample_start(self, reserved):
        """Release only the unchanged, newly claimed sample before its first dispatch."""
        def cancel(prior):
            if (not prior or prior != reserved or not prior.get('sample_id') or prior.get('count') != 0
                    or prior.get('result') is not None or prior.get('retry_pending')):
                raise ValueError('采样局预留已变化，未清除挑战记录')
            return None

        self._edit_screen_challenge(cancel)

    @staticmethod
    def _require_sample(prior, layer, idol, sample_id):
        # _edit_screen_challenge has already excluded records from other game days.
        if (not prior or type(layer) is not int or not isinstance(sample_id, str) or not sample_id
                or prior.get('sample_id') != sample_id or not idol or prior.get('idol') != idol
                or prior.get('layer') != layer or prior.get('result') is not None):
            raise ValueError('采样局与当前挑战记录不符，未点击')

    def check_sample_retry(self, layer, idol, sample_id, limit, *, reserve):
        """Charge the sampling attempt once in the active game instance's retry ledger."""
        def check(prior):
            self._require_sample(prior, layer, idol, sample_id)
            if prior.get('retry_pending'):
                raise ValueError('采样再挑战已提交或待核对，未重复点击')
            # The Maa limit includes the first attempt. A sample spends that attempt before restart.
            if type(limit) is not int or type(prior.get('count')) is not int or not 0 <= prior['count'] < limit - 1:
                raise ValueError('idol_road_retry_limit_reached')
            return {**prior, 'count': prior['count'] + 1, 'retry_pending': True} if reserve else prior

        self._edit_screen_challenge(check)

    def finish_sample_challenge(self, layer, idol, sample_id):
        """Release only the reserved sample after the caller has confirmed its destination."""
        def finish(prior):
            self._require_sample(prior, layer, idol, sample_id)
            if prior.get('retry_pending') is not True:
                raise ValueError('未预留采样再挑战，不能清除当前挑战')
            return None

        self._edit_screen_challenge(finish)

    def screen_challenge(self, *, retry=False):
        # A legitimate same-formation dialog implies one previous result,
        # even when the current game was started outside this task.
        def current(prior):
            progress = prior or dict(layer=None, count=0, best=0, result=None)
            return {**progress, 'count': max(progress['count'], int(retry))}

        return self._edit_screen_challenge(current)

    def screen_exam_opened(self):
        self._edit_screen_challenge(lambda prior: {**prior, 'result': None} if prior is not None else None)

    def finish_screen_challenge(self):
        self._edit_screen_challenge(lambda _: None)

    def screen_result(self, attempts, run, layer, result, *, cleared, stars):
        frame = [result.rank, result.score, stars]
        verdict = None

        def settle(prior):
            nonlocal verdict
            if prior is not None and layer is not None and prior['layer'] not in (None, layer):
                prior = None
            previous = prior['result'] if prior is not None else None
            # A restart may return to the same result, or one step later to
            # its star page (which has no ranking numbers).
            same = previous is not None and previous[2] == stars and all(
                before is None or after is None or before == after for before, after in zip(previous[:2], frame[:2]))
            count, best = (prior['count'], prior['best']) if prior is not None else (0, 0)
            stage = layer if layer is not None or prior is None else prior['layer']
            run.tries[stage] = count - int(same)
            run.best[stage] = best
            if best:
                run.cleared.add(stage)
            verdict = attempts.verdict(run, stage, cleared, stars)
            observed = [after if after is not None else before for before, after in zip(previous, frame)] if same else frame
            return dict(layer=stage, idol=prior.get('idol') if prior is not None else None,
                        count=run.tries[stage], best=run.best[stage], result=observed)

        self._edit_screen_challenge(settle)
        return verdict

    def update_opening(self, frame):
        from route.ownership import write_hif_record, locked_hif_record

        with locked_hif_record(self.path):
            raw = json.loads(self.path.read_bytes())
            if frame is None:
                if raw.pop('opening', None) is None:
                    return
            else:
                raw.pop('committed_position', None)
                raw.pop('retry_pending', None)
                raw['opening'] = self._opening_key(frame)
                receipt = uuid4().hex
                if not raw.get('active'):
                    raw['retry_series'] = receipt
                raw['active'] = receipt
            write_hif_record(self.path, raw)

    def finish(self):
        from route.ownership import write_hif_record, locked_hif_record

        with locked_hif_record(self.path):
            raw = json.loads(self.path.read_bytes())
            if raw.pop('active', None) is not None:
                raw.pop('retry_series', None)
                raw.pop('opening', None)
                raw.pop('committed_position', None)
                write_hif_record(self.path, raw)

    def load(self, *, require_verified=False):
        from .idol_road_battle import IdolRoadLoadout
        from .idol_road_timeline import TowerTurnHint
        from .idol_road_formation import FormationCard, FormationIdol, FormationOverview
        from .high_score.contracts import PlanType

        if not self.path.is_file():
            raise ValueError('idol_road_retry_saved_formation_missing')
        raw = json.loads(self.path.read_bytes())
        if raw.get('version') == 3:
            from .idol_road_engine import engine_formation

            if raw.get('retry_pending'):
                raise ValueError('idol_road_engine_resume_unverified')
            # An imported or finished formation cannot stand in for a live reading.
            observed = raw.get('observed_formation') if raw.get('active') else None
            return engine_formation(raw['formation'], raw['day'], observed=tuple(observed) if observed else None)
        if raw.get('version') not in (1, 2) or (require_verified and raw['version'] != 2):
            raise ValueError('idol_road_retry_saved_formation_version')
        loadout = raw['loadout']
        overview = loadout['overview']
        for key in ('multiplier_permils', 'next_page', 'previous_page'):
            if overview[key] is not None:
                overview[key] = tuple(overview[key])
        if overview['recommended_plan'] is not None:
            overview['recommended_plan'] = PlanType(overview['recommended_plan'])
        idol = loadout['idol']
        idol['plan'] = PlanType(idol['plan'])
        if idol['initial_cards'] is not None:
            idol['initial_cards'] = tuple(tuple(card) for card in idol['initial_cards'])
        formation = IdolRoadLoadout(FormationOverview(**overview), FormationIdol(**idol),
                                    tuple(FormationCard(**row) for row in loadout['cards']))
        timeline = {row['turn']: TowerTurnHint(**row) for row in raw['timeline']}
        return formation, timeline, tuple(raw['items']), raw['stage']


@dataclass(frozen=True)
class TowerAttempts:
    directory: Path
    limit: int
    target_stars: int = 3

    def _path(self, formation):
        icon = re.fullmatch(r'i_card-([a-z0-9]+)-\d-\d+', formation.idol.idol_card_id)
        layer = formation.overview.layer
        if icon is None or type(layer) is not int or layer < 1:
            raise ValueError('idol_road_attempt_identity_unread')
        return self.stage_path(icon[1], layer)

    def stage_path(self, idol_code, layer):
        return self.directory / f'{tower_game_day()}-tower_001-{idol_code}-{layer}.json'

    @staticmethod
    def _results(path):
        if not path.exists():
            return []
        return json.loads(path.read_bytes())['results']

    def allowed(self, formation, *, series=None):
        return sum(row.get('series') == series for row in self._results(self._path(formation))) < self.limit

    def require_engine_retry(self, formation, series, receipt):
        results = self._results(self._path(formation))
        if (not series or not receipt or not results or results[-1].get('receipt') != receipt
                or results[-1].get('series') != series or results[-1].get('stars', 0) >= self.target_stars):
            raise ValueError('idol_road_engine_resume_unverified')
        if sum(row.get('series') == series for row in results) >= self.limit:
            raise ValueError('idol_road_retry_limit_reached')

    def record(self, formation, result, *, series=None):
        from route.ownership import write_hif_record, locked_hif_record

        path = self._path(formation)
        with locked_hif_record(path):
            results = self._results(path)
            entry = dict(rank=result.rank, score=result.score)
            if series is not None:
                entry['series'] = series
            results.append(entry)
            write_hif_record(path, dict(results=results))
        return sum(row.get('series') == series for row in results)

    def hiro_result(self, formation, result, *, stars, receipt=None, series=None):
        """Feed persisted game results and the new result into Hiro's TowerRun."""
        return self.stage_result(self._path(formation), formation.overview.layer, result, stars=stars,
                                 receipt=receipt, series=series)

    def stage_result(self, path, layer, result, *, stars, receipt=None, series=None):
        from route.ownership import write_hif_record, locked_hif_record

        from .hiro_runtime import hiro_module

        run = hiro_module('runtime.tower').TowerRun(tower_id=path.stem[11:].rsplit('-', 1)[0])
        with locked_hif_record(path):
            results = self._results(path)
            matched = next((index for index, trial in enumerate(results)
                            if receipt is not None and trial.get('receipt') == receipt), None)
            if matched is not None:
                series = results[matched].get('series')
            # Keep the daily settlement history. Only outcomes from this
            # sequence of a fresh challenge and its retries spend its budget.
            prior = [row for row in results[:matched] if row.get('series') == series]
            run.tries[layer] = len(prior)
            if any(trial['rank'] in (1, 2, 3) or trial.get('stars', 0) > 0 for trial in prior):
                run.cleared.add(layer)
            observed_stars = [trial['stars'] for trial in prior if 'stars' in trial]
            if observed_stars:
                run.best[layer] = max(observed_stars)
            if matched is not None:
                # The task can resume on the same result with a different goal.
                recorded = results[matched]
                stars = recorded.get('stars', 0)
                return self.verdict(run, layer, stars > 0 or recorded['rank'] in (1, 2, 3), stars)
            cleared = not getattr(result, 'failed', False) and (stars > 0 or result.rank in (1, 2, 3))
            verdict = self.verdict(run, layer, cleared, stars)
            entry = dict(rank=result.rank, score=result.score, stars=stars)
            if series is not None:
                entry['series'] = series
            if receipt is not None:
                entry.update(receipt=receipt, verdict=verdict)
            results.append(entry)
            write_hif_record(path, dict(results=results))
        return verdict

    def verdict(self, run, layer, cleared, stars):
        run.after_result(layer, cleared=cleared, stars=stars)
        if cleared and stars >= self.target_stars:
            return 'next'
        # Maa exposes the retry limit and star target as task settings.
        if run.tries[layer] < self.limit:
            if layer in run.gave_up_three:
                run.gave_up_three.remove(layer)
            return 'retry'
        return 'next' if run.best[layer] >= self.target_stars else 'stop'
