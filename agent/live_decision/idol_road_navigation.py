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
from .live_core.tower import TowerRun, record_result, is_result_overlay
from .live_core.tower_vision import overview_stars


@dataclass(frozen=True)
class FloorOverview:
    number: int
    stars: int
    challenge: tuple[int, int] | None
    total_layers: int | None = None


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
    stars = overview_stars(hsv)

    challenge = None
    if challenge_box is not None:
        left, top, width, height = challenge_box
        x, y = left + width // 2, top + height // 2
        hue, saturation = hsv[y - 20:y + 20, max(0, x - 100):x + 100, :2].transpose(2, 0, 1)
        orange = (hue >= 5) & (hue <= 22) & (saturation >= 150)
        if orange.mean() >= .55:
            challenge = (x, y)
    # The left star counter shows the overall total (e.g. /81), above the
    # separate achievement counter. It bounds navigation, not unlock status.
    limits = {int(match[1]) // 3 for text, x, y in labels if 90 <= x <= 205 and 390 <= y <= 480
              and (match := re.fullmatch(r'\d*[/／](\d+)', text)) and int(match[1]) % 3 == 0
              and int(match[1]) >= number * 3}
    return FloorOverview(number, stars, challenge, limits.pop() if len(limits) == 1 else None)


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
    from agent.production.vision import textnorm as vision_textnorm


    if header(image) is None:
        return None
    rows = [(''.join(row.text.split()), row.box) for row in ocr(image)]
    if not any(word in text for text, _ in rows for word in ('日付変更', '日付が変わりました', 'データ更新')):
        return None
    # Keep the same kana/OCR tolerance as the title-screen recovery handler.
    contains = vision_textnorm.contains
    return next(((x + w // 2, y + h // 2) for text, (x, y, w, h) in rows if contains(text, 'タイトルへ')), None)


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
        if is_result_overlay(row.text):
            return None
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


def tower_retry_selected(image, label, *, opposite=False):
    """Read the radio itself. OCR can include it in the text box or leave it out."""
    x, y, width, height = label
    center = y + height // 2
    if not 980 <= center <= 1090:
        return False
    radio = 83 if (x + width // 2 < 360) != opposite else 389
    crop = image[center - 14:center + 15, radio - 12:radio + 13]
    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    orange = (hue >= 7) & (hue <= 26) & (saturation >= 165) & (value >= 190)
    return int(np.count_nonzero(orange)) >= 75


@dataclass(frozen=True)
class RetryButtons:
    label: tuple[int, int]
    ok: tuple[int, int] | None
    selected: bool
    opposite: bool

    @property
    def confirmation(self):
        return self.ok if self.selected and not self.opposite else None


def sample_retry_target(image, ocr, *, rebuild, confirm, ok_box):
    buttons = sample_retry_buttons(image, ocr, rebuild=rebuild, ok_box=ok_box)
    if buttons is not None:
        return buttons.confirmation if confirm else buttons.label
    return None


def sample_retry_buttons(image, ocr, *, rebuild, ok_box):
    """Recognize only the free in-exam restart sheet, including its discard warning."""
    roi = tower_retry_dialog_roi(image)
    if roi is None or ok_box is None:
        return None
    from .live_core.tower import sample_retry_label

    label = sample_retry_label(ocr(image, roi=roi), rebuild=rebuild)
    if label is None:
        return None
    center = label[1] + label[3] // 2
    x, y, w, h = ok_box
    ok = x + w // 2, y + h // 2
    if not (380 <= ok[0] <= 630 and 1120 <= ok[1] <= 1200):
        ok = None
    return RetryButtons((187 if rebuild else 505, center), ok, tower_retry_selected(image, label),
                        tower_retry_selected(image, label, opposite=True))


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
        from agent.route.ownership import write_hif_record

        snapshot = asdict(loadout)
        # "Current season" describes this frame only. Keep the v2 wire format.
        snapshot['overview'].pop('season_label', None)
        write_hif_record(self.path, dict(version=2, loadout=snapshot,
            timeline=[asdict(row) for row in timeline.values()],
            items=list(item_ids), stage=stage.identity if stage else None))

    def save_engine(self, loadout):
        from agent.route.ownership import write_hif_record

        # Version 2 has no per-instance customization evidence.
        write_hif_record(self.path, dict(version=3, day=loadout.day, formation=loadout.document,
                                         observed_formation=loadout.observed))

    def reserve_engine_retry(self, loadout, attempts):
        # Consume this result before OK, even if its receipt is lost.
        from agent.route.ownership import write_hif_record, locked_hif_record

        with locked_hif_record(self.path):
            raw = json.loads(self.path.read_bytes())
            if (raw.get('version') != 3 or raw.get('day') != loadout.day or loadout.day != tower_game_day()
                    or raw.get('formation') != loadout.document or raw.get('retry_pending')):
                raise ValueError('idol_road_engine_resume_unverified')
            attempts.require_engine_retry(loadout, raw.get('retry_series'), raw.get('active'))
            raw['retry_pending'] = True
            raw.pop('active_exam', None)
            raw.pop('opening', None)
            raw.pop('opening_hold', None)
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

    def read_opening_hold(self):
        from .live_core.screen_receipt import restore

        if self.path.is_file():
            return restore(json.loads(self.path.read_bytes()).get('opening_hold'))
        return None

    def record_opening_hold(self, pending):
        """The first dealt card may ask for a target before the first HUD."""
        from agent.route.ownership import write_hif_record, locked_hif_record

        with locked_hif_record(self.path):
            raw = json.loads(self.path.read_bytes())
            if pending is not None:
                raw['opening_hold'] = pending
            elif raw.pop('opening_hold', None) is None:
                return
            write_hif_record(self.path, raw)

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
        from agent.route.ownership import write_hif_record, locked_hif_record

        with locked_hif_record(self.path):
            raw = json.loads(self.path.read_bytes())
            if position is None:
                if raw.pop('committed_position', None) is None:
                    return
            elif raw.get('active'):
                if position.get('receipt', raw['active']) != raw['active']:
                    raise ValueError('考试输入前态已变化，保留原有回执。')
                if raw.get('version') == 3 and position.get('algorithm') == 'gakumas-engine':
                    if raw.get('retry_pending') or raw.get('day') != tower_game_day():
                        raise ValueError('idol_road_engine_resume_unverified')
                raw['committed_position'] = dict(position, receipt=raw['active'])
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

    def read_exam_journal(self, *, screen):
        """A screen run belongs to its existing challenge, a model run to its opening."""
        if not self.path.is_file():
            return None
        raw = json.loads(self.path.read_bytes())
        if screen:
            prior = raw.get('screen_challenge') or {}
            return prior.get('exam') if prior.get('day') == tower_game_day() else None
        return raw.get('active_exam') if raw.get('active') else None

    def pending_policy(self, requested):
        """Finish the prior exam with its actual receipt owner, without changing the menu."""
        if not self.path.is_file():
            return requested
        raw = json.loads(self.path.read_bytes())
        position = raw.get('committed_position') or {}
        if raw.get('active') and position.get('pending'):
            return position['algorithm']
        screen = raw.get('screen_challenge') or {}
        if screen.get('day') == tower_game_day() and (screen.get('exam') or {}).get('screen_pending'):
            return screen['exam'].get('algorithm', requested)
        journal = raw.get('active_exam') or {}
        if raw.get('active') and journal.get('screen_pending'):
            return journal.get('algorithm', requested)
        return requested

    def record_exam_journal(self, data, *, screen):
        from agent.route.ownership import write_hif_record, locked_hif_record

        if data['finished'] and not self.path.is_file():
            # A result-only hand-back can arrive after the owner retired the attempt.
            return
        if screen:
            self._edit_screen_challenge(lambda old: dict(old, exam=data) if old else None)
            return
        with locked_hif_record(self.path):
            raw = json.loads(self.path.read_bytes())
            if not raw.get('active') or raw.get('retry_pending'):
                return
            raw['active_exam'] = data
            # A fallback can enter on a changed hand. Only a real new
            # intent supersedes the idle model, never just a mask change.
            if data['finished'] or (data.get('screen_pending')
                                    and not (raw.get('committed_position') or {}).get('pending')):
                raw.pop('committed_position', None)
                raw.pop('opening', None)
            write_hif_record(self.path, raw)

    def _edit_screen_challenge(self, update):
        from agent.route.ownership import write_hif_record, locked_hif_record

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

    def start_screen_challenge(self, layer, idol=None):
        self._edit_screen_challenge(lambda _: dict(layer=layer, idol=idol, count=0, best=0, result=None))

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
        from agent.route.ownership import write_hif_record, locked_hif_record

        with locked_hif_record(self.path):
            raw = json.loads(self.path.read_bytes())
            if frame is None:
                hold = raw.pop('opening_hold', None)
                if raw.pop('opening', None) is None and hold is None:
                    return
            else:
                raw.pop('committed_position', None)
                raw.pop('active_exam', None)
                raw.pop('retry_pending', None)
                raw['opening'] = self._opening_key(frame)
                receipt = uuid4().hex
                if not raw.get('active'):
                    raw['retry_series'] = receipt
                raw['active'] = receipt
            write_hif_record(self.path, raw)

    def finish(self):
        from agent.route.ownership import write_hif_record, locked_hif_record

        with locked_hif_record(self.path):
            raw = json.loads(self.path.read_bytes())
            if raw.pop('active', None) is not None:
                raw.pop('active_exam', None)
                raw.pop('retry_series', None)
                raw.pop('opening', None)
                raw.pop('opening_hold', None)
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
        from agent.route.ownership import write_hif_record, locked_hif_record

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
        """Count one real settlement in its original challenge series."""
        return self.stage_result(self._path(formation), formation.overview.layer, result, stars=stars,
                                 receipt=receipt, series=series)

    def stage_result(self, path, layer, result, *, stars, receipt=None, series=None):
        from agent.route.ownership import write_hif_record, locked_hif_record

        run = TowerRun(tower_id=path.stem[11:].rsplit('-', 1)[0])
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
        return record_result(run, layer, cleared, stars, limit=self.limit, target_stars=self.target_stars)
