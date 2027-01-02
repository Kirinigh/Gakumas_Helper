"""HIF transitions and qualifier memory readback on the active Maa task.

Memory regions, icon masks and vote thresholds follow matto49/hiro-gakumas-hero
df0d2ae9 tools/play_game.py (AGPL-3.0-or-later). The reader uses the current
task's pixels and OCR only.
"""

import re
import json
import time
from types import SimpleNamespace
from pathlib import Path
from functools import partial
from collections import Counter

import cv2
import numpy as np

from agent.production.paths import resource
from agent.production.vision import hif, ocr
from agent.production.runtime import nav, play, finish, opening
from agent.production.loop.errors import ResumeBlocked
from agent.live_decision.ocr_nodes import read_ocr_node
from agent.production.devices.base import DeviceError
from agent.production.loop.date_change import DataLinkBlocked
from agent.live_decision.live_core.device import MaaDevice, maa_route

from .cultivation_run import _resume_hif_save, run_cultivation_segment
from .qualifier_result import qualifier_certificate
from .cultivation_opening import _memory_columns


def _read_ocr(context, image):
    name = 'ProduceHifCurrentIntervalOCR'
    h, w = image.shape[:2]
    return read_ocr_node(context, image, name, override={'recognition': 'OCR',
                        'roi': [0, 0, w, h], 'expected': '.+'}, all_results=True).rows


def _icon_end(image, left, top, right, bottom):
    # A clipped icon can form several short runs. Count occupied columns
    # across the leading 48 pixels, independently of the separators below.
    icon = image[max(top, 0):bottom, max(left, 0):min(left + 48, right)]
    if icon.size:
        mask = cv2.inRange(cv2.cvtColor(icon, cv2.COLOR_BGR2HSV), (0, 120, 150), (179, 255, 255))
        solid = np.flatnonzero(np.count_nonzero(mask, axis=0) >= max(4, len(icon) // 4))
        if len(solid) >= 8:
            return left + int(solid[-1]) + 1


def _memory_fields(image, boxes, read):
    """Yield (x, value) only from the stat row, skipping the growth percentages."""
    from agent.production.vision.pages import icon_runs

    def digits(x, end):
        sample = image[top:bottom, x:end]
        if not sample.size:
            return ''
        zoom = cv2.resize(sample, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        return ''.join(re.sub(r'\D', '', label) for label, _, _ in read(zoom))

    for text, _, bounds in boxes:
        left, top, right, bottom = map(int, bounds)
        if left <= 330 or not 470 <= (top + bottom) // 2 <= 520 or '%' in text:
            continue
        # Joined Da/Vi boxes can have a second icon between the digits.
        if len(re.sub(r'\D', '', text)) > 4 and len(runs := icon_runs(image, bounds)) >= 2:
            for index, (_, stop) in enumerate(runs):
                end = runs[index + 1][0] if index + 1 < len(runs) else right
                value = digits(stop + 1, end)
                if 3 <= len(value) <= 4:
                    yield (stop + 1 + end) // 2, int(value)
            continue
        edge = _icon_end(image, left, top, right, bottom)
        if edge is not None and right - edge > 20:
            value = digits(edge + 1, right)
            if 3 <= len(value) <= 4:
                text = value
        if number := re.fullmatch(r'\D*(\d{3,4})\D*', text.replace(',', '').replace(' ', '')):
            yield (left + right) // 2, int(number[1])


def _memory_sample(image, boxes, read):
    from .prestart_memory import _CONFIRM_COLUMNS

    if not any('開始確認' in label or '本戦へ' in label for label, _, _ in boxes):
        return None
    # A merged box can also hide the icon positions. Retry all three
    # columns on the same pixels, without mixing reads from two frames.
    columns = [('', 0., (left, 475, right, 510)) for left, right in _CONFIRM_COLUMNS]
    for regions in (boxes, columns):
        values = sorted(_memory_fields(image, regions, read))
        if len(values) >= 3:
            return tuple(value for _, value in values[:3])


def _read_qualifier_memory(device, *, sleep=time.sleep):
    """At most eight observations, three complete samples, two votes per stat."""
    def read(image):
        return ocr.ocr_boxes(image, scale=1.5)

    samples = []
    for _ in range(8):
        image = device.screenshot()
        if result := _memory_sample(image, read(image), read):
            samples.append(result)
            if len(samples) == 3:
                break
        sleep(1.)
    if len(samples) < 2:
        return None
    stats = []
    for readings in zip(*samples, strict=True):
        value, count = Counter(readings).most_common(1)[0]
        if count < 2:
            return None
        stats.append(value)
    return tuple(stats)


def _resume_dialog(finish, frame):
    # The title can arrive before the button during the slide-in animation.
    if finish.rr.resume_button(frame.texts) is not None or finish.nav.find(frame, 'Produce.ButtonResume') is not None:
        return 'Produce.ButtonResume'
    if finish.rr.resume_title(frame.texts):
        return 'プロデュース再開'


def _resume_entry(finish, frame, hit, qualifier_memory):
    if _resume_dialog(finish, frame):
        return finish.resume_produce
    at_login = (hit.name == 'TRANSITION' and (hit.fields or {}).get('kind') == 'login_bonus'
                or finish.at_title([t.text for t in frame.texts]))
    # The qualifier has ended. The main save can still appear after leaving
    # the title screen or opening Produce from home.
    if qualifier_memory is not None:
        return finish.leave_title if at_login else None
    if at_login or hit.name == 'home' or finish.nav.at_home(frame):
        return finish.resume_produce
    return None


def _chained_finals_page(rt):
    """Hiro --chained waits for the selection result, never starts another trip from home."""
    start = rt.clock()
    while True:
        frame = rt.screen.shot()
        if opening.on_finals_page(frame):
            return frame
        if rt.clock() - start >= 6.:
            return None
        rt.sleep(.5)


def run_hif_campaign(device, read_ocr, *, skin, enter, play_exam, log,
                     main_attr=None, standalone_memory=None, save_frame=None, opening_submitted=None,
                     reward_policy='hiro', resume_qualifier=False, resume_segment=None, trace_root=None,
                     produce_policy=None, refill_finals=None):
    """Keep the same task, exam callback and observation source through both segments."""
    run = partial(run_cultivation_segment, device, read_ocr, skin=skin, main_attr=main_attr,
                  play_exam=play_exam, save_frame=save_frame, reward_policy=reward_policy,
                  trace_root=trace_root, produce_policy=produce_policy)
    route = _HifCampaign(device, run, enter, log, trace_root, opening_submitted,
                         standalone_memory, resume_qualifier, resume_segment)
    with maa_route(device, read_ocr) as rt:
        if resume_qualifier:
            return route.resume(rt, refill_finals)
        return route.proceed(rt)


class _HifCampaign:
    """Only the current landing can transfer control. Starts and pending inputs live on the task."""

    def __init__(self, device, run, enter, log, trace_root, submitted, memory, resume, segment):
        self.device, self.run, self.enter, self.log = device, run, enter, log
        self.submitted, self.memory = submitted, memory
        self.resuming, self.resume_segment = resume, segment
        self.trace_root = Path(trace_root) if trace_root is not None else None
        self.entered_save = self.eliminated = False

    def stopped(self, mode, reason):
        self.log(dict(event='hiro_hif_segment_stopped', mode=mode, reason=str(reason)))
        return 3

    def resume_main(self, scene):
        pending = getattr(getattr(self.device, 'route_receipts', None), 'pending', None)
        position = self.trace_root / 'qualify/native-exam.json' if self.trace_root else None
        if ((pending and pending.get('segment') == 'qualify')
                or (position and position.is_file() and json.loads(position.read_bytes()).get('pending') is not None)):
            return self.stopped('qualify', '选拔操作尚未核实，不能切入本战。')
        self.resume_segment = 'main'
        self.log(dict(event='hiro_hif_resume_segment', segment='main', scene=scene))
        return self.segment('main')

    def segment(self, mode, memory=(), *, chained=False):
        def record(data):
            # Only an actual exit counts. A failed exam can still restart.
            if mode == 'qualify' and data['event'] == 'exam_failed':
                self.eliminated = True
            self.log(data)

        def setup(rt):
            nonlocal chained
            # Use the observed landing once. A title recovery can then re-enter normally.
            at_result, chained = chained, False
            try:
                with opening.bind(chained_finals=at_result):
                    self.enter(rt, mode, memory)
            except ResumeBlocked:
                if (mode == 'main' and self.resuming and self.memory is not None
                        and (dialog := _resume_dialog(finish, rt.screen.shot()))):
                    self.log(dict(event='hiro_hif_resume_segment', segment='main', scene=dialog))
                    return 'resume'
                raise

        resume = mode == self.resume_segment or (mode == 'qualify' and self.resuming)
        if resume and mode == 'qualify':
            report = getattr(getattr(self.device, 'route_receipts', None), 'report', {})
            self.eliminated = ((report.get('defeat') or {}).get('exam') or '').startswith('qualify-')
        try:
            self.run(mode=mode, enter=None if resume else setup, log=record, resume_saved=resume,
                     opening_submitted=partial(self.submitted, mode) if self.submitted is not None else None,
                     entered_save=self.entered_save and resume)
        except (ResumeBlocked, DeviceError) as error:
            if resume and mode == 'qualify' and getattr(error, 'hif_finals_scene', None):
                raise  # The qualifier verified a finals strip or ranking after the resume dialog.
            return self.stopped(mode, error)
        if self.eliminated:
            if getattr(self.device, 'accept_hif_defeat', False) is True:
                self.log(dict(event='hiro_hif_finals_skipped', reason='qualifier_eliminated'))
                return 0
            return self.stopped(mode, 'qualifier_eliminated')
        return 0

    def open_save(self, rt, entry):
        """Use the same upstream day-change loop before any segment owns a buffered Session."""
        frame = scene = None

        def landing():
            nonlocal frame, scene
            frame = rt.screen.shot()
            hit = rt.classify(frame.img)
            self.entered_save = entry is finish.resume_produce
            if not self.entered_save and _resume_dialog(finish, frame):
                # Login rewards can uncover a resume dialog on the landing page.
                _resume_hif_save(rt)
                self.entered_save = True
                frame = rt.screen.shot()
                hit = rt.classify(frame.img)
            scene = hit.name
            if self.entered_save and scene in ('LOADING', 'TRANSITION', 'unknown'):
                _resume_hif_save(rt)
                frame = rt.screen.shot()
                scene = rt.classify(frame.img).name

        recovery = SimpleNamespace(
            recover=lambda kind, detail: self.log(dict(event='hiro_runtime_diagnostic', level='WARNING',
                                                       source=kind, message=detail)),
            flush=lambda: None,
        )
        resume = _resume_hif_save if entry is finish.resume_produce else entry
        play.segment_with_date_changes(rt, recovery, new=None, resume=partial(resume, rt), play_until=landing)
        return frame, scene

    def resume(self, rt, refill_finals):
        from .hif_exam import HifRanking

        rt.classify = HifRanking(rt.classify)
        frame = rt.screen.shot()
        hit = rt.classify(frame.img)
        scene = hit.name
        paid_main = self.submitted and self.submitted('main')
        if paid_main and refill_finals and refill_finals(rt, frame):
            # Only an observed refusal of that start reopens the confirmation.
            self.resume_segment = None
            return self.segment('main', tuple(map(str, self.memory or ())), chained=True)
        if (self.resume_segment == 'main' and not paid_main and self.memory is None
                and scene in ('EXAM', 'HIF_EXAM') and self.trace_root
                and (self.trace_root / 'qualify/native-exam.json').is_file()
                and not (self.trace_root / 'main/native-exam.json').is_file() and hif.qualifier_marker(frame.img)):
            self.resume_segment = 'qualify'
            self.log(dict(event='hiro_hif_resume_segment', segment='qualify', scene=scene))
        known_main = self.resume_segment == 'main' or paid_main
        entry = None if known_main else _resume_entry(finish, frame, hit, self.memory)
        if entry is not None:
            try:
                frame, scene = self.open_save(rt, entry)
            except (ResumeBlocked, DeviceError, DataLinkBlocked) as error:
                return self.stopped('resume', error)
        at_finals = opening.on_finals_page(frame)
        if known_main and at_finals:
            return self.stopped('main', '本战开始已提交，仍显示开局页面。')
        after_memory = self.memory is not None and (self.entered_save or scene in opening.IN_PRODUCE_PAGES)
        if known_main or not at_finals and (
                after_memory or scene in ('HIF_FINALS_RANKING', 'HIF_ROUND_INTERVAL')
                or scene in ('EXAM', 'HIF_EXAM') and hif.is_finals_strip(frame.img)):
            return self.resume_main(scene)
        return self.proceed(rt, frame if at_finals else None)

    def selected_memory(self, frame):
        # An observation from the confirmation is evidence only. It never becomes a new instruction.
        self.log(dict(event='hiro_hif_selected_qualifier_memory', memory=_memory_columns(frame, ())))

    def proceed(self, rt, finals_frame=None):
        if self.memory is None and finals_frame is None:
            try:
                status = self.segment('qualify')
            except ResumeBlocked as error:
                self.entered_save = True
                return self.resume_main(error.hif_finals_scene)
            if status != 0:
                self.log(dict(event='hiro_hif_campaign_message', message='选拔未完成，保留当前进度。'))
                return 3
            if self.eliminated:
                return 0
            finals_frame = _chained_finals_page(rt)
            if finals_frame is None:
                self.log(dict(event='hiro_hif_finals_skipped', reason='not_on_finals_page'))
                return 0
        if self.memory is None:
            if opening.on_finals_step1(finals_frame):
                def observe_selected(runtime, _expected):
                    self.selected_memory(runtime.screen.frame)

                with opening.bind(check_main_memory=observe_selected):
                    return self.segment('main', chained=True)
            self.selected_memory(finals_frame)
        expected = tuple(map(str, self.memory or ()))
        if expected:
            self.log(dict(event='hiro_hif_campaign_message', message=f'本战核对选拔回忆 {expected}'))
        return self.segment('main', expected, chained=finals_frame is not None)


def finish_qualifier_memory(ui, frame):
    """Claim the certificate and memory and read the newly selected stats."""
    from .qualifier_result import finish_qualifier

    if not qualifier_certificate(frame):
        raise ValueError('qualifier settlement was not identified')
    if not resource('assets/pack/ui/templates.json').is_file():
        return finish_qualifier(ui, frame)
    device = MaaDevice(ui.context, ui.authorised, log=ui.attempts.append)
    with maa_route(device, lambda image: _read_ocr(ui.context, image), clock=ui.clock, sleep=ui.sleep) as rt:
        finish.finish_produce_end(rt)
        current = rt.screen.frame
        if nav.at_home(current):
            return dict(status='settled', boundary='home')
        if not opening.on_start_confirm(current):
            raise ValueError('选拔结算后未到达 HIF 本战确认页')
        memory = _read_qualifier_memory(device, sleep=ui.sleep)
        result = dict(status='settled', boundary='next_start')
        if memory is not None:
            result['selected_memory'] = dict(zip(('Vo', 'Da', 'Vi'), memory, strict=True))
        return result
