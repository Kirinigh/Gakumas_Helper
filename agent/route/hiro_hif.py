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
from agent.live_decision.hiro_maa_device import HiroMaaDevice, hiro_maa_route

from .hiro_cultivation import _resume_hiro_hif, _hiro_diagnostics, run_hiro_cultivation
from .qualifier_result import qualifier_certificate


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


def _read_hiro_memory(device, *, sleep=time.sleep):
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


def run_hiro_hif_campaign(device, read_ocr, *, skin, enter, play_exam, log,
                          main_attr=None, standalone_memory=None, save_frame=None, opening_submitted=None,
                          reward_policy='hiro', resume_qualifier=False, resume_segment=None, trace_root=None,
                          produce_policy=None):
    """Run the qualifier → confirmed memory → finals sequence in one Maa task.

    enter receives the current runtime, segment and Hiro's verified memory
    expectation. It owns the native, once-only AP submission for the segment.
    """
    entered_save = False

    def resume_main(scene):
        nonlocal resume_segment
        pending = getattr(getattr(device, 'route_receipts', None), 'pending', None)
        position = Path(trace_root) / 'qualify' / 'native-exam.json' if trace_root is not None else None
        if ((pending and pending.get('segment') == 'qualify')
                or (position and position.is_file() and json.loads(position.read_bytes()).get('pending') is not None)):
            log(dict(event='hiro_hif_segment_stopped', mode='qualify', reason='选拔操作尚未核实，不能切入本战。'))
            return 3
        resume_segment = 'main'
        log(dict(event='hiro_hif_resume_segment', segment='main', scene=scene))
        return segment('main')

    def segment(mode, memory=()):
        eliminated = False

        def record(data):
            nonlocal eliminated
            # Only Hiro's final exit counts. The earlier failed score can
            # still be followed by a retry in the same qualifier.
            if mode == 'qualify' and data['event'] == 'exam_failed':
                eliminated = True
            log(data)

        def setup(rt):
            try:
                enter(rt, mode, memory)
            except ResumeBlocked:
                # An ordinary home screen can reveal an existing save only
                # after Hiro opens Produce. Continue through its normal resume.
                if (mode == 'main' and resume_qualifier and standalone_memory is not None
                        and (dialog := _resume_dialog(finish, rt.screen.shot()))):
                    log(dict(event='hiro_hif_resume_segment', segment='main', scene=dialog))
                    return 'resume'
                raise

        try:
            resuming = mode == resume_segment or (mode == 'qualify' and resume_qualifier)
            run_hiro_cultivation(device, read_ocr, mode=mode, skin=skin, main_attr=main_attr,
                enter=None if resuming else setup, play_exam=play_exam, log=record, save_frame=save_frame,
                opening_submitted=(lambda: opening_submitted(mode)) if opening_submitted is not None else None,
                reward_policy=reward_policy, resume_saved=resuming,
                entered_save=entered_save and resuming, trace_root=trace_root, produce_policy=produce_policy)
        except (ResumeBlocked, DeviceError) as error:
            if resuming and mode == 'qualify' and getattr(error, 'hif_finals_scene', None):
                # The resume dialog can land on a transition. Defer the
                # segment switch until the finals strip or ranking is seen.
                raise
            log(dict(event='hiro_hif_segment_stopped', mode=mode, reason=str(error)))
            return 3
        if eliminated:
            log(dict(event='hiro_hif_segment_stopped', mode=mode, reason='qualifier_eliminated'))
            return 3
        return 0

    def selected_memory():
        with hiro_maa_route(device, read_ocr), _hiro_diagnostics(log):
            memory = _read_hiro_memory(device)
        log(dict(event='hiro_hif_selected_qualifier_memory', memory=memory))
        if not memory:
            log(dict(event='hiro_hif_segment_stopped', mode='main', reason='qualifier_memory_unread'))
        return memory

    # A confirmed memory or the visible confirmation page supersedes
    # qualifier entry. Only the existing opening transaction may spend AP.
    qualifier_done = standalone_memory is not None
    with hiro_maa_route(device, read_ocr) as rt:
        if resume_qualifier:
            from .hiro_hif_exam import HifRanking

            rt.classify = HifRanking(rt.classify)
            frame = rt.screen.shot()
            hit = rt.classify(frame.img)
            scene = hit.name
            known_main = resume_segment == 'main' or (opening_submitted and opening_submitted('main'))
            resume_entry = None if known_main else _resume_entry(finish, frame, hit, standalone_memory)
            if resume_entry is not None:
                # Both saves share the same home screen. Use Hiro's resume
                # flow before choosing which segment owns the visible exam.
                def landing():
                    nonlocal frame, scene, entered_save
                    frame = rt.screen.shot()
                    hit = rt.classify(frame.img)
                    entered_save = resume_entry is finish.resume_produce
                    if not entered_save and _resume_dialog(finish, frame):
                        # After title or login rewards the resume dialog can
                        # first become visible on the landing screen.
                        _resume_hiro_hif(rt)
                        entered_save = True
                        frame = rt.screen.shot()
                        hit = rt.classify(frame.img)
                    scene = hit.name
                    if entered_save and scene in ('LOADING', 'TRANSITION', 'unknown'):
                        # The resume button can disappear during loading.
                        # Hiro's second pass recognizes the in-produce page.
                        _resume_hiro_hif(rt)
                        frame = rt.screen.shot()
                        scene = rt.classify(frame.img).name

                # Recovery is logged immediately, before either segment owns a buffered session.
                recovery = SimpleNamespace(
                    recover=lambda kind, detail: log(dict(event='hiro_runtime_diagnostic', level='WARNING',
                                                          source=kind, message=detail)),
                    flush=lambda: None,
                )
                try:
                    resume = _resume_hiro_hif if resume_entry is finish.resume_produce else resume_entry
                    play.segment_with_date_changes(rt, recovery, new=None, resume=lambda: resume(rt), play_until=landing)
                except (ResumeBlocked, DeviceError, DataLinkBlocked) as error:
                    log(dict(event='hiro_hif_segment_stopped', mode='resume', reason=str(error)))
                    return 3
            at_finals_start = opening.on_finals_page(frame)
            after_memory = standalone_memory is not None and (entered_save or scene in opening.IN_PRODUCE_PAGES)
            if known_main:
                if at_finals_start:
                    log(dict(event='hiro_hif_segment_stopped', mode='main', reason='本战开始已提交，仍显示开局页面。'))
                    return 3
                resume_segment = 'main'
            elif not at_finals_start and (after_memory or scene in ('HIF_FINALS_RANKING', 'HIF_ROUND_INTERVAL') or
                    scene in ('EXAM', 'HIF_EXAM') and hif.is_finals_strip(frame.img)):
                resume_segment = 'main'
            if resume_segment == 'main':
                return resume_main(scene)
            if at_finals_start and standalone_memory is None:
                if opening.on_finals_step1(frame):
                    # Hiro first selects the idol. The three memory attributes
                    # become readable on the following confirmation page.
                    check_memory = opening.memory_check()

                    def check_selected(runtime, expected):
                        nonlocal standalone_memory
                        if not expected:
                            if standalone_memory is None:
                                standalone_memory = selected_memory()
                            if not standalone_memory:
                                raise ResumeBlocked('qualifier_memory_unread')
                            expected = tuple(map(str, standalone_memory))
                        check_memory(runtime, expected)

                    with opening.bind(check_main_memory=check_selected):
                        return segment('main')
                qualifier_done = True
        if not qualifier_done:
            try:
                status = segment('qualify')
            except ResumeBlocked as error:
                entered_save = True
                return resume_main(error.hif_finals_scene)
            if status != 0:
                log(dict(event='hiro_hif_campaign_message', message='选拔未完成，保留当前进度。'))
                return 3
        memory = standalone_memory if standalone_memory is not None else selected_memory()
        if not memory:
            log(dict(event='hiro_hif_campaign_message', message='未读到本战确认页的选拔回忆。'))
            return 3
        expected = tuple(str(int(value)) for value in memory)
        log(dict(event='hiro_hif_campaign_message', message=f'本战核对选拔回忆 {expected}'))
        return segment('main', expected)


def finish_hiro_qualifier(ui, frame):
    """Claim the certificate and memory and read the newly selected stats."""
    from .qualifier_result import finish_qualifier

    if not qualifier_certificate(frame):
        raise ValueError('qualifier settlement was not identified')
    if not resource('assets/pack/ui/templates.json').is_file():
        return finish_qualifier(ui, frame)
    device = HiroMaaDevice(ui.context, ui.authorised, log=ui.attempts.append)
    with hiro_maa_route(device, lambda image: _read_ocr(ui.context, image), clock=ui.clock, sleep=ui.sleep) as rt:
        finish.finish_produce_end(rt)
        current = rt.screen.frame
        if nav.at_home(current):
            return dict(status='settled', boundary='home')
        if not opening.on_start_confirm(current):
            raise ValueError('Hiro qualifier settlement did not reach the HIF main confirmation')
        memory = _read_hiro_memory(device, sleep=ui.sleep)
        result = dict(status='settled', boundary='next_start')
        if memory is not None:
            result['selected_memory'] = dict(zip(('Vo', 'Da', 'Vi'), memory, strict=True))
        return result
