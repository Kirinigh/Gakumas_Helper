"""Pinned Hiro HIF transitions over Maa's active Produce task."""

import sys
from types import SimpleNamespace
from pathlib import Path

from agent.live_decision.ocr_nodes import read_ocr_node
from agent.live_decision.hiro_runtime import hiro_module, hiro_route_file, hiro_hif_campaign
from agent.live_decision.hiro_maa_device import HiroMaaDevice, hiro_maa_route

from .hiro_cultivation import _replace, _resume_hiro_hif, _hiro_diagnostics, run_hiro_cultivation
from .qualifier_result import qualifier_certificate


def _read_ocr(context, image):
    name = 'ProduceHifCurrentIntervalOCR'
    h, w = image.shape[:2]
    return read_ocr_node(context, image, name, override={'recognition': 'OCR',
                        'roi': [0, 0, w, h], 'expected': '.+'}, all_results=True).rows


def _read_hiro_memory(campaign, device):
    from .prestart_memory import _CONFIRM_COLUMNS

    tools = hiro_module('tool_device')
    factory, system = tools.open_tool_device, campaign.sys
    parse = campaign.parse_memory_img

    def read_columns(image, boxes, ocr):
        observed = parse(image, boxes, ocr)
        if observed is not None:
            return observed
        # Full-frame recognition can merge adjacent attributes into one
        # number. Give Hiro its three unlabeled regions on the same image.
        # Only its icon crop and digit reader can supply the missing values.
        regions = [('', 0., (left, 475, right, 510)) for left, right in _CONFIRM_COLUMNS]
        return parse(image, regions, ocr)

    tools.open_tool_device = lambda: device
    campaign.sys = SimpleNamespace(path=sys.path[:])
    try:
        with _replace(campaign, 'parse_memory_img', read_columns):
            return campaign.read_memory()
    finally:
        tools.open_tool_device, campaign.sys = factory, system


def _resume_button_visible(finish, frame):
    return finish.rr.resume_button(frame.texts) is not None or finish.nav.find(frame, 'Produce.ButtonResume') is not None


def _resume_entry(finish, frame, hit, qualifier_memory):
    # A visible resume button owns an active save, even if OCR missed the label.
    if _resume_button_visible(finish, frame):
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
                          reward_policy='hiro', resume_qualifier=False, resume_segment=None, trace_root=None):
    """Run Hiro's qualifier → confirmed memory → finals campaign in Maa.

    enter receives the current runtime, segment and Hiro's verified memory
    expectation. It owns the native, once-only AP submission for the segment.
    """
    from contextlib import ExitStack

    campaign = hiro_hif_campaign()
    loop = hiro_module('runtime.loop')
    device_errors = hiro_module('devices.base')
    entered_save = False

    def segment(mode, trace, common, extra):
        memory = tuple(extra[1].split(',')) if extra else ()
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
            except loop.ResumeBlocked:
                # An ordinary home screen can reveal an existing save only
                # after Hiro opens Produce. Continue through its normal resume.
                if (mode == 'main' and resume_qualifier and standalone_memory is not None
                        and _resume_button_visible(hiro_module('runtime.finish'), rt.screen.shot())):
                    log(dict(event='hiro_hif_resume_segment', segment='main', scene='Produce.ButtonResume'))
                    return 'resume'
                raise

        try:
            resuming = mode == resume_segment or (mode == 'qualify' and resume_qualifier)
            run_hiro_cultivation(device, read_ocr, mode=mode, skin=skin, main_attr=main_attr,
                enter=None if resuming else setup, play_exam=play_exam, log=record, save_frame=save_frame,
                opening_submitted=(lambda: opening_submitted(mode)) if opening_submitted is not None else None,
                reward_policy=reward_policy, resume_saved=resuming,
                entered_save=entered_save and resuming, trace_root=trace_root)
        except (loop.ResumeBlocked, device_errors.DeviceError) as error:
            log(dict(event='hiro_hif_segment_stopped', mode=mode, reason=str(error)))
            return 3
        if eliminated:
            log(dict(event='hiro_hif_segment_stopped', mode=mode, reason='qualifier_eliminated'))
            return 3
        return 0

    def probe(kind):
        if kind != 'memory':
            raise ValueError('unexpected Hiro campaign probe')
        with hiro_maa_route(device, read_ocr), _hiro_diagnostics(log):
            memory = _read_hiro_memory(campaign, device)
        log(dict(event='hiro_hif_selected_qualifier_memory', memory=memory))
        if not memory:
            log(dict(event='hiro_hif_segment_stopped', mode='main', reason='qualifier_memory_unread'))
        return {'memory': memory}

    args = ['--idol', skin, '--no-settings-check']
    # Hiro parses a string here. Keep the resolver on segment() so the
    # decider can see the attribute selected later by automatic formation.
    initial_attr = main_attr() if callable(main_attr) else main_attr
    if initial_attr:
        args.extend(('--main-attr', initial_attr))
    with hiro_maa_route(device, read_ocr) as rt, ExitStack() as scope:
        if resume_qualifier:
            frame = rt.screen.shot()
            hit = rt.classify(frame.img)
            scene = hit.name
            known_main = resume_segment == 'main' or (opening_submitted and opening_submitted('main'))
            finish = hiro_module('runtime.finish')
            resume_entry = None if known_main else _resume_entry(finish, frame, hit, standalone_memory)
            if resume_entry is not None:
                # Both saves share the same home screen. Use Hiro's resume
                # flow before choosing which segment owns the visible exam.
                def landing():
                    nonlocal frame, scene, entered_save
                    frame = rt.screen.shot()
                    hit = rt.classify(frame.img)
                    entered_save = resume_entry is finish.resume_produce
                    if not entered_save and _resume_button_visible(finish, frame):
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

                recovery = SimpleNamespace(recover=lambda kind, detail:
                    log(dict(event='hiro_runtime_diagnostic', level='WARNING', source=kind, message=detail)))
                try:
                    resume = _resume_hiro_hif if resume_entry is finish.resume_produce else resume_entry
                    hiro_module('runtime.play').segment_with_date_changes(rt, recovery, new=None,
                        resume=lambda: resume(rt), play_until=landing)
                except (loop.ResumeBlocked, device_errors.DeviceError, hiro_module('loop.date_change').DataLinkBlocked) as error:
                    log(dict(event='hiro_hif_segment_stopped', mode='resume', reason=str(error)))
                    return 3
            opening = hiro_module('runtime.opening')
            start_confirmation = opening.on_start_confirm(frame)
            after_memory = standalone_memory is not None and (entered_save or scene in opening.IN_PRODUCE_PAGES)
            if known_main:
                if start_confirmation:
                    log(dict(event='hiro_hif_segment_stopped', mode='main', reason='本战开始已提交，仍显示开始确认页。'))
                    return 3
                resume_segment = 'main'
            elif not start_confirmation and (after_memory or scene in ('HIF_FINALS_RANKING', 'HIF_ROUND_INTERVAL') or
                    scene in ('EXAM', 'HIF_EXAM') and hiro_module('vision.hif').is_finals_strip(frame.img)):
                resume_segment = 'main'
            if resume_segment == 'main':
                # Hiro's resume --mode main needs neither setup nor the memory
                # probe, which reads only the pre-charge confirmation screen.
                log(dict(event='hiro_hif_resume_segment', segment='main', scene=scene))
                return segment('main', None, None, ())
            if start_confirmation and standalone_memory is None:
                args.append('--main-only')
        if standalone_memory is not None:
            args.extend(('--main-only', '--memory', ','.join(map(str, standalone_memory))))
        # Replace the command-line process boundaries only. All game input is
        # mediated by the same Maa task and the original campaign decides when
        # the second segment may start.
        scope.enter_context(_replace(campaign, 'run', segment))
        scope.enter_context(_replace(campaign, '_probe', probe))
        scope.enter_context(_replace(campaign, 'print',
            lambda message, **_: log(dict(event='hiro_hif_campaign_message', message=message))))
        # The standalone CLI owns game shutdown. Maa owns this window and session.
        return campaign._run_game(campaign._parse_args(args), [])


def finish_hiro_qualifier(ui, frame):
    """Use Hiro to claim the certificate and memory and read the new selection."""
    from .qualifier_result import finish_qualifier

    if not qualifier_certificate(frame):
        raise ValueError('qualifier settlement was not identified')
    try:
        hiro_route_file(Path('assets/pack/ui/templates.json'))
        campaign = hiro_hif_campaign()
    except (ImportError, FileNotFoundError):
        return finish_qualifier(ui, frame)
    device = HiroMaaDevice(ui.context, ui.authorised, log=ui.attempts.append)
    finish = hiro_module('runtime.finish')
    nav = hiro_module('runtime.nav')
    opening = hiro_module('runtime.opening')
    with hiro_maa_route(device, lambda image: _read_ocr(ui.context, image), clock=ui.clock, sleep=ui.sleep) as rt:
        finish.finish_produce_end(rt)
        current = rt.screen.frame
        if nav.at_home(current):
            return dict(status='settled', boundary='home')
        if not opening.on_start_confirm(current):
            raise ValueError('Hiro qualifier settlement did not reach the HIF main confirmation')
        memory = _read_hiro_memory(campaign, device)
        result = dict(status='settled', boundary='next_start')
        if memory is not None:
            result['selected_memory'] = dict(zip(('Vo', 'Da', 'Vi'), memory, strict=True))
        return result
