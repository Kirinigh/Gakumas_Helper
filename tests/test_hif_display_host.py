"""Run the installed Hiro handlers against static generated panels and a recording SDK double."""
import json
from types import SimpleNamespace as NS
from pathlib import Path
from contextlib import nullcontext

import cv2
import numpy as np
import pytest

from agent.route import hif_hdr, bootstrap, ownership, hif_preselect, campaign_entry
from agent.production.paths import root as rule_root


def unavailable(*args, **kwargs):
    pytest.fail('Unexpected worker / navigation / input')


@pytest.fixture(autouse=True)
def offline_templates():
    if not (rule_root() / 'assets/pack/ui/templates.json').is_file():
        pytest.skip('requires fixed optional Hiro runtime and templates')


def panel(*keys):
    image = np.full((1280, 720, 3), 180, np.uint8)
    from agent.production.vision import ui_templates as ui
    for key in keys:
        template = ui.tpl(key)
        x, y, w, h = template.slice_rect
        tile = cv2.imdecode(np.fromfile(ui.PACK / template.file, np.uint8), cv2.IMREAD_COLOR)
        image[y:y + h, x:x + w] = tile
    return image


@pytest.fixture
def host(tmp_path, monkeypatch):
    from agent.live_decision.live_core import device as live_device

    monkeypatch.setattr(live_device, '_visible_window', lambda hwnd: hwnd == 42)
    options = json.loads(Path('assets/tasks/produce.json').read_bytes())['option']
    case, = (c for c in options['HIF 全程方案']['cases'] if c['name'] == 'custom')
    card, = (c for c in options['倉本千奈卡片']['cases'] if '空と約束' in c['name'])
    nodes = dict(case.get('pipeline_override', {}))
    nodes.update(ProduceChooseIdol=dict(recognition=dict(param=card['pipeline_override']['ProduceChooseIdol'])),
                 ProduceHifDisplaySettings=dict(attach=dict(mode='preview')),
                 ProduceHifQualifierBattleSettings=dict(attach=dict(algorithm='uinet-2.1')),
                 ProduceHiroHifFinalsSettings=dict(attach=dict(battle_policy='uinet-2.1')),
                 ProduceHifQualifierPreparationSettings=dict(attach=dict(support_set='4', memory_set='8')))
    task = NS(entry='Produce', status=NS(running=True), task_id=30)
    state = NS(events=[], calls=[], nodes=nodes, img=panel('Daily.ButtonHomeCurrent'), app=tmp_path)
    sdk = NS(info={'hwnd': 42, 'type': 'win32'}, set_screenshot_target_long_side=lambda n: n == 1280,
             post_screencap=lambda: NS(wait=lambda: NS(succeeded=True, get=lambda: np.full_like(state.img, 255))),
             post_click=unavailable, post_swipe=unavailable)
    context = NS(tasker=NS(stopping=False, controller=sdk), get_node_data=nodes.get,
                 get_task_job=lambda: NS(job_id=30, status=task.status), run_action=unavailable, run_task=unavailable)
    argv = NS(task_detail=task, node_name='ProduceHiroCampaignEntry', custom_action_name='ProduceRunHiroCampaign')

    class Stream:
        closed = failed = False

        def __init__(self, hwnd, size):
            assert hwnd == 42 and size == (720, 1280)
            state.calls.append('read')
            self.size = size

        def next_frame(self, check, **kwargs):
            check()
            return state.img.copy(), 5.25

        def close(self):
            self.closed = True
            state.calls.append('close')

    monkeypatch.setattr(campaign_entry, 'prepare_policy', lambda key: None)
    monkeypatch.setattr(hif_hdr, 'registered', lambda: True)
    monkeypatch.setattr(hif_hdr, 'FloatReader', Stream)
    monkeypatch.setattr(bootstrap, '_product_paths', lambda: (tmp_path / 'hif.json', tmp_path, Path('Maa.exe')))
    monkeypatch.setattr(bootstrap, '_endpoint', lambda *a, **kw: dict(
        game=dict(pid=10, created_at_100ns=20), maa=dict(created_at_100ns=24)))
    monkeypatch.setattr(bootstrap, '_instance_endpoint', lambda value: value)
    monkeypatch.setattr(bootstrap, '_maa_client_size', lambda _: (540, 960))
    monkeypatch.setattr(ownership, 'write_hif_record', unavailable)
    monkeypatch.setattr(campaign_entry, 'run_hif_campaign', unavailable)
    monkeypatch.setattr(campaign_entry, '_read_ocr', lambda *a: [])
    monkeypatch.setattr(live_device, 'held_swipe', unavailable)
    state.context = context
    state.sdk = sdk
    state.run = lambda segment=None: campaign_entry.run_campaign(
        context, argv, campaign=True, hif_segment=segment, log=state.events.append)
    return state


@pytest.mark.parametrize('segment', [None, 'qualify'])
@pytest.mark.parametrize('resuming', [False, True])
def test_product_preview_requires_no_navigation_or_campaign_and_leaves_save_intact(host, monkeypatch, segment, resuming):
    monkeypatch.setattr(campaign_entry, 'prepare_policy', unavailable)
    if resuming:
        host.nodes['ProduceHiroStartSettings'] = dict(attach=dict(mode='resume'))
    save = host.app / 'result-hiro-10-20-29-maa-24.json'
    save.write_bytes(b'unmodified')
    original = hif_preselect.preview_preselection

    def guarded(rt, *args, **kwargs):
        from agent.production.devices import base

        event = original(rt, *args, **kwargs)
        for send in (lambda: rt.raw_device.tap(1, 1), lambda: rt.raw_device.swipe(1, 1, 2, 2),
                     lambda: rt.raw_device.swipe(1, 1, 2, 2, hold=.5)):
            with pytest.raises(base.DeviceUnavailable, match='禁止输入'):
                send()
        return event

    monkeypatch.setattr(hif_preselect, 'preview_preselection', guarded)
    monkeypatch.setattr(campaign_entry, '_trace_run', unavailable)
    result = host.run(segment)
    assert result['status'] == 'preview' and result['starts'] == {} and result['inputs'] == []
    assert result['selection'][0]['state'] == 'home'
    assert result['window_capture']['white'] == 5.25
    assert host.calls == ['read', 'close'] and host.context.tasker.controller is host.sdk
    assert save.read_bytes() == b'unmodified' and list(host.app.glob('result-*.json')) == [save]


def test_preview_without_display_registration_previews_maa_and_never_dispatches(host, monkeypatch):
    monkeypatch.setattr(hif_hdr, 'registered', lambda: False)
    monkeypatch.setattr(hif_hdr, 'FloatReader', unavailable)
    host.sdk.post_screencap = lambda: NS(wait=lambda: NS(succeeded=True, get=lambda: host.img.copy()))
    original = hif_preselect.preview_preselection

    def inspect(rt, *args, **kwargs):
        from agent.production.devices import base

        result = original(rt, *args, **kwargs)
        with pytest.raises(base.DeviceUnavailable, match='禁止输入'):
            rt.device.tap(200, 340)
        with pytest.raises(base.DeviceUnavailable, match='禁止输入'):
            rt.raw_device.swipe(1, 2, 3, 4, hold=.5)
        return result

    monkeypatch.setattr(hif_preselect, 'preview_preselection', inspect)
    result = host.run()
    assert result['status'] == 'preview' and not result['inputs'] and not result['starts']
    assert result['selection'][0]['state'] == 'home'
    assert result['window_capture']['source'] == 'maa' and 'white' not in result['window_capture']
    assert host.calls == [] and host.context.tasker.controller is host.sdk
    assert not list(host.app.glob('result-*.json'))


def test_registered_display_failure_does_not_change_capture_source(host, monkeypatch):
    from agent.production.devices import base

    def broken(*args):
        raise ValueError('浮点取图登记无效')

    monkeypatch.setattr(hif_hdr, 'FloatReader', broken)
    with pytest.raises(base.DeviceUnavailable, match='登记无效'):
        host.run()
    assert not host.events and not list(host.app.glob('result-*.json'))
    assert host.context.tasker.controller is host.sdk


@pytest.mark.parametrize('mode', ['fixed', 'manual'])
def test_rental_preflight_validates_explicit_modes_without_dispatch_or_persistence(host, mode):
    host.nodes['ProduceHifRentalSettings'] = dict(attach=dict(mode=mode, support_id='s_card-3-0085', min_level='60'))
    result = host.run()
    assert result['status'] == 'preview' and result['inputs'] == [] and result['starts'] == {}
    event, = result['rental_events']
    assert event['state'] == 'configured' and event['mode'] == mode
    assert event['support_id'] == ('s_card-3-0085' if mode == 'fixed' else '')
    assert not list(host.app.glob('result-*.json'))


@pytest.mark.parametrize('mode', ['manual', 'fixed', 'auto'])
def test_preview_reports_six_support_labels_without_ever_authorizing_a_start(host, monkeypatch, mode):
    from agent.route import hif_rental
    from agent.production.vision import support_screens as mock
    from agent.production.runtime import frame

    host.nodes['ProduceHifRentalSettings'] = dict(attach=dict(mode=mode, support_id='s_card-3-0064', min_level='60'))
    host.img = panel('Produce.TextStepIndicator2', 'Produce.Step1.ButtonNext')
    cards = ['s_card-3-0030', 's_card-3-0044', 's_card-3-0046', 's_card-3-0069', 's_card-3-0070']

    def row(key, lv):
        return dict(support_card_id=key, attr='Vi', attr_icon='Vi', level=lv, breaks=4, score=.96, margin=.44,
                    player='hidden name', comment='hidden content')

    def observe(image, *, boxes):
        return dict(view='step2', slots=[row(k, lv) for k, lv in zip(cards, range(40, 45), strict=True)],
                    rental=dict(empty=False, tile=row('s_card-3-0064', 60)))

    monkeypatch.setattr(mock, 'read_support_formation', observe)
    monkeypatch.setattr(frame, 'screen_texts', lambda _: [])
    monkeypatch.setattr(hif_rental.RentalSession, 'choose', unavailable)
    monkeypatch.setattr(campaign_entry, '_trace_run', unavailable)
    result = host.run()
    assert result['status'] == 'preview' and result['starts'] == {} and not result['inputs']
    event, = result['selection']
    assert event['state'] == 'support' and event['page'] == 'step2' and event['evidence'] == 'observed'
    assert event['capture_white'] == 5.25 and event['capture_number'] == 1
    assert event['own_levels'] == list(range(40, 45)) and event['next_enabled'] is True
    assert 's_card-3-0064 Lv60' in event['message'] and '4 突' in event['message']
    assert 'hidden' not in str(result) and 'rental' not in result
    assert host.calls == ['read', 'close'] and host.context.tasker.controller is host.sdk
    assert not list(host.app.glob('result-*.json'))
    assert not list(host.app.glob('result-*.json'))


def test_step3_preview_reports_four_icons_without_menu_binding_or_game_input(host, monkeypatch):
    from agent.production.vision import ocr
    from agent.production.vision import memory_icons as icons
    from agent.production.runtime import frame

    host.img = panel('Produce.TextStepIndicator3', 'Produce.Step3.ButtonNext')
    whole = [ocr.Text('14/20', ocr.Box(67, 654, 137, 684), .99)]
    monkeypatch.setattr(frame, 'screen_texts', lambda image: whole)
    monkeypatch.setattr(ocr, 'screen_texts', lambda *args: whole)
    rows = [dict(slot=i, known=True, card='skill'+str(i)) for i in range(4)]
    monkeypatch.setattr(icons, 'read_step3_icons', lambda image: rows)
    monkeypatch.setattr(campaign_entry, '_trace_run', unavailable)
    result = host.run()
    assert result['status'] == 'preview' and not result['inputs'] and not result['starts']
    record, = result['selection']
    assert record['state'] == 'memory' and record['page'] == 'step3'
    assert record['set_no'] == 14 and record['occupied'] == 4 and record['capture_white'] == 5.25
    assert host.calls == ['read', 'close'] and host.context.tasker.controller is host.sdk
    assert not list(host.app.glob('result-*.json'))


@pytest.mark.parametrize('bad, auto', [('', False), ('s_card-3-9999', False), ('s_card-3-9999', True)])
def test_fixed_rental_stops_missing_or_unsupported_choices_before_going_home(host, bad, auto):
    host.nodes['ProduceHifDisplaySettings'] = dict(attach=dict(mode='manual'))
    host.nodes['ProduceHifRentalSettings'] = dict(attach=dict(mode='fixed', support_id=bad))
    host.nodes['ProduceHifAutoFormationSettings'] = dict(attach=dict(auto=auto))
    with pytest.raises(ValueError, match='^HIF 借卡'):
        host.run()
    assert host.calls == [] and not list(host.app.glob('result-*.json'))


@pytest.mark.parametrize('mode', ['', 'invalid', True, 0])
def test_unknown_selection_mode_cannot_enter_the_game(host, mode):
    host.nodes['ProduceHifDisplaySettings'] = dict(attach=dict(mode=mode))
    with pytest.raises(ValueError, match='HIF 选人'):
        host.run()
    assert host.calls == []


@pytest.mark.parametrize('starts', [{}, {'qualify': {}}, {'qualify': {'sdk_success': None}}, {'qualify': {'sdk_success': 1}}])
def test_resume_follows_the_save_without_inventing_a_qualifier_charge(host, starts, monkeypatch):
    host.nodes.update(ProduceHifDisplaySettings=dict(attach=dict(mode='manual')),
                      ProduceHiroStartSettings=dict(attach=dict(mode='resume')))
    run_id = 'hiro-10-20-29-maa-24'
    (host.app / ('result-' + run_id + '.json')).write_text(json.dumps(
        dict(run_id=run_id, trace_run=run_id, idol='i_card-kcna-3-014', status='stopped',
             produce='produce-007', starts=starts,
             exam_policies={'qualify': 'uinet-2.1', 'main': 'hif-gkms-uinet21-trial-v1'})))
    monkeypatch.setattr(ownership, 'write_hif_record', lambda *a, **kw: None)

    def resume(device, ocr, *, resume_qualifier, opening_submitted, **kwargs):
        assert resume_qualifier and not opening_submitted('main')
        assert opening_submitted('qualify') == ('qualify' in starts)
        return 3

    monkeypatch.setattr(campaign_entry, 'run_hif_campaign', resume)
    result = host.run()
    assert result['starts'] == starts and not result['inputs']


def test_manual_formation_preserves_the_configured_set_and_uses_neither_automatic_selector(host, monkeypatch):
    from agent.route import hif_preselect_memory
    from agent.production.produce import idol_select
    from agent.production.runtime import opening

    calls = []
    device = NS(log=host.events.append)
    monkeypatch.setattr(idol_select, 'has_image', unavailable)
    monkeypatch.setattr(campaign_entry, 'qualifier_formation', lambda *a: nullcontext())
    monkeypatch.setattr(hif_preselect_memory, 'guard_saved_sets', lambda rt: nullcontext(calls.append(('sets', rt))))
    original = opening.step1
    rt = NS()
    with campaign_entry.product_formation(rt, 'qualify', host.context, device, dict(memory_set='8'), {},
                                        skin='i_card-skin-kcna-3-014', manual_idol=True):
        assert opening.step1 is original and opening._handlers.get().step1.__module__ == hif_preselect.__name__
    assert opening._handlers.get().step1 is None and opening._handlers.get().hif_entry is None
    assert calls == [('sets', rt)] and opening.step1 is original


@pytest.mark.parametrize('use_hdr', (True, False))
def test_full_host_can_start_on_hif_scenario_and_hands_off_once_without_ap(host, monkeypatch, use_hdr):
    from agent.production.vision import ocr
    from agent.production.runtime import frame as service_runtime_frame
    from agent.production.runtime import guard, finish, opening
    from agent.live_decision.live_core.device import maa_route

    class ReachedSupport(Exception):
        pass

    host.nodes['ProduceHifDisplaySettings'] = dict(attach=dict(mode='manual'))
    if not use_hdr:
        monkeypatch.setattr(hif_hdr, 'registered', lambda: False)
        monkeypatch.setattr(hif_hdr, 'FloatReader', unavailable)
        host.sdk.post_screencap = lambda: NS(wait=lambda: NS(succeeded=True, get=lambda: host.img.copy()))
    monkeypatch.setattr(ownership, 'write_hif_record', lambda *args, **kwargs: None)
    host.img = panel('Produce.LogoHif', 'Produce.ButtonHifQualify', 'Produce.ButtonHifMain')
    selected = panel('Produce.TextStepIndicator1', 'Produce.Step1.ButtonNext', 'Produce.ButtonPIdolOverview')
    # An unrelated step marker on the artwork is outside the top step strip.
    from agent.production.vision import ui_templates as ui
    tile = ui.tpl('Produce.TextStepIndicator2').pixels
    h, w = tile.shape
    selected[430:430+h, 450:450+w] = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
    support = panel('Produce.TextStepIndicator2')
    taps = []

    def dispatch(x, y):
        taps.append((x, y))
        assert taps in ([(124, 890)], [(124, 890), (353, 1093)])
        host.img = selected if len(taps) == 1 else support
        return NS(job_id=len(taps), wait=lambda: NS(succeeded=True))

    def reached(runtime, *, set_no, **kwargs):
        assert set_no == 4 and runtime.screen.frame is not None
        raise ReachedSupport

    def simulate(device, ocr, *, enter, **kwargs):
        with maa_route(device, ocr, sleep=lambda _: None) as rt:
            with pytest.raises(ReachedSupport):
                enter(rt, 'qualify')
        return 3  # End this fixture at the support boundary. No actual start or settlement.

    host.sdk.post_click = dispatch
    words = [ocr.Text('【空と約束】', ocr.Box(577, 93, 696, 127)),
             ocr.Text('倉本 千奈', ocr.Box(480, 127, 701, 191))]
    monkeypatch.setattr(service_runtime_frame, 'screen_texts', lambda img: words if host.img is selected else [])
    monkeypatch.setattr(guard, 'word_at', lambda f, x, y: '次へ' if y > 1000 else '選抜')
    monkeypatch.setattr(finish, 'finish_produce_end', unavailable)
    monkeypatch.setattr(opening, 'enter_produce', unavailable)
    monkeypatch.setattr(opening, 'select_hif', unavailable)
    monkeypatch.setattr(opening, 'select_idol', unavailable)
    monkeypatch.setattr(opening, 'step2', reached)
    monkeypatch.setattr(opening, 'start', unavailable)
    monkeypatch.setattr(campaign_entry, 'run_hif_campaign', simulate)
    result = host.run()
    assert result['window_capture']['source'] == ('gfxcapture' if use_hdr else 'maa')
    assert taps == [(124, 890), (353, 1093)] and not result['starts']
    assert [item['state'] for item in result['selection']] == ['verified', 'advanced']
    assert [(item['page'], item['evidence']) for item in result['selection_views']] == [
        ('step1', 'matched'), ('step2', 'after_next')]
    assert len(result['inputs']) == 2 and host.context.tasker.controller is host.sdk


def test_campaign_switch_checks_finals_idol_without_opening_manual_memory_picker(host, monkeypatch):
    from agent.production.vision import ocr

    host.nodes['ProduceHifDisplaySettings'] = dict(attach=dict(mode='manual'))
    monkeypatch.setattr(ownership, 'write_hif_record', lambda *args, **kwargs: None)
    monkeypatch.setattr(campaign_entry.opening_steps, 'on_finals_page', lambda _: True)
    monkeypatch.setattr(campaign_entry, 'select_finals_memory', unavailable)
    calls = []

    def frame(title, name):
        return NS(texts=[ocr.Text(title, ocr.Box(454, 102, 702, 136)),
                         ocr.Text(name, ocr.Box(474, 139, 702, 193))])

    def start(self, rt, mode, *, verify_idol, select_memory, memory, **kwargs):
        assert mode == 'main' and memory == ('1331', '2171', '1646')
        assert select_memory is None and kwargs.get("formation_ready") is None
        calls.append(verify_idol(rt.screen.frame))
        with pytest.raises(ValueError, match='所选偶像不一致'):
            verify_idol(frame('【Fighting My Way】', '花海 咲季'))

    def simulate(device, ocr, *, enter, **kwargs):
        screen = NS(frame=frame('【空と約束】', '倉本 千奈'), shot=lambda: None)
        enter(NS(screen=screen), 'main', ('1331', '2171', '1646'))
        return 3

    monkeypatch.setattr(campaign_entry.CultivationOpening, 'enter', start)
    monkeypatch.setattr(campaign_entry, 'run_hif_campaign', simulate)
    result = host.run()
    assert calls == ['i_card-kcna-3-014']
    assert not result['starts'] and not result['inputs']


@pytest.mark.parametrize('kind', ['qualify', 'main', 'direct'])
def test_boost_read_uses_the_same_use_row_as_hiro(kind):
    from agent.production.runtime import frame as service_runtime_frame
    from agent.production.runtime import opening

    note, points = 'Produce.Step4.CheckboxNoteBoost', 'Produce.Step4.CheckboxPtBoost'
    layout = ['Produce.TextStepIndicator4Or2', 'Produce.ButtonHifFinalsStart' if kind == 'direct'
              else 'Produce.Step4.ButtonProduceStart']
    from agent.production.vision import ui_templates as ui
    frame = service_runtime_frame.Frame(panel(*layout, note, points), 1.)
    frame.texts = []
    for key in (note, points):
        button = ui.tpl(key).find(frame.img)
        assert not opening._on_use_row(frame, button)
        x, y = button.rect.center
        frame.texts.append(NS(text='使う', rect=NS(center=NS(x=x + 30, y=y))))
        assert opening._on_use_row(frame, button)
        assert not ui.checkbox_checked(frame.img, button)
