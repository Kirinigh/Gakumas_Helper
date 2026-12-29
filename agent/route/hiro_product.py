"""Run the selected cultivation under a single Maa Produce task."""

import os
import re
import json
import time
from types import SimpleNamespace
from pathlib import Path
from contextlib import ExitStack, contextmanager

from agent.production.paths import resource
from agent.production.vision import hif
from agent.production.vision import ocr as vision_ocr
from agent.production.runtime import nav, frame, finish, hajime, live_mode, nia_sample
from agent.production.runtime import opening as opening_steps
from agent.production.loop.errors import ResumeBlocked
from agent.production.loop.ap_refill import refill_scope
from agent.live_decision.hiro_runtime import _RUNTIME_OWNER
from agent.production.state.idol_locks import cultivation_profile
from agent.live_decision.hiro_maa_device import HiroMaaDevice, hiro_maa_ocr
from agent.live_decision.cultivation_maa_exam import (
    HAJIME_LEGEND,
    CultivationEntry,
    cultivation_idol,
    pending_exam_panel,
    close_held_hajime_schedule,
    localized_cultivation_idol,
)
from agent.live_decision.high_score.tower_gnrpa import load_native_tower
from agent.live_decision.high_score.policy_factory import uses_hif_transaction, supports_native_policy

from .hiro_hif import _read_ocr, run_hiro_hif_campaign
from .hiro_exam import play_cultivation_exam
from .hiro_opening import HiroOpening, start_ap_quote, _physical_readings, at_produce_scenario, formation_opening_options
from .hiro_hif_exam import (
    play_hif_exam,
    read_finals_result,
    finals_opening_round,
    play_formal_hif_finals,
    observed_finals_round_score,
    resume_open_finals_schedule,
)
from .hiro_formation import (
    formation_assets,
    auto_formation_selected,
    finish_deferred_memories,
    build_qualifier_formation,
)
from .hiro_cultivation import (
    nia_fallback,
    _capture_sink,
    maa_next_nodes,
    run_hiro_cultivation,
    selected_reward_policy,
    selected_hajime_final_rank,
)

_HAJIME_HELD_DECK_STOPS = (
    'cultivation_hajime_deck_control_changed',
    'cultivation_hajime_deck_panel_changed',
)


def selected_hiro_live_mode(context):
    settings = (context.get_node_data('ProduceHiroLiveSettings') or {}).get('attach') or {}
    mode = settings.get('mode')
    if mode in (None, 'default'):
        return None
    if mode != 'auto':
        raise ValueError('unsupported Hiro cultivation performance setting')
    return mode


@contextmanager
def hiro_live_mode(mode, *, log=None):
    if mode is None:
        yield
        return

    class Performance(live_mode.LiveDriver):
        def step(self, *args, **kwargs):
            action = super().step(*args, **kwargs)
            if log is not None and action in ('start', 'skip', 'confirm'):
                log(dict(event='hiro_live_performance_action', action=action))
            return action

    driver = Performance({**os.environ, 'HIRO_LIVE': mode})
    with live_mode.bind(driver=driver, photo_override='auto'):
        yield


@contextmanager
def qualifier_formation(rt, settings, context, device, report):
    """Use the already supported local gallery and memory scans inside Hiro setup."""
    from utils.runtime_paths import resolve_runtime_path
    from live_decision.catalog import SkillCardFeatureCatalog
    from live_decision.hif_capture_adapter import adapt_hif_context

    from .qualifier import QualifierUi, _open_rental, rent_support, _support_step, scan_qualifier_memories
    from .qualifier_support import FormationValue, SupportGallery, read_own_support, write_own_support

    card_ids = tuple(filter(None, settings.get('memory_cards', '').split(',')))
    support_ids = tuple(filter(None, settings.get('support_cards', '').split(',')))
    gallery_path = settings.get('support_gallery')
    score_path = settings.get('support_effects')
    gallery = SupportGallery(os.path.expandvars(gallery_path)) if gallery_path else None
    score = FormationValue.load(os.path.expandvars(score_path), settings['attribute']) if score_path else None
    if (support_ids or score is not None) and gallery is None:
        raise ValueError('HIF support composition requires its configured local gallery')
    ui = QualifierUi(adapt_hif_context(context), device.authorise, clock=rt.clock, sleep=rt.sleep)
    if card_ids:
        data = resolve_runtime_path(Path('assets/data/skill_cards.csv'), Path('data/skill_cards.csv'))
        nav.goto_home(rt)
        report['memory_inventory'] = scan_qualifier_memories(ui, int(settings['memory_set']),
            SkillCardFeatureCatalog.load(data), card_ids)

    def write_support(_device, plan):
        start = ui.need(_support_step, 'qualifier support formation')
        write_own_support(ui, start, gallery, support_ids, ui.support_changes)
        report['support_changes'] = ui.support_changes

    def rental_pick(plan, attr, main_attr):
        start = ui.need(_support_step, 'qualifier support formation before rental')
        own = read_own_support(ui, start, gallery, stats=True)
        start = ui.need(_support_step, 'qualifier support formation before rental')
        rent_support(ui, _open_rental(ui, start), attr, gallery=gallery, scorer=score, own=own)
        report['rental'] = ui.rental_receipt
        return True

    overrides = {}
    if support_ids:
        overrides['autofix_support'] = write_support
    if score is not None:
        overrides['rental_pick'] = rental_pick
    with opening_steps.bind(**overrides):
        yield


@contextmanager
def product_formation(rt, segment, context, device, settings, report, *, skin, formation=None, deferred_memory=None):
    """Bind manual verification only to an enrolled HIF qualifying segment."""
    from agent.route.chinai77 import current_campaign
    from agent.production.produce import idol_select

    from .hiro_formation import formation_request, check_formation_plan

    advisor = current_campaign() if segment == 'qualify' else None
    package = getattr(advisor, 'package_mode', False) is True

    def maa_idol_selection(runtime, _skin, *, scope=None):
        if _skin != skin:
            raise ResumeBlocked('当前偶像卡与编成时选择的卡不一致。')
        runtime.drive(lambda frame: True if nav.find(frame, 'Produce.TextStepIndicator1') is not None
                      else None, opening_steps.STEP_TIMEOUT, 'wait for the idol selection step')
        device.authorise()
        job = context.run_task('ProduceChooseIdolFlag', pipeline_override={
            'ProduceChooseSupport': {'recognition': 'DirectHit', 'action': 'DoNothing', 'next': []},
        })
        if not job or job.status.succeeded is not True:
            raise ResumeBlocked('the Maa idol selection did not reach the support step')

    with ExitStack() as scope:
        if package:
            from .hif_preselect import guard_preselected

            scope.enter_context(guard_preselected(opening_steps, rt, skin, log=device.log))
        elif segment != 'main' and not idol_select.has_image(skin):
            scope.enter_context(opening_steps.bind(step1=maa_idol_selection))
        plan = None
        node = (context.get_node_data('ProduceHifAutoFormationSettings') or {}) if segment != 'main' else {}
        options = node.get('attach') or {}
        if options.get('auto') is True:
            what, consent = formation_request(options)
            directory = scope.enter_context(formation_assets(what=what))
            if 'formation_changes' in report:
                plan = report['formation_plan']
                check_formation_plan(plan, skin=skin, produce=report['produce'], what=what, slots=consent,
                    main_attr=None if options.get('auto_main_attr') is True else formation['main_attr'])
            else:
                mode = 'hif' if segment == 'qualify' else segment
                plan = build_qualifier_formation(rt, skin, formation, report, directory, consent=consent,
                    mode=mode, produce=report['produce'], reuse_written=options.get('reuse_written') is True,
                    auto_main_attr=options.get('auto_main_attr') is True, what=what,
                    inventory_options=options, deferred_memory=deferred_memory)
        elif segment == 'qualify':
            scope.enter_context(qualifier_formation(rt, settings, context, device, report))
        if advisor is not None:
            from agent.route.chinai77_formation import watch_formation

            needs_roster = getattr(advisor, 'hif8', False) is True or package
            if needs_roster and not (plan or {}).get('memory'):
                from agent.route.chinai77_finals import account_memories

                advisor.formation['manual'] = account_memories(rt, skin)
            if package and not auto_formation_selected(context) and not settings.get('memory_cards'):
                from .hif_preselect_memory import guard_saved_sets

                advisor.formation['preselect_set'] = int(settings.get('memory_set', 1))
                scope.callback(advisor.formation.pop, 'preselect_set', None)
                scope.enter_context(guard_saved_sets(rt))
                scope.enter_context(watch_formation(advisor, plan, rt=rt))
            else:
                scope.enter_context(watch_formation(advisor, plan))
        yield plan


def _localized_idol(idol_name, song_name, tables):
    idol = localized_cultivation_idol((idol_name, song_name), tables, ordered=True)
    if idol is None:
        raise ValueError('cultivation_exam_launch_idol_unread')
    return idol


def _selected_skin(context, master):
    custom = context.get_node_data('ProduceChooseIdol')['recognition']['param']['custom_recognition_param']
    choose = json.loads(custom) if isinstance(custom, str) else custom
    rows = [SimpleNamespace(text=choose[key]) for key in ('idol_name', 'song_name')]
    tables = {key: master.rows(key) for key in ('Character', 'IdolCard')}
    idol = cultivation_idol(rows, tables, localized=True)
    skin = 'i_card-skin-' + idol.removeprefix('i_card-')
    if not any(row['id'] == skin and row['idolCardId'] == idol for row in master.rows('IdolCardSkin')):
        raise ValueError('selected idol has no base skin in the pinned master')
    return skin, idol


def _idol_from_title_and_name(rows, tables):
    from agent.live_decision.upgrade import compact_ocr_text
    from agent.live_decision.idol_road_formation import find_idol_card

    # Check every title above its name. An exact match cannot override a
    # conflicting translated or uniquely truncated title in the same header.
    candidates = set()
    people = [compact_ocr_text(row['lastName'] + row['firstName']) for row in tables['Character']]
    for name in rows:
        text = compact_ocr_text(name.text)
        original = any(person in text for person in people)
        for title in rows:
            if title is not name and title.rect.center.y >= name.rect.center.y:
                continue
            if original:
                try:
                    # Retain the existing combined OCR line and quoted title handling.
                    candidates.add(cultivation_idol((name, title), tables))
                except ValueError:
                    card = find_idol_card(name.text, title.text.strip('[]【】 '), characters=tables['Character'],
                                          idol_cards=tables['IdolCard'], allow_truncated_title=True)
                    if card is not None:
                        candidates.add(card['id'])
            if title is name:
                continue
            try:
                candidates.add(_localized_idol(name.text.strip(), title.text.strip('[]【】 '), tables))
            except ValueError:
                continue
    if len(candidates) > 1:
        raise ValueError('cultivation_finals_idol_conflict')
    if not candidates:
        raise ValueError('cultivation_exam_launch_idol_unread')
    return candidates.pop()


def _finals_idol(frame, tables):
    def read(rows):
        return _idol_from_title_and_name(
            [row for row in rows if row.rect.center.x >= 355 and 104 <= row.rect.center.y < 219], tables)

    try:
        return read(frame.texts)
    except ValueError as error:
        if str(error) == 'cultivation_finals_idol_conflict' or getattr(frame, 'img', None) is None:
            raise
        # Read the title and name together at their original scale on the same confirmation frame.
        rows = vision_ocr.screen_texts(frame.img, (295, 101, 420, 117))
        return read(rows)


def verify_finals_idol(frame, master, expected):
    actual = _finals_idol(frame, {key: master.rows(key) for key in ('Character', 'IdolCard')})
    if actual != expected:
        raise ValueError('本战确认页的偶像与客户端所选偶像不一致，请检查游戏中的编成。')
    return actual


def select_finals_memory(rt, master, expected):
    """Use the visible memory header in the sorted, paged selector."""
    from agent.production.produce import memory_picker as picker
    from agent.production.produce import memory_select as memory

    from .hiro_formation import finals_memory_cells
    from .prestart_memory import _match

    tables = {key: master.rows(key) for key in ('Character', 'IdolCard')}
    try:
        current = _finals_idol(rt.screen.frame, tables)
    except ValueError:
        # Let the ordinary paid-button check read its own frame as the page settles.
        return
    if current == expected:
        return
    observed = None

    def selected_card(image):
        rows = vision_ocr.screen_texts(image, (292, 12, 267, 75))
        try:
            return [_idol_from_title_and_name(rows, tables)]
        except ValueError:
            return []

    def shoot():
        nonlocal observed
        observed = rt.screen.shot()
        return observed.img

    def list_frame():
        if observed is None:
            shoot()
        if opening_steps.on_start_confirm(observed):
            raise ResumeBlocked('选拔回忆列表已返回开始确认页。')
        return observed

    def click(x, y):
        nonlocal observed
        if (x, y) != memory.MEMORY_CHANGE_BTN:
            frame = list_frame()
        if (x, y) in memory.MEMORY_CELLS:
            cells = finals_memory_cells(frame.img, picker)
            if not cells:
                raise ResumeBlocked('选拔回忆列表没有可定位的完整格子。')
            index = divmod(memory.MEMORY_CELLS.index((x, y)), len(picker.COL_X))
            cell = cells.get(index)
            if cell is None or picker.cell_selected(frame.img, cell):
                return  # A second tap on the selection would confirm it.
            x, y = cell['center']
        # The list's OK overlaps the paid start on the underlying confirmation page.
        if (x, y) == memory.MEMORY_OK_BTN:
            shoot()
            frame = list_frame()
            if selected_card(frame.img) != [expected]:
                # Closing an exhausted list with OK would apply a different memory.
                raise ResumeBlocked('未确认选中的回忆属于指定偶像卡，未派发确认。')
            roi = (235, 1025, 245, 125)
            labels = vision_ocr.screen_texts(frame.img, roi)
            hits = (('OK', row.rect) for row in labels if row.text.strip().upper() == 'OK')
            targets = [rect.center for _, rect in _physical_readings(hits)]
            if len(targets) == 1:
                return rt.device.tap(*targets[0])
            if targets or (button := _match(frame.img, 'ok_1', roi)) is None:
                raise ResumeBlocked('当前画面没有选拔回忆列表的 OK 按钮，未派发确认。')
            left, top, width, height = button
            x, y = left + width // 2, top + height // 2
        observed = None
        return rt.device.tap(x, y)

    def swipe(x1, y1, x2, y2, duration):
        nonlocal observed
        cells = finals_memory_cells(list_frame().img, picker)
        observed = None
        if not cells:
            raise ResumeBlocked('回忆列表没有可用于滚动的完整行。')
        # Leave the last complete row as an overlap anchor, above the floating sort controls.
        tops = {cell['rect'][1] for cell in cells.values()}
        distance = max(int(picker.ROW_PITCH), max(tops) - 449) if len(tops) > 1 else int(picker.ROW_PITCH)
        return rt.device.swipe(x1, 800, x2, 800 - distance,
                               duration=picker.SWIPE_DURATION, hold=picker.SWIPE_HOLD)

    found = memory.select_memory(
        (expected,), shoot=shoot, click=click, sleep=rt.sleep, swipe=swipe,
        texts_of=selected_card)
    if not found:
        raise ResumeBlocked('选拔回忆列表未找到客户端所选偶像卡。')


def _review_hif_resume_deck(device, ocr, capture_dir, plan_type):
    """Use Hiro's read-only deck panel while the current exam is open."""
    from agent.live_decision.hiro_maa_device import hiro_maa_route

    from .hiro_exam_deck import review_combat_deck

    with hiro_maa_route(device, ocr) as rt:
        return review_combat_deck(rt, plan_type, capture_dir=capture_dir)


def _review_hif_deck(capture_dir, plan_type, *, shoot, click, swipe):
    """Use the caller's active Maa route for both a fresh opening and a manual review."""
    from .hiro_exam_deck import review_hif_deck

    return review_hif_deck(capture_dir, plan_type, shoot=shoot, click=click, swipe=swipe)


def _read_hif_resume_position(runtime, game, idol, profile):
    position = json.loads((runtime / 'resume-position.json').read_bytes())
    prefix = f"hiro-{game['pid']}-{game['created_at_100ns']}-"
    source_run = position['source_run']
    deck_review = position['deck_review']
    if (position['game_pid'] != game['pid'] or position['created_at_100ns'] != game['created_at_100ns']
            or position['idol'] != idol or position['exam'] != 'r1'
            or any(not name.startswith(prefix) or not name.replace('-', '').isalnum()
                   for name in (source_run, deck_review))):
        raise ValueError('HIF resume evidence belongs to a different game')
    source = json.loads((runtime / f'result-{source_run}.json').read_bytes())
    review = json.loads((runtime / f'result-{deck_review}.json').read_bytes())
    if (source['status'] != 'stopped' or source['finals_policy_profile'] != profile
            or source['idol'] != idol or review['idol'] != idol or review['status'] != 'reviewed'
            or not review['deck_review']['page']['zones']['hand']['complete']
            or not any(row.get('job_id') == position['drink_job'] and row.get('succeeded') is True
                       for row in source['inputs'])
            or sum(row.get('execution', {}).get('action', {}).get('kind') == 'UseDrink'
                   and row['execution'].get('ok') is True for row in source['events']) != 1):
        raise ValueError('HIF resume evidence has no matching successful drink and deck review')
    return position


@cultivation_profile()
def prepare_auto_qualifier(context, ui, options, report):
    """Use the same automatic formation in both standalone qualifier entries."""
    from agent.live_decision.hiro_maa_device import hiro_maa_route

    _, tables = load_native_tower()
    skin, _ = _selected_skin(context, tables.master())
    device = HiroMaaDevice(ui.context, ui.authorised, log=ui.attempts.append)
    formation = {key: int(options[key]) for key in ('support_set', 'memory_set')}
    attribute = options['attribute']
    formation.update(rental_attr=attribute, main_attr=attribute)
    report['produce'] = 'produce-007'
    cost, = (row['actionPointQuantity'] for row in tables.master().rows('Produce') if row['id'] == report['produce'])

    def stop_refill(*args, **kwargs):
        raise ResumeBlocked('选拔编成准备不使用 AP 补剂。')

    with hiro_maa_route(device, lambda image: _read_ocr(context, image), clock=ui.clock, sleep=ui.sleep) as rt:
        with product_formation(rt, 'qualify', context, device, options, report, skin=skin, formation=formation) as plan:
            if opening_steps.enter_produce(rt, new=True) != 'new':
                raise ResumeBlocked('未到达选拔剧本选择页。')
            opening_steps.select_hif(rt)
            with refill_scope(stop_refill):
                opening_steps.choose_mode(rt, 'qualify')
            opening_steps.prepare(rt, 'qualify', idol=skin, **formation_opening_options(formation, plan))
        ui.capture()
        quote = frame.Frame(ui.frame.image, ui.clock())
        report.update(status='prepared', quoted_ap=start_ap_quote(quote, cost))
    return report


def _endpoint_identity(hwnd, verified, *, follow_window):
    if follow_window:
        # Only the viewport moves. Keep every other verified field, including
        # all process creation times, executable paths and integrity tokens.
        verified = {**verified, 'game': {key: value for key, value in verified['game'].items()
                                         if key not in ('observed_client_size', 'reference_client_size')}}
    return hwnd, verified


@cultivation_profile()
def run_hiro_product(context, argv, *, campaign, log, hif_segment=None, produce_policy=None):
    from . import memory_settings
    from .bootstrap import _endpoint, _PinnedContext, _product_paths, _maa_client_size, _instance_endpoint
    from .ownership import write_hif_record, locked_hif_record
    from .battle_policy import (
        UINET_HN,
        FAST_PROFILE,
        STRONG_PROFILE,
        HIF_EXPERIMENTS,
        UINET21_PROFILE,
        selected_profile,
        preflight_strong_provider,
    )

    templates = resource('assets/pack/ui/templates.json')
    if not templates.is_file():
        raise FileNotFoundError(templates)
    node = context.get_node_data('ProduceCultivationScenarioSettings') or {}
    produce = (node.get('attach') or {}).get('produce')
    settings = context.get_node_data('ProduceCultivationBattleSettings') or {}
    algorithm = (settings.get('attach') or {}).get('algorithm', 'uinet-2.1')
    if not campaign:
        from .battle_policy import cultivation_algorithm

        algorithm = cultivation_algorithm(algorithm)
    start = (context.get_node_data('ProduceHiroStartSettings') or {}).get('attach') or {}
    resume = start.get('mode') == 'resume'
    cli_resume = os.environ.get('GKH_HIF_RESUME_CLI') == '1'
    review_deck = cli_resume and start.get('review_deck') is True
    restore_position = cli_resume and start.get('restore_position') is True
    if cli_resume and not (campaign and hif_segment == 'main' and resume):
        raise ValueError('The fixed HIF MaaCLI entry only continues an existing finals save')
    if hif_segment not in (None, 'qualify', 'main') or hif_segment is not None and not campaign:
        raise ValueError('unknown standalone HIF segment')
    if campaign:
        mode, difficulty = hif_segment or 'qualify', None
        produce = 'produce-008' if mode == 'main' else 'produce-007'
    else:
        options = (('hajime', hajime.MODES), ('nia', nia_sample.MODES))
        mode, difficulty = next((name, level) for name, modes in options
                                for level, value in modes.items() if value == produce)
    _, tables = load_native_tower()
    master = tables.master()
    skin, idol = _selected_skin(context, master)
    if produce == HAJIME_LEGEND:
        if idol != 'i_card-hski-3-018':
            raise ValueError('cultivation_legend_idol_unsupported')
        if resume:
            raise ValueError('cultivation_legend_resume_unverified')
    path, runtime, maa = _product_paths()
    profile = None
    config = {}
    inherit_policy = False
    qualifier_policy = 'uinet-2.1'
    if campaign and hif_segment != 'main':
        choice = (context.get_node_data('ProduceHifQualifierBattleSettings') or {}).get('attach') or {}
        qualifier_policy = choice.get('algorithm') or ('recommended' if hif_segment == 'qualify' else 'uinet-2.1')
        if qualifier_policy == UINET_HN or (qualifier_policy != 'recommended'
                                           and not supports_native_policy(qualifier_policy, cultivation=True)):
            raise ValueError('unknown qualifier exam policy')
    if campaign and hif_segment != 'qualify':
        config = (context.get_node_data('ProduceHiroHifFinalsSettings') or {}).get('attach') or {}
        selection = config.get('battle_policy', 'uinet-2.1')
        inherit_policy = selection == 'inherit'
        if inherit_policy:
            if hif_segment != 'main' or not resume:
                raise ValueError('沿用存档策略只能继续已有的本战。')
        else:
            profile = selected_profile(selection)
        if cli_resume and profile != UINET21_PROFILE:
            raise ValueError('The fixed HIF MaaCLI entry requires UINet 2.1')

    def prepare_profile():
        if not campaign and algorithm == UINET_HN:
            from agent.live_decision.high_score.exam_models import require_hn

            require_hn()
        if profile in HIF_EXPERIMENTS or qualifier_policy in HIF_EXPERIMENTS:
            from agent.live_decision.high_score.exam_models import require_shuki

            require_shuki()
        if uses_hif_transaction(profile):
            row, = (row for row in master.rows('IdolCard') if row['id'] == idol)
            if row['planType'] != 'ProducePlanType_Plan1':
                raise ValueError('the existing HIF fast and strong finals profiles require a Sense idol')
        if profile == STRONG_PROFILE:
            preflight_strong_provider()
        elif profile == FAST_PROFILE:
            from live_decision.hif_gkms_runtime import require_resources
            require_resources()

    if not inherit_policy:
        prepare_profile()
    from agent.route.chinai77 import PROFILE as chinai_profile
    from agent.route.chinai77 import prepare as prepare_chinai

    adviser_source = qualifier_policy if campaign else algorithm
    if profile == chinai_profile:
        options = (context.get_node_data('ProduceChinaiBattleSettings') or {}).get('attach') or {}
        menu = ((context.get_node_data('ProduceChinaiMenuSettings') or {}).get('attach') or {}
                if campaign and hif_segment is None else {})
        config = dict(config, chinai_opening=options.get('engine', 'solver'),
                      chinai_menu=menu.get('model', 'legacy'),
                      chinai_strict=options.get('strict') is True)
        if config['chinai_menu'] == 'package':
            config['hif_package_id'] = menu.get('hif_package_id')
    advisor = prepare_chinai(full=campaign and hif_segment is None, idol=idol,
        qualifier=None if hif_segment == 'main' else adviser_source, finals=profile, settings=config)
    package = getattr(advisor, 'package_mode', False) is True
    prices = {row['id']: row['actionPointQuantity'] for row in master.rows('Produce')}
    costs = {mode: prices[produce]}
    if campaign and hif_segment is None:
        costs['main'] = prices['produce-008']
    if hif_segment == 'main':
        from .hif import training_main_attribute

        settings = {}
        formation = dict(main_attr=training_main_attribute(context))
    else:
        formation_node = 'ProduceHifQualifierPreparationSettings' if campaign else 'ProduceHiroFormationSettings'
        settings = (context.get_node_data(formation_node) or {}).get('attach') or {}
        formation = {key: int(settings.get(key, 1)) for key in ('support_set', 'memory_set')}
        attribute = settings.get('attribute', 'Da')
        formation.update(rental_attr=attribute, main_attr=attribute)
    formation.update(note_boost=bool((context.get_node_data('ProduceUseNote') or {}).get('enabled', False)),
        pt_boost=bool((context.get_node_data('ProduceUsePt') or {}).get('enabled', False)))
    refill = 'ProduceLackAPRestore' in maa_next_nodes(context, 'ProduceLackAP')
    reward = 'hiro' if advisor is not None else selected_reward_policy(context)
    performance = selected_hiro_live_mode(context)
    retry = True
    if not campaign:
        failure = 'ProduceNIAFailedFlag' if mode == 'nia' else 'ProduceFailedFlag'
        retry = 'ProduceFailedStop' not in maa_next_nodes(context, failure)
    final_rank = selected_hajime_final_rank(context, mode)

    task = argv.task_detail
    if (task.entry != 'Produce' or not task.status.running or type(task.task_id) is not int
            or argv.node_name != 'ProduceHiroCampaignEntry' or argv.custom_action_name != 'ProduceRunHiroCampaign'):
        raise ValueError('Hiro cultivation requires the current native Produce task')
    # Both the Hiro route and the Maa exam borrow this same SDK controller.
    context = _PinnedContext(context)
    controller = context.tasker.controller
    nia_auditions = None
    if mode == 'nia':
        from .nia_auditions import selected_nia_auditions

        nia_auditions = selected_nia_auditions(context)

    def current_endpoint():
        info = controller.info
        verified = _instance_endpoint(_endpoint(context, expected_maa=maa, controller_info=info,
                                                require_calibrated_size=uses_hif_transaction(profile)))
        return info['hwnd'], verified

    hwnd, endpoint = current_endpoint()
    # The same window can resize as early as the selection inventory. Use
    # Hiro's frame-bound viewport for the entire native campaign, keeping
    # calibrated HIF transactions and inherited sessions pinned.
    follow_window = not campaign or (profile is not None and not inherit_policy and not uses_hif_transaction(profile))
    identity = _endpoint_identity(hwnd, endpoint, follow_window=follow_window)
    game = endpoint['game']
    if cli_resume and str(game['pid']) != os.environ.get('GKH_HIF_RESUME_GAME_PID'):
        raise ValueError('The MaaCLI game process differs from the requested HIF session')
    position = _read_hif_resume_position(runtime, game, idol, profile) if restore_position else None
    resume_max_stamina = None
    if cli_resume and not review_deck and position is None and (runtime / 'resume-position.json').is_file():
        try:
            # The finals share the same stamina limit. Use only that value
            # across rounds, with the original process and receipts verified.
            resume_max_stamina = _read_hif_resume_position(runtime, game, idol, profile)['max_stamina']
        except (OSError, KeyError, ValueError):
            pass
    run_id = f"hiro-{game['pid']}-{game['created_at_100ns']}-{task.task_id}"
    # Both GUI and CLI task counters restart with their Maa process.
    owner = 'cli' if cli_resume else 'maa'
    run_id += f"-{owner}-{endpoint['maa']['created_at_100ns']}"
    report = dict(run_id=run_id, task_id=task.task_id, produce=produce, idol=idol, status='running',
                  starts={}, exams=[], events=[], inputs=[], reward_policy=reward)
    report['exam_policies'] = ({'qualify': qualifier_policy, 'main': profile}
                               if campaign else {mode: algorithm})
    if campaign:
        report['finals_policy_profile'] = profile
    if retry and final_rank is not None:
        report['hajime_final_rank_target'] = final_rank
    if performance is not None:
        report['live_performance_mode'] = performance
    if resume:
        report['start_mode'] = 'resume'
    record_file = runtime / f'result-{run_id}.json'

    def report_event(data):
        if data['event'] in ('hif_rental_view', 'hif_memory_view') or (
                data['event'] == 'hif_preselect' and data.get('page') in ('step2', 'step3')):
            # Calibration logs the first white point. Formation selection may
            # happen minutes later. Record its own exposure, never the pixels.
            from .hif_hdr import DisplayController

            controller = context.tasker.controller
            if isinstance(controller, DisplayController) and controller.latest is not None:
                data = dict(data, capture_white=controller.latest.white, capture_number=controller.counter)
        if data['event'] == 'hiro_exam_deck':
            # Count the rows actually written before admission, independently
            # of Hiro's sequence IDs for frames and nested observations.
            data = dict(data, through_event=sum(row['segment'] == data['segment'] for row in report['events']))
        log(data)
        if data['event'] == 'hif_window_capture':
            report['window_capture'] = data
        elif data['event'] == 'hif_preselect':
            report.setdefault('selection', []).append(data)
        elif data['event'] == 'hif_preselect_view':
            history = report.setdefault('selection_views', [])
            history.append(data)
            del history[:-32]
        elif data['event'] == 'hif_rental':
            report.setdefault('rental_events', []).append(data)
            if data['state'] in ('verified', 'observed'):
                report['rental'] = {k: data[k] for k in ('mode', 'support_id', 'level', 'breaks')}
        elif data['event'] == 'hif_rental_view':
            history = report.setdefault('rental_views', [])
            history.append(data)
            del history[:-48]
        elif data['event'] == 'hif_memory_view':
            history = report.setdefault('memory_views', [])
            history.append(data)
            del history[:-48]
        if data['event'] == 'hiro_live_performance_action':
            report.setdefault('live_performance_actions', []).append(data['action'])
        if data['event'] in ('cultivation_exam_result', 'finals_round_result',
                             'hiro_hif_selected_qualifier_memory', 'hiro_exam_deck', 'hiro_formal_hif_attempt',
                             'exam_retry'):
            report['exams'].append(data)
        elif data['event'] == 'hiro_hif_resume_segment':
            report['resume_segment'] = data['segment']
            write_hif_record(record_file, report)
        elif data['event'] == 'hiro_hif_segment_stopped':
            report['reason'] = data['reason']
        elif data['event'] == 'hiro_cultivation_events':
            report['events'].append(data)
        elif data['event'] in ('hiro_maa_input', 'idol_road_maa_input'):
            report['inputs'].append(data)
        if data['event'] == 'hiro_hif_selected_qualifier_memory' and data.get('memory'):
            report['qualifier_memory'] = list(data['memory'])
            write_hif_record(record_file, report)
        if advisor is not None and data['event'] == 'cultivation_exam_result':
            advisor.note_result(data)

    def authorize():
        current = context.get_task_job()
        if context.tasker.stopping or current.job_id != task.task_id or not current.status.running:
            raise ValueError('the active Maa Produce task changed')
        if _endpoint_identity(*current_endpoint(), follow_window=follow_window) != identity:
            raise ValueError('the active Maa input endpoint changed')

    def quote_receipt(starts):
        report['starts'] = starts
        plan = report.get('formation_plan') or {}
        selected = plan.get('main_attr') or report.get('main_attr') or formation.get('main_attr')
        source = 'formation_plan' if plan else report.get('main_attr_source', 'settings')
        if selected in ('Vo', 'Da', 'Vi'):
            for segment, receipt in starts.items():
                if (segment in costs and segment not in inherited_starts and receipt.get('sdk_success') is True
                        and 'main_attr' not in receipt
                        and type(receipt.get('job_id')) is int and receipt['job_id'] > 0):
                    receipt.update(main_attr=selected, main_attr_source=source)
        write_hif_record(record_file, report)

    def make_device(scope, *, preview=False):
        authorize()
        if context.tasker.controller.set_screenshot_target_long_side(1280) is not True:
            raise ValueError('the Maa Produce viewport could not be configured')
        device_type, options = HiroMaaDevice, {}
        if package:
            from .hif_hdr import PackageDevice, registered, bind_display

            display = None
            if registered():
                display = scope.enter_context(bind_display(
                    context, hwnd, authorize, lambda: _maa_client_size(hwnd), report_event, preview=preview))
            else:
                report_event(dict(event='hif_window_capture', source='maa'))
            device_type, options = PackageDevice, dict(display=display, preview=preview)
        device = device_type(context, authorize, log=report_event,
                             read_window_size=(lambda: _maa_client_size(hwnd)) if follow_window else None,
                             recover_window_swipes=mode == 'hajime', **options)
        device.produce_run_id = run_id
        return device

    with ExitStack() as scope:
        if advisor is not None:
            scope.callback(advisor.tracker.master.catalog.db.close)
        lock = scope.enter_context(ExitStack())
        lock.enter_context(locked_hif_record(path))
        if campaign:
            # Keep device and OCR ownership across the two segment runtimes.
            scope.enter_context(_RUNTIME_OWNER)
        if package:
            from .hif_preselect import preview_preselection

            display = (context.get_node_data('ProduceHifDisplaySettings') or {}).get('attach') or {}
            selection = display.get('mode', 'preview')
            if selection not in ('preview', 'manual'):
                raise ValueError('HIF 选人：选人检查设置无效，已停止。')
            request = None
            if not resume:
                from .hif_rental import announce, rental_request

                request = rental_request(context, master, idol, getattr(advisor, 'package', None))
                if request is not None:
                    if (auto_formation_selected(context) or settings.get('memory_cards')
                            or settings.get('support_effects') or settings.get('support_cards')):
                        raise ValueError('HIF 借卡：指定借卡和游戏内手选请使用「游戏内保存的套组」。')
                    announce(request, report_event, preview=selection == 'preview')
                    advisor.formation['rental_request'] = (request, formation['support_set'])
                    scope.callback(advisor.formation.pop, 'rental_request', None)
            if selection == 'preview':
                from agent.live_decision.hiro_maa_device import hiro_maa_route

                # Never create/supersede a trace, bind a model or run an opening in this mode.
                device = make_device(scope, preview=True)
                with hiro_maa_route(device, lambda img: _read_ocr(context, img)) as rt:
                    preview_preselection(rt, skin, log=report_event, rental=request)
                report['status'] = 'preview'
                return report
        memory_goals = (None if hif_segment == 'qualify' or cli_resume
                        else memory_settings.prepare(context, master, idol, hif=campaign))
        scope.enter_context(hiro_live_mode(performance, log=report_event))
        legacy_round = None
        prior = _latest_hiro_cultivation(runtime, game) if resume else None
        if campaign and prior and prior[1]:
            from .hif_package_menu import check_resume

            check_resume(prior[1], advisor, idol)
        if inherit_policy:
            source, profile, legacy = _inherited_hif_finals(path, runtime, game, idol, master, prior)
            report['inherited_finals_source'] = source
            report['finals_policy_profile'] = report['exam_policies']['main'] = profile
            prepare_profile()
            if legacy is not None:
                # An older Hiro run may share the process and idol. Its
                # checkpoint cannot become the continuation of this old save.
                prior = None
                if legacy['ownership']['owner'] == 'task275':
                    authorize()
                    legacy = _finish_original_hif_round(context, legacy, lock, path, runtime,
                        attempt_id=f'{task.task_id}-{run_id}-resume', client_size=tuple(game['observed_client_size']))
                from .terminal_source import bind_terminal_return
                _, terminal = bind_terminal_return(legacy, runtime)
                if terminal is not None:
                    legacy_round = terminal['terminal_settlement']['round_number']
                    report['inherited_round'] = dict(round_number=legacy_round, score=terminal['terminal_settlement']['score'],
                                                     source=terminal['id'])
        if campaign and path.is_file():
            active = json.loads(path.read_bytes())
            if (active['ownership']['owner'] == 'task275' or active['transition']['pending'] is not None
                    or (active.get('ledger') or {}).get('pending') is not None):
                if not inherit_policy or _legacy_game_matches(active, game):
                    raise ValueError('the existing HIF input receipt is unresolved')
        # A separate Maa task may resume the same game. A new cultivation,
        # another idol or a settled run starts its own Hiro trace.
        report['trace_run'] = _trace_run(runtime, game, report, mode, resume, full_hif=campaign and hif_segment is None,
                                         prior=prior)
        if package and resume:
            paid = report['starts'].get('qualify')
            if not isinstance(paid, dict) or paid.get('sdk_success') is not True:
                raise ValueError('HIF 选人：缺少成功的选拔开局回执。请先核对游戏进度，未开局时从首页新开培育。')
        inherited_starts = frozenset(report['starts'])
        if 'inherited_round' in report:
            legacy_round = report['inherited_round']['round_number']
        trace_root = runtime / report['trace_run']
        if advisor is not None:
            scope.enter_context(advisor.bind(report, prior[1] if prior else None,
                                             lambda: write_hif_record(record_file, report)))
        write_hif_record(record_file, report, create=True)
        try:
            device = make_device(scope)
            resume_schedule = None
            if cli_resume:
                image = device.screenshot()
                saved_file = trace_root / 'main' / 'native-exam.json'
                saved_exam = json.loads(saved_file.read_bytes()) if saved_file.is_file() and not review_deck else None
                if saved_exam and (saved_exam['label'] not in ('r1', 'r2') or saved_exam['algorithm'] != profile
                        or saved_exam['binding']['exam']['idol'] != idol):
                    saved_exam = None
                if saved_exam:
                    resume_max_stamina = None  # This exam already bound stamina and its schedule.
                elif resume_max_stamina is not None:
                    image, resume_schedule = resume_open_finals_schedule(device, lambda img: _read_ocr(context, img), image)
                    if resume_schedule is not None:
                        report_event(dict(event='hiro_exam_opening_schedule', exam='r2', opened=True, closed=True,
                                          current_turn=1, multipliers=resume_schedule['permil']))
                if (not hif.is_finals_strip(image)
                        and not (saved_exam and pending_exam_panel(context, image, saved_exam))):
                    result = read_finals_result(context, image) if (saved_exam or position is None) and not review_deck else {}
                    observed_round = result.get('finals_round') if result.get('kind') == 'final' else result.get('round_result')
                    number = int(saved_exam['label'][1]) if saved_exam else observed_round
                    if number not in (1, 2) or observed_finals_round_score(result, number) is None:
                        raise ValueError('The fixed HIF MaaCLI entry requires the current finals exam or its observed round result')
                    if not saved_exam:
                        report_event(dict(event='finals_round_result', exam=f'r{number}', page_kind=result['kind'],
                                          **{key: result[key] for key in
                                             ('finals_round', 'rank', 'score', 'round_score', 'entries')}))
                elif resume_max_stamina is not None and resume_schedule is None:
                    with hiro_maa_ocr(lambda img: _read_ocr(context, img)):
                        if finals_opening_round(image) != 2:
                            resume_max_stamina = None
            from .cultivation_dispatch import RouteReceipts

            device.route_receipts = RouteReceipts(device, report, lambda: write_hif_record(record_file, report))
            memory_settings.bind(device, memory_goals, report_event)
            opening = HiroOpening(costs=costs, persist=quote_receipt,
                                  refill=device.route_receipts.refill if refill else False)
            opening.starts.update(report['starts'])

            def opening_submitted(segment):
                return segment in opening.starts

            deferred_memory = {}

            def enter(rt, segment=mode, memory=()):
                if segment == 'qualify' and package:
                    from .hif_preselect import preselect_entry

                    direct = preselect_entry(rt)
                    if direct and (auto_formation_selected(context) or settings.get('memory_cards')):
                        raise ValueError('HIF 选人：自动编成或扫描回忆需要先从游戏首页启动。')
                    # Leave an already verified scenario or Step 1 on screen.
                    ready = True
                elif segment in ('hajime', 'nia'):
                    ready = at_produce_scenario(rt.screen.shot())
                else:
                    ready = segment == 'main' and opening_steps.on_finals_page(rt.screen.shot())
                if not ready:
                    finish.finish_produce_end(rt, go_home=True)

                inventory = None
                if advisor is not None and hif_segment == 'main' and not ready:
                    from .chinai77_finals import account_memories

                    inventory = account_memories(rt, skin)

                def setup(runtime):
                    return product_formation(runtime, segment, context, device, settings, report,
                                             skin=skin, formation=formation, deferred_memory=deferred_memory)

                def verify_idol(frame):
                    return verify_finals_idol(frame, master, idol)

                def selected_memory(runtime):
                    select_finals_memory(runtime, master, idol)
                    if advisor is not None:
                        from .chinai77_finals import collect_selected

                        try:
                            verify_idol(runtime.screen.shot())
                        except ValueError as error:
                            # The actual charged button still has its own fresh identity check.
                            advisor.issue('selected memory', error)
                            return
                        collect_selected(runtime, advisor, inventory)

                checks = {}
                if package:
                    from .hif_preselect import verify_start_items

                    checks['package_mode'] = True

                    def before_charge():
                        verify_start_items(rt.screen.frame, segment, formation)
                        if segment == 'qualify':
                            advisor.verify_formation()

                    checks['before_start'] = before_charge
                elif segment == 'qualify' and getattr(advisor, 'hif8', False) is True:
                    checks['before_start'] = advisor.verify_formation
                opening.enter(rt, segment, skin=skin, difficulty=difficulty, memory=memory, formation=formation,
                              setup=setup, verify_idol=verify_idol if segment == 'main' else None,
                              select_memory=selected_memory if hif_segment == 'main' else None, **checks)

            def ocr(image):
                return _read_ocr(context, image)

            def planned_main_attr():
                return (report.get('formation_plan') or {}).get('main_attr') or (
                    formation['main_attr'] if campaign else None)

            main_attr = report.get('main_attr') or formation['main_attr']
            if 'main_attr' not in report and hif_segment != 'main' and auto_formation_selected(context):
                main_attr = planned_main_attr

            if review_deck:
                plan_type = next((row['planType'] for row in master.rows('IdolCard') if row['id'] == idol), None)
                result = _review_hif_resume_deck(device, ocr, runtime / run_id / 'exam-deck', plan_type)
                report['deck_review'] = result
                report['status'] = 'reviewed' if result['opened'] and result['closed'] else 'stopped'
                if not result['closed']:
                    raise ValueError('Hiro did not confirm closing the HIF deck panel')
                return report

            if campaign:
                report['qualifier_policy'] = qualifier_policy if hif_segment != 'main' else None
                finals = None
                finals_policy = profile or 'uinet-2.1'
                if uses_hif_transaction(profile):
                    # The parent holds the shared route lock. This scoped
                    # battle session retains its own receipts under this run
                    # instead of overwriting the legacy cultivation record.
                    finals = play_formal_hif_finals(context, runtime=runtime, trace_run=report['trace_run'],
                        game=game, profile=profile,
                        authorize=authorize, log=report_event)
                play_options = {} if position is None else {'recovered_position': position}
                if resume_max_stamina is not None:
                    play_options['resume_max_stamina'] = resume_max_stamina
                if resume_schedule is not None:
                    play_options['resume_schedule'] = resume_schedule
                play = play_hif_exam(context, idol, log=report_event, play_finals=finals,
                                      qualifier_policy=qualifier_policy, finals_policy=finals_policy, **play_options)
                if hif_segment is None:
                    code = run_hiro_hif_campaign(device, ocr, skin=skin, enter=enter, play_exam=play, log=report_event,
                        produce_policy=produce_policy,
                        main_attr=main_attr, save_frame=_capture_sink(report_event),
                        opening_submitted=opening_submitted, reward_policy=reward, resume_qualifier=resume,
                        resume_segment=report.get('resume_segment'), standalone_memory=report.get('qualifier_memory'),
                        trace_root=trace_root)
                    if code == 0 and getattr(advisor, 'package_mode', False) is True:
                        advisor.verify_completion()
                    report['status'] = 'settled' if code == 0 else 'stopped'
                else:
                    run_hiro_cultivation(device, ocr, mode=mode, skin=skin, main_attr=main_attr,
                        produce_policy=produce_policy,
                        enter=None if resume else enter, play_exam=play, log=report_event,
                        save_frame=_capture_sink(report_event), retry=not cli_resume,
                        opening_submitted=lambda: opening_submitted(mode), reward_policy=reward, resume_saved=resume,
                        resume_exam_label=position['exam'] if position is not None else None, trace_root=trace_root,
                        **({'settled_finals_round': legacy_round} if legacy_round is not None else {}))
                    report['status'] = 'settled'
            else:
                prior_report = prior[1] if prior else None
                opening_retry = mode == 'hajime' and _hajime_opening_retry(prior_report, report)
                held_schedule = None
                native_position = trace_root / 'hajime/native-exam.json'
                lesson_opening_retry = (resume and mode == 'hajime' and algorithm != 'recommended'
                    and not native_position.is_file() and _same_paid_hajime_run(prior_report, report)
                    and prior_report.get('status') == 'stopped'
                    and prior_report.get('reason') in ('cultivation_exam_lesson_master_ambiguous',
                                                      'cultivation_hajime_resume_lesson_opening_unverified'))
                deck_interrupted = (prior_report is not None and prior_report.get('reason') in _HAJIME_HELD_DECK_STOPS)
                opening_deck_held = opening_retry and deck_interrupted and not native_position.is_file()
                if (resume and mode == 'hajime' and (opening_deck_held or _owned_hajime_combat_deck_pending(
                        runtime, native_position, prior_report, report))):
                    from .hiro_exam_deck import close_open_hajime_combat_deck

                    if close_open_hajime_combat_deck(device, ocr, recover_retry=deck_interrupted):
                        report_event(dict(event='hajime_resume_closed_combat_deck'))
                if (resume and opening_retry and native_position.is_file()
                        and prior_report['reason'] in ('cultivation_hajime_opening_changed_after_deck_review',
                                                       'cultivation_hajime_schedule_close_unverified')):
                    saved = json.loads(native_position.read_bytes())
                    label, pending = saved['label'], saved.get('pending') or {}
                    exam = saved['binding']['exam']
                    if (label in ('hajime-mid1', 'hajime-final') and saved['algorithm'] == algorithm
                            and exam['produce'] == produce and exam['idol'] == idol and pending.get('confirmed')
                            and pending['action']['kind'] == 'PLAY_CARD'):
                        with hiro_maa_ocr(ocr):
                            closed = close_held_hajime_schedule(device.screenshot, device.tap, time.sleep, label)
                        if closed is not None:
                            _, panel = closed
                            held_schedule = dict(label=label, job=pending['job'], panel=panel)
                            report_event(dict(event='hajime_resume_closed_audition_schedule', exam=label,
                                              current_turn=panel['current_turn'], prior_job=pending['job']))
                battle_options = {} if held_schedule is None else {'resume_audition_schedule': held_schedule}
                battle = play_cultivation_exam(context, CultivationEntry(produce, idol, None), algorithm,
                                               log=report_event, retry_hajime_opening=opening_retry, **battle_options)
                run_hiro_cultivation(device, ocr, mode=mode, difficulty=difficulty, skin=skin,
                    produce_policy=produce_policy,
                    enter=None if resume else enter, main_attr=main_attr,
                    play_exam=battle, log=report_event, save_frame=_capture_sink(report_event), retry=retry,
                    final_rank=final_rank, nia_auditions=nia_auditions,
                    opening_submitted=lambda: opening_submitted(mode), reward_policy=reward, resume_saved=resume,
                    retry_hajime_lesson_opening=lesson_opening_retry,
                    review_hajime_deck=mode == 'hajime' and algorithm != 'recommended',
                    fallback=nia_fallback(context, authorize) if mode == 'nia' else None, trace_root=trace_root)
                report['status'] = 'settled'
            if (report['status'] == 'settled' and memory_goals
                    and device.memory_settlement.phase != 'complete'):
                raise ResumeBlocked('回忆结算：未核对最终回忆，不继续下一局。')
            if report['status'] == 'settled' and deferred_memory:
                from agent.live_decision.hiro_maa_device import hiro_maa_route

                try:
                    with hiro_maa_route(device, ocr) as rt:
                        report['formation_inventory']['memory_refresh_after'] = finish_deferred_memories(
                            rt, **deferred_memory)
                except Exception as error:
                    # The cultivation is already settled. Keep the remaining slices pending.
                    report['formation_inventory']['memory_refresh_after'] = {
                        'complete': False, 'pending': deferred_memory['keys'], 'reason': str(error),
                    }
        except Exception as error:
            report.update(status='stopped', reason=str(error))
            raise
        finally:
            write_hif_record(record_file, report)
    return report


def _latest_hiro_cultivation(runtime, game):
    prefix = f"hiro-{game['pid']}-{game['created_at_100ns']}-"
    identity = re.compile(re.escape(prefix) + r'[0-9]+(?:-(?:cli|maa)-[0-9]+(?:-loop-[0-9]+)?)?')
    reports = (p for p in runtime.glob(f'result-{prefix}*.json')
               if identity.fullmatch(p.stem.removeprefix('result-')))
    last = max(reports, key=lambda p: p.stat().st_mtime_ns, default=None)
    if last is not None:
        try:
            prior = json.loads(last.read_bytes())
        except (OSError, ValueError):
            return last, None
        if not isinstance(prior, dict):
            return last, None
        trace = prior.get('trace_run')
        continues = (prior.get('status') in ('running', 'stopped') or
                     prior.get('status') == 'reviewed' and (prior.get('deck_review') or {}).get('closed') is True)
        if (isinstance(trace, str) and identity.fullmatch(trace)
                and prior.get('run_id') == last.stem.removeprefix('result-')
                and continues):
            return last, prior
        return last, None
    return None


def _hajime_opening_retry(prior, report):
    """Reuse the current audition only after a recorded stop before its first decision."""
    if not prior or prior.get('status') != 'stopped' or prior.get('reason') not in (
            'idol_road_no_progress:cultivation-opening-hud',
            'cultivation_hajime_opening_schedule_unverified',
            'cultivation_hajime_opening_support_upgrade_unverified',
            *_HAJIME_HELD_DECK_STOPS,
            'cultivation_hajime_schedule_close_unverified',
            'cultivation_hajime_opening_deck_unverified',
            'cultivation_hajime_opening_changed_after_deck_review'):
        return False
    return _same_paid_hajime_run(prior, report)


def _same_paid_hajime_run(prior, report):
    return (prior is not None
            and all(prior.get(key) == report.get(key) for key in ('trace_run', 'produce', 'idol', 'exam_policies'))
            and (report.get('starts') or {}).get('hajime', {}).get('sdk_success') is True)


def _owned_hajime_combat_deck_pending(runtime, position, prior, report):
    """Verify the saved battle and the sending Maa task share this paid trace."""
    if not _same_paid_hajime_run(prior, report) or not position.is_file():
        return False
    try:
        saved = json.loads(position.read_bytes())
        pending = saved.get('pending') or {}
        exam = saved['binding']['exam']
        label = saved['label']
        lesson_panel = (re.fullmatch(r'hajime-lesson-(?:vo|da|vi)(?:-(?:sp|hard))?', label)
                        and exam.get('lesson') is True
                        and prior.get('status') == 'stopped'
                        and prior.get('reason') in _HAJIME_HELD_DECK_STOPS
                        and prior.get('starts') == report.get('starts'))
        if ((label not in ('hajime-mid1', 'hajime-final') and not lesson_panel)
                or saved['algorithm'] != report['exam_policies']['hajime']
                or exam['produce'] != report['produce'] or exam['idol'] != report['idol']
                or pending.get('sending') or pending.get('action', {}).get('kind') != 'PLAY_CARD'
                or any(type(pending.get(field)) is not int or pending[field] <= 0 for field in ('job', 'confirmed'))):
            return False

        taps = pending['taps']
        if (not taps or taps[0]['job'] != pending['job'] or taps[0]['run'] != pending['run']
                or not any(tap['job'] == pending['confirmed'] and tap['phase'] == 'card-confirm'
                           for tap in taps)):
            return False
        owners = {saved['run'], *(tap['run'] for tap in taps)}
        for owner in owners:
            if not isinstance(owner, str) or not re.fullmatch(r'hiro-\d+-\d+-\d+-maa-\d+', owner):
                return False
            record = json.loads((runtime / f'result-{owner}.json').read_bytes())
            if (record.get('run_id') != owner or record.get('status') not in ('running', 'stopped')
                    or not _same_paid_hajime_run(record, report)
                    or (lesson_panel and record.get('starts') != report.get('starts'))):
                return False
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return False
    return True


def _finish_original_hif_round(context, record, lock, path, runtime, *, attempt_id, client_size):
    from live_decision.hif_battle_entry import HifBattleRequest, run_hif_battle

    from .ownership import locked_hif_record

    # Only the original round owner can close its input receipts. That call
    # takes its own lease; it returns before Hiro advances the cultivation.
    source = record['run_id']
    request = HifBattleRequest.from_record(record, attempt_id=attempt_id, client_size=client_size)
    lock.close()
    outcome = run_hif_battle(context, request=request, path=path, runtime=runtime, authorised_run_id=source)
    if outcome.get('status') != 'TERMINAL_VERIFIED' or outcome.get('returned_to_nonbattle') is not True:
        raise ValueError(outcome.get('stop_reason') or '原本战出牌回执尚未结算。')
    lock.enter_context(locked_hif_record(path))
    current = json.loads(path.read_bytes())
    if current['run_id'] != source:
        raise ValueError('原本战回执属于另一局。')
    return current


def _legacy_game_matches(record, game):
    from .host import windows_route_clock
    from .new_run import start_record
    from .cultivation_factory import _factory_bound_game

    if record['ownership']['game_pid'] != game['pid']:
        return False
    start = start_record(record.get('handoff')) or {}
    if not start.get('creation_task'):
        # Until an older owner is identified, its pending receipt remains
        # protected by the same exclusive lock as other HIF entries.
        return True
    saved, _ = _factory_bound_game(record, now=windows_route_clock().now())
    return all(saved.get(key) == game[key] for key in ('pid', 'created_at_100ns'))


def _inherited_hif_finals(path, runtime, game, idol, master, latest):
    from live_decision.hif_current_battle_session import unfinished_formal_finals

    from agent.live_decision.hif_profiles import supported_hif_identity

    from .hif import active_hif_role
    from .host import windows_route_clock
    from .new_run import start_record
    from .cultivation import _budget_container
    from .battle_policy import FORMAL_PROFILES, HIF_EXPERIMENTS, retained_profile
    from .nonbattle_date import navigation_closed
    from .cultivation_factory import _factory_bound_game

    last, prior = latest or (None, None)
    if path.is_file() and (last is None or path.stat().st_mtime_ns > last.stat().st_mtime_ns):
        record = json.loads(path.read_bytes())
        start = start_record(record.get('handoff')) or {}
        if record['ownership']['game_pid'] == game['pid'] and start.get('status') == 'complete':
            saved_game, _ = _factory_bound_game(record, now=windows_route_clock().now())
            if all(saved_game.get(k) == game[k] for k in ('pid', 'created_at_100ns')):
                role = active_hif_role(record, default=None)
                if role is None:
                    raise ValueError('原本战存档未记录已确认的偶像。')
                identity = supported_hif_identity(*role)
                names = [SimpleNamespace(text=value) for value in (identity.idol, identity.song)]
                tables = {key: master.rows(key) for key in ('Character', 'IdolCard')}
                budget = (_budget_container(record.get('handoff')) or {}).get('automatic_cultivation') or {}
                if (cultivation_idol(names, tables) != idol or budget.get('status') == 'complete'
                        or (record['handoff'].get('closing') or {}).get('state') == 'complete'):
                    raise ValueError('最近的本战存档已结束或属于另一位偶像。')
                if (record['transition']['pending'] is not None or (record.get('ledger') or {}).get('pending') is not None
                        or not navigation_closed(record)):
                    raise ValueError('原培育仍有待核的页面或资源派发，已保留原始记录。')
                return record['run_id'], retained_profile(record['handoff']), record
    if prior and prior.get('idol') == idol and prior.get('produce') in ('produce-007', 'produce-008'):
        trace = prior['trace_run']
        if (prior['produce'] == 'produce-008' or 'main' in (prior.get('starts') or {})
                or prior.get('resume_segment') == 'main' or (runtime / trace / 'main/native-exam.json').is_file()
                or unfinished_formal_finals(runtime, trace, game['pid'])):
            policy = (prior.get('exam_policies') or {}).get('main') or prior.get('finals_policy_profile')
            if policy in FORMAL_PROFILES or policy in HIF_EXPERIMENTS:
                return trace, policy, None
            raise ValueError('当前本战记录缺少原出牌策略。')
    raise ValueError('没有找到与当前游戏和偶像对应的未结束本战存档。')


def _paid_main_attr(prior, segment, report):
    """Only carry the attribute from this start, never the preset-writing plan."""
    start = (prior.get('starts') or {}).get(segment) or {}
    if (start.get('sdk_success') is not True or type(start.get('job_id')) is not int or start['job_id'] <= 0
            or start.get('confirmed_idol', report['idol']) != report['idol']):
        return
    attr, source = start.get('main_attr'), start.get('main_attr_source')
    if attr is None and prior.get('main_attr_segment') == segment:
        attr, source = prior.get('main_attr'), prior.get('main_attr_source')
    if attr is None and prior.get('produce') == report.get('produce'):
        # Older reports store the applied automatic plan alongside the AP receipt.
        plan = prior.get('formation_plan') or {}
        if (isinstance(plan, dict) and isinstance(prior.get('formation_changes'), dict)
                and plan.get('mode', prior['produce']) == prior['produce']
                and (plan.get('idol') or {}).get('idol_card_id', report['idol']) == report['idol']):
            attr, source = plan.get('main_attr'), 'formation_plan'
    if attr in ('Vo', 'Da', 'Vi') and source in ('formation_plan', 'settings'):
        report.update(main_attr=attr, main_attr_source=source, main_attr_segment=segment)


def _trace_run(runtime, game, report, mode, resume, *, full_hif=False, prior=...):
    run_id = report['run_id']
    if not resume:
        return run_id
    if prior is ...:
        prior = _latest_hiro_cultivation(runtime, game)
    _, prior = prior or (None, None)
    if prior is not None and prior.get('idol') == report['idol'] and (prior.get('produce') == report['produce'] or
                              {prior.get('produce'), report['produce']} == {'produce-007', 'produce-008'}):
        trace = prior['trace_run']
        starts = prior.get('starts') or {}
        memory = prior.get('qualifier_memory')
        from live_decision.hif_current_battle_session import unfinished_formal_finals

        def unfinished(segment):
            return ((runtime / trace / segment / 'native-exam.json').is_file()
                    or segment == 'main' and unfinished_formal_finals(runtime, trace, game['pid']))

        if not full_hif and mode in ('qualify', 'main'):
            other = 'main' if mode == 'qualify' else 'qualify'
            if unfinished(other):
                raise ValueError(f'cultivation_unsettled_hif_segment:{other}')
        resume_main = full_hif and (prior.get('resume_segment') == 'main' or 'main' in starts
                                    or unfinished('main'))
        segment = 'main' if resume_main else mode
        previous_policy = (prior.get('exam_policies') or {}).get(segment)
        if previous_policy != report['exam_policies'][segment]:
            if unfinished(segment):
                raise ValueError(f'当前考试仍有 {previous_policy} 的未结算记录，请用该策略续跑。')
            if (not full_hif and not starts and not prior.get('ap_refills') and not prior.get('route_pending')
                    and not prior.get('memory_settlement')
                    and not (runtime / trace / segment / 'steps.jsonl').is_file()):
                return run_id
        if starts:
            report['starts'] = dict(starts)
            _paid_main_attr(prior, segment, report)
        for key in ('ap_refills', 'route_pending', 'memory_settlement'):
            if prior.get(key):
                report[key] = dict(prior[key])
        if mode == 'main' and prior.get('inherited_round'):
            report['inherited_round'] = dict(prior['inherited_round'])
        if full_hif:
            if resume_main:
                report['resume_segment'] = 'main'
            if memory:
                report['qualifier_memory'] = list(memory)
        return trace
    return run_id
