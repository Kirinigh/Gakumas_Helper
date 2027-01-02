"""Run the selected cultivation under a single Maa Produce task."""

import os
import re
import json
import time
from types import SimpleNamespace
from pathlib import Path
from functools import partial
from contextlib import ExitStack, contextmanager

from agent.production import preferences
from agent.production.paths import resource
from agent.production.vision import hif
from agent.production.vision import ocr as vision_ocr
from agent.production.runtime import nav, frame, finish, live_mode
from agent.production.runtime import opening as opening_steps
from agent.production.loop.errors import ResumeBlocked
from agent.production.devices.active import MAA_SESSION_OWNER
from agent.production.loop.ap_refill import refill_scope
from agent.production.state.idol_locks import cultivation_profile
from agent.live_decision.live_core.device import MaaDevice, maa_ocr
from agent.live_decision.cultivation_maa_exam import (
    HAJIME_LEGEND,
    CultivationEntry,
    cultivation_idol,
    pending_exam_panel,
    close_held_hajime_schedule,
    localized_cultivation_idol,
)
from agent.live_decision.high_score.tower_gnrpa import load_native_tower
from agent.live_decision.high_score.policy_factory import supports_mode, prepare_policy, uses_hif_transaction

from .hif_exam import (
    play_hif_exam,
    read_finals_result,
    finals_opening_round,
    play_formal_hif_finals,
    observed_finals_round_score,
    resume_open_finals_schedule,
)
from .exam_handoff import ExamHandoff
from .hif_campaign import _read_ocr, run_hif_campaign
from .cultivation_run import (
    nia_fallback,
    _capture_sink,
    maa_next_nodes,
    selected_reward_policy,
    run_cultivation_segment,
    selected_hajime_final_rank,
    selected_cultivation_policy,
)
from .cultivation_opening import CultivationOpening, start_ap_quote, at_produce_scenario, formation_opening_options
from .cultivation_request import CultivationRequest, attached
from .cultivation_formation import (
    formation_assets,
    auto_formation_selected,
    finish_deferred_memories,
    build_qualifier_formation,
)

_HAJIME_HELD_DECK_STOPS = (
    'cultivation_hajime_deck_control_changed',
    'cultivation_hajime_deck_panel_changed',
)


def selected_presentation_mode(context):
    settings = attached(context, 'ProduceHiroLiveSettings')
    mode = settings.get('mode')
    if mode in (None, 'default'):
        return None
    if mode not in ('auto', 'play', 'play_pick', 'watch', 'pick'):
        raise ValueError('未知的培育演出选项')
    return mode


class _Performance(live_mode.LiveDriver):
    def __init__(self, mode, log):
        super().__init__({'GKH_PRODUCE_LIVE': 'play' if mode == 'play_pick' else mode})
        self.log = log

    def step(self, *args, **kwargs):
        action = super().step(*args, **kwargs)
        if self.log is not None and action in ('start', 'skip', 'confirm'):
            self.log(dict(event='hiro_live_performance_action', action=action))
        return action


@contextmanager
def presentation_mode(mode, *, log=None):
    if mode is None:
        with live_mode.bind(driver=live_mode.LiveDriver()):
            yield
        return
    driver = _Performance(mode, log)
    photo = 'stop' if mode in ('watch', 'pick', 'play_pick') else 'auto'
    with live_mode.bind(driver=driver, photo_override=photo):
        yield


@contextmanager
def qualifier_formation(rt, settings, context, device, report):
    """Use the already supported local gallery and memory scans inside Hiro setup."""
    from agent.utils.runtime_paths import resolve_runtime_path
    from agent.live_decision.catalog import SkillCardFeatureCatalog
    from agent.live_decision.hif_capture_adapter import adapt_hif_context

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


def _formation_preferences(context, what):
    fields = (context.get_node_data('ProduceFormationPreferences') or {}).get('attach') or {}
    return preferences.bind(preferences.formation_options(fields, support='support' in what, memory='memory' in what))


@contextmanager
def product_formation(rt, segment, context, device, settings, report, *, skin, formation=None, deferred_memory=None,
                      manual_idol=False, requested_rental=None):
    """Keep explicit idol and rental choices local to this qualifier."""
    from agent.route.chinai77 import current_campaign
    from agent.production.produce import idol_select

    from .cultivation_formation import formation_request, check_formation_plan

    advisor = current_campaign() if segment == 'qualify' else None
    arena = getattr(device, 'arena_training', None)

    def maa_idol_selection(runtime, _skin, *, scope=None):
        if _skin != skin:
            raise ResumeBlocked('当前偶像卡与编成时选择的卡不一致。')
        runtime.drive(lambda frame: True if nav.find(frame, 'Produce.TextStepIndicator1') is not None
                      else None, opening_steps.STEP_TIMEOUT, 'wait for the idol selection step')
        device.authorise()
        overrides = {
            'ProduceChooseSupport': {'recognition': 'DirectHit', 'action': 'DoNothing', 'next': []},
        }
        if arena and arena.job.idol != arena.job.primary:
            master = arena.job.master
            card, = (c for c in master.rows('IdolCard') if c['id'] == arena.job.idol)
            person, = (c for c in master.rows('Character') if c['id'] == card['characterId'])
            choice = dict(idol_name=person['lastName'] + person['firstName'], song_name=card['name'])
            overrides['ProduceChooseIdol'] = dict(custom_recognition_param=choice)
        job = context.run_task('ProduceChooseIdolFlag', pipeline_override=overrides)
        if not job or job.status.succeeded is not True:
            raise ResumeBlocked('the Maa idol selection did not reach the support step')

    with ExitStack() as scope:
        if segment == 'qualify' and manual_idol:
            from .hif_preselect import guard_preselected

            scope.enter_context(guard_preselected(opening_steps, rt, skin, log=device.log))
        elif segment != 'main' and not idol_select.has_image(skin):
            scope.enter_context(opening_steps.bind(step1=maa_idol_selection))
        plan = None
        node = (context.get_node_data('ProduceHifAutoFormationSettings') or {}) if segment != 'main' else {}
        options = node.get('attach') or {}
        if options.get('auto') is True:
            what, consent = formation_request(options)
            source = (context.get_node_data('ProduceHifPlanImport') or {}).get('attach') or {}
            if source.get('blueprint') and not (advisor or arena):
                options = dict(options, blueprint=source['blueprint'])
            scope.enter_context(_formation_preferences(context, what))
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
                    inventory_options=options, deferred_memory=deferred_memory, requested_rental=requested_rental)
        elif segment == 'qualify':
            if arena:
                settings = dict(settings, support_cards='', support_effects='')
            scope.enter_context(qualifier_formation(rt, settings, context, device, report))
        if advisor is not None:
            from agent.route.chinai77_formation import watch_formation

            scope.enter_context(watch_formation(advisor, plan))
        elif segment == 'qualify' and (manual_idol or requested_rental is not None):
            if not plan:
                from .hif_preselect_memory import guard_saved_sets

                scope.enter_context(guard_saved_sets(rt))
            if requested_rental is not None:
                from .hif_rental import bind_rental

                number = ((plan or {}).get('support') or {}).get('set') or formation['support_set']
                scope.enter_context(bind_rental(rt, requested_rental, number, device.log))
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
    try:
        actual = _finals_idol(frame, {key: master.rows(key) for key in ('Character', 'IdolCard')})
    except ValueError as error:
        if str(error) == 'cultivation_exam_launch_idol_unread':
            return None
        raise
    if actual != expected:
        raise ValueError('本战确认页的偶像与客户端所选偶像不一致，请检查游戏中的编成。')
    return actual


def select_finals_memory(rt, master, expected):
    """Use the visible memory header in the sorted, paged selector."""
    from agent.production.produce import memory_picker as picker
    from agent.production.produce import memory_select as memory

    from .cultivation_formation import finals_memory_cells

    tables = {key: master.rows(key) for key in ('Character', 'IdolCard')}
    try:
        current = _finals_idol(rt.screen.frame, tables)
    except ValueError:
        # Let the ordinary paid-button check read its own frame as the page settles.
        return
    if current == expected:
        return
    observed = header = None

    def selected_card(image):
        nonlocal header
        if header is None:
            rows = vision_ocr.screen_texts(image, (292, 12, 267, 75))
            try:
                header = [_idol_from_title_and_name(rows, tables)]
            except ValueError:
                header = []
        return header

    def shoot():
        nonlocal observed, header
        header = None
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
            # A short last row can shift. Prefer a detected centre and otherwise
            # retain the upstream slot. Re-tapping a selected slot can confirm it.
            index = divmod(memory.MEMORY_CELLS.index((x, y)), len(picker.COL_X))
            cell = cells.get(index)
            if cell is not None:
                if picker.cell_selected(frame.img, cell):
                    return
                x, y = cell['center']
        if (x, y) == memory.MEMORY_OK_BTN:
            # The selector just read the selected header. Use its OK position
            # even when the label did not OCR, without a second screenshot.
            if selected_card(frame.img) != [expected]:
                raise ResumeBlocked('未确认选中的回忆属于指定偶像卡，未派发确认。')
        observed = None
        return rt.device.tap(x, y)

    def swipe(x1, y1, x2, y2, duration):
        nonlocal observed
        list_frame()
        observed = None
        return rt.device.swipe(x1, y1, x2, y2, duration=duration)

    found = memory.select_memory(
        (expected,), shoot=shoot, click=click, sleep=rt.sleep, swipe=swipe,
        texts_of=selected_card)
    if not found:
        raise ResumeBlocked('选拔回忆列表未找到客户端所选偶像卡。')


def _review_hif_resume_deck(device, ocr, capture_dir, plan_type):
    """Use Hiro's read-only deck panel while the current exam is open."""
    from agent.live_decision.live_core.device import maa_route

    from .exam_deck import review_combat_deck

    with maa_route(device, ocr) as rt:
        return review_combat_deck(rt, plan_type, capture_dir=capture_dir)


def _review_hif_deck(capture_dir, plan_type, *, shoot, click, swipe):
    """Use the caller's active Maa route for both a fresh opening and a manual review."""
    from .exam_deck import review_hif_deck

    return review_hif_deck(capture_dir, plan_type, shoot=shoot, click=click, swipe=swipe)


def _run_prefixes(game):
    """One history for this game process, including runs started before the migration."""
    process = f"{game['pid']}-{game['created_at_100ns']}-"
    return 'gkh-' + process, 'hiro-' + process


def cultivation_run_id(endpoint, task_id, *, cli=False, iteration=None):
    prefix, _ = _run_prefixes(endpoint['game'])
    owner = 'cli' if cli else 'maa'
    run = f"{prefix}{task_id}-{owner}-{endpoint['maa']['created_at_100ns']}"
    return run if iteration is None else f'{run}-loop-{iteration}'


def _read_hif_resume_position(runtime, game, idol, profile):
    position = json.loads((runtime / 'resume-position.json').read_bytes())
    prefix = _run_prefixes(game)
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
    from agent.live_decision.live_core.device import maa_route

    _, tables = load_native_tower()
    skin, _ = _selected_skin(context, tables.master())
    device = MaaDevice(ui.context, ui.authorised, log=ui.attempts.append)
    formation = {key: int(options[key]) for key in ('support_set', 'memory_set')}
    attribute = options['attribute']
    formation.update(rental_attr=attribute, main_attr=attribute)
    report['produce'] = 'produce-007'
    cost, = (row['actionPointQuantity'] for row in tables.master().rows('Produce') if row['id'] == report['produce'])

    def stop_refill(*args, **kwargs):
        raise ResumeBlocked('选拔编成准备不使用 AP 补剂。')

    with maa_route(device, lambda image: _read_ocr(context, image), clock=ui.clock, sleep=ui.sleep) as rt:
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


def cultivation_count(context):
    """A typed zero requests continuous runs. Absent counts still mean one job."""
    node = context.get_node_data('ProduceCampaignCountSettings') or {}
    count = (node.get('attach') or {}).get('runs', 1)
    if count in ('all', '0') or type(count) is int and count == 0:
        return None
    if isinstance(count, str) and count.isascii() and count.isdecimal():
        count = int(count)
    if type(count) is not int or count < 1:
        raise ValueError('培育次数必须是 0 或正整数。')
    return count


@cultivation_profile()
def run_campaign(context, argv, *, campaign, log, hif_segment=None, produce_policy=None):
    # Both HIF segments and all exam retries belong to one run. Arena training
    # already owns its sides, switch restoration and separate retry budget.
    limit = 1 if os.environ.get('GKH_HIF_RESUME_CLI') == '1' else cultivation_count(context)
    chain = {} if limit == 1 else {'batch': {'index': 1, 'limit': limit}}
    while True:
        report = _run_campaign_once(context, argv, campaign=campaign, log=log, hif_segment=hif_segment,
                                produce_policy=produce_policy, chain=chain)
        job = chain.pop('job', None)
        if job:
            if not (step := job.next_step(report, log)):
                return report
            chain['step'] = step
            continue
        batch = report.get('batch')
        if (not batch or report['status'] != 'settled'
                or report.get('finals_skipped') not in (None, 'qualifier_eliminated')
                or (limit is not None and batch['index'] >= limit) or context.tasker.stopping):
            return report
        chain = {'batch': dict(batch, index=batch['index'] + 1), 'endpoint': chain['endpoint']}


def _run_campaign_once(context, argv, *, campaign, log, hif_segment, produce_policy, chain):
    templates = resource('assets/pack/ui/templates.json')
    if not templates.is_file():
        raise FileNotFoundError(templates)
    request = CultivationRequest.read(context, campaign=campaign, segment=hif_segment, chain=chain)
    route = _Campaign(context, argv, request, chain, log)
    return route.run(produce_policy)


class _Campaign:
    """Bind one Maa job to one CampaignState. Only run_campaign can request another game."""

    def __init__(self, context, argv, request, chain, log):
        from .bootstrap import _product_paths

        self.context, self.argv, self.request = context, argv, request
        self.chain, self.log = chain, log
        self.batch = chain.get('batch')
        self.master = load_native_tower()[1].master()
        self.skin, self.idol = _selected_skin(context, self.master)
        if request.produce == HAJIME_LEGEND:
            if self.idol != 'i_card-hski-3-018':
                raise ValueError('cultivation_legend_idol_unsupported')
            if request.resume:
                raise ValueError('cultivation_legend_resume_unverified')
        self.path, self.runtime, self.maa = _product_paths()
        self.job = self._arena_job()
        if self.job:
            self.chain['job'] = self.job
            self.skin, self.idol = self.job.skin, self.job.idol
        elif 'step' in chain:
            raise ResumeBlocked('竞技场练卡：连续培育设置改变，已停止。')
        self.requested_rental = self.switches = None
        self.deferred_memory = {}

    def _arena_job(self):
        if not self.request.includes_finals or self.request.cli:
            return None
        from agent.production.brain.arena_goals import sides

        from . import memory_settings
        from .bootstrap import _endpoint, _instance_endpoint
        from .arena_campaign import prepare_job

        fields = memory_settings.options(self.context)
        if not sides(fields):
            return None
        step = self.chain.get('step')
        if self.request.resume:
            endpoint = _endpoint(self.context, expected_maa=self.maa, require_calibrated_size=False)
            prior = _latest_cultivation(self.runtime, _instance_endpoint(endpoint)['game'])
            step = ((prior and prior[1] or {}).get('arena_training') or {}).get('step')
            if not step:
                raise ResumeBlocked('竞技场练卡：没有可核对的本次进度，请从新培育开始。')
        return prepare_job(self.master, self.idol, fields, step=step, segment=self.request.segment)

    def _prepare_profile(self):
        request = self.request
        selected = ((self.qualifier_policy if request.segment != 'main' else None, self.profile)
                    if request.hif else (request.algorithm,))
        for key in dict.fromkeys(selected):
            prepare_policy(key)
        if uses_hif_transaction(self.profile):
            row, = (row for row in self.master.rows('IdolCard') if row['id'] == self.idol)
            if row['planType'] != 'ProducePlanType_Plan1':
                raise ValueError('the existing HIF fast and strong finals profiles require a Sense idol')

    def _choose_policy(self, scope):
        from agent.production.brain.cultivation_policy import prepare_campaign

        from .chinai77 import PROFILE

        request, context = self.request, self.context
        self.qualifier_policy = request.qualifier(context)
        if request.hif and request.segment != 'main' and not supports_mode(self.qualifier_policy, 'qualify'):
            raise ValueError('unknown qualifier exam policy')
        self.profile, self.inherit, config = request.finals(context)
        self.ordinary_qualifier = request.hif and request.mode == 'qualify' and self.profile != PROFILE and not request.cli
        self.display = request.display(context) if self.ordinary_qualifier else 'auto'
        if not self.inherit and self.display != 'preview':
            self._prepare_profile()
        if self.profile == PROFILE:
            options = attached(context, 'ProduceChinaiBattleSettings')
            config = dict(config, chinai_opening=options.get('engine', 'solver'),
                          chinai_strict=options.get('strict') is True)
        qualifier = self.qualifier_policy if request.hif else request.algorithm
        self.advisor = prepare_campaign(full=request.full_hif, idol=self.idol, finals=self.profile, settings=config,
                               qualifier=None if request.segment == 'main' else qualifier)
        if self.advisor is not None:
            scope.callback(self.advisor.tracker.master.catalog.db.close)

    def _options(self):
        request, context = self.request, self.context
        self.costs, self.settings, self.formation = request.opening(context, self.master)
        self.refill = 'ProduceLackAPRestore' in maa_next_nodes(context, 'ProduceLackAP')
        reward = 'hiro' if self.advisor is not None else selected_reward_policy(context)
        self.performance = selected_presentation_mode(context)
        self.allow_defeat = (request.hif and not request.cli
                             and attached(context, 'ProduceHifAcceptDefeatSettings').get('accept') is True)
        failure = 'ProduceNIAFailedFlag' if request.mode == 'nia' else 'ProduceFailedFlag'
        self.retry = request.hif or 'ProduceFailedStop' not in maa_next_nodes(context, failure)
        self.final_rank = selected_hajime_final_rank(context, request.mode)
        return reward

    def _endpoint(self):
        from .bootstrap import _endpoint, _instance_endpoint

        info = self.controller.info
        endpoint = _endpoint(self.context, expected_maa=self.maa, controller_info=info,
                             require_calibrated_size=uses_hif_transaction(self.profile))
        return info['hwnd'], _instance_endpoint(endpoint)

    def _bind_task(self):
        from .bootstrap import _PinnedContext

        self.task = self.argv.task_detail
        task, argv, request = self.task, self.argv, self.request
        if (task.entry != 'Produce' or not task.status.running or type(task.task_id) is not int
                or argv.node_name != 'ProduceHiroCampaignEntry' or argv.custom_action_name != 'ProduceRunHiroCampaign'):
            raise ValueError('培育流程须使用当前 Maa 的开始培育任务')
        self.context = _PinnedContext(self.context)
        self.controller = self.context.tasker.controller
        self.nia_auditions = None
        if request.mode == 'nia':
            from .nia_auditions import selected_nia_auditions

            self.nia_auditions = selected_nia_auditions(self.context)
        self.hwnd, endpoint = self._endpoint()
        self.game = endpoint['game']
        # A LIVE rotation may resize this window. Calibrated and inherited sessions stay pinned.
        self.follow_window = (not request.hif or request.segment == 'qualify'
                              or (self.profile is not None and not self.inherit and not uses_hif_transaction(self.profile)))
        self.identity = _endpoint_identity(self.hwnd, endpoint, follow_window=self.follow_window)
        identity = task.task_id, self.identity
        if (self.job or self.batch) and self.chain.setdefault('endpoint', identity) != identity:
            raise ResumeBlocked(('竞技场练卡：' if self.job else '') + '连续培育的任务或进程已改变。')
        if request.cli and str(self.game['pid']) != os.environ.get('GKH_HIF_RESUME_GAME_PID'):
            raise ValueError('The MaaCLI game process differs from the requested HIF session')
        return endpoint

    def authorize(self):
        current = self.context.get_task_job()
        if self.context.tasker.stopping or current.job_id != self.task.task_id or not current.status.running:
            raise ValueError('the active Maa Produce task changed')
        if _endpoint_identity(*self._endpoint(), follow_window=self.follow_window) != self.identity:
            raise ValueError('the active Maa input endpoint changed')

    def _cli_position(self):
        request = self.request
        self.position = self.resume_max_stamina = self.resume_schedule = None
        if request.restore_position:
            self.position = _read_hif_resume_position(self.runtime, self.game, self.idol, self.profile)
        if (request.cli and not request.review_deck and self.position is None
                and (self.runtime / 'resume-position.json').is_file()):
            try:
                # Carry only a verified stamina limit, never an earlier round's actions.
                saved = _read_hif_resume_position(self.runtime, self.game, self.idol, self.profile)
                self.resume_max_stamina = saved['max_stamina']
            except (OSError, KeyError, ValueError):
                pass

    def _new_record(self, endpoint, reward):
        from .campaign_state import CampaignState

        request = self.request
        iteration = self.batch['index'] if not self.job and self.batch and self.batch['index'] > 1 else None
        run_id = cultivation_run_id(endpoint, self.task.task_id, cli=request.cli, iteration=iteration)
        if self.job:
            run_id += f"-arena-{self.job.side}-{self.job.step['retry']}"
        report = dict(run_id=run_id, task_id=self.task.task_id, produce=request.produce, idol=self.idol, status='running',
                      starts={}, exams=[], events=[], inputs=[], reward_policy=reward)
        if request.hif:
            report.update(exam_policies={'qualify': self.qualifier_policy, 'main': self.profile},
                          finals_policy_profile=self.profile, allow_defeat=self.allow_defeat)
        else:
            report['exam_policies'] = {request.mode: request.algorithm}
        if self.retry and self.final_rank is not None:
            report['hajime_final_rank_target'] = self.final_rank
        if self.performance is not None:
            report['live_performance_mode'] = self.performance
        if request.resume:
            report['start_mode'] = 'resume'
        return CampaignState(self.runtime, report, context=self.context, log=self.log, hif=request.hif,
                             arena=self.job is not None)

    @property
    def report(self):
        return self.record.report

    def ocr(self, image):
        return _read_ocr(self.context, image)

    def _device(self, scope, *, preview=False):
        from .bootstrap import _maa_client_size

        self.authorize()
        if self.context.tasker.controller.set_screenshot_target_long_side(1280) is not True:
            raise ValueError('the Maa Produce viewport could not be configured')
        device_type, options = MaaDevice, {}
        read_size = partial(_maa_client_size, self.hwnd)
        if self.display != 'auto' or self.requested_rental is not None:
            from .hif_hdr import HifDisplayDevice, registered, bind_display

            display = None
            if registered():
                display = scope.enter_context(bind_display(
                    self.context, self.hwnd, self.authorize, read_size, self.record.observe, preview=preview))
            else:
                self.record.observe(dict(event='hif_window_capture', source='maa'))
            device_type, options = HifDisplayDevice, dict(display=display, preview=preview)
        device = device_type(self.context, self.authorize, log=self.record.observe,
                             read_window_size=read_size if self.follow_window else None,
                             recover_window_swipes=self.request.mode == 'hajime', **options)
        device.produce_run_id = self.report['run_id']
        if self.allow_defeat:
            device.accept_hif_defeat = True
        return device

    def _preview(self, scope):
        """Resolve an explicit rental only on a new qualifier or a read-only preview."""
        if not self.ordinary_qualifier or self.request.resume and self.display != 'preview':
            return False
        from .hif_rental import announce, rental_request

        preview = self.display == 'preview'
        self.requested_rental = rental_request(self.context, self.master, self.idol)
        if self.requested_rental is not None:
            if self.job and not preview:
                raise ResumeBlocked('竞技场练卡的手动编成只核对，请保留已选租借。')
            announce(self.requested_rental, self.record.observe, preview=preview)
        if not preview:
            return False
        from agent.live_decision.live_core.device import maa_route

        from .hif_preselect import preview_preselection

        device = self._device(scope, preview=True)
        with maa_route(device, self.ocr) as rt:
            preview_preselection(rt, self.skin, log=self.record.observe, rental=self.requested_rental)
        self.report['status'] = 'preview'
        return True

    def _preferences(self, scope):
        from . import memory_settings

        if self.job:
            self.goals = self.job.goals, self.job.book, memory_settings.identity(self.master, self.idol)
        elif self.request.segment == 'qualify' or self.request.cli:
            self.goals = None
        else:
            self.goals = memory_settings.prepare(self.context, self.master, self.idol, hif=self.request.hif)
        fields = attached(self.context, 'ProduceTaskPreferences')
        options = preferences.task_options(fields, finals=self.request.includes_finals)
        debug = attached(self.context, 'ProduceRecognitionChecks')
        options['GKH_DEBUG_RECOG'] = '1' if debug.get('details') is True else '0'
        scope.enter_context(preferences.bind(options))
        scope.enter_context(presentation_mode(self.performance, log=self.record.observe))

    def _inherit_finals(self, scope, lock, prior):
        from agent.production.brain.cultivation_policy import prepare_campaign

        from .chinai77 import PROFILE

        source, self.profile, legacy = _inherited_hif_finals(
            self.path, self.runtime, self.game, self.idol, self.master, prior)
        report = self.report
        report['inherited_finals_source'] = source
        report['finals_policy_profile'] = report['exam_policies']['main'] = self.profile
        self._prepare_profile()
        if self.profile == PROFILE:
            previous = prior[1] if prior and prior[1].get('trace_run') == source and legacy is None else None
            self.advisor = prepare_campaign(full=False, idol=self.idol, qualifier=None, finals=self.profile,
                                   settings=_inherited_chinai_settings(previous))
            scope.callback(self.advisor.tracker.master.catalog.db.close)
            report['reward_policy'] = 'hiro'
            report['exam_policies'] = dict(previous['exam_policies'], main=self.profile)
        if legacy is None:
            return prior
        # Never attach a different trace just because it shares the running process and idol.
        if legacy['ownership']['owner'] == 'task275':
            self.authorize()
            legacy = _finish_original_hif_round(
                self.context, legacy, lock, self.path, self.runtime,
                attempt_id=f"{self.task.task_id}-{report['run_id']}-resume",
                client_size=tuple(self.game['observed_client_size']))
        from .terminal_source import bind_terminal_return

        _, terminal = bind_terminal_return(legacy, self.runtime)
        if terminal is not None:
            result = terminal['terminal_settlement']
            report['inherited_round'] = dict(round_number=result['round_number'], score=result['score'],
                                             source=terminal['id'])
        return None

    def _resume_trace(self, scope, lock):
        route, report = self.request, self.report
        prior = _latest_cultivation(self.runtime, self.game) if route.resume else None
        if prior and prior[1] and prior[1].get('arena_training') and not self.job:
            raise ResumeBlocked('竞技场练卡：请按原目标继续这份培育。')
        if self.inherit:
            prior = self._inherit_finals(scope, lock, prior)
        if route.hif and self.path.is_file():
            active = json.loads(self.path.read_bytes())
            if (active['ownership']['owner'] == 'task275' or active['transition']['pending'] is not None
                    or (active.get('ledger') or {}).get('pending') is not None):
                if not self.inherit or _legacy_game_matches(active, self.game):
                    raise ValueError('the existing HIF input receipt is unresolved')
        report['trace_run'] = _trace_run(self.runtime, self.game, report, route.mode, route.resume,
                                         full_hif=route.full_hif, prior=prior)
        self.trace_root = self.runtime / report['trace_run']
        saved = prior[1] if prior and prior[1] and prior[1].get('trace_run') == report['trace_run'] else None
        if self.batch and not self.job and not self.inherit:
            previous = (saved or {}).get('batch') or {}
            index, limit = previous.get('index'), self.batch['limit']
            if previous.get('limit') == limit and type(index) is int and index >= 1 and (limit is None or index <= limit):
                self.batch['index'] = index
            report['batch'] = self.batch
            self.log(dict(event='cultivation_batch', **self.batch))
        if self.job and route.resume and (not saved or (report.get('arena_training') or {}).get('step') != self.job.step):
            raise ResumeBlocked('竞技场练卡：存档与本次练卡进度不符，已停止。')
        return saved

    def _bind_policy(self, scope, saved):
        if self.advisor is not None:
            scope.enter_context(self.advisor.bind(self.report, saved, self.record.persist))
        elif self.request.hif:
            from agent.production.brain import cultivation_policy

            policy = selected_cultivation_policy(self.context, idol=self.idol, arena=self.job is not None)
            scope.enter_context(cultivation_policy.bind(policy))
            self.report['reward_policy'] = 'recommended' if policy.cards == 'recommended' else 'hiro'
            self.report['cultivation_policy'] = policy.describe()

    def _cli_resume(self):
        image = self.device.screenshot()
        saved_file = self.trace_root / 'main/native-exam.json'
        review = self.request.review_deck
        exam = json.loads(saved_file.read_bytes()) if saved_file.is_file() and not review else None
        if exam and (exam['label'] not in ('r1', 'r2') or exam['algorithm'] != self.profile
                     or exam['binding']['exam']['idol'] != self.idol):
            exam = None
        if exam:
            self.resume_max_stamina = None
        elif self.resume_max_stamina is not None:
            image, self.resume_schedule = resume_open_finals_schedule(self.device, self.ocr, image)
            if self.resume_schedule is not None:
                self.record.observe(dict(event='hiro_exam_opening_schedule', exam='r2', opened=True, closed=True,
                                         current_turn=1, multipliers=self.resume_schedule['permil']))
        if not hif.is_finals_strip(image) and not (exam and pending_exam_panel(self.context, image, exam)):
            result = read_finals_result(self.context, image) if (exam or self.position is None) and not review else {}
            observed = result.get('finals_round') if result.get('kind') == 'final' else result.get('round_result')
            number = int(exam['label'][1]) if exam else observed
            if number not in (1, 2) or observed_finals_round_score(result, number) is None:
                raise ValueError('The fixed HIF MaaCLI entry requires the current finals exam or its observed round result')
            if not exam:
                self.record.observe(dict(event='finals_round_result', exam=f'r{number}', page_kind=result['kind'],
                                         **{key: result[key] for key in
                                            ('finals_round', 'rank', 'score', 'round_score', 'entries')}))
        elif self.resume_max_stamina is not None and self.resume_schedule is None:
            with maa_ocr(self.ocr):
                if finals_opening_round(image) != 2:
                    self.resume_max_stamina = None

    def _bind_opening(self, scope, saved):
        from . import memory_settings

        self.device = device = self._device(scope)
        if self.request.hif and saved and saved.get('exams'):
            # Only an immediately preceding final can supply the obscured result.
            last = saved['exams'][-1]
            if last.get('event') == 'finals_round_result' and last.get('page_kind') == 'final':
                device.previous_final = last
        if self.request.cli:
            self._cli_resume()
        device.route_receipts = self.record.receipts(device)
        if self.job:
            from .arena_campaign import TrainingRun

            device.arena_training = TrainingRun(self.job, device.route_receipts, self.record.observe, chain=self.chain)
            self.switches = device.arena_training.switches
            device.route_receipts.persist()
        memory_settings.bind(device, self.goals, self.record.observe)
        self.opening = CultivationOpening.for_campaign(
            self.record, costs=self.costs, formation=self.formation,
            refill=device.route_receipts.refill if self.refill else False)

    def _at_scenario(self, rt, segment):
        if segment == 'qualify' and self.display == 'manual':
            from .hif_preselect import preselect_entry

            direct = preselect_entry(rt)
            if direct and self.switches and not at_produce_scenario(rt.screen.shot()):
                raise ResumeBlocked('自动 Switch 需要先核实个人资料，请从首页或 HIF 剧本页进入，已保留当前手选。')
            if direct and (auto_formation_selected(self.context) or self.settings.get('memory_cards')):
                raise ValueError('HIF 选人：自动编成或扫描回忆需要先从游戏首页启动。')
            return True
        if segment in ('hajime', 'nia'):
            return at_produce_scenario(rt.screen.shot())
        return segment == 'main' and opening_steps.at_finals_entry(rt)

    def _formation(self, segment, rt):
        return product_formation(rt, segment, self.context, self.device, self.settings, self.report,
                                 skin=self.skin, formation=self.formation, deferred_memory=self.deferred_memory,
                                 manual_idol=self.display == 'manual', requested_rental=self.requested_rental)

    def _verify_idol(self, current):
        return verify_finals_idol(current, self.master, self.idol)

    def _selected_memory(self, inventory, rt):
        if self.request.segment == 'main':
            select_finals_memory(rt, self.master, self.idol)
        if self.job:
            if self._verify_idol(rt.screen.shot()) != self.idol:
                raise ResumeBlocked('竞技场练卡：未核实本战偶像。')
            if self.request.full_hif:
                self.device.arena_training.before_main(rt)
        if self.advisor is not None:
            from .chinai77_finals import collect_selected

            try:
                if self._verify_idol(rt.screen.shot()) is None:
                    return
            except ValueError as error:
                # The charged button still has its own fresh identity check.
                self.advisor.issue('selected memory', error)
                return
            collect_selected(rt, self.advisor, inventory)

    def enter(self, rt, segment=None, memory=()):
        segment = segment or self.request.mode
        ready = self._at_scenario(rt, segment)
        if not ready:
            finish.finish_produce_end(rt, go_home=True)
        if segment == 'qualify' and self.switches:
            self.switches.qualify(rt)
        inventory = None
        if self.advisor is not None and self.request.segment == 'main' and not ready:
            from .chinai77_finals import account_memories

            inventory = account_memories(rt, self.skin)
        select = segment == 'main' and (self.job or self.request.segment == 'main')
        begin = partial(self.opening.enter, rt, segment, skin=self.skin, difficulty=self.request.difficulty,
                        formation=self.formation, setup=partial(self._formation, segment),
                        verify_idol=self._verify_idol if segment == 'main' else None,
                        select_memory=partial(self._selected_memory, inventory) if select else None)
        if segment != 'main' or not self.switches:
            return begin(memory=memory)
        from .arena_switch import ReopenFinals

        try:
            begin(memory=memory)
        except ReopenFinals:
            # Only this pre-charge switch returns to the same opening.
            expected = self.switches.change_for_finals(rt)
            with opening_steps.bind(chained_finals=False, check_main_memory=opening_steps.check_main_memory):
                begin(memory=expected)

    def _planned_attribute(self):
        return (self.report.get('formation_plan') or {}).get('main_attr') or (
            self.formation['main_attr'] if self.request.hif else None)

    def _main_attribute(self):
        if ('main_attr' not in self.report and self.request.segment != 'main'
                and auto_formation_selected(self.context)):
            # Resolve after opening, when the actual preset and borrowed slot are known.
            return self._planned_attribute
        return self.report.get('main_attr') or self.formation['main_attr']

    def _review(self):
        plan = next((row['planType'] for row in self.master.rows('IdolCard') if row['id'] == self.idol), None)
        result = _review_hif_resume_deck(self.device, self.ocr, self.runtime / self.report['run_id'] / 'exam-deck', plan)
        self.report['deck_review'] = result
        self.report['status'] = 'reviewed' if result['opened'] and result['closed'] else 'stopped'
        if not result['closed']:
            raise ValueError('未确认 HIF 牌组面板已经关闭')

    def _hif_exam(self):
        report = self.report
        report['qualifier_policy'] = self.qualifier_policy if self.request.segment != 'main' else None
        finals = None
        if uses_hif_transaction(self.profile):
            finals = play_formal_hif_finals(self.context, runtime=self.runtime, trace_run=report['trace_run'],
                                            game=self.game, profile=self.profile, authorize=self.authorize,
                                            log=self.record.observe)
        options = {}
        if self.position is not None:
            options['recovered_position'] = self.position
        if self.resume_max_stamina is not None:
            options['resume_max_stamina'] = self.resume_max_stamina
        if self.resume_schedule is not None:
            options['resume_schedule'] = self.resume_schedule
        return play_hif_exam(self.context, self.idol, log=self.record.observe, play_finals=finals,
                             memory_plan=lambda: report.get('formation_plan'), qualifier_policy=self.qualifier_policy,
                             finals_policy=self.profile or 'uinet-2.1', **options)

    def _resume_hajime(self, saved, opening_retry):
        native = self.trace_root / 'hajime/native-exam.json'
        same = _same_paid_hajime_run(saved, self.report)
        lesson = (self.request.algorithm != 'recommended' and not native.is_file() and same
                  and saved.get('status') == 'stopped' and saved.get('reason') in (
                      'cultivation_exam_lesson_master_ambiguous', 'cultivation_hajime_resume_lesson_opening_unverified'))
        interrupted = saved is not None and saved.get('reason') in _HAJIME_HELD_DECK_STOPS
        if (opening_retry and interrupted and not native.is_file()
                or _owned_hajime_combat_deck_pending(self.runtime, native, saved, self.report)):
            from .exam_deck import close_open_hajime_combat_deck

            if close_open_hajime_combat_deck(self.device, self.ocr, recover_retry=interrupted):
                self.record.observe(dict(event='hajime_resume_closed_combat_deck'))
        if (opening_retry and native.is_file() and saved['reason'] in (
                'cultivation_hajime_opening_changed_after_deck_review', 'cultivation_hajime_schedule_close_unverified')):
            checkpoint = json.loads(native.read_bytes())
            label, pending = checkpoint['label'], checkpoint.get('pending') or {}
            exam = checkpoint['binding']['exam']
            if (label in ('hajime-mid1', 'hajime-final') and checkpoint['algorithm'] == self.request.algorithm
                    and exam['produce'] == self.request.produce and exam['idol'] == self.idol
                    and pending.get('confirmed') and pending['action']['kind'] == 'PLAY_CARD'):
                with maa_ocr(self.ocr):
                    closed = close_held_hajime_schedule(self.device.screenshot, self.device.tap, time.sleep, label)
                if closed is not None:
                    _, panel = closed
                    self.record.observe(dict(event='hajime_resume_closed_audition_schedule', exam=label,
                                             current_turn=panel['current_turn'], prior_job=pending['job']))
                    return lesson, dict(label=label, job=pending['job'], panel=panel)
        return lesson, None

    def _trial_options(self, saved):
        request = self.request
        opening_retry = request.mode == 'hajime' and _hajime_opening_retry(saved, self.report)
        lesson, schedule = False, None
        if request.resume and request.mode == 'hajime':
            lesson, schedule = self._resume_hajime(saved, opening_retry)
        options = {} if schedule is None else {'resume_audition_schedule': schedule}
        entry = CultivationEntry(request.produce, self.idol, None)
        battle = ExamHandoff(self.context, entry, request.algorithm, log=self.record.observe,
                                        retry_hajime_opening=opening_retry, **options)
        return dict(play_exam=battle, difficulty=request.difficulty, retry=self.retry, final_rank=self.final_rank,
                    nia_auditions=self.nia_auditions, retry_hajime_lesson_opening=lesson,
                    review_hajime_deck=request.mode == 'hajime' and request.algorithm != 'recommended',
                    fallback=nia_fallback(self.context, self.authorize) if request.mode == 'nia' else None)

    def _play(self, saved, produce_policy):
        request, report = self.request, self.report
        main_attr = self._main_attribute()
        if request.review_deck:
            self._review()
            return
        if request.hif:
            options = dict(play_exam=self._hif_exam())
        else:
            options = self._trial_options(saved)
        options.update(skin=self.skin, main_attr=main_attr, log=self.record.observe, reward_policy=report['reward_policy'],
                       produce_policy=produce_policy, save_frame=_capture_sink(self.record.observe), trace_root=self.trace_root)
        if request.full_hif:
            code = run_hif_campaign(self.device, self.ocr, enter=self.enter, refill_finals=self.opening.refill_finals,
                                    opening_submitted=self.opening.submitted, resume_qualifier=request.resume,
                                    resume_segment=report.get('resume_segment'), standalone_memory=report.get('qualifier_memory'),
                                    **options)
            report['status'] = 'settled' if code == 0 else 'stopped'
            if code != 0 and self.job and self.device.arena_training.proceed_after_rejection(self.device, self.ocr):
                report['status'] = 'arena_retry'
            return
        if request.hif:
            options.update(retry=not request.cli,
                           resume_exam_label=self.position['exam'] if self.position is not None else None)
            if (report.get('inherited_round') or {}).get('round_number') is not None:
                options['settled_finals_round'] = report['inherited_round']['round_number']
        run_cultivation_segment(self.device, self.ocr, mode=request.mode, enter=None if request.resume else self.enter,
                                opening_submitted=partial(self.opening.submitted, request.mode),
                                resume_saved=request.resume, **options)
        report['status'] = 'settled'

    def _settle(self):
        report = self.report
        if report['status'] != 'settled':
            return
        if report.get('batch') and report.get('route_pending'):
            report.update(status='stopped', reason='上一步操作的回执尚未确认，已保留本局进度。')
            return
        if self.goals:
            phase = self.device.memory_settlement.phase
            if phase != 'complete' and not (self.allow_defeat and report.get('defeat') and phase == 'ready'):
                raise ResumeBlocked('回忆结算：未核对最终回忆，不继续下一局。')
        if self.deferred_memory:
            from agent.live_decision.live_core.device import maa_route

            try:
                with _formation_preferences(self.context, ('memory',)), maa_route(self.device, self.ocr) as rt:
                    refresh = finish_deferred_memories(rt, **self.deferred_memory)
            except Exception as error:
                # Already settled. Only the unfinished inventory slices remain pending.
                refresh = dict(complete=False, pending=self.deferred_memory['keys'], reason=str(error))
            report['formation_inventory']['memory_refresh_after'] = refresh

    def _finish(self):
        report = self.report
        try:
            if self.switches and self.switches.state and report['status'] != 'running':
                from agent.live_decision.live_core.device import maa_route

                with maa_route(self.device, self.ocr) as rt:
                    self.switches.finish(rt)
        except Exception as error:
            reason = report.get('reason') or ''
            report.update(status='stopped', reason=f'{reason} 竞技场练卡：Switch 恢复待核实。{error}'.strip())
            self.record.observe(dict(event='memory_settlement', message=report['reason']))
            raise ResumeBlocked(report['reason']) from error
        finally:
            self.record.persist()

    def run(self, produce_policy):
        from .ownership import locked_hif_record

        with ExitStack() as scope:
            self._choose_policy(scope)
            reward = self._options()
            endpoint = self._bind_task()
            self._cli_position()
            self.record = self._new_record(endpoint, reward)
            lock = scope.enter_context(ExitStack())
            lock.enter_context(locked_hif_record(self.path))
            if self.request.hif:
                scope.enter_context(MAA_SESSION_OWNER)
            if self._preview(scope):
                return self.report
            self._preferences(scope)
            saved = self._resume_trace(scope, lock)
            self._bind_policy(scope, saved)
            self.record.begin(on_exam_result=self.advisor.note_result if self.advisor is not None else None)
            try:
                self._bind_opening(scope, saved)
                self._play(saved, produce_policy)
                self._settle()
            except Exception as error:
                self.report.update(status='stopped', reason=str(error))
                raise
            finally:
                self._finish()
        return self.report


def _latest_cultivation(runtime, game):
    prefixes = _run_prefixes(game)
    identity = re.compile('(?:' + '|'.join(map(re.escape, prefixes)) +
                          r')[0-9]+(?:-(?:cli|maa)-[0-9]+(?:-loop-[0-9]+|-arena-(?:main|sub)-[0-9]+)?)?')
    reports = (p for prefix in prefixes for p in runtime.glob(f'result-{prefix}*.json')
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
            if not isinstance(owner, str) or not re.fullmatch(r'(?:gkh|hiro)-\d+-\d+-\d+-maa-\d+(?:-loop-\d+)?', owner):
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
    from agent.live_decision.hif_battle_entry import HifBattleRequest, run_hif_battle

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


def _inherited_chinai_settings(prior):
    """A standalone resume reopens the saved engine, never the UI's current default."""
    saved = (prior or {}).get('chinai77') or {}
    if (saved.get('revision') != 1 or not isinstance(saved.get('state'), dict)
            or saved.get('engine') not in ('solver', 'v2', 'hybrid')):
        raise ValueError('原本战记录缺少千奈引擎或同局状态，未改用默认策略。')
    return dict(chinai_opening=saved['engine'], chinai_strict=bool(saved.get('strict')))


def _inherited_hif_finals(path, runtime, game, idol, master, latest):
    from agent.live_decision.hif_profiles import supported_hif_identity
    from agent.live_decision.hif_current_battle_session import unfinished_formal_finals

    from .hif import active_hif_role
    from .host import windows_route_clock
    from .new_run import start_record
    from .cultivation import _budget_container
    from .battle_policy import retained_finals, retained_profile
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
            if retained_finals(policy):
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
        prior = _latest_cultivation(runtime, game)
    _, prior = prior or (None, None)
    if prior is not None and prior.get('idol') == report['idol'] and (prior.get('produce') == report['produce'] or
                              {prior.get('produce'), report['produce']} == {'produce-007', 'produce-008'}):
        trace = prior['trace_run']
        starts = prior.get('starts') or {}
        memory = prior.get('qualifier_memory')
        from agent.live_decision.hif_current_battle_session import unfinished_formal_finals

        def in_flight(segment):
            # A saved board without an outstanding input is useful context,
            # not ownership of the next decision.
            position = runtime / trace / segment / 'native-exam.json'
            if position.is_file():
                saved = json.loads(position.read_bytes())
                if not isinstance(saved, dict) or saved.get('pending') is not None:
                    return True
            return segment == 'main' and unfinished_formal_finals(runtime, trace, game['pid'])

        if not full_hif and mode in ('qualify', 'main'):
            other = 'main' if mode == 'qualify' else 'qualify'
            if in_flight(other):
                raise ValueError(f'cultivation_unsettled_hif_segment:{other}')
        resume_main = full_hif and (prior.get('resume_segment') == 'main' or 'main' in starts
                                    or (runtime / trace / 'main/native-exam.json').is_file() or in_flight('main'))
        segment = 'main' if resume_main else mode
        previous_policy = (prior.get('exam_policies') or {}).get(segment)
        if previous_policy != report['exam_policies'][segment]:
            if in_flight(segment):
                raise ValueError(f'当前考试仍有 {previous_policy} 的未结算记录，请用该策略续跑。')
            if (not full_hif and not starts and not prior.get('ap_refills') and not prior.get('route_pending')
                    and not prior.get('memory_settlement')
                    and not (runtime / trace / segment / 'steps.jsonl').is_file()):
                if not (runtime / trace / segment / 'native-exam.json').is_file():
                    return run_id
        if starts:
            report['starts'] = dict(starts)
            _paid_main_attr(prior, segment, report)
        for key in ('ap_refills', 'ap_refusals', 'route_pending', 'memory_settlement', 'arena_training', 'defeat'):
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
