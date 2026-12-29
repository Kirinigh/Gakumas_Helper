"""One opt-in adviser over both Hiro segments, with the host retaining all inputs."""
from __future__ import annotations

from copy import copy, deepcopy
from contextlib import contextmanager
from contextvars import ContextVar

from agent.route.chinai77_policy import IDOL, PROFILE, MenuPolicy, resource_root
from agent.live_decision.live_core.chinai import ChinaiExamPlan

_active = ContextVar('gkh_chinai77', default=None)


def current_campaign():
    return _active.get()


@contextmanager
def shelf_scope(advisor, page):
    """Attribute only this visit's receipts to its shelf, even on a resumable stop."""
    previous = advisor.shelf
    advisor.shelf = page
    try:
        yield
    finally:
        advisor.shelf = previous
        advisor.store_review = None


def _master():
    from agent.production.paths import prepare_rules

    prepare_rules()
    from gakumas_exam.master import Master

    return Master()


def prepare(*, full, idol, qualifier, finals, settings):
    if PROFILE not in (qualifier, finals):
        return None
    if settings.get('chinai_menu') == 'package' or settings.get('chinai_opening') == 'package':
        if (not full or qualifier != PROFILE or finals != PROFILE or settings.get('chinai_menu') != 'package'
                or settings.get('chinai_opening') != 'package'):
            raise ValueError('本机策略包须从普通 H.I.F. 全程入口使用，不能混用其他策略。')
        from .hif_package import load_package
        from .chinai77_state import ChinaiState
        from .hif_package_menu import PackageMenu

        package = load_package(settings.get('hif_package_id'), idol)
        tracker = ChinaiState(_master(), idol=idol, history=True)
        return Campaign(PackageMenu(package), tracker, account_settings(settings), package=package)
    # A standalone final starts from the actual selected memory. It has no
    # qualifier policy or access to a different cultivation's observations.
    if idol != IDOL or finals != PROFILE or qualifier != (PROFILE if full else None):
        raise ValueError('ChinAI 77 仅支持倉本千奈「空と約束」的普通 H.I.F. 全流程或本战。')
    from agent.live_decision.hif_gkms_runtime import require_uinet21_resources

    account = account_settings(settings)
    engine = settings.get('chinai_opening', 'solver')
    if engine not in ('solver', 'v2', 'hybrid', 'v3'):
        raise ValueError('ChinAI 77 出牌方式未知。')
    menu = settings.get('chinai_menu', 'legacy')
    if menu not in ('legacy', 'hif8') or menu == 'hif8' and not full:
        raise ValueError('HIF8 需要从千奈全程选拔开始，无法使用独立本战回忆重建开局。')
    strict = engine == 'v3' or menu == 'hif8' or settings.get('chinai_strict') is True
    if not strict:
        require_uinet21_resources()
    opening = None
    if engine == 'v3' or menu == 'hif8':
        from agent.route.chinai77_bundle import Bundle

        try:
            bundle = Bundle(resource_root().parent / 'chinai-hif8' / 'Chinai-GKH')
        except OSError as exc:
            raise ValueError('缺少本地 ChinAI HIF8 / V3 联调包。') from exc
        if engine == 'v3':
            opening = bundle
    if engine in ('v2', 'hybrid'):
        from agent.live_decision.high_score.chinai77_opening import load_opening

        try:
            opening = load_opening(resource_root())
        except FileNotFoundError as exc:
            raise ValueError('未准备千奈小模型 V2。请先准备本地模型，或选择规则 77 搜索。') from exc
    try:
        if menu == 'hif8':
            from agent.route.chinai77_hif8 import Hif8Menu

            policy = Hif8Menu(resource_root(), bundle)
        else:
            policy = MenuPolicy(resource_root())
    except (FileNotFoundError, ImportError) as exc:
        raise ValueError('缺少 ChinAI 77 资源。请先准备本地求解器、规则主表和菜单模型。') from exc
    from agent.route.chinai77_state import ChinaiState

    return Campaign(policy, ChinaiState(_master()), account, opening=opening, strict=strict,
                    hybrid=engine == 'hybrid', hif8=menu == 'hif8')


def account_settings(settings):
    """Only explicit, idol-specific values. Unspecified and level zero are distinct."""
    result = {}
    for key, maximum in (('level_limit_rank', 6), ('potential_rank', 4), ('dearness_level', 37),
                         ('panel_04', 5), ('panel_06', 6)):
        raw = settings.get('chinai_' + key)
        if raw in (None, '', 'auto'):
            continue
        if str(raw) not in {str(i) for i in range(int(key == 'dearness_level'), maximum + 1)}:
            raise ValueError(f'ChinAI 77 设置超出范围 {key}')
        if key.startswith('panel_'):
            result.setdefault('growth_panel', {})['produce_growth_panel_sheet-hif-' + key[-2:]] = int(raw)
        else:
            result[key] = int(raw)
    return result


class Campaign:
    def __init__(self, policy, tracker, account, *, opening=None, strict=False, hybrid=False, hif8=False,
                 worker_factory=None, package=None):
        self.policy = policy
        self.tracker = tracker
        self.account = account
        self.opening = opening
        self.worker_factory = worker_factory
        plan = ChinaiExamPlan.for_actor(opening, hybrid=hybrid, strict=strict or hif8 or package is not None)
        self.hybrid = plan.engine == 'hybrid'
        self.hif8 = hif8
        self.package = package
        self.package_mode = package is not None
        self.idol = package.idol if self.package_mode else IDOL
        self.exam_provider = None
        self.item_icons = []
        self.strict = plan.strict
        self.planned = {}
        self.battle = None
        self.change = None
        self.change_controls = ()
        self.guidance = None
        self.wappen_left = None
        self.interval_custom = True
        self.interval_end = False
        self.shelf = None
        self.store_review = None
        self.formation = {}
        self._initial_item = None
        self.segment = None
        self.trace = None
        self.details = {}
        self.persist = None

    def shelf_scope(self, page):
        return shelf_scope(self, page)

    @property
    def engine(self):
        if self.package_mode:
            return 'package'
        return ChinaiExamPlan.for_actor(self.opening, hybrid=self.hybrid).engine

    @contextmanager
    def bind(self, report, previous, persist):
        # _trace_run already verifies game identity and the active segment.
        self.run_trace = report.get('trace_run')
        previous = previous or {}
        saved = previous.get('chinai77') or {}
        # Only the selected menu consumes its private state. Package identity
        # is checked once by PackageMenu.bind when restoring that worker.
        if not self.package_mode and 'package' in saved:
            saved = {}
        continuing = (saved.get('revision') == 1 and report['trace_run'] == previous.get('trace_run')
                      and previous.get('idol') == self.idol
                      and (self.package_mode or previous.get('exam_policies') == report['exam_policies']))
        if self.package_mode:
            if report.get('idol') != self.idol:
                raise ValueError('策略包与当前偶像不一致。')
            if not self.run_trace or (report.get('start_mode') == 'resume'
                                      and (not continuing or 'package' not in saved)):
                raise ValueError('本机策略包缺少本局编成与菜单记录。')
        if (self.hif8 or 'hif8' in saved) and (not report.get('trace_run') or
                (not continuing and previous.get('trace_run') == report['trace_run'])):
            raise ValueError('HIF8 同局恢复身份或存档版本不符。')
        if continuing:
            if ('hif8' in saved) != self.hif8:
                raise ValueError('请使用原千奈培育菜单继续本局。')
            if ((saved.get('strict') and not self.strict)
                    or (saved.get('strict') or self.engine == 'v3') and saved.get('engine') != self.engine):
                raise ValueError('继续千奈验收时须使用原策略和原出牌方式。')
            self.tracker.restore_state(saved['state'])
            if self.hif8 or self.package_mode:
                known = saved['state']['account']
                for key, value in self.account.items():
                    if key == 'growth_panel':
                        if any(k in known.get(key, {}) and known[key][k] != v for k, v in value.items()):
                            raise ValueError('继续培育时成长面板设置与开局不符。')
                    elif key in known and known[key] != value:
                        raise ValueError('继续培育时偶像设置与开局不符。')
            self.segment = saved.get('segment')
            self.change = saved.get('change')
            self.interval_custom = saved.get('interval_custom', True)
        self.tracker.update(**self.account)
        self.details = report['chinai77'] = dict(revision=1, menus={}, battle={}, issues={}, engine=self.engine)
        if self.strict:
            self.details['strict'] = True
        if self.hif8 and continuing:
            self.details['hif8'] = deepcopy(saved['hif8'])
        if self.package_mode and continuing:
            self.details['package'] = deepcopy(saved['package'])
            for field in ('consult_discard', 'last_consult_discard', 'verified_outcomes'):
                if field in saved:
                    self.details[field] = deepcopy(saved[field])
        if self.segment:
            # Resume the same trace, including counts of fallback decisions.
            for field in ('briefing', 'exam_inputs', 'lineup', 'round_scores'):
                if field in saved:
                    self.details[field] = copy(saved[field])
            for field in ('menus', 'battle', 'issues'):
                self.details[field] = deepcopy(saved.get(field, {}))
            self.details['last_seq'] = saved.get('last_seq', 0)
        self.persist = persist
        try:
            if self.package_mode:
                from .hif_package_menu import PackageExams

                self.exam_provider = PackageExams(self.policy)
            if self.hif8 or self.package_mode:
                self.policy.bind(self)
            self.save()
            token = _active.set(self)
            try:
                yield self
            finally:
                _active.reset(token)
        finally:
            self.close_battle()
            if self.exam_provider is not None:
                self.exam_provider.close()
                self.exam_provider = None
            if self.hif8 or self.package_mode:
                self.policy.close()
            self.persist = None
            self.trace = None
            self._initial_item = None

    def save(self, *, flush=False):
        self.details.update(state=self.tracker.export_state(), segment=self.segment, change=self.change,
                            interval_custom=self.interval_custom)
        if self.trace is not None:
            self.details['last_seq'] = self.trace.seq
        if flush and self.persist:
            self.persist()

    def remember_initial_item(self, session, source):
        self._initial_item = (session, source)
        self.reconcile_initial_item()

    def reconcile_initial_item(self):
        """Resolve only the fresh inference captured by this segment, never a restored inventory."""
        if self._initial_item is None:
            return
        session, source = self._initial_item
        state = session.state
        before = self.tracker.idol.get('beforeProduceItemId')
        if (state.sources.get('produce.items') is not source or source.origin != 'infer' or source.seq != 0
                or not before or (state.produce or {}).get('items') != [before]):
            self._initial_item = None
            return
        potential = self.tracker.export_state()['account'].get('potential_rank')
        if potential is None:
            return
        expected = self.tracker.own_item(potential)
        if not expected:
            self.blocked('HIF 编成', '无法按才能开花等级确定初始 P 道具')
        if expected != before:
            state.produce = {**state.produce, 'items': [expected]}
        self._initial_item = None

    def verify_formation(self):
        verify = self.formation.get('verify')
        if not verify:
            self.blocked('编成核对', '缺少当次编成读数')
        verify()
        # The support screen or the confirmed roster may supply the rank for the first time.
        self.reconcile_initial_item()

    def verify_completion(self):
        """Keep the completeness of the model log separate from the observed game settlement."""
        results = self.tracker.export_state().get('exams') or {}
        phases = self.policy.data.get('stages') or {}
        discard = self.details.get('consult_discard') or self.details.get('last_consult_discard')
        complete = (self.details.get('verified_outcomes') is not False
                    and set(results) == {'qualify-1', 'qualify-2', 'qualify-3', 'r1', 'r2'}
                    and all(phases.get(stage) for stage in ('selection', 'main', 'interval'))
                    and (discard is None or isinstance(discard, dict) and discard.get('phase') == 'verified'))
        self.details['verified_outcomes'] = complete
        if not complete:
            self.issue('全程结算', '阶段菜单、考试或咨询回执不完整')
        self.save(flush=True)

    def begin_segment(self, segment, *, trace=None):
        self._initial_item = None
        self.planned.clear()
        self.guidance = self.wappen_left = None
        self.item_icons = []
        self.interval_end = False
        self.trace = trace
        if self.segment != segment:
            self.close_battle()
            self.details.pop('briefing', None)
            self.tracker.begin_trace()
            self.change = None
            self.segment = segment
            self.details.pop('last_seq', None)
            self.save()
        elif trace is not None:
            # Hiro normally counts both steps and frames. Maa keeps its images
            # outside the trace directory. A stop before record() may thus have
            # consumed events after the last saved step, even on the first day.
            state = self.details['state']
            trace.seq = max(trace.seq, self.details.get('last_seq', 0), state['last_event'], state['last_action'])

    def issue(self, area, error):
        problems = self.details['issues']
        reason = f'{area}: {str(error)[:160]}'
        if len(problems) >= 48 and reason not in problems:
            reason = 'other'
        problems[reason] = problems.get(reason, 0) + 1

    def blocked(self, area, reason):
        from .chinai77_strict import ChinaiAcceptanceError

        self.issue(area, reason)
        self.details['unresolved'] = dict(area=area, reason=str(reason)[:240])
        self.save(flush=True)
        raise ChinaiAcceptanceError(f'ChinAI {area}：{reason}')

    def observe(self, step):
        page = step.observation.page.name
        package_mode = getattr(self, 'package_mode', False)
        if (getattr(self, 'hif8', False) or package_mode) and step.execution is not None:
            self.policy.note_execution(step, self.segment)
        if page == 'SKILL_CARD_CHANGE_1' and step.execution is not None:
            decision = step.decision
            action = decision.action if decision and decision.plugin == PROFILE else None
            args = action.args if action else {}
            change = {}
            if action and action.kind.value in ('Reroll', 'ExcludeCard'):
                if args.get('preview'):
                    change = {k: args[k] for k in ('step', 'produce_id', 'preview')}
                if not step.execution.ok:
                    # Hiro treats a cancelled or unavailable reroll as spent on
                    # this offer only. Never change actual inventory on failure.
                    op = 'reroll' if action.kind.value == 'Reroll' else 'exclude'
                    change['unavailable'] = sorted({*(self.change or {}).get('unavailable', []), op})
            elif step.execution.ok and args.get('stage') == 1 and not args.get('cancel'):
                change = dict(args)
            self.change = change or None
        elif page != 'SKILL_CARD_CHANGE_1' and (page not in ('SKILL_CARD_CHANGE_2', 'TRANSITION')
                                                or step.execution is not None):
            self.change = None
        try:
            self.tracker.observe(step, interval=self.shelf == 'HIF_ROUND_INTERVAL')
        except (KeyError, ValueError, TypeError, AttributeError, IndexError) as error:
            # A failed projection must never retry a submitted game action.
            if package_mode:
                self.blocked('receipt', error)
            self.issue('receipt', error)
        self.save(flush=bool(step.events or step.execution is not None))

    def note_result(self, data):
        label = data['label']
        if label.startswith('lesson-'):
            return
        self.close_battle()
        if self.package_mode:
            self.exam_provider.close()
        self.details.pop('briefing', None)
        if label in ('r1', 'r2') and (self.engine == 'v3' or self.hif8 or self.package_mode):
            from .chinai77_bundle import final_scores

            # V3 returns action preferences only. Do not treat one as an estimated final score.
            try:
                row = final_scores(label, data.get('score'))
                self.details.setdefault('round_scores', {})[label] = row
                if row['raw_score'] is None:
                    if self.package_mode:
                        self.blocked(label, '本战排名点和原分不一致')
                    self.issue(label, 'inconsistent_round_points')
            except ValueError as error:
                if self.package_mode:
                    self.blocked(label, error)
                self.issue(label, error)
        drinks = None
        if label == 'r1':
            from agent.production.state import finals_context

            drinks = finals_context.CONTEXT.get('drinks')
        try:
            extra = {}
            if self.package_mode:
                extra = dict(failed=data.get('failed', False), star_gain=data.get('star_gain'))
            self.tracker.note_exam(label, score=data.get('score'), rank=data.get('rank'), drinks=drinks, **extra)
        except (TypeError, ValueError, KeyError) as error:
            if self.package_mode:
                self.blocked(label, error)
            self.issue(label, error)
        if data.get('algorithm') != PROFILE:
            if self.package_mode:
                self.blocked(label, '策略包考试出现意外的策略切换')
            self.issue(label, f"screen recovery: {data.get('algorithm')}")
        self.save(flush=True)

    def produce_decide(self, page, state, n_options, kw, *, context, invalid, mode=None, idol=None):
        """Hiro's synchronous adviser hook. No replay of a solver's simulated route."""
        from agent.route.chinai77_menu import PAGES, decide

        left, self.wappen_left = self.wappen_left, None
        icons, self.item_icons = self.item_icons, []
        if self.package_mode and 'consult_discard' in self.details:
            from .consult_discard import resume_check

            resume_check(self, page, state)
        if page not in PAGES or mode != 'hif' or idol not in (None, self.idol):
            if self.strict and page in PAGES:
                self.blocked(page, '模式或偶像与千奈验收不符')
            return None, None
        self.guidance = None
        self.interval_end = False
        counts = self.details['menus'].setdefault(page, dict(chinai=0, hiro=0))
        self.planned.pop(page, None)
        if (self.strict and self.store_review and self.store_review['page'] == self.shelf == page == state.page.name
                and state.pending_page is None and (state.produce or {}).get('idol_card_id') in (None, self.idol)
                and state.field_status.get('produce.deck') == 'pending'):
            # Only this sale prevents the model from reading a current deck.
            # Leave via the normal one-shot dispatch. No purchase or healing is inferred.
            from agent.production.contracts import Action, Decision, ActionKind

            self.interval_end = page == 'HIF_ROUND_INTERVAL'
            action = Action(ActionKind.INTERVAL_END if self.interval_end else ActionKind.SHOP_END)
            self.planned[page] = deepcopy(action)
            reason = f"交换派发 {self.store_review.get('job_id')} 后牌组待复核，结束本次商店访问"
            return Decision(action, reason, 'fallback', decider=page), None
        reasons = []
        calls_before = self.policy.data['calls'] if self.hif8 or self.package_mode else 0
        if self.package_mode:
            self.policy.begin_page()
        try:
            # Hiro keeps the idol in its profile. Some GameState snapshots only
            # carry the produce ID. Never change a different observed identity.
            if not (state.produce or {}).get('idol_card_id'):
                state = copy(state)
                state.produce = dict(state.produce or {}, idol_card_id=self.idol)
            if page == 'ACTION_SELECT' and left is not None:
                state = copy(state)
                state.produce = dict(state.produce, wappen_left=left)
                state.field_status = dict(state.field_status or {}, **{'produce.wappen_left': 'observed'})
            change = True if page == 'SKILL_CARD_CHANGE_1' else self.change if page == 'SKILL_CARD_CHANGE_2' else None
            customize = page != 'HIF_ROUND_INTERVAL' or self.interval_custom
            if (self.hif8 or self.package_mode) and page == 'ACTION_SELECT':
                self.policy.item_icons = icons
            decision = decide(page, state, n_options=n_options, kw={**kw, 'chinai_customize': customize,
                              'chinai_change_controls': getattr(self, 'change_controls', ()),
                              'chinai_change_previous': self.change,
                              'chinai_discard_pending': 'consult_discard' in self.details,
                              'chinai_change': change, 'chinai_shelf': self.shelf, 'chinai_strict': self.strict},
                              tracker=self.tracker, policy=self.policy, on_decline=reasons.append)
            if decision is not None:
                from agent.production.brain.plugin_gate import ALLOWED_KINDS

                allowed = ALLOWED_KINDS.get(page, ())
                if page == 'CONSULT' and decision.action.kind.value == 'DiscardDrink':
                    from .consult_discard import validate_proposal

                    validate_proposal(self, decision.action, state.page_fields)
                elif decision.action.kind not in allowed:
                    raise ValueError('unsupported action for this page')
                # Hiro's ordinary fallback validator rejects SELECT_PITEM Wait
                # to try a colour preference. Its page handler instead rereads
                # a plugin Wait. Never turn an unknown decoration into a pick.
                reread = self.strict and page == 'SELECT_PITEM' and decision.action.kind.value == 'Wait'
                why = decision.problems() or (None if reread else invalid(page, decision, n_options, kw))
                if why:
                    raise ValueError(str(why))
                decision.plugin = PROFILE
                if decision.action.kind.value == 'Wait':
                    self.issue(page, decision.reason)
                    return decision, None
                if decision.action.kind.value == 'CustomizeCard':
                    self.guidance = decision.action.args
                if decision.action.kind.value == 'IntervalEnd':
                    self.interval_end = True
                counts['chinai'] += 1
                if self.hif8 or self.package_mode:
                    kind = 'model' if self.policy.data['calls'] > calls_before else 'continuation'
                    proposals = self.policy.data.setdefault('proposals', dict(model=0, continuation=0))
                    proposals[kind] += 1
                if self.strict:
                    # Hiro actions carry mutable arguments. Keep the approved
                    # target separate from any edits made by page handlers.
                    self.planned[page] = deepcopy(decision.action)
                return decision, None
        except Exception as error:
            # Only proposal generation runs here. Do not catch execution errors.
            reasons.append(f'{type(error).__name__} {error}')
        finally:
            if self.hif8 or self.package_mode:
                self.policy.item_icons = []
        reason = next((s for s in reasons if s), 'incomplete menu')
        if self.strict:
            self.blocked(page, reason)
        counts['hiro'] += 1
        self.issue(page, reason)
        return None, f'ChinAI 77 → Hiro ({str(reason)[:160]})'

    def open_battle(self, session):
        from agent.live_decision.high_score.chinai77_battle import Chinai77Battle

        self.close_battle()
        key = f"{session.exam['produce']}/{session.exam['step']}"
        stats = self.details['battle'].setdefault(key, dict(gkms77=0, host=0, visible_only=0))
        if self.package_mode:
            if self.exam_provider is None:
                self.blocked(key, '规则 91 考试进程未初始化')
            stats.setdefault('gkms91', 0)
        if self.opening is not None:
            stats.setdefault('opening_v3' if self.engine == 'v3' else 'opening_v2', 0)
        progress = stats.setdefault('progress', {})
        if progress.get('finished') or progress.get('engine') != self.engine:
            progress.clear()
            progress.update(engine=self.engine, phase='opening' if self.opening is not None else 'search')

        def record(event):
            if 'rates' in event:
                stats['rates'] = event['rates']
            if event['source'] == 'blocked':
                stats['blocked'] = stats.get('blocked', 0) + 1
                stats['last'] = event
                self.blocked(key, event['reason'])
            stats[event['source']] += 1
            if event['source'] == 'opening_v3':
                phase = event['model_phase']
                stats[phase] = stats.get(phase, 0) + 1
            stats['visible_only'] += int(event['scope'] == 'visible_only')
            stats['last'] = event
            if event.get('opening') and event['source'] not in ('opening_v2', 'opening_v3'):
                self.issue(key, f"V2 → 77 ({event['opening']})")
            if event['source'] == 'host':
                self.issue(key, event['reason'])

        phase = session.exam['step']
        if session.exam['produce'] == 'produce-008':
            label = 'r1' if phase == 'AUDITION_MID1' else 'r2'
        else:
            label = {'AUDITION_MID1': 'qualify-1', 'AUDITION_MID2': 'qualify-2',
                     'AUDITION_FINAL': 'qualify-3'}.get(phase)
        inputs = self.details.get('exam_inputs', {}).get(label, {})
        screen = None
        if self.engine == 'v3' or self.package_mode:
            from .chinai77_briefing import observed_percent

            try:
                screen = observed_percent(inputs)
            except ValueError as error:
                stats['rates'] = 'hold'
                self.blocked(key, error)
            stats.update(rates='unchecked' if screen is None else 'pending', screen_percent=screen)
            if self.package_mode and screen is None:
                self.blocked(key, '规则 91 缺少本场独立的画面三色倍率')
            if self.engine == 'v3':
                stats['handoff'] = 'no_verified_unique_state_or_replay'
        extra = dict(exam_provider=self.exam_provider, support_cards=inputs.get('support_cards')) if self.package_mode else {}
        root = None if self.package_mode else self.policy.solver_root
        self.battle = Chinai77Battle(session, root, report=record, opening=self.opening,
                                    strict=self.strict, hybrid=self.hybrid, progress=progress,
                                    resources=inputs.get('resources'), screen_percent=screen,
                                    worker_factory=self.worker_factory,
                                    persist=lambda: self.save(flush=True), **extra)
        return self.battle

    def close_battle(self):
        if self.battle is not None:
            self.battle.close()
            self.battle = None
