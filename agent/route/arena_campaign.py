"""One opt-in HIF task. Each paid start stays in the ordinary Hiro opening transaction."""

from dataclasses import replace, dataclass

from agent.production.loop.errors import ResumeBlocked
from agent.production.brain.arena_cards import Cards
from agent.production.brain.arena_goals import sides, contest_plan
from agent.production.brain.arena_capacity import capacity, describe, read_slots
from agent.production.brain.arena_training import training_plan
from agent.production.brain.memory_targets import Memory, MemoryCatalog, compact

from .arena_support import item_events


def qualifier_plan(plan, book, master):
    fields = plan.config['fields']
    primary = plan.side == 'main'
    # The unassigned goals remain useful rewards even if they were not in the
    # balanced suggestion. An explicit pin to the other side is never borrowed.
    pool = [s for s in plan.slots if (not s.side or s.side == plan.side)
            and (not s.owner or s.owner == plan.config['idols'].get(plan.side))]
    stage = describe(pool)
    count = fields.get('minimum_cards', '0') or '0'
    if not plan.first and len(sides(fields)) == 2 and str(count).isascii() and str(count).isdigit():
        count = min(int(count), len(pool))
    has_items = primary and bool(compact(fields.get('support_items', '')))
    options = dict(mode='on', transition=fields.get('transition', ''), minimum_cards=count,
                   maximum_junk=fields.get('maximum_junk', '') if stage else '', retries=fields.get('retries', '0') or '0',
                   minimum_items=(fields.get('minimum_items', '2') or '2') if has_items else 0,
                   support_items=fields.get('support_items', '') if primary else '')
    result = training_plan(options, dict(mode='all', grade=plan.grade, stage=stage), book, master, allow_empty=True)
    recommendation = plan.config['recommend'][plan.side]['cards']
    result.preferred = {s.cid for s in read_slots(recommendation, master, book, plan.grade)}
    return result


def validate_training(plan, book, master):
    training = qualifier_plan(plan, book, master)
    if plan.first and plan.side == 'sub':
        # Validate main-side story requirements before starting a sub-first pair.
        main = qualifier_plan(replace(plan, side='main'), book, master)
    else:
        main = training
    if main.support:
        item_events(master, main.support)
        primary = plan.config['idols'].get('main')
        if primary:
            scheme = next(r['planType'] for r in master.rows('IdolCard') if r['id'] == primary)
            eligible = {s['id'] for s in master.rows('SupportCard') if s['planType'] in (scheme, 'ProducePlanType_Common')}
            if set(main.support.values()) - eligible:
                raise ValueError('选拔目标支援与主回忆的培育方案不符。')
    return training


def retained(report, expected):
    """A displayed best candidate does not establish the player's actual selection."""
    settled = report.get('memory_settlement') or {}
    index, results = settled.get('retained'), settled.get('results') or []
    if (report.get('status') != 'settled' or settled.get('phase') != 'complete'
            or type(index) is not int or not 0 <= index < len(results)
            or settled.get('settings') != expected.settings() or report.get('route_pending')
            or any(r.get('effective') is not True for r in settled.get('attempts', []))):
        raise ResumeBlocked('竞技场练卡：没有可复核的实际选留结果，不自动开启下一份。')
    stored = results[index]
    result = expected.evaluate(Memory(**stored['memory']))
    if result != stored or result['satisfied'] is None:
        raise ResumeBlocked('竞技场练卡：选留内容与目标回执不一致。')
    return result


def _valid_start(report, part):
    record = (report.get('starts') or {}).get(part) or {}
    return (record.get('sdk_success') is True and type(record.get('job_id')) is int and record['job_id'] > 0)


@dataclass
class Job:
    fields: dict
    primary: str
    side: str
    idol: str
    skin: str
    plan_type: str
    book: MemoryCatalog
    goals: object
    training: object
    step: dict
    master: object

    def next_step(self, report, log):
        state = report.get('arena_training') or {}
        if report.get('status') == 'preview':
            return None
        if (self.fields.get('switch_mode') == 'auto' and report.get('status') in ('settled', 'arena_retry')
                and state.get('switch', {}).get('phase') != 'restored'):
            raise ResumeBlocked('竞技场练卡：原 Switch 设置未确认恢复，不能开启下一场。')
        if report.get('status') == 'arena_retry':
            if (state.get('qualifier', {}).get('passed') is not False or state.get('returned_home') is not True
                    or not _valid_start(report, 'qualify') or 'main' in report['starts'] or report.get('route_pending')
                    or self.step['retry'] >= self.training.retries):
                raise ResumeBlocked('竞技场练卡：没有已核实的重打条件。')
            return dict(self.step, retry=self.step['retry'] + 1, from_run=report['run_id'])
        if report.get('status') != 'settled':
            return None
        if not self.goals.first:
            return None
        if (not _valid_start(report, 'qualify') or not _valid_start(report, 'main')
                or report['starts']['main'].get('confirmed_idol') != self.idol
                or state.get('qualifier', {}).get('passed') is not True or state.get('step') != self.step):
            raise ResumeBlocked('竞技场练卡：第一份的选拔和本战回执不完整。')
        result = retained(report, self.goals)
        if not result['satisfied']:
            raise ResumeBlocked('竞技场练卡：第一份未达到组合要求，不开启第二份。')
        log(dict(event='memory_settlement', message='第一份已核实，下一份待补：' + (result['remaining'] or '无缺卡')))
        return dict(self.step, retry=0, previous=result, from_run=report['run_id'])


def prepare_job(master, primary, fields, *, step=None, segment=None):
    order = sides(fields)
    if not order:
        return None
    if fields.get('switch_mode') == 'off':
        # Preserve both the old step and settlement.settings() on an in-place upgrade.
        fields = {key: value for key, value in fields.items() if key != 'switch_mode'}
    if segment and len(order) == 2:
        raise ValueError('主副连续练卡请使用 HIF 全流程，以便两份都从选拔开始。')
    if segment and fields.get('switch_mode') == 'auto':
        raise ValueError('自动切换技能卡需要 HIF 全流程，单独本战请关闭 Switch。')
    step = step or dict(retry=0, previous=None)
    if step.get('fields', fields) != fields or step.get('primary', primary) != primary:
        raise ResumeBlocked('练卡期间偶像或配置已变化，请按原配置续跑。')
    book = MemoryCatalog.load(master)
    previous = step.get('previous')
    plan = contest_plan(fields, master, book, primary, previous=previous)
    side = plan.side
    idol = plan.config['idols'][side]
    for card in plan.config['idols'].values():
        skin = card.replace('i_card-', 'i_card-skin-', 1)
        if not any(r['id'] == skin and r['idolCardId'] == card for r in master.rows('IdolCardSkin')):
            raise ValueError('未找到主副偶像对应的基础服装。')
    skin = idol.replace('i_card-', 'i_card-skin-', 1)
    profile, = (r for r in master.rows('IdolCard') if r['id'] == idol)
    training = validate_training(plan, book, master)
    if type(step['retry']) is not int or not 0 <= step['retry'] <= training.retries:
        raise ResumeBlocked('练卡重打记录与设置不一致。')
    return Job(fields, primary, side, idol, skin, profile['planType'], book, plan, training,
               dict(step, fields=fields, primary=primary), master)


class TrainingRun:
    def __init__(self, job, receipts, log, *, chain=None):
        self.job, self.plan, self.receipts, self.log = job, job.training, receipts, log
        self.state = receipts.report.setdefault('arena_training', dict(step=job.step))
        if self.state['step'] != job.step:
            raise ResumeBlocked('竞技场练卡：当前回忆与存档目标不一致。')
        self.cards = Cards(self.state)
        self.items = set(self.state.get('items', ()))
        self.events = item_events(job.master, self.plan.support)
        self.item_names = {item.item_id: name for name, item in job.book.items.items() if item.support}
        # An idol's personal item has its own slot. Support items only carry from the main memory.
        self.item_limit = capacity(job.goals.config['ranks']['main'])['items'] if job.side == 'main' else None
        self.item_sources = {i.support for i in job.book.items.values() if i.support} if self.item_limit else set()
        self.final_support = {job.book.items[t.text].support: t.text for t in job.goals.targets
                              if t.group == 'pitems' and job.book.items[t.text].support}
        self.bonus_support = set(self.final_support)
        self.bonus_support.update(r['originSupportCardId'] for r in job.master.rows('ProduceCard')
                                  if r['id'] in self.plan.preferred and r['originSupportCardId'])
        self.base_hp = next(r['produceStamina'] for r in job.master.rows('IdolCard') if r['id'] == job.idol)
        self.branches = {(r['id'], r['upgradeCount']): r['produceCardCustomizeIds'] for r in job.master.rows('ProduceCard')
                         if r['id'] in self.plan.goals}
        suggested = read_slots(job.goals.config['recommend'][job.side]['cards'], job.master, job.book, job.goals.grade)
        self.custom = [s for s in suggested if s.custom]
        if self.custom:
            from agent.production.brain.arena_capacity import branch_catalog

            self.prices = {key: [v['price'] for v in group] for key, group in branch_catalog(job.master).items()}
        self.stats = job.goals.stats_goal.preference()
        self.rejected = False
        self.admitted = False
        self.switches = None
        if job.fields.get('switch_mode') == 'auto':
            from .arena_switch import SwitchSession

            self.switches = SwitchSession(self, chain if chain is not None else {})
        face = '主' if job.side == 'main' else '副'
        self.message(f'{face}回忆 · 选拔重打 {job.step["retry"]}/{self.plan.retries} · 本份优先 '
                     f'{job.goals.config["recommend"][job.side]["cards"] or "按其他目标"}。')
        if any(self.stats):
            self.message(f'支援编成参考 Vo / Da / Vi / 最大体力 {self.stats}。')

    def message(self, text):
        self.log(dict(event='memory_settlement', message='竞技场练卡：' + text))

    def save(self, **kwargs):
        self.state.update(kwargs)
        self.receipts.persist()

    def observe(self, event):
        # RouteSession emits only changes actually applied to the canonical ledger.
        if event.kind == 'PITEM_ACQUIRE':
            item = event.args.get('item_id') or event.args.get('pitem_id')
            if (item in self.plan.support and item not in self.items
                    and event.confirmed is True and (event.confidence or 0) >= .9):
                self.items.add(item)
                self.save(items=sorted(self.items))
                self.message(f'本局已观察到「{self.item_names[item]}」，选拔结束还会核对持有和剧情。')
        elif event.kind == 'CARD_CUSTOMIZE' and event.origin == 'action' and event.confirmed is not False:
            # A completed guidance action is a route hint, never settlement proof.
            if any(s.cid == event.args.get('card_id') for s in self.custom):
                self.state.setdefault('guidance', []).append(dict(event.args))
                self.save()
        elif event.kind in ('CARD_ACQUIRE', 'CARD_UPGRADE', 'SHOP_BUY', 'CARD_CHANGE', 'CARD_DELETE',
                            'DECK_REVIEW', 'UNMODELED_CHANGE', 'CARD_AUTO_PROCESS'):
            self.cards.apply(event)
            self.save()

    def verify(self, held, *, deck, events_known, effective=None):
        known = self.cards.matches(deck)
        result = self.plan.evaluate(self.cards.rows if effective is None else effective, held,
                                    deck_known=known, events_known=events_known)
        self.save(qualifier=result)
        detail = '、'.join(result['unknown'] or result['reasons']) or '达标'
        parts = []
        if self.plan.minimum_items:
            names = '、'.join(self.item_names[key] for key in result['items'])
            parts.append(f'支援道具 {len(result["items"])}/{self.plan.minimum_items}（{names or "无"}）')
        if self.plan.minimum_cards or self.plan.maximum_junk is not None:
            if not known or result['uncertain']:
                parts.append('牌组待核实')
            else:
                parts.append(f'目标命中 {result["hits"]}/{self.plan.minimum_cards}')
                if self.plan.maximum_junk is not None:
                    names = '、'.join(self.plan.names[cid] for cid in result['junk_ids'])
                    parts.append(f'杂卡 {result["junk"]}/{self.plan.maximum_junk}（{names or "无"}）')
                if result['ordinary_risk']:
                    parts.append('含普通来源「' + '、'.join(self.plan.names[cid] for cid in result['ordinary_risk']) + '」')
        if parts:
            self.message('选拔' + '，'.join([*parts, detail]) + '。')
        if result['passed'] is None:
            raise ResumeBlocked('竞技场练卡：选拔证据不足，不开本战也不重打。')
        if not result['passed']:
            self.rejected = True
            raise ResumeBlocked('竞技场练卡：选拔未达标。' + detail)
        return result

    def before_main(self, rt):
        from .arena_qualifier import review_selected

        self.admitted = self.rejected = False
        report = self.receipts.report
        if report.get('route_pending') or not _valid_start(report, 'qualify') or 'main' in report['starts']:
            raise ResumeBlocked('竞技场练卡：当前选拔操作或开局回执未核实。')
        latest = self.state.get('last_exam_deck')
        effective = None
        if self.switches:
            held, effective = self.switches.prepare_final(rt, latest)
        elif self.plan.minimum_items:
            held = review_selected(rt, self)
        else:
            held = self.items
        self.verify(held, deck=latest, events_known=bool(self.plan.minimum_items), effective=effective)
        self.admitted = True

    def proceed_after_rejection(self, device, ocr):
        from agent.production.runtime import nav, opening
        from agent.live_decision.live_core.device import maa_route

        report = self.receipts.report
        if (not self.rejected or self.job.step['retry'] >= self.plan.retries or self.receipts.pending
                or not _valid_start(report, 'qualify') or 'main' in report['starts']):
            return False
        with maa_route(device, ocr) as rt:
            frame = rt.screen.shot()
            if not opening.on_finals_page(frame) or frame.has_dialog or not nav.home_button(frame):
                raise ResumeBlocked('竞技场练卡：未确认可从本战开始页安全返回首页。')
            nav.goto_home(rt)
            if not nav.at_home(rt.screen.shot()):
                raise ResumeBlocked('未核实回到首页，未重打。')
        self.save(returned_home=True)
        return True
