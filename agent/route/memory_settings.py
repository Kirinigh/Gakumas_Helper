"""Bind final-memory settings to a single Maa cultivation, including ProduceLoop."""

from contextlib import contextmanager

from agent.production.brain.memory_targets import MemoryCatalog, compact, configured, parse_plan
from agent.production.runtime.memory_settlement import MemorySettlement

from .cultivation_dispatch import RouteReceipts


def options(context):
    return (context.get_node_data('ProduceMemorySettlementSettings') or {}).get('attach') or {}


def prepare(context, master, idol, *, hif):
    fields = options(context)
    if not configured(fields):
        return None
    book = MemoryCatalog.load(master)
    plan = parse_plan(fields, book, hif=hif)
    for target in plan.targets:
        if target.group == 'pitems' and book.items[target.text].idol not in ('', None, idol):
            raise ValueError(f'回忆结算：{target.text} 属于其他偶像卡，请更换 P 道具目标。')
    return plan, book, identity(master, idol)


def identity(master, idol):
    card, = (c for c in master.rows('IdolCard') if c['id'] == idol)
    character, = (c for c in master.rows('Character') if c['id'] == card['characterId'])
    return compact(card['name'] + character['lastName'] + character['firstName'])


def prepare_classic(context, idol=None):
    """Validate player input before ProduceLauncher clicks the original Start."""
    if not configured(options(context)):
        return None
    from agent.production.state.catalog import catalog

    from .campaign_entry import _selected_skin

    master = catalog()
    if not idol:
        _, idol = _selected_skin(context, master)
    return idol, prepare(context, master, idol, hif=False)


def bind(device, selection, log):
    receipts = device.route_receipts
    if selection:
        device.memory_settlement = MemorySettlement(receipts, *selection, log)
    elif (saved := receipts.report.get('memory_settlement')) and saved.get('phase') not in ('ready', 'complete'):
        raise ValueError('回忆结算：本局存在未完成的选留或用券记录，请按原设置续跑。')


@contextmanager
def direct_report(context, argv, authorize, endpoint, produce, idol, algorithm, mode, log):
    """Keep the usual run format for entries outside run_campaign.

    One task may hit ProduceGeneration several times. The recognition job
    identifies this occurrence, without task-global counters or extra ledgers.
    """
    from agent.live_decision.live_core.device import MaaDevice

    prepared = prepare_classic(context, idol)
    if not prepared:
        yield MaaDevice(context, authorize, log=log)
        return

    from .bootstrap import _product_paths
    from .ownership import write_hif_record, locked_hif_record
    from .campaign_entry import _trace_run, cultivation_run_id, _latest_cultivation

    idol, selection = prepared
    path, runtime, _ = _product_paths()
    task = argv.task_detail
    occurrence = getattr(getattr(argv, 'reco_detail', None), 'reco_id', None)
    if (task.entry != 'Produce' or type(occurrence) is not int or occurrence <= 0
            or type(task.task_id) is not int or task.task_id <= 0):
        raise ValueError('回忆结算：无法核对当前培育的识别回执。')
    game = endpoint['game']
    run = cultivation_run_id(endpoint, task.task_id, iteration=occurrence)
    report = dict(run_id=run, task_id=task.task_id, trace_run=run, produce=produce, idol=idol,
                  status='running', starts={}, exams=[], events=[], inputs=[], exam_policies={mode: algorithm})
    record_file = runtime / f'result-{run}.json'

    def report_event(data):
        if data['event'] == 'hiro_maa_input':
            report['inputs'].append(data)
        log(data)

    with locked_hif_record(path):
        device = MaaDevice(context, authorize, log=report_event)
        legacy = argv.node_name == 'ProduceGeneratedMemory'
        if legacy and (prior := _latest_cultivation(runtime, game)) and prior[1]:
            # A re-entry after an unfinished selection is not a fresh budget.
            pending = prior[1].get('memory_settlement') or {}
            if pending and pending['phase'] not in ('ready', 'complete'):
                report['trace_run'] = _trace_run(runtime, game, report, mode, True, prior=prior)
                if 'memory_settlement' not in report:
                    raise ValueError('回忆结算：本局仍有其他未核实的回忆记录。')
        device.route_receipts = RouteReceipts(device, report, lambda: write_hif_record(record_file, report))
        bind(device, selection, log)
        write_hif_record(record_file, report, create=True)
        try:
            yield device
            if device.memory_settlement.phase != 'complete':
                raise ValueError('回忆结算：未核对最终回忆，不继续下一局。')
            report['status'] = 'memory_checked' if legacy else 'settled'
        except Exception as exc:
            report.update(status='stopped', reason=str(exc))
            raise
        finally:
            write_hif_record(record_file, report)


def after_generation(context, argv, log):
    """Handle only the interval between the old Generate click and its rewards."""
    from agent.production.runtime import nav
    from agent.live_decision.live_core.device import maa_route

    from .bootstrap import _endpoint, _PinnedContext, _product_paths, _instance_endpoint
    from .hif_campaign import _read_ocr

    task = argv.task_detail
    if (task.entry != 'Produce' or not task.status.running or argv.node_name != 'ProduceGeneratedMemory'
            or argv.custom_action_name != 'ProduceSettleMemory' or not configured(options(context))):
        raise ValueError('回忆结算：请从「开始培育」进入生成后的结算。')
    context = _PinnedContext(context)
    node = context.get_node_data('ProduceCultivationScenarioSettings') or {}
    produce = (node.get('attach') or {}).get('produce')
    if produce not in ('produce-001', 'produce-002', 'produce-003', 'produce-004', 'produce-005'):
        raise ValueError('回忆结算：当前剧本不属于初或 NIA 的连续培育。')
    mode = 'nia' if produce in ('produce-004', 'produce-005') else 'hajime'
    maa = _product_paths()[2]

    def current_endpoint():
        return _instance_endpoint(_endpoint(context, expected_maa=maa, require_calibrated_size=False))

    endpoint = current_endpoint()

    def authorize():
        current = context.get_task_job()
        if (current.job_id != task.task_id or not current.status.running or context.tasker.stopping
                or current_endpoint() != endpoint):
            raise ValueError('回忆结算：当前培育任务或输入端已变化。')

    with direct_report(context, argv, authorize, endpoint, produce, None, 'recommended', mode, log) as device:
        with maa_route(device, lambda img: _read_ocr(context, img)) as rt:
            target = device.memory_settlement

            def step(frame):
                if target.handle(rt, frame, at_home=nav.at_home(frame)):
                    return None
                if target.phase == 'complete':
                    return True

            return target.drive(rt, step, 180., '检查本局生成的回忆')
