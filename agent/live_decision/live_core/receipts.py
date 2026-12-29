"""Evidence for one in-flight Maa action. A dispatched tap is not a game effect."""

from dataclasses import asdict

from ..high_score.contracts import ActionKind


def drink_consumed(before, after, slot):
    """Verify a confirmed Use on the original physical slot, with or without gap closing.

    A missing row is an observed empty slot. Unread slots are explicit (slot, None).
    For a shift, the replacement itself must be known. Unrelated covered
    neighbours must not contradict the actual left-to-right order.
    """
    previous, current = dict(before), dict(after)
    if len(previous) != len(before) or len(current) != len(after) or not previous.get(slot):
        return False
    del previous[slot]

    def consistent(rack):
        return rack.keys() == current.keys() and all(
            not value or not rack[i] or rack[i] == value for i, value in current.items())

    if slot not in current and consistent(previous):
        return True
    packed = dict(enumerate(previous[i] for i in sorted(previous)))
    return consistent(packed) and (slot not in current or bool(current[slot]) and current[slot] == packed[slot])


_MISSING_JOB = '缺少有效的 Maa 点击回执'


def checked_job(result, *, error=_MISSING_JOB):
    """Accept an already checked ID or an explicitly successful Maa job."""
    job = result if type(result) is int else (
        getattr(result, 'job_id', None) if getattr(result, 'succeeded', None) is True else None)
    if type(job) is not int or job <= 0:
        raise ValueError(error)
    return job


def finish_hif_click(controller, posted, record, phase):
    """Join the completed job to the exact tap that the HIF host just authorized."""
    completed = posted.wait()
    job = checked_job(getattr(completed, 'job_id', None) if getattr(completed, 'succeeded', None) is True else None,
                      error='HIF click lacks a successful Maa job')
    original = getattr(posted, 'job_id', None)
    if original is not None and checked_job(original) != job:
        raise ValueError('HIF click job changed while waiting')
    audit = getattr(type(controller), 'record_exam_click', None)
    if audit is not None:
        audit(controller, record, phase, job)
    record['job_id'] = job
    return job


def verify_hif_click(record, row, index, phase):
    """Bind a stored result to its own record and dispatch, never to coordinates alone."""
    dispatch = row['native_input_dispatches'][index]
    if not any(key in record or key in dispatch for key in ('job_id', 'exam_phase', 'record_id')):
        # The existing host also has completed, coordinate-audited records in
        # this revision. They still need the caller's original UI/owner checks.
        return
    job = checked_job(record.get('job_id'))
    if (record.get('record_id') != row['id'] or type(record.get('dispatch_index')) is not int
            or record['dispatch_index'] != index or dispatch.get('exam_phase') != phase
            or checked_job(dispatch.get('job_id')) != job
            or sum(item.get('job_id') == job for item in row['native_input_dispatches']) != 1):
        raise ValueError('HIF click does not match its original Maa job')


def tap_intent(*, phase, frame, point, purpose, run):
    x, y = point
    return dict(phase=phase, frame=frame, point=[int(x), int(y)], purpose=purpose, run=run, job=None)


def acknowledge_tap(tap, result, previous=(), *, error=_MISSING_JOB):
    """Job IDs are scoped to the task that sent the tap, including after a restart."""
    job = checked_job(result, error=error)
    if tap.get('job') is not None or any(
            old.get('run') == tap['run'] and old.get('job') == job for old in previous):
        raise ValueError('重复的 Maa 点击回执')
    return dict(tap, job=job)


# A held SELECT can need two further taps, then a cancellation. Keep the
# original confirmation job intact even if the process exits between taps.
SELECT_RECOVERY = ('card-retap-1', 'card-retap-2', 'card-deselect')


def selection_recovery_phase(phases):
    if 'card-confirm' in phases and 'dialog-confirm' not in phases:
        return next((phase for phase in SELECT_RECOVERY if phase not in phases), None)


_PHASES = {
    ActionKind.PLAY_CARD: {'card-open', 'card-confirm', 'dialog-confirm', *SELECT_RECOVERY},
    ActionKind.USE_DRINK: {'drink-open', 'drink-use', 'dialog-confirm'},
    ActionKind.END_TURN: {'primary', 'dialog-confirm'},
}


def require_bound_action(saved, action):
    """The original instance or bottle must belong to the saved physical slot."""
    if action.kind is ActionKind.PLAY_CARD:
        matches = any((instance, slot) == (action.card_instance_id, action.source_slot)
                      for instance, slot in saved['card_slots'])
    elif action.kind is ActionKind.USE_DRINK:
        matches = any((slot, drink) == (action.source_slot, action.drink_id) for slot, drink in saved['frame'][6])
    else:
        return
    if type(action.source_slot) is not int or not matches:
        raise ValueError('考试输入的目标实例与已保存的槽位不符。')


def _require_phase(kind, phase, phases):
    if phase not in _PHASES.get(kind, ()):
        raise ValueError('考试点击阶段与动作不符。')
    if ('dialog-confirm' in phases or 'card-deselect' in phases
            or phase in SELECT_RECOVERY and selection_recovery_phase(phases) != phase
            or phase in ('card-open', 'drink-open') and phases - {phase}
            or phase not in ('card-open', 'drink-open') and phase in phases):
        raise ValueError('该考试动作已派发，等待核销。')


def begin_exam_tap(pending, action, tap):
    """Keep harmless retryable opening taps separate from the irreversible confirmation."""
    if pending.get('sending') or pending.get('dispatch') or pending['action'] != asdict(action):
        raise ValueError('当前考试动作与上次未核销的输入不符。')
    _require_phase(action.kind, tap['phase'], {row['phase'] for row in pending['taps']})
    if tap['phase'] in SELECT_RECOVERY:
        verify_card_confirmation(pending, pending['confirmed'])
        if pending.get('choices') or pending.get('choice_progress'):
            raise ValueError('选牌效果已经开始，不能再点出牌。')
    pending.update(sending=tap['phase'], dispatch=tap)


def finish_exam_tap(pending, result):
    tap = acknowledge_tap(pending['dispatch'], result, pending['taps'])
    pending['taps'].append(tap)
    if pending['job'] is None:
        pending['job'] = tap['job']
    if tap['phase'] == 'card-confirm':
        pending['confirmed'] = tap['job']
    del pending['sending'], pending['dispatch']
    return tap['job']


def verify_card_confirmation(pending, job):
    """A later notification can acknowledge the same tap, never replace its identity."""
    job = checked_job(job)
    if (pending.get('sending') or pending['action']['kind'] != ActionKind.PLAY_CARD
            or pending['confirmed'] is not False and checked_job(pending['confirmed']) != job
            or not any(t['phase'] == 'card-confirm' and t['job'] == job for t in pending['taps'])):
        raise ValueError('出牌确认与派发回执不符。')
    return job


def _choice_job(steps):
    confirm = steps.get('confirm') or {}
    return confirm.get('owner'), checked_job(confirm.get('job'))


def _check_choice_steps(steps, slots):
    # Some lists use one tap to preview and select, others need both.
    # Neither may silently move to a different cell with equivalent artwork.
    touched = {int(key.split('-', 1)[1]) for key in steps if key.startswith(('select-', 'preview-', 'retap'))}
    if touched - {slot for slot, _ in slots}:
        raise ValueError('二次选牌确认与实际选择回执不符。')


def verify_choice_confirmation(menu, progress, receipt):
    """A completed confirmation may be journaled once without clicking its button again."""
    steps = progress['steps']
    _check_choice_steps(steps, receipt.slots)
    by_instance = {card.instance_id: card.card_id for card in menu.cards}
    # On first recording the dispatch frame must actually be the one
    # returned by the confirmation, never the earlier preview's frame.
    if (_choice_job(steps) != (receipt.owner, checked_job(receipt.job_id))
            or steps['confirm'].get('frame') != receipt.frame_id
            or progress['effect'] != menu.effect or receipt.effect != menu.effect
            or tuple((slot, guid) for slot, _, guid in progress['targets']) != receipt.slots
            or any(by_instance.get(guid) != card_id for _, card_id, guid in progress['targets'])):
        raise ValueError('二次选牌确认与实际选择回执不符。')


def verify_pending_dispatch(pending, *, choice_panel=False):
    """Rebuild from the saved receipt, not from a guessed tap on the current screen."""
    if pending.get('sending') or pending.get('dispatch') or not pending.get('taps'):
        raise ValueError('上次考试输入的 Maa 回执缺失，无法核销。')
    kind = ActionKind(pending['action']['kind'])
    first = pending['taps'][0]
    if (checked_job(pending.get('job')) != first.get('job') or not pending.get('run')
            or first.get('run') != pending['run']):
        raise ValueError('上次考试输入与初次派发回执不符。')
    issued = set()

    def check(owner, job):
        key = owner, checked_job(job)
        if not isinstance(owner, str) or not owner or key in issued:
            raise ValueError('考试回执来源缺失或作业号重复。')
        issued.add(key)
        return key

    phases = set()
    for tap in pending['taps']:
        check(tap.get('run'), tap.get('job'))
        _require_phase(kind, tap.get('phase'), phases)
        phases.add(tap['phase'])
    if pending['confirmed'] is not False:
        verify_card_confirmation(pending, pending['confirmed'])
    elif any(t['phase'] == 'card-confirm' for t in pending['taps']):
        raise ValueError('出牌确认与派发回执不符。')
    choices = pending.get('choices', ())
    progress = pending.get('choice_progress') or {}
    if (kind is ActionKind.USE_DRINK and 'drink-use' not in phases
            and (choice_panel or choices or progress or pending.get('move_cards'))):
        raise ValueError('只有开瓶回执，无法将选牌效果归给这瓶饮料。')
    # Step details are optional. Join them to the actual confirmation, not
    # to an array offset or the frame used later to summarize the selection.
    confirmed = {check(r.get('owner'), r.get('job_id')): r for r in choices}
    for steps in pending.get('choice_steps', ()):
        receipt = confirmed.pop(_choice_job(steps), None)
        if receipt is None:
            raise ValueError('二次选牌缺少已保存的回执。')
        _check_choice_steps(steps, receipt['slots'])
        for key, step in steps.items():
            if key != 'confirm':
                check(step.get('owner'), step.get('job'))
    for step in progress.get('steps', {}).values():
        check(step.get('owner'), step.get('job'))
    limit = pending.get('move_limit') or {}
    if limit and (not choices or checked_job(limit.get('move_job')) != choices[-1]['job_id']):
        raise ValueError('移动上限弹窗与选牌回执不符。')
    if 'job' in limit:
        check(limit.get('owner'), limit['job'])
