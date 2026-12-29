"""HIF briefing and schedule. Only reuse frames already classified by Hiro."""
from __future__ import annotations

from agent.production.vision import ocr
from agent.production.contracts import Source

from .chinai77_policy import IDOL

_ATTRS = ('Vo', 'Da', 'Vi')
_STAGES = {'qualify-1': 'sel1', 'qualify-2': 'sel2', 'qualify-3': 'sel3', 'r1': 'main1', 'r2': 'main2'}


def read_briefing(image, fields):
    from agent.production.vision.pages import BRIEF_ROWS

    # The animated right-hand percentages change even while the raw values
    # on the left are already final. Read the latter as a single column.
    values = dict(fields.get('params') or {}, star=fields.get('star'))
    rows = ocr.screen_texts(image, (111, 820, 118, 320), scale=2.0)
    for name, cy in {'star': 852, **BRIEF_ROWS}.items():
        numbers = {int(row.text) for row in rows
                   if row.text.isdecimal() and len(row.text) <= 4 and abs(row.rect.center.y - cy) <= 30}
        if len(numbers) == 1:
            values[name] = numbers.pop()
    if not all(type(values.get(k)) is int and values[k] > 0 for k in _ATTRS):
        return None
    data = dict(parameters=[values[k] for k in _ATTRS], star=values['star'], exam_no=fields.get('exam_no'))
    if fields.get('complete') and fields.get('multiplier_pct'):
        data['settled'] = {k: v * 10 for k, v in fields['multiplier_pct'].items()
                           if k in _ATTRS and type(v) is int and v > 0}
    return data


def observe_briefing(classify, advisor):
    """Quick transitions can skip recording a standalone HIF_EXAM_BRIEFING step."""
    def classify_frame(image):
        hit = classify(image)
        fields = hit.fields or {}
        if hit.name == 'commu':
            try:
                texts = ocr.screen_texts(image, (0, 0, 720, 260))
                if advisor.tracker.observe_support(fields, titles=[row.text for row in texts]):
                    advisor.save(flush=True)
            except (RuntimeError, ValueError, KeyError, TypeError) as exc:
                advisor.issue('support_event', exc)
        bonus = hit.name == 'TRANSITION' and fields.get('kind') == 'exam_bonus'
        if hit.name == 'HIF_EXAM_BRIEFING' or bonus:
            try:
                data = read_briefing(image, fields)
            except (RuntimeError, ValueError, TypeError) as exc:
                advisor.issue('briefing', exc)
                return hit
            if data and data != advisor.details.get('briefing'):
                previous = advisor.details.get('briefing') or {}
                if previous.get('parameters') == data['parameters'] and previous.get('star') == data['star']:
                    data['exam_no'] = data['exam_no'] or previous.get('exam_no')
                    if previous.get('settled') and not data.get('settled'):
                        data['settled'] = previous['settled']
                advisor.details['briefing'] = data
                advisor.save(flush=True)
        return hit

    return classify_frame


def observed_percent(inputs):
    """Use a complete, independently read triplet. Never project it from exam.permil."""
    panel = inputs.get('panel') or {}
    settled = (inputs.get('briefing') or {}).get('settled') or {}

    def valid(n):
        return type(n) is int and n > 0 and n % 10 == 0

    if any(source.get(k) is not None and not valid(source[k]) for source in (panel, settled) for k in _ATTRS):
        raise ValueError('V3 画面倍率格式错误')
    if any(valid(panel.get(k)) and valid(settled.get(k)) and panel[k] != settled[k] for k in _ATTRS):
        raise ValueError('V3 画面倍率冲突')
    for source in (panel, settled):
        if all(valid(source.get(k)) for k in _ATTRS):
            values = [source[k] // 10 for k in _ATTRS]
            calculated = inputs.get('calculated')
            if calculated is not None and [value // 10 for value in calculated] != values:
                raise ValueError('V3 本场开考属性与画面倍率冲突')
            return values
    return None


def opening_inputs(host, advisor):
    """Populate only this exam. A visible panel value always wins over a calculation."""
    from agent.live_decision.high_score.chinai77_battle import _Worker

    label = host.label
    brief = advisor.details.get('briefing') or {}
    if brief.get('exam_no') and label != f"qualify-{brief['exam_no']}":
        brief = {}
    read = (getattr(host, 'opening_panel', None) or {}).get('permil') or {}
    computed = None
    if brief:
        host.entry.parameters = tuple(brief['parameters'])
        state = host.session.state
        stats = dict(params=dict(zip(_ATTRS, brief['parameters'], strict=True)))
        if type(brief['star']) is int and brief['star'] >= 0:
            stats['star'] = brief['star']
        state.produce = {**(state.produce or {}), **stats}
        for name in stats:
            state.sources['produce.' + name] = Source('screen', state.seq)
        effect = advisor.tracker.audition_effect
        provider = getattr(advisor, 'exam_provider', None)
        if ('star' in stats and effect is not None
                and (provider is not None or getattr(advisor, 'engine', None) == 'v3' or not all(read.get(k) for k in _ATTRS))):
            try:
                worker = provider
                if worker is None:
                    worker = (getattr(advisor, 'worker_factory', None) or _Worker)(advisor.policy.solver_root, None)
                try:
                    idol = provider.idol if provider is not None else IDOL
                    computed = worker.exam_bonuses(dict(idol=idol, stage=_STAGES[label], parameters=brief['parameters'],
                                                        star=stats['star'], effect=effect))
                finally:
                    if provider is None:
                        worker.close()
            except (OSError, ValueError, KeyError) as exc:
                advisor.issue('briefing', exc)
    known = dict(zip(_ATTRS, computed, strict=True)) if computed else {}
    # Both observed sources outrank a projection. Do not let an unread
    # schedule cell overwrite a settled percentage from the briefing.
    known = {**known, **brief.get('settled', {}),
             **{k: v for k, v in read.items() if type(v) is int and v > 0}}
    if all(type(known.get(k)) is int and known[k] > 0 for k in _ATTRS):
        host.opening_bonus = tuple(known[k] for k in _ATTRS)
    inputs = advisor.details.setdefault('exam_inputs', {})[label] = dict(
        briefing=brief, calculated=computed, panel=read,
        turn_types=(getattr(host, 'opening_panel', None) or {}).get('turn_types'))
    try:
        inputs['resources'] = advisor.tracker.exam_resources(label, host.session.state.produce or {})
    except (ValueError, TypeError, KeyError) as exc:
        inputs['resource_issue'] = str(exc)[:120]
        advisor.issue('exam_resources', exc)
    if getattr(advisor, 'package_mode', False):
        # The same six observed support cards apply in all five exams. They
        # are independent of the optional inventory used to price round two.
        supports, _ = advisor.tracker._supports(host.session.state.produce or {}, False)
        inputs['support_cards'] = [dict(support_card_id=row['id'], permil=row['permil']) for row in supports]
    advisor.save(flush=True)
