"""NIA audition settings shared by the home and in-progress Produce entries."""

import json
from dataclasses import dataclass

_STAGES = ('mid1', 'mid2', 'final')


@dataclass(frozen=True)
class NiaAuditions:
    level: int
    manual: frozenset
    context: object

    def stage(self, frame, fields):
        stage = fields.get('stage')
        if stage in _STAGES or not self.manual:
            return stage
        from custom.action.produce import ProduceChooseMirrorAuto

        index = ProduceChooseMirrorAuto._read_mirror_index(self.context, frame.img)
        return _STAGES[index - 1] if index in (1, 2, 3) else None

    def lower(self, frame, fields, votes):
        """Apply the requested offset before skipping locked tiers. Keep screen indexes."""
        tiers = fields.get('tiers') or ()
        if type(votes) is not int or not tiers or any(type(t.get('vote_need')) is not int for t in tiers):
            return None
        offered = sorted((t for t in tiers if 0 <= t['vote_need'] <= votes),
                         key=lambda t: -t['vote_need'])
        if not offered or len({t['vote_need'] for t in offered}) != len(offered):
            return None
        for target in offered[min(self.level, len(offered) - 1):]:
            # The pinned reader supplies a screen index as well as the actual
            # stage number. Their orders can be opposite.
            index = target.get('index')
            if (type(index) is not int or not 0 <= index < len(tiers) or tiers[index] is not target
                    or type(target.get('number')) is not int or target['number'] <= 0):
                return None
            if not self._locked(frame, target):
                return target
        return None

    def _locked(self, frame, tier):
        if tier.get('locked') or not tier['vote_need']:
            return bool(tier.get('locked'))
        # Hiro's tier reader labels every row as unlocked. Reuse Maa's
        # existing lock template at the vote label on this same picture.
        for row in frame.texts:
            x, y = row.rect.center
            if not (250 <= x <= 470 and y >= 700):
                continue
            digits = ''.join(c for c in row.text if c.isdecimal())
            if digits and int(digits) == tier['vote_need']:
                from custom.action.produce import ProduceChooseMirrorAuto

                return ProduceChooseMirrorAuto._check_lock(self.context, frame.img, row.rect.xywh)
        return tier.get('locked') is not False

    def pause(self, runtime, stage):
        from agent.production.runtime import loop as runtime_loop

        if stage not in self.manual:
            return
        from custom.action.produce import ProduceChooseMirrorAuto

        blocked = runtime_loop.ResumeBlocked
        try:
            if runtime.raw_device.authorise() is False:
                raise ValueError('Maa 输入端已变化')
            job = ProduceChooseMirrorAuto.focus(self.context, _STAGES.index(stage) + 1)
            if runtime.raw_device.authorise() is False:
                raise ValueError('Maa 输入端已变化')
        except (OSError, ValueError, RuntimeError) as error:
            raise blocked(f'NIA 手动试镜接管未确认：{error}') from error
        if getattr(job, 'success', None) is not True:
            raise blocked('未确认 NIA 试镜手动接管已结束')


def selected_nia_auditions(context):
    node = context.get_node_data('ProduceMirrorFlag') or {}
    action = ((node.get('action') or {}).get('param') or {}) if isinstance(node.get('action'), dict) else {}
    params = node.get('custom_action_param', action.get('custom_action_param'))
    if isinstance(params, str):
        params = json.loads(params or 'null')
    level = (params or {}).get('level')
    if level is None:
        level = 0
    if isinstance(level, str) and level.isdecimal():
        level = int(level)
    if type(level) is not int or level not in (0, 1, 2):
        raise ValueError('NIA 试镜降档设置无效')
    attach = node.get('attach') or {}
    manual = frozenset(stage for i, stage in enumerate(_STAGES, 1) if attach.get(f'focus_{i}') is True)
    return NiaAuditions(level, manual, context) if level or manual else None
