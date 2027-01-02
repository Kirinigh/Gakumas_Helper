"""Contest contribution of a retained HIF memory. Vo, Da, Vi and maximum stamina."""

from dataclasses import dataclass

AXES = ('vo', 'da', 'vi', 'hp')
CAP = 3360
# Produce 008 has a 3000 growth limit. The highest H.I.F. growth panel
# adds 200. Never assume a particular account has unlocked or enabled it.
FACE_CAP = 3200
LIMITS = (FACE_CAP, FACE_CAP, FACE_CAP, 999)
ZERO = (0, 0, 0, 0)


def combine(main, sub):
    """Score multipliers saturate per axis. Never clip a component before combining."""
    raw = tuple(x + y // 5 for x, y in zip(main, sub, strict=True))
    return (*[min(CAP, n) for n in raw[:3]], raw[3])


def verified(values):
    return (isinstance(values, (tuple, list)) and len(values) == 4
            and all(type(n) is int and 0 < n <= top for n, top in zip(values, LIMITS)))


def _limits(fields, prefix):
    out = []
    for axis in AXES:
        top = 999 if axis == 'hp' else FACE_CAP if prefix else CAP
        v = fields.get(prefix + axis, '')
        if v == '':
            v = '0'
        if type(v) not in (str, int) or not str(v).isascii() or not str(v).isdigit() or len(str(v)) > 4 or int(v) > top:
            role = {'main_': '主回忆', 'sub_': '副回忆', '': '合计'}[prefix]
            raise ValueError(f'竞技场{role} {axis.upper()} 下限应为 0 到 {top}，留空表示不限制。')
        out.append(int(v))
    return tuple(out)


@dataclass(frozen=True)
class Requirements:
    side: str
    own: tuple
    total: tuple
    previous: tuple | None
    partner: tuple = ZERO

    @classmethod
    def read(cls, fields, side, paired, previous=None):
        total = _limits(fields, '') if paired else ZERO
        if previous is not None and not verified(previous):
            raise ValueError('前一份回忆的属性或最大体力未核实。')
        other = _limits(fields, 'main_' if side == 'sub' else 'sub_') if paired else ZERO
        return cls(side, _limits(fields, side + '_'), total, tuple(previous) if previous is not None else None, other)

    @property
    def active(self):
        return any(self.own) or any(self.total)

    def minimum(self):
        """Before the first result, reject only deficits even a maxed second side cannot fill."""
        needed = (max(a, t - p // 5 if self.side == 'main' else (t - p) * 5)
                  for a, t, p in zip(self.own, self.total, self.previous or LIMITS, strict=True))
        return tuple(needed)

    def preference(self):
        if self.previous is not None:
            return self.minimum()
        # Balance raw stats, taking a larger explicit partner requirement into account.
        def preferred(need, total, other):
            main = (total * 5 + 5) // 6
            if self.side == 'main':
                return max(need, min(main, total - other // 5))
            return max(need, (total - max(main, other)) * 5)

        return tuple(preferred(*args) for args in zip(self.minimum(), self.total, self.partner, strict=True))

    def readout(self, values):
        known = verified(values)
        need = self.minimum()
        result = dict(side=self.side, minimum=list(need), total_minimum=list(self.total), combined=None,
                      met=None if not known else all(n >= target for n, target in zip(values, need, strict=True)))
        if known and self.previous is not None:
            pair = (values, self.previous) if self.side == 'main' else (self.previous, values)
            result['combined'] = list(combine(*pair))
        return result
