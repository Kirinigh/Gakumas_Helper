"""GKH 画面考试的单帧读数和记忆更新。

字段和剩余回合判据对照 matto49/hiro-gakumas-hero df0d2ae9
defaults/exam_state.py (AGPL-3.0-or-later)。
"""

import time

OVERLAY_LAYOUTS = ('overlay',)


def read_screen(img) -> dict:
    """读取失败也作为本帧证据交回，不沿用其他画面。"""
    try:
        from agent.production.vision.hif import read_hif_exam
    except ImportError as error:
        return {'error': f'识别层不可用：{error!r}'}
    try:
        return read_hif_exam(img)
    except Exception as error:
        return {'error': repr(error)}


def screen_fields(raw: dict, session=None, img=None) -> dict:
    if session is None:
        from agent.production.contracts import GameState
        from agent.production.loop.reduce import reduce
        from agent.production.vision.observe import observation

        obs = observation(0, time.time(), 'HIF_EXAM', raw, area='produce')
        return dict(reduce(GameState(), obs).exam or {})

    # 长会话可以保留上帧数据。只有本次由画面更新的属性才是考试决策的输入。
    current = session.observe(scene='HIF_EXAM', fields=raw, img=img, area='produce')
    state = session.state
    fresh = {}
    for key, value in (state.exam or {}).items():
        origin = state.sources.get(f'exam.{key}')
        if origin and origin.origin == 'screen' and origin.seq == current.seq:
            fresh[key] = value
    return fresh


def gate_remaining(memory, candidates, conflicts=None):
    """识别和定位各有读数时优先连续读数。无法采信时区分跳变和整帧缺读。"""
    from agent.production.brain.state import REMAINING_MAX, plausible_remaining

    values = dict.fromkeys(v for v in candidates if v is not None)
    overflow = [v for v in values if v > REMAINING_MAX]
    if conflicts is not None and overflow:
        conflicts.append(f'剩余回合读数 {overflow} 超过任何模式的回合数上限 {REMAINING_MAX}，按未识别处理')
    valid = [v for v in values if v <= REMAINING_MAX]
    if not valid:
        memory.unread_remaining += 1
        return None

    previous = memory.last_remaining
    accepted = []
    notes = []
    for value in valid:
        read, pending, note = plausible_remaining(previous, value, memory.pending_remaining,
                                                   resync=memory.resync_turn, unread=memory.unread_remaining)
        if read is not None:
            accepted.append((read, pending, note))
        elif note:
            notes.append(note)
    if accepted:
        result, memory.pending_remaining, note = min(accepted, key=lambda item: item[2] is not None)
        memory.unread_remaining = 0
        if note:
            notes.append(note)
    else:
        result = previous
        memory.pending_remaining = valid[0]
    if notes and conflicts is not None:
        verb = '采用' if accepted else '沿用'
        conflicts.append('；'.join([*notes, f'本拍{verb} {result}']))
    return result


def hand_mismatch(a, b):
    return [f'{slot}:{left.name}≠{right.name}' for slot, (left, right) in enumerate(zip(a, b))
            if left.card_id and right.card_id and left.card_id != right.card_id]


def _merge_frame(data, frame, has_hand, conflicts):
    from agent.production.brain.cards import card_view, drink_view

    located = [card_view(index, card.card if card else None, available=bool(card and card.available))
               for index, card in enumerate(frame.cards)]
    matched = has_hand and len(data['hand']) == len(located)
    if not matched and getattr(frame, 'hand', None) is not None:
        data['hand'] = frame.hand_views()
        matched = True
    if not matched:
        if conflicts is not None:
            conflicts.append(f"考试手牌：识别 {[c.name for c in data['hand']]} ≠ 执行器 {[c.name for c in located]}，采用执行器（点击按它的槽位）")
        data['hand'] = located
    elif conflicts is not None and (diff := hand_mismatch(data['hand'], located)):
        conflicts.append(f'考试手牌：识别与执行器不一致 {diff}，采用识别（执行器只用于点击位置）')

    # 此处是识别用紧凑列表。ScreenReader 按瓶子的真实槽位重建最终决策列表。
    if not matched or len(data['drinks']) != len(frame.drinks):
        data['drinks'] = [drink_view(i, bottle) for i, (bottle, _) in enumerate(frame.drinks)]
    for field in ('hp', 'genki'):
        if data[field] is None:
            data[field] = getattr(frame, field)


def screen_state(memory, profile, exam_fields, frame=None, *, target_score=None, conflicts=None):
    from agent.production.brain.state import BattleState, exam_kwargs

    data = exam_kwargs(exam_fields)
    if frame is not None:
        _merge_frame(data, frame, exam_fields.get('hand') is not None, conflicts)
    turns = gate_remaining(memory, (data['remaining_turns'], getattr(frame, 'remaining', None)), conflicts)
    memory.observe_turn(turns)
    data['remaining_turns'] = turns
    return BattleState.build(memory, profile, source='screen', target_score=target_score, **data)


class ScreenExamStateSource:
    """单场考试的画面适配器。动作后由下一帧提供事实。"""

    def __init__(self):
        self.last_raw = None
        self.begin({})

    def begin(self, context):
        context = context or {}
        self.session = context.get('session')
        self.profile = context.get('profile')
        self.target_score = context.get('target_score')

    def read(self, frame, memory):
        self.last_raw = getattr(frame, 'raw', None) or read_screen(frame.img)
        if self.last_raw.get('hand_layout') in OVERLAY_LAYOUTS:
            return None, 'hand_overlay'
        fields = screen_fields(self.last_raw, self.session, img=getattr(frame, 'img', None))
        conflicts = None if self.session is None else self.session.state.conflicts
        return screen_state(memory, self.profile, fields, frame, target_score=self.target_score, conflicts=conflicts), self.confidence()

    def confidence(self):
        return 'screen'

    def executed(self, action, result):
        """宿主负责核对回执，画面状态不预推。"""

    def previews(self, state):
        return None

    def end(self, result):
        self.last_raw = None
