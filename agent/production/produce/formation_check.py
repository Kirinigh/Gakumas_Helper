"""Compare observed opening presets to the current Maa plan without issuing actions.

Evidence and thresholds from matto49/hiro-gakumas-hero df0d2ae9
produce/formation_check.py (AGPL-3.0-or-later).
"""

import re

from agent.production.loop.errors import ResumeBlocked


class FormationMismatch(ResumeBlocked):
    """The caller must leave the opening pending before AP is consumed."""


CONFIDENT_MARGIN = 5.0


def check_support_step2(read, plan):
    support = (plan or {}).get('support') or {}
    own = support.get('own') or []
    if not own:
        return [], ['方案里没有支援卡，跳过核对']
    if (read or {}).get('view') != 'step2':
        return [], ['没认出第 2 步支援卡页面，跳过核对']
    errors, warnings = [], []
    if support.get('set') and read.get('number') and read['number'] != support['set']:
        errors.append(f"编成号 {read['number']} 不是方案的 {support['set']}")

    slots = read.get('slots') or []
    expected = {c['support_card_id']: c.get('name') or c['support_card_id'] for c in own}
    visible = [slot for slot in slots if slot.get('support_card_id')]
    unknown = len(slots) - len(visible)
    extra = [s.get('name') or s['support_card_id'] for s in visible if s['support_card_id'] not in expected]
    if extra:
        errors.append(f"编成里有方案外的卡：{'、'.join(extra)}")
    present = {s['support_card_id'] for s in visible}
    missing = '、'.join(name for key, name in expected.items() if key not in present)
    if missing:
        if unknown:
            warnings.append(f'{unknown} 格认不出，方案里的 {missing} 没看到（可能就在认不出的格子里）')
        else:
            errors.append(f'编成里缺方案的卡：{missing}')
    main = plan.get('main_attr')
    if main and not unknown and not errors:
        counts = [sum(c.get('attr') == main for c in group) for group in (own, slots)]
        if counts[0] != counts[1]:
            errors.append(f'主属性 {main} 有 {counts[1]} 张，方案是 {counts[0]} 张')
    return errors, warnings


def memory_set_number(texts):
    for item in texts:
        text, rect = (item, None) if isinstance(item, str) else item[:2]
        if rect is not None and rect[0] >= 300:
            continue
        match = re.fullmatch(r'(\d{1,2})\s*/\s*20', text.replace(' ', ''))
        if match:
            return int(match[1])
    return None


def check_memory_step3(number, plan):
    memory = (plan or {}).get('memory') or {}
    if not (memory.get('set') and memory.get('cards')):
        return [], ['方案里没有回忆编成号，跳过核对']
    if number is None:
        return [], ['第 3 步编成号没读出来，跳过核对']
    if number == memory['set']:
        return [], []
    return [f"メモリー编成号 {number} 不是方案的 {memory['set']}"], []


def check_memory_cards(reads, plan, names=None):
    from agent.production.vision.memory_icons import card_key

    memory = (plan or {}).get('memory') or {}
    wanted = {card_key(card) for card in memory.get('cards') or ()} - {None}
    if not wanted:
        return [], ['方案里没有回忆卡，跳过卡面核对']
    labels = dict(names or {})
    for pick in memory.get('chosen') or ():
        if key := card_key(pick.get('card_id') or ''):
            labels.setdefault(key, pick.get('name'))

    def label(key):
        return labels.get(key) or key

    errors, warnings = [], []
    for item in reads:
        slot = item.get('slot', 0) + 1
        card, score = item.get('card'), item.get('score')
        if not item.get('known'):
            detail = f'最像 {label(card)}，分 {score}' if card else '没有卡面素材'
            warnings.append(f'第 {slot} 格回忆的卡认不出（{detail}）')
        elif card not in wanted:
            reason = f'第 {slot} 格回忆像 {label(card)}（分 {score}），不是方案里的卡'
            scores = {card_key(k): v for k, v in (item.get('expect_scores') or {}).items()}
            closest = min(scores, key=scores.get, default=None)
            if closest:
                reason += f'（方案里最像的 {label(closest)} 分 {scores[closest]}）'
                if scores[closest] - score < CONFIDENT_MARGIN:
                    warnings.append(reason + '，差距不大，不拦')
                    continue
            errors.append(reason)
    if reads and not any(item.get('known') for item in reads):
        errors.append('四格回忆都认不出，不能确认是方案的回忆')
    return errors, warnings
