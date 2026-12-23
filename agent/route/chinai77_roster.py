"""Convert observed Hiro slots to the issued formation used by the local ChinAI models."""
from __future__ import annotations

import re
from collections import defaultdict

from .chinai77_state_master import IDOL, number, _ability_text


class MemorySkills:
    """Match the printed effect, never an ability inferred from the gift card."""

    def __init__(self, tracker):
        self.tracker = tracker
        skills = {(s['id'], s['level']): s for s in tracker.db.rows('ProduceSkill') if s['id'].startswith('p_memory_skill-')}
        self.by_text = defaultdict(dict)
        self.by_id = {}
        for ability in tracker.db.rows('MemoryAbility'):
            groups = ability['produceGroupIds']
            if groups and 'produce_group-003' not in groups:
                continue
            key = ability['skillId'], ability['level']
            if (skill := skills.get(key)) is None:
                continue
            text = _ability_text(''.join(d['text'] for d in skill['produceDescriptions']))
            ref = ability['id'], ability['level']
            self.by_id[ref] = text
            # Legacy aliases are interchangeable only for the very same skill AND level.
            if key not in self.by_text[text] or ref[0].startswith('memory_ability-'):
                self.by_text[text][key] = ref

    def _lookup(self, raw):
        row = raw if isinstance(raw, dict) else dict(text=raw)
        if row.get('truncated'):
            raise ValueError('回忆能力详情被截断')
        if row.get('id'):
            ref = row['id'], number(row.get('level', 1), 'ability.level', 1)
            text = self.by_id[ref]
            if row.get('text') and _ability_text(row['text']) != text:
                raise ValueError('回忆能力标识与效果冲突')
        else:
            text = _ability_text(row.get('text') or '')
        refs = self.by_text.get(text)
        if not text or not refs or len(refs) != 1:
            raise ValueError('回忆能力未唯一匹配规则表')
        (aid, level), = refs.values()
        return dict(id=aid, level=level)

    def read(self, item, detail):
        rows = item.get('abilities')
        if not isinstance(rows, list) or detail is None or item.get('suspect'):
            raise ValueError('缺少本局完整回忆能力')
        banner = _ability_text(detail[0]) if item.get('ability') and detail else ''
        if banner and not self.tracker.memory_enchants([self._lookup(banner)]):
            raise ValueError('回忆详情不是已知 HIF 能力')
        ordinary, hif, fragments = [], [], []
        trigger_seen = False
        if banner:
            hif.append(self._lookup(banner))
        for raw in rows:
            row = raw if isinstance(raw, dict) else dict(text=raw)
            text = _ability_text(row.get('text') or '')
            disabled = row.get('disabled') or row.get('active') is False
            if banner and text.startswith('試験ごとに') and not row.get('id'):
                # The inventory grid sometimes wraps one banner over both columns.
                # Only trust a full, independent detail for that same trigger and target.
                trigger = re.match(r'試験ごとに、以降\d+回まで、.+?使用', text)
                if (not trigger or not banner.startswith(trigger[0])
                        or text in self.by_text and text != banner):
                    raise ValueError('回忆列表与能力详情不一致')
                if disabled:
                    hif.clear()
                trigger_seen = True
                continue
            if disabled:
                continue
            if banner and not row.get('id') and text not in self.by_text:
                fragments.append(text)
                continue
            ability = self._lookup(row)
            if self.tracker.memory_enchants([ability]):
                if ability not in hif:
                    hif.append(ability)
            else:
                ordinary.append(ability)
        for text in fragments:
            # Only a badge or split tail can be subsumed by the confirmed banner.
            if (trigger_seen and re.match(r'^H\.I\.F\d+', text)
                    and (len(ordinary) == 3 or re.fullmatch(r'H\.I\.F\d+', text))):
                continue
            tail = text.rstrip('.')
            if not trigger_seen or len(tail) < 2 or not banner.endswith(tail):
                raise ValueError('存在未识别的回忆能力')
        # HIF11's special-slot fixtures include five ordinary effects.
        # Only a slot with at most three ordinary effects may also carry HIF.
        if len(hif) > 1 or len(ordinary) > (3 if hif else 5):
            raise ValueError('单槽回忆能力数超出范围')
        return hif + ordinary


def manual_plan(entries, seen, icons, key_for):
    """No write or replacement. Ambiguous copies need a more detailed observation."""
    chosen = []
    for slot in seen:
        if slot.get('empty'):
            continue
        candidates = [item for item in entries if (item.get('card') or {}).get('card_id')
                      and icons.card_key(item['card']['card_id']) == slot.get('card')]
        if len(candidates) != 1:
            raise ValueError('手动回忆图标未唯一匹配本账号库存')
        item, = candidates
        chosen.append(dict(**item['card'], key=key_for(item), cell=item.get('cell'), slice=item.get('slice')))
    return dict(memory=dict(chosen=chosen, cards=[p['card_id'] for p in chosen]))


def support_rank(*observations):
    """Hiro's picker reports bright marks, while its saved plan uses an enum."""
    ranks = set()
    for observed in observations:
        for key in ('breaks', 'limit_rank'):
            value = observed.get(key)
            if value is None:
                continue
            if key == 'limit_rank' and isinstance(value, str):
                match = re.fullmatch(r'SupportCardLevelLimitRank__([0-4])', value)
                if match:
                    value = int(match[1])
            ranks.add(number(value, '支援突破', 0, 4))
    if len(ranks) > 1:
        raise ValueError('支援突破与已确认的库存或租借记录冲突')
    return next(iter(ranks), None)


def issued(tracker, team, inventory, seen, written, icons):
    """Preserve physical order, gift phase and customizations. Keep unknown unlocks absent."""
    account = tracker.export_state()['account']
    idol = dict(id=IDOL, level_limit_rank=number(account.get('level_limit_rank'), '特训', 0, 6),
                potential_rank=number(account.get('potential_rank'), '才能开花', 0, 4))
    profile = dict(dearness_level=number(account.get('dearness_level'), '亲爱度', 1, 37),
                   growth_panel=account.get('growth_panel', {}))
    if len(team) != 6 or len({s['support_card_id'] for s in team}) != 6:
        raise ValueError('支援和借卡未核齐')
    supports = []
    for index, info in enumerate(team):
        sid = info['support_card_id']
        level = number(info.get('level'), '支援等级', 1, 60)
        tracker.support(sid, level)
        row = dict(id=sid, level=level, rental=index == 5)
        if (rank := support_rank(info)) is not None:
            row['limit_rank'] = rank
        supports.append(row)
    if not inventory or sorted(x['slot'] for x in seen) != list(range(4)):
        raise ValueError('缺少四格回忆核对')
    confirmed = {x['slot']: x['to'] for x in written if not x.get('dry_run') and x.get('to')}
    keyed = {icons.card_key(m['card']['card_id']): m for m in inventory}
    if None in keyed or len(keyed) != len(inventory):
        raise ValueError('回忆卡图对应多个实带分支')
    memories = []
    for slot in sorted(seen, key=lambda x: x['slot']):
        key = slot.get('card')
        if slot.get('empty') and not key:
            continue
        target = confirmed.get(slot['slot'])
        if (slot.get('plan_mismatch') or slot.get('empty') or key not in keyed
                or (target and target != key) or (not slot.get('known') and target != key)):
            raise ValueError('回忆最终槽位与编成不一致')
        item = keyed.pop(key)
        card = tracker.card(item['card'])
        if item.get('customized') is not False and not card['cz']:
            raise ValueError('回忆定制分支未知')
        phase = {'start': 1, 'mid': 2}.get(item.get('timing'))
        if phase is None or item.get('abilities') is None:
            raise ValueError('回忆发放时点或能力未知')
        gift = dict(id=card['id'], upgrade_count=card['up'],
                    customizes=[dict(id=k, customize_count=v) for k, v in card['cz']])
        memories.append(dict(produce_card=gift, produce_card_phase_type=phase, abilities=item['abilities']))
    if keyed:
        raise ValueError('实带回忆未全部确认')
    return dict(idol=idol, account=profile, supports=supports, memories=memories)
