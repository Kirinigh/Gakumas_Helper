"""Use the current set and memory profiles to choose a formation.

Selection order from matto49/hiro-gakumas-hero df0d2ae9
(brain/deciders.py, AGPL-3.0-or-later).
"""

from agent.production.contracts import Action, Decision, Candidate, ActionKind


def _read_sets(state, key, supplied):
    # Maa passes the configured roster. An observed empty list remains empty.
    if supplied is not None:
        return supplied
    return state.page_fields.get(key) or []


class LineupChoices:
    def formation(self, state, *, support_sets=None, memory_sets=None):
        from .formation import memory_profile, support_profile
        from ..state.context import catalog

        supports = _read_sets(state, 'support_sets', support_sets)
        memories = _read_sets(state, 'memory_sets', memory_sets)
        plan = catalog().one('IdolCard', self.profile.idol_id)['planType'] if self.profile else 'ProducePlanType_Plan2'
        support_ranks = [(row['index'], support_profile(row.get('cards') or [], plan)) for row in supports]
        memory_ranks = [(row, memory_profile(row.get('memories') or [])) for row in memories]
        args = dict(support_set=None, memory_set=None, main_attr=None)
        candidates, reasons, warnings = [], [], []
        for index, profile in support_ranks:
            action = Action(ActionKind.SELECT_FORMATION, dict(support_set=index))
            candidates.append(Candidate(action, note=f"支援 #{index} {profile['counts']}，SP 发生率 {profile['sp_rate']} 张，结束奖励 {profile['sp_end']} 张"))
        for row, profile in memory_ranks:
            action = Action(ActionKind.SELECT_FORMATION, dict(memory_set=row['index']))
            candidates.append(Candidate(action, note=f"记忆 #{row['index']} {profile['score']} 分，{'、'.join(profile['hits']) or '无推荐卡'}"))
        if support_ranks:
            index, best = max(support_ranks, key=lambda entry: entry[1]['key'])
            self.main_attr = best['main_attr']
            args.update(support_set=index, main_attr=self.main_attr)
            count = best['counts'][self.main_attr]
            reasons.append(f"支援 #{index}，主属性 {self.main_attr} {count} 张（目标 4），SP 发生率 {best['sp_rate']} 张")
            if count < 4:
                warnings.append(f'候选支援编成里主属性最多只有 {count} 张，社区建议 4 张')
        else:
            warnings.append('没有候选支援卡编成，沿用当前配置')
        if memory_ranks:
            row, best = max(memory_ranks, key=lambda entry: (entry[1]['score'], -entry[0]['index']))
            args['memory_set'] = row['index']
            self.picked_musts.update(card['card_id'] for card in row.get('memories') or () if card.get('card_id'))
            reasons.append(f"记忆 #{row['index']}，{'、'.join(best['hits']) or '无推荐卡'}")
            warnings.extend(best.get('conflicts') or ())
            if not any(label.startswith('届いて！') for label in best['hits']):
                warnings.append('候选记忆编成里都没有届いて！（社区：必拿，带パラメータ+ 定制）')
        else:
            warnings.append('没有候选记忆编成，沿用当前配置')
        return Decision(Action(ActionKind.SELECT_FORMATION, args), '；'.join(reasons) or '没有候选编成',
                        'rule' if reasons else 'fallback', 0.8 if reasons else 0.2, candidates, warnings=warnings, decider='formation')

    def qualify_memory(self, state, *, memories=None):
        from .formation import qualify_memory_profile

        rows = _read_sets(state, 'qualify_memories', memories)
        if not rows:
            reason = '选拔回忆列表未识别'
            return Decision(Action.ui(ActionKind.WAIT, why=reason), f'{reason}，不选', 'fallback', 0.1,
                            warnings=['识别未提供 qualify_memories'], decider='qualify_memory')

        candidates, valid, errors = [], [], []
        for row in rows:
            profile = qualify_memory_profile(row, getattr(self.profile, 'idol_id', None))
            index = profile['index']
            note = f"回忆 #{index}，星星 {profile['star']}，属性过线 {profile['params_ok']} 项，牌组 {profile['deck_size']} 张"
            issues = '；'.join(profile['problems'])
            if profile['usable']:
                valid.append(profile)
            else:
                errors.append(f'#{index} {issues}')
            candidates.append(Candidate(Action(ActionKind.SELECT_QUALIFY_MEMORY, dict(index=index)), note=note + issues))
        if not valid:
            reason = '没有能用的选拔回忆'
            return Decision(Action.ui(ActionKind.WAIT, why=reason), reason, 'rule', 0.5, candidates,
                            warnings=errors, decider='qualify_memory')
        choice = max(valid, key=lambda row: (row['key'], -row['index']))
        warnings = list(choice['notes'])
        if choice['core_missing'] or choice['conflicts']:
            warnings.insert(0, f"回忆 #{choice['index']} 本战核心不齐（缺：{'、'.join(choice['core_missing']) or '无'}；冲突牌 {choice['conflicts']} 张），"
                            "本战底线（R1 约 40 万 / R2 约 60 万）大概率达不到，建议重做选拔；开不开本战由用户决定")
        if choice['star_rank'] is not None and choice['star'] < 600:
            warnings.append('星星不足 600，可回选拔重做回忆')
        exclusive = '，一番星专属卡' if choice['ichibanboshi'] else ''
        reason = (f"回忆 #{choice['index']}，必拿 {'、'.join(choice['musts']) or '无'}{exclusive}，星星 {choice['star']}，"
                  f"属性过线 {choice['params_ok']} 项，S/A {choice['s_a']} 张，牌组 {choice['deck_size']} 张")
        return Decision(Action(ActionKind.SELECT_QUALIFY_MEMORY, dict(index=choice['index'])), reason, 'rule', 0.7,
                        candidates, warnings=warnings, decider='qualify_memory')
