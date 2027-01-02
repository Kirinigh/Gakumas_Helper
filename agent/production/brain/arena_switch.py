"""HIF skill-card switches. Keys are original card IDs, values the enabled family."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Pair:
    level: int
    left: str
    right: str

    def other(self, cid):
        if cid not in (self.left, self.right):
            raise ValueError('Switch 记录中的卡名与配对不符。')
        return self.right if cid == self.left else self.left


# ProduceCardConversion from the same 0ba551c6 master as ProduceCard.
# The small runtime database omits this table. Neither the displayed sort
# order nor ProduceCard.unlockProducerLevel encodes the pair unlock level.
PAIRS = (
    Pair(51, 'p_card-01-men-1_024', 'p_card-01-act-1_068'),  # バランス感覚 / 軌道修正
    Pair(52, 'p_card-01-act-1_019', 'p_card-01-act-1_069'),  # 愛嬌 / パンプアップ
    Pair(53, 'p_card-01-men-2_039', 'p_card-01-men-2_099'),  # 眼力 / 一発勝負
    Pair(54, 'p_card-01-act-2_003', 'p_card-01-men-2_098'),  # 決めポーズ / スリリング
    Pair(56, 'p_card-01-act-2_002', 'p_card-01-men-2_110'),  # スタートダッシュ / 大胆不敵
    Pair(75, 'p_card-01-act-3_030', 'p_card-01-act-3_185'),  # コール＆レスポンス / 脚光
    Pair(78, 'p_card-01-act-3_031', 'p_card-01-act-3_184'),  # バズワード / 話題沸騰
    Pair(81, 'p_card-01-men-1_025', 'p_card-01-men-1_026'),  # 楽観的 / 競争原理
    Pair(82, 'p_card-01-men-1_008', 'p_card-01-men-1_091'),  # 深呼吸 / 安定感
    Pair(83, 'p_card-01-act-2_030', 'p_card-01-act-2_108'),  # アドリブ / 再始動
    Pair(84, 'p_card-01-act-2_031', 'p_card-01-act-2_113'),  # 情熱ターン / 衝動
    Pair(51, 'p_card-02-act-1_027', 'p_card-02-act-1_070'),  # 今日もおはよう / おまもりミラクル
    Pair(52, 'p_card-02-act-1_029', 'p_card-02-act-1_071'),  # もう少しだけ / がむしゃら
    Pair(53, 'p_card-02-men-2_050', 'p_card-02-men-2_101'),  # 幸せな時間 / 冒険心
    Pair(54, 'p_card-02-act-2_045', 'p_card-02-men-2_100'),  # ハートの合図 / 気まぐれハート
    Pair(57, 'p_card-02-men-2_053', 'p_card-02-men-2_111'),  # あふれる思い出 / 成長痛
    Pair(76, 'p_card-02-act-3_038', 'p_card-02-act-3_186'),  # 開花 / せのびの魔法
    Pair(79, 'p_card-02-act-3_001', 'p_card-02-act-3_187'),  # 200%スマイル / びしっとキメ顔
    Pair(85, 'p_card-02-men-1_033', 'p_card-02-men-1_093'),  # パステル気分 / メイクアップ
    Pair(86, 'p_card-02-men-1_009', 'p_card-02-men-1_094'),  # 励まし / ロマンチック
    Pair(87, 'p_card-02-men-2_055', 'p_card-02-act-2_044'),  # ふれあい / 天使の微笑み
    Pair(88, 'p_card-02-act-2_047', 'p_card-02-act-2_116'),  # ありがとうの言葉 / ごきげんスキップ
    Pair(51, 'p_card-03-act-1_046', 'p_card-03-act-1_072'),  # 一歩 / 形勢逆転
    Pair(52, 'p_card-03-act-1_041', 'p_card-03-act-1_073'),  # ラッキー♪ / ノンストップ
    Pair(53, 'p_card-03-act-2_065', 'p_card-03-men-2_112'),  # せーのっ！ / フルスロットル
    Pair(54, 'p_card-03-act-2_069', 'p_card-03-men-2_103'),  # 汗と成長 / リスキーチャンス
    Pair(58, 'p_card-03-act-2_068', 'p_card-03-act-2_102'),  # はじけるパッション / オーバードライブ
    Pair(77, 'p_card-03-act-3_054', 'p_card-03-act-3_188'),  # 総合芸術 / エンターテイナー
    Pair(80, 'p_card-03-act-3_057', 'p_card-03-act-3_189'),  # 翔び立て！ / 羽ばたけ！
    Pair(89, 'p_card-03-act-2_072', 'p_card-03-act-2_118'),  # アッチェレランド / ラッシュ
    Pair(90, 'p_card-03-act-2_063', 'p_card-03-act-2_120'),  # オープニングアクト / ブースト
)
BY_CARD = {cid: pair for pair in PAIRS for cid in (pair.left, pair.right)}


def validate_targets(slots, fields, paired):
    """Shared by editor validation, new jobs and resumed jobs, before any input."""
    mode = fields.get('switch_mode', 'off')
    if mode not in ('off', 'auto'):
        raise ValueError('竞技场练卡：技能卡切换设置无效。')
    if not paired and fields.get('mode') == 'any' and mode == 'off':
        return  # A single memory may accept alternatives rather than require both.
    chosen = {s.cid: s for s in slots}
    for pair in PAIRS:
        if pair.left in chosen and pair.right in chosen:
            a, b = chosen[pair.left], chosen[pair.right]
            raise ValueError(f'主副卡组目标互斥：「{a.text()}」与「{b.text()}」属于同一组 Switch，'
                             '同场只能启用一侧，请移除其中一张。')


@dataclass
class SwitchPlan:
    pairs: dict
    names: dict
    targets: set
    protected: set
    bridge: set
    preferred: dict

    @classmethod
    def build(cls, job, level):
        if type(level) is not int or not 1 <= level <= 999:
            raise ValueError('制作人等级未核实。')
        rows = {r['id']: r for r in job.master.rows('ProduceCard') if not r['upgradeCount']}
        names = job.training.names
        pairs, preferred = {}, {}
        protected = {slot.cid for slot in job.goals.total}
        targets = set(job.training.goals)
        # Protect the requested inherited skill as well, never a mere HIF ability trigger.
        wanted = {name for t in job.goals.targets if t.group == 'inherited' for name in t.matches}
        inherited = {cid for (cid, _), name in job.book.cards.items() if name in wanted}
        for pair in PAIRS:
            a, b = pair.left, pair.right
            if (a not in rows or b not in rows or a not in names or b not in names
                    or rows[a]['planType'] != rows[b]['planType'] or rows[a]['isConversion'] or not rows[b]['isConversion']):
                raise ValueError('Switch 配对与当前主表不符。')
            if rows[a]['planType'] != job.plan_type:
                continue
            choices = {a, b}
            extra = choices & inherited
            if len(extra) == 1 and not (choices & (protected - extra)):
                targets.update(extra)
                protected.update(extra)
            if pair.level > level:
                if b in protected:
                    raise ValueError(f'「{names[b]}」需 PLv {pair.level} 才能切换，当前 PLv {level}。')
                continue
            if not job.training.goals and not extra:
                continue  # Nothing to farm on a stats/items-only side.
            pairs[a] = pair
            if choices & targets:
                preferred[a], = choices & targets
            elif len(choices & job.training.transition) == 1:
                preferred[a], = choices & job.training.transition
            elif choices & protected:
                # Reserved for the other memory. Avoid collecting extra copies
                # here, then reopen the reserved side if there is junk to cut.
                preferred[a], = choices - protected
            elif bool(rows[a]['noDeckDuplication']) != bool(rows[b]['noDeckDuplication']):
                preferred[a] = b if rows[a]['noDeckDuplication'] else a
            elif rows[a]['rarity'].endswith('_R'):
                once = [cid for cid in (a, b) if rows[cid]['playMovePositionType'].endswith('_Lost')]
                if len(once) == 1:
                    preferred[a], = once
        return cls(pairs, names, targets, protected, set(job.training.transition), preferred)

    def validate(self, selected):
        if not isinstance(selected, dict) or selected.keys() != self.pairs.keys():
            raise ValueError('未读全当前方案已解锁的 Switch 组。')
        for key, family in selected.items():
            self.pairs[key].other(family)
        return selected

    def qualify(self, original):
        return {**self.validate(original), **self.preferred}

    def disposable(self, selected):
        return set(self.validate(selected).values()) - self.protected - self.bridge

    def finals(self, selected, cards):
        """Only remove actually held junk. Enabling its mate never acquires it."""
        held = {c['card_id'] for c in cards}
        changes = {}
        for key, active in self.validate(selected).items():
            other = self.pairs[key].other(active)
            if other in held:
                raise ValueError(f'选拔出现已关闭的「{self.names[other]}」，请核对卡组和 Switch 设置。')
            if active in held and active not in self.protected and active not in self.bridge:
                changes[key] = other
        return {**selected, **changes}

    def changed(self, before, after):
        self.validate(before)
        self.validate(after)
        return '、'.join(f'{self.names[before[k]]} → {self.names[after[k]]}'
                        for k in self.pairs if before[k] != after[k])
