"""初和 N.I.A 的周行动与分支选择。周行动、P 道具返回列表下标，其余页面返回画面编号。

决策优先级、主表字段、阈值和理由依据 matto49/hiro-gakumas-hero
df0d2ae9 brain/hajime_nia.py (AGPL-3.0-or-later)。本层只计算，不派发动作。
"""

from functools import cache
from dataclasses import field, dataclass

from agent.production.brain import hajime_nia_rules as rules
from agent.production.state import modes

LOW_STAMINA = 8
OUTING_POINTS = 100
TIRED_LOST = 15
NEAR_FULL_LOST = 5
SHOP_POINTS = 100
CUSTOMIZE_ALERT_DEFAULT = 49
PARAM_CAP_FALLBACK = {"produce-001": 1000, "produce-002": 1500, "produce-003": 1800, "produce-006": 3000}
Choice = tuple[int, str, list[str]]


@dataclass
class Status:
    mode: str
    step: int
    stamina: int
    max_stamina: int
    produce_point: int
    params: dict = field(default_factory=dict)
    rest_left: int | None = None
    main_attr: str | None = None
    criteria: dict | None = None
    stage: str | None = None
    idol: str | None = None
    business_vote_permil: int = 0
    consult_price: int | None = None

    @property
    def family(self) -> str | None:
        return modes.family(self.mode)

    @property
    def difficulty(self) -> str | None:
        return getattr(modes.MODES.get(self.mode), "difficulty", None)

    @property
    def shop_ok(self) -> bool:
        return self.produce_point >= (self.consult_price or SHOP_POINTS)

    @property
    def tired(self) -> bool:
        return self.stamina * 2 <= self.max_stamina or self.max_stamina - self.stamina >= TIRED_LOST

    def main(self) -> str | None:
        return self.main_attr or max(self.params, key=self.params.get, default=None)

    def explain(self, index: int, reason: str, *keys: str) -> Choice:
        refs = [k for k in dict.fromkeys(keys) if rules.applies(k, self.family, self.difficulty)]
        if refs:
            reason += "（" + "；".join(map(rules.cite, refs)) + "）"
        return index, reason, refs

    def rest_denial(self) -> str | None:
        if self.stamina >= self.max_stamina:
            return "hajime.rest_full"
        if self.family == modes.NIA and self.rest_left is not None and self.rest_left <= 0:
            return "nia.rest_limit"
        if self.family == modes.HAJIME and self.difficulty == "master" and self.step < 6:
            return "hajime.master_rest_week6"
        return None


def exam_criteria(mode: str, idol_card_id: str | None, stage: str) -> dict | None:
    """只读取下一场首档的战斗配置，没有依据时不推算属性。"""
    if not idol_card_id:
        return None
    try:
        exam = next(s for s in modes.auditions(mode, idol_card_id) if s.kind == stage)
        config = exam.tiers[0].battle_config_id
        row = next(r for r in modes.master().rows("ProduceExamBattleConfig") if r.get("id") == config)
    except Exception:
        return None
    weights = [float(row[key]) for key in ("vocal", "dance", "visual")]
    total = sum(weights) or 1
    return {key: value / total for key, value in zip(("Vo", "Da", "Vi"), weights)}


@cache
def param_cap(mode: str) -> int | None:
    try:
        cap = modes.master().one("Produce", mode).get("idolCardParameterGrowthLimit")
        if cap:
            return int(cap)
    except Exception:
        pass
    return PARAM_CAP_FALLBACK.get(mode)


def _customize_alert(mode: str) -> int:
    try:
        data = modes.master()
        setting = data.one("Produce", mode)["produceSettingId"]
        return int(data.one("ProduceSetting", setting)["stepCustomizeStartAlertProducePointThreshold"])
    except Exception:
        return CUSTOMIZE_ALERT_DEFAULT


def _subject(st: Status, opts: list[dict], indices: list[int], *, lowest: bool = False) -> int:
    """平手时保留页面原序。日程模板和初倾向主属性，N.I.A 自主课补弱项。"""
    main = st.main()

    def priority(i):
        attr = opts[i].get("attr")
        value = st.params.get(attr, 0) if attr else 0
        return bool(opts[i].get("sp")), -value if lowest else attr == main

    return max(indices, key=priority)


def _subject_label(row: dict) -> str:
    return str(row.get("attr")) + (" SP" if row.get("sp") else "")


class _Week:
    """同一行动可能有多门课程。保留每个原位置，再按模式选择。"""

    def __init__(self, st: Status, opts: list[dict]):
        self.st = st
        self.opts = opts
        self.slots: dict[str, list[int]] = {}
        self.refs: list[str] = []
        for pos, option in enumerate(opts):
            self.slots.setdefault(option.get("option"), []).append(pos)

    def select(self, key: str, why: str) -> Choice:
        return self.st.explain(self.slots[key][0], why, *self.refs)

    def rest(self) -> bool:
        if "rest" not in self.slots:
            return False
        if refusal := self.st.rest_denial():
            self.refs.append(refusal)
            return False
        return True

    def first(self, why: str, *order: str) -> Choice:
        for action in order:
            if action in self.slots and (action != "rest" or self.rest()):
                return self.select(action, f"{why}：{action}")
        return self.st.explain(0, f"{why}：没有更合适的，选第 1 项", *self.refs)

    def uncapped(self, positions: list[int]) -> list[int]:
        limit = param_cap(self.st.mode)
        if limit is None:
            return positions
        return [i for i in positions if self.st.params.get(self.opts[i].get("attr"), 0) < limit] or positions

    def hajime(self) -> Choice:
        st, rows = self.st, self.opts
        lessons = self.slots.get("training", [])
        classes = self.slots.get("class", [])
        intensive = [i for i in lessons if rows[i].get("oikomi")]
        if intensive and st.criteria:
            weights = st.criteria
            i = max(self.uncapped(intensive), key=lambda pos: weights.get(rows[pos].get("attr"), 0))
            name = rows[i].get("attr")
            return st.explain(i, f"追い込みレッスン选审查基准最高的 {name}（{weights.get(name, 0):.0%}）", "hajime.oikomi_bonus")

        if not lessons and not classes:
            return self.free_hajime()
        legend = st.difficulty == "legend"
        if st.tired and legend:
            self.refs.append("hajime.legend_no_rest")
        elif st.tired:
            self.refs.extend(("hajime.outing_when", "hajime.outing_vs_rest"))
            can_rest = self.rest()
            cost = f"体力少了 {st.max_stamina - st.stamina}（{st.stamina}/{st.max_stamina}），课程让位，"
            if st.difficulty != "master" and "outing" in self.slots and (not can_rest or st.produce_point >= OUTING_POINTS):
                return self.select("outing", cost + "去外出")
            if can_rest:
                return self.select("rest", cost + "休息")

        if lessons and st.stamina < LOW_STAMINA and self.rest():
            return self.select("rest", f"课程周体力只剩 {st.stamina}（< {LOW_STAMINA}），先休息")
        self.refs.append("hajime.lesson_first")
        if classes and not lessons:
            i = max(classes, key=lambda pos: rows[pos].get("attr") == st.main())
            return st.explain(i, f"上授業 {rows[i].get('attr') or ''}".strip(), *self.refs)
        if legend and any(rows[pos].get("sp") for pos in lessons):
            self.refs.append("hajime.legend_sp_first")
        i = _subject(st, rows, self.uncapped(lessons))
        return st.explain(i, "上课程 " + _subject_label(rows[i]), *self.refs)

    def free_hajime(self) -> Choice:
        st = self.st
        master = st.difficulty == "master"
        outing = "outing" in self.slots and not master
        ahead = ("allowance", "gift", "shop") if st.shop_ok else ("allowance", "gift")
        tail = ("rest", "outing", "shop") if master else ("outing", "rest", "shop")
        why = "没有课程 / 授業"
        if st.difficulty == "legend":
            self.refs.extend(("hajime.legend_allowance", "hajime.legend_no_rest"))
            return self.first(why + "（LEGEND：活動支給优先，不外出）", *ahead, "rest", "outing", "shop")
        if master and "outing" in self.slots:
            self.refs.append("hajime.master_outing_avoid")
        lost = st.max_stamina - st.stamina
        if st.tired:
            self.refs.extend(("hajime.outing_when", "hajime.outing_vs_rest"))
            if outing and st.produce_point >= OUTING_POINTS:
                return self.select("outing", f"体力少了 {lost}，P 点 {st.produce_point} ≥ {OUTING_POINTS}，去外出")
            if self.rest():
                return self.select("rest", f"体力少了 {lost}，P 点 {st.produce_point} 不到 {OUTING_POINTS}，休息")
            if outing:
                return self.select("outing", f"体力少了 {lost}，休息不了，去外出")
        if outing and lost < NEAR_FULL_LOST:
            self.refs.append("hajime.outing_when")
            why += "，体力几乎是满的"
        if "shop" in self.slots and not st.shop_ok:
            why += f"，相談 P 点不够（{st.produce_point}P < {st.consult_price or SHOP_POINTS}P）不去"
        return self.first(why, *ahead, *tail)

    def nia(self) -> Choice:
        st = self.st
        if lessons := self.slots.get("training"):
            self.refs.append("nia.lesson_sp")
            possible = [i for i in lessons if (cost := self.opts[i].get("hp_cost")) is None or int(cost) <= st.stamina]
            if possible != lessons:
                self.refs.append("nia.lesson_stamina")
            if possible:
                i = _subject(st, self.opts, possible, lowest=True)
                return st.explain(i, "上自主レッスン " + _subject_label(self.opts[i]) + "（缺的属性优先）", *self.refs)
            if self.rest():
                return self.select("rest", f"体力 {st.stamina} 上不了课程，休息")
        if "sales" in self.slots:
            self.refs.append("nia.sales_cost")
            return self.select("sales", "去营业（场所另选）")
        if "special_guidance" in self.slots and st.produce_point > _customize_alert(st.mode):
            return self.select("special_guidance", f"P 点 {st.produce_point} 够定制，进特別指導")
        if st.stamina < LOW_STAMINA and self.rest():
            return self.select("rest", f"体力 {st.stamina} 不够下周上 SP（耗 {LOW_STAMINA}），休息")
        if st.difficulty == "master":
            self.refs.append("nia.outing_default")
        lead = ["outing"] if st.difficulty == "master" or st.stamina * 2 <= st.max_stamina else []
        lead.append("gift")
        if st.shop_ok:
            lead.append("shop")
        return self.first("没有课程 / 营业", *lead, "outing", "special_guidance", "rest", "shop")


def choose_action(st: Status, opts: list[dict]) -> Choice:
    if st.family == modes.NIA:
        return _Week(st, opts).nia()
    if st.family == modes.HAJIME:
        return _Week(st, opts).hajime()
    raise ValueError(f"不是初 / N.I.A：{st.mode}")


def template_illegal(st: Status, o: dict) -> str | None:
    match o.get("option"):
        case "training" | "class":
            if (cost := o.get("hp_cost")) is not None and int(cost) > st.stamina:
                return f"体力 {st.stamina} 不够（要 {int(cost)}）"
            if o["option"] == "training" and (cap := param_cap(st.mode)) is not None:
                if st.params.get(o.get("attr"), 0) >= cap:
                    return f"{o.get('attr')} 到上限 {cap}"
        case "rest":
            if key := st.rest_denial():
                citation = rules.cite(key) if rules.applies(key, st.family, st.difficulty) else ""
                return f"休息被拦（{citation}）"
        case "shop" if not st.shop_ok:
            return f"P 点 {st.produce_point} 不够相談（{st.consult_price or SHOP_POINTS}P）"
    return None


def choose_by_template(st: Status, opts: list[dict], res) -> tuple[int | None, str]:
    from agent.production.state.schedule_templates import OPTION_LABEL, pick

    main = st.main()
    blocks = [template_illegal(st, row) for row in opts]
    allowed = [i for i, why in enumerate(blocks) if why is None]
    match, positions, _ = pick(res, opts, allowed, main)
    skips = []
    for entry in res.specs:
        if entry == match:
            break
        why = next((blocks[i] for i, row in enumerate(opts) if entry.matches(row, main)), None)
        skips.append(entry.label(main) + (f"（{why}）" if why else "今天没有"))
    skipped = "、".join(skips)
    origin = f"日程模板（{res.source}）"
    if match is None:
        return None, f"{origin}第 {st.step} 周要 {res.describe(main)}：{skipped}，交回内置规则"
    i = positions[0]
    if match.option == "training":
        i = _subject(st, opts, positions)
    elif match.option == "class":
        i = max(positions, key=lambda pos: opts[pos].get("attr") == main)
    details = "；".join(filter(None, (res.branch, res.note, "跳过 " + skipped if skipped else "")))
    label = " ".join(filter(None, (OPTION_LABEL[match.option], opts[i].get("attr"), "SP" if opts[i].get("sp") else "")))
    if details:
        label += f"（{details}）"
    return i, f"{origin}：第 {st.step} 周 {label}（规则直接定）"


ATTR_WORDS = {"Vo": ("ボーカル", "Vo"), "Da": ("ダンス", "Da"), "Vi": ("ビジュアル", "Vi")}


def _attr_of(row: dict) -> str | None:
    text = row.get("text") or ""
    return row.get("attr") or next((name for name, words in ATTR_WORDS.items() if any(w in text for w in words)), None)


def choose_outing(st: Status, choices: list[dict]) -> Choice:
    rows = sorted(choices, key=lambda row: row["index"])
    live = [row for row in rows if not row.get("disabled")]
    within = [row for row in live if int(row.get("cost_p") or 0) <= st.produce_point]
    pool = within or live[-1:] or rows[-1:]
    if st.family == modes.NIA and len(rows) == 3:
        top, middle, bottom = rows
        if st.difficulty == "master":
            exchange = "チェンジ" in (middle.get("text") or "")
            priority = (bottom, top, middle) if exchange else (bottom, middle, top)
            choice = next((row for row in priority if row in within), pool[0])
            name = "中（换卡）" if choice is middle and exchange else "上中下"[rows.index(choice)]
            return st.explain(choice["index"], f"外出选{name}，P 点 {st.produce_point}", "nia.outing_order")
        choice = middle if middle in within else pool[0]
        why = "外出选中间那项" if choice is middle else "中间那项 P 点不够，选买得起的"
        return st.explain(choice["index"], why, "nia.outing_middle")
    choose = max if st.tired else min
    row = choose(pool, key=lambda item: int(item.get("cost_p") or 0))
    why = "体力少了，选买得起的最贵一档" if st.tired else "体力还够，选花得最少的一档"
    return st.explain(row["index"], f"{why}（{int(row.get('cost_p') or 0)}P）", "hajime.outing_spend")


def choose_study(st: Status, choices: list[dict]) -> Choice:
    rows = sorted(choices, key=lambda row: row["index"])
    trouble = next((row for row in rows if row.get("trouble")), None)
    keys = ["hajime.study_avoid_trouble"] if trouble else []
    available = [row for row in rows if not row.get("disabled") and not row.get("trouble")]
    affordable = [row for row in available if int(row.get("cost_hp") or 0) <= st.stamina]
    if trouble and not affordable:
        return st.explain(trouble["index"], f"体力 {st.stamina} 不够其它项的消耗，只能选トラブル追加", *keys)
    subjects = [(_attr_of(row), row["index"]) for row in (affordable or available or rows)]
    if st.difficulty == "legend" and st.params:
        keys.append("hajime.legend_study_lowest")
        known = [(value, i, a) for a, i in subjects if (value := st.params.get(a)) is not None]
        if known:
            value, i, name = min(known)
            return st.explain(i, f"授業补最低的属性 {name}（{value}）", *keys)
    main = st.main()
    for name, i in subjects:
        if name == main:
            return st.explain(i, f"授業答主属性 {main}", *keys)
    return st.explain(subjects[0][1], "授業：没认出主属性那项，选第一个不加眠気的", *keys)


SALES_KEEP_STAMINA = 8
GREAT_BONUS = 0.3
KIND_NAME = {"local": "黄（自治体）", "commercial": "紫（商業）", "resort": "绿（リゾート）", "corporate": "青（企業）"}
VENUE_OF_KIND = {"local": "produce_point", "commercial": "produce_card", "resort": "stamina", "corporate": "produce_drink"}


@cache
def _business_rows(mode: str, idol: str) -> dict:
    from gakumas_produce.hajime_nia import rules as produce_rules

    return dict(produce_rules(mode, idol, catalog=modes.master()).business)


def _master_votes(st: Status, kind: str | None) -> tuple[int, int] | None:
    if st.family != modes.NIA or not st.stage or not st.idol or kind not in VENUE_OF_KIND:
        return None
    try:
        from gakumas_produce.hajime_nia import PHASE_OF_STAGE

        location = PHASE_OF_STAGE[st.stage], VENUE_OF_KIND[kind]
        record = _business_rows(st.mode, st.idol).get(location)
    except Exception:
        return None
    return (record[0], record[1]) if record else None


def _great_rate(pl: dict) -> float | None:
    for name, scale in (("great_success_pct", 100), ("great_rate", 1), ("great_permil", 1000)):
        if pl.get(name) is not None:
            return float(pl[name]) / scale
    return None


def _expected_votes(st: Status, pl: dict) -> float | None:
    """有画面票数时采用实读，缺大成功概率只算普通票。"""
    if pl.get("votes") is None:
        master = _master_votes(st, pl.get("kind"))
        if master is None:
            return None
        normal, great = master
    else:
        normal = float(pl["votes"])
        extra = pl.get("great_success_votes")
        great = normal * (1 + GREAT_BONUS) if extra is None else normal + float(extra)
    p = _great_rate(pl) or 0.0
    votes = normal * (1 - p) + great * p
    return votes * (1000 + st.business_vote_permil) / 1000


def _votes_text(st: Status, row: dict) -> str:
    expected, rate = _expected_votes(st, row), _great_rate(row)
    votes = "" if expected is None else f"，期望票数 {expected:.0f}"
    return votes if rate is None else f"{votes}，大成功 {rate:.0%}"


def choose_sales_place(st: Status, places: list[dict], drinks: list | None = None) -> Choice:
    def remaining(row):
        return st.stamina - int(row.get("hp_cost") or 0)

    available = [row for row in places if remaining(row) >= 0 and int(row.get("p_cost") or 0) <= st.produce_point]
    options = available or places
    by_kind = {row.get("kind"): row for row in options}
    keys = ["nia.sales_cost"]
    if st.difficulty == "master" and drinks is not None and len(drinks) < 2 and "corporate" in by_kind:
        why = f"考试饮料只有 {len(drinks)} 瓶，去{KIND_NAME['corporate']}拿饮料"
        return st.explain(by_kind["corporate"]["index"], why, *keys, "nia.sales_corporate_drinks")

    keys.append("nia.sales_yellow_purple")
    priority = ("commercial", "local") if st.produce_point >= SHOP_POINTS else ("local", "commercial")
    for name in priority:
        if name in by_kind and remaining(by_kind[name]) >= SALES_KEEP_STAMINA:
            row = by_kind[name]
            why = f"体力 {st.stamina} 去完还剩 {remaining(row)}，P 点 {st.produce_point}{_votes_text(st, row)}"
            key = "nia.sales_yellow" if name == "local" else "nia.sales_purple"
            return st.explain(row["index"], f"营业去{KIND_NAME[name]}（{why}）", *keys, key)
    keys.append("nia.sales_green_low")
    for name in ("resort", "corporate"):
        if name in by_kind:
            row = by_kind[name]
            why = f"体力 {st.stamina} 去黄 / 紫会掉到 {SALES_KEEP_STAMINA} 以下，去{KIND_NAME[name]}{_votes_text(st, row)}"
            return st.explain(row["index"], why, *keys)
    estimates = [(_expected_votes(st, row), row) for row in options]
    if any(value is not None for value, _ in estimates):
        _, row = max(estimates, key=lambda pair: (pair[0] or -1, remaining(pair[1])))
        why = "没认出场所种类，选期望票数最高的一个" + _votes_text(st, row)
    else:
        row = max(options, key=remaining)
        why = "没认出场所种类，选耗体力最少的一个"
    return st.explain(row["index"], why, *keys)


def choose_sales_event(st: Status, choices: list[dict]) -> Choice:
    key = "nia.sales_choice_fill"
    tagged = [(row["index"], attr) for row in choices if (attr := _attr_of(row))]
    if not tagged:
        return st.explain(min(row["index"] for row in choices), "营业选项认不出属性，选第一个", key)
    i, attr = min(tagged, key=lambda pair: st.params.get(pair[1], 0))
    return st.explain(i, f"营业选项补最缺的属性 {attr}（{st.params.get(attr, 0)}）", key)


def choose_audition(
    st: Status, votes: int | None, tiers: list[dict], *, failed: int = 0, avoid: set[int] | frozenset[int] = frozenset()
) -> tuple[int, int | None, str, list[str]]:
    """先排除历史回避档，再按本场失败数降档。返回画面位置与战斗档号。"""
    def required(row):
        return int(row.get("vote_need") or 0)

    open_tiers = [t for t in tiers if not t.get("locked") and (votes is None or required(t) <= int(votes))]
    if not open_tiers:
        low = min(tiers, key=required)
        return low["index"], low.get("number"), "没有解锁的档位（读数可能不全），选门槛最低的一档", []
    open_tiers.sort(key=lambda row: int(row.get("number") or required(row)), reverse=True)
    selected, skipped = [], []
    for row in open_tiers:
        number = int(row.get("number") or -1)
        if number in avoid:
            skipped.append(number)
        else:
            selected.append(row)
    if not selected:
        selected.append(open_tiers[-1])
        last = skipped[-1]
        skipped = [n for n in skipped if n != last]
    down = min(len(selected) - 1, max(int(failed), 0))
    tier = selected[down]
    detail = "投票数没读到" if votes is None else f"投票 {votes:,}"
    detail += "，够得上的最高档"
    if failed:
        detail += f"，失败过 {failed} 次，降 {down} 档"
    if skipped:
        detail += f"；近期这一场第 {'、'.join(map(str, skipped))} 档失败过 2 次以上、没过过，跳过"
    why = f"选第 {tier.get('number')} 档（门槛 {required(tier):,}，{detail}）[参考 MaaGakumasu]"
    return tier["index"], tier.get("number"), why, []


def choose_nia_pitem(st: Status, items: list[dict], plan: str | None = None) -> tuple[int | None, str, list[str]]:
    if st.difficulty == "master":
        target, keys, suffix = "パスケース", ("nia.pitem_passcase", "nia.pitem_no_best"), "（三种没有最强的，P 点最缺）"
    elif st.difficulty == "pro" and plan != "ProducePlanType_Plan3":
        target, keys, suffix = "ワッペン", ("nia.pitem_wappen",), ""
    else:
        target = None
    if target:
        for i, item in enumerate(items):
            name = str(item.get("name") or "")
            if target in name:
                return st.explain(i, f"试镜后的 P 道具选 {name}{suffix}", *keys)
    return None, "N.I.A P 道具：攻略没写明，交回原有规则", []
