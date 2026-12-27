"""Read only the pinned Hiro catalogue for ordinary HIF. No simulator state or policy code."""

from __future__ import annotations

import re
import unicodedata
from functools import cached_property
from collections import Counter, defaultdict
from collections.abc import Mapping

AXES = {"Vo": "vocal", "Da": "dance", "Vi": "visual"}
IDOL = "i_card-kcna-3-014"
PANEL = "produce_growth_panel_sheet-hif-"
SELECTION = "produce-007"
MAIN = "produce-008"


def number(value, field, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{field} unknown or out of range")
    return value


def axes(value, field, offset=0):
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} unknown")
    return {axis: number(value.get(key, value.get(axis)), f"{field}.{key}") - offset for key, axis in AXES.items()}


def text_key(text):
    return re.sub(r"\s+|<[^>]+>", "", unicodedata.normalize("NFKC", str(text)))


def _ability_text(text):
    # HIF-only / unique are badges in some detail views, not part of the skill name.
    return text_key(text).replace("試験ことに", "試験ごとに").replace("H.I.F専用", "").replace("重複発動不可", "")


def customizations(data):
    """The count for a branch is its current level, not a list of previous purchases."""
    if isinstance(data, Mapping):
        data = list(data.items())
    if not isinstance(data, (list, tuple)):
        raise ValueError("customize unknown")
    result = []
    for row in data:
        if isinstance(row, Mapping):
            row = (row.get("id"), row.get("customize_count"))
        if not isinstance(row, (tuple, list)) or len(row) != 2 or not isinstance(row[0], str) or not row[0]:
            raise ValueError("customize branch unknown")
        if any(old[0] == row[0] for old in result):
            raise ValueError("duplicate customize branch")
        result.append([row[0], number(row[1], "customize level", 1)])
    return result


def _unique(rows, field):
    rows = list(rows)
    if len(rows) != 1:
        raise ValueError(f"{field} not unique ({len(rows)})")
    return rows[0]


class Rules:
    def __init__(self, master, *, idol=IDOL):
        if not isinstance(idol, str) or not idol.startswith("i_card-") or not idol.removeprefix("i_card-").strip():
            raise ValueError("HIF idol card ID missing")
        self.idol_id = idol
        self.master = master
        self.db = master.catalog
        self._support_cache = {}
        self._rows = {}

    def _by_id(self, table, key, **filters):
        lookup = table, key, tuple(filters.items())
        if lookup not in self._rows:
            rows = self.db.by_id(table, key)
            self._rows[lookup] = _unique((r for r in rows if all(r[k] == v for k, v in filters.items())), f"{table}.{key}")
        return self._rows[lookup]

    @cached_property
    def idol(self):
        return self._by_id("IdolCard", self.idol_id)

    @cached_property
    def max_rank(self):
        return int(self.idol["maxIdolCardLevelLimitRank"].split("__")[-1])

    @cached_property
    def cards(self):
        return {
            (r["id"], r["upgradeCount"]): (r["maxCustomizeCount"] or 1, tuple(r["produceCardCustomizeIds"]))
            for r in self.db.rows("ProduceCard")
        }

    @cached_property
    def prices(self):
        return {(r["id"], r["customizeCount"]): r["producePoint"] for r in self.db.rows("ProduceCardCustomize")}

    def card(self, raw):
        cid = raw.get("card_id", raw.get("id"))
        up = number(raw.get("upgrade", raw.get("up", raw.get("upgrade_count"))), "deck.up")
        if (cid, up) not in self.cards:
            raise ValueError(f"unknown ProduceCard {cid}/{up}")
        branches = raw.get("customize", raw.get("customizes", raw.get("cz", [])))
        if raw.get("customized") and not branches:
            raise ValueError(f"deck.customize details missing for {cid}")
        cz = customizations(branches)
        cap, allowed = self.cards[cid, up]
        if sum(lv for _, lv in cz) > cap or any(k not in allowed or (k, lv) not in self.prices for k, lv in cz):
            raise ValueError(f"invalid master customize for {cid}/{up}")
        return {"id": cid, "up": up, "cz": cz}

    def upgradable(self, card):
        return card["up"] == 0 and (card["id"], 1) in self.cards

    def identical_trouble(self, copies):
        """A shop can remove one by type only if no instance distinction is possible."""
        if len(copies) < 2:
            return False
        cid = copies[0]["id"]
        return (all(c["id"] == cid and c["up"] == 0 and not c["cz"] for c in copies)
                and not self.upgradable(copies[0]) and not self.cards[cid, 0][1]
                and self._by_id("ProduceCard", cid, upgradeCount=0)["category"] == "ProduceCardCategory_Trouble")

    def customize_choices(self, s, card, raise_up=False):
        cid = card["id"]
        up = card["up"] + int(raise_up and self.upgradable(card))
        if (cid, up) not in self.cards:
            raise ValueError(f"unknown ProduceCard {cid}/{up}")
        cap, branches = self.cards[cid, up]
        levels = dict(customizations(card.get("cz", [])))
        if sum(levels.values()) >= cap or not branches:
            return []
        if cid == self.idol["produceCardId"]:
            if s.get("idol_customize") is None:
                raise ValueError("idol_customize unknown")
            if not s["idol_customize"]:
                return []
        discount = number(s.get("cz_discount_now"), "cz_discount_now")
        result = []
        for branch in branches:
            level = levels.get(branch, 0) + 1
            base = self.prices.get((branch, level))
            if base is not None:
                result.append((branch, level, base * max(0, 1000 - discount) // 1000))
        return result

    def _effects(self, ids):
        result = Counter()
        for eid in ids:
            if eid:
                row = self._by_id("ProduceEffect", eid)
                result[row["produceEffectType"].removeprefix("ProduceEffectType_")] += row["effectValueMin"]
        return result

    def _start(self, skills, *, first_only=False):
        result = Counter()
        for key, lv in skills:
            sk = self._by_id("ProduceSkill", key, level=lv)
            trigger = sk["produceTriggerId1"]
            if trigger and self._by_id("ProduceTrigger", trigger)["phaseType"] == "ProducePhaseType_ProduceStart":
                result.update(self._effects(sk[f"produceEffectId{i}"] for i in range(1, 2 if first_only else 4)))
        return result

    @cached_property
    def dearness(self):
        return {
            r["dearnessLevel"]: self._start((s["id"], s["level"]) for s in r["produceSkills"])
            for r in self.db.rows("CharacterDearnessLevel")
            if r["characterId"] == self.idol["characterId"]
        }

    def _unlocked(self, table, rank):
        key = table[0].lower() + table[1:] + "Id"
        return [r for r in self.db.by_id(table, self.idol[key]) if int(r["rank"].split("__")[-1]) <= rank]

    def own_card(self, rank):
        rows = self._unlocked("IdolCardLevelLimitStatusUp", number(rank, "level_limit_rank", 0, self.max_rank))
        up = any(t.endswith("_ProduceCardUpgrade") for r in rows for t in r["effectTypes"])
        return {"id": self.idol["produceCardId"], "up": int(up), "cz": []}

    def own_cards(self, rank):
        """Resolve both initial idol cards before any memory gifts or badge triggers."""
        first = self.card(self.own_card(rank))
        second = self.idol.get("secondProduceCardId")
        if not isinstance(second, str) or first["id"] == second:
            raise ValueError("second idol card not confirmed by the catalogue")
        if not second:
            return [first]
        rows = self._unlocked("IdolCardLevelLimitStatusUp", rank)
        up = any(t.endswith("_SecondProduceCardUpgrade") for r in rows for t in r["effectTypes"])
        if (second, 0) not in self.cards:
            raise ValueError("second idol card missing from catalogue")
        return [first, self.card({"id": second, "up": int(up)})]

    def own_item(self, potential):
        rows = self._unlocked("IdolCardPotential", number(potential, "potential_rank", 0, 4))
        changed = any(t.endswith("_InitialProduceItemChange") for r in rows for t in r["effectTypes"])
        return self.idol["afterProduceItemId" if changed else "beforeProduceItemId"]

    def rank_effects(self, rank, potential):
        best = Counter()
        for table, value in (("IdolCardLevelLimitProduceSkill", rank), ("IdolCardPotentialProduceSkill", potential)):
            if value is not None:
                for r in self._unlocked(table, value):
                    key = r["produceSkillId"]
                    best[key] = max(best[key], r["produceSkillLevel"])
        return self._start(best.items())

    def panel(self, index, level):
        if number(level, f"growth_panel.{index}") == 0:
            return Counter()
        panel = self._by_id("ProduceGrowthPanel", PANEL + index, level=level)
        return self._effects(panel["produceEffectIds"])

    @cached_property
    def _support_skills(self):
        choices = defaultdict(list)
        for attr in ("Vocal", "Dance", "Visual", "Assist"):
            for r in self.db.rows("SupportCardProduceSkillLevel" + attr):
                choices[r["supportCardId"]].append(r)
        return choices

    def support(self, sid, level):
        if (sid, level) not in self._support_cache:
            row = self._by_id("SupportCard", sid)
            best = {}
            for r in self._support_skills.get(sid, ()):
                if r["supportCardLevel"] <= level and r["supportCardLevel"] > best.get(r["order"], {}).get("supportCardLevel", -1):
                    best[r["order"]] = r
            if not best:
                raise ValueError(f"support level unknown for {sid}")
            effects = self._start(((r["produceSkillId"], r["produceSkillLevel"]) for r in best.values()), first_only=True)
            permil = row["produceCardUpgradePermil"] * (1000 + effects["SupportCardProduceCardUpgradeProbabilityUp"]) // 1000
            self._support_cache[sid, level] = permil, effects
        return self._support_cache[sid, level]

    @cached_property
    def support_events(self):
        return {r["produceStepEventDetailId"]: (r["supportCardId"], r["number"], r["supportCardLevel"])
                for r in self.db.rows("ProduceEventSupportCard")}

    @cached_property
    def support_stories(self):
        details = {r["produceStoryId"]: r["id"] for r in self.db.rows("ProduceStepEventDetail")
                   if r["id"] in self.support_events and r.get("produceStoryId")}
        # A title shared with a different event cannot identify this one.
        titles = {}
        for row in self.db.rows("ProduceStory"):
            title = text_key(row.get("title") or "")
            if title:
                titles.setdefault(title, set()).add(row["id"])
        return {title: details[story] for title, ids in titles.items() if len(ids) == 1
                for story in ids if story in details}

    def _enchant(self, skill):
        if skill["produceTriggerId1"] == "p_trigger-start_audition-for_hif_memory":
            return self._by_id("ProduceEffect", skill["produceEffectId1"])["produceExamStatusEnchantId"]
        return None

    @cached_property
    def _memory_text(self):
        texts = defaultdict(set)
        for skill in self.db.rows("ProduceSkill"):
            if skill["id"].startswith("p_memory_skill-") and (enchant := self._enchant(skill)):
                texts[_ability_text("".join(d["text"] for d in skill["produceDescriptions"]))].add(enchant)
        return texts

    def displayed_memory_ability(self, text):
        """Some もっとみる banners hide only the badges. Never complete a partial effect."""
        if not isinstance(text, str):
            return None
        body = re.sub(r"\.{3,}$", "", _ability_text(text))
        if not body or len(self._memory_text.get(body, ())) != 1:
            return None
        if any(other != body and other.startswith(body) for other in self._memory_text):
            return None
        return body

    def memory_enchants(self, abilities):
        result = []
        for ability in abilities:
            if isinstance(ability, Mapping):
                if ability.get("disabled") or ability.get("active") is False:
                    continue
                if ability.get("truncated"):
                    raise ValueError("memory_enchants truncated ability")
            if isinstance(ability, Mapping) and ability.get("id"):
                lv = number(ability.get("level", 1), "memory ability level", 1)
                row = self._by_id("MemoryAbility", ability["id"], level=lv)
                if row["produceGroupIds"] and "produce_group-003" not in row["produceGroupIds"]:
                    continue
                enchant = self._enchant(self._by_id("ProduceSkill", row["skillId"], level=lv))
            else:
                text = text_key(ability.get("text", "") if isinstance(ability, Mapping) else ability)
                if not text:
                    raise ValueError("memory ability text missing")
                if not any(label in text.upper() for label in ("試験ごと", "試験こと", "H.I.F", "以降1回まで", "以降2回まで")):
                    continue
                enchant = _unique(self._memory_text.get(_ability_text(text), ()), "memory_enchants text")
            if enchant and enchant not in result:
                result.append(enchant)
        return result

    @cached_property
    def initial_deck(self):
        row = _unique((r for r in self.db.rows("ProduceInitialDeck")
                       if r["produceId"] == SELECTION and r["examEffectType"] == self.idol["examEffectType"]), "initial deck")
        deck = self._by_id("ExamInitialDeck", row["examInitialDeckId"])
        return [{"id": k, "up": u, "cz": []} for k, u in zip(deck["produceCardIds"], deck["produceCardUpgradeCounts"], strict=True)]

    @cached_property
    def thresholds(self):
        return {(row["produceId"], row["stepType"].split("_")[-1]): row["rankThreshold"]
                for row in self.db.by_id("ProduceStepAuditionDifficulty", self.idol["produceStepAuditionDifficultyId"])}
