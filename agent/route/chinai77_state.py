"""Per-production, visible-only bridge from Hiro to the ordinary China HIF policy.

Use one instance per run. Before deciding, pass the actual GameState to build;
after an executed step pass the trace Step to observe. No frame, external
inventory, model output, predicted score, or queued decision is persisted.
"""

from __future__ import annotations

import re
from copy import deepcopy
from collections import Counter
from collections.abc import Mapping

from .chinai77_state_master import AXES, IDOL, MAIN, PANEL, SELECTION, Rules, axes, number, text_key

_BADGE = "pitem_00-3-265-0"
_DISCOUNT = "pitem_03-3-350-0"
_EXAMS = {"qualify-1": (SELECTION, "mid1"), "qualify-2": (SELECTION, "mid2"), "r1": (MAIN, "mid1")}
_ACCOUNT = {"level_limit_rank", "potential_rank", "dearness_level", "growth_panel"}
_FACTS = {"star_permil", "audition_bonus", "sp_rate", "memory_cards", "memory_enchants", "idol_customize", "support_fired",
          "cz_discount_now", "wappen", "continues", "shop_refresh", "reroll", "exclude", "excluded", "upgrade_count", "delete_count",
          "deck_instances", "drinks", "citems", "items", "supports", "visit"}


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _produce(state):
    raw = _get(state, "produce", state)
    if raw is None:
        raise ValueError("produce unknown")
    return dict(raw) if isinstance(raw, Mapping) else raw.to_dict()


def _ids(values, field):
    if not isinstance(values, (tuple, list)) or any(not isinstance(v, str) or not v for v in values):
        raise ValueError(f"{field} unknown")
    return list(values)


def overflow_rows(fields, inventory, capacity):
    """Use Hiro's bottle prefix and slot matching. Never invent an off-screen row."""
    from agent.live_decision.hiro_runtime import hiro_module

    held = fields.get("held") or []
    if not held or (not fields.get("complete") and len(held) != capacity):
        return None
    if [r.get("index") for r in held] != list(range(len(held))):
        return None
    resolved, _ = hiro_module("brain.deciders")._resolve_held(held, inventory)
    if any(not r.get("drink_id") for r in resolved):
        return None
    return resolved


def _signatures(deck):
    return Counter((c["id"], c["up"], tuple(sorted(map(tuple, c["cz"])))) for c in deck)


def _support(raw):
    sid = _get(raw, "support_card_id") or _get(raw, "id")
    if not sid:
        raise ValueError("support_card_id unknown")
    return {"id": sid, "level": _get(raw, "level_now") or _get(raw, "level")}


def _visit():
    return {"rolls": 0, "cards": [], "upgrades": 0, "customized": 0}


class ChinaiState(Rules):
    def __init__(self, master, *, idol=IDOL, history=False):
        if type(history) is not bool or (not history and idol != IDOL):
            raise ValueError("incompatible HIF history or idol")
        super().__init__(master, idol=idol)
        self.history = history
        self._run = {
            "revision": 2 if history else 1, "idol": idol, "account": {}, "facts": {}, "exams": {},
            "day": None, "visit": _visit(), "last_action": -1, "last_event": -1, "last_seen": {},
            "deck": [], "next": 1, "deltas": {}, "started": False, "bound": False, "deck_known": False,
        }

    @property
    def _facts(self):
        return self._run["facts"]

    @property
    def audition_effect(self):
        if "audition_bonus" in self._facts:
            return self._facts["audition_bonus"]
        dear = self._run["account"].get("dearness_level")
        if dear in self.dearness:
            return self.dearness[dear]["AuditionParameterBonusMultiple"]
        return None

    def exam_resources(self, label, produce):
        """Public context for hypothetical rollouts only. Never advance the menu tracker."""
        if label == "r2":
            return {}
        mode = MAIN if label == "r1" else SELECTION
        if produce.get("mode") != mode:
            raise ValueError("exam resources belong to another production")
        facts = self._facts
        dear = self._run["account"].get("dearness_level")
        star_bonus = facts.get("star_permil")
        if star_bonus is None and dear in self.dearness:
            _, effects = self._supports(produce, False)
            effects.update(self.dearness[dear])
            effects.update(self.rank_effects(self._run["account"].get("level_limit_rank"),
                                             self._run["account"].get("potential_rank")))
            star_bonus = effects["StarPermilUp"]
        if star_bonus is None and not self.history and produce.get("star_permil") is not None:
            star_bonus = produce["star_permil"] - 1000
        data = dict(params=axes(produce.get("params"), "params"),
                    growth=axes(produce.get("growth_permil"), "growth_permil", 1000),
                    star_permil=number(star_bonus, "star_permil"),
                    limit=number(produce.get("param_cap"), "param_cap", 1))
        if mode == SELECTION:
            return data
        supports, _ = self._supports(produce, False)
        items = _ids(produce.get("items"), "items")
        ordinary = list(dict.fromkeys([*facts.get("items", ()), *(i for i in items if i.startswith("pitem_"))]))
        custom = [i for i in items if i.startswith("customize_pitem-")] or facts.get("citems")
        data.update(idol=self.idol_id, produce_id=mode, star=number(produce.get("star"), "star"),
                    pp=number(produce.get("produce_point"), "pp"), audition_bonus=number(self.audition_effect, "audition_bonus"),
                    drink_limit=number(produce.get("drink_capacity"), "drink_capacity", 1),
                    supports=supports, items=[dict(id=i) for i in ordinary], citems=_ids(custom, "citems"),
                    memory_enchants=_ids(facts.get("memory_enchants"), "memory_enchants"),
                    deck=self._deck(produce, False, self._run["account"].get("level_limit_rank")),
                    excluded=_ids(facts.get("excluded", produce.get("excluded")), "excluded"),
                    wappen=number(facts.get("wappen"), "wappen", 0, 20))
        return data

    @property
    def start_enchants(self):
        """Hiro applies the outer skill triggers once per new exam, never on a restore."""
        if "memory_enchants" in self._facts:
            return tuple(self._facts["memory_enchants"])
        return None

    @property
    def needs_story_review(self):
        return not self._run["deck_known"] and bool(self._run["deltas"].get("pending_story_review"))

    def export_state(self):
        return deepcopy(self._run)

    def resume_customization(self, seq, deck, args):
        """Recover the exact pre-edit handles for a single, now settled interval charge."""
        run = self._run
        if (run["last_action"] != seq or run["last_event"] != seq
                or run["last_seen"] != {"action/UNMODELED_CHANGE/": 1}):
            return False
        target = self._target(args)
        if (target is None or target["up"] != args["upgrade"]
                or ("customized" in args and bool(target["cz"]) != args["customized"])):
            return False
        # A full shelf snapshot carries the previous deck but no instance
        # numbers. Don't reassign one twin or lose an earlier customization.
        before = self._attach_branches([dict(row) for row in deck], lost=False)
        if _signatures(self.card(row) for row in before) != _signatures(run["deck"]):
            return False
        run["deck_known"] = True
        return True

    def restore_state(self, data):
        if (not isinstance(data, Mapping) or type(data.get("revision")) is not int
                or data["revision"] != self._run["revision"] or data.get("idol") != self.idol_id):
            raise ValueError("incompatible chinai77 state")
        if set(data) != self._run.keys() or set(data["facts"]) - _FACTS or set(data["account"]) - _ACCOUNT:
            raise ValueError("incomplete or unknown chinai77 state fields")
        if len({c["n"] for c in data["deck"]}) != len(data["deck"]):
            raise ValueError("ambiguous stored deck instances")
        if self.history:
            from .hif_history import validate_results

            validate_results(data["exams"], self.thresholds, data["facts"].get("star_permil"))
        self._run = deepcopy(dict(data))

    @staticmethod
    def visible_account(texts):
        """Parse only explicit labels. Values in isolated OCR boxes are not ranks."""
        if isinstance(texts, str):
            texts = [texts]
        result = {}
        for raw in texts:
            line = text_key(_get(raw, "text", raw))
            for key, label, top in (("dearness_level", "親愛度", 37), ("level_limit_rank", "特訓", 6), ("potential_rank", "才能開花", 4)):
                match = re.fullmatch(label + r"(?:[:：]|Lv\.?)?(\d{1,2})(?:/\d{1,2}|段階)?", line, re.I)
                if match:
                    value = number(int(match[1]), key, 0, top)
                    if result.setdefault(key, value) != value:
                        raise ValueError(f"conflicting {key}")
        return result

    def update(self, **facts):
        """Supply *observed* facts. Rates are bonuses in permille, not full multipliers."""
        if unknown := facts.keys() - _FACTS - _ACCOUNT:
            raise ValueError(f"unknown chinai77 fields {sorted(unknown)}")
        for key, value in facts.items():
            dst = self._run["account"] if key in _ACCOUNT else self._facts
            if value is None:
                dst.pop(key, None)
            elif key == "visit":
                self._run["visit"].update({k: deepcopy(v) for k, v in value.items() if k in (*_visit(), "attr", "option")})
            elif key == "growth_panel":
                dst.setdefault(key, {}).update({k: v for k, v in value.items() if k in (PANEL + "04", PANEL + "06")})
            elif key == "memory_cards":
                dst[key] = {str(phase): [self.card(c) for c in cards] for phase, cards in value.items() if str(phase) in {"1", "2"}}
            elif key == "supports":
                dst[key] = [_support(row) for row in value]
            else:
                dst[key] = deepcopy(value)
            self._run["deltas"].pop(key, None)

    def bind_formation(self, formation, *, account=None, memories=None):
        """Accept Hiro's plan plus selected, detailed inventory records or a complete loadout."""
        idol = formation.get("idol") or {}
        role = idol if isinstance(idol, str) else idol.get("idol_card_id") or idol.get("id")
        if role and role != self.idol_id:
            raise ValueError("formation idol mismatch")
        if role == self.idol_id:
            self._run["bound"] = True
        for src in (idol, formation.get("account"), account):
            if isinstance(src, Mapping):
                self.update(**{k: v for k, v in src.items() if k in _ACCOUNT and v is not None})
                self.update(**{k: src[k] for k in ("sp_rate", "star_permil", "audition_bonus", "idol_customize") if k in src})
        support = formation.get("support") or {}
        team = formation.get("supports") or list(support.get("own") or ())
        if not formation.get("supports") and support.get("rental") and not support.get("rental_estimated"):
            team.append(support["rental"])
        if team:
            self.update(supports=team)
        selected = formation.get("memories")
        if selected is None:
            selected = (formation.get("memory") or {}).get("chosen")
        if isinstance(memories, Mapping):
            memories = memories.get("memories", memories.get("entries", memories))
            if isinstance(memories, Mapping):
                memories = [dict(detail, id=key) for key, detail in memories.items()]
        if selected is None:
            selected = memories
        if selected is None:
            return
        cards = {"1": [], "2": []}
        seen = set()
        abilities = []
        known_abilities = True
        for pick in selected:
            if not pick:
                continue
            row = pick
            if memories and pick.get("id"):
                matches = [r for r in memories if r.get("id") == pick["id"]]
                if len(matches) > 1:
                    raise ValueError("memory identity ambiguous")
                if matches:
                    row = {**pick, **matches[0]}
            if row.get("ability_truncated") or (row.get("abilities") is None and not row.get("ability")):
                known_abilities = False
            else:
                abilities.extend(row.get("abilities") or ())
                if row.get("ability"):
                    abilities.append(row["ability"])
            card = row.get("produce_card") or row.get("card") or row
            cid = card.get("card_id") or card.get("id")
            if pick.get("card_id") and pick["card_id"] != cid:
                raise ValueError("memory card mismatch")
            if cid in seen:
                continue
            seen.add(cid)
            phase = row.get("produce_card_phase_type") or {"start": 1, "mid": 2}.get(row.get("timing"))
            if phase not in (1, 2):
                raise ValueError("memory timing unknown")
            lacks_branch = row.get("customized") is True or ("customized" in row and row["customized"] is None)
            if lacks_branch and not any(card.get(k) for k in ("cz", "customize", "customizes")):
                # Do not block main merely because an already-received card had no recorded branch.
                cards.pop(str(phase), None)
            elif str(phase) in cards:
                cards[str(phase)].append(self.card(card))
        self.update(memory_cards=cards)
        self.update(memory_enchants=None)
        if known_abilities:
            self.update(memory_enchants=self.memory_enchants(abilities))

    def note_exam(self, label, *, score, rank, drinks=None, star_gain=None, failed=False):
        if self.history:
            from .hif_history import note_result

            records = self._run["exams"]
            first = label not in records
            new_stock = _ids(drinks, "r1.drinks") if first and label == "r1" and drinks is not None and not failed else None
            note_result(records, self.thresholds, self._facts.get("star_permil"), label,
                        score=score, rank=rank, failed=failed, star_gain=star_gain)
            if new_stock is not None:
                self.update(drinks=new_stock)
            return
        if label in ("qualify-3", "r2"):
            return  # No following policy menu consumes the final score.
        if label not in _EXAMS:
            raise ValueError(f"unknown exam {label}")
        mode, key = _EXAMS[label]
        record = {"score": number(score, "score"), "rank": number(rank, "rank", 1), "threshold": self.thresholds[mode, "Audition" + key.capitalize()]}
        if drinks is not None and label == "r1" and (record != self._run["exams"].get(label) or "drinks" not in self._facts):
            self.update(drinks=_ids(drinks, "r1.drinks"))
        self._run["exams"][label] = record

    def bind_finals(self, facts):
        """Only a freshly selected memory. Do not copy a previous qualifier's ledger."""
        if self._run["started"] or self._run["day"] is not None:
            raise ValueError("final already in progress")
        # Rule 77 ps.sim.SELECTION_DAYS offers 相談 on days 1/5/12/16/19.
        # _do_shop clears "used" after refreshing. The pinned catalogue's
        # only ShopRerollCountUp comes from the dearness skill. Keep the
        # whole upper bound when no remaining count was read.
        maximum = max(effects["ShopRerollCountUp"] for effects in self.dearness.values())
        remaining = number(facts.get("shop_refresh", 0), "shop.refresh", 0, maximum)
        self.update(**facts)
        self._run["bound"] = True
        self._run["deltas"]["selection_service_limit"] = 5 + maximum - remaining

    def _auditions(self, mode, day):
        result = {}
        for label, (prod, key) in _EXAMS.items():
            if prod != mode or day < {"qualify-1": 7, "qualify-2": 13, "r1": 8}[label]:
                continue
            record = self._run["exams"].get(label)
            if not record:
                if label == "qualify-1" and day >= 13 and self._run["exams"].get("qualify-2"):
                    continue  # only latest visible result is encoded
                raise ValueError(f"{label} actual score/rank unknown")
            result[key] = dict(record)
        return result

    def _day(self, mode, day):
        if self._run["day"] != [mode, day]:
            self._run["day"] = [mode, day]
            self._run["deltas"].pop("screen_header", None)
            self._run["deltas"].pop("excluded_result", None)
            if self._run["started"]:
                self._run["visit"] = _visit()
                self._facts.pop("cz_discount_now", None)

    def _bump(self, key, delta):
        if key in self._facts:
            self._facts[key] += delta
            if key == "wappen":
                self._facts[key] = min(self._facts[key], 20)
        else:
            ds = self._run["deltas"]
            ds[key] = ds.get(key, 0) + delta

    def _target(self, args):
        deck = self._run["deck"]
        if "instance" in args:
            return next((c for c in deck if c["n"] == args["instance"] and c["id"] == args.get("card_id")), None)
        index = args.get("deck_index", args.get("card_index"))
        if isinstance(index, int) and 0 <= index < len(deck) and deck[index]["id"] == args.get("card_id"):
            return deck[index]
        matches = [c for c in deck if c["id"] == args.get("card_id") and c["up"] == args.get("upgrade", c["up"])]
        if len(matches) == 1:
            return matches[0]
        return None

    def _apply_card(self, kind, args, *, observed_upgrade=False):
        """Keep handles stable across UI reordering. Unresolved edits require a fresh deck review."""
        edit = kind in {"CARD_DELETE", "CARD_CHANGE", "CARD_UPGRADE", "CARD_CUSTOMIZE"}
        if not self._run["deck_known"]:
            # A silent story can grant a card. A later shop edit of a
            # different ID does not change an already observed branch.
            pending = self._run["deltas"]
            if edit and pending.get("pending_story_review"):
                target = args.get("remove_card_id" if kind == "CARD_CHANGE" else "card_id")
                if target:
                    pending.setdefault("story_edits", {})[target] = True
                else:
                    pending.pop("pending_story_review", None)
            return
        deck = self._run["deck"]
        if edit:
            target = args
            if kind == "CARD_CHANGE":
                target = {"card_id": args.get("remove_card_id"), "upgrade": args.get("remove_upgrade")}
            card = self._target(target)
            if card is None and kind == "CARD_CHANGE" and target["upgrade"] is not None:
                copies = [c for c in deck if (c["id"], c["up"]) == (target["card_id"], target["upgrade"])]
                if copies and all(not c["cz"] for c in copies):
                    card = copies[0]
            if (card is None and observed_upgrade and kind == "CARD_UPGRADE"
                    and not {"instance", "deck_index", "card_index"}.intersection(args)):
                # Hiro loop.events._apply_deck promotes one base copy on an
                # UPGRADE_RESULT. The toast has no physical instance index.
                copies = [c for c in deck if c["id"] == args.get("card_id") and c["up"] == 0]
                if len(copies) > 1 and all(not c["cz"] for c in copies) and self.upgradable(copies[0]):
                    card = copies[0]
            if (card is None and kind == "CARD_DELETE" and args.get("source") == "consult"
                    and args.get("upgrade") in (None, 0) and "instance" not in args):
                copies = [c for c in deck if c["id"] == args.get("card_id")]
                if self.identical_trouble(copies):
                    # Like Hiro's _deck_change, subtract one occurrence. No
                    # physical instance number is asserted by this receipt.
                    card = copies[0]
            if card is None:
                self._run["deck_known"] = False
                return
            if kind in {"CARD_DELETE", "CARD_CHANGE"}:
                deck.remove(card)
            elif kind == "CARD_UPGRADE":
                card["up"] = 1
            else:
                if args.get("service") == "customize" and self.upgradable(card):
                    card["up"] = 1
                levels = dict(card["cz"])
                key = args.get("customize_id")
                levels[key] = levels.get(key, 0) + number(args.get("levels", 1), "customize levels", 1)
                card["cz"] = [list(pair) for pair in levels.items()]
                self.card(card)
        if kind in {"CARD_ACQUIRE", "CARD_CHANGE", "SHOP_BUY"} and args.get("card_id"):
            row = dict(args)
            if (row.get("card_id"), row.get("upgrade")) not in self.cards:
                self._run["deck_known"] = False
                return
            if row.get("memory_effect"):
                for group in self._facts.get("memory_cards", {}).values():
                    for memory in group:
                        if (memory["id"], memory["up"]) == (row["card_id"], row["upgrade"]):
                            row["cz"] = memory["cz"]
            deck.append(dict(self.card(row), n=self._run["next"]))
            self._run["next"] += 1

    def observe_support(self, fields, *, titles=()):
        """Count an identified, unlocked event once. A commu skip or a buff is not evidence."""
        detail = fields.get("produce_step_event_detail_id") or fields.get("detail_id")
        if not detail and titles:
            matches = {self.support_stories.get(text_key(title)) for title in titles if title} - {None}
            if len(matches) == 1:
                detail = matches.pop()
        if not detail:
            sid, n = fields.get("support_card_id"), fields.get("event_number")
            if not sid or type(n) is not int:
                return False
            detail = next((k for k, row in self.support_events.items() if row[:2] == (sid, n)), None)
        if detail not in self.support_events:
            return False
        sid, event, minimum = self.support_events[detail]
        if fields.get("support_card_id", sid) != sid or fields.get("event_number", event) != event:
            return False
        team = {r["id"]: r["level"] for r in self._facts.get("supports", [])}
        if sid not in team or (team[sid] or 0) < minimum:
            return False
        done = self._facts.setdefault("support_fired", {}).setdefault(sid, [])
        if event in done:
            return False
        done.append(event)
        self._run["deltas"].setdefault("support_sources", {})[detail] = "title" if titles else "receipt"
        return True

    def observe_item_icons(self, state, icons):
        """A currently held exclusive reward proves its event, never its acquisition day."""
        if not icons:
            return {}
        support = {s["id"]: s for s in state["supports"]}
        matches = {}
        for detail, (sid, idx, level) in self.support_events.items():
            if sid not in support or support[sid]["level"] < level:
                continue
            for eid in self._by_id("ProduceStepEventDetail", detail)["produceEffectIds"]:
                for reward in self._by_id("ProduceEffect", eid).get("produceRewards", ()):
                    if reward["resourceType"] != "ProduceResourceType_ProduceItem":
                        continue
                    item = self._by_id("ProduceItem", reward["resourceId"])
                    if item.get("originSupportCardId") == sid:
                        matches.setdefault(item["assetId"], []).append((sid, idx, item))
        seen = Counter(asset for asset, _ in icons)
        verified, counters = {}, {}
        prior = self._run["deltas"].get("support_item_icons", {})
        for asset, left in icons:
            candidates = matches.get(asset, [])
            if seen[asset] != 1 or len(candidates) != 1:
                continue
            (sid, idx, item), = candidates
            key = item["id"]
            verified[key] = (sid, idx)
            cap = item.get("fireLimit")
            if not item.get("isExamEffect") and cap and type(left) is int and 0 <= left <= cap:
                if left > prior.get(key, {}).get("left", cap):
                    raise ValueError("support item remaining count increased")
                counters[key] = left
        if not verified:
            return {}
        evidence = self._run["deltas"].setdefault("support_item_icons", {})
        for key, (sid, idx) in verified.items():
            mark = evidence.setdefault(key, dict(support=sid, number=idx, first_seen=[state["produce_id"], state["step"]]))
            if key in counters:
                mark.update(left=counters[key], read_at=[state["produce_id"], state["step"]])
            if key not in {x["id"] for x in state["items"]}:
                state["items"].append(dict(id=key))
            if idx not in support[sid]["fired"]:
                support[sid]["fired"].append(idx)
        self.update(items=[x["id"] for x in state["items"]], support_fired={k: v["fired"] for k, v in support.items()})
        return counters

    def _events(self, events):
        latest = self._run["last_event"]
        # A pre-decision ledger and its later action can share the same seq.
        # Keep the multiplicity at this one boundary rather than retaining the full history.
        previous = Counter(self._run["last_seen"])
        seen = Counter()
        grants = Counter()
        badges = Counter()
        for key, n in previous.items():
            if "/WAPPEN_TRIGGER/" in key:
                badges[latest] += n
            if "/CARD_ACQUIRE/p_card-" in key or "/SHOP_BUY/p_card-" in key:
                grants[latest] += n
        valid = []
        for event in events or ():
            seq = _get(event, "seq")
            origin = _get(event, "origin")
            confirmed = _get(event, "confirmed")
            if not isinstance(seq, int) or seq < latest or confirmed is False:
                continue
            # Hiro emits both the command and its acquisition animation in
            # Step.events, but links the duplicate and drops it in the ledger.
            if (_get(event, "ref") or {}).get("paired") is not None:
                continue
            kind, args = _get(event, "kind"), _get(event, "args", {})
            unknown = kind in {"UNMODELED_CHANGE", "CARD_AUTO_PROCESS"} and "deck" in str(args.get("field", "deck"))
            if not unknown and origin != "action" and (origin not in {"observed", "review"} or not confirmed):
                continue
            if seq > latest:
                latest = seq
                seen.clear()
                previous.clear()
            key = f"{origin}/{kind}/" + str(args.get("card_id") or args.get("drink_id") or args.get("detail_id")
                                         or args.get("pitem_id") or args.get("item_id") or "")
            seen[key] += 1
            if seen[key] <= previous[key]:
                continue
            # Hiro runtime.play._flag_deck_after_commu warns that a support
            # reward can be silent. It never claims a customization changed.
            story = (kind == "UNMODELED_CHANGE" and origin == "inferred" and _get(event, "basis") == "observe_only"
                     and args.get("field") == "produce.deck" and bool(args.get("why")))
            valid.append((seq, kind, args, origin, unknown, story))
        for seq, kind, args, origin, unknown, story in valid:
            deltas = self._run["deltas"]
            observed_upgrade = (kind == "CARD_UPGRADE" and origin == "observed"
                                and not args.get("source") and args.get("upgrade") == 1)
            if unknown:
                if story and self._run["deck_known"]:
                    deltas["pending_story_review"] = True
                    deltas.pop("story_edits", None)
                elif not story:
                    deltas.pop("pending_story_review", None)
                    deltas.pop("story_edits", None)
                self._run["deck_known"] = False
                continue
            self.observe_support(args)
            before = max(badges[seq], grants[seq])
            # The badge gain can be shown on a separate page *after* the
            # grant. Consume the outstanding grant, never count both.
            if kind == "WAPPEN_TRIGGER":
                badges[seq] += 1
                if origin == "observed":
                    deltas["badge_seen"] = True
            elif kind in {"CARD_ACQUIRE", "SHOP_BUY"} and args.get("card_id"):
                grants[seq] += 1
            elif kind == "DECK_REVIEW":
                deltas.pop("unmatched_grants", None)
                if origin == "review" and not args.get("guessed") and not self._run["deck_known"]:
                    self._restore_review(args)
            if kind == "WAPPEN_TRIGGER" and deltas.get("unmatched_grants"):
                deltas["unmatched_grants"] -= 1
            elif max(badges[seq], grants[seq]) > before:
                self._bump("wappen", 1)
                if kind != "WAPPEN_TRIGGER":
                    deltas["unmatched_grants"] = deltas.get("unmatched_grants", 0) + 1
            if kind == "CARD_REROLL":
                self._bump("reroll", -1)
            elif kind == "CARD_EXCLUDE":
                self._bump("exclude", -1)
                self._facts.setdefault("excluded", []).append(args.get("card_id"))
                deltas["excluded_result"] = args.get("card_id")
            elif kind == "CARD_DELETE" and origin == "observed" and not args.get("source"):
                # Hiro reports the exclusion toast as a deletion. If that
                # exact offered card was never in the deck there is no edit.
                cid = deltas.pop("excluded_result", None)
                if cid and cid == args.get("card_id") and not any(c["id"] == cid for c in self._run["deck"]):
                    continue
            elif kind == "CARD_UPGRADE" and origin == "observed" and not args.get("source"):
                # Result toasts show the upgraded card. Hiro's deck reducer
                # promotes an unenhanced copy; never target a different +.
                args = dict(args, upgrade=0)
            elif kind == "CARD_DELETE" and args.get("source") == "consult":
                self._bump("delete_count", 1)
            elif kind == "CARD_UPGRADE" and args.get("source") == "consult":
                self._bump("upgrade_count", 1)
            elif kind == "CARD_CUSTOMIZE":
                target = self._target(args)
                if target is not None and target["n"] not in self._run["visit"]["cards"]:
                    self._run["visit"]["cards"].append(target["n"])
                    self._run["visit"]["customized"] += 1
            elif (kind == "SHOP_BUY" and args.get("source") == "interval" and args.get("drink_id")
                  and isinstance(self._facts.get("drinks"), list)):
                self._facts["drinks"].append(args["drink_id"])
            elif kind in {"PITEM_ACQUIRE", "PITEM_CUSTOMIZE"}:
                self._item_receipt(kind, args, seq, origin)
            self._apply_card(kind, args, observed_upgrade=observed_upgrade)
        self._run["last_event"] = latest
        self._run["last_seen"] = dict(previous | seen)

    def _item_receipt(self, kind, args, seq, origin):
        """Use Hiro's identity and replacement rules, including pitem_id(s)."""
        from types import SimpleNamespace

        from agent.live_decision.hiro_runtime import hiro_module

        items = [*self._facts.get("items", ()), *self._facts.get("citems", ())]
        state = SimpleNamespace(produce={"items": items}, sources={})
        event = SimpleNamespace(kind=kind, args=args, origin=origin, seq=seq)
        hiro_module("loop.events")._apply_items(state, event)
        current = state.produce["items"]
        if current != items:
            self.update(items=[k for k in current if not k.startswith("customize_pitem-")],
                        citems=[k for k in current if k.startswith("customize_pitem-")])

    def observe(self, step, *, interval=False):
        """Consume a successful Hiro trace once. Event.seq shares the observation clock."""
        seq = number(_get(step, "seq"), "trace seq")
        state = _get(step, "state")
        p = _get(state, "produce") or {}
        page = _get(_get(_get(step, "observation"), "page"), "name") or _get(_get(state, "page"), "name")
        if seq <= self._run["last_action"]:
            return
        for obs in (*(_get(step, "observations_before") or ()), _get(step, "observation"),
                    *(_get(step, "observations_after") or ())):
            fields = _get(obs, "fields") or {}
            if _get(_get(obs, "page"), "name") in {"commu", "ACQUIRE", "EVENT_CHOICE", "SUPPORT_EVENT"}:
                self.observe_support(fields)
        if p.get("mode") in {SELECTION, MAIN} and p.get("step"):
            self._day(p["mode"], 8 if interval or page == "HIF_ROUND_INTERVAL" else p["step"])
        execution = _get(step, "execution")
        events = _get(step, "events", [])
        # The reducer may correct a displayed memory acquisition to an upgrade.
        applied = _get(_get(step, "state_after"), "ledger", [])
        corrected = {_get(e, "args", {}).get("card_id") for e in applied
                     if _get(e, "kind") == "CARD_UPGRADE" and _get(e, "args", {}).get("source") == "memory" and _get(e, "seq") == seq}
        if corrected:
            events = [e for e in events if not (_get(e, "kind") == "CARD_ACQUIRE" and _get(e, "args", {}).get("memory_effect")
                                                 and _get(e, "args", {}).get("card_id") in corrected)]
        if execution is not None and not _get(execution, "ok"):
            # The interval executor can submit a paid edit but fail to read
            # the new balance. Keep its uncertainty marker across a restart,
            # never the unconfirmed purchase or a predicted deck mutation.
            events = [e for e in events if _get(e, "origin") != "action" or (
                page == "HIF_ROUND_INTERVAL" and _get(e, "seq") == seq and _get(e, "kind") == "UNMODELED_CHANGE"
                and (_get(e, "args") or {}).get("field") == "produce.deck")]
        action = _get(execution, "action") or _get(_get(step, "decision"), "action")
        kind, args = _get(action, "kind"), _get(action, "args", {})
        if _get(execution, "ok") and args.get("instance") is not None:
            events = [
                {"seq": _get(e, "seq"), "kind": "CARD_CUSTOMIZE", "origin": "action", "args": {**_get(e, "args", {}), **args}}
                if _get(e, "kind") == "CARD_CUSTOMIZE" and _get(e, "origin") == "action" and _get(e, "confirmed") is not False else e for e in events
            ]
        self._events(events)
        self._run["last_action"] = seq
        if not _get(execution, "ok"):
            return
        # Hiro rebuilds EventSelect on dispatch. The proposal alone proves no edit.
        plan = _get(_get(_get(step, "decision"), "action"), "args") or {}
        if (page == "EVENT_CHOICE" and kind == "EventSelect" and plan.get("chinai_change_review")
                and plan.get("select") == args.get("select") and self._run["deck_known"]
                and not any(_get(e, "kind") == "CARD_CHANGE" for e in events)):
            self._run["deck_known"] = False
            self._run["deltas"]["pending_story_review"] = True
            self._run["deltas"].pop("story_edits", None)
        if interval and page == "PDRINK_MAX" and kind == "DiscardDrink":
            self._interval_drinks(_get(state, "page_fields", {}), args, p.get("drink_capacity"))
        visit = self._run["visit"]
        if kind == "ProduceNext":
            if args.get("attr") in AXES:
                visit["attr"] = args["attr"]
            if args.get("option") in {"gift", "outing", "class", "training", "shop", "special_guidance", "rest"}:
                visit["option"] = args["option"]
        elif page in {"SELECT_CARD", "SKILL_CARD_CHANGE_1"} and kind in {"Reroll", "ExcludeCard"}:
            visit["rolls"] += 1
        elif page in {"SELECT_CARD", "SKILL_CARD_CHANGE_1"} and kind in {"ActivateEffect", "ChangeCard"}:
            visit["rolls"] = 0
        elif kind == "Reroll" and page in {"CONSULT", "HIF_ROUND_INTERVAL"}:
            if page == "CONSULT" and self._facts.get("shop_refresh", 0) > 0:
                self._bump("shop_refresh", -1)
            self._run["visit"] = dict(_visit(), rolls=visit["rolls"] + 1)
        elif kind in ("ShopUpgradeCard", "IntervalUpgradeCard"):
            if kind == "IntervalUpgradeCard":
                visit["upgrades"] += 1
            elif not any(_get(e, "kind") == "CARD_UPGRADE" and _get(e, "args", {}).get("source") == "consult" for e in events):
                self._bump("upgrade_count", 1)
            if not any(_get(e, "kind") == "CARD_UPGRADE" for e in events):
                self._apply_card("CARD_UPGRADE", args)
        elif (kind == "CustomizeCard" or (kind == "IntervalBuy" and args.get("service") == "customize")) and not any(
                _get(e, "kind") == "CARD_CUSTOMIZE" for e in events):
            target = self._target(args)
            if target and target["n"] not in visit["cards"]:
                visit["cards"].append(target["n"])
                visit["customized"] += 1
            self._apply_card("CARD_CUSTOMIZE", args)

    def _interval_drinks(self, fields, args, capacity):
        # A nested overflow step is newer than the purchase which triggered it.
        # Reconstruct the bag from the visible rows and actual selected indices.
        held = overflow_rows(fields, self._facts.get("drinks"), capacity)
        incoming = fields.get("incomings")
        if incoming is None:
            incoming = [fields["incoming"]] if fields.get("incoming") else []
        # Unknown overrides the stale pre-exam inventory until a fresh read.
        self._facts["drinks"] = None
        if not held:
            return
        owned = {row["index"]: row["drink_id"] for row in held}
        if len(owned) != len(held):
            return
        if args.get("receive"):
            discard = args.get("discard", [])
            if len(set(discard)) != len(discard) or not set(discard) <= owned.keys():
                return
            for idx in discard:
                owned.pop(idx)
            take = args.get("receive_indexes")
            if take is None:
                if len(incoming) != 1:
                    return
                received = [incoming[0]["drink_id"]]
            else:
                by_slot = {row["index"]: row["drink_id"] for row in incoming}
                if (not take or len(set(take)) != len(take) or len(by_slot) != len(incoming)
                        or not set(take) <= by_slot.keys()):
                    return
                received = [by_slot[i] for i in take]
        else:
            received = []
        self.update(drinks=_ids([*owned.values(), *received], "interval drinks"))

    def begin_trace(self):
        """Call only when the owner starts a new sequence of Step.seq values."""
        self._run.update(last_action=-1, last_event=-1, last_seen={})
        self._run["deltas"].pop("unmatched_grants", None)
        self._run["deltas"].pop("pending_story_review", None)
        self._run["deltas"].pop("story_edits", None)
        self._run["deltas"].pop("screen_header", None)
        self._run["deltas"].pop("excluded_result", None)

    def _supports(self, p, opening):
        team = self._facts.get("supports", [])
        if p.get("supports"):
            levels = {c["id"]: c["level"] for c in team}
            observed = [_support(raw) for raw in p["supports"]]
            if len(observed) < 6 and len(levels) == 6 and all(c["id"] in levels for c in observed):
                for c in observed:
                    if c["level"] is not None and levels[c["id"]] != c["level"]:
                        raise ValueError("support level conflicts with confirmed formation")
            else:
                team = observed
            for card in team:
                if card["level"] is None:
                    card["level"] = levels.get(card["id"])
        if len(team) != 6 or len({r["id"] for r in team}) != 6:
            raise ValueError("six distinct confirmed support cards required")
        fired = self._facts.get("support_fired", {})
        facts, effects = [], Counter()
        for row in team:
            sid, level = row["id"], number(row["level"], "support.level", 1, 60)
            permil, bonus = self.support(sid, level)
            effects.update(bonus)
            if sid not in fired and not opening and not self._run["started"]:
                raise ValueError(f"support_fired missing for {sid}")
            done = list(fired.get(sid, ()))
            possible = {n for key, n, minimum in self.support_events.values() if key == sid and minimum <= level}
            if len(set(done)) != len(done) or set(done) - possible:
                raise ValueError(f"support_fired inconsistent for {sid}")
            facts.append({"id": sid, "level": level, "permil": permil, "fired": done})
        return facts, effects

    def _recognize_rewards(self, supports, deck, items, fired):
        """Only a unique support reward identifies an event. Never infer one from a stat jump."""
        active = {c["id"]: c["level"] for c in supports}
        rewards = {}
        for detail, (sid, n, level) in self.support_events.items():
            if sid not in active or level > active[sid]:
                continue
            for effect_id in self._by_id("ProduceStepEventDetail", detail)["produceEffectIds"]:
                for r in self._by_id("ProduceEffect", effect_id).get("produceRewards", ()):
                    cid = r["resourceId"]
                    if "-sup-" in cid or r["resourceType"] == "ProduceResourceType_ProduceItem":
                        rewards.setdefault(cid, set()).add((sid, n))
        for key in [c["id"] for c in deck] + items:
            if len(rewards.get(key, ())) == 1:
                sid, n = next(iter(rewards[key]))
                if n not in fired.setdefault(sid, []):
                    fired[sid].append(n)
        for sup in supports:
            sup["fired"] = list(fired.get(sup["id"], ()))

    def _restore_review(self, args):
        """Rebind a complete Hiro review even when another menu field is unavailable."""
        rows = args.get("deck")
        if not rows or len(rows) != args.get("deck_size"):
            return
        try:
            deck = self._deck(args, False, None, reviewed=True)
        except ValueError:
            # Keep the unknown branch for partial readings or ambiguous copies.
            return
        self._run.update(deck=deck, next=max(self._run["next"], max(c["n"] for c in deck) + 1), deck_known=True)
        self._run["deltas"].pop("pending_story_review", None)
        self._run["deltas"].pop("story_edits", None)

    def _screen_header(self, state, p, page):
        """Use Hiro's same-day header on its child menus, never a predicted total."""
        sources = _get(state, "sources") or {}
        status = _get(state, "field_status") or {}
        seq = _get(state, "seq")
        seen = self._run["deltas"].setdefault("screen_header", {})
        actual = set()
        for field in ("star", "drinks", "produce_point"):
            path = f"produce.{field}"
            source = sources.get(path)
            stamp = _get(source, "seq")
            value = p.get(field)
            if (value is None or _get(source, "origin") != "screen" or type(stamp) is not int
                    or status.get(path) in {"predicted", "unknown"}):
                seen.pop(field, None)
                continue
            if stamp == seq:
                seen[field] = [stamp, deepcopy(value)]
                actual.add(path)
            elif (page != "ACTION_SELECT" and type(seq) is int and stamp < seq
                  and seen.get(field) == [stamp, value]):
                actual.add(path)
            else:
                seen.pop(field, None)
        return actual

    @staticmethod
    def dialog_rows(page, pf, p):
        """A full, unambiguous Hiro grid, including any new trouble cards."""
        if page not in {"SKILL_CARD_CHANGE_2", "SKILL_CARD_REMOVAL", "SKILL_CARD_ENHANCE"}:
            return None
        rows = pf.get("cards")
        if not rows or pf.get("deck_complete") is not True:
            return None
        # Hiro also marks the one-screen shortcut complete when a swipe
        # failed to find a second page. Do not turn that into a shorter deck.
        if (pf.get("deck_screens") or 1) <= 1 and len(rows) != p.get("deck_size"):
            return None
        if any(not r.get("card_id") or type(r.get("upgrade")) is not int
               or type(r.get("customized")) is not bool for r in rows):
            return None
        return rows

    def _dialog_deck(self, page, pf, p):
        """Hiro's stitched full deck supersedes its earlier, inferred card list."""
        rows = self.dialog_rows(page, pf, p)
        if not rows:
            return False
        p.update(deck=self.confirmed_deck(rows, reviewed=True), deck_size=len(rows))
        self._restore_review(p)
        return True

    def confirmed_deck(self, rows, *, reviewed=False):
        """Restore a lost branch only for a single, currently customized copy.

        Hiro's reviewed deck keeps the badge but can omit the customization ID.
        A receipt for the current deck supersedes the entry memory. Never reuse
        a single receipt for multiple copies or for a deck invalidated by an edit.
        """
        deck = [dict(row if isinstance(row, Mapping) else vars(row)) for row in rows]
        known = self._run["deck_known"]
        lost = not known and bool(self._run["deck"])
        if lost and not reviewed:
            return deck
        return self._attach_branches(deck, lost=lost)

    def _attach_branches(self, deck, *, lost):
        standalone = "selection_service_limit" in self._run["deltas"]
        mode, day = self._run["day"] or (MAIN if standalone else SELECTION, 1)
        memories = self._facts.get("memory_cards", {})
        phases = ("1",) if mode == SELECTION and day < 7 else ("1", "2")
        sources = [card for phase in phases for card in memories.get(phase, ())]
        active = [row for row in deck if not row.get("deleted") and row.get("customized")]
        copies = Counter((c.get("card_id"), c.get("upgrade")) for c in active)
        for row in active:
            key = row.get("card_id"), row.get("upgrade")
            if copies[key] != 1 or any(row.get(k) for k in ("customize", "customizes", "cz")):
                continue
            matches = [c for c in self._run["deck"] if (c["id"], c["up"]) == key]
            if lost and key[0] in self._run["deltas"].get("story_edits", {}):
                continue
            if lost and any(c["id"] == key[0] for c in self._run["deck"]):
                # A new mid-term memory may appear after an unmodelled story
                # event. Only a fresh, unique badge after a story-only gap
                # can reattach an existing receipt, never an unresolved edit.
                if not self._run["deltas"].get("pending_story_review") or len(matches) != 1:
                    continue
            if not matches:
                matches = [c for c in sources if (c["id"], c["up"]) == key]
                if len(matches) != 1:
                    continue
            details = [c["cz"] for c in matches if c["cz"]]
            if len(details) == 1:
                row["customize"] = deepcopy(details[0])
        return deck

    def _deck(self, p, opening, rank, *, reviewed=False):
        raw = p.get("deck")
        memories = self._facts.get("memory_cards", {})
        initial = None
        if self.history and opening and not self._run["started"]:
            if "1" not in memories:
                raise ValueError("start-phase gifts unknown")
            initial = [*self.initial_deck, *self.own_cards(rank), *memories["1"]]
        if raw is None and self._run["deck_known"]:
            raw = self._run["deck"]
        if not raw:
            if not opening or "1" not in memories:
                raise ValueError("deck unknown")
            if self.history and initial is None:
                raise ValueError("cannot reconstruct a changed deck from the opening")
            raw = initial if self.history else [*self.initial_deck, self.own_card(rank), *memories["1"]]
        old = self._run["deck"]
        current = [self.card(row) for row in self.confirmed_deck(raw, reviewed=reviewed) if not row.get("deleted")]
        if not current:
            raise ValueError("empty deck")
        if initial is not None and _signatures(current) != _signatures(initial):
            raise ValueError("opening deck conflicts with the confirmed idol and gifts")
        if p.get("deck_size") is not None and p["deck_size"] != len(current):
            raise ValueError("deck size mismatch")
        ids = self._facts.get("deck_instances")
        if ids is None and all(_get(row, "n") is not None for row in raw):
            ids = [_get(row, "n") for row in raw if not _get(row, "deleted")]
        if ids is not None:
            if len(ids) != len(current) or len(set(ids)) != len(ids):
                raise ValueError("deck_instances inconsistent")
            for card, n in zip(current, ids, strict=True):
                card["n"] = number(n, "deck.n", 1)
        else:
            # Preserve full signatures through reordering first. Only then pair a changed
            # card with an unambiguous predecessor. Identical copies keep separate handles.
            remaining = list(old)
            for exact in (True, False):
                for c in current:
                    if "n" in c:
                        continue
                    matches = [prev for prev in remaining if prev["id"] == c["id"]
                               and (not exact or (prev["up"] == c["up"] and dict(prev["cz"]) == dict(c["cz"])))]
                    if not matches:
                        continue
                    if not exact and len(matches) != 1:
                        raise ValueError(f"ambiguous changed instances for {c['id']}")
                    c["n"] = matches[0]["n"]
                    remaining.remove(matches[0])
            next_id = self._run["next"]
            for card in current:
                if "n" not in card:
                    card["n"] = next_id
                    next_id += 1
        return current

    def _counter(self, key, p, field, default=None):
        value = self._facts.get(key)
        if value is None:
            deltas = self._run["deltas"]
            if key in {"upgrade_count", "delete_count"} and "selection_service_limit" in deltas and field not in p:
                # Keep every compatible count out of the receipt. Only the
                # policy may compare these, with the actual post-start deltas.
                return tuple(n + deltas.get(key, 0) for n in range(deltas["selection_service_limit"] + 1))
            value = p.get(field, default)
            if value is not None and field not in p:
                value += self._run["deltas"].get(key, 0)
        return number(value, key)

    def build(self, state, *, stage: str, page: str) -> dict:
        p = _produce(state)
        mode = p.get("mode")
        if stage not in ("selection", "main", "interval") or mode != (SELECTION if stage == "selection" else MAIN):
            raise ValueError("produce mode/stage mismatch")
        if (p.get("idol_card_id") or (self.idol_id if self._run["bound"] else None)) != self.idol_id:
            raise ValueError("HIF idol does not match the policy")
        day = number(p.get("step"), "step", 1, 20 if mode == SELECTION else 9)
        if stage == "interval":
            if page not in ("HIF_ROUND_INTERVAL", "PDRINK_MAX") or day not in (6, 7, 8):
                raise ValueError("interval outside R1/R2")
            day = 8
        elif mode == MAIN and day == 8:
            raise ValueError("interval stage required")
        pf = {k: v for k, v in (_get(state, "page_fields") or {}).items() if v is not None}
        if _get(state, "pending_page") or pf.get("complete") is False:
            raise ValueError("page incomplete")
        status = _get(state, "field_status") or {}
        pending = {k for k in _get(state, "pending_review") or () if status.get(k) not in {"verified", "observed"}}
        self._day(mode, day)
        self._events(_get(state, "ledger"))
        header_reads = self._screen_header(state, p, page)
        dialog_deck = self._dialog_deck(page, pf, p)
        if status.get("produce.wappen_left") in {"verified", "observed"}:
            # The icon already accounts for all grants visible before this menu,
            # even when a different field makes the policy defer to Hiro.
            self.update(wappen=20 - number(p.get("wappen_left"), "wappen_left", 0, 20))
            self._run["deltas"].pop("unmatched_grants", None)
            self._run["deltas"]["badge_seen"] = True
        opening = mode == SELECTION and day == 1 and page == "ACTION_SELECT"
        predicted_deck = False
        for path in pending | {k for k, v in status.items() if v in {"unknown", "pending", "predicted"}}:
            if not path.startswith("produce."):
                continue
            field = path.split(".")[1]
            if field in {"drinks", "stamina", "max_stamina", "produce_point", "drink_capacity"} and pf.get(field) is not None:
                continue
            if path in header_reads or (dialog_deck and path in {"produce.deck", "produce.deck_size"}):
                continue
            if path == "produce.items" and status.get(path) == "predicted" and path not in pending:
                receipts = [*self._facts.get("items", ()), *self._facts.get("citems", ())]
                if opening and (potential := self._run["account"].get("potential_rank")) is not None:
                    receipts = list(dict.fromkeys([self.own_item(potential), *receipts]))
                # Hiro's _apply_items only records acquisitions and pouch
                # changes. WAPPEN_TRIGGER and the HUD count also prove the
                # badge even if its acquisition was outside this segment.
                predicted = Counter(p.get("items") or [])
                # Hiro can skip a silent support reward in its action-only ledger.
                # Require a separately recognized, unique icon on this trace.
                for key in self._run["deltas"].get("support_item_icons", {}):
                    if not predicted[key] and key in receipts:
                        predicted[key] = 1
                if (not predicted[_BADGE] and _BADGE in receipts
                        and self._run["deltas"].get("badge_seen")):
                    predicted[_BADGE] = 1
                # Finals start a new Hiro item ledger seeded with the idol
                # item. A screen acquisition after R1 adds the prize, not a
                # fresh inventory. Keep the qualifier's confirmed pouch in
                # this comparison only, never supersede a different pouch.
                pouches = self._facts.get("citems") or []
                source = (_get(state, "sources") or {}).get(path)
                if (stage == "interval" and "r1" in self._run["exams"]
                        and _get(source, "origin") == "screen" and len(pouches) == 1
                        and not any(key.startswith("customize_pitem-") for key in predicted)):
                    predicted.update(pouches)
                if receipts and predicted == Counter(receipts):
                    continue
            if field == "drinks" and stage == "interval" and "drinks" in self._facts:
                continue
            if status.get(path) == "predicted" and path not in pending and self._run["deck_known"]:
                # Hiro's CARD_CUSTOMIZE predicts a per-row flag, not the
                # whole deck. Require the actual edited row and compare all
                # forms and branches with the independent receipts below.
                flag = re.fullmatch(r"produce\.deck\.(\d+)\.customized", path)
                if flag:
                    index = int(flag[1])
                    rows = p.get("deck") or ()
                    if index >= len(rows) or not (rows[index].get("customized") and rows[index].get("customize")):
                        raise ValueError(f"unverified {path}")
                if path == "produce.deck" or flag:
                    predicted_deck = True
                    continue
            if field in {"deck", "items", "params", "growth_permil", "step", "star", "drinks", "stamina", "max_stamina", "produce_point"}:
                raise ValueError(f"unverified {path}")
            p.pop(field, None)
        account, facts = self._run["account"], self._facts
        rank = account.get("level_limit_rank")
        potential = account.get("potential_rank")
        if rank is not None:
            number(rank, "level_limit_rank", 0, self.max_rank)
        if potential is not None:
            number(potential, "potential_rank", 0, 4)
        panels = account.get("growth_panel", {})
        supports, effects = self._supports(p, opening)
        settings = self._by_id("Produce", mode)
        limits = self._by_id("ProduceSetting", settings["produceSettingId"])
        capacity = pf.get("drink_capacity", p.get("drink_capacity"))
        dear = account.get("dearness_level")
        if dear is None and capacity is not None:
            matches = [lv for lv, bonus in self.dearness.items()
                       if limits["produceDrinkPossessLimit"] + bonus["ProduceDrinkPossessLimitUp"] == capacity]
            if len(matches) == 1:
                dear = matches[0]
        if dear is not None:
            if dear not in self.dearness:
                raise ValueError("dearness_level unknown")
            effects.update(self.dearness[dear])
            derived = limits["produceDrinkPossessLimit"] + effects["ProduceDrinkPossessLimitUp"]
            if capacity is not None and derived != capacity:
                raise ValueError("drink_capacity conflicts with dearness")
            capacity = derived
        capacity = number(capacity, "drink_capacity", 1, limits["produceDrinkPossessMaxLimit"])
        effects.update(self.rank_effects(rank, potential))
        if "sp_rate" in facts:
            rates = axes(facts["sp_rate"], "sp_rate")
        else:
            if rank is None or PANEL + "04" not in panels:
                raise ValueError("sp_rate requires actual level_limit_rank and growth_panel.04")
            effects.update(self.panel("04", panels[PANEL + "04"]))
            rates = {axis: effects["LessonSpChangeRatePermilAddition"] + effects[f"Lesson{axis.capitalize()}SpChangeRatePermilAddition"]
                     for axis in AXES.values()}
        star_bonus = facts.get("star_permil")
        if star_bonus is None:
            if dear is not None:
                star_bonus = effects["StarPermilUp"]
            elif not self.history and p.get("star_permil") is not None:
                star_bonus = p["star_permil"] - 1000
        audition = facts.get("audition_bonus", effects["AuditionParameterBonusMultiple"] if dear is not None else None)
        cap = p.get("param_cap")
        if cap is None:
            cap = settings["idolCardParameterGrowthLimit"]
            if mode == MAIN:
                cap += self.panel("06", panels.get(PANEL + "06"))["ParameterLimitUp"]
        if "memory_enchants" not in facts:
            raise ValueError("memory_enchants unknown")
        pending_cards = {}
        if mode == SELECTION and day < 7:
            if "2" not in facts.get("memory_cards", {}):
                raise ValueError("memory_cards.2 timing or customization unknown")
            pending_cards = {"2": deepcopy(facts["memory_cards"]["2"])}
        # On a resumed trace Hiro imports the previous deck and its last
        # displayed size as inferred fields. A confirmed shop deletion can
        # already be in the rows while the size still predates that deletion.
        size_source = (_get(state, "sources") or {}).get("produce.deck_size")
        earlier_size = (_get(size_source, "origin") == "screen" and type(_get(size_source, "seq")) is int
                        and _get(size_source, "seq") < self._run["last_event"])
        inferred_size = (not dialog_deck and (_get(size_source, "origin") == "infer" or earlier_size) and self._run["deck_known"]
                         and p.get("deck_size") is not None and p["deck_size"] != len(self._run["deck"]))
        if inferred_size:
            p.pop("deck_size")
        deck = self._deck(p, opening, rank)
        if not dialog_deck and (inferred_size or predicted_deck) and _signatures(deck) != _signatures(self._run["deck"]):
            raise ValueError("predicted deck conflicts with receipts")
        own_custom = bool(effects["IdolCardProduceCardCustomizeEnable"])
        if "idol_customize" in facts and facts["idol_customize"] is not own_custom:
            raise ValueError("idol_customize conflicts with idol max rank")
        items = p.get("items") or facts.get("items")
        if opening:
            initial = [self.own_item(potential)] if potential is not None else []
            initial.append(_BADGE)
            items = list(dict.fromkeys([*initial, *(items or ())]))
            own = {self.idol["beforeProduceItemId"], self.idol["afterProduceItemId"]}
            if len(set(items) & own) != 1:
                raise ValueError("initial item missing or inconsistent with potential_rank")
        items = _ids(items, "items")
        if not items:
            raise ValueError("items unknown")
        ordinary = [k for k in items if not k.startswith("customize_pitem-")]
        if mode == MAIN and "selection_service_limit" in self._run["deltas"] and not self._run["started"]:
            if not {self.idol["beforeProduceItemId"], self.idol["afterProduceItemId"]}.intersection(ordinary):
                raise ValueError("missing selected idol item")
            ordinary = list(dict.fromkeys([*ordinary, *facts.get("items", ())]))
        elif self._run["started"] and facts.get("items"):
            ordinary = list(dict.fromkeys([*facts["items"], *ordinary]))
        custom = [k for k in items if k.startswith("customize_pitem-")] or facts.get("citems", [])
        fired = deepcopy(facts.get("support_fired", {}))
        self._recognize_rewards(supports, deck, ordinary, fired)
        if _DISCOUNT in ordinary and "cz_discount_now" not in facts and page == "SPECIAL_GUIDANCE":
            raise ValueError("cz_discount_now missing visit trigger")
        wappen = facts.get("wappen")
        if (wappen is not None and "wappen_left" not in p and not opening and self._run["deck_known"]
              and "deck_instances" not in facts and len(deck) > len(self._run["deck"])):
            # A confirmed review can expose a silent gain (e.g. a support reward).
            # Confirmed acquisitions have already been added to self._run["deck"].
            wappen = min(20, wappen + len(deck) - len(self._run["deck"]))
        if wappen is None:
            if opening and p.get("wappen_left", 20) == 20:
                own_count = len(self.own_cards(rank)) if self.history else 1
                wappen = len(deck) - len(self.initial_deck) - own_count
            elif "wappen_left" in p:
                wappen = 20 - number(p["wappen_left"], "wappen_left", 0, 20)
        drinks = p.get("drinks")
        if stage == "interval":
            # Hiro's _interval_held prefers this frame's verified bar. Here
            # the tracker already applied purchases, so no second subtraction.
            stamp = (_get(state, "sources") or {}).get("produce.drinks")
            fresh = (status.get("produce.drinks") in {"observed", "verified"}
                     and _get(stamp, "seq") is not None and _get(stamp, "seq") == _get(state, "seq"))
            if not fresh:
                drinks = facts.get("drinks")
        drinks = pf.get("drinks", drinks)
        drinks = _ids(drinks, "drinks")
        if len(drinks) > capacity:
            raise ValueError("drink capacity exceeded")
        header = {k: pf.get(k, p.get(k)) for k in ("stamina", "max_stamina", "produce_point")}
        hp = number(header["max_stamina"], "max_stamina", 1)
        refresh = pf.get("rerolls_left") if page == "CONSULT" else None
        if refresh is None:
            refresh = self._counter("shop_refresh", p, "shop_refresh", effects["ShopRerollCountUp"] if opening and dear is not None else None)
        shop = {"refresh": number(refresh, "shop.refresh"),
                "upgrade_count": self._counter("upgrade_count", p, "upgrades_done", 0 if opening else None),
                "delete_count": self._counter("delete_count", p, "deletes_done", 0 if opening else None)}
        reroll_start = 1 + effects["ProduceCardSelectRerollCountUp"] if opening and potential is not None and dear is not None else None
        exclude_start = 1 + effects["ProduceCardExcludeCountUp"] if opening and dear is not None else None
        if page in {"SELECT_CARD", "SKILL_CARD_CHANGE_1"}:
            for key, field in (("reroll", "rerolls_left"), ("exclude", "excludes_left")):
                if field in pf:
                    self.update(**{key: number(pf[field], field)})
        state_data = {
            "idol": self.idol_id, "produce_id": mode, "step": day,
            "pp": number(header["produce_point"], "produce_point"), "stamina": number(header["stamina"], "stamina", 0, hp),
            "max_stamina": hp, "star": number(p.get("star"), "star"), "star_permil": number(star_bonus, "star_permil"),
            "growth": axes(p.get("growth_permil"), "growth_permil", 1000), "params": axes(p.get("params"), "params"),
            "limit": number(cap, "param_cap", 1), "sp_rate": rates, "audition_bonus": number(audition, "audition_bonus"),
            "wappen": number(wappen, "wappen", 0, 20), "drinks": drinks, "drink_limit": capacity,
            "items": [{"id": i} for i in ordinary], "citems": _ids(custom, "citems"),
            "deck": deck, "supports": supports, "memory_cards": pending_cards,
            "memory_enchants": _ids(facts["memory_enchants"], "memory_enchants"),
            "continues": self._counter("continues", p, "continues", limits["continueCount"] if opening else None),
            "reroll": self._counter("reroll", p, "rerolls_left", reroll_start),
            "exclude": self._counter("exclude", p, "excludes_left", exclude_start),
            "excluded": _ids(facts.get("excluded", p.get("excluded", [] if opening else None)), "excluded"),
            "idol_customize": own_custom, "cz_discount_now": number(facts.get("cz_discount_now", 0), "cz_discount_now"),
            "shop": shop, "visit": deepcopy(self._run["visit"]),
        }
        if self.history:
            from .hif_history import tracked_history

            state_data.update(tracked_history(self._run["exams"], stage, day))
            # Preserve the checked bonus for the result callback. Hiro's
            # default 1000 is a full multiplier, not evidence of a 0 bonus.
            self.update(star_permil=state_data["star_permil"])
        else:
            state_data["auditions"] = self._auditions(mode, day)
        self._run.update(deck=deepcopy(deck), next=max(self._run["next"], max(c["n"] for c in deck) + 1), started=True, deck_known=True)
        self._run["deltas"].pop("pending_story_review", None)
        self._run["deltas"].pop("story_edits", None)
        facts.pop("deck_instances", None)
        self.update(support_fired=fired, supports=supports, shop_refresh=refresh, items=ordinary, citems=custom, wappen=wappen)
        if stage == "interval":
            self.update(drinks=drinks)
        if opening:
            self.update(**{key: state_data[key] for key in ("continues", "wappen", "reroll", "exclude", "excluded")})
            self.update(upgrade_count=shop["upgrade_count"], delete_count=shop["delete_count"])
            if dear is not None:
                self.update(dearness_level=dear)
        return state_data
