"""Read-only editor choices from the same local catalog as the arena adapter."""

from __future__ import annotations

import json
import base64
from pathlib import Path
from collections import Counter

from .config import PROJECT_ROOT
from .stages import StageCatalogError, ContestStageCatalog
from .catalog import ArenaEntityCatalog, _normalise_skill_card_title_text
from .own_cache import DEFAULT_OWN_SCORE_CACHE, OwnScoreCacheError, OwnScoreCacheStore


class PlannerError(ValueError):
    """A short, actionable message for the local lineup window."""


def _read(path):
    return json.loads(path.read_bytes())


def _art_index(kind):
    folder = PROJECT_ROOT / "data"
    if not (folder / "skill_card_classification.json").is_file():
        folder = PROJECT_ROOT / "assets/data"
    path = folder / f"{kind}_classification.json"
    try:
        entries = _read(path)["cards" if kind == "skill_card" else "items"]
        return {row["business_id"]: row for row in entries}
    except (KeyError, ValueError, TypeError, OSError):
        return {}


def _picture(row, art):
    if (not art or art["upgraded"] is not row["upgraded"]
            or _normalise_skill_card_title_text(art["name"]) != _normalise_skill_card_title_text(row["name"])):
        return ""
    if "asset_id" in art:
        return art["asset_id"] or ""
    return (art["source"].get("official") or {}).get("assetId") or ""


def _icons(assets):
    try:
        from agent.route.memory_choices import _item_art

        icons = _item_art(assets)
    except (ImportError, OSError, ValueError, KeyError):
        icons = {}
    # The local HIF gallery can contain newer artwork than the small icon library.
    for folder in (PROJECT_ROOT / "data", PROJECT_ROOT / "assets/data"):
        bank = folder / "hif_item_icons/official-art"
        if not bank.is_dir():
            continue
        for key in assets - icons.keys():
            if not key.startswith("img_general_pitem_") or not key.replace("-", "").replace("_", "").isalnum():
                continue
            try:
                icons[key] = base64.b64encode((bank / f"{key}.webp").read_bytes()).decode("ascii")
            except OSError:
                continue
    return icons


def _load_archive(seasons, path):
    """Read the lineup only. Scores, grade, provenance and capture IDs never enter a draft."""
    try:
        if not path.is_file():
            return None, ""
        record = _read(path)
        number = record["season"]
        season = seasons.get(number)
        if not season:
            return None, "本机没有己方存档对应的赛季。"
        snapshot = OwnScoreCacheStore(path).load_snapshot_for_resimulation(
            season=number, stage_ids=season.stage_ids
        )
        if not snapshot or snapshot["season"] != number or snapshot["stageIds"] != list(season.stage_ids):
            return None, "己方存档的舞台与本机赛程不一致。"
        team = snapshot["own_team"]
        stages = []
        for stage in team["stages"]:
            members = {m["slot"]: m["loadout"] for m in stage["members"]}
            stages.append([members.get(i) for i in (1, 2, 3)])
        return {"season": number, "supportBonus": team["supportBonus"], "stages": stages}, ""
    except (OSError, ValueError, TypeError, KeyError, OwnScoreCacheError):
        return None, "己方存档暂时不可用，可以从空白方案开始。"


class Library:
    def __init__(self, component):
        self.component = component
        self.catalog = ArenaEntityCatalog.from_bundle(component.bundle_dir)
        self.root = component.bundle_dir / self.catalog.DATA_DIRECTORY
        self.cards = {
            row["id"]: row for row in _read(self.root / "skill_cards.json")
            if row["sourceType"] not in ("tops", "default")
        }
        self.items = {
            row["id"]: row for row in _read(self.root / "p_items.json")
            if row["sourceType"] != "tops" and row["mode"] == "stage" and row.get("effects")
        }
        self.owners = {r["id"]: r for r in _read(self.root / "p_idols.json")}
        self.card_slots = self._slots(self.cards, 6, self.catalog.arena_skill_card_candidates)
        self.item_slots = self._slots(self.items, 4, self.catalog.arena_p_item_detail_candidate_ids)

    @staticmethod
    def _slots(rows, size, candidates):
        # Same physical slots as a read lineup. Missing artwork alone does not exclude an item.
        return {
            number: [i for i in range(size) if number in candidates(
                plan="sense" if row["plan"] == "free" else row["plan"], slot_index=i
            )] for number, row in rows.items()
        }

    def choices(self, archive: Path = DEFAULT_OWN_SCORE_CACHE):
        stages = ContestStageCatalog.from_bundle(self.component.bundle_dir)
        seasons = {}
        for number in reversed(stages.seasons):
            try:
                seasons[number] = stages.resolve(number)
            except StageCatalogError:
                continue
        seasons[self.component.season.season] = self.component.season
        saved, notice = _load_archive(seasons, archive)
        try:
            descriptions = {
                (r["type"], r["id"]): r["description"]
                for r in _read(self.root / "descriptions.json")
            }
        except (OSError, KeyError, ValueError):
            descriptions = {}
        names = {r["id"]: r["name"] for r in _read(self.root / "idols.json")}
        cards, items = [], []
        for kind, rows, result in (("skill_card", self.cards, cards), ("p_item", self.items, items)):
            pictures = _art_index(kind)
            for number, row in rows.items():
                slots = (self.card_slots if result is cards else self.item_slots)[number]
                if not slots:
                    continue
                owner = self.owners.get(row.get("pIdolId"), {})
                idol = owner.get("idolId", 0)
                art = pictures.get(number)
                asset = _picture(row, art)
                official = (art["source"].get("official") or {}) if asset and result is items else {}
                origin = (official.get("originIdolCardId") or "").split("-")
                entry = {
                    "id": number, "name": row["name"], "plan": row["plan"], "slots": slots,
                    "source": row["sourceType"], "rarity": row["rarity"],
                    "owner": row["pIdolId"] or 0, "idol": idol,
                    "label": f"{names.get(idol, '')} {owner.get('title', '')}".strip(),
                    "asset": asset, "role": origin[1] if len(origin) == 4 and origin[0] == "i_card" else "",
                    "upgraded": row["upgraded"],
                    "description": descriptions.get(("skillCard" if result is cards else "pItem", number), ""),
                }
                if result is cards:
                    entry["groups"] = [
                        group for count in range(1, self.catalog.maximum_customization_count(number) + 1)
                        for group in self.catalog.legal_customization_groups(number, expected_count=count)
                    ]
                result.append(entry)
        return {
            "catalog": self.component.commit, "archive": saved, "archiveSeason": saved and saved["season"], "notice": notice,
            "seasons": [
                {"number": n, "preview": season.preview,
                 "stages": [{"id": s.stage_id, "plan": s.plan, "criteria": s.criteria,
                             "turns": sum(s.turn_counts)} for s in season.stages]}
                for n, season in sorted(seasons.items(), reverse=True)
            ],
            "cards": cards, "items": items,
            "icons": _icons({r["asset"] for r in items if r["asset"]}),
            "effects": {r["id"]: r["name"] for r in _read(self.root / "customizations.json")},
        }

    def main_first(self, loadout):
        """Identify the two memories in a worksheet. Keep the actual simulation order intact."""
        top, bottom = (self.cards.get(row[0], {}).get("pIdolId") for row in loadout["skillCardIdGroups"])
        owner = self.items.get(loadout["pItemIds"][0], {}).get("pIdolId")
        if (not top or not bottom or owner == top or owner != bottom
                or self.owners[top]["idolId"] != self.owners[bottom]["idolId"]
                or any(row[0] for row in loadout.get("excludedDuplicateGroups", ()))):
            return loadout
        # Simulator links can list the secondary memory first. Never exchange
        # individual cards or detach their customizations from their positions.
        result = loadout.copy()
        for key in ("skillCardIdGroups", "customizationGroups", "excludedDuplicateGroups"):
            if key in result:
                result[key] = result[key][::-1]
        return result

    def check(self, loadout, stage, adapter):
        """Check only positions participating in the comparison, including zero/duplicate slots."""
        params = loadout["params"]
        if any(n > 100000 for n in params):
            raise PlannerError("请检查 Vo、Da、Vi 和体力。")
        adapter.validate_loadout_customizations(loadout)
        items = loadout["pItemIds"]
        if not items[0] or not any(any(row) for row in loadout["skillCardIdGroups"]):
            raise PlannerError("请设置首位专属 P 道具和主回忆固有卡。")
        if any(v > 1 for v in Counter(i for i in items if i).values()):
            raise PlannerError("请移除重复的 P 道具。")
        plan = stage.plan if stage.plan != "free" else self.items.get(items[0], {}).get("plan")
        for position, number in enumerate(items):
            if not number:
                continue
            item = self.items.get(number)
            if not item or item["plan"] not in ("free", plan) or position not in self.item_slots[number]:
                raise PlannerError(f"P 道具 #{number} 缺少效果或不适用本舞台的第 {position + 1} 格。")
        primary = self.items[items[0]].get("pIdolId")
        if not primary or any(self.items[n].get("pIdolId") for n in items[1:] if n):
            raise PlannerError("只有第一个位置可选偶像专属 P 道具。")
        actor = self.owners[primary]["idolId"]
        unique = set()
        for row in loadout["skillCardIdGroups"]:
            for position, number in enumerate(row):
                if not number:
                    continue
                card = self.cards.get(number)
                if not card or card["plan"] not in ("free", plan) or position not in self.card_slots[number]:
                    raise PlannerError(f"卡片 #{number} 不适用本舞台的第 {position + 1} 格。")
                owner = card.get("pIdolId")
                if owner and self.owners[owner]["idolId"] != actor:
                    raise PlannerError(f"「{card['name']}」属于其他角色。")
                if card.get("unique"):
                    key = (owner, card["name"].removesuffix("+"))
                    if key in unique:
                        raise PlannerError(f"「{key[1]}」只能带一张，请把重复位置留空。")
                    unique.add(key)
        try:
            self.catalog.validate_p_idol_loadout(self.main_first(loadout))
        except ValueError as exc:
            raise PlannerError("主回忆固有卡与专属 P 道具不配套。") from exc
