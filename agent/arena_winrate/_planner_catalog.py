"""Read-only editor choices from the same local catalog as the arena adapter."""

from __future__ import annotations

import json
import base64
import zipfile
from pathlib import Path
from collections import Counter, defaultdict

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


def _editor_cards():
    """Look up per-card caps without starting either simulator or loading a training job."""
    try:
        from agent.route.arena_import import _native_rules

        return _native_rules(PROJECT_ROOT / "assets/arena-gka")[1]
    except (OSError, ValueError, TypeError, KeyError, ImportError):
        # A RIS-only setup can still have the same master as the training editor.
        import sqlite3

        try:
            from agent.production.state.catalog import catalog

            return {r["id"]: r for r in catalog().rows("ProduceCard") if r["upgradeCount"] == 1}
        except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError, sqlite3.Error):
            return {}


def _pair_forms(entries, catalog, pictures, *, item):
    """A single base and a single + of the same identity can share one tile."""
    families = defaultdict(list)
    for entry in entries:
        label = entry["name"].removesuffix("+") if entry["upgraded"] else entry["name"]
        families[label, entry["plan"], entry["source"], entry["owner"], entry["rarity"]].append(entry)
    for members in families.values():
        if len(members) != 2:
            continue
        plain, plus = sorted(members, key=lambda r: r["upgraded"])
        if plain["upgraded"] or not plus["upgraded"] or plus["name"] != plain["name"] + "+":
            continue
        a, b = plain["id"], plus["id"]
        if item:
            if any(pictures.get(i, {}).get("paired_business_id") not in (None, other)
                   for i, other in ((a, b), (b, a))):
                continue
        else:
            keys = {pictures.get(i, {}).get("internal_id") for i in (a, b)} - {None, ""}
            if len(keys) > 1 or not catalog.is_skill_card_upgrade_pair(a, b):
                continue
        plain["pairId"], plus["pairId"] = b, a


def _prices(row):
    parts = str(row.get("price", "")).split(",")
    if len(parts) != row["max"] or not all(n.isdecimal() for n in parts):
        return []
    return [int(n) for n in parts]


def _reference_icons(needed):
    """Reuse the verified PNG bank without decoding every item in the gallery."""
    if not needed:
        return {}
    from zipfile import BadZipFile

    try:
        import numpy as np

        from agent.p_item_recognition.reference import _sha256_file

        from .upstream_component import _resolve_host_p_item_reference_root

        folder = _resolve_host_p_item_reference_root()
        manifest = _read(folder / "manifest.json")
        gallery = manifest["reference_gallery"]
        path = folder / "p_item_rendered_reference_gallery.npz"
        if (manifest["recognizer"] != "p_item_rendered_reference_v1" or gallery["path"] != path.name
                or _sha256_file(path) != gallery["sha256"].upper()):
            return {}
        with np.load(path, allow_pickle=False) as bank:
            ids = bank["p_item_ids"].tolist()
            offsets, data = bank["png_offsets"], bank["png_bytes"]
            if len(ids) != len(set(ids)) or len(ids) + 1 != len(offsets):
                return {}
            icons = {}
            for i, number in enumerate(ids):
                if number not in needed or number in gallery.get("provisional_business_ids", ()):
                    continue
                start, end = int(offsets[i]), int(offsets[i + 1])
                if 0 <= start < end <= len(data):
                    icons[needed[number]] = base64.b64encode(data[start:end]).decode("ascii")
            return icons
    except (ImportError, OSError, KeyError, ValueError, TypeError, BadZipFile):
        return {}


def _small_icons(assets):
    """Read the same 66 px icons as the local P-item matcher, once for each shared asset."""
    from agent.production.vision.assets import icon_dir

    directory = icon_dir("pitem")
    if not directory:
        return {}
    pictures = {}
    try:
        with zipfile.ZipFile(directory / "pitem.library") as bank:
            for asset in set(json.loads(bank.read("order.json"))) & assets:
                pictures[asset] = base64.b64encode(bank.read(f"66/{asset}")).decode("ascii")
    except (OSError, ValueError, zipfile.BadZipFile, KeyError):
        pass  # An optional thumbnail cannot change the list of targets.
    return pictures


def item_icons(assets, references):
    """One gallery for both editors. Only verified IDs may fill missing assets."""
    try:
        icons = _small_icons(assets)
    except ImportError:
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
    icons.update(_reference_icons({key: asset for key, asset in references.items() if asset not in icons}))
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
        metadata = _editor_cards()
        effects = _read(self.root / "customizations.json")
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
                    # Preserve simulator effect IDs and order. A per-card limit can be
                    # stricter than the rarity cap, even when each branch is legal.
                    limit = self.catalog.maximum_customization_count(number)
                    source = metadata.get((art or {}).get("internal_id"))
                    if (source and row["upgraded"] and source.get("name") == row["name"]
                            and type(cap := source.get("maxCustomizeCount")) is int and cap >= 0):
                        limit = min(limit, cap)
                    entry["branches"] = list(self.catalog.available_customization_ids(number))
                    entry["groups"] = [
                        group for count in range(1, limit + 1)
                        for group in self.catalog.legal_customization_groups(number, expected_count=count)
                    ]
                result.append(entry)
            _pair_forms(result, self.catalog, pictures, item=result is items)
        return {
            "catalog": self.component.commit, "archive": saved, "archiveSeason": saved and saved["season"], "notice": notice,
            "seasons": [
                {"number": n, "preview": season.preview,
                 "stages": [{"id": s.stage_id, "plan": s.plan, "criteria": s.criteria,
                             "turns": sum(s.turn_counts)} for s in season.stages]}
                for n, season in sorted(seasons.items(), reverse=True)
            ],
            "cards": cards, "items": items,
            "icons": item_icons({r["asset"] for r in items if r["asset"]},
                                {r["id"]: r["asset"] for r in items if not r["upgraded"] and r["asset"]}),
            "effects": {r["id"]: r["name"] for r in effects},
            "prices": {r["id"]: _prices(r) for r in effects},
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
