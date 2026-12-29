"""Add one missing contest season as data only, never as an upstream component."""

from __future__ import annotations

import io
import os
import csv
import json
import math
import shutil
import tempfile
import subprocess
from pathlib import Path
from dataclasses import dataclass

from .stages import CATALOG_RELATIVE_PATH, StageCatalogError, ContestStageCatalog, ContestSeasonDefinition

STAGES_URL = "https://raw.githubusercontent.com/unoeins/gakumas-tools/master/packages/gakumas-data/csv/stages.csv"
MAX_STAGE_BYTES = 512 * 1024
_FIELDS = ("id", "season", "stage", "type", "preview", "plan", "criteria", "turnCounts", "firstTurns", "effects")


def next_contest_rows(data: bytes, season: int) -> list[dict]:
    """Whitelist only simulator fields. Never import names, paths, scripts or unrelated tables."""
    if len(data) > MAX_STAGE_BYTES:
        raise StageCatalogError("unoeins stage table exceeds the size limit")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    header = reader.fieldnames or ()
    if any(header.count(field) != 1 for field in _FIELDS):
        raise StageCatalogError("unoeins stage table columns are missing or ambiguous")
    result = []
    for row in reader:
        if row.get("type") != "contest" or row.get("season") != str(season):
            continue
        if None in row or any(row.get(field) is None for field in _FIELDS):
            raise StageCatalogError("unoeins contest row is malformed")
        if row.get("linkTurnCounts") or row.get("round"):
            raise StageCatalogError("unsupported contest turn rules")
        stage = {field: row[field] for field in _FIELDS}
        for key in ("id", "stage", "season"):
            if not stage[key].isascii() or not stage[key].isdecimal():
                raise StageCatalogError("invalid unoeins stage identity")
            stage[key] = int(stage[key])
        if stage["preview"].upper() not in ("TRUE", "FALSE"):
            raise StageCatalogError("missing or invalid unoeins preview flag")
        stage["preview"] = stage["preview"].upper() == "TRUE"
        stage.update(name=f"シーズン{season} ステージ{stage['stage']}", round="", linkTurnCounts="", seasonSource="unoeins")
        result.append(stage)
    return result


def validate_season(
    rows: list[dict], season: int, occupied: set[int], *, source: str = "unoeins",
) -> ContestSeasonDefinition:
    if len(rows) != 3 or any(row.get("type") != "contest" or row.get("seasonSource") != source for row in rows):
        raise StageCatalogError("supplement must supply all three contest stages")
    definition = ContestStageCatalog.from_rows(rows).resolve(season)
    ids = definition.stage_ids
    if len(set(ids)) != 3 or occupied.intersection(ids) or max(ids) >= 2**53:
        raise StageCatalogError("duplicate or conflicting supplemental stage IDs")
    if len({stage.preview for stage in definition.stages}) != 1:
        raise StageCatalogError("inconsistent supplemental preview flags")
    for stage in definition.stages:
        if stage.plan not in {"sense", "logic", "anomaly", "free"} or not stage.effects.strip():
            raise StageCatalogError("unsupported supplemental stage plan or effects")
        # Judging weights are multipliers (historical totals include 0.99 and
        # 1.10). Only the first-turn probabilities must form a distribution.
        if not any(stage.criteria) or not all(0 <= value <= 1 for value in stage.criteria):
            raise StageCatalogError("invalid supplemental stage weights")
        if (not all(0 <= value <= 1 for value in stage.first_turns)
                or not math.isclose(sum(stage.first_turns), 1, abs_tol=1e-6)):
            raise StageCatalogError("invalid supplemental first-turn probabilities")
        if (min(stage.turn_counts) < 0 or not 1 <= sum(stage.turn_counts) <= 100
                or any(first and not count for first, count in zip(stage.first_turns, stage.turn_counts, strict=True))):
            raise StageCatalogError("invalid supplemental turn counts")
    return definition


@dataclass(frozen=True)
class SeasonView:
    """The private copy lives only as long as the manager or a task is using it."""

    directory: tempfile.TemporaryDirectory
    catalog: ContestStageCatalog
    season: ContestSeasonDefinition
    count_adjusted: bool = False

    @property
    def score_rules(self) -> dict[int, dict]:
        # The RIS commit and even stage IDs may be unchanged when a preview is corrected.
        return {
            stage.stage_id: {
                "preview": stage.preview, "plan": stage.plan, "criteria": list(stage.criteria),
                "turnCounts": list(stage.turn_counts), "firstTurns": list(stage.first_turns),
                "effects": stage.effects,
            }
            for number in self.catalog.seasons
            for stage in self.catalog.resolve(number).stages if stage.season_source != "ris"
        }

    @property
    def path(self) -> Path:
        return Path(self.directory.name)


def _link_or_copy(source: str, target: str) -> str:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    return target


# pitem_03-0-007-0-018 counts the current transition to full power. Only this
# verified contest rule is translated. Other occurrences may intentionally
# refer to the previous count, and the engine's ordering can change by version.
_FULL_POWER_RULE = (
    "at:stanceChanged { if:isFullPower & fullPowerTimes>=2 { setScoreBuff(0.8,2); "
    "nullifyGenkiTurns+=1; target:effect(fullPowerCharge) { g.score+=20 }; limit:4 } }"
)

# RIS indexes the action name, whereas the game's full-power group also
# contains buffs that increase the full-power effect. The engine evaluates
# "|" as set union, so an engine indexing both names still grows each card once.
_FULL_POWER_GROUP = _FULL_POWER_RULE.replace(
    "effect(fullPowerCharge)", "effect(fullPowerCharge) | effect(setFullPowerEffectBuff)",
)


def released_58_rows() -> list[dict]:
    """Local schedule for the live S58 contest, separate from the RIS release/version.

    Stage plans, totals and effects use pvp_rate_config-58 and its three P-items.
    The per-attribute turn split and opening attribute are simulation assumptions
    checked against unoeins/gakumas-tools, not a guarantee of the in-game order.
    """
    def stage(number: int, plan: str, turns: str, effect: str) -> dict:
        return {
            "id": 220 + number, "type": "contest", "season": 58, "stage": number,
            "name": f"シーズン58 ステージ{number}", "round": "", "linkTurnCounts": "",
            "seasonSource": "gkh", "preview": False, "plan": plan, "turnCounts": turns,
            "criteria": "0.35,0.45,0.2" if number == 1 else "0.2,0.45,0.35",
            "firstTurns": "0,1,0", "effects": effect,
        }

    return [
        stage(1, "sense", "4,6,2",
              "at:cardUsed { if:cardSourceType==pIdol { setConcentrationBuff(0.5,3) }; limit:4 }"),
        stage(2, "logic", "2,4,2",
              "at:cardUsed { if:cardSourceType==pIdol & motivation>=12 { motivation+=7 }; limit:4 }"),
        stage(3, "anomaly", "2,6,4", _FULL_POWER_GROUP),
    ]


def formal_58_effects(season: ContestSeasonDefinition) -> dict[int, str]:
    """Translate only the two known RIS expressions on the verified live schedule."""
    if season.season != 58 or season.preview:
        return {}
    approved = ContestStageCatalog.from_rows(released_58_rows()).resolve(58)
    overrides = {}
    for row, target in zip(season.stages, approved.stages, strict=True):
        if (row.stage_id, row.plan, row.criteria, row.turn_counts, row.first_turns) != (
            target.stage_id, target.plan, target.criteria, target.turn_counts, target.first_turns,
        ):
            return {}
        if row.stage_number == 1:
            original = "at:cardUsed { if:cardSourceType==pIdol { concentrationMultiplier+=0.5; ttl:3 }; limit:4 }"
        elif row.stage_number == 3:
            original = _FULL_POWER_RULE
        else:
            continue
        if row.effects.split() == original.split():
            overrides[row.stage_id] = target.effects
    return overrides


def _check_stages(path: Path, season: ContestSeasonDefinition, timeout: float) -> bool:
    """Verify all three stages. Ask the installed RIS how it counts the S58 transition."""
    third = season.stages[2]
    inspect_transition = (season.season == 58 and third.plan == "anomaly"
                          and third.effects == _FULL_POWER_GROUP)
    script = """
        import * as ris from "gakumas-engine";
        import { Stages } from "gakumas-data";
        const ids = process.argv.slice(1, 4).map(Number);
        const stages = ids.map(id => {
          const stage = Stages.getById(id);
          if (!stage || stage.type !== "contest" || !stage.effects?.length) throw Error("invalid contest stage");
          return new ris.StageConfig(stage);
        });
        if (process.argv[4] === "check-count") {
          const {S} = ris;
          const idol = new ris.IdolConfig({
            params: [1, 1, 1, 1], pItemIds: [0, 0, 0, 0], supportBonus: 0,
            skillCardIdGroups: [Array(6).fill(0), Array(6).fill(0)],
            customizationGroups: [Array(6).fill({}), Array(6).fill({})],
          });
          const engine = new ris.StageEngine(new ris.IdolStageConfig(idol, stages[2], false), []);
          const state = engine.getInitialState();
          const counts = [];
          for (let i = 0; i < 6; ++i) {
            engine.buffManager.setStance(state, "fullPower");
            counts.push(state[S.nullifyGenkiTurns]);
            engine.buffManager.setStance(state, "none");
          }
          process.stdout.write(counts.join(","));
        }
    """
    check = subprocess.run(
        [path / "node.exe", "--input-type=module", "-e", script, *map(str, season.stage_ids),
         "check-count" if inspect_transition else "check"],
        cwd=path, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if inspect_transition and check.stdout != b"0,1,2,3,4,4":
        if check.stdout != b"0,0,1,2,3,4":
            raise StageCatalogError("RIS did not reproduce the expected full-power trigger")
        return True
    return False


def build_view(base: Path, root: Path, rows: list[dict], season: int, *, timeout: float,
               packaged: bool = False) -> SeasonView:
    """Do not edit the activated bundle, its manifest or its source CSV, even via hard links."""
    primary = json.loads((base / CATALOG_RELATIVE_PATH).read_text(encoding="utf-8"))
    source = "gkh" if packaged else "unoeins"
    corrections = {}
    if packaged:
        if season != 58 or rows != released_58_rows():
            raise StageCatalogError("unexpected packaged season")
        # Replace a complete preview. Official data keeps all original fields,
        # except explicitly recognized incompatible effects in this private view.
        prior = [row for row in primary if row["type"] == "contest" and row["season"] == 58]
        if prior:
            seen = ContestStageCatalog.from_rows(prior).resolve(58)
            if not all(stage.preview for stage in seen.stages):
                corrections = formal_58_effects(seen)
                if not corrections or any(row.get("round") or row.get("linkTurnCounts") for row in prior):
                    raise StageCatalogError("cannot supersede a non-preview contest stage")
            primary = [row for row in primary if row not in prior]
    definition = validate_season(rows, season, {row["id"] for row in primary}, source=source)
    if corrections:
        rows = [
            dict(row, effects=corrections[row["id"]], seasonSource="gkh") if row["id"] in corrections else row
            for row in prior
        ]
    third = definition.stages[2]
    if season == 58 and third.plan == "anomaly" and third.effects.split() == _FULL_POWER_RULE.split():
        rows = [dict(row, effects=_FULL_POWER_GROUP) if row["stage"] == 3 else row for row in rows]
    merged = primary + rows
    catalog = ContestStageCatalog.from_rows(merged)
    definition = catalog.resolve(season)
    root.mkdir(parents=True, exist_ok=True)
    directory = tempfile.TemporaryDirectory(prefix=".contest-view-", dir=root)
    view = SeasonView(directory, catalog, definition)

    def ignore(parent, names):
        relative = Path(parent).relative_to(base)
        return [name for name in names if relative / name in (CATALOG_RELATIVE_PATH, Path("manifest.json"))]

    try:
        shutil.copytree(base, view.path, dirs_exist_ok=True, ignore=ignore, copy_function=_link_or_copy)
        (view.path / CATALOG_RELATIVE_PATH).write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
        manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        # This ephemeral view cannot be activated or mistaken for a production update.
        for key in ("files", "csv_data", "production_handoff", "promotion", "component_update"):
            manifest.pop(key, None)
        manifest["season_supplement"] = {"source": source, "season": season}
        if corrections:
            manifest["season_supplement"]["adjusted_stage_ids"] = sorted(corrections)
        (view.path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        if _check_stages(view.path, definition, timeout):
            effective = [
                dict(row, effects=_FULL_POWER_GROUP.replace("fullPowerTimes>=2", "fullPowerTimes>=1"),
                     seasonSource=source)
                if row["stage"] == 3 else row for row in rows
            ]
            merged = primary + effective
            catalog = ContestStageCatalog.from_rows(merged)
            view = SeasonView(directory, catalog, catalog.resolve(season), count_adjusted=True)
            (view.path / CATALOG_RELATIVE_PATH).write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
        return view
    except BaseException:
        directory.cleanup()
        raise


def save_supplement(path: Path, rows: list[dict]) -> None:
    """Cache just the validated three rows, never the fork's old seasons or other assets."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
