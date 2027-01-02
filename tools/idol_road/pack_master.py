"""Build a gakumas-engine pack from the same pinned catalog as the formation reader."""

import os
import sys
import json
import argparse
import tempfile
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "agent")]
if (ROOT / "runtimes/win-x64/native").is_dir():
    os.environ["MAAFW_BINARY_PATH"] = str(ROOT / "runtimes/win-x64/native")

from agent.production.paths import MASTER_REVISION as HIRO_MASTER_REVISION


def tower_effects(master):
    """Tower fires start-of-exam timers at T0. GE enters the first deal at T1."""
    groups = {name for variants in master._gimmicks().values() for name in variants}
    for row in master.rows("ProduceExamGimmickEffectGroup"):
        if (row["id"] in groups and row["fieldStatusType"].endswith("_CardSearchCountUp")
                and row["fieldStatusProduceCardSearchId"] != "p_card_search-ssr-lost"):
            raise ValueError(f"Unsupported Tower card condition in {row['id']}")
    starts = {row["id"] for row in master.rows("ProduceExamTrigger")
              if row["phaseTypes"] == ["ProduceExamPhaseType_ExamStartExam"]}
    rows = master.rows("ProduceExamEffect")
    effects = {row["id"]: row for row in rows}
    adaptations = {}
    enchants = []
    for enchant in master.rows("ProduceExamStatusEnchant"):
        if enchant["produceExamTriggerId"] in starts:
            ids = []
            for key in enchant["produceExamEffectIds"]:
                effect = effects.get(key)
                if effect and effect["effectType"] == "ProduceExamEffectType_ExamEffectTimer":
                    delay = effect["effectValue1"]
                    if effect["effectTurn"] or delay < 2:
                        raise ValueError(f"Unsupported opening timer {key}")
                    # The same effect may also be triggered later by a card or
                    # item. Only point ExamStartExam at the adjusted copy.
                    key = "tower-start-" + key
                    adaptations[key] = dict(effect, id=key, effectValue1=delay - 1)
                ids.append(key)
            enchant = dict(enchant, produceExamEffectIds=ids)
        enchants.append(enchant)
    return {"ProduceExamEffect": [*rows, *adaptations.values()],
            "ProduceExamStatusEnchant": enchants}


def build_pack(worker, output, *, master=None):
    if master is None:
        from agent.idol_road_search.stage import catalog

        master = catalog().master
    if master.cat.info.get("commit") != HIRO_MASTER_REVISION:
        raise ValueError("Unexpected Tower master revision")
    tables = json.loads(subprocess.check_output([worker, "tables"]))
    adapted = tower_effects(master)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        source = Path(work)
        for name in tables["required"] + tables["optional"]:
            rows = adapted[name] if name in adapted else master.rows(name)
            if not rows:
                if name in tables["required"]:
                    raise ValueError(f"Missing required master table {name}")
                continue
            payload = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            (source / f"{name}.json").write_text(payload, encoding="utf-8")
        subprocess.run([worker, "pack", source, output], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("worker", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_pack(args.worker, args.output)
