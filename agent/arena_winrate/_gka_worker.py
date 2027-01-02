"""Isolated stdin/stdout bridge to GK's shipped offline arena calculator only."""

from __future__ import annotations

import os
import sys
import json
import queue
import hashlib
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor

# These releases reached the RIS catalog before the corresponding art classification.
# Match the pinned native ID AND the exact form, never infer an ID from a title alone.
_PENDING_ART = {
    946: "p_card-01-ido-3_207",
    948: "p_card-01-ido-3_220",
    950: "p_card-01-ido-3_340",
    952: "p_card-02-ido-3_199",
    954: "p_card-02-ido-3_212",
}
_PRESERVATION_NOW = "p_card_custom-070-g_effect-effect_add-e_effect-exam_preservation-0001"
BLOCK_SIZE = 250


def _read(path: Path):
    return json.loads(path.read_bytes())


def _index(rows, key="id"):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate catalog identity")
    return result


def _form(active, art, native):
    # Gallery display names may use typography or aliases. The two engine
    # catalogs must agree on the raw title and all three sources on the form.
    if (active["name"] != native["name"] or type(active["upgraded"]) is not bool
            or active["upgraded"] is not art["upgraded"] or active["upgraded"] is not native["upgraded"]):
        raise ValueError(f"unverified GK identity: {active['id']}")


def native_customization_id(key, number, choices, codes):
    # Only the actual + form of 愛情レインボー has this RIS discrepancy.
    # Other cards legitimately use 42 for the delayed effect.
    if (key == "p_card-03-sup-2_093:1" and number == 42 and _PRESERVATION_NOW in choices
            and codes[_PRESERVATION_NOW] == 89 and not any(codes[i] == 42 for i in choices)):
        number = 89
    return number


def _customizations(runtime, key, group):
    if not group:
        return ""
    native = runtime.catalog.cards[key]
    choices = native["produceCardCustomizeIds"]
    codes = runtime.mapping["customizations"]
    parts = []
    for literal, level in group.items():
        number = native_customization_id(key, int(literal), choices, codes)
        parts.append(f"{number}x{level}")
    return "e".join(parts)


class Translation:
    """Join the catalog used to read this round to the native tables by full identity."""

    def __init__(self, runtime, data, catalog):
        self.runtime = runtime
        self.cards = _index(_read(catalog / "skill_cards.json"))
        self.items = _index(_read(catalog / "p_items.json"))
        self.forms = _index(_read(data / "skill_card_classification.json")["cards"], "business_id")
        self.icons = _index(_read(data / "p_item_classification.json")["items"], "business_id")
        self.text = _index(_read(data / "p_item_detail_text.json")["rows"])

    def item(self, number):
        if not number:
            return 0
        current = self.items[number]
        icon = self.icons[number]
        wire = (icon["source"].get("official") or {}).get("id") or self.text[number]["source_id"]
        if wire == "pitem_00-3-325-0":
            raise ValueError("老师护符没有唯一的 GK 偶像版本")
        resolved = self.runtime.mapping["items"][wire]
        _form(current, icon, self.runtime.info["p_items"][resolved])
        if self.runtime.items[resolved] != wire:
            raise ValueError("ambiguous GK item mapping")
        return resolved

    def card(self, number, group):
        if not number:
            if group:
                raise ValueError("empty skill card has enhancements")
            return 0, ""
        current = self.cards[number]
        form = self.forms[number]
        level = int(form["upgraded"])
        wire = form.get("internal_id") or _PENDING_ART.get(number - level)
        if not wire:
            raise ValueError(f"no native identity for card {number}")
        resolved = self.runtime.mapping["cards"][wire][str(level)]
        key = self.runtime.cards[resolved]
        if key != f"{wire}:{level}":
            raise ValueError("ambiguous GK card mapping")
        _form(current, form, self.runtime.info["skill_cards"][resolved])
        return resolved, _customizations(self.runtime, key, group)

    def prepare(self, stage, support, member):
        from arena_effects.worker import Loadout

        source = member["loadout"]
        ids, modifiers = [], []
        excluded = source.get("excludedDuplicateGroups", [[False] * 6] * 2)
        for row, groups, skip in zip(source["skillCardIdGroups"], source["customizationGroups"], excluded, strict=True):
            mapped, tokens = [], []
            for number, group, disabled in zip(row, groups, skip, strict=True):
                if disabled and (number or group):
                    raise ValueError("excluded duplicate is still present")
                card, token = self.card(number, group)
                mapped.append(card)
                tokens.append(token)
            ids.append(mapped)
            modifiers.append(tokens)
        loadout = Loadout.from_dict({
            "schema_version": 1, "stage_id": stage, "support_bonus": support,
            "parameters": dict(zip(("vocal", "dance", "visual", "stamina"), source["params"], strict=True)),
            "item_ids": [self.item(n) for n in source["pItemIds"]],
            "card_ids": ids, "customizations": modifiers,
        })
        initial, kept = self.runtime._initial(loadout)
        expected = [[side, slot, n, modifiers[side][slot]]
                    for side, row in enumerate(ids) for slot, n in enumerate(row) if n]
        if sorted(kept) != expected:
            raise ValueError("GK changed the effective card slots")
        return initial


class Calculator:
    def __init__(self, root, data, catalog, stack):
        from arena_cpp.engine import Engine
        from arena_effects.worker import NativeRuntime

        release = _read(root / "release.json")
        executable = root / "portable/arena-cpp/arena.exe"
        with executable.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != release["arena_cpp_sha256"]:
                raise ValueError("GK calculator does not match the release")
        runtime = NativeRuntime(root / "data/runtime/node")
        if runtime.revision != release["data"]["engine"]:
            raise ValueError("GK runtime revision mismatch")
        self.translate = Translation(runtime, data, catalog)
        self.revision = runtime.revision
        self.workers = min(16, max(1, (os.cpu_count() or 2) // 2))
        self.engines = [stack.enter_context(Engine(runtime, executable)) for _ in range(self.workers)]
        self.executor = stack.enter_context(ThreadPoolExecutor(max_workers=self.workers))

    def score(self, request):
        team, count = request["team"], request["simulations"]
        if not 1 <= count <= 100000 or request["revision"] != self.revision:
            raise ValueError("unsupported GK request")
        pending = queue.SimpleQueue()
        scores = []
        for stage in team["stages"]:
            sid = stage["stageId"]
            if self.translate.runtime.season[sid] != request["season"]:
                raise ValueError("GK season mismatch")
            for member in stage["members"]:
                initial = self.translate.prepare(sid, team["supportBonus"], member)
                stream = request["stream"] + len(scores)
                # Distinct streams for both sides, independent of worker count and completion order.
                seed = (request["seed"] + stream * 1_000_003) & 0xffffffff
                row = [None] * count
                scores.append(row)
                for offset in range(0, count, BLOCK_SIZE):
                    pending.put((initial, seed, offset, row))

        def run(engine):
            previous = None
            while True:
                try:
                    initial, seed, offset, row = pending.get_nowait()
                except queue.Empty:
                    return
                if initial is not previous:
                    engine.prepare(initial)
                    previous = initial
                size = min(BLOCK_SIZE, count - offset)
                result = engine.run(seed, size, offset=offset)
                if len(result.scores) != size:
                    raise ValueError("incomplete native result")
                row[offset:offset + size] = result.scores

        list(self.executor.map(run, self.engines))
        return {"request_id": request["request_id"], "revision": self.revision, "scores": scores, "workers": self.workers}


def main():
    root, data, catalog = map(Path, sys.argv[1:4])
    sys.path[:0] = [str(root / "tools"), str(root / "src")]
    try:
        with ExitStack() as stack:
            calculator = Calculator(root, data, catalog, stack)
            for raw in sys.stdin.buffer:
                result = calculator.score(json.loads(raw))
                print(json.dumps(result, separators=(",", ":")), flush=True)
    except Exception as error:
        print(json.dumps({"error": f"{type(error).__name__}: {error}"[:700]}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
