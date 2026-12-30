"""Prepare an offline game_data_extra candidate from verified recognition inputs.

Use the same --lineage and --dataset inputs as check_formation_art_updates.
Omit --output for an inventory only. Use --output <new folder> to stage a
review candidate or add --verify to check its contents without writing.
Shared images go in skill_cards. Images in skill_card_art support hand,
enchant, memory and exam illustration checks without changing grid votes.
To keep a second framing for hand, enchant and exam illustration checks,
pass --extra-view <label> and --stock-runtime. No stock replacement,
display thumbnails, assumed role aliases, training or installation.

--role-dataset <role_art directory> <producer manifest SHA-256> supplies
old IDs with new role originals. Repeat for other batches. This input is
for local validation only. It preserves the primary source gap report and
never promotes an image into the classifier, grid or SIFT index. Repeat
--defer-role <exact label> to hold out variants that failed paired replay.
Use --hold-render or --hold-cell when the conflict affects just one view.
"""
from __future__ import annotations

import io
import sys
import json
import argparse
import tempfile
from pathlib import Path
from itertools import product
from collections import Counter

import cv2
import numpy as np
from PIL import Image

if __name__ == "__main__":
    script = Path(__file__).resolve()
    sys.path[:0] = [str(script.parent), str(script.parents[2])]

from recognition_asset_audit import source_inventory
from build_formation_card_art import checked, deliver

from agent.live_decision.live_core.master import read_master_tables
from tools.task275.live_core_gallery_audit import GALLERIES, enabled_ids, card_catalog


def inventory(cards, towers, classification, enabled, bindings, stock, grid):
    """Only visible base forms with matching grade, identity, variant and art may supply pixels."""
    names, forms = card_catalog(cards, towers)
    current = {row["id"]: row for row in cards if row["upgradeCount"] == 0}
    visible = {key for key, row in current.items() if not row["libraryHidden"]}
    requested = {key for key, owner in names.items() if owner in visible}
    missing = requested - (stock & grid)
    available = set()
    for row in classification:
        if str(row["business_id"]) not in enabled:
            continue
        if type(row["upgraded"]) is not bool or not row["internal_id"] or not row["asset_id"]:
            raise ValueError(f"Invalid enabled form: {row['business_id']}")
        wire, grade = row["internal_id"], int(row["upgraded"])
        if wire not in current:
            continue  # A newer classification does not authorize a new master row.
        art, character, labels = bindings[wire, grade]
        if (art != row["asset_id"] or forms.get((wire, grade)) != art
                or current[wire]["isCharacterAsset"] is not character):
            raise ValueError(f"Inconsistent skill identity: {wire}@{grade}")
        if grade == 0 and wire in visible:
            available.update(key for key in labels if names.get(key) == wire)
    selected = missing & available
    return {
        "selected": sorted(selected),
        "existing": sorted(available & stock),
        "new_hand_and_memory": sorted(selected - stock),
        "eligible_grid_and_sift": sorted(selected - grid),
        "families": len({names[k] for k in selected}),
        "no_verified_source": sorted(missing - available),
    }


def verified_image(name, entry):
    _, path, row = entry
    payload = checked(path.read_bytes(), row["sha256"], name)
    with Image.open(io.BytesIO(payload)) as image:
        if (row["asset_name"] != name or image.format != "WEBP" or image.mode != row["mode"]
                or image.size != (row["width"], row["height"]) or image.width != image.height
                or image.width < 256):
            raise ValueError(f"Unexpected raw illustration: {name}")
        return image.convert("RGB")


def _hand_png(image):
    output = io.BytesIO()
    image.resize((256, 256), Image.Resampling.BILINEAR).save(output, format="PNG")
    return output.getvalue()


def png(name, entry):
    """Use the existing 256px hand geometry. The original alpha is outside the RGB readers."""
    return _hand_png(verified_image(name, entry))


def compare_existing(keys, sources):
    """Report a changed crop even when both inventories have the same valid label.

    A shared skill may have several role illustrations. A closer role is
    not a different skill. Never replace the retained illustration here.
    """
    from agent.production.vision import deck, memory_icons, prebuilt_card_art

    stock = prebuilt_card_art._load("memory")
    if stock is None:
        raise ValueError("Missing stock colour references")
    names, pixels = stock
    pixels = pixels.reshape(len(names), -1, 3)
    positions = {name: i for i, name in enumerate(names)}
    normalize = prebuilt_card_art.unit_vector
    texture = np.stack([normalize(row[:, 0]) for row in pixels])
    review = {}
    for start in range(0, len(keys), 64):
        batch = keys[start:start+64]
        samples = [memory_icons._art_feat(np.asarray(verified_image(k, sources[k]))[:, :, ::-1], 0)
                   for k in batch]
        scores = np.stack([normalize(sample[:, 0]) for sample in samples]) @ texture.T
        for name, sample, row in zip(batch, samples, scores, strict=True):
            i, j = positions[name], int(row.argmax())
            error = float(np.linalg.norm(sample - pixels[i], axis=1).mean())
            other = deck.base_asset(names[j]) != deck.base_asset(name) and row[j] > row[i]
            if other or error > memory_icons.THRESHOLDS["art"][0]:
                review[name] = {"closest": names[j], "assigned_score": round(float(row[i]), 5),
                                "closest_score": round(float(row[j]), 5), "mean_lab_error": round(error, 3)}
    return {"compared": len(keys), "review_existing": review}


def retained_pngs(runtime, requested):
    """Recover only illustrations still matching every mounted production view."""
    from agent.production.vision import assets, card_icon_render
    from agent.production.vision import prebuilt_card_art as cards

    if runtime is None or not requested:
        return {}
    sources = json.loads((runtime / "runtime-manifest.json").read_bytes())["files"]
    layers = {}
    for kind in ("hand", "enchant", "memory"):
        loaded = cards._load(kind)
        if loaded is None:
            raise ValueError(f"Missing {kind} features")
        layers[kind] = dict(zip(*loaded, strict=True))
    rendered = card_icon_render.templates()
    if not rendered:
        raise ValueError("Missing rendered memory icons")
    icons = dict(zip(*rendered, strict=True))
    styles = card_icon_render._styles()
    result = {}
    for name in sorted(requested):
        path = f"assets/pack/cards/{name}.png"
        if path not in sources:
            raise ValueError(f"Missing retained original: {name}")
        raw = checked((runtime / path).read_bytes(), sources[path], name)
        pixels = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if pixels is None or pixels.shape != (256, 256, 3):
            raise ValueError(f"Wrong retained dimensions: {name}")
        for kind, rows in layers.items():
            if name not in rows:
                raise ValueError(f"Unknown retained {kind} illustration: {name}")
            row = rows[name]
            current = row.reshape(-1, 3) if kind == "memory" else cards.unit_vector(row)
            if not np.array_equal(cards._feature(kind, pixels), current):
                raise ValueError(f"Retained {kind} view changed: {name}")
        style = card_icon_render._style(name, styles)
        if not style or not np.array_equal(card_icon_render.render(pixels, *style, assets.sprites_dir()), icons.get(name)):
            raise ValueError(f"Retained memory artwork changed: {name}")
        result[name] = raw
    return result


def crop_match(source, other):
    """Require the same central illustration at one scale and position in all quadrants."""
    center = source[64:192, 64:192]
    best = None
    for width in range(64, 129, 2):
        sample = cv2.resize(center, (width, width), interpolation=cv2.INTER_AREA)
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(other, sample, cv2.TM_CCOEFF_NORMED))
        if best is None or score > best[0]:
            best = score, x, y, width, sample
    score, x, y, width, sample = best
    if score < .95:
        return None
    half = width // 2
    for i, j in product((0, half), repeat=2):
        a = sample[i:i+half, j:j+half]
        b = other[y+i:y+i+half, x+j:x+j+half]
        if (cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).std() < 15 or cv2.absdiff(a, b).mean() > 10
                or cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] < .95):
            return None
    return {"score": round(score, 5), "region": [x, y, width, width]}


def verified_views(requested, review, retained, sources):
    """A requested extra crop must be a verified pose of an existing label."""
    if requested - review.keys() or requested - retained.keys():
        raise ValueError("Extra views require reviewed labels and matching frozen originals")
    files, evidence = {}, {}
    for name in sorted(requested):
        raw = png(name, sources[name])
        a, b = [cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
                for blob in (retained[name], raw)]
        result = crop_match(a, b)
        if result:
            result["center_from"] = "stock"
        elif (result := crop_match(b, a)):
            result["center_from"] = "source"
        else:
            raise ValueError(f"Unconfirmed alternate crop: {name}")
        evidence[name] = result
        files[name + ".png"] = raw
    return files, evidence


def _probes(samples):
    """Use the reader's normalized cells, including half-pixel placement and edge crops."""
    from agent.production.vision import deck, prebuilt_card_art

    yield samples
    side = deck.GRID_ART_SIZE
    cells = samples.reshape(-1, side, side)
    center = ((side - 1) * .5,) * 2

    def transformed(scale, dx=0, dy=0):
        change = cv2.getRotationMatrix2D(center, 0, scale)
        change[:, 2] += (dx, dy)
        return np.stack([prebuilt_card_art.unit_vector(
            cv2.warpAffine(cell, change, (side, side), borderMode=cv2.BORDER_REPLICATE)) for cell in cells])

    for step in (.5, 1.):
        yield transformed(1 + 2 * step / side)
        for x, y in product((-step, 0, step), repeat=2):
            if x or y:
                yield transformed(1, x, y)
    # A one-cell crop combined with the half-pixel shift of resampling.
    for x, y in product((-1.5, 1.5), repeat=2):
        yield transformed(1 + 1 / side, x, y)


def screen_candidates(stock, supplied, probes, families):
    """Find harmful additions using the unchanged strong grid-art rule.

    Compare each candidate to stock *independently*. If several additions
    suppress each other's scores, removing one later must not make a
    different family appear uniquely correct.
    """
    from agent.production.vision import deck

    old_names, old = stock
    new_names, new = supplied
    prior = np.asarray([deck.base_asset(k) for k in old_names])
    proposed = np.asarray([deck.base_asset(k) for k in new_names])
    limit, gap = deck.GRID_ART_MIN, deck.GRID_ART_MARGIN
    reasons = {}
    for batch in probes:
        # Bound the largest score matrix to 128 rows. Roles compete as one family.
        for start in range(0, len(batch), 128):
            query = batch[start:start+128]
            actual = families[start:start+128, None]
            scores = query @ old.T
            ours = actual == prior
            correct = np.where(ours, scores, -2.).max(axis=1, keepdims=True)
            rivals = np.where(ours, -2., scores)
            top = prior[rivals.argmax(axis=1), None]
            first = rivals.max(axis=1, keepdims=True)
            second = np.where(prior == top, -2., rivals).max(axis=1, keepdims=True)
            known = (correct >= limit) & (correct - first >= gap)
            trials = query @ new.T
            lost = known & (correct - trials < gap)
            # Remove the true family to model missing artwork on update.
            same = top == proposed
            already = same & (first >= limit) & (first - second >= gap)
            other = np.where(same, second, first)
            wrong = (trials >= limit) & (trials - other >= gap) & ~already
            for i, j in zip(*np.nonzero((actual != proposed) & (lost | wrong)), strict=True):
                reason = "new_false_positive" if wrong[i, j] else "lost_correct"
                reasons.setdefault(new_names[j], {}).setdefault(reason, set()).add(str(actual[i, 0]))
    return {key: {why: sorted(values) for why, values in sorted(entry.items())}
            for key, entry in sorted(reasons.items())}


def split_views(stock, files, report):
    from agent.production.vision import deck

    labels = report["eligible_grid_and_sift"]
    deferred = {}
    if labels:
        rows = np.stack([deck._grid_norm(cv2.imdecode(np.frombuffer(files[k], np.uint8), cv2.IMREAD_COLOR))
                         for k in labels])
        names = [*stock[0], *labels]
        families = np.asarray([deck.base_asset(key) for key in names])
        probes = _probes(np.concatenate((stock[1], rows)))
        deferred = screen_candidates(stock, (labels, rows), probes, families)
    shared = set(labels) - deferred.keys()
    only = set(report["new_hand_and_memory"]) - shared
    report["grid_conflicts"] = deferred
    report["shared"] = sorted(shared)
    report["illustration_only"] = sorted(only)
    report["deferred"] = sorted(deferred.keys() - only)
    return {folder: {key + ".png": files[key] for key in sorted(keys)}
            for folder, keys in (("skill_cards", shared), ("skill_card_art", only)) if keys}


def deliver_views(folders, output, verify):
    if verify:
        if {p.name for p in output.iterdir()} != folders.keys():
            raise ValueError("Wrong supplement directories")
        for name, data in folders.items():
            if (output / name).is_symlink():
                raise ValueError("Unexpected linked supplement")
            deliver(data, output / name, True)
        return
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / "game_data_extra"
        staged.mkdir()
        for name, data in folders.items():
            deliver(data, staged / name, False)
        staged.rename(output)


def stock_views():
    from agent.production.vision import deck
    from agent.production.vision import prebuilt_card_art as cards
    from agent.production.vision import prebuilt_raw_cards as raw

    loaded = cards._load(None)
    if not loaded or cards.render_archive() is None:
        raise ValueError("Incompatible stock hand or memory index")
    grid = raw.load_grid(deck.GRID_ART_SIZE)
    path = raw._bundle("sift")
    if grid is None or path is None:
        raise ValueError("Missing stock grid or SIFT index")
    with np.load(path, allow_pickle=False) as archive:
        if grid[0] != raw._names(archive):
            raise ValueError("Mismatched grid and SIFT labels")
    return set(loaded[0]), grid


def role_images(batches, data, classification, bindings, enabled, occupied):
    """Join validated original art to playable characters without requiring a tower floor."""
    from skill_card_role_art import load_role_art

    roles = {row["id"] for row in data["Character"] if row.get("isPlayable") is True}
    active = {row["internal_id"] for row in classification["cards"]
              if str(row["business_id"]) in enabled and not row["upgraded"]}
    eligible = {row["assetId"] for row in data["ProduceCard"]
                if row["upgradeCount"] == 0 and row["id"] in active and row["isCharacterAsset"]
                and not row["libraryHidden"]}
    originals = {}
    for folder, pin in batches:
        for name, payload in load_role_art(Path(folder), pin, classification, bindings).items():
            if originals.setdefault(name, payload) != payload:
                raise ValueError(f"Conflicting role originals: {name}")

    result = {}
    for name, payload in originals.items():
        asset, role = name.rsplit("-", 1)
        if name in occupied or role not in roles or asset not in eligible:
            continue
        with Image.open(io.BytesIO(payload), formats=["PNG", "WEBP"]) as image:
            if image.width != image.height or image.width < 256:
                raise ValueError(f"Invalid original role illustration: {name}")
            if image.format == "PNG" and image.width == 256:
                result[name] = payload
            else:
                result[name] = _hand_png(image.convert("RGB"))
    return result, sorted(originals.keys() - result.keys())


def add_role_trial(folders, report, sprites, deferred, hold_render=(), hold_cell=()):
    render, cell = set(hold_render), set(hold_cell)
    held = set(deferred) | (render & cell)
    unknown = (held | render | cell) - sprites.keys()
    if unknown:
        raise ValueError(f"Unexpected deferred role: {sorted(unknown)}")
    added = sprites.keys() - held
    groups = {
        "skill_card_art": added - render - cell,
        "skill_card_art_no_render": added & render,
        "skill_card_art_no_cell": added & cell,
    }
    for folder, labels in groups.items():
        for label in sorted(labels):
            folders.setdefault(folder, {})[label + ".png"] = sprites[label]
    report["role_trial"] = {
        "usage": "LOCAL_VALIDATION_ONLY",
        "illustration_only": sorted(added), "deferred": sorted(held),
        "hold_render": sorted(added & render), "hold_cell": sorted(added & cell),
        "remaining": sorted(set(report["no_verified_source"]) - added),
    }


def build(assets, lineage, datasets, output=None, *, verify=False, stock_runtime=None, extra_views=(),
          role_datasets=(), defer_roles=(), hold_render=(), hold_cell=()):
    if verify and output is None:
        raise ValueError("--verify needs --output")
    if (defer_roles or hold_render or hold_cell) and not role_datasets:
        raise ValueError("Deferring role views needs --role-dataset")
    tables = ["ProduceCard", "Tower"]
    if role_datasets:
        tables.append("Character")
    data = read_master_tables(*tables)
    classification = json.loads((assets / "data/skill_card_classification.json").read_bytes())
    bindings, sources, _ = source_inventory(classification, lineage, datasets)
    rows = classification["cards"]
    active = [enabled_ids(assets / "resource/base/model" / path, rows, masked=view == "masked")
              for view, path in GALLERIES.items()]
    stock, grid = stock_views()
    enabled = set.intersection(*active)
    report = inventory(data["ProduceCard"], data["Tower"], rows, enabled,
                       bindings, stock, set(grid[0]))
    report["appearance"] = compare_existing(report.pop("existing"), sources)
    requested = set(extra_views)
    review = report["appearance"]["review_existing"]
    retained = retained_pngs(stock_runtime, stock.intersection(report["selected"]) | (requested & review.keys()))
    alternatives, report["additional_views"] = verified_views(requested, review, retained, sources)
    files = {name: retained[name] if name in retained else png(name, sources[name])
             for name in report["selected"]}
    folders = split_views(grid, files, report)
    if alternatives:
        folders["skill_card_views"] = alternatives
    if role_datasets:
        trial, skipped = role_images(role_datasets, data, classification, bindings, enabled, stock | sources.keys())
        add_role_trial(folders, report, trial, defer_roles, hold_render, hold_cell)
        report["role_trial"]["skipped"] = skipped
        report["role_trial"]["manifests"] = [pin for _, pin in role_datasets]
    if output is not None:
        deliver_views(folders, output, verify)
    used = report["shared"] + report["illustration_only"]
    report["bytes"] = sum(len(blob) for folder in folders.values() for blob in folder.values())
    report["retained_originals"] = sorted(retained.keys() & set(used))
    report["datasets"] = dict(Counter(sources[name][0] for name in sorted((set(used) - retained.keys()) | requested)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--stock-runtime", type=Path, help="Frozen runtime with original 256px cards and their existing manifest")
    parser.add_argument("--extra-view", action="append", default=[], help="Reviewed existing illustration with a different verified crop")
    parser.add_argument("--role-dataset", action="append", nargs=2, default=[], metavar=("DIRECTORY", "SHA256"),
                        help="Verified role_art_dir and role_manifest_sha256 from the extension builder")
    parser.add_argument("--defer-role", action="append", default=[], help="Role label to withhold after offline review")
    parser.add_argument("--hold-render", action="append", default=[], help="Withhold a role from framed memory icons")
    parser.add_argument("--hold-cell", action="append", default=[], help="Withhold a role from exam colour confirmation")
    parser.add_argument("--lineage", type=Path, help="Existing source inventory from the recognition audit")
    parser.add_argument("--dataset", action="append", type=Path, default=[], help="Pinned raw recognition source")
    parser.add_argument("--output", type=Path, help="Optional isolated candidate directory")
    parser.add_argument("--verify", action="store_true", help="Compare an existing candidate, never overwrite it")
    args = parser.parse_args()
    print(json.dumps(build(args.assets, args.lineage, args.dataset, args.output, verify=args.verify,
                           stock_runtime=args.stock_runtime, extra_views=args.extra_view,
                           role_datasets=args.role_dataset, defer_roles=args.defer_role,
                           hold_render=args.hold_render, hold_cell=args.hold_cell),
                     ensure_ascii=False, indent=2))
