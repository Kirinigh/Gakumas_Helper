"""Exercise the offline support update with synthetic PNGs, master rows and an existing compact bank."""
import json
from hashlib import sha256

import cv2
import numpy as np
import pytest
from PIL import Image

from tools.deployment import build_support_gallery as builder
from agent.production.vision import support_bank
from tools.deployment.compact_runtime import support_features


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _image(folder, name, seed):
    file = folder / (name + ".png")
    pixels = np.random.default_rng(seed).integers(0, 256, (128, 256, 4), dtype=np.uint8)
    Image.fromarray(pixels).save(file)
    return file


@pytest.fixture
def batch(tmp_path, monkeypatch):
    runtime, source, output = (tmp_path / name for name in ("base", "source", "result"))
    original = source / "originals"
    original.mkdir(parents=True)
    keys = ["img_general_csprt-2-0002_thumb-landscape", "img_general_csprt-2-0001_thumb-landscape"]
    cards = [dict(id=f"s_card-2-{number:04}", assetId=f"csprt-2-{number:04}", name=f"Support {number}",
                  type="SupportCardType_Vocal", planType="ProducePlanType_Plan2", characterIds=["role"],
                  rarity="SupportCardRarity_Sr", supportCardLevelLimitId="sr") for number in (2, 1)]
    levels = [dict(id="sr", rank=f"SupportCardLevelLimitRank__{n}" if n else "SupportCardLevelLimitRank_Unknown",
                   levelLimit=30 + 5*n) for n in range(5)]
    item = dict(id="pitem", originSupportCardId=cards[1]["id"], name="Item")
    event = dict(number=1, supportCardId=cards[1]["id"])
    data = dict(SupportCard=cards, SupportCardLevelLimit=levels, ProduceItem=[item], ProduceEventSupportCard=[event])
    monkeypatch.setattr(builder, "read_master_tables", lambda *names: {k: data[k] for k in names})
    monkeypatch.setattr(builder, "hiro_runtime_root", lambda: runtime)
    previous = _image(tmp_path, keys[0], 42)
    addition = _image(original, keys[1], 43)
    index = [{k: row[k] for k in ("id", "name", "type", "rarity")} for row in cards]
    (runtime / builder.SUPPORT).mkdir(parents=True)
    text = json.dumps({keys[0]: index[0]}, indent=1).replace("\n", "\r\n")
    (runtime / builder.INDEX).write_bytes(text.encode())
    support_features([previous], runtime / builder.FEATURES)
    catalog = runtime / builder.TABLES
    catalog.parent.mkdir(parents=True)
    catalog.write_bytes(b"native master")
    hashes = {path.as_posix(): sha256((runtime / path).read_bytes()).hexdigest()
              for path in (builder.INDEX, builder.FEATURES, catalog.relative_to(runtime))}
    _write(runtime / builder.MANIFEST, dict(files=hashes, source_revisions=dict(
        master=builder.HIRO_MASTER_REVISION, hiro=builder.HIRO_REVISION)))
    with Image.open(addition) as image:
        rgba = sha256(image.tobytes()).hexdigest()
    record = dict(id=cards[1]["id"], name=cards[1]["name"], native=cards[1], asset_id=cards[1]["assetId"],
                  index=index[1], native_item=item, levels=[30, 35, 40, 45, 50], events=[event],
                  official_object={"name": keys[1]}, texture_name=keys[1], image="originals/" + addition.name,
                  size=[256, 128], sha256=sha256(addition.read_bytes()).hexdigest(), rgba_sha256=rgba)
    _write(source / "source.json", dict(source="OFFICIAL_PC_SUPPORT_THUMB_LANDSCAPE", usage="LOCAL_VALIDATION_ONLY",
                                        master=builder.HIRO_MASTER_REVISION, stock=1, expected=2,
                                        mounted_table_sha256=hashes[builder.TABLES], records=[record]))
    return runtime, source, output, previous, addition


def test_support_update_preserves_the_stock_prefix_and_replays_raw_pixels(batch):
    runtime, source, output, previous, addition = batch
    result = builder.build(source, output)
    assert result["added"] == ["s_card-2-0001"]
    assert result["coverage"]["views"] == dict(hiro=2, qualifier=2, masked=2)
    assert builder.build(source, output, verify=True) == result
    assert len(support_bank.load(runtime / builder.SUPPORT).keys) == 1
    assert (output / builder.INDEX).read_bytes().startswith((runtime / builder.INDEX).read_bytes()[:-3] + b",\r\n")
    loaded = support_bank.load(output / builder.SUPPORT)
    assert loaded.keys == (previous.stem, addition.stem)
    assert loaded.opencv == cv2.__version__
    expected = output.parent / "full.npz"
    support_features([previous, addition], expected)
    assert expected.read_bytes() == (output / builder.FEATURES).read_bytes()
    before = json.loads((runtime / builder.MANIFEST).read_bytes())
    after = json.loads((output / builder.MANIFEST).read_bytes())
    for key in (builder.INDEX, builder.FEATURES):
        digest = sha256((output / key).read_bytes()).hexdigest()
        assert after["files"][key.as_posix()] == digest
        before["files"][key.as_posix()] = digest
    assert before == after
    with pytest.raises(ValueError, match="new support output"):
        builder.build(source, output)
    (output / builder.SUPPORT / previous.name).write_bytes(addition.read_bytes())
    with pytest.raises(ValueError, match="override"):
        builder.build(source, output, verify=True)


@pytest.mark.parametrize("fault,reason", [
    ("grade", "level limits"), ("id", "missing IDs"), ("wrong_art", "texture"), ("event", "event mismatch"),
    ("item", "item mismatch"), ("plan", "identity mismatch"), ("pixels", "image changed"),
    ("swapped", "Invalid support landscape"), ("duplicate", "exactly once"), ("prior", "base support input"),
    ("extra", "Unexpected support input"), ("table", "mounted master"),
])
def test_support_update_rejects_partial_or_conflicting_inputs_without_writing(batch, fault, reason):
    runtime, source, output, previous, addition = batch
    doc = json.loads((source / "source.json").read_bytes())
    row = doc["records"][0]
    if fault == "grade":
        row["levels"][-1] += 1
    elif fault == "id":
        row["id"] = "s_card-3-0001"
    elif fault == "wrong_art":
        row["texture_name"] = previous.stem
    elif fault == "event":
        row["events"][0]["number"] += 1
    elif fault == "item":
        row["native_item"]["originSupportCardId"] = "s_card-2-0002"
    elif fault == "plan":
        row["native"]["planType"] = "ProducePlanType_Plan1"
    elif fault in ("pixels", "swapped"):
        addition.write_bytes(previous.read_bytes())
        if fault == "swapped":
            row["sha256"] = sha256(addition.read_bytes()).hexdigest()
    elif fault == "duplicate":
        doc["records"].append(row)
    elif fault == "prior":
        (runtime / builder.FEATURES).write_bytes(b"changed")
    elif fault == "extra":
        _image(addition.parent, "extra", 44)
    else:
        doc["mounted_table_sha256"] = "0" * 64
    _write(source / "source.json", doc)
    with pytest.raises(ValueError, match=reason):
        builder.build(source, output)
    assert not output.exists()
