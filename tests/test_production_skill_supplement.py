"""Offline overlay tests use synthetic pixels, without a client or network."""
import io
import json
import hashlib
import importlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools/card-embedding"))
    return importlib.import_module("build_production_skill_supplement")


def test_keep_only_exact_visible_enabled_illustrations_without_replacing_either_stock_view(builder):
    rows, labels, bindings = [], [], {}
    for n, (key, asset) in enumerate([("a", "act"), ("b", "men"), ("hidden", "ido"), ("off", "trouble")]):
        rows.append(dict(id=key, assetId=asset, upgradeCount=0, libraryHidden=key == "hidden",
                         isCharacterAsset=key == "a"))
        labels.append(dict(business_id=n, upgraded=False, internal_id=key, asset_id=asset))
        bindings[key, 0] = asset, key == "a", {"act-one", "act-two", "act-old"} if key == "a" else {asset}
    towers = [{"id": f"tower-{name}"} for name in ("one", "two", "new")]
    active = {"0", "1", "2"}
    result = builder.inventory(rows, towers, labels, active, bindings, {"act-one", "act-two"}, {"act-one"})
    assert result["selected"] == ["act-two", "men"]
    assert result["existing"] == ["act-one", "act-two"]
    assert result["new_hand_and_memory"] == ["men"]
    assert result["eligible_grid_and_sift"] == ["act-two", "men"]
    assert result["no_verified_source"] == ["act-new", "trouble"]
    assert result["families"] == 2
    labels[1]["asset_id"] = "act"
    with pytest.raises(ValueError, match="identity"):
        builder.inventory(rows, towers, labels, active, bindings, set(), set())


def test_upgraded_reference_alone_does_not_supply_a_base_card(builder):
    cards = [dict(id="card", assetId="art", isCharacterAsset=False, libraryHidden=False, upgradeCount=g) for g in (0, 1)]
    labels = [dict(business_id=11, upgraded=True, internal_id="card", asset_id="art")]
    bound = {("card", 1): ("art", False, {"art"})}
    result = builder.inventory(cards, [{"id": "tower-foo"}], labels, {"11"}, bound, set(), set())
    assert not result["selected"] and result["no_verified_source"] == ["art"]


@pytest.mark.parametrize("fault", [None, "conflict", "preview"])
def test_multiple_verified_batches_can_add_playable_roles_before_their_first_tower(
        builder, monkeypatch, tmp_path, fault):
    import skill_card_role_art

    active, other = "art-first", "art-second"
    data = {
        "ProduceCard": [dict(id=name, upgradeCount=0, assetId=name, isCharacterAsset=name != "shared",
                             libraryHidden=name == "hidden") for name in ("art", "hidden", "disabled", "shared")],
        "Character": [dict(id=role, isPlayable=role != "inactive") for role in ("first", "second", "inactive")],
        "Tower": [{"id": "tower-old", "characterId": "old"}],
    }
    classification = {"cards": [
        dict(business_id=i, internal_id=name, upgraded=plus)
        for i, (name, plus) in enumerate([("art", False), ("hidden", False), ("disabled", True), ("shared", False)])
    ]}
    bindings = object()
    payload = io.BytesIO()
    size = 72 if fault == "preview" else 256
    Image.new("RGBA", (size, size), (1, 2, 3, 255)).save(payload, format="PNG")
    png = payload.getvalue()
    payload = io.BytesIO()
    Image.new("RGB", (512, 512), (45, 20, 31)).save(payload, format="WEBP", lossless=True)
    webp = payload.getvalue()
    skipped = ["art-inactive", "art-unknown", "hidden-first", "disabled-first", "shared-first"]

    def read(folder, pin, cls, source):
        assert cls is classification and source is bindings and folder == tmp_path / pin
        if pin == "a":
            return {active: png, **dict.fromkeys(skipped, png)}
        return {active: webp if fault == "conflict" else png, other: webp}

    monkeypatch.setattr(skill_card_role_art, "load_role_art", read)
    batches = [(tmp_path / pin, pin) for pin in ("a", "b")]
    args = (batches, data, classification, bindings, {"0", "1", "2", "3"})
    if fault:
        with pytest.raises(ValueError, match="Conflicting|Invalid original"):
            builder.role_images(*args, set())
    else:
        files, excluded = builder.role_images(*args, set())
        assert excluded == sorted(skipped) and set(files) == {active, other}
        assert files[active] == png
        with Image.open(io.BytesIO(files[other])) as image:
            assert image.format == "PNG" and image.size == (256, 256) and image.getpixel((0, 0)) == (45, 20, 31)
        retained, unused = builder.role_images(*args, {other})
        assert retained == {active: png} and unused == sorted([*skipped, other])


def test_role_trial_keeps_reviewed_holds_separate_from_primary_art_and_grid(builder):
    names = ["one-new", "two-new", "other"]
    report = {"no_verified_source": names}
    folders = {"skill_cards": {"grid.png": b"shared"}, "skill_card_art": {"old.png": b"base"}}
    trial = {"one-new": b"one", "two-new": b"two"}
    with pytest.raises(ValueError, match="Unexpected deferred"):
        builder.add_role_trial(folders, report, trial, ["old"])
    with pytest.raises(ValueError, match="needs --role-dataset"):
        builder.build(None, None, [], defer_roles=["two-new"])
    builder.add_role_trial(folders, report, trial, ["two-new"])
    assert folders == {"skill_cards": {"grid.png": b"shared"},
                       "skill_card_art": {"old.png": b"base", "one-new.png": b"one"}}
    assert report["no_verified_source"] == names
    assert report["role_trial"] == {
        "usage": "LOCAL_VALIDATION_ONLY",
        "hold_render": [], "hold_cell": [],
        "illustration_only": ["one-new"], "deferred": ["two-new"], "remaining": ["other", "two-new"],
    }


def test_conflicting_views_share_one_physical_original_per_role(builder):
    trial = {"one": b"all", "two": b"unframed", "three": b"no cell", "four": b"deferred"}
    folders, report = {}, {"no_verified_source": sorted(trial)}
    builder.add_role_trial(folders, report, trial, [], ["two", "four"], ["three", "four"])
    assert folders == {"skill_card_art": {"one.png": b"all"},
                       "skill_card_art_no_render": {"two.png": b"unframed"},
                       "skill_card_art_no_cell": {"three.png": b"no cell"}}
    assert report["role_trial"]["remaining"] == ["four"]
    assert report["role_trial"]["hold_render"] == ["two"]
    assert report["role_trial"]["hold_cell"] == ["three"]


def test_original_bytes_dimensions_and_name_must_match_before_scaling(builder, tmp_path):
    path = tmp_path / "pic.webp"
    Image.new("RGBA", (512, 512), (25, 3, 8, 223)).save(path, lossless=True)
    row = dict(asset_name="pic", width=512, height=512, mode="RGBA", sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    entry = ("test", path, row)
    with Image.open(io.BytesIO(builder.png("pic", entry))) as img:
        assert img.size == (256, 256) and img.mode == "RGB"
    with pytest.raises(ValueError, match="illustration"):
        builder.png("other", entry)
    row["height"] = 256
    with pytest.raises(ValueError, match="illustration"):
        builder.png("pic", entry)
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        builder.png("pic", entry)


def test_matching_name_still_detects_a_different_picture_but_not_a_nearby_role(builder, monkeypatch):
    from agent.production.vision import memory_icons, prebuilt_card_art

    rng = np.random.default_rng(50)
    rgb = rng.integers(50, 210, (24, 24, 3), np.uint8)
    ids = ["act-0_001-aaaa", "act-0_001-bbbb", "men-0_002", "sup-0_003"]
    imgs = [rgb + rng.integers(0, 4, rgb.shape, np.uint8), rgb, 255 - rgb, rgb // 3]
    bank = np.stack([memory_icons._art_feat(im[:, :, ::-1], 0) for im in imgs]).astype(np.uint8)
    original = bank.copy()
    monkeypatch.setattr(prebuilt_card_art, "_load", lambda _: (ids, bank))
    monkeypatch.setattr(builder, "verified_image", lambda key, entry: Image.fromarray(rgb))
    sources = dict.fromkeys(ids)
    report = builder.compare_existing(ids, sources)
    assert report["compared"] == 4
    assert report["review_existing"].keys() == {"men-0_002", "sup-0_003"}
    assert report["review_existing"]["men-0_002"]["closest"] == ids[1]
    np.testing.assert_array_equal(bank, original)


def test_second_framing_must_agree_on_every_quadrant_of_the_same_crop(builder, monkeypatch):
    source = np.random.default_rng(51).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    other = np.zeros_like(source)
    other[34:130, 53:149] = cv2.resize(source[64:192, 64:192], (96, 96), interpolation=cv2.INTER_AREA)
    saved = {"reviewed": cv2.imencode(".png", source)[1].tobytes()}
    inputs = {"reviewed": object()}
    monkeypatch.setattr(builder, "png", lambda *_: cv2.imencode(".png", other)[1].tobytes())
    images, records = builder.verified_views({"reviewed"}, inputs, saved, inputs)
    assert list(images) == ["reviewed.png"]
    assert records["reviewed"] == {"score": 1., "region": [53, 34, 96, 96], "center_from": "stock"}
    assert builder.crop_match(np.full_like(source, 80), np.full_like(other, 80)) is None
    with pytest.raises(ValueError, match="reviewed"):
        builder.verified_views({"new"}, inputs, saved, inputs)
    with pytest.raises(ValueError, match="frozen"):
        builder.verified_views({"reviewed"}, inputs, {}, inputs)
    other[34:82, 53:101] = 0
    with pytest.raises(ValueError, match="Unconfirmed"):
        builder.verified_views({"reviewed"}, inputs, saved, inputs)


def test_new_grid_pixels_cannot_win_against_an_absent_family_or_erase_a_clear_hit(builder):
    # Each row tests an independent query direction. Two additions that could
    # suppress one another must both be evaluated against the same stock.
    old = (["one", "two"], np.array([[.91, .35, .20], [.70, .30, .10]]))
    new = (["rival", "other", "same-hrnm"], np.array([[.8, .30, .1], [.3, .82, .11], [.2, .81, .9]]))
    results = builder.screen_candidates(old, new, [np.eye(3)], np.asarray(["one", "unknown", "same"]))
    assert results == {
        "rival": {"lost_correct": ["one"]},
        "other": {"new_false_positive": ["unknown"]},
        "same-hrnm": {"new_false_positive": ["unknown"]},
    }


def test_illustration_only_fallback_stays_separate_and_is_reproducible(builder, tmp_path, monkeypatch):
    grid = (["stock", "other"], np.zeros((2, 36 * 36), np.float32))
    report = dict(new_hand_and_memory=["common", "risk", "known-grid"],
                  eligible_grid_and_sift=["common", "risk", "redundant"])
    stream = io.BytesIO()
    Image.new("RGB", (256, 256)).save(stream, format="PNG")
    files = dict.fromkeys(["common", "risk", "known-grid", "redundant"], stream.getvalue())
    monkeypatch.setattr(builder, "screen_candidates", lambda *a: {"risk": {}, "redundant": {}})
    groups = builder.split_views(grid, files, report)
    assert set(groups["skill_cards"]) == {"common.png"}
    assert set(groups["skill_card_art"]) == {"known-grid.png", "risk.png"}
    assert report["deferred"] == ["redundant"]
    destination = tmp_path / "candidate"
    builder.deliver_views(groups, destination, False)
    builder.deliver_views(groups, destination, True)
    with pytest.raises(FileExistsError):
        builder.deliver_views(groups, destination, False)
    (destination / "skill_card_art/risk.png").write_bytes(b"other")
    with pytest.raises(ValueError, match="content"):
        builder.deliver_views(groups, destination, True)


@pytest.mark.parametrize("fault", [None, "pixels", "file", "render"])
def test_only_retained_originals_matching_every_view_can_be_reused(builder, tmp_path, monkeypatch, fault):
    from agent.production.vision import card_icon_render
    from agent.production.vision import prebuilt_card_art as bank

    key = "img_general_skillcard_act-0_001"
    name = f"assets/pack/cards/{key}.png"
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    im = np.random.default_rng(77).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    payload = cv2.imencode(".png", im)[1].tobytes()
    path.write_bytes(payload if fault != "file" else payload + b"changed")
    record = {"files": {name: hashlib.sha256(payload).hexdigest()}}
    (tmp_path / "runtime-manifest.json").write_text(json.dumps(record), encoding="utf-8")
    tile = np.zeros((48, 48, 3), np.uint8)
    monkeypatch.setattr(card_icon_render, "templates", lambda: ([key], tile[None]))
    monkeypatch.setattr(card_icon_render, "_styles", lambda: {key: ("N", "ActiveSkill")})
    monkeypatch.setattr(card_icon_render, "render", lambda *a: tile + int(fault == "render"))
    from agent.production.vision.hand_slots import CARD_SCALE, CARD_OFFSET

    w, h = (int(size / CARD_SCALE) for size in CARD_OFFSET)
    hand = cv2.cvtColor(im[-h:, 128-w:128], cv2.COLOR_BGR2GRAY)
    inner = cv2.cvtColor(im[64:192, 64:192], cv2.COLOR_BGR2GRAY)
    data = {
        "hand": cv2.resize(hand, (28, 74), interpolation=cv2.INTER_AREA).ravel(),
        "enchant": cv2.resize(inner, (24, 24), interpolation=cv2.INTER_AREA).ravel(),
        "memory": bank._feature("memory", im).reshape(24, 24, 3).astype(np.uint8),
    }
    if fault == "pixels":
        data["enchant"][0] ^= 1
    monkeypatch.setattr(bank, "_load", lambda kind: ([key], data[kind][None]))
    if fault:
        reason = {"file": "SHA-256", "pixels": "enchant", "render": "memory artwork"}[fault]
        with pytest.raises(ValueError, match=reason):
            builder.retained_pngs(tmp_path, {key})
    else:
        assert builder.retained_pngs(tmp_path, {key}) == {key: payload}


def test_unrefreshed_master_is_not_misread_as_an_empty_base(builder, monkeypatch):
    from agent.production.vision import prebuilt_card_art

    monkeypatch.setattr(prebuilt_card_art, "_load", lambda _: None)
    with pytest.raises(ValueError, match="Incompatible"):
        builder.stock_views()
