import gzip
import json
import hashlib
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("support_check", Path(__file__).parents[1] / "tools/card-embedding/check_support_card_updates.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def write(p, obj):
    raw = json.dumps(obj).encode()
    p.write_bytes(gzip.compress(raw) if p.suffix == ".gz" else raw)
    return p


def card(n):
    return dict(id=f"s_card-3-{n:04}", name=str(n), type="Vo", rarity="SSR", assetId=f"csprt-3-{n:04}")


def art(n, state="ADD"):
    return dict(
        name="img_general_" + card(n)["assetId"] + "_thumb-landscape",
        state=state,
        uploadVersionId=705100,
        objectName=f"obj{n}",
        size=3,
        md5=hashlib.md5(b"img", usedforsecurity=False).hexdigest(),
    )


def sources(tmp_path):
    base = write(tmp_path / "base.json", {art(1)["name"]: card(1)})
    master = write(tmp_path / "SupportCard.yaml.gz", [card(1), card(2)])
    return master, base


def delta(tmp_path, rows, version=99, host=audit.URL):
    return write(tmp_path / f"{version}.json.gz", dict(revision=[version, 1], urlFormat=host, assetBundleList=rows))


def test_download_only_missing_landscapes_then_reuse_and_rebind(tmp_path, monkeypatch):
    master, index = sources(tmp_path)
    packed = delta(tmp_path, [art(1), art(2), art(3), dict(name="img_general_csprt-3-0002_full"), dict(name="img_general_pitem_2-139")])
    seen = []
    monkeypatch.setattr(audit, "download", lambda url, size: seen.append(url) or b"img")
    args = master, index, [packed], tmp_path / "bundles"
    assert [r["status"] for r in audit.inspect(*args)["review"]] == ["pending", "pending"]
    assert not seen
    result = audit.inspect(*args, fetch=True)["review"]
    assert [(r["id"], r["reason"], r["status"]) for r in result] == [
        (card(2)["id"], "missing", "downloaded"),
        (None, "awaiting_master", "downloaded"),
    ]
    write(master, [card(1), card(2), card(3)])
    done = audit.inspect(*args, fetch=True)["review"]
    assert [(r["id"], r["status"]) for r in done] == [(card(n)["id"], "cached") for n in (2, 3)]
    assert seen == [audit.URL.format(o=f"obj{i}") for i in (2, 3)]


def test_backlog_without_delta_and_existing_update(tmp_path):
    master, index = sources(tmp_path)
    report = audit.inspect(master, index, [], tmp_path)["review"]
    assert [(r["id"], r["status"]) for r in report] == [(card(2)["id"], "missing_object")]
    prior = delta(tmp_path, [art(1), art(2)])
    recent = delta(tmp_path, [art(1, "UPDATE"), art(2, "REMOVE")], 100)
    changed, removed = audit.inspect(master, index, [recent, prior], tmp_path)["review"]
    assert changed["reason"] == "changed" and removed["status"] == "withdrawn"


def test_conflict_tampering_and_bad_download_do_not_skip_other_cards(tmp_path, monkeypatch):
    master, index = sources(tmp_path)
    packed = delta(tmp_path, [art(1), art(2), art(3), art(4), dict(art(4), objectName="other"), dict(art(5), objectName="../unsafe")])
    write(index, {art(1)["name"]: card(2)})
    monkeypatch.setattr(audit, "download", lambda url, size: b"bad" if url.endswith("obj2") else b"img")
    args = master, index, [packed], tmp_path / "store"
    rows = audit.inspect(*args, fetch=True)["review"]
    assert [r["status"] for r in rows] == ["identity_conflict", "failed", "downloaded", "object_conflict", "failed"]
    assert not (args[-1] / "obj2.unity3d").exists()
    saved = args[-1] / "obj3.unity3d"
    saved.write_bytes(b"bad")
    assert audit.inspect(*args, fetch=True)["review"][2]["status"] == "failed"
    assert saved.read_bytes() == b"bad"
    with pytest.raises(ValueError, match="host"):
        audit.inspect(master, index, [delta(tmp_path, [art(2)], host="https://other.invalid/{o}")], tmp_path, fetch=True)


def test_wrong_native_id_never_fills_the_wrong_card_or_blocks_the_next(tmp_path, monkeypatch):
    master, index = sources(tmp_path)
    write(master, [card(1), dict(card(2), id=card(8)["id"]), card(3)])
    monkeypatch.setattr(audit, "download", lambda url, size: b"img")
    report = audit.inspect(master, index, [delta(tmp_path, [art(2), art(3)])], tmp_path, fetch=True)
    assert [row["status"] for row in report["review"]] == ["identity_conflict", "downloaded"]
    assert not (tmp_path / "obj2.unity3d").exists()
