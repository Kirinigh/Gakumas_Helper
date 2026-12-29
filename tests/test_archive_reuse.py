import json
import zipfile

import pytest

from tools.deployment import file_update as update
from tools.deployment import build_release_asset as builder
from tools.deployment.archive_reuse import PublishedInput

REPO = "https://example.org/approved"
VERSION = "v1.0.9"


def write(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(raw if isinstance(raw, bytes) else json.dumps(raw).encode())


def client(root, version):
    write(root / "GAKUMAS_HELPER_BUILD.json", {"derived_version": version})
    write(root / "interface.json", {"version": version})
    write(root / "agent/部署.py", b"same" * 81)
    write(root / "agent/runtime.py", b"left")
    write(root / "agent/empty.py", b"")
    write(root / "libs/MFAAvalonia.Core.dll", b"frozen core")
    write(root / "python/Lib/site-packages/cv2/test.pyd", b"static data")
    write(root / "python/Lib/site-packages/pip/__init__.py", b"release tooling")
    write(root / "python/Lib/site-packages/numpy/test.pyd", b"static data")
    return update.write_state(root, version)


@pytest.fixture
def archive(tmp_path):
    a = tmp_path / "assets"
    a.mkdir()
    old = tmp_path / "previous"
    new = tmp_path / "current"
    state = client(old, VERSION)
    client(new, "v1.0.10")
    z = a / f"MaaGakumasu-win-x86_64-{VERSION}.zip"
    builder._write_deterministic_zip(old, z)
    groups = update._repair_packs(old, a, state, state)
    file_update = dict(target=state, state_sha256=update.digest(old / update.STATE), delta={"repairs": groups})
    rev = "e" * 40
    manifest = dict(application=dict(source_revision=rev),
                    release=dict(asset=z.name, asset_sha256=update.digest(z), version=VERSION, repository=REPO),
                    file_update=file_update)
    write(a / f"GakumasHelper-release-{VERSION}.json", manifest)
    receipt = tmp_path / "verified-publication.json"
    write(receipt, dict(status="PASS_PUBLISHED", version=VERSION, revision=rev,
                        url=f"{REPO}/releases/tag/{VERSION}", refs={f"refs/tags/{VERSION}": rev},
                        assets={p.name: dict(size=p.stat().st_size, sha256=update.digest(p)) for p in a.iterdir()}))
    return receipt, old, new, z


def test_mixed_archive_keeps_equivalent_bytes(archive, tmp_path):
    receipt, old, new, _ = archive
    reuse = PublishedInput(receipt, REPO, old, VERSION)
    (new / "agent/empty.py").unlink()
    write(new / "agent/runtime.py", b"turn")
    write(new / "agent/新增.py", b"next")
    state = update.write_state(new, "v1.0.10")
    normal, fast = tmp_path / "a.zip", tmp_path / "b.zip"
    builder._write_deterministic_zip(new, normal)
    builder._write_deterministic_zip(new, fast, reuse=reuse)
    assert fast.read_bytes() == normal.read_bytes()
    with zipfile.ZipFile(fast) as z:
        assert "agent/empty.py" not in z.namelist()
        assert z.read("agent/runtime.py") == b"turn"
        assert z.read("agent/新增.py") == b"next"
    builder._validate_written_zip(new, fast, expected_mfa_core_sha256=state["files"]["libs/MFAAvalonia.Core.dll"])


@pytest.mark.parametrize("failure", ["version", "repository", "source", "state", "zip", "repair", "manifest"])
def test_cache_rejects_mismatches(archive, tmp_path, failure):
    receipt, old, new, z = archive
    data = json.loads(receipt.read_bytes())
    if failure in ("version", "source", "repository"):
        data[dict(version="version", source="revision", repository="url")[failure]] = "invalid"
        write(receipt, data)
    elif failure == "state":
        write(old / update.STATE, b"{}")
    else:
        path = z if failure == "zip" else next(z.parent.glob("*cv.gkhrepair" if failure == "repair" else "*.json"))
        b = path.read_bytes()
        write(path, b[:-1] + bytes([b[-1] ^ 1]))
    with pytest.raises(ValueError):
        reuse = PublishedInput(receipt, REPO, old, VERSION)
        if failure == "repair":
            p = tmp_path / "out"
            p.mkdir()
            update.build_adjacent(new, old, p, reuse=reuse)
        else:
            builder._write_deterministic_zip(new, tmp_path / "out.zip", reuse=reuse)


def test_repair_fallback_and_delta_integrity(archive, tmp_path):
    receipt, old, new, _ = archive
    reuse = PublishedInput(receipt, REPO, old, VERSION)
    write(new / "python/Lib/site-packages/numpy/test.pyd", b"change data")
    update.write_state(new, "v1.0.10")
    regular, fast = tmp_path / "regular", tmp_path / "fast"
    regular.mkdir()
    fast.mkdir()
    baseline = update.build_adjacent(new, old, regular)
    reused = update.build_adjacent(new, old, fast, reuse=reuse)
    assert baseline == reused
    assert set(reused["delta"]["repairs"]) == {"cv", "pip-yaml"}
    for f in regular.iterdir():
        assert f.read_bytes() == (fast / f.name).read_bytes()
    with zipfile.ZipFile(fast / reused["delta"]["asset"]) as z:
        assert z.read("python/Lib/site-packages/numpy/test.pyd") == b"change data"


def test_bad_candidate_is_not_repaired_by_good_old_archive(archive, tmp_path):
    receipt, old, new, _ = archive
    reuse = PublishedInput(receipt, REPO, old, VERSION)
    write(new / "agent/runtime.py", b"oops")
    with pytest.raises(ValueError, match="actual package bytes"):
        update.build_adjacent(new, old, tmp_path, reuse=reuse)



def test_smaller_group_is_regenerated_instead_of_reusing_stale_members(archive, tmp_path):
    receipt, old, new, _ = archive
    reuse = PublishedInput(receipt, REPO, old, VERSION)
    # The old repair archive still includes interface.json, which has changed.
    group = reuse.groups["pip-yaml"]
    with zipfile.ZipFile(reuse.directory / group["name"]) as z:
        assert "interface.json" in z.namelist()
    out = tmp_path / "build"
    out.mkdir()
    fresh = update.build_adjacent(new, old, out, reuse=reuse)
    obj = fresh["delta"]["repairs"]["pip-yaml"]
    assert obj["sha256"] != group["sha256"]
    with zipfile.ZipFile(out / obj["name"]) as z:
        assert z.namelist() == ["python/Lib/site-packages/pip/__init__.py"]


def test_changed_managed_dependency_rejects_before_copy(archive, tmp_path):
    receipt, old, new, _ = archive
    reuse = PublishedInput(receipt, REPO, old, VERSION)
    write(old / "agent/runtime.py", b"modified")
    with pytest.raises(ValueError, match="actual package bytes"):
        update.build_adjacent(new, old, tmp_path, reuse=reuse)


def qualify(source, previous=VERSION):
    build = json.loads((source / "GAKUMAS_HELPER_BUILD.json").read_bytes())
    build.update(update_contract={"file_update_protocol": 1, "repository": REPO, "previous_channel_version": previous},
                 mfa_core={"payload": {"sha256": update.digest(source / "libs/MFAAvalonia.Core.dll")}},
                 source={"public_previous_revision": "e" * 40})
    write(source / "GAKUMAS_HELPER_BUILD.json", build)
    update.write_state(source, build["derived_version"])
    return build


def test_default_writer_reuses_only_verified_prior_data(archive, tmp_path, monkeypatch):
    receipt, old, new, _ = archive
    build = qualify(new)
    fast = tmp_path / "fast"
    fast.mkdir()
    plain = tmp_path / "plain"
    plain.mkdir()
    sources = []
    original = PublishedInput.discover

    def discover(base, pair):
        result = original(base, pair)
        sources.append(result)
        return result

    monkeypatch.setattr(PublishedInput, "discover", staticmethod(discover))
    meta = builder.write_program_archives(new, fast / "program.zip", build, previous_candidate=old)
    assert len(sources) == 1
    import sys
    if sys.version_info[:2] == (3, 12) and sys.implementation.name == "cpython":
        expected = {k for k, h in meta["target"]["files"].items() if meta["delta"]["base"]["files"].get(k) == h}
        assert expected == {"agent/runtime.py", "agent/部署.py", "agent/empty.py", "libs/MFAAvalonia.Core.dll",
                            "python/Lib/site-packages/pip/__init__.py", "python/Lib/site-packages/cv2/test.pyd",
                            "python/Lib/site-packages/numpy/test.pyd"}
        assert sources[0].members_copied == len(expected)
    assert sources[0].groups_copied == 2
    receipt.rename(receipt.with_suffix(".away"))
    ordinary = builder.write_program_archives(new, plain / "program.zip", build, previous_candidate=old)
    assert meta == ordinary
    assert all(update.digest(plain / k.name) == update.digest(k) for k in fast.iterdir())
    with pytest.raises(builder.ReleaseBuildError, match="already exists"):
        builder.write_program_archives(new, fast / "program.zip", build, previous_candidate=old)


@pytest.mark.parametrize("bad", ["revision", "other_version", "two_receipts", "archive"])
def test_recognized_bad_source_cannot_be_silently_accepted(archive, tmp_path, bad):
    receipt, old, new, package = archive
    build = qualify(new)
    if bad == "revision":
        build["source"]["public_previous_revision"] = "d" * 40
    elif bad == "other_version":
        build["update_contract"]["previous_channel_version"] = "v1.0.8"
    elif bad == "two_receipts":
        write(tmp_path / "publication/verified-publication.json", receipt.read_bytes())
    else:
        write(package, b"corrupt")
    with pytest.raises((builder.ReleaseBuildError, ValueError)):
        builder.write_program_archives(new, tmp_path / "program.zip", build, previous_candidate=old)
    assert not (tmp_path / "program.zip").exists()


def test_no_base_and_forced_full_still_verify_archive(archive, tmp_path):
    _, old, new, package = archive
    build = qualify(new)
    write(package, b"not a valid optional archive")
    for name, base in (("initial", None), ("explicit", old)):
        output = tmp_path / (name + ".zip")
        report = builder.write_program_archives(new, output, build, previous_candidate=base, require_full=base is not None)
        assert report["delta"] is None
        assert report["target"] == update.load_state(new)
        with zipfile.ZipFile(output) as z:
            assert z.testzip() is None
