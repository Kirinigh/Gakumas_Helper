import json
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from agent.arena_winrate.adapter import PROTOCOL_VERSION
from agent.arena_winrate.upstream_component import (
    ArenaComponentError,
    ArenaComponentManager,
    _inspect_bundle,
    _component_version_key,
)
from agent.arena_winrate.p_item_text_component import bind_reference, load_reference

COMMIT = "c" * 40
HOST = "public-test"
TEXT_ASSET = Path(__file__).parents[1] / "assets/data/p_item_detail_text.json"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def write_bundle(path, items, reference=None):
    write_json(path / "manifest.json", {
        "schema_version": 1, "project": "gakumas-tools", "commit": COMMIT,
        "adapter_protocol_version": PROTOCOL_VERSION,
        "component_update": {"schema_version": 1, "host_revision": HOST},
    })
    for name in ("node.exe", "runner.mjs", "scoring.mjs"):
        (path / name).write_text("fixture", encoding="utf-8")
    data = path / "node_modules/gakumas-data/json"
    write_json(data / "stages.json", [
        {"id": stage, "type": "contest", "season": 1, "stage": stage,
         "name": str(stage), "plan": "sense", "preview": False, "criteria": "0.45,0.35,0.2",
         "turnCounts": "6,4,2", "firstTurns": "1,0,0", "effects": "", "linkTurnCounts": ""}
        for stage in (1, 2, 3)
    ])
    write_json(data / "p_items.json", items)
    if reference is not None:
        bind_reference(path, reference, host_revision=HOST)


@pytest.mark.parametrize("network_stalls", (False, True))
def test_stale_active_engine_uses_packaged_text_when_network_is_down(tmp_path, monkeypatch, network_stalls):
    package = load_reference(TEXT_ASSET)
    rows = [row for row in package["rows"] if row["id"] in (526, 527)]
    assert len(rows) == 2
    items = [row["active"] for row in rows]
    older = {"schema_version": 1, "revision": "text-v1", "rows": rows[:1]}
    bundle = tmp_path / "bundled-ris"
    write_bundle(bundle, items)
    cache = tmp_path / "cache"
    old_dir = cache / "versions" / _component_version_key(COMMIT, HOST, older["revision"])
    write_bundle(old_dir, items, older)
    source = Mock()
    text_source = Mock()
    entered = Event()
    release_request = Event()
    returned = Event()

    def discover():
        entered.set()
        try:
            if network_stalls:
                release_request.wait(3)
            raise ArenaComponentError("fixture network offline")
        finally:
            returned.set()

    source.discover_production_commit.side_effect = discover
    manager = ArenaComponentManager(
        cache_root=cache, source=source, text_source=text_source, host_revision=HOST,
        text_reference_path=TEXT_ASSET, validator=lambda path, _: _inspect_bundle(path),
        update_timeout_seconds=1.0,
    )
    monkeypatch.setattr(manager, "_validate_shared_card_embeddings", lambda: None)
    manager._activate(_inspect_bundle(old_dir))
    try:
        result = manager.resolve(bundle, "latest")
    finally:
        release_request.set()
    assert entered.is_set() and returned.wait(2)
    assert result.commit == COMMIT and result.season.season == 1 and result.update_activated
    assert result.bundle_dir != old_dir
    assert manager._load_active().text_revision == package["revision"]
    assert load_reference(result.bundle_dir / "p_item_detail_text.json") == package
    assert load_reference(old_dir / "p_item_detail_text.json") == older
    text_source.fetch_latest_reference.assert_not_called()
    source.materialize_source.assert_not_called()


def _season_pair(root, monkeypatch, *, text_matches=True, broken_stage=False):
    from agent.arena_winrate import season_supplement as supplement
    from agent.arena_winrate import upstream_component as component

    row = next(r for r in load_reference(TEXT_ASSET)["rows"] if r["id"] == 536)
    old_item = dict(row["active"], effects="")
    new_item = dict(row["active"], effects="at:startOfStage { fixedStamina-=1; limit:1 }")
    older = {"schema_version": 1, "revision": "text-v16", "rows": [dict(row, active=old_item)]}
    newer = {"schema_version": 1, "revision": "text-v17", "rows": [dict(row, active=new_item)]}
    text_path = root / "text.json"
    write_json(text_path, newer if text_matches else older)
    cache = root / "cache"
    previous = cache / "versions" / _component_version_key(COMMIT, HOST, older["revision"])
    package = root / "shipped"
    write_bundle(previous, [old_item], older)
    write_bundle(package, [new_item])
    write_json(package / "manifest.json", dict(_manifest(package), commit="d" * 40))
    stages = Path("node_modules/gakumas-data/json/stages.json")
    rows = supplement.released_58_rows()
    for item in rows:
        del item["seasonSource"]
    rows[0]["effects"] = "at:cardUsed { if:cardSourceType==pIdol { concentrationMultiplier+=0.5; ttl:3 }; limit:4 }"
    historical = [dict(r, season=57, id=r["id"] - 3) for r in rows]
    write_json(package / stages, historical + rows)
    write_json(previous / stages, historical + [dict(r, preview=True) for r in rows])
    source, texts = Mock(), Mock()
    source.discover_production_commit.side_effect = ArenaComponentError("offline")
    texts.fetch_latest_reference.return_value = older
    manager = ArenaComponentManager(
        cache_root=cache, source=source, text_source=texts, host_revision=HOST, include_packaged_seasons=True,
        text_reference_path=text_path, validator=lambda path, _: _inspect_bundle(path),
    )
    monkeypatch.setattr(manager, "_validate_shared_card_embeddings", lambda: None)
    monkeypatch.setattr(component, "_log_component_failure", Mock())
    monkeypatch.setattr(component, "_log_component_update_notice", Mock())

    def probe(path, season, timeout):
        if broken_stage and _manifest(path)["commit"].startswith("d"):
            raise ValueError("unusable production stage")
        return False

    monkeypatch.setattr(supplement, "_check_stages", probe)
    manager._activate(_inspect_bundle(previous))
    return manager, package, previous, old_item, new_item


def _manifest(path):
    return json.loads((path / "manifest.json").read_bytes())


@pytest.mark.parametrize("failure", [None, "stale_text", "unsupported_stage"])
def test_live_release_beats_active_preview_only_as_a_complete_pair(tmp_path, monkeypatch, failure):
    manager, package, previous, _, _ = _season_pair(
        tmp_path, monkeypatch, text_matches=failure != "stale_text", broken_stage=failure == "unsupported_stage",
    )
    pointer = manager.cache_root / "active.json"
    original = pointer.read_bytes()
    for result in (manager.resolve_local(package, 58), manager.resolve(package, "latest")):
        assert result.commit == ("d" * 40 if failure is None else COMMIT)
        assert result.season.season == 58 and not result.season.preview
        assert result.season.packaged == (failure is not None)
        assert _inspect_bundle(result.bundle_dir).text_revision == (None if failure is None else "text-v16")
        assert "setConcentrationBuff" in result.season.stages[0].effects
    assert manager.resolve(package, 57).season.season == 57
    assert pointer.read_bytes() == original and manager._load_active().path == previous
    manager.source.materialize_source.assert_not_called()


@pytest.mark.parametrize("conflict", ["catalog", "materialized", "unusable_rule", "new_id"])
def test_updates_keep_existing_effect_bindings_without_requiring_new_items(tmp_path, monkeypatch, conflict):
    manager, package, _, old_item, new_item = _season_pair(tmp_path, monkeypatch)
    source = manager.source
    source.discover_production_commit.side_effect = None
    source.discover_production_commit.return_value = "e" * 40
    path = Path("node_modules/gakumas-data/json")
    source.fetch_stage_rows.return_value = json.loads((package / path / "stages.json").read_bytes())
    additional = dict(new_item, id=1001, name="new")
    source.fetch_p_item_rows.return_value = [old_item] if conflict == "catalog" else [new_item, additional]

    def install(commit, baseline, *, text_reference, **kwargs):
        candidate = manager.cache_root / "versions" / _component_version_key(commit, HOST, text_reference["revision"])
        items = [old_item] if conflict == "materialized" else source.fetch_p_item_rows.return_value
        write_bundle(candidate, items, text_reference)
        write_json(candidate / "manifest.json", dict(_manifest(candidate), commit=commit))
        write_json(candidate / path / "stages.json", source.fetch_stage_rows.return_value)
        return _inspect_bundle(candidate)

    if conflict == "unusable_rule":
        from agent.arena_winrate import season_supplement as supplement

        original_probe = supplement._check_stages

        def check_candidate(path, season, timeout):
            if _manifest(path)["commit"] == "e" * 40:
                raise ValueError("the next engine cannot evaluate the effective stage rules")
            return original_probe(path, season, timeout)

        monkeypatch.setattr(supplement, "_check_stages", check_candidate)
    monkeypatch.setattr(manager, "_install", Mock(side_effect=install))
    result = manager.resolve(package, 58)
    assert result.season.season == 58 and not result.season.preview
    if conflict == "new_id":
        assert result.update_activated and result.commit == "e" * 40
        assert manager._load_active().text_revision == "text-v17"
        assert manager._load_active().path != result.bundle_dir
    else:
        assert not result.update_activated and result.commit == "d" * 40
        assert result.status == "update_failed_using_active"
        assert manager._load_active().text_revision == "text-v16"
        assert manager._install.call_count == int(conflict != "catalog")
