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
