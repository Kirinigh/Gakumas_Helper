"""Exercise the management window protocol against disposable archives."""

from types import SimpleNamespace
from contextlib import closing
from unittest.mock import Mock

import pytest

from tools.idol_road import library_bridge as bridge
from tools.idol_road.manage import import_file
from agent.idol_road_search.store import Archive
from agent.idol_road_search.engine import Move, Route


@pytest.fixture
def library(tmp_path, monkeypatch):
    master = SimpleNamespace(idol_initial_cards=lambda _: ["base"])
    catalog = SimpleNamespace(master=master, names={"abc": "test"}, layers={("a", 1), ("b", 1), ("b", 27)},
                              idols={"idol": dict(id="idol", characterId="abc", name="one", planType="plan")})
    monkeypatch.setattr(bridge, "catalog", lambda: catalog)
    monkeypatch.setattr(bridge, "verified_document", lambda value: value)
    monkeypatch.setattr(bridge, "definitions", lambda: {"items": [], "cards": []})
    with closing(Archive(profile=3, root=tmp_path, clock=lambda: "today")) as store:
        store.save(dict(
            layer=1, tower_id="tower_001-abc", mechanic="exam_review", idol_card_id="idol",
            max_stamina=50, starting_stamina=50, exam={}, produce_item_ids=[],
            score_bonus_permils={"1": 1000, "2": 1000, "3": 1000},
            produce_cards=[dict(id="a", upgrade_count=1), dict(id="base", upgrade_count=0)],
        ), name="original")
        yield store


def request(row, action, **kwargs):
    return dict(action=action, id=row["id"], fingerprint=row["fingerprint"], original_name=row["name"], **kwargs)


def test_dropdown_choices_follow_catalog_and_archive(library):
    data = bridge.execute(library, dict(action="choices"))
    assert data == dict(layers=[1, 27], active=1, decks=[dict(id=1, number=1, name="original", layer=1)])
    library.delete(1)
    assert bridge.execute(library, dict(action="choices"))["decks"] == []


def test_manager_rename_copy_selection_and_delete(library):
    deck = library.get()
    library.lock(deck, "today", 12)
    data = bridge.execute(library, dict(action="open"))
    first, = data["decks"]
    assert first["seed"] == 12
    assert data["active"] == first["id"]
    renamed = bridge.execute(library, request(first, "save", document=first["document"], name="renamed"))
    assert renamed["decks"][0]["seed"] == 12
    with pytest.raises(ValueError, match="刷新"):
        bridge.execute(library, request(first, "delete"))
    current = renamed["decks"][0]
    copied = bridge.execute(library, request(current, "copy", document=current["document"], name="copy"))
    second = copied["decks"][1]
    assert second["seed"] is None and copied["active"] == first["id"]
    assert bridge.execute(library, request(second, "select"))["active"] == second["id"]
    assert bridge.execute(library, request(second, "unselect"))["active"] is None
    bridge.execute(library, request(second, "delete"))
    assert not bridge.execute(library, request(current, "delete"))["decks"]


def test_manager_rejects_basic_card_change_and_preserves_stage(library):
    library.lock(library.get(), "today", 9)
    first, = bridge.snapshot(library)["decks"]
    doc = first["document"]
    doc["produce_cards"][-1]["id"] = "wrong"
    with pytest.raises(ValueError, match="基础卡"):
        bridge.execute(library, request(first, "save", document=doc, name="original"))
    doc["produce_cards"][-1]["id"] = "base"
    doc["layer"] = 25
    doc["max_stamina"] = 55
    updated = bridge.execute(library, request(first, "save", document=doc, name="original"))["decks"][0]
    assert updated["seed"] is None
    assert updated["document"]["layer"] == 1 and updated["document"]["max_stamina"] == 55


def test_invalid_json_import_preserves_selection(library, tmp_path):
    source = tmp_path / "not_a_deck.json"
    source.write_text("[]", encoding="utf-8")
    previous = library.get()
    with pytest.raises(ValueError, match="编成 JSON"):
        import_file(library, source)
    assert library.get() == previous


def test_delete_and_append_keep_numbers_dense_in_old_and_new_archives(library, tmp_path):
    original = library.get()
    second = library.save(dict(original.document, layer=2))
    third = library.save(dict(original.document, layer=3))
    library.delete(third.id)
    fourth = library.save(dict(original.document, layer=4))
    assert fourth.id != third.id and fourth.number == 3
    library.delete(second.id)
    assert library.get().id == fourth.id and library.get().number == 2
    assert library.by_number(2).id == fourth.id
    # Recreate a pre-upgrade library with gapped IDs and no sort metadata.
    library.db.execute("DROP TABLE deck_order")
    with closing(Archive(profile=3, root=tmp_path, clock=lambda: "today")) as reopened:
        assert [deck.number for deck in reopened.list_decks()] == [1, 2]
        assert reopened.get().id == fourth.id
        copy = reopened.save(original.document, name="copy", duplicate=True)
        assert copy.number == 3
        assert reopened.save(original.document).id == copy.id
        assert reopened.get().number == 3


def test_reorder_persists_and_preserves_all_foreign_keys(library, tmp_path):
    first = library.get()
    second = library.save(first.document, duplicate=True, name="second")
    third = library.save(first.document, duplicate=True, name="third", select=False)
    library.lock(second, "today", 50)
    route = Route(1500, 3, (Move(("end",)),))
    library.publish(second, "today", 50, "score", route, Mock(document=second.document))
    library.finish(second, "today", 50, route, route.score, 3)
    library.checkpoint(second, "today", {"phase": "locked", "seed": 50})
    result = bridge.execute(library, dict(action="reorder", previous=[1, 2, 3], ordered=[2, 3, 1]))
    assert [(deck["id"], deck["number"]) for deck in result["decks"]] == [(2, 1), (3, 2), (1, 3)]
    assert result["active"] == second.id
    assert result["decks"][0]["records"]["score"]["score"] == 1500
    with closing(Archive(profile=3, root=tmp_path, clock=lambda: "today")) as reopened:
        assert reopened.by_number(1).id == second.id == reopened.selected()
        assert reopened.get(first.id).number == 3
        assert reopened.pending("today")[0].id == second.id
        assert reopened.best(second, "today", 50, "score") == route
        assert reopened.db.execute("SELECT deck FROM results").fetchone() == (second.id,)
        reopened.delete(third.id)
        assert [deck.number for deck in reopened.list_decks()] == [1, 2]
        appended = reopened.save(first.document, name="append", duplicate=True, select=False)
        assert appended.number == 3
        assert reopened.get().id == second.id
        reopened.select(None)
        assert reopened.save(first.document).id == second.id
        assert reopened.db.execute("PRAGMA foreign_key_check").fetchall() == []


@pytest.mark.parametrize("old, new", [([1, 2], [2, 2]), ([1, 2], [1]), ([2, 1], [1, 2]),
                                     ([1, 2], [2, 9]), ([1, 2], [True, 2]), ([1], [1])])
def test_invalid_or_stale_reorder_never_changes_library(library, old, new):
    library.save(library.get().document, name="other", duplicate=True)
    with pytest.raises(ValueError, match="刷新"):
        library.reorder(old, new)
    assert [d.id for d in library.list_decks()] == [1, 2]
