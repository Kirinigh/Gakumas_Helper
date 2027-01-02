"""The lineup planner shares only catalogs, validated lineups and scoring with live play."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent.arena_winrate import _planner_catalog as choices
from agent.arena_winrate import _planner_simulation as plan
from agent.arena_winrate.stages import ContestStageCatalog
from agent.arena_winrate._planner_catalog import Library, PlannerError, _load_archive
from agent.arena_winrate._planner_transfer import transfer, _item_number

REVISION = "f" * 40
IDS = [221, 222, 223]


def member():
    return dict(params=[2000, 1500, 2500, 60], pItemIds=[2001, 0, 0, 0],
                skillCardIdGroups=[[1001, 1002, 0, 0, 0, 0], [0] * 6],
                customizationGroups=[[{} for _ in range(6)] for _ in range(2)],
                excludedDuplicateGroups=[[False] * 6, [True] + [False] * 5])


def request(**changes):
    sheet = dict(supportBonus=0.05, stages=[[member() for _ in range(3)] for _ in range(3)])
    return dict(dict(engine="ris", season=58, catalog=REVISION, mode="team", stage=2, slot=2,
                     samples=1000, reference=0, plans=[sheet, deepcopy(sheet)]), **changes)


@pytest.fixture
def library(tmp_path):
    def save(path, data):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    directory = tmp_path / "node_modules/gakumas-data/json"
    save(tmp_path / "manifest.json", dict(schema_version=1, project="gakumas-tools", commit=REVISION))
    save(directory / "stages.json", [
        dict(type="contest", season=58, stage=n + 1, id=sid, plan="sense", preview=False, effects="",
             criteria="0.2,0.4,0.4", turnCounts="3,3,6", firstTurns="1,0,0") for n, sid in enumerate(IDS)
    ])
    card = dict(id=1001, name="Intrinsic", upgraded=False, sourceType="pIdol", pIdolId=99,
                rarity="SSR", plan="sense", availableCustomizations="")
    item = dict(id=2001, name="Primary", sourceType="pIdol", pIdolId=99, upgraded=False, mode="stage",
                effects="score+=1", rarity="SSR", plan="sense")
    save(directory / "skill_cards.json", [
        card, dict(card, id=1002, name="Tuned+", sourceType="produce", pIdolId="", upgraded=True,
                   availableCustomizations="17", unique=True),
        dict(card, id=1003, sourceType="tops"), dict(card, id=1004, pIdolId=98),
        dict(card, id=1005, sourceType="support", pIdolId="", name="Support"),
    ])
    save(directory / "p_items.json", [
        item, dict(item, id=2002, effects=""), dict(item, id=2003, sourceType="tops"),
        dict(item, id=2004, sourceType="produce", pIdolId=""),
    ])
    save(directory / "customizations.json", [dict(id=17, max=3, name="Score")])
    save(directory / "p_idols.json", [dict(id=n, idolId=1, title="Role") for n in (98, 99)])
    save(directory / "idols.json", [dict(id=1, name="Idol")])
    return Library(SimpleNamespace(bundle_dir=tmp_path, commit=REVISION,
                                   season=ContestStageCatalog.from_bundle(tmp_path).resolve(58)))


def test_catalog_excludes_inventory_only_rows_and_obeys_slot_and_rarity(library, tmp_path):
    choices = library.choices(tmp_path / "absent")
    assert not choices["archive"] and [r["id"] for r in choices["items"]] == [2001]
    cards = {r["id"]: r for r in choices["cards"]}
    assert set(cards) == {1001, 1002, 1004, 1005}
    assert cards[1001]["slots"] == [0] and cards[1005]["slots"] == [1]
    assert cards[1002]["groups"] == [{"17": 1}, {"17": 2}]


def test_only_lineup_loaded_not_old_scores_or_grade(library, tmp_path):
    data = dict(schema_version=2, season=58, stageIds=IDS, upstream_commit=REVISION,
                stages=[{"member_scores": "stale"}], own_snapshot=dict(
                    capture_id="capture", source="frozen_replay", schema_version="2.0", arena_grade=5,
                    season=58, stageIds=IDS, own_team=dict(team_id="self", supportBonus=0.05, stages=[
                        dict(stage_number=i + 1, stageId=sid, members=[dict(slot=2, loadout=member())])
                        for i, sid in enumerate(IDS)])))
    path = tmp_path / "archive"
    original = json.dumps(data).encode()
    path.write_bytes(original)
    seasons = {58: library.component.season}
    record, note = _load_archive(seasons, path)
    assert note == "" and record == dict(season=58, supportBonus=0.05, stages=[[None, member(), None]] * 3)
    assert path.read_bytes() == original
    data["stageIds"] = [218, 219, 220]
    path.write_text(json.dumps(data), encoding="utf8")
    assert not _load_archive(seasons, path)[0]
    path.write_text("{", encoding="utf8")
    assert not _load_archive(seasons, path)[0] and path.read_text() == "{"


@pytest.mark.parametrize("mode,streams", [("member", [4]), ("stage", [3, 4, 5]), ("team", list(range(9)))])
def test_same_seed_for_raw_changes_and_independent_reference(library, monkeypatch, mode, streams):
    q = request(mode=mode, reference=1)
    q["plans"][0]["stages"][1][1]["params"][0] += 20
    if mode != "team":
        q["plans"][0]["stages"][2] = [None] * 3
    before = deepcopy(q)

    def score(bundle, jobs, count, deadline):
        assert [job.stream for job in jobs] == streams + [4] + [s + 9 for s in streams]
        assert all(job.stage == IDS[job.stream % 9 // 3] for job in jobs)
        return [[job.loadout["params"][0]] * count for job in jobs]
    monkeypatch.setattr(plan, "_ris", score)
    result = plan.compare(q, library)
    first, reference = result["results"]
    assert first["summary"]["mean"] == reference["summary"]["mean"] + 20
    assert result["jobs"] == 2 * len(streams) + 1
    assert first["wins"] == (0 if mode == "team" else 1000)
    assert "wins" not in reference and q == before


def test_three_stages_decide_the_match_even_when_total_is_lower():
    # A wins stages 1 and 2 with the 20% top bonus, B dominates stage 3.
    own = [120, 1, 1, 120, 1, 1, 1, 1, 1]
    rival = [60, 41, 39, 60, 41, 39, 900, 200, 100]
    rows = [[score] * 20 for score in own + rival + rival]
    r, b = plan._results(rows, [list(range(9)), list(range(9, 18))], list(range(18, 27)), 1,
                         SimpleNamespace(stage_ids=IDS), plan._selected(request()), 20)
    assert r["summary"]["mean"] < b["summary"]["mean"] and r["wins"] == 20
    assert [stage["wins"] for stage in r["stages"]] == [20, 20, 0]


def test_repeated_plan_reuses_without_fake_win_rate(library, monkeypatch):
    monkeypatch.setattr(plan, "_ris", lambda bundle, jobs, count, deadline: [[25] * count for _ in jobs])
    report = plan.compare(request(), library)
    assert report["jobs"] == 9 and report["results"][1]["same"]
    assert all("wins" not in result for result in report["results"])


def test_failed_gk_restarts_entire_comparison_under_ris(library, monkeypatch):
    q = request(mode="member", engine="gka")
    q["plans"][1]["supportBonus"] = 0.06
    revision = "gka-v1:1.0.52:" + "c" * 40 + ":" + "b" * 64
    from agent.arena_winrate.gka_adapter import GKRuntime
    monkeypatch.setattr(GKRuntime, "load", lambda root, season: SimpleNamespace(identity=revision))
    monkeypatch.setattr(plan, "_gka", lambda *args: plan._validate([[1] * 1000, [2]], 2, 1000))

    def ris(bundle, jobs, samples, deadline):
        assert [j.bonus for j in jobs] == [0.05, 0.06, 0.05]
        return [[v] * samples for v in (20, 30, 22)]
    monkeypatch.setattr(plan, "_ris", ris)
    result = plan.compare(q, library)
    assert result["engine"] == "ris" and result["notice"]
    assert [r["summary"]["mean"] for r in result["results"]] == [20, 30]


@pytest.mark.parametrize("case", ["old", "owner", "support", "custom", "off", "unknown", "no_effect", "tops"])
def test_invalid_jobs_never_reach_either_engine(case, library, monkeypatch):
    q = request()
    m = q["plans"][1]["stages"][0][0]
    if case == "old":
        q["catalog"] = "a" * 40
    elif case == "owner":
        m["skillCardIdGroups"][0][0] = 1004
    elif case == "support":
        m["skillCardIdGroups"][0][2] = 1005
    elif case == "custom":
        m["customizationGroups"][0][1] = {"17": 3}
    elif case == "off":
        m["excludedDuplicateGroups"][0][1] = True
    else:
        m["pItemIds"][0] = {"unknown": 6000, "no_effect": 2002, "tops": 2003}[case]
    monkeypatch.setattr(plan, "_ris", lambda *_: pytest.fail("ran RIS"))
    monkeypatch.setattr(plan, "_gka", lambda *_: pytest.fail("ran GK"))
    with pytest.raises(PlannerError):
        plan.compare(q, library)


LINK = ("https://gktools.unoeins.org/zh-Hans/simulator?stage=222&params=1810-1900-2200-51&items=2001"
        "&support_bonus=0.0534&cards=1001-0-1002_1004-1005&customizations=--17x2_-")


def import_link(library, link):
    return transfer(dict(action="import", catalog=REVISION, season=58, link=link), library)


def test_link_preserves_physical_positions_and_full_values(library):
    packet = import_link(library, LINK)
    assert (packet["season"], packet["stage"], packet["stageId"]) == (58, 2, 222)
    assert packet["supportBonus"] == 0.0534 and packet["notice"] == ""
    data = packet["member"]
    assert data["params"] == [1810, 1900, 2200, 51] and data["pItemIds"] == [2001, 0, 0, 0]
    assert data["skillCardIdGroups"] == [[1001, 0, 1002, 0, 0, 0], [1004, 1005, 0, 0, 0, 0]]
    assert data["customizationGroups"] == [[{}, {}, {"17": 2}, {}, {}, {}], [{}] * 6]
    assert data["excludedDuplicateGroups"] == [[False] * 6, [False] * 6]
    escaped = LINK.replace("unoeins.org", "ris.moe").replace("&", r"\&").replace("_", r"\_")
    assert import_link(library, f"| [test]({escaped}) |\n| --- |") == packet
    default = import_link(library, LINK.replace("&support_bonus=0.0534", "") + "&pri_cards=1002")
    assert default["supportBonus"] == 0.1 and "10%" in default["notice"] and "策略" in default["notice"]


@pytest.mark.parametrize("before,after", [
    ("unoeins.org", "unoeins.org.invalid"), ("stage=222", "stage=999"), ("stage=222", "stage=221&stage=222"),
    ("params=", "params2="), ("params=", "enter_percents=1&params="), ("params=", "loadout=x&params="),
    ("0.0534", "NaN"), ("0.0534", "1.01"), ("2200-51", "2200-0"), ("1810-", ""), ("2001", "2003"),
    ("1001", "1004"), ("1002", "1003"), ("--17x2", "-17x2-"), ("17x2", "17x3"), ("17x2", "18x1"),
])
def test_unusable_lineup_does_not_produce_partial_loadout(library, before, after):
    with pytest.raises(PlannerError):
        import_link(library, LINK.replace(before, after))


def test_item_alias_requires_unique_matching_owner_and_form(library):
    h = "gktools.unoeins.org"
    library.items[710] = dict(library.items[2001], pIdolId=77)
    library.items[536] = dict(library.items[2001], pIdolId=174)
    library.items[537] = dict(library.items[536], upgraded=True)
    assert _item_number(h, 710, library) == 536 and _item_number(h, 711, library) == 537
    assert _item_number("gktools.ris.moe", 710, library) == 710
    with pytest.raises(PlannerError):
        _item_number(h, 712, library)
    library.items[540] = dict(library.items[536])
    with pytest.raises(PlannerError):
        _item_number(h, 710, library)


@pytest.mark.parametrize("action", ["training", "import"])
def test_no_cross_catalog_transfer(library, action):
    with pytest.raises(PlannerError, match="卡池"):
        transfer(dict(action=action, catalog="old", season=58, stage=2, link=LINK, member=member()), library)


def test_secondary_first_worksheet_keeps_order_for_scoring_only(library):
    raw = LINK.replace("1001-0-1002_1004", "1004-0-1002_1001")
    imported = import_link(library, raw)
    assert "下排" in imported["notice"]
    data = imported["member"]
    before = deepcopy(data)
    corrected = library.main_first(data)
    assert corrected["skillCardIdGroups"][0][:2] == [1001, 1005]
    assert corrected["customizationGroups"][1][2] == {"17": 2}
    assert data == before and library.main_first(corrected) is corrected
    # This accommodation belongs to the worksheet only. The reader's unchanged
    # first-row rule must still reject the same input as a live loadout.
    with pytest.raises(ValueError):
        library.catalog.validate_p_idol_loadout(data)
    library.catalog.validate_p_idol_loadout(corrected)
    adapter = SimpleNamespace(validate_loadout_customizations=lambda _: None)
    jobs, *_ = plan._jobs(library, adapter, [dict(supportBonus=.05, stages=[[None] * 3, [data] * 3])], [(1, 1)], 0)
    assert jobs[0].loadout == before and jobs[0].loadout["skillCardIdGroups"][0][0] == 1004
    library.owners[98]["idolId"] = 2
    with pytest.raises(PlannerError, match="其他角色"):
        import_link(library, raw)


def test_editor_uses_the_actual_cap_without_changing_the_simulation_catalog(library, tmp_path, monkeypatch):
    art = {1002: dict(name="Tuned+", internal_id="k", asset_id="test", upgraded=True)}
    monkeypatch.setattr(choices, "_art_index", lambda kind: art if kind == "skill_card" else {})
    row = {"name": "Tuned+", "maxCustomizeCount": 1}
    monkeypatch.setattr(choices, "_editor_cards", lambda: {"k": row})

    def editor_card():
        return next(c for c in library.choices(tmp_path / "no-save")["cards"] if c["id"] == 1002)

    assert editor_card()["groups"] == [{"17": 1}]
    assert editor_card()["branches"] == [17]
    assert library.catalog.legal_customization_groups(1002, expected_count=2) == ({"17": 2},)
    row["name"] = "Unrelated+"
    assert editor_card()["groups"] == [{"17": 1}, {"17": 2}]
    assert choices._prices(dict(price="40,70", max=2)) == [40, 70]
    assert choices._prices(dict(price=70, max=1)) == [70]
    assert choices._prices(dict(price="?", max=1)) == []


def test_form_pairs_require_unique_compatible_versions(library):
    base = dict(id=11, name="A", plan="logic", rarity="SSR", owner=2, source="pIdol", upgraded=False)
    plus = dict(base, id=48, name="A+", upgraded=True)

    def pair(rows, art=None, item=True):
        values = deepcopy(rows)
        choices._pair_forms(values, library.catalog, art or {}, item=item)
        return [v.get("pairId") for v in values]

    assert pair([plus, base]) == [11, 48]
    assert pair([plus]) == [None]
    for key, value in (("source", "support"), ("owner", 3), ("plan", "sense"), ("rarity", "R")):
        assert pair([base, dict(plus, **{key: value})]) == [None, None]
    assert pair([base, plus, dict(base, id=72)]) == [None] * 3
    assert pair([base, plus], {11: dict(paired_business_id=18)}) == [None, None]
    assert pair([base, plus], item=False) == [None, None]
    assert pair([dict(base, id=i, owner=i) for i in (406, 407, 408)]) == [None] * 3
