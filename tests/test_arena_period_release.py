"""Keep installed choices, startup defaults and dynamic season labels in agreement."""

import json
import shutil
from pathlib import Path

import pytest

from tools.deployment import build_derived_package as build
from agent.arena_winrate import season_supplement as supplement
from agent.arena_winrate.stages import CATALOG_RELATIVE_PATH, ContestStageCatalog
from agent.arena_winrate.season_ui import PERIOD_OPTION, update_season_option

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(season, preview=False):
    rows = supplement.released_58_rows()
    for number, row in enumerate(rows):
        row.update(season=season, id=row["id"] + 3 * (season - 58), preview=preview)
        row.pop("seasonSource")
        assert row["stage"] == number + 1
    return rows


def _release(root):
    (root / "lang").mkdir()
    for locale in ("zh-CN", "zh-Hant"):
        shutil.copyfile(ASSETS / "lang" / f"{locale}.json", root / "lang" / f"{locale}.json")
    mod = root / "agent/arena_winrate/season_supplement.py"
    mod.parent.mkdir(parents=True)
    shutil.copyfile(supplement.__file__, mod)
    catalog = root / "assets/arena-winrate" / CATALOG_RELATIVE_PATH
    catalog.parent.mkdir(parents=True)
    return catalog


def _check_default(interface, number):
    period = interface["option"][PERIOD_OPTION]
    latest = period["cases"][0]
    assert latest["name"] == "latest"
    assert latest["label_args"] == {"season": str(number)}
    assert latest["label"] == "$竞技场最新期格式"
    assert "description" not in latest
    assert latest["replacement_case"] == period["default_case"] == f"season-{number}"


@pytest.mark.parametrize("source", ["absent", "preview", "official"])
def test_released_schedule_keeps_every_saved_index_and_matches_first_run(tmp_path, source):
    catalog = _release(tmp_path)
    rows = [row for season in range(1, 58) for row in _rows(season)]
    if source != "absent":
        rows.extend(_rows(58, preview=source == "preview"))
    catalog.write_text(json.dumps(rows), encoding="utf-8")
    interface = _read(ASSETS / "interface.json")
    cases = interface["option"][PERIOD_OPTION]["cases"]
    assert len(cases) == 59
    assert [case["name"] for case in cases[-2:]] == ["season-57", "season-58"]
    # Model an upgrade from a selector which already has a non-sorted index order.
    cases.pop()
    before = [case["name"] for case in cases]
    assert build._synchronize_arena_period_selector(tmp_path, interface, stages_path=catalog) == 58
    assert interface == _read(ASSETS / "interface.json")
    assert [case["name"] for case in interface["option"][PERIOD_OPTION]["cases"][:-1]] == before
    build._validate_arena_period_selector(tmp_path, interface)
    for locale in ("zh-CN", "zh-Hant"):
        assert _read(tmp_path / "lang" / f"{locale}.json")["竞技场目录最新"] == "最新（第 58 期）"
    assert _read(catalog) == rows
    _check_default(interface, 58)
    for _ in range(2):
        update_season_option(interface, ContestStageCatalog.from_rows(rows[:171] + supplement.released_58_rows()))
        assert interface == _read(ASSETS / "interface.json")


def test_preview_is_selectable_without_displacing_the_latest_formal_season(tmp_path):
    catalog = _release(tmp_path)
    interface = _read(ASSETS / "interface.json")
    for preview in (True, False):
        rows = [row for season in range(1, 59) for row in _rows(season)] + _rows(59, preview=preview)
        catalog.write_text(json.dumps(rows), encoding="utf-8")
        update_season_option(interface, ContestStageCatalog.from_rows(rows))
        _check_default(interface, 58 if preview else 59)
        cases = interface["option"][PERIOD_OPTION]["cases"]
        assert len(cases) == 60 and cases[-1]["name"] == "season-59"
        assert ("description" in cases[-1]) == preview
        built = _read(ASSETS / "interface.json")
        build._synchronize_arena_period_selector(tmp_path, built, stages_path=catalog)
        build._validate_arena_period_selector(tmp_path, built)
        assert built == interface


@pytest.mark.parametrize("failure", ["collision", "missing", "mixed", "tampered"])
def test_release_rejects_unusable_schedule_and_ui_keeps_last_live_default(tmp_path, failure):
    catalog = _release(tmp_path)
    rows = [row for season in range(1, 58) for row in _rows(season)]
    module = tmp_path / "agent/arena_winrate/season_supplement.py"
    if failure == "collision":
        rows[-1]["id"] = 221
    elif failure == "missing":
        module.unlink()
    elif failure == "mixed":
        rows.extend(_rows(58))
        rows[-1]["preview"] = True
    else:
        module.write_text("# incomplete", encoding="utf-8")
    catalog.write_text(json.dumps(rows), encoding="utf-8")
    interface = _read(ASSETS / "interface.json")
    with pytest.raises(build.BuildError):
        build._validate_arena_period_selector(tmp_path, interface)
    with pytest.raises(ValueError):
        update_season_option(interface, ContestStageCatalog.from_rows(rows))
    assert interface == _read(ASSETS / "interface.json")
