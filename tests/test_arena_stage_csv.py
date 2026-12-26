"""Keep the RIS catalog query in sync with the official stage CSV conversion."""

import hashlib

import pytest

from tools.deployment import build_release_asset as release
from agent.arena_winrate import component_builder as component

HEADER = b"id,name,type,preview,season,stage,round,plan,criteria,turnCounts,firstTurns,effects,linkTurnCounts\n"
LEFT = b"220,previous,contest,FALSE,57,3,,anomaly,weights,turns,first,effects,"
RIGHT = "221,シーズン58 ステージ1,contest,TRUE,58,1,,sense,weights,turns,first,effects,".encode()


def test_only_the_known_joined_file_is_split(monkeypatch):
    joined = HEADER + LEFT + RIGHT
    normal = HEADER + LEFT + b"\n" + RIGHT
    with pytest.raises(component.ArenaComponentBuildError, match="row width"):
        component.parse_ris_csv_rows(joined)
    monkeypatch.setattr(component, "_JOINED_STAGE_CSV", hashlib.sha256(joined).hexdigest())
    expected = component.parse_ris_csv_rows(normal)
    assert component.parse_ris_csv_rows(joined) == expected
    assert [(row["id"], row["linkTurnCounts"]) for row in expected] == [(220, ""), (221, "")]
    assert component._stage_csv_input(normal) == normal
    with pytest.raises(component.ArenaComponentBuildError, match="row width"):
        component.parse_ris_csv_rows(joined.replace(b"previous", b"something else"))


def test_omitted_link_counts_match_official_json_without_changing_the_input():
    # csv.js uses undefined for the missing last value. JSON.stringify omits
    # that key, while an explicit trailing comma produces an empty string.
    data = HEADER + b"\n".join([LEFT[:-1], RIGHT, RIGHT.replace(b"221,", b"222,") + b'"3,1"'])
    assert component._stage_csv_input(data) == data
    previous, empty, linked = component.parse_ris_csv_rows(data)
    assert previous["id"] == 220 and previous["effects"] == "effects"
    assert "linkTurnCounts" not in previous
    assert empty["id"] == 221 and empty["linkTurnCounts"] == ""
    assert linked["id"] == 222 and linked["linkTurnCounts"] == "3,1"
    assert previous["preview"] is False and empty["preview"] is True
    assert "linkTurnCounts" not in component.parse_ris_csv_rows(HEADER + RIGHT[:-1])[0]


@pytest.mark.parametrize("data", [
    HEADER + LEFT.removesuffix(b"effects,").removesuffix(b","),  # required effects also missing
    HEADER + LEFT + b",",
    HEADER.replace(b"linkTurnCounts", b"other") + LEFT[:-1],
    HEADER.replace(b"effects,linkTurnCounts", b"linkTurnCounts,effects") + LEFT[:-1],
    b"id,name,description\n7,fixture",
    b"id,name,linkTurnCounts\n7,fixture",
])
def test_other_ragged_rows_still_fail(data):
    with pytest.raises(component.ArenaComponentBuildError, match="row width"):
        component.parse_ris_csv_rows(data)


@pytest.mark.parametrize("corrected", [False, True])
def test_csv_receipt_must_describe_the_actual_transform(corrected):
    table = "node_modules/gakumas-data/csv/stages.csv"
    stages = "node_modules/gakumas-data/json/stages.json"
    parser = "node_modules/gakumas-data/utils/csv.js"
    official = "official parseCsvRecords(UTF-8 CSV); JSON ensure_ascii=false indent=2 LF"
    restored = "stages.csv: insert LF before stage 221; " + official
    files = {
        "node.exe": "1" * 64, parser: "2" * 64, stages: "3" * 64,
        table: component._JOINED_STAGE_CSV.upper() if corrected else "4" * 64,
    }
    info = {
        "schema_version": 1, "source_format": "csv", "transformer": component.RIS_CSV_PARSER,
        "transformer_sha256": files[parser], "node_sha256": files["node.exe"],
        "generation": restored if corrected else official,
        "files": {stages: {
            "source_csv": "packages/gakumas-data/csv/stages.csv",
            "source_csv_sha256": files[table], "json_sha256": files[stages],
        }},
    }
    assert release._ris_csv_derived_file_count({"csv_data": info}, files) == 1
    info["generation"] = official if corrected else restored
    with pytest.raises(release.ReleaseBuildError, match="CSV provenance"):
        release._ris_csv_derived_file_count({"csv_data": info}, files)
