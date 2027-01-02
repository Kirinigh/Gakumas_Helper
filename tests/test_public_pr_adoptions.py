"""Check each published PR's complete graph, including the feature-side merge."""

import json
import hashlib
from pathlib import Path

import pytest

from tools.deployment import public_pr_history as prs
from tools.deployment import generate_release_notes as notes
from tools.deployment import build_public_source_snapshot as snapshot
from tools.deployment.public_pr_history import (
    PR_MERGE,
    ADOPTIONS,
    PR_PARENTS,
    REPOSITORY,
    TOWER_MAIN,
    TOWER_MERGE,
    TOWER_COMMITS,
    TOWER_PARENTS,
    TOWER_RESOLUTION,
    verify_public_pr,
)


def test_parallel_tower_branch_has_separate_authorship_and_resolution():
    assert TOWER_PARENTS[TOWER_RESOLUTION] == (TOWER_COMMITS[-1], TOWER_MAIN)
    assert TOWER_PARENTS[TOWER_MERGE] == (TOWER_MAIN, TOWER_RESOLUTION)
    assert ADOPTIONS[TOWER_MERGE][1] == TOWER_COMMITS
    assert ADOPTIONS[TOWER_MERGE][0] == 5 and ADOPTIONS[PR_MERGE][0] == 3
    assert verify_public_pr({}, repository=REPOSITORY, read_raw_commit=lambda _: b"") == frozenset()


@pytest.mark.parametrize("graph", [PR_PARENTS, TOWER_PARENTS])
def test_missing_branch_commit_or_foreign_repository_is_rejected(graph):
    for omitted in graph:
        with pytest.raises(ValueError, match="incomplete"):
            verify_public_pr({k: v for k, v in graph.items() if k != omitted},
                             repository=REPOSITORY, read_raw_commit=lambda _: b"")
    with pytest.raises(ValueError, match="foreign"):
        verify_public_pr(graph, repository="elsewhere", read_raw_commit=lambda _: b"")


def test_tower_objects_and_parent_order_are_not_interchangeable():
    with pytest.raises(ValueError, match="object differs"):
        verify_public_pr(TOWER_PARENTS, repository=REPOSITORY, read_raw_commit=lambda _: b"changed")
    first = TOWER_COMMITS[0]
    with pytest.raises(ValueError, match="ancestry"):
        verify_public_pr({**TOWER_PARENTS, first: (TOWER_MAIN,)},
                         repository=REPOSITORY, read_raw_commit=lambda _: b"")


def test_four_adoptions_match_their_first_parents_and_have_disjoint_credit():
    lineage = (prs.HISTORY_MERGE, prs.PROVIDER_MERGE, prs.HAND_MERGE, prs.CAMPAIGN_MERGE)
    totals = set()
    authors = {}
    previous = prs.HIF_BASE
    for key in lineage:
        pr = ADOPTIONS[key]
        assert pr.parents[key][0] == previous
        assert not totals.intersection(pr.parents)
        assert set(pr.sources) < pr.parents.keys()
        totals.update(pr.parents)
        authors.update(dict.fromkeys(pr.sources, pr.contributor))
        previous = key
    assert len(totals) == 13 and len(totals & prs.PUBLIC_MERGES) == 6
    assert len(authors) == 9 and set(authors.values()) == {"SionPro", "Kirinigh"}
    assert authors[prs.HAND] == "Kirinigh"
    assert ADOPTIONS[prs.CAMPAIGN_MERGE].sources == (prs.JOIN_ROSTER, prs.JOIN_SCORE, prs.CAMPAIGN)
    assert prs.CAMPAIGN_PARENTS[prs.JOIN_ROSTER] == (prs.GUARD, prs.PROVIDER)
    assert prs.CAMPAIGN_PARENTS[prs.JOIN_SCORE] == (prs.JOIN_ROSTER, prs.SCORE)
    data = [{"id": key, "author": {"name": author}} for key, author in authors.items()]
    text, rows = notes._acknowledgements(lineage, data)
    assert [r["number"] for r in rows] == [7, 8, 10, 9]
    assert [r["contributor"] for r in rows] == ["SionPro", "SionPro", "Kirinigh", "SionPro"]
    assert len({key for row in rows for key in row["source_commits"]}) == 9
    assert text.count("github.com/SionPro)") == text.count("github.com/Kirinigh)") == 1
    assert all(text.count(f"{REPOSITORY}/pull/{number})") == 1 for number in (7, 8, 9, 10))
    assert "NanoAstral" not in text
    with pytest.raises(ValueError, match="Duplicate"):
        notes._acknowledgements([*lineage, lineage[0]], data)
    data[0]["author"]["name"] = "Kirinigh"
    with pytest.raises(ValueError, match="attribution"):
        notes._acknowledgements(lineage, data)
    with pytest.raises(ValueError, match="attribution"):
        notes._acknowledgements(lineage, data[1:])


def test_initial_item_keeps_distinct_contributors_and_one_link():
    branch = prs.INITIAL_PARENTS
    assert branch[prs.INITIAL_ITEM] == (prs.CAMPAIGN_MERGE,)
    assert branch[prs.INITIAL_RANK] == (prs.INITIAL_ITEM,)
    assert branch[prs.INITIAL_MERGE] == (prs.CAMPAIGN_MERGE, prs.INITIAL_RANK)
    commits = [
        {"id": prs.INITIAL_ITEM, "author": {"name": "SionPro"}},
        {"id": prs.INITIAL_RANK, "author": {"name": "Kirinigh"}},
        {"id": prs.INITIAL_MERGE, "author": {"name": "Kirinigh"}},
    ]
    text, rows = notes._acknowledgements([prs.INITIAL_MERGE], commits)
    assert text.count(REPOSITORY + "/pull/11)") == 1
    assert text.count("github.com/SionPro)") == text.count("github.com/Kirinigh)") == 1
    assert rows == [{"number": 11, "merge_revision": prs.INITIAL_MERGE,
                     "contributor": "SionPro", "source_commits": [prs.INITIAL_ITEM],
                     "additional_contributions": [{"contributor": "Kirinigh", "source_commits": [prs.INITIAL_RANK]}]}]
    with pytest.raises(ValueError, match="Duplicate"):
        notes._acknowledgements([prs.INITIAL_MERGE] * 2, commits)
    with pytest.raises(ValueError, match="attribution"):
        notes._acknowledgements([prs.INITIAL_MERGE], commits[::2])
    commits[1]["author"]["name"] = "SionPro"
    with pytest.raises(ValueError, match="attribution"):
        notes._acknowledgements([prs.INITIAL_MERGE], commits)


def test_parallel_formation_commits_obey_both_parent_dates_instead_of_traversal_order():
    dates = {prs.CAMPAIGN: "2026-12-27", prs.INITIAL_MERGE: "2026-12-29"}
    first = prs.PRESELECT_COMMITS[0]
    snapshot._check_parent_dates(first, prs.PRESELECT_PARENTS[first], "2026-12-27", dates)
    with pytest.raises(snapshot.PublicSnapshotError, match="not monotonic"):
        snapshot._check_parent_dates(first, prs.PRESELECT_PARENTS[first], "2026-12-26", dates)
    parents = prs.PRESELECT_PARENTS[prs.PRESELECT_MERGE]
    with pytest.raises(snapshot.PublicSnapshotError, match="not verified"):
        snapshot._check_parent_dates(prs.PRESELECT_MERGE, parents, "2026-12-29", dates)
    dates[prs.PRESELECT_BOUNDARY] = "2026-12-29"
    snapshot._check_parent_dates(prs.PRESELECT_MERGE, parents, "2026-12-29", dates)
    for parent in parents:
        with pytest.raises(snapshot.PublicSnapshotError, match="not monotonic"):
            snapshot._check_parent_dates(prs.PRESELECT_MERGE, parents, "2026-12-29", {**dates, parent: "2026-12-30"})


def test_preselection_credits_only_new_commits_from_the_earlier_topic():
    feature = prs.PRESELECT_COMMITS
    boundary = prs.PRESELECT_BOUNDARY
    merge = prs.PRESELECT_MERGE
    assert len(feature) == len(set(feature)) == 10
    assert prs.PRESELECT_PARENTS[feature[0]] == (prs.CAMPAIGN,)
    assert prs.PRESELECT_PARENTS[boundary] == (feature[-1],)
    assert prs.PRESELECT_PARENTS[merge] == (prs.INITIAL_MERGE, boundary)
    assert not set(prs.PRESELECT_PARENTS).intersection(prs.CAMPAIGN_PARENTS.keys() | prs.INITIAL_PARENTS.keys())
    commits = [{"id": key, "author": {"name": "SionPro"}} for key in feature]
    commits.append({"id": boundary, "author": {"name": "Kirinigh"}})
    text, rows = notes._acknowledgements([merge], commits)
    assert text.count(REPOSITORY + "/pull/12)") == 1 and rows[0]["number"] == 12
    assert rows[0]["source_commits"] == list(feature)
    assert rows[0]["additional_contributions"] == [{"contributor": "Kirinigh", "source_commits": [boundary]}]
    with pytest.raises(ValueError, match="attribution"):
        notes._acknowledgements([merge], commits[:-1])


@pytest.mark.parametrize("graph", [
    prs.HISTORY_PARENTS, prs.PROVIDER_PARENTS, prs.HAND_PARENTS, prs.CAMPAIGN_PARENTS, prs.INITIAL_PARENTS,
    prs.PRESELECT_PARENTS,
])
def test_new_ancestry_cannot_be_partial_or_accepted_by_name(graph):
    for omitted in graph:
        remainder = {k: v for k, v in graph.items() if k != omitted}
        with pytest.raises(ValueError, match="incomplete"):
            verify_public_pr(remainder, repository=REPOSITORY, read_raw_commit=lambda _: b"")
    with pytest.raises(ValueError, match="foreign"):
        verify_public_pr(graph, repository=REPOSITORY + "-fork", read_raw_commit=lambda _: b"")
    with pytest.raises(ValueError, match="object differs"):
        verify_public_pr(graph, repository=REPOSITORY, read_raw_commit=lambda _: b"Merge pull request #9")
    key = next(iter(graph))
    with pytest.raises(ValueError, match="ancestry"):
        verify_public_pr({**graph, key: tuple(reversed(graph[key])) if len(graph[key]) > 1 else ("0" * 40,)},
                         repository=REPOSITORY, read_raw_commit=lambda _: b"")


def test_unknown_merge_does_not_inherit_a_real_merge_approval():
    with pytest.raises(ValueError, match="Unexpected merge"):
        verify_public_pr({"a" * 40: prs.CAMPAIGN_PARENTS[prs.CAMPAIGN_MERGE]},
                         repository=REPOSITORY, read_raw_commit=lambda _: b"")


def test_export_retains_published_tests_and_guides_but_no_other_test(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    tests = {
        "tests/test_" + name + ".py" for name in (
            "hif_history", "hif_history_formation", "chinai77_observed_state",
            "hif_charge_replay", "hif_display_host", "hif_exam_boundary",
            "hif_hdr", "hif_memory_banner", "hif_memory_customization",
            "hif_memory_icons", "hif_memory_replay", "hif_memory_selection",
            "hif_portrait", "hif_preselect", "hif_preselect_memory",
            "hif_rental", "hif_rental_art", "hif_rental_level",
            "hif_rental_scan",
            "hif_initial_item", "hif_qualifier_retry", "hif_formation_ui", "hif_ui_contract",
        )
    }
    guides = {"guides/README.md", "guides/HIF_FORMATION.md"}
    paths = tests | guides | {"tools/task275/tests/test_engine_tracker.py"}
    for name in paths | {"tests/test_unapproved.py"}:
        (source / name).parent.mkdir(exist_ok=True, parents=True)
        (source / name).write_text("sample", encoding="utf8")
    assert "guides" in snapshot.DIRECTORY_ALLOWLIST
    snapshot._copy_tree(source, output, "guides")
    retired = snapshot.published.RETIRED_HIF_INPUTS
    assert retired.isdisjoint(snapshot.published.PUBLISHED_INPUTS)
    assert snapshot.published.HIF_REPLACEMENTS <= paths
    snapshot._retain_public_inputs(source, output, paths | retired)
    assert not any((output / name).exists() for name in retired)
    assert all((output / name).read_bytes() == (source / name).read_bytes() for name in paths)
    assert snapshot._validate_snapshot(output)["files_scanned"] == len(paths)
    for extra in ("tests/test_unapproved.py", "tools/task275/tests/private.py", "tools/idol_road/package.py",
                  "assets/data/hif_fast/master/extra.json"):
        assert not (output / extra).exists() and not snapshot._is_allowlisted_public_file(Path(extra))
    for missing in ("guides/new-previously-published.md", "tests/test_new_published_file.py"):
        with pytest.raises(snapshot.PublicSnapshotError, match="would drop"):
            snapshot._retain_public_inputs(source, output, paths | retired | {missing})
    # The old input names alone cannot excuse omitting the new formation guide.
    with pytest.raises(snapshot.PublicSnapshotError, match="HIF_FORMATION"):
        snapshot._retain_public_inputs(source, tmp_path / "without-guides", set(retired))
    (output / "tests/test_unapproved.py").write_bytes(b"not reviewed")
    with pytest.raises(snapshot.PublicSnapshotError, match="forbidden|allowlist"):
        snapshot._validate_snapshot(output)


def test_historical_version_forms_are_never_new_message_patterns():
    assert snapshot._release_version_from_message("Release v1.0.3 with updater proxy compatibility") is None
    assert snapshot._release_version_from_message("build(app): 发布 v1.0.10 并更新高分挑战说明") is None
    assert snapshot.published.INTERFACE_TRANSITIONS[prs.HIF_BASE] == "v1.0.10"
    assert "f" * 40 not in snapshot.published.INTERFACE_TRANSITIONS
    assert not snapshot._is_allowlisted_public_file(Path(".local/payload.py"))


def test_reference_directory_change_rechecks_cached_members_and_deletions(tmp_path):
    repo = tmp_path / "repo"
    folder = repo / snapshot.HIF_ITEM_REFERENCE_DIRECTORY
    assets = folder / "official-art"
    assets.mkdir(parents=True)
    config = tmp_path / "empty-config"
    config.touch()
    env = snapshot._release_git_environment(config, commit_date="2026-12-27T00:00:00Z")

    def git(*args):
        return snapshot._run(("git", "-c", "core.autocrlf=false", *args), cwd=repo, env=env)

    def check(name):
        git("add", "-A", "--", "assets")
        tree = git("write-tree")
        out = tmp_path / name
        offered, files = set(), {}
        snapshot._materialize_git_tree(
            repo, tree, out, env=env, verified_files=cache._files, listed_files=files,
            verified_references=cache._reference_trees, listed_references=offered,
        )
        if (out / snapshot.HIF_ITEM_REFERENCE_DIRECTORY).exists():
            snapshot._validate_hif_item_references(out / snapshot.HIF_ITEM_REFERENCE_DIRECTORY)
        cache._files.update(files.items())
        cache._reference_trees.update(offered)
        return {f.name for f in out.rglob("*.webp")}

    git("init", "-q")
    cache = snapshot.PublicHistoryValidationCache()
    (folder / "crosswalk.json").write_text("{}", encoding="utf8")
    inventory = {}
    for name in ("one", "two"):
        file = assets / (name + ".webp")
        file.write_bytes(name.encode())
        inventory[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        (folder / "manifest.json").write_text(json.dumps({"rendered_sha256": inventory}), encoding="utf8")
        assert check(name) == set(inventory)
    assert check("same") == set()
    (assets / "two.webp").unlink()
    with pytest.raises(snapshot.PublicSnapshotError, match="differ from their manifest"):
        check("missing")
    with pytest.raises(snapshot.PublicSnapshotError, match="differ from their manifest"):
        check("missing-again")


def test_published_note_exception_never_accepts_a_rewritten_message():
    note = snapshot.published.REVIEWED_LEGACY_NOTE
    fake = b"tree " + b"a" * 40 + b"\n\nTA" + b"SK-275 and TA" + b"SK-410\n"
    for revision in (note, "f" * 40):
        with pytest.raises(snapshot.PublicSnapshotError, match="internal task identifier"):
            snapshot._verify_message_identifiers(revision, fake)
    snapshot._verify_message_identifiers("b" * 40, b"tree 0\n\nfix(app): ordinary update")


def test_documented_sdk_version_never_exempts_a_new_file_or_address(tmp_path):
    path = tmp_path / "ASSET_PROVENANCE.md"
    assert "ASSET_PROVENANCE.md" in snapshot.HISTORY_METADATA_PATHS
    for value in ("10.0." "400", "10.0." "4.12", "192.168." "0.15"):
        path.write_text(f".NET SDK {value}", encoding="utf-8")
        for flags in ({}, {"history_commit": prs.HIF_BASE, "reviewed_source_history": True}):
            with pytest.raises(snapshot.PublicSnapshotError, match="private network"):
                snapshot._validate_snapshot(tmp_path, **flags)


def test_retired_hif_inputs_only_in_the_known_parent_history(tmp_path):
    legacy = snapshot.published
    head, root, child, sibling = legacy.LAST_HIF_PARENT, "a" * 40, "b" * 40, "c" * 40
    graph = {root: (), head: (root,), child: (head,), sibling: (root,)}
    history = legacy.hif_ancestors(graph)
    assert history == {root, head}
    assert not legacy.hif_ancestors({root: ()})
    fixtures = ("tests/test_consult_discard.py", "tools/task275/tests/test_chinai77_hif11.py",
                "tools/task276/verify_chinai_hif11.py")
    for name in fixtures:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"# previous source\n")
        assert not snapshot._is_allowlisted_public_file(Path(name))
    for commit in (head, root):
        result = snapshot._validate_snapshot(tmp_path, history_commit=commit, hif_history=history)
        assert result["files_scanned"] == len(fixtures)
    for commit in (None, sibling, child):
        with pytest.raises(snapshot.PublicSnapshotError, match="forbidden|allowlist"):
            snapshot._validate_snapshot(tmp_path, history_commit=commit, hif_history=history)
    (tmp_path / "tests/unknown.py").write_bytes(b"# unrelated test\n")
    with pytest.raises(snapshot.PublicSnapshotError, match="forbidden|allowlist"):
        snapshot._validate_snapshot(tmp_path, history_commit=head, hif_history=history)


def test_retired_fixture_cannot_bypass_the_allowlist_via_history_cache(tmp_path):
    repo = tmp_path / "repo"
    name = "tests/test_consult_discard.py"
    (repo / "tests").mkdir(parents=True)
    (repo / name).write_bytes(b"# same content\n")
    config = tmp_path / "empty-config"
    config.touch()
    env = snapshot._release_git_environment(config, commit_date="2026-12-27T00:00:00Z")

    def git(*args):
        return snapshot._run(("git", "-c", "core.autocrlf=false", *args), cwd=repo, env=env)

    git("init", "-q")
    git("add", "--", name)
    tree = git("write-tree")
    out = tmp_path / "child"
    cached = {(name, git("rev-parse", f"{tree}:{name}"))}
    snapshot._materialize_git_tree(repo, tree, out, env=env, verified_files=cached)
    assert (out / name).is_file()
    with pytest.raises(snapshot.PublicSnapshotError, match="forbidden"):
        snapshot._validate_snapshot(out, history_commit="f" * 40)
