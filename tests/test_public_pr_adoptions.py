"""Check each published PR's complete graph, including the feature-side merge."""

import pytest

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
