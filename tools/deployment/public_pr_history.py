"""Fixed Git objects for independently verified public pull requests."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Callable

REPOSITORY = "https://github.com/Kirinigh/Gakumas_Helper"
PR_NUMBER = 3
PR_CONTRIBUTOR = "NanoAstral"
PR_BASE = "88e929059f65d85efe00c3f63c751782d8383f47"
PR_COMMITS = (
    "7e8473f6f0b0e05ebef24971b4fabffd79922776",
    "ef5f1a14f238fa7b6dd0b170ce0b4cccfa6ad0f2",
)
PR_MERGE = "16f479ad0dd514036096dc32641ea092010b7af1"
PR_PARENTS = {
    PR_COMMITS[0]: (PR_BASE,),
    PR_COMMITS[1]: (PR_COMMITS[0],),
    PR_MERGE: (PR_BASE, PR_COMMITS[1]),
}


# The contributor branched from v1.0.5. A maintainer first resolved the
# adapter overlap on the feature branch, then merged that branch on main.
TOWER_COMMITS = (
    "2e73df3f034432f843d91e43922439848bf53b47",
    "60ee95041fa485f34fcabffc00ea6c158b1b3c73",
    "72d922f4144b676f7ec1d87419299503c1c038ee",
)
TOWER_MAIN = "45f3cb0e07d022193c610625e6239ffc47cdf53c"
TOWER_RESOLUTION = "55a2f44b232b51eccd597f459c39861752f1009c"
TOWER_MERGE = "56da0064340b5d214f0a6ac0e913446e9b1982a3"
TOWER_PARENTS = {
    TOWER_COMMITS[0]: ("6c9530aff7be86aaf53cdb6216366701041738e7",),
    TOWER_COMMITS[1]: (TOWER_COMMITS[0],),
    TOWER_COMMITS[2]: (TOWER_COMMITS[1],),
    TOWER_RESOLUTION: (TOWER_COMMITS[2], TOWER_MAIN),
    TOWER_MERGE: (TOWER_MAIN, TOWER_RESOLUTION),
}
PUBLIC_MERGES = frozenset((PR_MERGE, TOWER_RESOLUTION, TOWER_MERGE))
ADOPTIONS = {
    PR_MERGE: (PR_NUMBER, PR_COMMITS, PR_PARENTS, "费用数字噪点过滤与透明空成员槽识别修复"),
    TOWER_MERGE: (5, TOWER_COMMITS, TOWER_PARENTS, "偶像之路的编成管理、自动锁种、高分搜索和重放"),
}


def verify_public_pr(
    parents: Mapping[str, tuple[str, ...]],
    *,
    repository: str,
    read_raw_commit: Callable[[str], bytes],
) -> frozenset[str]:
    """Accept each adoption only as a complete set of its exact Git objects."""
    found = set()
    for _, _, pinned, _ in ADOPTIONS.values():
        included = pinned.keys() & parents.keys()
        if not included:
            continue
        if repository != REPOSITORY or included != pinned.keys():
            raise ValueError("Public PR history has an incomplete or foreign adoption")
        for commit, expected_parents in pinned.items():
            if parents[commit] != expected_parents:
                raise ValueError(f"Public PR ancestry differs from the verified adoption: {commit}")
            raw = read_raw_commit(commit)
            header = f"commit {len(raw)}\0".encode("ascii")
            if hashlib.sha1(header + raw).hexdigest() != commit:
                raise ValueError(f"Public PR commit object differs from the verified adoption: {commit}")
        found.update(included)
    return frozenset(found)
