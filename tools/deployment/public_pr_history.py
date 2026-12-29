"""Fixed Git objects for independently verified public pull requests."""
from __future__ import annotations

import hashlib
from typing import NamedTuple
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
# The last contributor branch rejoined both earlier branches. Each block
# owns only the objects first introduced by that adoption on main.
HIF_BASE = "0eca46cbd7cc61ef0d568c21a1f184ce0736ce62"
HISTORY = "9a7c9ec2aa631bee0e1fe87fb6d8c937788427a5"
GUARD = "12f3a4c1ab6ac02b379ea99798449c1e29add6a5"
HISTORY_MERGE = "37c537cc798492386cae05a82f08c76778a3ba10"
PACKAGE = "421436f239a21cdefec8d1ef93035e8fde6cbf2b"
PROVIDER = "358e13673bdda6f92f67811bf94cf0b5b905545d"
SCORE = "20e3a1a1f05d10fcfed265759732986e2b332df1"
PROVIDER_MERGE = "c67134348791c4bf9d623b45b77833d785a0df91"
HAND = "d0feb34f6b8b45c9e4a174b4844fec85548bbd4a"
HAND_MERGE = "d60e0ff388d308c0743075cb4d3eccdd12d0c59d"
JOIN_ROSTER = "5a7479150a3ef48bcc444a8aadd6cfbcdf757f8a"
JOIN_SCORE = "e4c64006a307fe2eed6e4fef87b8b150857355e5"
CAMPAIGN = "0c73f115a2210a38af38dd42b83ee61b816c91ea"
CAMPAIGN_MERGE = "a9057a7259cd44d16f4855591fa31513c2ef9420"

INITIAL_ITEM = "b3e102bc394b4f7065fac2f0057de3f3ea68c675"
INITIAL_RANK = "4f79b52acb0e5a161ad930db53a09b2121dc949a"
INITIAL_MERGE = "31cee1c268069f3ea59d08b08f90b0899b1eaca5"

# This branch starts at the subject of #9, not the subsequent mainline
# merges. Only the ten feature commits and one maintainer fix are new.
PRESELECT_COMMITS = (
    "92c1a5aef1ea991b3b29ab0c7b6a3535baec942a",
    "4810ffed2bfa0f0ab958e9e792f06b162605e9b7",
    "7c7bbd51e7196709570e02c64d4e8ea621a44574",
    "3ffbef78806524a67e65de87868c278de1c79698",
    "1710812bba1545128136d1a99b824145bfce46e4",
    "cfb68f11ac55d23de02b2ef62bdad1166547056a",
    "65817d1b7a8d9f88f7aab53029c57713aee03973",
    "74858bdba1789d776338a17fa396fe1a3d944d8f",
    "5bd3ec91da301bad53b0d8db8d5b3f2aff6210ed",
    "2090ccc3d38d8d397807d26183d7de1dc4ccec59",
)
PRESELECT_BOUNDARY = "83edcc8e8df63876f01ff2f78005c7c10c02243b"
PRESELECT_MERGE = "d8e960ae4d367da25499383dceaf21774c5bdda5"

HISTORY_PARENTS = {
    HISTORY: (HIF_BASE,),
    GUARD: (HISTORY,),
    HISTORY_MERGE: (HIF_BASE, GUARD),
}
PROVIDER_PARENTS = {
    PACKAGE: (HIF_BASE,),
    PROVIDER: (PACKAGE,),
    SCORE: (PROVIDER,),
    PROVIDER_MERGE: (HISTORY_MERGE, SCORE),
}
HAND_PARENTS = {
    HAND: (PROVIDER_MERGE,),
    HAND_MERGE: (PROVIDER_MERGE, HAND),
}
CAMPAIGN_PARENTS = {
    JOIN_ROSTER: (GUARD, PROVIDER),
    JOIN_SCORE: (JOIN_ROSTER, SCORE),
    CAMPAIGN: (JOIN_SCORE,),
    CAMPAIGN_MERGE: (HAND_MERGE, CAMPAIGN),
}
INITIAL_PARENTS = {
    INITIAL_ITEM: (CAMPAIGN_MERGE,),
    INITIAL_RANK: (INITIAL_ITEM,),
    INITIAL_MERGE: (CAMPAIGN_MERGE, INITIAL_RANK),
}
PRESELECT_PARENTS = {
    commit: (parent,)
    for commit, parent in zip(PRESELECT_COMMITS, (CAMPAIGN, *PRESELECT_COMMITS[:-1]), strict=True)
}
PRESELECT_PARENTS[PRESELECT_BOUNDARY] = (PRESELECT_COMMITS[-1],)
PRESELECT_PARENTS[PRESELECT_MERGE] = (INITIAL_MERGE, PRESELECT_BOUNDARY)


class Contribution(NamedTuple):
    contributor: str
    sources: tuple[str, ...]
    description: str


class Adoption(NamedTuple):
    number: int
    sources: tuple[str, ...]
    parents: dict[str, tuple[str, ...]]
    description: str
    contributor: str
    additional: tuple[Contribution, ...] = ()


ADOPTIONS = {
    PR_MERGE: Adoption(3, PR_COMMITS, PR_PARENTS, "费用数字噪点过滤与透明空成员槽识别修复", PR_CONTRIBUTOR),
    TOWER_MERGE: Adoption(5, TOWER_COMMITS, TOWER_PARENTS, "偶像之路的编成管理、自动锁种、高分搜索和重放", PR_CONTRIBUTOR),
    HISTORY_MERGE: Adoption(7, (HISTORY, GUARD), HISTORY_PARENTS, "实带编成核对及跨阶段得分与 Star 记录", "SionPro"),
    PROVIDER_MERGE: Adoption(
        8, (PACKAGE, PROVIDER, SCORE), PROVIDER_PARENTS, "本地策略包校验、规则 91 的考试接口和换色计分修正", "SionPro",
    ),
    HAND_MERGE: Adoption(10, (HAND,), HAND_PARENTS, "规则 77 对未知手牌强化来源的兼容修复", "Kirinigh"),
    CAMPAIGN_MERGE: Adoption(
        9, (JOIN_ROSTER, JOIN_SCORE, CAMPAIGN), CAMPAIGN_PARENTS, "全程育成策略包接入、普通咨询主动丢弃和续局保护", "SionPro",
    ),
    INITIAL_MERGE: Adoption(
        11, (INITIAL_ITEM,), INITIAL_PARENTS, "按才能开花等级初始化固有 P 道具及首日冲突提示", "SionPro",
        (Contribution("Kirinigh", (INITIAL_RANK,), "在编成补齐开花等级后重新核准初始 P 道具"),),
    ),
    PRESELECT_MERGE: Adoption(
        12, PRESELECT_COMMITS, PRESELECT_PARENTS, "DMM 选人预览、指定借卡、回忆详情和 AP 提交前核验", "SionPro",
        (Contribution("Kirinigh", (PRESELECT_BOUNDARY,), "全程本战的当前角色复核与入考前跨屏牌区读数保留"),),
    ),
}
PUBLIC_MERGES = frozenset(
    commit for adoption in ADOPTIONS.values() for commit, parents in adoption.parents.items() if len(parents) == 2
)


def verify_public_pr(
    parents: Mapping[str, tuple[str, ...]],
    *,
    repository: str,
    read_raw_commit: Callable[[str], bytes],
) -> frozenset[str]:
    """Accept each adoption only as a complete set of its exact Git objects."""
    found = set()
    for adoption in ADOPTIONS.values():
        pinned = adoption.parents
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
    # A later PR may descend from several earlier adoptions. None of their
    # objects may disappear just because their IDs still occur on an edge.
    known = {key for adoption in ADOPTIONS.values() for key in adoption.parents}
    if any(parent in known and parent not in found for key in found for parent in parents[key]):
        raise ValueError("Public PR history has an incomplete dependency")
    if any(len(edges) > 1 and key not in PUBLIC_MERGES for key, edges in parents.items()):
        raise ValueError("Unexpected merge outside verified public PR history")
    return frozenset(found)
