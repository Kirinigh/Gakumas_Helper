"""TOPS rows are inventory only. A title, projected card or saved deck cannot enable them."""

import pytest

from agent.arena_winrate.adapter import SubprocessArenaAdapter
from agent.arena_winrate.catalog import ArenaCatalogError, ArenaEntityCatalog

CARD = {"id": 960, "name": "表現力α", "plan": "sense", "rarity": "SR", "sourceType": "tops", "upgraded": False}
ITEM = {"id": 696, "name": "TOPSライト（紫）", "plan": "sense", "mode": "stage", "sourceType": "tops"}
NORMAL = dict(CARD, id=696, name="がむしゃら", sourceType="produce")
NORMAL_ITEM = dict(ITEM, id=536, name="夢中にさせる輝き", sourceType="pIdol", plan="logic")


def test_tops_exclusion_applies_before_catalog_lookup_and_title_rescue():
    catalog = ArenaEntityCatalog([CARD, NORMAL], [], [ITEM, NORMAL_ITEM])
    assert catalog.skill_card_business_ids() == (696, 960)
    assert catalog.p_item_business_ids() == (536, 696)
    assert catalog.confirm_clicked_skill_card_by_exact_title(NORMAL["name"]) == 696
    assert catalog.clicked_p_item_candidate_matches(NORMAL_ITEM["name"], candidate_p_item_ids=(536,)) == (536,)
    with pytest.raises(ArenaCatalogError):
        catalog.confirm_clicked_skill_card_by_exact_title(CARD["name"])
    with pytest.raises(ArenaCatalogError):
        catalog.skill_card_candidates_for_plan((960,), plan="sense")
    with pytest.raises(ArenaCatalogError):
        catalog.resolve_skill_card(CARD["name"], upgraded=False)
    assert not catalog.clicked_p_item_candidate_matches(ITEM["name"], candidate_p_item_ids=(696,))


@pytest.mark.parametrize("kind", ["skill", "item"])
def test_saved_plain_cards_and_nonfirst_items_obey_the_same_boundary(kind):
    catalog = ArenaEntityCatalog([CARD, NORMAL], [], [ITEM, NORMAL_ITEM])
    adapter = SubprocessArenaAdapter(["unused"], timeout_seconds=1, load_catalog=lambda: catalog)
    loadout = {
        "skillCardIdGroups": [[0] * 6, [696] + [0] * 5],
        "customizationGroups": [[{}] * 6, [{}] * 6],
        "pItemIds": [536, 0, 0, 0],
    }
    adapter.validate_loadout_customizations(loadout)
    if kind == "skill":
        loadout["skillCardIdGroups"][1][5] = 960
    else:
        loadout["pItemIds"][3] = 696
    with pytest.raises(ArenaCatalogError, match="TOPS"):
        adapter.validate_loadout_customizations(loadout)


def test_event_placeholders_do_not_hide_duplicate_ids_or_reserve_a_number_range():
    with pytest.raises(ArenaCatalogError, match="unique"):
        ArenaEntityCatalog([CARD, dict(NORMAL, id=960)], [], [])
    with pytest.raises(ArenaCatalogError, match="unique"):
        ArenaEntityCatalog([], [], [dict(NORMAL_ITEM, id=696), ITEM])
    other = ArenaEntityCatalog([dict(NORMAL, id=960)], [], [dict(NORMAL_ITEM, id=696)])
    assert other.confirm_clicked_skill_card_by_exact_title(NORMAL["name"]) == 960
    assert other.clicked_p_item_candidate_matches(NORMAL_ITEM["name"], candidate_p_item_ids=(696,)) == (696,)
