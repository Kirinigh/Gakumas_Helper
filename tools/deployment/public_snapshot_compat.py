"""Previously checked public paths and immutable metadata exceptions.

Only these exact public objects used the older release tooling. None of the
metadata exceptions apply by title, version prefix, author, or time alone.
"""

# Version transitions in the interface, not necessarily release tag targets.
INTERFACE_TRANSITIONS = {
    "e254240f37a9310aaea39d7dd000bfa1899f703b": "v0.9.0",
    "eb09e19a5ff659d2e2d2d9b2192e0cdfd9254933": "v0.9.1",
    "69e47458afddea5871ef462e657ca2e6cdac6225": "v0.9.2",
    "b5219407c2c4f38c01df98f0f9543384afbdeb33": "v0.9.3",
    "83d63de2d18a4f6a229f6ea0abbe36f188245655": "v0.9.4",
    "fae780756ade22a590f61e779eda2b10baaa9908": "v1.0.0",
    "e91d0c3be38a428d7fe686ae41a48f5f35228bab": "v1.0.1",
    "23f5e002d7f11fa876baa9f23a839f2a22bc1301": "v1.0.2",
    "12e584a3d162db8c40219e862053f9d73b9ffd78": "v1.0.3",
    "a491ed6cdbf9b2891980a84466b46dd75511613a": "v1.0.4",
    "950884aa5c1cc7b0b3a76fefb05d110cab619af3": "v1.0.5",
    "a494a39b585f22a4f45ec8eeb21da6a8080b65e4": "v1.0.6",
    "5a20c1ae004a6b575a6711bc6188be07e8a65df3": "v1.0.7",
    "64dd5781d218666c285402b69eec6186186802ce": "v1.0.8",
    "7002964b318edb68377d97b4689f64c466c0968e": "v1.0.9",
    "0eca46cbd7cc61ef0d568c21a1f184ce0736ce62": "v1.0.10",
}

# These old tags followed an earlier version bump. This also lets a
# complete checkout ending at one of the two tags verify its ancestors.
LATER_TAG_TARGETS = frozenset({
    "60ed8cc394111279dafb72b1ef7e119a59bbe9e6",
    "6c9530aff7be86aaf53cdb6216366701041738e7",
})
# The already public v0.9.2 commit message cites two internal issue numbers.
REVIEWED_LEGACY_NOTE = "69e47458afddea5871ef462e657ca2e6cdac6225"

# The proxy worker fix also predates the UTC-midnight timestamp policy.
LOCAL_TIMESTAMP_FIX = "258fe6fea2dfb3d44c33c9b8d84b06b9e23fbfb3"

# These source-only commits preserved pyproject.toml from v0.8.2 byte for byte.
EARLY_PROJECT_BLOB = "22611956254bc78b2e694a93aff97789de2c836c"
EARLY_PROJECT_SOURCES = frozenset({
    "258fe6fea2dfb3d44c33c9b8d84b06b9e23fbfb3",
    "1f122ffdc324a152cc847df258a28ab17708d2b3",
    "a5ca2eb9e638311480edf3112980b344776b0490",
    "594a847638befa7a1cff62da60aa9efd48f43889",
    "d21005c106a604794452bc7536a7c0493aa453bd",
    "d0fff2ff6285f37683afb4d92023ba03f75d3e3e",
    "473451751f79a7cd291eac4bac785e8bbb0e5545",
    "8929e4d680e395a4793670f9fbe48d55dc95192b",
    "f89a65f9f246ea74166048c4b3501993a2860813",
    "08d7f7a7d075ffa968bd011bd708cff929d4e220",
    "8fd477908f19cd5c9b423935f9c9058031db953f",
    "e35c5c6ac6569b76d628051c041a4e6d097572e6",
    "80327dfa978aa4f0682bf2923d330005afee64a5",
    "a7443f9db37bee650a43709e76e234de8b756836",
    "39d7a531ed3c344ebb90e219347fd68dc9796cbc",
    "1d1fa1329121bc49946687a463ef39dcc407f9cb",
    "67ea81d5788773970f1bbeff0a245173db217fb8",
})

# Only this published parent and its ancestors may carry the former HIF
# fixtures. The normal export and later commits use the current input list.
LAST_HIF_PARENT = "05153c885aa63e58e5eccce3f7cd9f2cb13cd4c9"


def hif_ancestors(parents: dict[str, tuple[str, ...]]) -> frozenset[str]:
    seen = set()
    todo = [LAST_HIF_PARENT] if LAST_HIF_PARENT in parents else []
    while todo:
        key = todo.pop()
        if key not in seen:
            seen.add(key)
            todo.extend(parents[key])
    return frozenset(seen)


# The former standalone HIF providers and their integration guides were removed together.
# Exact historical paths only. No provider code, executable inputs or discovery patterns.
RETIRED_HIF_INPUTS = frozenset({
    "guides/HIF_EXAM_PROVIDER.md",
    "guides/HIF_PACKAGES.md",
    "tests/test_consult_discard.py",
    "tests/test_consult_discard_ocr.py",
    "tests/test_hif_exam91.py",
    "tests/test_hif_history_host.py",
    "tests/test_hif_package.py",
    "tests/test_hif_package_campaign.py",
    "tests/test_hif_package_retry.py",
    "tests/test_hif_package_swap.py",
    "tests/test_hif_package_ui.py",
    "tests/test_live_core_chinai_package.py",
    "tests/test_public91_import.py",
    "tests/test_search91_public.py",
    "tools/task275/tests/test_chinai77_bundle.py",
    "tools/task275/tests/test_chinai77_hif11.py",
})
HISTORICAL_HIF_FILES = RETIRED_HIF_INPUTS.difference({
    "guides/HIF_EXAM_PROVIDER.md", "guides/HIF_PACKAGES.md", "tests/test_live_core_chinai_package.py",
}) | {
    "tools/task276/prepare_chinai_hif8.py",
    "tools/task276/verify_chinai_hif11.py",
}
HIF_REPLACEMENTS = frozenset({
    "guides/HIF_FORMATION.md", "tests/test_hif_formation_ui.py",
    "tests/test_hif_qualifier_retry.py", "tests/test_chinai77_observed_state.py",
})

# Omitted by the original generic snapshot lists but already public. Keep the
# exact paths, never open arbitrary test directories or data/model folders.
PUBLISHED_TESTS = (
    *("tests/" + name for name in (
        "gkms_release_fixtures.py", "produce_action_stub.py", "test_arena_bundled_text_offline.py",
        "test_arena_checked_screencap.py", "test_arena_cost_derivation.py",
        "test_arena_customization_badge.py", "test_arena_growth_observations.py",
        "test_arena_incremental_source.py", "test_arena_own_score_entry.py",
        "test_arena_p_item_evidence.py", "test_arena_p_item_scale.py",
        "test_arena_period_release.py", "test_arena_rating_points.py",
        "test_arena_rating_strategy.py", "test_arena_reader_communication.py",
        "test_arena_repeated_additions.py", "test_arena_season_supplement.py",
        "test_arena_simulator_session.py", "test_arena_stage_csv.py",
        "test_card_embedding_extension_dataset.py", "test_chinai77_handoff.py",
        "test_hajime_combat_deck_customizations.py", "test_hajime_deck_upgrade_evidence.py",
        "test_hajime_legend_ui.py", "test_hajime_lesson_draw_copies.py",
        "test_hajime_lesson_forecast.py", "test_hajime_native_mixed_lesson_draw.py",
        "test_hajime_pending_exam_resume.py", "test_hif_fast_native.py",
        "test_hif_history.py", "test_hif_history_formation.py", "test_hif_initial_item.py",
        "test_hif_charge_replay.py", "test_hif_display_host.py", "test_hif_exam_boundary.py",
        "test_hif_hdr.py", "test_hif_memory_banner.py", "test_hif_memory_customization.py",
        "test_hif_memory_icons.py", "test_hif_memory_replay.py", "test_hif_memory_selection.py",
        "test_hif_portrait.py", "test_hif_preselect.py", "test_hif_preselect_memory.py",
        "test_hif_rental.py", "test_hif_rental_art.py", "test_hif_rental_level.py",
        "test_hif_rental_scan.py",
        "test_hif_qualifier_retry.py", "test_hif_formation_ui.py", "test_hif_product_bootstrap.py",
        "test_hif_role_eligibility.py", "test_hif_ui_contract.py", "test_hiro_download_advance.py",
        "test_hiro_download_progress.py", "test_hiro_formation_cache_completeness.py",
        "test_hiro_formation_inventory.py", "test_hiro_reward_and_resume.py",
        "test_hiro_support_scan_diagnostics.py", "test_idol_road_engine.py",
        "test_idol_road_formation.py", "test_idol_road_formation_transition.py",
        "test_idol_road_library.py", "test_idol_road_playback.py",
        "test_idol_road_recorded_choices.py", "test_idol_road_retry.py",
        "test_idol_road_route_skip.py", "test_idol_road_search.py",
        "test_idol_road_search_formation.py", "test_idol_road_session.py", "test_live_maa_input.py",
        "test_missing_p_item_classification.py", "test_p_item_classification.py",
        "test_portable_inputs.py", "test_portable_update.py", "test_chinai77_observed_state.py",
        "test_public_pr_adoptions.py", "test_shared_cpu_ocr_deadline.py",
        "test_shared_vulkan_ocr_deadline.py", "test_shop_coin_gacha.py", "test_simd_ocr_payload.py",
        "test_skill_card_classification.py", "test_task275_tracker_hif.py",
        "test_task275_tracker_host.py", "test_task275_tracker_tower.py",
        "test_temporary_card_placeholder_builder.py",
    )),
    *("tools/task275/tests/" + name for name in (
        "chinai77_native_fixture.py", "hiro_interval_stub.py", "test_chinai77_abilities.py",
        "test_chinai77_battle.py", "test_chinai77_campaign.py",
        "test_chinai77_execution.py", "test_chinai77_finals.py", "test_chinai77_formation.py",
        "test_chinai77_menu_review.py", "test_chinai77_opening_commit.py",
        "test_chinai77_state.py", "test_engine_tracker.py",
    )),
    *("tools/idol_road/tests/" + name for name in (
        "test_memory_items.py", "test_p_item_icon_evidence.py",
    )),
)
_UINET = "assets/data/hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/"
PUBLISHED_INPUTS = (
    *PUBLISHED_TESTS,
    *("assets/data/hif_fast/master/" + name for name in (
        "Character.json", "ExamInitialDeck.json", "IdolCard.json", "ProduceCard.json",
        "ProduceCardCustomize.json", "ProduceCardGrowEffect.json", "ProduceCardSearch.json",
        "ProduceDrink.json", "ProduceDrinkEffect.json", "ProduceExamBattleConfig.json",
        "ProduceExamEffect.json", "ProduceExamStatusEnchant.json", "ProduceExamTrigger.json",
        "ProduceStepAuditionDifficulty.json",
    )),
    *(_UINET + name for name in (
        "LICENSE", "gkms_uinet/__init__.py", "gkms_uinet/customize.py", "gkms_uinet/data/arch.json",
        "gkms_uinet/data/enums.json", "gkms_uinet/data/uiobs.v1.schema.json",
        "gkms_uinet/data/uiobs.v2.schema.json", "gkms_uinet/data/vocab.v1.json",
        "gkms_uinet/data/vocab.v2.json", "gkms_uinet/encode.py", "gkms_uinet/encode2.py",
        "gkms_uinet/feat.py", "gkms_uinet/feat2.py", "gkms_uinet/master.py", "gkms_uinet/obs.py",
        "gkms_uinet/policy.py", "model/gkms_uinet.onnx", "task280-v65-provenance.json",
    )),
    "assets/data/hif_policy_candidates/ppo-27502-v1.json",
    "tools/idol_road/engine/src/replay/reorder.rs",
    "tools/idol_road/engine/src/replay/reorder/tests.rs",
    "tools/idol_road/engine/src/search/beam.rs",
    "tools/idol_road/engine/src/search/beam/features.rs",
    "tools/idol_road/engine/src/search/beam/projection.rs",
    "tools/idol_road/engine/src/search/beam/tests.rs", "tools/idol_road/engine/src/search/edits.rs",
    "tools/local_artifacts.py", "tools/task275/build_tower_choice_runtime.ps1",
    "tools/task275/engine_tracker/build.py", "tools/task275/engine_tracker/evidence.py",
    "tools/task275/engine_tracker/main.rs", "tools/task275/engine_tracker/rule77.py",
    "tools/task275/engine_tracker/scan_tests.rs", "tools/task275/engine_tracker/tracker.rs",
    "tools/task275/hiro-tower-deck-first.patch", "tools/task275/hiro-tower-previous-card.patch",
    "tools/task275/prepare_chinai77.py", "tools/task275/prepare_chinai77_opening.py",
    "tools/task275/simd_ocr/GkhSimdOcr.csproj", "tools/task275/simd_ocr/Program.cs",
    "tools/task275/simd_ocr/Publish-SimdOcr.ps1",
    "tools/task600_export_deck_history.py",
)
