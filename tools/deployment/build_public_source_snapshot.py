"""Build a public-only source snapshot from an approved local revision.

The development repository and its history are never copied. Only explicitly
listed product sources are exported and privacy-checked. The first public
snapshot is an explicit root; every later snapshot has the previously verified
public ``main`` as its only parent. Historical public PR objects are admitted
only when frozen and verified.
"""

from __future__ import annotations

import os
import re
import json
import shutil
import hashlib
import tomllib
import zipfile
import tempfile
import subprocess
from pathlib import Path
from datetime import datetime
from collections.abc import Callable

try:
    from tools.deployment import public_snapshot_compat as published
    from tools.deployment.privacy_gate import (
        HISTORICAL_SDK_BLOBS,
        PrivacyGateError,
        validate_tree,
        validate_relative_path,
        private_machine_markers,
    )
    from tools.deployment.public_pr_history import PUBLIC_MERGES, TOWER_COMMITS, verify_public_pr
except ModuleNotFoundError:  # Direct script execution from tools/deployment.
    import public_snapshot_compat as published
    from privacy_gate import (
        HISTORICAL_SDK_BLOBS,
        PrivacyGateError,
        validate_tree,
        validate_relative_path,
        private_machine_markers,
    )
    from public_pr_history import PUBLIC_MERGES, TOWER_COMMITS, verify_public_pr

HIF_ITEM_REFERENCE_DIRECTORY = "assets/data/hif_item_icons"
HIF_DRINK_ICON_DIRECTORY = "assets/data/hif_drink_icons"
HIF_DRINK_ICON_IDS = frozenset([*(str(number) for number in range(1, 29)), "pdrink_00-3-013"])
HIF_DRINK_ICON_FILES = frozenset({"manifest.json", *(f"{item_id}.png" for item_id in HIF_DRINK_ICON_IDS)})

DIRECTORY_ALLOWLIST = (
    "agent",
    "assets/lang",
    "assets/resource",
    "assets/tasks",
    "guides",
    "THIRD_PARTY_NOTICES",
    "tools/card-embedding",
    "tools/ci",
    "tools/deployment",
    "tools/p-item-embedding",
    "tools/task400-engine",
)

# Present only in source revisions with the formation manager. No generated
# runtimes, user artwork or engine build directories belong to the source export.
FORMATION_SOURCE = (
    "tools/idol_road/FormationManager.cmd", "tools/idol_road/build.py", "tools/idol_road/build_engine.py",
    "tools/idol_road/build_ui.py", "tools/idol_road/library_bridge.py", "tools/idol_road/manage.py",
    "tools/idol_road/pack_master.py", "tools/idol_road/route_import.py", "tools/idol_road/seedlock.rs",
    "tools/idol_road/engine/Cargo.toml", "tools/idol_road/engine/Cargo.lock", "tools/idol_road/engine/README.md",
    "tools/idol_road/engine/tower.patch",
    "tools/idol_road/engine/src/search/review.rs",
    *(f"tools/idol_road/engine/src/{name}.rs" for name in ("branches", "main", "public", "replay", "search", "tower")),
)
FORMATION_TESTS = (
    "tests/test_formation_card_art.py", "tests/test_formation_release.py",
    *(f"tools/idol_road/tests/{name}.py" for name in (
        "native_floor", "test_engine_rules", "test_idol_road_engine_host", "test_idol_road_recorded_dispatch",
        "test_idol_road_recorded_host", "test_offline", "test_stages", "test_tower_gakumas_engine",
    )),
)

FILE_ALLOWLIST = (
    ".gitattributes",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/config.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml",
    ".github/ISSUE_TEMPLATE/question.yml",
    ".github/PULL_REQUEST_TEMPLATE.md",
    "CONTRIBUTING.md",
    "config.template.json",
    "LICENSE",
    "SUPPORT.md",
    "logo.ico",
    "maatools.config.mts",
    "package-lock.json",
    "package.json",
    "pyproject.toml",
    "requirements.txt",
    "assets/interface.json",
    "tools/custom.action.schema.json",
    "tools/custom.recognition.schema.json",
    "tools/interface_config.schema.json",
    "tools/interface_import.schema.json",
    "tools/interface.schema.json",
    "tools/mfa_layout.schema.json",
    "tools/pipeline.schema.json",
    "tools/install.py",
    "tools/calibrated_p_item_reference.py",
    "tools/audit_card_gallery_views.py",
    "tools/audit_cultivation_p_items.py",
    "tools/audit_p_item_text.py",
    "tools/card_cost_template_derivation.py",
    "tools/p_item_derived_source.py",
    "tools/p_item_derived_qualification.py",
    "tools/published_ui_reference.py",
    "tools/joint_identity_source.py",
    "tools/card_catalog_identity.py",
    "tools/sync_cards.py",
    "tools/sync_lang.py",
    "tools/sync_skill_card_catalog.py",
    "tools/sync_support_cards.py",
    "tools/task080_build_badge_reference.py",
    "tools/task275/battle_advice_mock.py",
    "tools/task275/build_tower_choice_runtime.ps1",
    "tools/task275/hiro-tower-choice.patch",
    "tools/task275/hiro-tower-live-state.patch",
    "tools/task275/hiro-tower-stamina-search.patch",
    "tools/task275/hiro-tower-previous-card.patch",
    "tools/task275/hiro-tower-deck-first.patch",
    "tools/task275/hiro-tower-pool-cost.patch",
    "tools/task275/hiro-tower-move-shortage.patch",
    "tools/task275/live_core_runtime.py",
    "tools/task275/live_core_reference.py",
    "tools/task275/live_core_gallery_audit.py",
    "tools/task275/live_core_tops.py",
    "tools/task275/gkms_continuous_policy.py",
    "tools/task275/gkms_v2_observation.py",
    "tools/task275_item_coverage.py",
    "tools/task275_item_lifecycle_evaluate.py",
    "tools/task280_b38_preflight.py",
    "tools/task280_b38_rules.py",
    "tools/task280_decision_box.py",
    "tools/task280_gkbench_hosted.py",
    "tools/task280_gkbench_smoke.py",
    "tools/task280_local_unclipped.py",
    "tools/task280_official_coverage.py",
    "tools/task280_shared_rules.py",
    "tools/task280_uinet21_hosted.py",
    "tools/task280_uiobs_bridge.py",
    "tools/task285_cases.py",
    "tools/task285_retrieval_review.py",
    "tools/task285_seed_bench.py",
    "tools/task410_build_card_cost_reference.py",
    "tools/update_cards.py",
)

DATA_ALLOWLIST = (
    # Retain the existing HIF runtime files by exact name. Do not export records or private model folders.
    "hif_fast/master/Character.json",
    "hif_fast/master/ExamInitialDeck.json",
    "hif_fast/master/IdolCard.json",
    "hif_fast/master/ProduceCard.json",
    "hif_fast/master/ProduceCardCustomize.json",
    "hif_fast/master/ProduceCardGrowEffect.json",
    "hif_fast/master/ProduceCardSearch.json",
    "hif_fast/master/ProduceDrink.json",
    "hif_fast/master/ProduceDrinkEffect.json",
    "hif_fast/master/ProduceExamBattleConfig.json",
    "hif_fast/master/ProduceExamEffect.json",
    "hif_fast/master/ProduceExamStatusEnchant.json",
    "hif_fast/master/ProduceExamTrigger.json",
    "hif_fast/master/ProduceStepAuditionDifficulty.json",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/LICENSE",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/__init__.py",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/customize.py",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/data/arch.json",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/data/enums.json",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/data/uiobs.v1.schema.json",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/data/uiobs.v2.schema.json",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/data/vocab.v1.json",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/data/vocab.v2.json",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/encode.py",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/encode2.py",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/feat.py",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/feat2.py",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/master.py",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/obs.py",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/gkms_uinet/policy.py",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/model/gkms_uinet.onnx",
    "hif_fast/uinet21/1fc50378753bd35fb239bebb77cb315c019915ff/task280-v65-provenance.json",
    "hif_policy_candidates/ppo-27502-v1.json",
    "arena_own_score_schema.json",
    "arena_winrate_schema.json",
    "card_selection_presets.yaml",
    "customizations.json",
    "idols_cards.json",
    "live_decision_presets.yaml",
    "p_drinks.csv",
    "p_item_classification.json",
    "p_item_detail_text.json",
    "p_items.csv",
    "skill_card_classification.json",
    "skill_cards.csv",
    "support_cards.json",
)

PUBLIC_TEST_ALLOWLIST = (
    "tests/test_archive_reuse.py",
    "tests/test_component_inventory.py",
    "tests/test_public_runtime_sources.py",
    "tests/test_hiro_reserved_detail.py",
    "tests/test_support_card_updates.py",
    "tests/test_support_gallery_update.py",
    "tests/test_idol_road_sample_ready.py",
    "tests/test_ind_exam_grid_art.py",
    "tests/test_live_shared_item_art.py",
    "tests/test_audit_card_gallery_views.py",
    "tests/test_cultivation_client_options.py",
    "tests/test_cultivation_preferences.py",
    "tests/test_exam_tracker_switch.py",
    "tests/test_hif_repeat_and_defeat.py",
    "tests/test_live_core_entry_languages.py",
    "tests/test_memory_choices.py",
    "tests/test_cultivation_p_items.py",
    "tests/test_exam_models.py",
    "tests/test_hiro_cultivation_indexes.py",
    "tests/test_hiro_opening.py",
    "tests/test_idol_road_retry_target.py",
    "tests/test_ind_enchant_art.py",
    "tests/test_ind_finishlive.py",
    "tests/test_ind_hand_evidence.py",
    "tests/test_ind_memoryfilter.py",
    "tests/test_ind_start.py",
    "tests/test_ind_vindex.py",
    "tests/test_live_core_cultivation_receipts.py",
    "tests/test_live_core_formation_search.py",
    "tests/test_live_core_memory_screen.py",
    "tests/test_live_core_session.py",
    "tests/test_live_core_switch.py",
    "tests/test_production_skill_supplement.py",
    "tests/test_hif_memory_art.py",
    "tests/test_live_core_formation.py",
    "tests/test_live_core_gallery_audit.py",
    "tests/test_card_badge_gallery_builder.py",
    "tests/test_formation_art_updates.py",
    "tests/test_idol_road_route_select.py",
    "tests/test_idol_road_route_timing.py",
    "tests/test_ind_proddrinks.py",
    "tests/test_ind_qualifier_recovery.py",
    "tests/test_live_core_choice_chain.py",
    "tests/test_live_core_dialogs.py",
    "tests/test_live_core_entry.py",
    "tests/test_live_core_feedback_legacy.py",
    "tests/test_live_core_input.py",
    "tests/test_live_core_playback_chain.py",
    "tests/test_live_core_recorded_guard.py",
    "tests/test_live_core_recorded_recovery.py",
    "tests/test_live_core_skip_templates.py",
    "tests/test_memory_result.py",
    "tests/test_memory_scan.py",
    "tests/test_memory_settings.py",
    "tests/test_memory_settlement.py",
    "tests/test_memory_targets.py",
    "tests/test_p_item_text_audit.py",
    "tests/test_recognition_asset_audit.py",
    "tests/test_support_bank.py",
    "tests/test_ind_cancel_receipts.py",
    "tests/test_ind_hifcore.py",
    "tests/test_ind_hifdrinks.py",
    "tests/test_ind_interval_ack.py",
    "tests/test_ind_nia.py",
    "tests/test_ind_prodcardfilter.py",
    "tests/test_ind_prodcardops.py",
    "tests/test_ind_prodintervals.py",
    "tests/test_ind_prodshops.py",
    "tests/test_ind_produceops.py",
    "tests/test_ind_runtime_play.py",
    "tests/test_live_core_choice.py",
    "tests/test_live_core_choice_guard.py",
    "tests/test_live_core_daily.py",
    "tests/test_live_core_dispatch_guard.py",
    "tests/test_live_core_feedback.py",
    "tests/test_live_core_feedback_native.py",
    "tests/test_live_core_interval.py",
    "tests/test_live_core_playback.py",
    "tests/test_live_core_tops.py",
    "tests/test_live_core_visiblemoves.py",
    "tests/test_skill_card_customization_coverage.py",
    "tests/test_arena_dual_engine.py",
    "tests/test_arena_import.py",
    "tests/test_arena_planner.py",
    "tests/test_arena_event_exclusion.py",
    "tests/test_ind_runtime_projection.py",
    "tests/test_ind_hifrewards.py",
    "tests/test_ind_hifshop.py",
    "tests/test_live_core_hif.py",
    "tests/test_live_core_routes.py",
    "tests/test_live_core_screen.py",
    "tests/test_paid_cultivation_reentry.py",
    "tools/task275/tests/test_build_tower_choice_runtime.py",
    "tests/fixtures/live_decision/task275_anomaly_golden_v1.json",
    "tests/test_arena_grade.py",
    "tests/test_arena_stage_catalog.py",
    "tests/test_battle_advice_mock.py",
    "tests/test_gkms_v2_observation.py",
    "tests/test_live_perception_evidence.py",
    "tests/test_task275_genki_suppression.py",
    "tests/test_task275_gkms_shadow_adapter.py",
    "tests/test_task275_high_score.py",
    "tests/test_task275_item_assets.py",
    "tests/test_task275_item_lifecycle.py",
    "tests/test_task280_b38_preflight.py",
    "tests/test_task280_b38_rules.py",
    "tests/test_task280_decision_box.py",
    "tests/test_task280_gkbench_smoke.py",
    "tests/test_task280_official_coverage.py",
    "tests/test_task280_uinet21_hosted.py",
    "tests/test_task280_uiobs_bridge.py",
    "tests/test_task285_seed_bench.py",
    "tests/test_task410_public_arena_regressions.py",
)

# These tests arrive with the optional adviser modules. Never traverse
# their test directory or export local advisers, recordings or manifests.
ADVISOR_TESTS = (
    "tests/test_advisor_rpc.py",
    "tests/test_external_exam_advisor.py",
    "tests/test_ind_external_produce.py",
)

GENERATED_FILE_ALLOWLIST = (
    ".gitignore",
    "ASSET_PROVENANCE.md",
    "README.md",
)

FORBIDDEN_PATH_NAMES = {
    ".claude",
    ".local",
    ".vscode",
    "AGENTS.md",
    "PROJECT_CONTEXT.md",
    "ROADMAP.md",
    "TASKS.md",
    "appsettings.json",
    "config",
    "debug",
    "docs",
    "live_provider_assessments.json",
    "tests",
}
FORBIDDEN_PATH_NAMES_CASEFOLD = {name.casefold() for name in FORBIDDEN_PATH_NAMES}

PROJECT_VERSION_PATTERN = re.compile(
    r"^v(?P<major>0|[1-9]\d*)\."
    r"(?P<minor>0|[1-9]\d*)\."
    r"(?P<patch>0|[1-9]\d*)$"
)
LEGACY_PUBLIC_VERSION_PATTERN = re.compile(
    r"^v(?P<major>0|[1-9]\d*)\."
    r"(?P<minor>0|[1-9]\d*)\."
    r"(?P<patch>0|[1-9]\d*)\+gkh\.(?P<date>\d{6})$"
)
KNOWN_LEGACY_PUBLIC_VERSIONS = {
    "v1.4.8+gkh.260823",
    "v1.4.9+gkh.260824",
}
# Approved message-only migration of the original public root. The object ID
# binds its tree, identity and date as well as its title; other roots stay invalid.
RENAMED_LEGACY_PUBLIC_ROOT = "68ba22280553a144578663bf29952ad0597cab9f"
RENAMED_LEGACY_PUBLIC_ROOT_MESSAGE = "chore(project): 初始化 MaaGakumasu 派生源码与工具"
MINIMUM_INDEPENDENT_PROJECT_VERSION = "v0.1.0"
FIRST_PUBLISHABLE_INDEPENDENT_PROJECT_VERSION = "v0.1.1"
RESERVED_UNPUBLISHABLE_PROJECT_VERSIONS = frozenset({"v0.1.0"})
REPOSITORY_PATTERN = re.compile(r"^https://github\.com/[^/\s]+/[^/\s]+$")
PUBLIC_AUTHOR_NAME = "Kirinigh"
PUBLIC_AUTHOR_EMAIL = "293894750+Kirinigh@users.noreply.github.com"
LEGACY_PUBLIC_AUTHOR_NAME = "Gakumas Helper Release"
LEGACY_PUBLIC_AUTHOR_EMAIL = "noreply@gakumas-helper.invalid"
PUBLIC_IDENTITY_EMAILS = frozenset({PUBLIC_AUTHOR_EMAIL, LEGACY_PUBLIC_AUTHOR_EMAIL})
PUBLIC_HISTORY_IDENTITIES = frozenset(
    "|".join((name, email, name, email))
    for name, email in (
        (PUBLIC_AUTHOR_NAME, PUBLIC_AUTHOR_EMAIL),
        (LEGACY_PUBLIC_AUTHOR_NAME, LEGACY_PUBLIC_AUTHOR_EMAIL),
    )
)
INTERNAL_TASK_IDENTIFIER_PATTERN = re.compile(rb"(?i)\bTA" rb"SK-[0-9]{3}\b")
ZIP_CONTAINER_SUFFIXES = {".jar", ".npz", ".whl", ".zip"}
WINDOWS_RESERVED_PATH_STEMS = {
    "aux",
    "clock$",
    "con",
    "conin$",
    "conout$",
    "nul",
    "prn",
    *(f"com{suffix}" for suffix in (*range(1, 10), "¹", "²", "³")),
    *(f"lpt{suffix}" for suffix in (*range(1, 10), "¹", "²", "³")),
}
CURRENT_INTERFACE_FORBIDDEN_FIELDS = (
    "mirrorchyan_rid",
    "mirrorchyan_multiplatform",
)
ANNOUNCEMENT_PLACEHOLDER_PATTERN = re.compile(r"@[A-Z][A-Z0-9_]*@")


class PublicSnapshotError(RuntimeError):
    """Raised when a public source snapshot would violate the release boundary."""


class PublicHistoryValidationCache:
    """Reuse successful immutable file checks within one Python release batch.

    Git structure, paths, commit metadata and release lineage are still checked
    for every history traversal. The final HEAD is always scanned in full.
    """

    def __init__(self) -> None:
        self._files: set[tuple[str, str]] = set()
        self._reference_trees: set[tuple[str, str]] = set()
        self._machine_markers: tuple[bytes, ...] | None = None
        self.files_scanned = 0
        self.bytes_scanned = 0
        self.file_checks_reused = 0

    def _prepare(self) -> None:
        markers = private_machine_markers()
        if markers != self._machine_markers:
            self._files.clear()
            self._reference_trees.clear()
            self._machine_markers = markers


PUBLIC_ANNOUNCEMENT_PATH = "assets/resource/announcement/01_更新公告.md"
LEGACY_CHANGELOG_PATH = "assets/resource/Changelog.md"
# The old PR-side packaging experiment was removed before the public merge.
# Always rescan it and never allow it in a new export.
HISTORICAL_TOWER_TOOL = "tools/idol_road/package.py"
HISTORY_METADATA_PATHS = frozenset({
    HISTORICAL_TOWER_TOOL, *HISTORICAL_SDK_BLOBS,
    "assets/interface.json", "pyproject.toml",
    PUBLIC_ANNOUNCEMENT_PATH, LEGACY_CHANGELOG_PATH,
})


def _published_announcement_path(paths: set[str]) -> str | None:
    for relative in (PUBLIC_ANNOUNCEMENT_PATH, LEGACY_CHANGELOG_PATH):
        if relative in paths:
            return relative
    return None


def _remove_tree(path: Path) -> None:
    if not path.exists():
        return

    def make_writable_and_retry(
        function: Callable[[str], object], target: str, _error: BaseException
    ) -> None:
        os.chmod(target, 0o700)
        function(target)

    shutil.rmtree(path, onexc=make_writable_and_retry)


def _reject_internal_task_identifiers(output: Path) -> None:
    for path in output.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(output).as_posix()
        if INTERNAL_TASK_IDENTIFIER_PATTERN.search(relative.encode("utf-8")):
            raise PublicSnapshotError(
                f"public snapshot contains an internal task identifier in a path: {relative}"
            )
        payload = path.read_bytes()
        if INTERNAL_TASK_IDENTIFIER_PATTERN.search(payload):
            raise PublicSnapshotError(
                f"public snapshot contains an internal task identifier: {relative}"
            )
        if path.suffix.casefold() not in ZIP_CONTAINER_SUFFIXES or not zipfile.is_zipfile(path):
            continue
        with zipfile.ZipFile(path) as archive:
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                if INTERNAL_TASK_IDENTIFIER_PATTERN.search(entry.filename.encode("utf-8")):
                    raise PublicSnapshotError(
                        "public snapshot contains an internal task identifier in "
                        f"{relative}!{entry.filename}"
                    )
                member = archive.read(entry)
                if INTERNAL_TASK_IDENTIFIER_PATTERN.search(member):
                    raise PublicSnapshotError(
                        "public snapshot contains an internal task identifier in "
                        f"{relative}!{entry.filename}"
                    )


def _run(
    arguments: tuple[str, ...],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> str:
    completed = subprocess.run(
        arguments,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
        env=env,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()[-4000:]
        raise PublicSnapshotError(f"command failed ({' '.join(arguments[:3])}): {detail}")
    return completed.stdout.strip()


def _run_bytes(
    arguments: tuple[str, ...],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> bytes:
    completed = subprocess.run(
        arguments,
        cwd=cwd,
        capture_output=True,
        timeout=120,
        check=False,
        env=env,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout)[-4000:].decode("utf-8", errors="replace")
        raise PublicSnapshotError(f"command failed ({' '.join(arguments[:3])}): {detail.strip()}")
    return completed.stdout


def _materialize_git_blobs(
    repository: Path,
    blobs: dict[str, list[Path]],
    *,
    temporary_directory: Path,
    env: dict[str, str],
) -> None:
    """Read each distinct blob once without buffering the whole tree in memory."""
    if not blobs:
        return
    with tempfile.TemporaryFile(dir=temporary_directory) as batch_output:
        try:
            completed = subprocess.run(
                ("git", "cat-file", "--batch"),
                input="".join(f"{object_sha}\n" for object_sha in blobs).encode("ascii"),
                cwd=repository,
                stdout=batch_output,
                stderr=subprocess.PIPE,
                timeout=120,
                check=False,
                env=env,
            )
        except subprocess.TimeoutExpired as error:
            raise PublicSnapshotError("Git batch object read timed out") from error
        if completed.returncode != 0:
            detail = completed.stderr[-4000:].decode("utf-8", errors="replace").strip()
            raise PublicSnapshotError(f"Git batch object read failed: {detail}")
        batch_output.seek(0)
        for object_sha, targets in blobs.items():
            header = batch_output.readline(256)
            match = re.fullmatch(rb"([0-9a-f]{40}) blob (0|[1-9][0-9]*)\n", header)
            if match is None or match[1].decode("ascii") != object_sha:
                raise PublicSnapshotError(f"Git batch returned an invalid blob header: {object_sha}")
            size = int(match[2])
            digest = hashlib.sha1(b"blob " + match[2] + b"\0")
            target = targets[0]
            target.parent.mkdir(parents=True, exist_ok=True)
            remaining = size
            with target.open("wb") as output:
                while remaining:
                    chunk = batch_output.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise PublicSnapshotError(f"Git batch returned a truncated blob: {object_sha}")
                    output.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
            if batch_output.read(1) != b"\n":
                raise PublicSnapshotError(f"Git batch returned an invalid blob boundary: {object_sha}")
            if digest.hexdigest() != object_sha:
                raise PublicSnapshotError(f"Git batch returned mismatched blob content: {object_sha}")
            for duplicate_target in targets[1:]:
                duplicate_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target, duplicate_target)
        if batch_output.read(1):
            raise PublicSnapshotError("Git batch returned unexpected trailing data")


def _materialize_git_tree(
    repository: Path,
    revision: str,
    destination: Path,
    *,
    env: dict[str, str],
    verified_files: set[tuple[str, str]] | None = None,
    listed_files: dict[str, str] | None = None,
    verified_references: set[tuple[str, str]] | None = None,
    listed_references: set[tuple[str, str]] | None = None,
) -> int:
    if destination.exists():
        raise PublicSnapshotError(f"Git tree destination already exists: {destination}")
    destination.mkdir()
    listing = _run_bytes(
        ("git", "ls-tree", "-r", "-t", "-z", "--full-tree", revision),
        cwd=repository,
        env=env,
    )
    records = listing.split(b"\0")
    if records and records[-1] == b"":
        records.pop()
    seen_entries: set[str] = set()
    seen_prefix_casefold: dict[str, str] = {}
    tree_paths: set[str] = set()
    blob_paths: set[str] = set()
    blob_targets: dict[str, list[Path]] = {}
    path_machine_markers = private_machine_markers()
    # These validators compare a manifest with its entire directory. A new
    # tree ID (even a deletion alone) requires every referenced member.
    recheck: list[str] = []
    for record in records:
        try:
            metadata, raw_path = record.split(b"\t", 1)
            mode, object_type, object_sha = metadata.decode("ascii").split()
            git_path = raw_path.decode("utf-8")
        except (UnicodeDecodeError, ValueError) as error:
            raise PublicSnapshotError("public Git tree contains an invalid entry") from error
        is_blob = object_type == "blob" and mode in {"100644", "100755"}
        is_tree = object_type == "tree" and mode == "040000"
        if not is_blob and not is_tree:
            raise PublicSnapshotError(
                f"public Git tree contains an unsupported entry: {git_path} ({mode} {object_type})"
            )
        if re.fullmatch(r"[0-9a-f]{40}", object_sha) is None:
            raise PublicSnapshotError(f"public Git tree contains an invalid object id: {git_path}")
        if git_path.startswith("/") or "\\" in git_path:
            raise PublicSnapshotError(f"public Git tree contains an unsafe path: {git_path}")
        parts = git_path.split("/")
        if any(
            not part
            or part in {".", ".."}
            or part.endswith((".", " "))
            or any(character in '<>:"\\|?*' or ord(character) < 32 for character in part)
            for part in parts
        ):
            raise PublicSnapshotError(f"public Git tree contains an unsafe path: {git_path}")
        if any(
            part.split(".", 1)[0].rstrip(" ").casefold() in WINDOWS_RESERVED_PATH_STEMS
            for part in parts
        ):
            raise PublicSnapshotError(
                f"public Git tree contains a reserved Windows device path: {git_path}"
            )
        try:
            validate_relative_path(
                Path(*parts),
                is_directory=is_tree,
                allowed_emails=PUBLIC_IDENTITY_EMAILS,
                allow_arena_engine_config=False,
                machine_markers=path_machine_markers,
            )
        except PrivacyGateError as error:
            raise PublicSnapshotError(str(error)) from error
        if git_path in seen_entries:
            raise PublicSnapshotError(f"public Git tree contains a duplicate path: {git_path}")
        seen_entries.add(git_path)
        for length in range(1, len(parts) + 1):
            prefix = "/".join(parts[:length])
            prefix_casefolded = prefix.casefold()
            previous_prefix = seen_prefix_casefold.get(prefix_casefolded)
            if previous_prefix is not None and previous_prefix != prefix:
                raise PublicSnapshotError(
                    "public Git tree contains a case-colliding path prefix: "
                    f"{previous_prefix} and {prefix}"
                )
            seen_prefix_casefold[prefix_casefolded] = prefix
        if is_tree:
            tree_paths.add(git_path)
            if git_path in (HIF_ITEM_REFERENCE_DIRECTORY, HIF_DRINK_ICON_DIRECTORY):
                key = (git_path, object_sha)
                if listed_references is not None:
                    listed_references.add(key)
                if verified_references is None or key not in verified_references:
                    recheck.append(git_path + "/")
            continue
        blob_paths.add(git_path)
        if listed_files is not None:
            listed_files[git_path] = object_sha
        if (
            verified_files is not None
            and (git_path, object_sha) in verified_files
            and git_path not in HISTORY_METADATA_PATHS
            # A validated old fixture cannot be reused beyond its historical allowance.
            and git_path not in published.HISTORICAL_HIF_FILES
            and not git_path.startswith(tuple(recheck))
        ):
            continue
        blob_targets.setdefault(object_sha, []).append(destination.joinpath(*parts))
    nonempty_tree_paths = {
        "/".join(blob_path.split("/")[:length])
        for blob_path in blob_paths
        for length in range(1, len(blob_path.split("/")))
    }
    empty_tree_paths = sorted(tree_paths - nonempty_tree_paths)
    if empty_tree_paths:
        raise PublicSnapshotError(
            f"public Git tree contains an empty directory: {empty_tree_paths[0]}"
        )
    _materialize_git_blobs(
        repository,
        blob_targets,
        temporary_directory=destination.parent,
        env=env,
    )
    return len(blob_paths)


def _retain_public_inputs(source: Path, output: Path, parent_paths: set[str]) -> None:
    """Carry only explicitly reviewed additional inputs. A stale export cannot discard published tests or guides."""
    for relative in (*published.PUBLISHED_INPUTS, *ADVISOR_TESTS):
        if (source / relative).is_file() and not (output / relative).exists():
            _copy_file(source, output, relative)
    required = {
        name for name in parent_paths
        if name.startswith("guides/") or "tests" in Path(name).parts or name in published.PUBLISHED_INPUTS
    }
    if required & published.RETIRED_HIF_INPUTS:
        # Only this explicit transition replaces a previous guide or test.
        required.difference_update(published.RETIRED_HIF_INPUTS)
        required.update(published.HIF_REPLACEMENTS)
    missing = sorted(name for name in required if not (output / name).is_file())
    if missing:
        raise PublicSnapshotError(f"public export would drop previously published inputs: {missing[:8]}")


def _copy_file(source_root: Path, output: Path, relative: str) -> None:
    source = source_root / relative
    if not source.is_file():
        raise PublicSnapshotError(f"allowlisted source file is missing: {relative}")
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _copy_tree(source_root: Path, output: Path, relative: str) -> None:
    source = source_root / relative
    if not source.is_dir():
        raise PublicSnapshotError(f"allowlisted source directory is missing: {relative}")
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source,
        destination,
        ignore=lambda _directory, names: {
            name for name in names
            if name == "__pycache__" or name.endswith((".pyc", ".pyo"))
            or (relative == "tools/card-embedding" and name.casefold() == "support-sources")
        },
    )


def _replace_required_toml_line(section: str, key: str, replacement: str) -> str:
    pattern = re.compile(rf"(?m)^{re.escape(key)}\s*=.*$")
    updated, replacements = pattern.subn(replacement, section)
    if replacements != 1:
        raise PublicSnapshotError(f"pyproject [project] must define {key} exactly once")
    return updated


def _replace_required_toml_array(section: str, key: str, values: list[str]) -> str:
    pattern = re.compile(rf"(?ms)^{re.escape(key)}\s*=\s*\[.*?^\]\s*$")
    rendered = f"{key} = [\n" + "".join(
        f"    {json.dumps(value, ensure_ascii=False)},\n" for value in values
    ) + "]\n"
    updated, replacements = pattern.subn(rendered, section)
    if replacements != 1:
        raise PublicSnapshotError(f"pyproject [project] must define {key} exactly once")
    return updated


def _rewrite_pyproject(path: Path, *, version: str, repository: str) -> None:
    try:
        text = path.read_text(encoding="utf-8")
        metadata = tomllib.loads(text)
        project = metadata["project"]
        classifiers = project["classifiers"]
        dependencies = project["dependencies"]
    except (OSError, tomllib.TOMLDecodeError, KeyError, TypeError) as error:
        raise PublicSnapshotError("public pyproject metadata is unavailable or invalid") from error
    if not isinstance(classifiers, list) or not all(isinstance(value, str) for value in classifiers):
        raise PublicSnapshotError("public pyproject classifiers must be an array of strings")
    if not isinstance(dependencies, list) or not all(isinstance(value, str) for value in dependencies):
        raise PublicSnapshotError("public pyproject dependencies must be an array of strings")

    project_header = re.search(r"(?m)^\[project\]\s*$", text)
    if project_header is None:
        raise PublicSnapshotError("pyproject is missing [project]")
    following = re.search(r"(?m)^\[", text[project_header.end() :])
    project_end = (
        project_header.end() + following.start() if following is not None else len(text)
    )
    project_section = text[project_header.end() : project_end]
    project_section = _replace_required_toml_line(
        project_section,
        "version",
        f'version = "{version.removeprefix("v")}"',
    )
    project_section = _replace_required_toml_line(
        project_section,
        "license",
        'license = {text = "AGPL-3.0-only"}',
    )
    public_classifiers = [
        value for value in classifiers if not value.startswith("License ::")
    ]
    license_classifier = "License :: OSI Approved :: GNU Affero General Public License v3"
    audience_index = next(
        (
            index + 1
            for index, value in enumerate(public_classifiers)
            if value.startswith("Intended Audience ::")
        ),
        len(public_classifiers),
    )
    public_classifiers.insert(audience_index, license_classifier)
    project_section = _replace_required_toml_array(
        project_section,
        "classifiers",
        public_classifiers,
    )
    public_dependencies = list(dependencies)
    if not any(value.casefold() == "opencv-python-headless" for value in public_dependencies):
        public_dependencies.append("opencv-python-headless")
    project_section = _replace_required_toml_array(
        project_section,
        "dependencies",
        public_dependencies,
    )
    text = text[: project_header.end()] + project_section + text[project_end:]

    urls_header = re.search(r"(?m)^\[project\.urls\]\s*$", text)
    if urls_header is None:
        raise PublicSnapshotError("pyproject is missing [project.urls]")
    following = re.search(r"(?m)^\[", text[urls_header.end() :])
    urls_end = urls_header.end() + following.start() if following is not None else len(text)
    urls_section = text[urls_header.end() : urls_end]
    urls_section = _replace_required_toml_line(
        urls_section,
        "Homepage",
        f'Homepage = "{repository}"',
    )
    urls_section = _replace_required_toml_line(
        urls_section,
        "Repository",
        f'Repository = "{repository}"',
    )
    urls_section = _replace_required_toml_line(
        urls_section,
        "Issues",
        f'Issues = "{repository}/issues"',
    )
    text = text[: urls_header.end()] + urls_section + text[urls_end:]

    try:
        rewritten = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise PublicSnapshotError("rewritten public pyproject is invalid TOML") from error
    rewritten_project = rewritten.get("project", {})
    rewritten_urls = rewritten_project.get("urls", {})
    if (
        rewritten_project.get("version") != version.removeprefix("v")
        or rewritten_project.get("license") != {"text": "AGPL-3.0-only"}
        or license_classifier not in rewritten_project.get("classifiers", [])
        or any("MIT License" in value for value in rewritten_project.get("classifiers", []))
        or "opencv-python-headless" not in rewritten_project.get("dependencies", [])
        or rewritten_urls
        != {
            "Homepage": repository,
            "Repository": repository,
            "Issues": f"{repository}/issues",
        }
    ):
        raise PublicSnapshotError("rewritten public pyproject metadata is inconsistent")
    path.write_text(text, encoding="utf-8")


def _is_allowlisted_public_file(relative: Path) -> bool:
    normalized = relative.as_posix()
    if normalized.casefold().startswith("tools/card-embedding/support-sources/"):
        return False
    # These packages contain only code. A saved receipt or an exam frame
    # can have no private metadata and still be a user's session data.
    code_roots = ("agent/live_decision/live_core/", "agent/route/", "agent/production/")
    if normalized.casefold().startswith(code_roots) and relative.suffix != ".py":
        return False
    if normalized in FORMATION_SOURCE or normalized in FORMATION_TESTS:
        return True
    if normalized.startswith(f"{HIF_DRINK_ICON_DIRECTORY}/"):
        return normalized.removeprefix(f"{HIF_DRINK_ICON_DIRECTORY}/") in HIF_DRINK_ICON_FILES
    if normalized.startswith(f"{HIF_ITEM_REFERENCE_DIRECTORY}/"):
        member = normalized.removeprefix(f"{HIF_ITEM_REFERENCE_DIRECTORY}/")
        return member in {"manifest.json", "crosswalk.json"} or bool(
            re.fullmatch(r"official-art/[a-zA-Z0-9_-]+\.webp", member)
        )
    if normalized in GENERATED_FILE_ALLOWLIST or normalized in FILE_ALLOWLIST:
        return True
    if normalized in PUBLIC_TEST_ALLOWLIST or normalized in ADVISOR_TESTS or normalized in published.PUBLISHED_INPUTS:
        return True
    if normalized in {f"assets/data/{name}" for name in DATA_ALLOWLIST}:
        return True
    return any(
        normalized.startswith(f"{directory}/")
        for directory in DIRECTORY_ALLOWLIST
    )


def _release_commit_date(release_date: str) -> str:
    try:
        calendar_date = datetime.strptime(release_date, "%Y-%m-%d")
    except ValueError as error:
        raise PublicSnapshotError("release date must use a valid YYYY-MM-DD calendar date") from error
    if calendar_date.strftime("%Y-%m-%d") != release_date:
        raise PublicSnapshotError("release date must use zero-padded YYYY-MM-DD")
    return calendar_date.strftime("%Y-%m-%dT00:00:00Z")


def _legacy_version_commit_date(version: str) -> str:
    match = LEGACY_PUBLIC_VERSION_PATTERN.fullmatch(version)
    if match is None:
        raise PublicSnapshotError("legacy public version is invalid")
    try:
        calendar_date = datetime.strptime(f"20{match.group('date')}", "%Y%m%d")
    except ValueError as error:
        raise PublicSnapshotError("legacy public version contains an invalid calendar date") from error
    return calendar_date.strftime("%Y-%m-%dT00:00:00Z")


def _version_core(match: re.Match[str]) -> tuple[int, int, int]:
    return tuple(int(match.group(name)) for name in ("major", "minor", "patch"))


def _legacy_version_lineage_key(version: str) -> tuple[tuple[int, int, int], int, int]:
    match = LEGACY_PUBLIC_VERSION_PATTERN.fullmatch(version)
    if match is None:
        raise PublicSnapshotError("legacy public version is invalid")
    return (
        _version_core(match),
        int(match.group("date")),
        0,
    )


def _project_version_key(version: str) -> tuple[int, int, int]:
    match = PROJECT_VERSION_PATTERN.fullmatch(version)
    if match is None:
        raise PublicSnapshotError(
            "public release version must use independent GKH SemVer vMAJOR.MINOR.PATCH"
        )
    version_key = _version_core(match)
    first_version_match = PROJECT_VERSION_PATTERN.fullmatch(MINIMUM_INDEPENDENT_PROJECT_VERSION)
    assert first_version_match is not None
    if version_key < _version_core(first_version_match):
        raise PublicSnapshotError(
            "public release version must not precede the first independent GKH version "
            f"{MINIMUM_INDEPENDENT_PROJECT_VERSION}"
        )
    return version_key


def _release_commit_message(version: str) -> str:
    return f"chore(release): 准备 {version}"


def _release_version_from_message(message: str, *, commit: str | None = None) -> str | None:
    if commit == RENAMED_LEGACY_PUBLIC_ROOT and message == RENAMED_LEGACY_PUBLIC_ROOT_MESSAGE:
        return "v1.4.8+gkh.260823"
    legacy_prefix = "release: "
    if message.startswith(legacy_prefix):
        version = message.removeprefix(legacy_prefix)
        return version if version in KNOWN_LEGACY_PUBLIC_VERSIONS else None
    prefix = "chore(release): 发布 "
    suffix = " 并同步更新文档与公告"
    if message.startswith(prefix) and message.endswith(suffix):
        version = message[len(prefix) : -len(suffix)]
        if PROJECT_VERSION_PATTERN.fullmatch(version) is not None:
            return version
    prefix = "chore(release): 准备 "
    if message.startswith(prefix):
        version = message.removeprefix(prefix)
        if PROJECT_VERSION_PATTERN.fullmatch(version) is not None:
            return version
    return None


def _validate_source_commit_message(message: str) -> None:
    lines = message.split("\n")
    if (
        not message
        or message != message.strip()
        or any(ord(char) < 32 and char not in "\n\t" for char in message)
        or re.fullmatch(
            r"(?:feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)"
            r"(?:\([a-z0-9][a-z0-9_./-]*\))?!?: \S.*",
            lines[0],
        ) is None
        or "(release)" in lines[0].split(":", 1)[0]
        or (len(lines) > 1 and (lines[1] or len(lines) < 3))
    ):
        raise PublicSnapshotError(
            "source commit message must describe a change using type(scope): summary, "
            "with an optional body after a blank line; release scope is reserved"
        )


def _render_startup_announcement(
    template: str,
    *,
    version: str,
    repository: str,
) -> str:
    if "@VERSION@" not in template:
        raise PublicSnapshotError("startup announcement must contain @VERSION@")
    rendered = template.replace("@VERSION@", version).replace("@REPOSITORY@", repository)
    unresolved = sorted(set(ANNOUNCEMENT_PLACEHOLDER_PATTERN.findall(rendered)))
    if unresolved:
        raise PublicSnapshotError(
            "startup announcement contains unresolved placeholders: " + ", ".join(unresolved)
        )
    return rendered.rstrip() + "\n"


def _validate_hif_item_references(directory: Path) -> None:
    try:
        manifest = json.loads((directory / "manifest.json").read_bytes())
        expected = manifest["rendered_sha256"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PublicSnapshotError("invalid cultivation P-item reference manifest") from error
    if not isinstance(expected, dict) or not expected or any(
        re.fullmatch(r"[a-zA-Z0-9_-]+\.webp", name) is None
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None
        for name, digest in expected.items()
    ):
        raise PublicSnapshotError("invalid cultivation P-item reference inventory")
    images = directory / "official-art"
    members = {path.name for path in images.iterdir() if path.is_file()} if images.is_dir() else set()
    if members != expected.keys() or not (directory / "crosswalk.json").is_file():
        raise PublicSnapshotError("cultivation P-item reference files differ from their manifest")
    for name, digest in expected.items():
        if hashlib.sha256((images / name).read_bytes()).hexdigest() != digest.lower():
            raise PublicSnapshotError(f"cultivation P-item reference differs from its manifest: {name}")


def _validate_hif_drink_icons(directory: Path) -> None:
    try:
        manifest = json.loads((directory / "manifest.json").read_bytes())
        ids = manifest["ids"]
        hashes = manifest["icon_sha256"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PublicSnapshotError("invalid cultivation drink icon manifest") from error
    if (
        manifest.get("schema") != 1
        or not isinstance(ids, list)
        or len(ids) != len(HIF_DRINK_ICON_IDS)
        or any(not isinstance(item_id, str) for item_id in ids)
        or set(ids) != HIF_DRINK_ICON_IDS
        or not isinstance(hashes, dict)
        or hashes.keys() != HIF_DRINK_ICON_IDS
    ):
        raise PublicSnapshotError("invalid cultivation drink icon inventory")
    members = {path.name for path in directory.iterdir() if path.is_file()}
    if members != HIF_DRINK_ICON_FILES:
        raise PublicSnapshotError("cultivation drink icon files differ from their manifest")
    for item_id, digest in hashes.items():
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            raise PublicSnapshotError(f"invalid cultivation drink icon SHA-256: {item_id}")
        if hashlib.sha256((directory / f"{item_id}.png").read_bytes()).hexdigest() != digest.lower():
            raise PublicSnapshotError(f"cultivation drink icon differs from its manifest: {item_id}")


def _validate_snapshot(
    output: Path, *, history_commit: str | None = None, reviewed_source_history: bool = False,
    hif_history: frozenset[str] = frozenset(),
) -> dict[str, int]:
    public_test_paths = {Path(path) for path in PUBLIC_TEST_ALLOWLIST + FORMATION_TESTS + ADVISOR_TESTS + published.PUBLISHED_TESTS}
    old_inputs = published.HISTORICAL_HIF_FILES if history_commit and history_commit in hif_history else ()
    public_test_paths.update(Path(name) for name in old_inputs if "tests" in Path(name).parts)
    public_test_ancestors = {parent for path in public_test_paths for parent in path.parents}
    for path in output.rglob("*"):
        relative = path.relative_to(output)
        is_public_test_path = relative in public_test_paths or relative in public_test_ancestors and path.is_dir()
        if not is_public_test_path and any(
            part.casefold() in FORBIDDEN_PATH_NAMES_CASEFOLD for part in relative.parts
        ):
            raise PublicSnapshotError(f"public snapshot contains a forbidden path: {relative.as_posix()}")
        historical_tool = history_commit in TOWER_COMMITS and relative.as_posix() == HISTORICAL_TOWER_TOOL
        if (path.is_file() and not historical_tool and relative.as_posix() not in old_inputs
                and not _is_allowlisted_public_file(relative)):
            raise PublicSnapshotError(
                f"public snapshot contains a file outside the public allowlist: {relative.as_posix()}"
            )
    item_references = output / HIF_ITEM_REFERENCE_DIRECTORY
    if item_references.exists():
        _validate_hif_item_references(item_references)
    drink_icons = output / HIF_DRINK_ICON_DIRECTORY
    if drink_icons.exists():
        _validate_hif_drink_icons(drink_icons)
    _reject_internal_task_identifiers(output)
    try:
        return validate_tree(
            output,
            project_path_predicate=lambda _relative: True,
            allowed_emails=PUBLIC_IDENTITY_EMAILS,
            allow_arena_engine_config=False,
            reviewed_source_history=reviewed_source_history and history_commit is not None,
        )
    except PrivacyGateError as error:
        raise PublicSnapshotError(str(error)) from error


def _file_inventory(root: Path) -> dict[str, tuple[int, str]]:
    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(root).parts
    }


def _release_git_environment(empty_config: Path, *, commit_date: str) -> dict[str, str]:
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    environment.update(
        {
            "GIT_AUTHOR_NAME": PUBLIC_AUTHOR_NAME,
            "GIT_AUTHOR_EMAIL": PUBLIC_AUTHOR_EMAIL,
            "GIT_COMMITTER_NAME": PUBLIC_AUTHOR_NAME,
            "GIT_COMMITTER_EMAIL": PUBLIC_AUTHOR_EMAIL,
            "GIT_AUTHOR_DATE": commit_date,
            "GIT_COMMITTER_DATE": commit_date,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": str(empty_config),
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_OPTIONAL_LOCKS": "0",
        }
    )
    return environment


def _git_path(repository: Path, name: str, *, env: dict[str, str]) -> Path:
    value = Path(_run(("git", "rev-parse", "--git-path", name), cwd=repository, env=env))
    if not value.is_absolute():
        value = repository / value
    return value.resolve()


def _git_common_dir(repository: Path, *, env: dict[str, str]) -> Path:
    value = Path(_run(("git", "rev-parse", "--git-common-dir"), cwd=repository, env=env))
    if not value.is_absolute():
        value = repository / value
    return value.resolve()


def _verify_message_identifiers(commit: str, raw_commit: bytes) -> None:
    body = raw_commit.partition(b"\n\n")[2]
    identifiers = INTERNAL_TASK_IDENTIFIER_PATTERN.findall(body)
    if not identifiers:
        return
    header = f"commit {len(raw_commit)}\0".encode("ascii")
    if (
        commit != published.REVIEWED_LEGACY_NOTE
        or len(identifiers) != 2
        or hashlib.sha1(header + raw_commit).hexdigest() != commit
    ):
        raise PublicSnapshotError("public history contains an internal task identifier in a message")


def _check_parent_dates(commit: str, parents: tuple[str, ...], day: str, verified_days: dict[str, str]) -> None:
    # A reversed topological traversal may visit an older sibling immediately
    # after a newer merge. Only actual parent edges constrain the commit day.
    for parent in parents:
        if parent not in verified_days:
            raise PublicSnapshotError(f"public history parent was not verified before its child: {commit}")
        if day < verified_days[parent]:
            raise PublicSnapshotError(f"public history commit dates are not monotonic: {commit}")


def _validate_public_history(
    *,
    parent_root: Path,
    parent_revision: str,
    source_root: Path,
    repository: str,
    temporary: Path,
    env: dict[str, str],
    history_cache: PublicHistoryValidationCache | None = None,
) -> tuple[str, ...]:
    history_cache = history_cache if history_cache is not None else PublicHistoryValidationCache()
    history_cache._prepare()
    parent_root = parent_root.resolve()
    if not parent_root.is_dir():
        raise PublicSnapshotError(f"public parent repository is missing: {parent_root}")
    if _run(("git", "rev-parse", "--is-inside-work-tree"), cwd=parent_root, env=env) != "true":
        raise PublicSnapshotError("public parent must be a non-bare Git working tree")
    top_level = Path(
        _run(("git", "rev-parse", "--show-toplevel"), cwd=parent_root, env=env)
    ).resolve()
    if top_level != parent_root:
        raise PublicSnapshotError("public parent path must be the repository top level")
    if _run(("git", "rev-parse", "--is-shallow-repository"), cwd=parent_root, env=env) != "false":
        raise PublicSnapshotError("public parent repository must contain the complete public history")
    if _run(("git", "rev-parse", "--show-object-format"), cwd=parent_root, env=env) != "sha1":
        raise PublicSnapshotError("public parent repository must use SHA-1 object identifiers")
    parent_git_dir = Path(
        _run(("git", "rev-parse", "--absolute-git-dir"), cwd=parent_root, env=env)
    ).resolve()
    parent_common_dir = _git_common_dir(parent_root, env=env)
    if parent_git_dir != (parent_root / ".git").resolve() or parent_common_dir != parent_git_dir:
        raise PublicSnapshotError("public parent must be an independent Git repository, not a linked worktree")
    if (parent_git_dir / "commondir").exists():
        raise PublicSnapshotError("public parent repository contains a commondir indirection")
    if parent_common_dir == _git_common_dir(source_root, env=env):
        raise PublicSnapshotError("development repository or worktree cannot be used as the public parent")
    if _run(("git", "status", "--short"), cwd=parent_root, env=env):
        raise PublicSnapshotError("public parent working tree must be clean")
    if _run(("git", "symbolic-ref", "--short", "HEAD"), cwd=parent_root, env=env) != "main":
        raise PublicSnapshotError("public parent must have main checked out")
    if _run(("git", "rev-parse", "HEAD"), cwd=parent_root, env=env) != parent_revision:
        raise PublicSnapshotError("public parent HEAD does not match the expected remote main")
    if _run(("git", "rev-parse", "refs/heads/main"), cwd=parent_root, env=env) != parent_revision:
        raise PublicSnapshotError("public parent main does not match the expected remote main")
    if _run(("git", "cat-file", "-t", parent_revision), cwd=parent_root, env=env) != "commit":
        raise PublicSnapshotError("public parent revision is not a commit")

    if _run(("git", "remote"), cwd=parent_root, env=env):
        raise PublicSnapshotError("public parent repository must not retain a Git remote")
    refs = _run(
        ("git", "for-each-ref", "--format=%(refname)"),
        cwd=parent_root,
        env=env,
    )
    if refs != "refs/heads/main":
        raise PublicSnapshotError(f"public parent repository contains unexpected refs: {refs}")

    if _run(("git", "for-each-ref", "--format=%(refname)", "refs/replace"), cwd=parent_root, env=env):
        raise PublicSnapshotError("public parent repository contains replace refs")
    for indirect_path in ("info/grafts", "objects/info/alternates", "shallow"):
        if _git_path(parent_root, indirect_path, env=env).exists():
            raise PublicSnapshotError(
                f"public parent repository contains forbidden Git indirection: {indirect_path}"
            )
    _run(("git", "fsck", "--full", "--strict", "--no-reflogs"), cwd=parent_root, env=env)

    history_lines = _run(
        ("git", "rev-list", "--reverse", "--topo-order", "--parents", parent_revision),
        cwd=parent_root,
        env=env,
    ).splitlines()
    commits: list[str] = []
    parents_by_commit: dict[str, tuple[str, ...]] = {}
    roots = 0
    for line in history_lines:
        fields = line.split()
        if len(fields) == 1:
            roots += 1
        elif len(fields) != 2 and fields[0] not in PUBLIC_MERGES:
            raise PublicSnapshotError("public parent history contains an unreviewed merge commit")
        commits.append(fields[0])
        parents_by_commit[fields[0]] = tuple(fields[1:])
    if roots != 1 or not commits or commits[-1] != parent_revision:
        raise PublicSnapshotError("public parent history must contain exactly one public root")
    try:
        public_pr = verify_public_pr(
            parents_by_commit,
            repository=repository,
            read_raw_commit=lambda commit: _run_bytes(
                ("git", "cat-file", "commit", commit), cwd=parent_root, env=env,
            ),
        )
    except ValueError as error:
        raise PublicSnapshotError(str(error)) from error

    # Only immutable ancestors of known public objects may use historical
    # SDK spellings. A later child that reintroduces one is checked normally.
    reviewed = set(published.INTERFACE_TRANSITIONS) | published.LATER_TAG_TARGETS | public_pr
    for key in reversed(commits):
        if key in reviewed:
            reviewed.update(parents_by_commit[key])
    hif_history = published.hif_ancestors(parents_by_commit)
    history_root = temporary / "verified-public-history"
    history_root.mkdir()
    seen_versions: set[str] = set()
    verified_days: dict[str, str] = {}
    previous_legacy_core: tuple[int, int, int] | None = None
    previous_legacy_date: int | None = None
    previous_legacy_revision: int | None = None
    previous_project_version: tuple[int, int, int] | None = None
    independent_namespace_started = False
    previous_public_version: str | None = None
    previous_changelog: bytes | None = None
    for index, commit in enumerate(commits):
        metadata = _run(
            ("git", "show", "-s", "--format=%an|%ae|%cn|%ce%n%s%n%aI%n%cI", commit),
            cwd=parent_root,
            env=env,
        ).splitlines()
        approved_pr_commit = commit in public_pr
        if len(metadata) != 4 or (not approved_pr_commit and metadata[0] not in PUBLIC_HISTORY_IDENTITIES):
            raise PublicSnapshotError(f"public history commit identity is not fixed: {commit}")
        transition = published.INTERFACE_TRANSITIONS.get(commit)
        known_timestamp = transition is not None or commit == published.LOCAL_TIMESTAMP_FIX
        public_version = transition or _release_version_from_message(metadata[1], commit=commit)
        source_update = public_version is None
        if source_update:
            if commit not in PUBLIC_MERGES:
                _validate_source_commit_message(metadata[1])
            if previous_project_version is None or previous_public_version is None:
                raise PublicSnapshotError("source update requires an independent public release parent")
            public_version = previous_public_version
        if not source_update and public_version in seen_versions:
            raise PublicSnapshotError(
                f"public history contains a duplicate version: {public_version}"
            )
        if public_version in RESERVED_UNPUBLISHABLE_PROJECT_VERSIONS:
            raise PublicSnapshotError(
                f"public history contains permanently reserved version: {public_version}"
            )
        legacy_match = LEGACY_PUBLIC_VERSION_PATTERN.fullmatch(public_version)
        if source_update:
            date = metadata[3][:10] if approved_pr_commit or known_timestamp else metadata[2].removesuffix("T00:00:00Z")
            expected_date = _release_commit_date(date)
            expected_message = None
        elif legacy_match is not None:
            if independent_namespace_started:
                raise PublicSnapshotError(
                    "legacy upstream-based versions cannot follow independent GKH SemVer"
                )
            expected_date = _legacy_version_commit_date(public_version)
            core_version, legacy_date, local_revision = _legacy_version_lineage_key(
                public_version
            )
            if (
                previous_legacy_core is not None
                and previous_legacy_date is not None
                and previous_legacy_revision is not None
            ):
                if core_version < previous_legacy_core or legacy_date < previous_legacy_date:
                    raise PublicSnapshotError(
                        f"public history legacy versions are not monotonic: {public_version}"
                    )
                if core_version == previous_legacy_core and (
                    legacy_date,
                    local_revision,
                ) <= (
                    previous_legacy_date,
                    previous_legacy_revision,
                ):
                    raise PublicSnapshotError(
                        "public history legacy suffixes must increase within one upstream version: "
                        f"{public_version}"
                    )
            previous_legacy_core = core_version
            previous_legacy_date = legacy_date
            previous_legacy_revision = local_revision
            expected_message = (
                f"{RENAMED_LEGACY_PUBLIC_ROOT_MESSAGE}\n"
                if commit == RENAMED_LEGACY_PUBLIC_ROOT
                else f"release: {public_version}\n"
            )
        else:
            independent_namespace_started = True
            project_version = _project_version_key(public_version)
            if (
                previous_project_version is None
                and public_version != FIRST_PUBLISHABLE_INDEPENDENT_PROJECT_VERSION
            ):
                raise PublicSnapshotError(
                    "the first independent GKH public version must be "
                    f"{FIRST_PUBLISHABLE_INDEPENDENT_PROJECT_VERSION}"
                )
            if (
                previous_project_version is not None
                and project_version <= previous_project_version
            ):
                raise PublicSnapshotError(
                    f"public history independent GKH versions are not monotonic: {public_version}"
                )
            previous_project_version = project_version
            if not transition and metadata[2] != metadata[3]:
                raise PublicSnapshotError(f"public history commit date is inconsistent: {commit}")
            expected_date = _release_commit_date(metadata[3][:10] if transition else metadata[2].removesuffix("T00:00:00Z"))
            expected_message = f"{metadata[1]}\n"
        if not (approved_pr_commit or known_timestamp) and metadata[2:] != [expected_date, expected_date]:
            raise PublicSnapshotError(f"public history commit date is inconsistent: {commit}")
        _check_parent_dates(commit, parents_by_commit[commit], expected_date, verified_days)
        seen_versions.add(public_version)
        raw_commit = _run_bytes(("git", "cat-file", "commit", commit), cwd=parent_root, env=env)
        try:
            raw_headers, raw_message = raw_commit.split(b"\n\n", 1)
            header_keys = tuple(line.split(b" ", 1)[0] for line in raw_headers.splitlines())
            decoded_message = raw_message.decode("utf-8")
        except (UnicodeDecodeError, ValueError) as error:
            raise PublicSnapshotError(f"public history commit object is invalid: {commit}") from error
        expected_header_keys = (
            b"tree",
            *(b"parent" for _parent in parents_by_commit[commit]),
            b"author",
            b"committer",
        )
        if not approved_pr_commit and header_keys != expected_header_keys:
            raise PublicSnapshotError(
                f"public history commit contains unsupported headers or a signature: {commit}"
            )
        if source_update or transition:
            message = decoded_message.removesuffix("\n")
            if source_update and commit not in PUBLIC_MERGES:
                _validate_source_commit_message(message)
            message_path = history_root / "commit-message.txt"
            message_path.write_text(message, encoding="utf-8")
            _verify_message_identifiers(commit, raw_commit)
            try:
                validate_tree(
                    history_root,
                    project_path_predicate=lambda _relative: True,
                    allowed_emails=PUBLIC_IDENTITY_EMAILS,
                )
            except PrivacyGateError as error:
                raise PublicSnapshotError(str(error)) from error
            message_path.unlink()
        elif decoded_message != expected_message:
            raise PublicSnapshotError(f"public history commit message must be one line: {commit}")

        tree = history_root / f"{index:04d}-{commit}"
        listed_files: dict[str, str] = {}
        listed_references: set[tuple[str, str]] = set()
        _materialize_git_tree(
            parent_root, commit, tree, env=env,
            verified_files=history_cache._files, listed_files=listed_files,
            verified_references=history_cache._reference_trees, listed_references=listed_references,
        )
        privacy = _validate_snapshot(
            tree, history_commit=commit, reviewed_source_history=commit in reviewed, hif_history=hif_history,
        )
        interface_path = tree / "assets" / "interface.json"
        try:
            interface = json.loads(interface_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise PublicSnapshotError(
                f"public history interface metadata is invalid: {commit}"
            ) from error
        if interface.get("version") != public_version:
            raise PublicSnapshotError(
                f"public history version does not match its commit message: {commit}"
            )
        announcement_relative = _published_announcement_path(set(listed_files))
        changelog = (tree / announcement_relative).read_bytes() if announcement_relative else None
        if source_update:
            if changelog != previous_changelog:
                raise PublicSnapshotError("source update must preserve the published changelog")
            project = tomllib.loads((tree / "pyproject.toml").read_text(encoding="utf-8"))
            project_version = public_version.removeprefix("v")
            if commit in published.EARLY_PROJECT_SOURCES:
                if listed_files["pyproject.toml"] != published.EARLY_PROJECT_BLOB:
                    raise PublicSnapshotError("historical project metadata differs from the published object")
                project_version = "0.8.2"
            if project.get("project", {}).get("version") != project_version:
                raise PublicSnapshotError("source update must preserve the published project version")
            if _run(
                ("git", "rev-parse", f"{commit}^{{tree}}"), cwd=parent_root, env=env
            ) == _run(
                ("git", "rev-parse", f"{parents_by_commit[commit][0]}^{{tree}}"), cwd=parent_root, env=env
            ):
                raise PublicSnapshotError("source update must contain a real file change")
        if interface.get("github") != repository:
            raise PublicSnapshotError(
                f"public history repository does not match the target repository: {commit}"
            )
        # Only successful path-sensitive checks enter the batch cache. A new
        # path or changed blob is materialized and scanned before it is reused.
        history_cache._files.update(listed_files.items())
        history_cache._reference_trees.update(listed_references)
        history_cache.files_scanned += privacy["files_scanned"]
        history_cache.bytes_scanned += privacy["bytes_scanned"]
        history_cache.file_checks_reused += len(listed_files) - privacy["files_scanned"]
        shutil.rmtree(tree)
        verified_days[commit] = expected_date
        previous_public_version = public_version
        previous_changelog = changelog
    history_root.rmdir()
    return tuple(commits)


def build_public_snapshot(
    *,
    source_root: Path,
    source_revision: str,
    output: Path,
    version: str,
    release_date: str,
    repository: str,
    initial_public_root: bool = False,
    public_parent_root: Path | None = None,
    public_parent_revision: str | None = None,
    source_update: bool = False,
    commit_message: str | None = None,
    upstream_sync: bool = False,
    history_cache: PublicHistoryValidationCache | None = None,
) -> dict[str, object]:
    history_cache = history_cache if history_cache is not None else PublicHistoryValidationCache()
    history_counts_before = (
        history_cache.files_scanned, history_cache.bytes_scanned, history_cache.file_checks_reused,
    )
    source_root = source_root.resolve()
    output = output.resolve()
    if not re.fullmatch(r"[0-9a-f]{40}", source_revision):
        raise PublicSnapshotError("source revision must be a full lowercase Git SHA")
    _project_version_key(version)
    if version in RESERVED_UNPUBLISHABLE_PROJECT_VERSIONS:
        raise PublicSnapshotError(
            f"public release version {version} is permanently reserved after a failed "
            "pre-publication install and must not be rebuilt or published; use at least "
            f"{FIRST_PUBLISHABLE_INDEPENDENT_PROJECT_VERSION}"
        )
    commit_date = _release_commit_date(release_date)
    if upstream_sync:
        if not source_update or commit_message is None:
            raise PublicSnapshotError("upstream-sync requires a source update and explicit message")
        if re.search(r"(?im)^Upstream-Sync:", commit_message):
            raise PublicSnapshotError("upstream-sync marker is generated; do not supply it manually")
        commit_message = commit_message.rstrip() + "\n\nUpstream-Sync: true"
    if source_update:
        if initial_public_root or public_parent_root is None:
            raise PublicSnapshotError("source update requires a verified public parent")
        if commit_message is None:
            raise PublicSnapshotError("source update requires an explicit commit message")
        _validate_source_commit_message(commit_message)
    elif commit_message is not None:
        raise PublicSnapshotError("custom commit messages require source-update mode")
    if REPOSITORY_PATTERN.fullmatch(repository) is None:
        raise PublicSnapshotError("public repository must be a GitHub repository URL without a trailing slash")
    has_parent_root = public_parent_root is not None
    has_parent_revision = public_parent_revision is not None
    if has_parent_root != has_parent_revision:
        raise PublicSnapshotError("public parent root and revision must be provided together")
    if initial_public_root == has_parent_root:
        raise PublicSnapshotError(
            "choose exactly one history mode: initial public root or verified public parent"
        )
    if public_parent_revision is not None and re.fullmatch(
        r"[0-9a-f]{40}", public_parent_revision
    ) is None:
        raise PublicSnapshotError("public parent revision must be a full lowercase Git SHA")
    if public_parent_root is not None:
        public_parent_root = public_parent_root.resolve()
    if output.exists():
        raise PublicSnapshotError(f"public snapshot output already exists: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gkh-public-source-", dir=output.parent) as temporary_text:
        temporary = Path(temporary_text)
        exported = temporary / "source"
        empty_template = temporary / "empty-git-template"
        empty_hooks = temporary / "empty-git-hooks"
        empty_attributes = temporary / "empty-git-attributes"
        empty_config = temporary / "empty-git-config"
        empty_template.mkdir()
        empty_hooks.mkdir()
        empty_attributes.write_text("", encoding="utf-8")
        empty_config.write_text("", encoding="utf-8")
        release_git_environment = _release_git_environment(
            empty_config,
            commit_date=commit_date,
        )
        parent_history: tuple[str, ...] = ()
        if public_parent_root is not None and public_parent_revision is not None:
            parent_history = _validate_public_history(
                parent_root=public_parent_root,
                parent_revision=public_parent_revision,
                source_root=source_root,
                repository=repository,
                temporary=temporary,
                env=release_git_environment,
                history_cache=history_cache,
            )
            if source_update:
                parent_interface = json.loads(_run_bytes(
                    ("git", "show", f"{public_parent_revision}:assets/interface.json"),
                    cwd=public_parent_root,
                    env=release_git_environment,
                ))
                if parent_interface.get("version") != version:
                    raise PublicSnapshotError("source update must keep the parent public version")
        if _run(
            ("git", "cat-file", "-t", source_revision),
            cwd=source_root,
            env=release_git_environment,
        ) != "commit":
            raise PublicSnapshotError("source revision is not a commit")
        _materialize_git_tree(
            source_root,
            source_revision,
            exported,
            env=release_git_environment,
        )
        output.mkdir()
        try:
            for relative in DIRECTORY_ALLOWLIST:
                _copy_tree(exported, output, relative)
            if (exported / "agent/idol_road_search").is_dir():
                for relative in FORMATION_SOURCE + FORMATION_TESTS:
                    _copy_file(exported, output, relative)
            for relative in (HIF_ITEM_REFERENCE_DIRECTORY, HIF_DRINK_ICON_DIRECTORY):
                if (exported / relative).exists():
                    _copy_tree(exported, output, relative)
            for relative in FILE_ALLOWLIST:
                _copy_file(exported, output, relative)
            for name in DATA_ALLOWLIST:
                _copy_file(exported, output, f"assets/data/{name}")
            for relative in PUBLIC_TEST_ALLOWLIST:
                _copy_file(exported, output, relative)
            parent_paths: set[str] = set()
            if public_parent_root is not None and public_parent_revision is not None:
                parent_paths = set(_run_bytes(
                    ("git", "ls-tree", "-r", "--name-only", "-z", public_parent_revision),
                    cwd=public_parent_root,
                    env=release_git_environment,
                ).decode("utf-8").split("\0"))
            _retain_public_inputs(exported, output, parent_paths)

            public_readme = output / "tools" / "deployment" / "public" / "README.md"
            readme_text = public_readme.read_text(encoding="utf-8")
            (output / "README.md").write_text(
                readme_text.replace("@VERSION@", version).replace("@REPOSITORY@", repository),
                encoding="utf-8",
            )
            public_gitignore = output / "tools" / "deployment" / "public" / "gitignore"
            shutil.copy2(public_gitignore, output / ".gitignore")
            public_provenance = output / "tools" / "deployment" / "public" / "ASSET_PROVENANCE.md"
            shutil.copy2(public_provenance, output / "ASSET_PROVENANCE.md")
            announcement_path = output / PUBLIC_ANNOUNCEMENT_PATH
            announcement_path.parent.mkdir(parents=True, exist_ok=True)
            if source_update:
                assert public_parent_root is not None
                parent_announcement = _published_announcement_path(parent_paths)
                if parent_announcement is None:
                    raise PublicSnapshotError("public parent has no published announcement")
                # Earlier public roots contain additional source notices. Do not
                # replace them with an unchanged, shorter template on a code update.
                for name in ("ASSET_PROVENANCE.md", "README.md", ".gitignore"):
                    template = "tools/deployment/public/" + name.lstrip(".")
                    if name not in parent_paths or template not in parent_paths:
                        continue
                    old_template = _run_bytes(
                        ("git", "show", f"{public_parent_revision}:{template}"),
                        cwd=public_parent_root, env=release_git_environment,
                    )
                    if old_template == (output / template).read_bytes():
                        (output / name).write_bytes(_run_bytes(
                            ("git", "show", f"{public_parent_revision}:{name}"),
                            cwd=public_parent_root, env=release_git_environment,
                        ))
                announcement_path.write_bytes(_run_bytes(
                    ("git", "show", f"{public_parent_revision}:{parent_announcement}"),
                    cwd=public_parent_root,
                    env=release_git_environment,
                ))
            else:
                startup_announcement_path = output / "tools" / "deployment" / "public" / "STARTUP_ANNOUNCEMENT.md"
                startup_announcement_template = startup_announcement_path.read_text(encoding="utf-8")
                announcement_path.write_text(
                    _render_startup_announcement(
                        startup_announcement_template,
                        version=version,
                        repository=repository,
                    ),
                    encoding="utf-8",
                )
            (output / LEGACY_CHANGELOG_PATH).unlink(missing_ok=True)
            interface_path = output / "assets" / "interface.json"
            interface = json.loads(interface_path.read_text(encoding="utf-8"))
            upstream_version = interface.get("version")
            if not isinstance(upstream_version, str) or PROJECT_VERSION_PATTERN.fullmatch(
                upstream_version
            ) is None:
                raise PublicSnapshotError(
                    "source interface must record a separate upstream Maa vMAJOR.MINOR.PATCH tag"
                )
            forbidden_interface_fields = sorted(
                field for field in CURRENT_INTERFACE_FORBIDDEN_FIELDS if field in interface
            )
            if forbidden_interface_fields:
                raise PublicSnapshotError(
                    "current GKH interface must not declare upstream MirrorChyan fields: "
                    + ", ".join(forbidden_interface_fields)
                )
            interface["version"] = version
            interface["github"] = repository
            rendered_interface = json.dumps(interface, ensure_ascii=False, indent=2) + "\n"
            if not source_update or interface_path.read_text(encoding="utf-8") != rendered_interface:
                interface_path.write_text(rendered_interface, encoding="utf-8")
            _rewrite_pyproject(output / "pyproject.toml", version=version, repository=repository)

            _validate_snapshot(output)
            _run(
                ("git", "init", "-q", "-b", "main", f"--template={empty_template}"),
                cwd=output,
                env=release_git_environment,
            )
            top_level = tuple(sorted(path.name for path in output.iterdir() if path.name != ".git"))
            git_isolation = (
                "-c",
                "core.autocrlf=false",
                "-c",
                f"core.attributesFile={empty_attributes}",
                "-c",
                f"core.hooksPath={empty_hooks}",
            )
            if public_parent_root is not None and public_parent_revision is not None:
                _run(
                    (
                        "git",
                        *git_isolation,
                        "-c",
                        "protocol.file.allow=always",
                        "-c",
                        "fetch.fsckObjects=true",
                        "fetch",
                        "--no-tags",
                        "--no-recurse-submodules",
                        "--no-write-fetch-head",
                        str(public_parent_root),
                        public_parent_revision,
                    ),
                    cwd=output,
                    env=release_git_environment,
                )
                _run(
                    ("git", "cat-file", "-e", f"{public_parent_revision}^{{commit}}"),
                    cwd=output,
                    env=release_git_environment,
                )
                _run(
                    (
                        "git",
                        "update-ref",
                        "refs/heads/main",
                        public_parent_revision,
                        "0" * 40,
                    ),
                    cwd=output,
                    env=release_git_environment,
                )
                _run(
                    ("git", "symbolic-ref", "HEAD", "refs/heads/main"),
                    cwd=output,
                    env=release_git_environment,
                )

            _run(("git", *git_isolation, "read-tree", "--empty"), cwd=output, env=release_git_environment)
            _run(
                ("git", *git_isolation, "add", "--", *top_level),
                cwd=output,
                env=release_git_environment,
            )
            tree_revision = _run(
                ("git", *git_isolation, "write-tree"),
                cwd=output,
                env=release_git_environment,
            )
            commit_arguments = ["git", *git_isolation, "commit-tree", tree_revision]
            if public_parent_revision is not None:
                commit_arguments.extend(("-p", public_parent_revision))
            commit_arguments.extend(("-m", commit_message or _release_commit_message(version)))
            revision = _run(
                tuple(commit_arguments),
                cwd=output,
                env=release_git_environment,
            )
            _run(
                (
                    "git",
                    "update-ref",
                    "refs/heads/main",
                    revision,
                    public_parent_revision or "0" * 40,
                ),
                cwd=output,
                env=release_git_environment,
            )
            _run(
                ("git", "symbolic-ref", "HEAD", "refs/heads/main"),
                cwd=output,
                env=release_git_environment,
            )

            actual_parent = _run(
                ("git", "show", "-s", "--format=%P", revision),
                cwd=output,
                env=release_git_environment,
            )
            expected_parent = public_parent_revision or ""
            if actual_parent != expected_parent:
                raise PublicSnapshotError(
                    f"public snapshot parent is not the verified public main: {actual_parent}"
                )
            if public_parent_revision is not None:
                if _run(
                    ("git", "rev-list", "--count", f"{public_parent_revision}..{revision}"),
                    cwd=output,
                    env=release_git_environment,
                ) != "1":
                    raise PublicSnapshotError("public snapshot must add exactly one public commit")
                _run(
                    ("git", "merge-base", "--is-ancestor", public_parent_revision, revision),
                    cwd=output,
                    env=release_git_environment,
                )
            expected_commit_count = len(parent_history) + 1
            if _run(
                ("git", "rev-list", "--all", "--count"),
                cwd=output,
                env=release_git_environment,
            ) != str(expected_commit_count):
                raise PublicSnapshotError("public snapshot history contains unexpected commits")
            if _run(("git", "remote"), cwd=output, env=release_git_environment):
                raise PublicSnapshotError("public snapshot must not inherit a Git remote")
            refs = _run(
                ("git", "for-each-ref", "--format=%(refname)"),
                cwd=output,
                env=release_git_environment,
            )
            if refs != "refs/heads/main":
                raise PublicSnapshotError(f"public snapshot contains unexpected Git refs: {refs}")
            if _run(("git", "status", "--short"), cwd=output, env=release_git_environment):
                raise PublicSnapshotError("public snapshot working tree changed during commit")
            source_object = subprocess.run(
                ("git", "cat-file", "-e", f"{source_revision}^{{commit}}"),
                cwd=output,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                check=False,
                env=release_git_environment,
            )
            if source_object.returncode == 0:
                raise PublicSnapshotError("development source commit leaked into public history")
            _run(
                ("git", "fsck", "--full", "--strict", "--no-reflogs"),
                cwd=output,
                env=release_git_environment,
            )
            unreachable = _run(
                ("git", "fsck", "--unreachable", "--full", "--strict", "--no-reflogs"),
                cwd=output,
                env=release_git_environment,
            )
            if unreachable:
                raise PublicSnapshotError(f"public snapshot contains unreachable Git objects: {unreachable}")
            verified_history = _validate_public_history(
                parent_root=output,
                parent_revision=revision,
                source_root=source_root,
                repository=repository,
                temporary=temporary,
                env=release_git_environment,
                history_cache=history_cache,
            )
            if len(verified_history) != expected_commit_count:
                raise PublicSnapshotError("verified public history count is inconsistent")

            committed_tree = temporary / "public-head"
            _materialize_git_tree(
                output,
                "HEAD",
                committed_tree,
                env=release_git_environment,
            )
            privacy = _validate_snapshot(committed_tree)
            if _file_inventory(output) != _file_inventory(committed_tree):
                raise PublicSnapshotError("public snapshot Git tree differs from the privacy-checked working tree")
            lineage_mode = "initial_public_root" if initial_public_root else "linear_public_history"
            if PUBLIC_MERGES.intersection(verified_history):
                lineage_mode = "verified_public_pr_history"
            return {
                "output": str(output),
                "revision": revision,
                "version": version,
                "release_date": release_date,
                "change_kind": "source_update" if source_update else "release",
                "commit_message": commit_message or _release_commit_message(version),
                "upstream_version": upstream_version,
                "repository": repository,
                "lineage_mode": lineage_mode,
                "parent_revision": public_parent_revision,
                "history_commit_count": len(verified_history),
                "files_scanned": privacy["files_scanned"],
                "bytes_scanned": privacy["bytes_scanned"],
                "history_validation": {
                    "files_scanned": history_cache.files_scanned - history_counts_before[0],
                    "bytes_scanned": history_cache.bytes_scanned - history_counts_before[1],
                    "file_checks_reused": history_cache.file_checks_reused - history_counts_before[2],
                },
            }
        except Exception:
            _remove_tree(output)
            raise


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--release-date", "--commit-date", dest="release_date", required=True)
    parser.add_argument("--source-update", action="store_true")
    parser.add_argument("--upstream-sync", action="store_true",
                        help="Classify this source update as upstream synchronization in release notes")
    parser.add_argument("--message-file", type=Path, help="UTF-8 source commit title and optional body")
    parser.add_argument("--repository", required=True)
    history_mode = parser.add_mutually_exclusive_group(required=True)
    history_mode.add_argument("--initial-public-root", action="store_true")
    history_mode.add_argument("--public-parent-root", type=Path)
    parser.add_argument("--public-parent-revision")
    args = parser.parse_args()
    result = build_public_snapshot(
        source_root=args.source_root,
        source_revision=args.source_revision,
        output=args.output,
        version=args.version,
        release_date=args.release_date,
        repository=args.repository,
        source_update=args.source_update,
        upstream_sync=args.upstream_sync,
        commit_message=(
            args.message_file.read_text(encoding="utf-8").rstrip("\n")
            if args.message_file is not None else None
        ),
        initial_public_root=args.initial_public_root,
        public_parent_root=args.public_parent_root,
        public_parent_revision=args.public_parent_revision,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
