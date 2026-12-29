"""Validate and atomically promote static recognition reference galleries.

Builders intentionally emit only ``PENDING_VALIDATION`` candidates.  This
tool replays the component's load and offline reference checks, writes a
public-safe aggregate report, and is the only path that emits the release
eligible handoff used by the release packer.
"""

from __future__ import annotations

import io
import os
import re
import sys
import copy
import json
import shutil
import hashlib
import secrets
import argparse
from typing import Any
from pathlib import Path
from collections.abc import Mapping

import cv2
import numpy as np
from PIL import Image

try:
    from tools import p_item_derived_source as derived_source
    from agent.arena_winrate.catalog import ArenaEntityCatalog
    from tools.published_ui_reference import (
        PublishedUiReferenceError,
        validate_ui_source_origin,
        replay_published_ui_reference,
        validate_published_ui_references,
        validate_published_ui_reference_png,
    )
    from agent.arena_winrate.card_cost import (
        GenericCostReferenceError,
        GenericCostReferenceGallery,
        stable_generic_cost_value,
    )
    from agent.p_item_recognition.reference import (
        PItemReferenceError,
        PItemRenderedReferenceGallery,
    )
except ModuleNotFoundError:  # Direct script execution from tools/deployment.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools import p_item_derived_source as derived_source
    from agent.arena_winrate.catalog import ArenaEntityCatalog  # type: ignore[no-redef]
    from tools.published_ui_reference import (  # type: ignore[no-redef]
        PublishedUiReferenceError,
        validate_ui_source_origin,
        replay_published_ui_reference,
        validate_published_ui_references,
        validate_published_ui_reference_png,
    )
    from agent.arena_winrate.card_cost import (  # type: ignore[no-redef]
        GenericCostReferenceError,
        GenericCostReferenceGallery,
        stable_generic_cost_value,
    )
    from agent.p_item_recognition.reference import (  # type: ignore[no-redef]
        PItemReferenceError,
        PItemRenderedReferenceGallery,
    )

SCHEMA_VERSION = 1
PROMOTION_TOOL_CONTRACT = "task095-static-reference-production-promotion-v1"
REPORT_NAME = "production_handoff_evaluation.json"
PENDING_STATUS = "PENDING_VALIDATION"
PROMOTED_STATUS = "READY_WITH_REAL_SAMPLES_PENDING"
TEMPORARY_PLACEHOLDER_STATUS = "USER_AUTHORIZED_TEMPORARY_PLACEHOLDERS_REAL_SAMPLES_PENDING"
TEMPORARY_PLACEHOLDER_RULE = "temporary-placeholder-reference-v1"
TEMPORARY_PLACEHOLDER_IDS = tuple(range(887, 909))
TEMPORARY_PLACEHOLDER_IMAGE_SHA256 = "5F3F4AA46A01B9E23728B657467C3D03524AFE0E899654F713E7FB1B496A644C"
# These three source-bound schema-1 deliveries were independently checked
# against the released 886-ID arrays. Only 880's UI-derived features changed;
# the encoders and old row order remained intact, and 887/888 were appended.
# Pin the actual promoted evidence, rather than accepting arbitrary READY
# metadata when a formerly inactive ID becomes an active recognition source.
APPROVED_REAL_CARD_BASE_MANIFESTS = {
    "128-dimensional card-art embedding retrieval": "C0667DA5433AE500A90E62157BB34C84839A4BC5D6D625825846D907808269FC",
    "arena_custom_card_embedding": "D47DC89AA28D0D9121E9B021436D9564B644767BC7A382D1698C31CBF7CFB506",
    "task410_arena_card_reference": "EF408E5F70E941DE649B09481D8481436B48055EAB0D7E8ABF94DF10AD72EA39",
}
# A later same-ID public UI refresh reused every embedding and changed only
# 887/888 markers and badge pixels. Keep the original receipts valid and bind
# this refresh to its independently checked promoted sources as well.
APPROVED_REAL_CARD_UI_REFRESH_MANIFESTS = {
    "128-dimensional card-art embedding retrieval": "578B42E306C91F7C15BFD5680920FFE463A3B1F591951838B79E84615FDD1A9F",
    "arena_custom_card_embedding": "44309A69FB7323123F4D4B66BF970886C63EBB4C4220148314727FB7EE926E18",
    "task410_arena_card_reference": "243953208A093263D7DD8BB9279D2CFDA84EEBC2EF3141BE18B1B0125FC72629",
}
APPROVED_REAL_CARD_CLASSIFICATION_ROWS_SHA256 = "5BDE68DF1AFE2F3589C8849ACEAD948EFC1899F554F25A58E3F87AF23B641D35"
# The released-910 parent and its inactive 911-922 extension are a separate,
# source-bound delivery. Do not turn catalog growth into approval of a new base.
APPROVED_RELEASED_910_BASE_MANIFESTS = {
    "128-dimensional card-art embedding retrieval": "F34BF0E3B9DBB22B815F4F6B1AA5624DF996FBC7CF20D487F065F1CE866F84F2",
    "arena_custom_card_embedding": "1DE6AD5FE3B3A287FA6C44870D74F10C08A2A40D1852DD7A2721FE17E4362BFA",
    "task410_arena_card_reference": "45D468ED6B6F52FB18E147A01252F0A70171C7D50B7F392C783B0FB75EB7AF74",
}
APPROVED_RELEASED_910_CLASSIFICATION_SHA256 = "D9D445D325FE09CE2A0364E8CD2A7AD58279A38BA3A3717DBACCA46255F6E921"
APPROVED_RELEASED_910_PLACEHOLDER_CATALOG = {
    "repository": "https://github.com/gakumas-tools/gakumas-tools",
    "revision": "f112a77a439600bbec93badf1bcfd0539ea0e1e4",
    "sha256": "6604D372DDA5730E4379120261D84D0B73828E2D0159988C8B7796EA070EA509",
}
# CSV-derived catalogs can differ in JSON formatting only. This full-object
# digest was independently frozen from the raw F112 catalog pinned above.
# It preserves array order, all fields and JSON scalar types.
APPROVED_RELEASED_910_CATALOG_CONTENT_SHA256 = "4E385BC9C639FB838B9DE761B35786BFE49F8BA29470D13631256A37FAFA8BF5"
# The official 63eccb8318d2a99aeb78a8102829e34ff3eb7247 correction changes
# only ID 869 actions: concentration+=6 -> concentration+=5. The complete
# 922-row digest still binds every other field, scalar type and row order;
# the frozen F112 source declaration and all gallery lineage gates remain.
APPROVED_RELEASED_910_CORRECTED_CATALOG_CONTENT_SHA256 = "2C28356B28B92BECB1CCB5CFB2626CA8877AF5503196F5EAD662036CB130C4A9"
# The 914 source-bound delivery stores its enabled schema-1 evidence as an
# inherited manifest and an exact NPZ prefix, not the legacy preserved_base tree.
APPROVED_RELEASED_914_BASE_MANIFESTS = {
    "128-dimensional card-art embedding retrieval": "466B0ECA642F3A2D45E6B63AFF3FDD1E6F017807FE54C3B5262323E37C22BF12",
    "arena_custom_card_embedding": "C38AE83E4F4972E7AB8AEDCAB8AAFC4EB36A344B5C038E671278A4A45FA4F390",
    "task410_arena_card_reference": "8B410C356B65D8D43D000539DE9EB41A913C2096835FCCCD34B29758E81E2E70",
}
APPROVED_RELEASED_914_CLASSIFICATION_SHA256 = "105AE8BE63C599E7C4A1294D61974ABE8080ED927FDDDE35F32D5EF780C94D91"
APPROVED_RELEASED_914_PLACEHOLDER_CATALOG = {
    "repository": "https://github.com/gakumas-tools/gakumas-tools",
    "revision": "880be403add7894d49543cca7ba15e512c323285",
    "sha256": "486C42C85F8FC564A6D0E27234B28D4FA85AA93FCABDD6E3CF83CB04166EA92A",
}
# Only this exact B20 parent and the frozen formal 932-row catalog authorize
# the inactive 929-932 extension. The badge parent is an all-enabled schema-2
# wrapper with a separately preserved schema-1 evaluation.
APPROVED_RELEASED_928_BASE_MANIFESTS = {
    "128-dimensional card-art embedding retrieval": "C25ED0CEE8ECC74C0BE9898818F0F44F8B2441BA259211D14382E1FCE8CEAA1F",
    "arena_custom_card_embedding": "42ADC841D463F1DDC94EAC0B1DAA033B54FA8C55CCD1FE953CF75DB8689CC924",
    "task410_arena_card_reference": "FDC289AF2B85BA09D749F4790CC402E789B6C923E1A8C88417AB5FEBA36E5E30",
}
APPROVED_RELEASED_928_CLASSIFICATION_SHA256 = "89C0586FDDC84C4949B8899ABA2950CDF4D2BA64AFCF58D3D45F3A7D431D43B9"
APPROVED_RELEASED_928_PLACEHOLDER_CATALOG = {
    "repository": "https://github.com/gakumas-tools/gakumas-tools",
    "revision": "a2b2b00c76cd404994c6091e6f4b646986ab5d0a",
    "sha256": "74AADC19A7D31243C301098A2CDE96846855AA7BD1F726627B9DCFC246957590",
}
# Sorted compact JSON binds the packed catalog independently of its formatting.
APPROVED_RELEASED_928_CATALOG_CONTENT_SHA256 = "B84A60497647E4AADB5218D00BF6D99D6C1470A3110AD0148528999AD39D7ACF"


P_ITEM_PRODUCTION_SOURCE_EVIDENCE_TOOL_CONTRACT = (
    "task095-p-item-production-source-evidence-v1"
)
P_ITEM_PRODUCTION_SOURCE_EVIDENCE_V2_TOOL_CONTRACT = (
    "p-item-production-source-evidence-v2"
)
P_ITEM_PRODUCTION_SOURCE_EVIDENCE_V3_TOOL_CONTRACT = (
    "p-item-production-source-evidence-v3"
)
P_ITEM_PRODUCTION_SOURCE_EVIDENCE_SHA256 = (
    "8398CF4041FEED83AEC4EA356351E5F69E8E33101852738070B7CDFB17A20463"
)
P_ITEM_PRODUCTION_SOURCE_EVIDENCE_SHA256_ALLOWLIST = frozenset(
    {
        "025AB4E6DF4595441AB6CCF2E4E5C3AE9910B4D5F712B11AAD1B6CAD212480E4",
        P_ITEM_PRODUCTION_SOURCE_EVIDENCE_SHA256,
        "6B07FC7955420D3B9CAF710CCA46F3DFDB1074F5B49EAA9EAD3CCF64CEE2B887",
        "C05E36FE97458517F22B5CB56CBDE7976A8183D0686F1D81808484ADECECD5AD",
        "BBBA253C9B7C40A7C3A4C1740788AAAF4AA6758465D36BCD15156F65D1B92650",
        "8BDBD63DEE07115167B96B2675ACE357B2FF50D850F168B2D745A50601DC5EDC",
        "A79D20EDA9C57B1527E5200B285BD80B4BF84C7CC72E618B32CDDEE3F466C562",
        "5252BF4596C18038F77FEBDE20E1E42416CD150F88D11189DA566DD03A35638D",
        "1A306AF34A0A3BD5B618419E2C4781063B1C38DC46B52A3B27AD566D88F9A3F2",
        "36D368D6460FB8D75A0209998BF967C3E1B7C4BC49304BE0FB298FF9CC36DDDE",
        "F427D490AE4BDD67D014A0D920998B1626BA477186C6FBF1A5BACE701A523CCF",
        "53A51DB39148A94EEBE48BA88871038B4B9C4872E200CF7104ABD4EEE24AE41C",
        "2CD503C67BAE38B9ADE4014555C4544A3EF9A69D092AB9441459FF42AD6CF870",
        "A274A04C43F185E3FE67BB765157BC7734D61B6CD713C0160C15422D524BF9FB",
        "BD82FD05904AB242C0F631CCDB2568DEEE8837B14B5E3DB341DF09D5720F5F9E",
        "F3BD3CC3685F3FBEE1F96739110661705B1F2F997FF2353F83D11A4EA1B4B6B5",
        "B520D7F3AC249FC13A61250ED992E589DA5518C0483CDDE7E22483A826FBC54F",
        "BC97B8DE74138AC0765B44A478A9CEAD70A4F009A308E0FFD381CD89DE789D48",
    }
)
P_ITEM_PRODUCTION_REVISION = "d476e78b1d3b9fb8eac61924e3869b647ca82ab2"
P_ITEM_PRODUCTION_DEPLOYMENT_ID = 6156565906
P_ITEM_GK_IMG_GITLINK_REVISION = "4acb592e4dc81acabad7df7ed08fe5b5fb572adc"
P_ITEM_PRODUCTION_REFERENCE_IDS = (475, 476)
SHA1_PATTERN = re.compile(r"[0-9A-Fa-f]{40}")
SHA256_PATTERN = re.compile(r"[0-9A-Fa-f]{64}")
COST_REPLAY_CONTRACT = {
    "card389_explicit_zero_cost.json": {
        "business_id": 389,
        "sha256": "FDBAAC87406B77F472797A54F3200328298FE79651169C3ADDDAA14C0B804EB6",
    },
    "card423_explicit_zero_cost.json": {
        "business_id": 423,
        "sha256": "500554C1DF67EC9A8F78F38958F2199F4E34F2D4199E2D031BD37487587BD1BD",
    },
    "user_crop_explicit_zero_cost.json": {
        "business_id": 423,
        "sha256": "B9D86A5271A15DD74B4AB7BF2BB664A4DC5AC60140398BBE3672D0C6B63FD7CF",
    },
}
COST_REPLAY_SET_SHA256 = "5740B066D36541962602D2D14DAB7C9618FCB565F7031635E673B0CBD1B416F7"
COST_RUNTIME_CONTRACT = {
    "maximum_cutout_error": 0.16,
    "maximum_digit_error": 0.18,
    "maximum_high_error": 0.2,
    "maximum_mask_error": 0.11,
    "maximum_medium_error": 0.15,
    "minimum_class_margin": 0.01,
    "minimum_cutout_margin": 0.04,
    "minimum_digit_margin": 0.05,
    "minimum_medium_margin": 0.04,
    "rule_version": "arena-generic-cost-v8-id-independent-zero-topology",
}
P_ITEM_RUNTIME_CONTRACT = {
    "ambiguous_action": "bounded_detail_or_fail_closed",
    "coarse_fine_profiles": [
        {
            "acceptance_rank_limit": 12,
            "candidate_limit": 24,
            "canonical_slot_size": [64, 64],
            "coarse_delta": -6,
            "minimum_capture_size": [720, 1280],
        }
    ],
    "complete_opposite_half_minimum": 0.05,
    "content_generation_max_mean_abs_error": 0.75,
    "embedding_role": "offline_diagnostic_only",
    "empty_foreground_maximum": 0.05,
    "identity_authority": "fixed_rendered_reference_coarse_fine_with_full_fallback",
    "identity_minimum_margin": 0.01,
    "identity_minimum_similarity": 0.65,
    "maximum_detail_fallbacks_per_member": 2,
    "nonempty_foreground_minimum": 0.15,
    "source_color_order": "BGR",
    "stable_frame_count": 3,
}

COMPONENT_CONTRACTS = {
    "arena_cost_reference": {
        "build_tool_contract": "task095-arena-card-cost-reference-v1",
        "gallery_key": "gallery",
        "gallery_name": "card_cost_reference.npz",
        "candidate_reason": ("fixed card-cost reference candidate requires container and offline behavior evaluation before promotion"),
        "promoted_reason": (
            "deterministic source rebuild, container, and offline behavior gates passed; independent live holdout remains PENDING"
        ),
    },
    "p_item_reference": {
        "build_tool_contract": "task095-p-item-rendered-reference-gallery-v1",
        "gallery_key": "reference_gallery",
        "gallery_name": "p_item_rendered_reference_gallery.npz",
        "candidate_reason": ("fixed rendered-reference candidate requires lineage, container, and ranking evaluation before promotion"),
        "promoted_reason": (
            "authoritative fixed-rendered source, deterministic lineage, container, "
            "and offline ranking gates passed; real JJC calibration remains PENDING"
        ),
    },
}


class StaticReferenceHandoffError(RuntimeError):
    """Raised when a static reference component cannot be promoted or released."""


def _p_item_source_key(schema_version: object, *, provenance: bool = False) -> str:
    if schema_version == (6 if provenance else 5):
        return "user_provided_ui_crops"
    if schema_version == (5 if provenance else 4):
        return derived_source.SOURCE_KEY
    if schema_version == (4 if provenance else 3):
        return "published_ui_crops"
    return "official_rendered_source"


def _promoted_reason(component: str, manifest: Mapping[str, Any]) -> str:
    provenance = manifest.get("source", {}).get("extension_provenance", {})
    if component == "p_item_reference" and provenance.get("schema_version") == 6:
        return "user-provided game UI crops, deterministic lineage, container, and offline ranking gates passed; real JJC calibration remains PENDING"
    if component == "p_item_reference" and provenance.get("schema_version") == 5:
        return derived_source.PROMOTED_REASON
    return _contract(component)["promoted_reason"]


def _validate_p_item_derived_source(source: object, *, expected_ids: tuple[int, ...], catalog_revision: str) -> None:
    try:
        derived_source.validate_derived_source(source, expected_ids=expected_ids, catalog_revision=catalog_revision)
    except derived_source.DerivedSourceError as error:
        raise StaticReferenceHandoffError(str(error)) from error


def _is_sha1(value: object) -> bool:
    return isinstance(value, str) and SHA1_PATTERN.fullmatch(value) is not None


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None


def _git_blob_sha1(payload: bytes) -> str:
    header = f"blob {len(payload)}\0".encode("ascii")
    return hashlib.sha1(header + payload).hexdigest()


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    """Return the byte contract used for candidate, report, and manifest hashes."""

    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _validate_p_item_production_source_evidence(
    evidence: Mapping[str, Any],
) -> None:
    schema_version = evidence.get("schema_version")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence schema is invalid"
        )
    if schema_version in {2, 3, 4, 5}:
        _validate_p_item_append_source_evidence(evidence)
        return
    if (
        set(evidence)
        != {
            "base_gallery",
            "catalog",
            "official_rendered_source",
            "schema_version",
            "source",
            "tool_contract",
        }
        or schema_version != 1
        or evidence.get("tool_contract")
        != P_ITEM_PRODUCTION_SOURCE_EVIDENCE_TOOL_CONTRACT
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence contract is invalid"
        )
    base = evidence.get("base_gallery")
    catalog = evidence.get("catalog")
    official = evidence.get("official_rendered_source")
    source = evidence.get("source")
    if not all(isinstance(value, Mapping) for value in (base, catalog, official, source)):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence is incomplete"
        )
    assert isinstance(base, Mapping)
    assert isinstance(catalog, Mapping)
    assert isinstance(official, Mapping)
    assert isinstance(source, Mapping)
    count = source.get("business_id_count")
    if (
        set(source)
        != {
            "business_id_count",
            "revision",
            "sanitized_icons_sha256",
            "source_icons_sha256",
        }
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < len(P_ITEM_PRODUCTION_REFERENCE_IDS)
        or not _is_sha256(source.get("sanitized_icons_sha256"))
        or not _is_sha256(source.get("source_icons_sha256"))
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence source contract is invalid"
        )
    if (
        set(base)
        != {
            "business_id_count",
            "inherited_business_id_count",
            "replaced_business_ids",
            "sha256",
        }
        or base.get("business_id_count") != count
        or base.get("inherited_business_id_count")
        != count - len(P_ITEM_PRODUCTION_REFERENCE_IDS)
        or base.get("replaced_business_ids")
        != list(P_ITEM_PRODUCTION_REFERENCE_IDS)
        or not _is_sha256(base.get("sha256"))
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence base gallery is invalid"
        )
    if (
        set(catalog)
        != {
            "excluded_current_rows",
            "included_business_ids",
            "p_items_git_blob_sha1",
            "p_items_sha256",
            "path",
            "repository",
            "revision",
            "stage_scope_contract",
        }
        or catalog.get("repository")
        != "https://github.com/surisuririsu/gakumas-tools"
        or catalog.get("path") != "packages/gakumas-data/json/p_items.json"
        or catalog.get("revision") != P_ITEM_PRODUCTION_REVISION
        or catalog.get("included_business_ids")
        != list(P_ITEM_PRODUCTION_REFERENCE_IDS)
        or not isinstance(catalog.get("excluded_current_rows"), list)
        or not isinstance(catalog.get("stage_scope_contract"), str)
        or not catalog["stage_scope_contract"]
        or not _is_sha1(catalog.get("p_items_git_blob_sha1"))
        or not _is_sha256(catalog.get("p_items_sha256"))
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence catalog contract is invalid"
        )
    expected_source_revision = (
        f"base-gallery-sha256@{base['sha256']}+"
        f"gakumas-tools@{P_ITEM_PRODUCTION_REVISION}"
    )
    deployment = official.get("production_deployment")
    references = official.get("references")
    if (
        source.get("revision") != expected_source_revision
        or set(official)
        != {
            "first_added_revision",
            "first_successful_production_revision",
            "gk_img_gitlink_path",
            "gk_img_gitlink_repository",
            "gk_img_gitlink_revision",
            "package_path",
            "production_deployment",
            "references",
            "repository",
        }
        or official.get("repository")
        != "https://github.com/surisuririsu/gakumas-tools"
        or official.get("package_path") != "packages/gakumas-images"
        or official.get("gk_img_gitlink_path") != "gk-img"
        or official.get("gk_img_gitlink_repository")
        != "https://github.com/surisuririsu/gk-img"
        or official.get("gk_img_gitlink_revision")
        != P_ITEM_GK_IMG_GITLINK_REVISION
        or not _is_sha1(official.get("first_added_revision"))
        or not _is_sha1(official.get("first_successful_production_revision"))
        or deployment
        != {
            "deployment_id": P_ITEM_PRODUCTION_DEPLOYMENT_ID,
            "revision": P_ITEM_PRODUCTION_REVISION,
            "status": "success",
        }
        or not isinstance(references, Mapping)
        or set(references) != set(map(str, P_ITEM_PRODUCTION_REFERENCE_IDS))
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence deployment contract is invalid"
        )
    assert isinstance(references, Mapping)
    for business_id in P_ITEM_PRODUCTION_REFERENCE_IDS:
        reference = references.get(str(business_id))
        if (
            not isinstance(reference, Mapping)
            or set(reference)
            != {
                "dimensions",
                "git_blob_sha1",
                "path",
                "png_sha256",
                "rgb_pixel_sha256",
                "size",
            }
            or reference.get("dimensions") != [130, 130]
            or reference.get("path")
            != f"packages/gakumas-images/images/pItems/icons/{business_id}.png"
            or not _is_sha1(reference.get("git_blob_sha1"))
            or not _is_sha256(reference.get("png_sha256"))
            or not _is_sha256(reference.get("rgb_pixel_sha256"))
            or isinstance(reference.get("size"), bool)
            or not isinstance(reference.get("size"), int)
            or int(reference["size"]) < 1
        ):
            raise StaticReferenceHandoffError(
                "P-item production/source evidence reference contract is invalid"
            )


def _ordered_business_ids(
    value: object,
    *,
    label: str,
    allow_empty: bool,
) -> tuple[int, ...]:
    if (
        not isinstance(value, list)
        or (not allow_empty and not value)
        or any(
            isinstance(business_id, bool)
            or not isinstance(business_id, int)
            or business_id < 1
            for business_id in value
        )
        or value != sorted(set(value))
    ):
        raise StaticReferenceHandoffError(f"P-item {label} is invalid")
    return tuple(value)


def validate_retained_p_item_pairs(
    retained, *, stage_ids, source_ids, added, replaced, rows_by_id=None,
) -> None:
    """Only a verified blank pair may remain absent across a partial promotion."""
    pending = _ordered_business_ids(retained, label="retained P-item gaps", allow_empty=False)
    stage, source = set(stage_ids), set(source_ids)
    if not added or replaced or set(pending) != stage - source or not set(added) <= stage & source:
        raise StaticReferenceHandoffError("retained P-item gaps disagree with the gallery and stage catalog")
    for group in (pending, added):
        if len(group) % 2 or any(b != a + 1 for a, b in zip(group[::2], group[1::2])):
            raise StaticReferenceHandoffError("retained P-item update must preserve complete pairs")
        if rows_by_id is None:
            continue
        for a, b in zip(group[::2], group[1::2], strict=True):
            normal, upgraded = rows_by_id[a], rows_by_id[b]
            name = normal.get("name")
            if (
                normal.get("sourceType") != "pIdol" or normal.get("mode") != "stage"
                or normal.get("upgraded") is not False or upgraded.get("upgraded") is not True
                or not isinstance(name, str) or not name or name.endswith(("+", "＋"))
                or upgraded.get("name") not in (name + "+", name + "＋")
                or not normal.get("pIdolId")
                or any(normal.get(k) != upgraded.get(k) for k in ("sourceType", "mode", "pIdolId", "plan", "rarity", "welfare"))
            ):
                raise StaticReferenceHandoffError("retained P-item update changed a normal/+ identity")


def _validate_p_item_append_source_evidence(
    evidence: Mapping[str, Any],
) -> None:
    published = evidence.get("schema_version") in {3, 5}
    derived = evidence.get("schema_version") == 4
    source_key = _p_item_source_key(evidence.get("schema_version"))
    tool_contract = (
        "p-item-production-source-evidence-v5-user-ui" if evidence.get("schema_version") == 5 else derived_source.EVIDENCE_TOOL_CONTRACT if derived else P_ITEM_PRODUCTION_SOURCE_EVIDENCE_V3_TOOL_CONTRACT
        if published else P_ITEM_PRODUCTION_SOURCE_EVIDENCE_V2_TOOL_CONTRACT
    )
    if (
        set(evidence)
        != {
            "base_gallery",
            "catalog",
            source_key,
            "schema_version",
            "source",
            "tool_contract",
        }
        or evidence.get("tool_contract")
        != tool_contract
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence contract is invalid"
        )
    base = evidence.get("base_gallery")
    catalog = evidence.get("catalog")
    official = evidence.get(source_key)
    source = evidence.get("source")
    if not all(
        isinstance(value, Mapping) for value in (base, catalog, official, source)
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence is incomplete"
        )
    assert isinstance(base, Mapping)
    assert isinstance(catalog, Mapping)
    assert isinstance(official, Mapping)
    assert isinstance(source, Mapping)

    if set(base) != {
        "added_business_ids",
        "base_business_id_count",
        "inherited_business_id_count",
        "replaced_business_ids",
        "sha256",
        "target_business_id_count",
    }:
        raise StaticReferenceHandoffError(
            "P-item production/source evidence base gallery is invalid"
        )
    added = _ordered_business_ids(
        base.get("added_business_ids"),
        label="added business-ID declaration",
        allow_empty=True,
    )
    replaced = _ordered_business_ids(
        base.get("replaced_business_ids"),
        label="replaced business-ID declaration",
        allow_empty=True,
    )
    if not added and not replaced:
        raise StaticReferenceHandoffError(
            "P-item production/source evidence declares no gallery change"
        )
    if set(added) & set(replaced):
        raise StaticReferenceHandoffError(
            "P-item added and replaced business-ID declarations overlap"
        )
    base_count = base.get("base_business_id_count")
    target_count = base.get("target_business_id_count")
    inherited_count = base.get("inherited_business_id_count")
    if (
        any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (base_count, target_count, inherited_count)
        )
        or target_count != base_count + len(added)
        or inherited_count != base_count - len(replaced)
        or inherited_count < 0
        or not _is_sha256(base.get("sha256"))
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence base gallery is invalid"
        )

    if set(source) != {
        "business_id_count",
        "business_ids",
        "revision",
        "sanitized_icons_sha256",
        "source_icons_sha256",
    }:
        raise StaticReferenceHandoffError(
            "P-item production/source evidence source contract is invalid"
        )
    source_ids = _ordered_business_ids(
        source.get("business_ids"),
        label="source gallery inventory",
        allow_empty=False,
    )
    if (
        source.get("business_id_count") != target_count
        or len(source_ids) != target_count
        or not set(added).issubset(source_ids)
        or not set(replaced).issubset(source_ids)
        or not _is_sha256(source.get("sanitized_icons_sha256"))
        or not _is_sha256(source.get("source_icons_sha256"))
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence source contract is invalid"
        )

    expected_catalog_keys = {
        "arena_stage_business_ids",
        "excluded_current_rows",
        "included_business_ids",
        "p_items_git_blob_sha1",
        "p_items_sha256",
        "path",
        "repository",
        "revision",
        "stage_scope_contract",
    }
    if evidence["schema_version"] == 3 and "retained_missing_business_ids" in catalog:
        expected_catalog_keys.add("retained_missing_business_ids")
    if set(catalog) != expected_catalog_keys:
        raise StaticReferenceHandoffError(
            "P-item production/source evidence catalog contract is invalid"
        )
    arena_stage_ids = _ordered_business_ids(
        catalog.get("arena_stage_business_ids"),
        label="arena-stage catalog inventory",
        allow_empty=False,
    )
    included = _ordered_business_ids(
        catalog.get("included_business_ids"),
        label="included catalog declaration",
        allow_empty=False,
    )
    changed = tuple(sorted((*added, *replaced)))
    if "retained_missing_business_ids" in catalog:
        validate_retained_p_item_pairs(
            catalog["retained_missing_business_ids"], stage_ids=arena_stage_ids, source_ids=source_ids,
            added=added, replaced=replaced,
        )
    elif not set(arena_stage_ids).issubset(source_ids):
        raise StaticReferenceHandoffError("P-item production/source evidence catalog contract is invalid")
    catalog_revision = catalog.get("revision")
    if (
        catalog.get("repository")
        != "https://github.com/surisuririsu/gakumas-tools"
        or catalog.get("path") != "packages/gakumas-data/json/p_items.json"
        or not _is_sha1(catalog_revision)
        or included != changed
        or not set(changed).issubset(arena_stage_ids)
        or not isinstance(catalog.get("excluded_current_rows"), list)
        or not isinstance(catalog.get("stage_scope_contract"), str)
        or not catalog["stage_scope_contract"]
        or not _is_sha1(catalog.get("p_items_git_blob_sha1"))
        or not _is_sha256(catalog.get("p_items_sha256"))
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence catalog contract is invalid"
        )

    expected_source_revision = (
        f"base-gallery-sha256@{base['sha256']}+"
        f"gakumas-tools@{catalog_revision}"
    )
    if derived:
        _validate_p_item_derived_source(official, expected_ids=changed, catalog_revision=catalog_revision)
        if added or source.get("revision") != expected_source_revision + derived_source.SOURCE_REVISION_SUFFIX:
            raise StaticReferenceHandoffError("P-item derived source revision or addition inventory is invalid")
        if not set(official["generated_business_ids"]).issubset(source_ids) or any(record["base_business_id"] not in source_ids for record in official["references"].values()):
            raise StaticReferenceHandoffError("P-item derived pairing is outside the source inventory")
        return
    if published:
        if official.get("source_type") not in ({"user_provided_ui_crops"} if evidence.get("schema_version") == 5 else {"third_party_published_ui_crops", "mixed_verified_ui_crops"}):
            raise StaticReferenceHandoffError("P-item UI evidence schema and source origin disagree")
        _validate_p_item_published_source(
            official, expected_ids=changed, catalog_revision=catalog_revision
        )
        if source.get("revision") != expected_source_revision + ("+user-provided-ui-crops-v1" if evidence.get("schema_version") == 5 else "+published-ui-crops-v1"):
            raise StaticReferenceHandoffError("P-item published UI source revision is invalid")
        return
    deployment = official.get("production_deployment")
    references = official.get("references")
    if (
        source.get("revision") != expected_source_revision
        or set(official)
        != {
            "first_added_revision",
            "first_successful_production_revision",
            "gk_img_gitlink_path",
            "gk_img_gitlink_repository",
            "gk_img_gitlink_revision",
            "package_path",
            "production_deployment",
            "references",
            "repository",
        }
        or official.get("repository")
        != "https://github.com/surisuririsu/gakumas-tools"
        or official.get("package_path") != "packages/gakumas-images"
        or official.get("gk_img_gitlink_path") != "gk-img"
        or official.get("gk_img_gitlink_repository")
        != "https://github.com/surisuririsu/gk-img"
        or not _is_sha1(official.get("gk_img_gitlink_revision"))
        or not _is_sha1(official.get("first_added_revision"))
        or not _is_sha1(official.get("first_successful_production_revision"))
        or not isinstance(deployment, Mapping)
        or set(deployment) != {"deployment_id", "revision", "status"}
        or isinstance(deployment.get("deployment_id"), bool)
        or not isinstance(deployment.get("deployment_id"), int)
        or int(deployment["deployment_id"]) < 1
        or deployment.get("revision") != catalog_revision
        or deployment.get("status") != "success"
        or not isinstance(references, Mapping)
        or set(references) != set(map(str, changed))
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence deployment contract is invalid"
        )
    assert isinstance(references, Mapping)
    for business_id in changed:
        reference = references.get(str(business_id))
        if (
            not isinstance(reference, Mapping)
            or set(reference)
            != {
                "dimensions",
                "git_blob_sha1",
                "path",
                "png_sha256",
                "rgb_pixel_sha256",
                "size",
            }
            or reference.get("dimensions") != [130, 130]
            or reference.get("path")
            != f"packages/gakumas-images/images/pItems/icons/{business_id}.png"
            or not _is_sha1(reference.get("git_blob_sha1"))
            or not _is_sha256(reference.get("png_sha256"))
            or not _is_sha256(reference.get("rgb_pixel_sha256"))
            or isinstance(reference.get("size"), bool)
            or not isinstance(reference.get("size"), int)
            or int(reference["size"]) < 1
        ):
            raise StaticReferenceHandoffError(
                "P-item production/source evidence reference contract is invalid"
            )


def _validate_p_item_published_source(
    published: Mapping[str, Any],
    *,
    expected_ids: tuple[int, ...],
    catalog_revision: str,
    catalog_rows: list[Mapping[str, Any]] | None = None,
) -> None:
    deployment = published.get("catalog_production_deployment")
    if (
        set(published) != {"source_type", "catalog_production_deployment", "references"}
        or published.get("source_type") not in {"third_party_published_ui_crops", "user_provided_ui_crops", "mixed_verified_ui_crops"}
        or not isinstance(deployment, Mapping)
        or set(deployment) != {"deployment_id", "revision", "status"}
        or isinstance(deployment.get("deployment_id"), bool)
        or not isinstance(deployment.get("deployment_id"), int)
        or deployment["deployment_id"] < 1
        or deployment.get("revision") != catalog_revision
        or deployment.get("status") != "success"
    ):
        raise StaticReferenceHandoffError("P-item published UI source or catalog deployment is invalid")
    try:
        validate_published_ui_references(
            published.get("references"),
            expected_ids=expected_ids,
            catalog_rows=catalog_rows,
            component="p_item",
        )
        validate_ui_source_origin(published["source_type"], published["references"])
    except PublishedUiReferenceError as error:
        raise StaticReferenceHandoffError("P-item published UI references are invalid") from error


def _load_p_item_production_source_evidence(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    allowed_sha256 = {
        *P_ITEM_PRODUCTION_SOURCE_EVIDENCE_SHA256_ALLOWLIST,
        P_ITEM_PRODUCTION_SOURCE_EVIDENCE_SHA256,
    }
    if (
        not resolved.is_file()
        or sha256_file(resolved) not in allowed_sha256
    ):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence is unavailable or not frozen"
        )
    evidence = _load_object(resolved, label="P-item production/source evidence")
    if resolved.read_bytes() != canonical_json_bytes(evidence):
        raise StaticReferenceHandoffError(
            "P-item production/source evidence is not canonical LF JSON"
        )
    _validate_p_item_production_source_evidence(evidence)
    return evidence


def _validate_p_item_append_provenance_public_shape(
    provenance: Mapping[str, Any],
) -> None:
    source_key = _p_item_source_key(provenance.get("schema_version"), provenance=True)
    validation = provenance.get("validation")
    live = (
        validation.get("live_jjc_calibration")
        if isinstance(validation, Mapping)
        else None
    )
    if (
        set(provenance)
        != {
            "base_gallery",
            "catalog",
            source_key,
            "schema_version",
            "validation",
        }
        or not isinstance(validation, Mapping)
        or set(validation)
        != {
            "full_gallery_64px",
            "live_jjc_calibration",
            "metadata_removed_business_id_count",
            "source_added_business_ids",
            "source_replacement_changed_business_ids",
        }
        or not isinstance(live, Mapping)
        or set(live) != {"runtime_detail_authority", "status"}
    ):
        raise StaticReferenceHandoffError(
            "P-item candidate provenance contains non-public or unsupported fields"
        )


def _validate_p_item_candidate_source_evidence(
    manifest: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> None:
    source = manifest.get("source")
    if not isinstance(source, Mapping):
        raise StaticReferenceHandoffError("P-item candidate source is invalid")
    provenance = source.get("extension_provenance")
    if not isinstance(provenance, Mapping):
        raise StaticReferenceHandoffError(
            "P-item candidate extension provenance is invalid"
        )
    evidence_schema_version = evidence.get("schema_version")
    provenance_schema_version = provenance.get("schema_version")
    if (
        isinstance(evidence_schema_version, bool)
        or not isinstance(evidence_schema_version, int)
        or isinstance(provenance_schema_version, bool)
        or not isinstance(provenance_schema_version, int)
        or provenance_schema_version != evidence_schema_version + 1
    ):
        raise StaticReferenceHandoffError(
            "P-item candidate extension provenance schema is invalid"
        )
    if provenance_schema_version in {3, 4, 5, 6}:
        _validate_p_item_append_provenance_public_shape(provenance)
    source_key = _p_item_source_key(evidence_schema_version)
    candidate_source = {
        key: source.get(key)
        for key in (
            "business_id_count",
            "revision",
            "sanitized_icons_sha256",
            "source_icons_sha256",
        )
    }
    evidence_source = {
        key: evidence["source"].get(key)
        for key in candidate_source
    }
    declared_inventory = source.get("business_ids")
    evidence_inventory = evidence["source"].get("business_ids")
    inventory_matches = (
        declared_inventory == evidence_inventory
        if evidence_schema_version >= 2
        else declared_inventory is None or declared_inventory == evidence_inventory
    )
    if (
        candidate_source != evidence_source
        or not inventory_matches
        or provenance.get("base_gallery") != evidence["base_gallery"]
        or provenance.get("catalog") != evidence["catalog"]
        or provenance.get(source_key) != evidence[source_key]
    ):
        raise StaticReferenceHandoffError(
            "P-item candidate provenance differs from frozen production/source evidence"
        )


def _load_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise StaticReferenceHandoffError(f"{label} is unavailable or invalid") from error
    if not isinstance(value, dict):
        raise StaticReferenceHandoffError(f"{label} root must be an object")
    return value


def _contract(component: str) -> Mapping[str, str]:
    try:
        return COMPONENT_CONTRACTS[component]
    except KeyError as error:
        raise StaticReferenceHandoffError(f"unsupported static reference component: {component}") from error


def _component_asset(
    component_root: Path,
    manifest: Mapping[str, Any],
    component: str,
) -> tuple[Path, str]:
    contract = _contract(component)
    gallery = manifest.get(contract["gallery_key"])
    if not isinstance(gallery, Mapping):
        raise StaticReferenceHandoffError(f"{component} gallery metadata is invalid")
    relative = gallery.get("path")
    declared_sha256 = gallery.get("sha256")
    if not isinstance(relative, str) or relative != contract["gallery_name"] or not _is_sha256(declared_sha256):
        raise StaticReferenceHandoffError(f"{component} gallery binding is invalid")
    root = component_root.resolve()
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise StaticReferenceHandoffError(f"{component} gallery escapes its component root") from error
    if not path.is_file() or sha256_file(path).casefold() != declared_sha256.casefold():
        raise StaticReferenceHandoffError(f"{component} gallery SHA-256 mismatch")
    return path, sha256_file(path)


def _require_file_inventory(
    component: str,
    component_root: Path,
    *,
    promoted: bool,
) -> None:
    contract = _contract(component)
    expected = {"manifest.json", contract["gallery_name"]}
    if promoted:
        expected.add(REPORT_NAME)
    actual = {path.relative_to(component_root).as_posix() for path in component_root.rglob("*") if path.is_file()}
    if actual != expected:
        raise StaticReferenceHandoffError(
            f"{component} component file inventory is incompatible: extra={sorted(actual - expected)}, missing={sorted(expected - actual)}"
        )


def _build_contract(component: str, manifest: Mapping[str, Any]) -> str:
    if component == "arena_cost_reference" and manifest.get("source", {}).get("template_derivation") is not None:
        from tools.card_cost_template_derivation import CONTRACT
        return CONTRACT
    return _contract(component)["build_tool_contract"]


def _candidate_manifest(
    component: str,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    contract = _contract(component)
    if "evaluation" in manifest:
        raise StaticReferenceHandoffError("candidate already contains evaluation metadata")
    expected_build = {
        "deterministic_output": "NPZ_AND_CANONICAL_LF_JSON",
        "tool_contract": _build_contract(component, manifest),
    }
    expected_handoff = {
        "reason": contract["candidate_reason"],
        "status": PENDING_STATUS,
    }
    handoff = manifest.get("production_handoff")
    if not isinstance(handoff, Mapping) or dict(handoff) != expected_handoff:
        raise StaticReferenceHandoffError("candidate was not emitted with the required PENDING_VALIDATION handoff")
    build = manifest.get("build")
    if not isinstance(build, Mapping) or dict(build) != expected_build:
        raise StaticReferenceHandoffError("candidate build tool contract is invalid")
    return copy.deepcopy(dict(manifest))


def _strict_array(
    arrays: Mapping[str, Any],
    name: str,
    *,
    dtype: np.dtype[Any],
    shape: tuple[int, ...],
) -> np.ndarray:
    value = np.asarray(arrays[name])
    if value.dtype != np.dtype(dtype) or value.shape != shape or value.dtype.hasobject:
        raise StaticReferenceHandoffError(f"array {name} has incompatible dtype or shape")
    return value


def _named_file_set_sha256(paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest().upper()


def _load_cost_catalog_contract(
    catalog_dir: Path,
    gallery: GenericCostReferenceGallery,
    *,
    expected_file_set_sha256: str | None,
) -> dict[str, Any]:
    catalog_dir = catalog_dir.resolve()
    cards_path = catalog_dir / "skill_cards.json"
    customizations_path = catalog_dir / "customizations.json"
    try:
        cards = json.loads(cards_path.read_text(encoding="utf-8"))
        customizations = json.loads(customizations_path.read_text(encoding="utf-8"))
        catalog = ArenaEntityCatalog(cards, customizations)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise StaticReferenceHandoffError("arena cost catalog inputs are unavailable or invalid") from error
    catalog_ids = tuple(catalog.generic_cost_card_ids())
    gallery_ids = tuple(map(int, gallery.generic_card_ids))
    if catalog_ids != gallery_ids:
        raise StaticReferenceHandoffError("arena cost gallery ID order differs from the authoritative catalog")
    rows: list[dict[str, Any]] = []
    for index, card_id in enumerate(catalog_ids):
        descriptor = catalog.card_face_cost_descriptor(card_id)
        hypotheses = catalog.generic_cost_hypotheses(card_id)
        expected_descriptor = (
            gallery.cost_kinds[index],
            int(gallery.base_values[index]),
        )
        if descriptor != expected_descriptor or hypotheses is None:
            raise StaticReferenceHandoffError("arena cost catalog descriptor differs from the gallery")
        if tuple(hypotheses) != (
            expected_descriptor[1],
            max(0, expected_descriptor[1] - 2),
        ):
            raise StaticReferenceHandoffError("arena cost catalog hypotheses are incompatible")
        rows.append(
            {
                "business_id": card_id,
                "descriptor": list(descriptor),
                "hypotheses": list(hypotheses),
            }
        )
    contract_sha256 = hashlib.sha256(canonical_json_bytes({"generic_cost_rows": rows})).hexdigest().upper()
    file_set_sha256 = _named_file_set_sha256((cards_path, customizations_path))
    if (
        expected_file_set_sha256 is not None
        and file_set_sha256 != expected_file_set_sha256.upper()
    ):
        raise StaticReferenceHandoffError("arena cost catalog bytes differ from the builder-bound inputs")
    return {
        "catalog_contract_sha256": contract_sha256,
        "catalog_file_set_sha256": file_set_sha256,
        "generic_card_count": len(rows),
    }


def _descriptor(hex_value: object, *, channels: int) -> np.ndarray:
    if not isinstance(hex_value, str):
        raise StaticReferenceHandoffError("arena cost replay descriptor is invalid")
    try:
        unpacked = np.unpackbits(np.frombuffer(bytes.fromhex(hex_value), dtype=np.uint8))
    except ValueError as error:
        raise StaticReferenceHandoffError("arena cost replay descriptor is invalid") from error
    expected = channels * 24 * 24
    if unpacked.size != expected:
        raise StaticReferenceHandoffError("arena cost replay descriptor shape is invalid")
    return unpacked.reshape(channels, 24, 24) if channels > 1 else unpacked.reshape(24, 24)


def _shift_descriptor(source: np.ndarray, dx: int, dy: int) -> np.ndarray:
    result = np.zeros_like(source)
    source_y = slice(max(0, -dy), min(24, 24 - dy))
    target_y = slice(max(0, dy), min(24, 24 + dy))
    source_x = slice(max(0, -dx), min(24, 24 - dx))
    target_x = slice(max(0, dx), min(24, 24 + dx))
    result[..., target_y, target_x] = source[..., source_y, source_x]
    return result


def _evaluate_cost_external_evidence(
    gallery: GenericCostReferenceGallery,
    *,
    catalog_dir: Path,
    replay_paths: tuple[Path, ...],
    expected_catalog_file_set_sha256: str,
) -> dict[str, Any]:
    expected_names = set(COST_REPLAY_CONTRACT)
    resolved_replays = tuple(path.resolve() for path in replay_paths)
    if (
        len(resolved_replays) != len(expected_names)
        or {path.name for path in resolved_replays} != expected_names
        or any(not path.is_file() for path in resolved_replays)
    ):
        raise StaticReferenceHandoffError("arena cost promotion requires the three fixed descriptor replay families")
    if any(sha256_file(path) != COST_REPLAY_CONTRACT[path.name]["sha256"] for path in resolved_replays):
        raise StaticReferenceHandoffError("arena cost descriptor replay differs from the fixed evidence contract")
    if _named_file_set_sha256(resolved_replays) != COST_REPLAY_SET_SHA256:
        raise StaticReferenceHandoffError("arena cost descriptor replay set hash is incompatible")
    catalog_validation = _load_cost_catalog_contract(
        catalog_dir,
        gallery,
        expected_file_set_sha256=expected_catalog_file_set_sha256,
    )
    zero_capable_ids = tuple(
        int(card_id)
        for card_id, base_value in zip(
            gallery.generic_card_ids,
            gallery.base_values,
            strict=True,
        )
        if int(base_value) == 2
    )
    if zero_capable_ids != (159, 161, 389, 393, 423, 587, 617):
        raise StaticReferenceHandoffError("arena cost 2-to-0 catalog family changed without a new contract")
    replay_frame_count = 0
    expanded_positive_cases = 0
    stable_family_cases = 0
    first_carrier: np.ndarray | None = None
    first_symbol: np.ndarray | None = None
    replay_representatives: list[tuple[np.ndarray, np.ndarray]] = []
    for path in sorted(resolved_replays, key=lambda item: item.name):
        replay = _load_object(path, label="arena cost descriptor replay")
        frames = replay.get("frames")
        if (
            replay.get("schema_version") != 1
            or replay.get("allowed_values") != [2, 0]
            or replay.get("expected_value") != 0
            or replay.get("card_id") != COST_REPLAY_CONTRACT[path.name]["business_id"]
            or replay.get("card_id") not in zero_capable_ids
            or not isinstance(frames, list)
            or len(frames) < 3
        ):
            raise StaticReferenceHandoffError("arena cost descriptor replay contract is invalid")
        parsed_frames: list[tuple[np.ndarray, np.ndarray]] = []
        for frame in frames:
            if not isinstance(frame, Mapping):
                raise StaticReferenceHandoffError("arena cost descriptor replay frame is invalid")
            carrier = _descriptor(frame.get("carrier_descriptor_hex"), channels=1)
            symbol = _descriptor(frame.get("symbol_descriptor_hex"), channels=2)
            parsed_frames.append((carrier, symbol))
            first_carrier = carrier if first_carrier is None else first_carrier
            first_symbol = symbol if first_symbol is None else first_symbol
        replay_representatives.append(parsed_frames[0])
        replay_frame_count += len(parsed_frames)
        for card_id in zero_capable_ids:
            predictions = []
            for carrier, symbol in parsed_frames:
                prediction = gallery.classify_mask(
                    carrier,
                    card_id=card_id,
                    allowed_values=(2, 0),
                    symbol_descriptor=symbol,
                )
                if prediction.status != "MEASURED" or prediction.value != 0 or prediction.evidence_mode != "explicit_zero_hole":
                    raise StaticReferenceHandoffError("arena cost real descriptor replay failed")
                predictions.append(prediction)
                expanded_positive_cases += 1
            if stable_generic_cost_value(tuple(predictions[:3])) != 0:
                raise StaticReferenceHandoffError("arena cost real descriptor stability replay failed")
            stable_family_cases += 1
    assert first_carrier is not None and first_symbol is not None
    if len(replay_representatives) != len(COST_REPLAY_CONTRACT):
        raise StaticReferenceHandoffError("arena cost descriptor replay representatives are incomplete")

    kernel = np.ones((2, 2), dtype=np.uint8)
    zero_perturbation_cases = 0
    zero_perturbation_rejections = 0
    for carrier, symbol in replay_representatives:
        zero_variants = [_shift_descriptor(symbol, dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        zero_variants.extend(np.stack([operation(channel, kernel) for channel in symbol]) for operation in (cv2.erode, cv2.dilate))
        for card_id in zero_capable_ids:
            for variant in zero_variants:
                prediction = gallery.classify_mask(
                    carrier,
                    card_id=card_id,
                    allowed_values=(2, 0),
                    symbol_descriptor=variant,
                )
                if prediction.status == "MEASURED" and prediction.value == 0:
                    zero_perturbation_cases += 1
                elif prediction.status != "MEASURED" and prediction.value is None:
                    zero_perturbation_rejections += 1
                else:
                    raise StaticReferenceHandoffError(
                        "arena cost zero perturbation was misclassified"
                    )

    fixed_two_negative_cases = 0
    for card_id, base_value, carrier, symbol in zip(
        gallery.generic_card_ids,
        gallery.base_values,
        gallery.base_masks,
        gallery.base_symbols,
        strict=True,
    ):
        if int(base_value) != 2:
            continue
        variants = [_shift_descriptor(symbol, dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        variants.extend(np.stack([operation(channel, kernel) for channel in symbol]) for operation in (cv2.erode, cv2.dilate))
        for variant in variants:
            prediction = gallery.classify_mask(
                carrier,
                card_id=int(card_id),
                allowed_values=(2, 0),
                symbol_descriptor=variant,
            )
            if prediction.value == 0:
                raise StaticReferenceHandoffError("arena cost fixed-two perturbation was misclassified as zero")
            fixed_two_negative_cases += 1

    open_ring = np.zeros((24, 24), dtype=np.uint8)
    cv2.circle(open_ring, (12, 12), 8, 1, 4)
    open_ring[:, 11:14] = 0
    rectangle = np.zeros((24, 24), dtype=np.uint8)
    cv2.rectangle(rectangle, (3, 2), (20, 21), 1, -1)
    cv2.rectangle(rectangle, (7, 6), (16, 17), 0, -1)
    double_hole = np.zeros((24, 24), dtype=np.uint8)
    cv2.ellipse(double_hole, (12, 12), (11, 11), 0, 0, 360, 1, -1)
    cv2.rectangle(double_hole, (4, 7), (10, 17), 0, -1)
    cv2.rectangle(double_hole, (12, 7), (18, 17), 0, -1)
    topology_negative_cases = 0
    for card_id in zero_capable_ids:
        for shape in (open_ring, rectangle, double_hole):
            symbol = np.zeros((2, 24, 24), dtype=np.uint8)
            symbol[0] = shape
            prediction = gallery.classify_mask(
                first_carrier,
                card_id=card_id,
                allowed_values=(2, 0),
                symbol_descriptor=symbol,
            )
            if prediction.value == 0:
                raise StaticReferenceHandoffError("arena cost invalid topology was misclassified as zero")
            topology_negative_cases += 1

    return {
        **catalog_validation,
        "descriptor_fixture_set_sha256": COST_REPLAY_SET_SHA256,
        "descriptor_replay": {
            "expanded_positive_cases": expanded_positive_cases,
            "family_count": len(resolved_replays),
            "frame_count": replay_frame_count,
            "stable_family_card_cases": stable_family_cases,
            "zero_capable_business_ids": list(zero_capable_ids),
        },
        "negative_perturbation": {
            "fixed_two_rejection_cases": fixed_two_negative_cases,
            "invalid_topology_rejection_cases": topology_negative_cases,
            "zero_fail_closed_cases": zero_perturbation_rejections,
            "zero_measured_acceptance_cases": zero_perturbation_cases,
            "zero_total_cases": zero_perturbation_cases
            + zero_perturbation_rejections,
        },
    }


def _evaluate_cost(
    component_root: Path,
    manifest: Mapping[str, Any],
    gallery_path: Path,
) -> dict[str, Any]:
    from tools.card_cost_template_derivation import validate_derivation

    try:
        with np.load(gallery_path, allow_pickle=False) as payload:
            validate_derivation(manifest, {key: payload[key] for key in payload.files})
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise StaticReferenceHandoffError("arena cost template derivation is invalid") from error
    gallery_info = manifest.get("gallery")
    runtime = manifest.get("runtime")
    source = manifest.get("source")
    if not isinstance(gallery_info, Mapping) or not isinstance(runtime, Mapping):
        raise StaticReferenceHandoffError("arena cost manifest metadata is invalid")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("component") != "task410_arena_card_face_cost_reference"
        or not isinstance(source, Mapping)
        or source.get("repository") != "https://github.com/surisuririsu/gakumas-tools"
        or source.get("license") != "BSD-3-Clause"
        or not _is_sha1(source.get("revision"))
        or not _is_sha256(source.get("catalog_file_set_sha256"))
        or not _is_sha256(source.get("source_set_sha256"))
    ):
        raise StaticReferenceHandoffError("arena cost source provenance is invalid")
    if (
        gallery_info.get("normalization_size") != [96, 96]
        or gallery_info.get("roi") != [64, 62, 32, 34]
        or gallery_info.get("carrier_shape") != [24, 24]
        or gallery_info.get("symbol_shape") != [2, 24, 24]
    ):
        raise StaticReferenceHandoffError("arena cost gallery geometry is incompatible")
    if dict(runtime) != COST_RUNTIME_CONTRACT:
        raise StaticReferenceHandoffError("arena cost runtime contract is invalid")
    generic_count = gallery_info.get("generic_card_count")
    template_count = gallery_info.get("template_count")
    if (
        isinstance(generic_count, bool)
        or not isinstance(generic_count, int)
        or generic_count < 1
        or isinstance(template_count, bool)
        or not isinstance(template_count, int)
        or template_count < 1
    ):
        raise StaticReferenceHandoffError("arena cost gallery counts are invalid")
    expected_files = {
        "generic_card_ids",
        "base_values",
        "cost_kinds",
        "base_masks",
        "template_values",
        "template_kinds",
        "template_masks",
        "base_symbols",
        "template_symbols",
    }
    try:
        with np.load(gallery_path, allow_pickle=False) as payload:
            if set(payload.files) != expected_files:
                raise StaticReferenceHandoffError("arena cost gallery array inventory is incompatible")
            arrays = {name: np.asarray(payload[name]) for name in payload.files}
    except StaticReferenceHandoffError:
        raise
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        raise StaticReferenceHandoffError("arena cost gallery is unavailable") from error

    ids = _strict_array(
        arrays,
        "generic_card_ids",
        dtype=np.int16,
        shape=(generic_count,),
    )
    base_values = _strict_array(
        arrays,
        "base_values",
        dtype=np.int8,
        shape=(generic_count,),
    )
    cost_kinds = arrays["cost_kinds"]
    if cost_kinds.shape != (generic_count,) or cost_kinds.dtype.kind != "U":
        raise StaticReferenceHandoffError("arena cost kind array is incompatible")
    _strict_array(
        arrays,
        "base_masks",
        dtype=np.uint8,
        shape=(generic_count, 24, 24),
    )
    _strict_array(
        arrays,
        "base_symbols",
        dtype=np.uint8,
        shape=(generic_count, 2, 24, 24),
    )
    template_values = _strict_array(
        arrays,
        "template_values",
        dtype=np.int8,
        shape=(template_count,),
    )
    template_kinds = arrays["template_kinds"]
    if template_kinds.shape != (template_count,) or template_kinds.dtype.kind != "U":
        raise StaticReferenceHandoffError("arena cost template-kind array is incompatible")
    _strict_array(
        arrays,
        "template_masks",
        dtype=np.uint8,
        shape=(template_count, 24, 24),
    )
    _strict_array(
        arrays,
        "template_symbols",
        dtype=np.uint8,
        shape=(template_count, 2, 24, 24),
    )
    if (
        len(set(map(int, ids))) != generic_count
        or any(int(value) < 1 for value in ids)
        or list(map(int, ids)) != sorted(map(int, ids))
        or any(str(value) not in {"cost", "stamina"} for value in cost_kinds)
        or any(int(value) < 1 for value in base_values)
    ):
        raise StaticReferenceHandoffError("arena cost base identities are invalid")
    template_pairs = tuple((str(kind), int(value)) for kind, value in zip(template_kinds, template_values, strict=True))
    if (
        len(template_pairs) != len(set(template_pairs))
        or any(kind not in {"cost", "stamina"} or value < 1 for kind, value in template_pairs)
        or any(
            value not in {0, 1}
            for name in ("base_masks", "template_masks", "base_symbols", "template_symbols")
            for value in np.unique(arrays[name])
        )
    ):
        raise StaticReferenceHandoffError("arena cost templates or descriptors are invalid")

    try:
        gallery = GenericCostReferenceGallery.load(component_root)
    except (GenericCostReferenceError, OSError, KeyError, TypeError, ValueError) as error:
        raise StaticReferenceHandoffError("arena cost gallery cannot be loaded by the production consumer") from error
    base_pass = 0
    alternate_pass = 0
    blank_rejections = 0
    sparse_rejections = 0
    for index, raw_card_id in enumerate(gallery.generic_card_ids):
        card_id = int(raw_card_id)
        base_value = int(gallery.base_values[index])
        alternate = max(0, base_value - 2)
        allowed = (base_value, alternate)
        prediction = gallery.classify_mask(
            gallery.base_masks[index],
            card_id=card_id,
            allowed_values=allowed,
            symbol_descriptor=gallery.base_symbols[index],
        )
        if prediction.status != "MEASURED" or prediction.value != base_value:
            raise StaticReferenceHandoffError("arena cost base self-replay failed")
        base_pass += 1
        if alternate > 0:
            template_index = gallery._template_indices.get((gallery.cost_kinds[index], alternate))
            if template_index is None:
                raise StaticReferenceHandoffError("arena cost alternate hypothesis lacks a template")
            prediction = gallery.classify_mask(
                gallery.template_masks[template_index],
                card_id=card_id,
                allowed_values=allowed,
                symbol_descriptor=gallery.template_symbols[template_index],
            )
            if prediction.status != "MEASURED" or prediction.value != alternate:
                raise StaticReferenceHandoffError("arena cost alternate self-replay failed")
            alternate_pass += 1
        blank = gallery.classify_mask(
            np.zeros((24, 24), dtype=np.uint8),
            card_id=card_id,
            allowed_values=allowed,
        )
        if blank.status == "MEASURED":
            raise StaticReferenceHandoffError("arena cost blank ROI was accepted")
        blank_rejections += 1
        sparse = np.zeros((24, 24), dtype=np.uint8)
        sparse.flat[:31] = 1
        sparse_prediction = gallery.classify_mask(
            sparse,
            card_id=card_id,
            allowed_values=allowed,
        )
        if sparse_prediction.status == "MEASURED":
            raise StaticReferenceHandoffError("arena cost sparse ROI was accepted")
        sparse_rejections += 1

    return {
        "array_count": len(expected_files),
        "base_self_replay": {"passed": base_pass, "sample_count": generic_count},
        "blank_rejection": {"passed": blank_rejections, "sample_count": generic_count},
        "generic_card_count": generic_count,
        "independent_live_holdout": "PENDING",
        "rule_version": runtime["rule_version"],
        "source_revision": source["revision"],
        "source_set_sha256": str(source["source_set_sha256"]).upper(),
        "sparse_rejection": {"passed": sparse_rejections, "sample_count": generic_count},
        "template_count": template_count,
        "nonzero_alternate_self_replay": {
            "passed": alternate_pass,
            "sample_count": alternate_pass,
        },
    }


def _decode_pngs(
    ids: np.ndarray,
    payload: np.ndarray,
    offsets: np.ndarray,
) -> tuple[tuple[np.ndarray, ...], tuple[tuple[int, int], ...], dict[int, str]]:
    images: list[np.ndarray] = []
    shapes: list[tuple[int, int]] = []
    rgb_hashes: dict[int, str] = {}
    for index, raw_business_id in enumerate(ids):
        encoded = bytes(payload[int(offsets[index]) : int(offsets[index + 1])])
        try:
            with Image.open(io.BytesIO(encoded)) as image:
                if image.format != "PNG":
                    raise StaticReferenceHandoffError("P-item reference is not PNG")
                image.load()
                if image.info or image.getexif():
                    raise StaticReferenceHandoffError("P-item reference PNG contains metadata")
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        except StaticReferenceHandoffError:
            raise
        except Exception as error:
            raise StaticReferenceHandoffError("P-item reference PNG is not decodable") from error
        if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 8:
            raise StaticReferenceHandoffError("P-item reference image shape is invalid")
        decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None or not np.array_equal(decoded[:, :, ::-1], rgb):
            raise StaticReferenceHandoffError("P-item reference differs between production and provenance decoders")
        business_id = int(raw_business_id)
        images.append(decoded)
        shapes.append((int(rgb.shape[1]), int(rgb.shape[0])))
        rgb_hashes[business_id] = hashlib.sha256(rgb.tobytes()).hexdigest().upper()
    return tuple(images), tuple(shapes), rgb_hashes


def _evaluate_p_item(
    component_root: Path,
    manifest: Mapping[str, Any],
    gallery_path: Path,
    *,
    base_gallery_path: Path | None,
    require_base_bytes: bool,
) -> dict[str, Any]:
    gallery_info = manifest.get("reference_gallery")
    source = manifest.get("source")
    runtime = manifest.get("runtime")
    if not isinstance(gallery_info, Mapping) or not isinstance(source, Mapping) or not isinstance(runtime, Mapping):
        raise StaticReferenceHandoffError("P-item manifest metadata is invalid")
    if manifest.get("schema_version") != 1 or manifest.get("recognizer") != "p_item_rendered_reference_v1":
        raise StaticReferenceHandoffError("P-item recognizer is incompatible")
    count = gallery_info.get("business_id_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise StaticReferenceHandoffError("P-item gallery count is invalid")
    if gallery_info.get("provisional_business_ids") != []:
        raise StaticReferenceHandoffError("P-item promoted fixed references must not be provisional")
    if (
        gallery_info.get("color_order") != "BGR"
        or gallery_info.get("image_shape") != "original_png_dimensions"
        or source.get("business_id_count") != count
        or not _is_sha256(source.get("source_icons_sha256"))
        or not _is_sha256(source.get("sanitized_icons_sha256"))
        or source.get("plan_ambiguous_business_ids") != [406, 407, 408]
        or source.get("plan_to_business_id") != {"anomaly": 408, "logic": 407, "sense": 406}
    ):
        raise StaticReferenceHandoffError("P-item source or gallery contract is invalid")
    if dict(runtime) != P_ITEM_RUNTIME_CONTRACT:
        raise StaticReferenceHandoffError("P-item runtime contract is invalid")
    try:
        with np.load(gallery_path, allow_pickle=False) as arrays:
            if set(arrays.files) != {"p_item_ids", "png_bytes", "png_offsets"}:
                raise StaticReferenceHandoffError("P-item gallery array inventory is incompatible")
            ids = np.asarray(arrays["p_item_ids"])
            png_bytes = np.asarray(arrays["png_bytes"])
            offsets = np.asarray(arrays["png_offsets"])
    except StaticReferenceHandoffError:
        raise
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        raise StaticReferenceHandoffError("P-item gallery is unavailable") from error
    if (
        ids.dtype != np.dtype(np.int32)
        or ids.shape != (count,)
        or png_bytes.dtype != np.dtype(np.uint8)
        or png_bytes.ndim != 1
        or offsets.dtype != np.dtype(np.int64)
        or offsets.shape != (count + 1,)
        or int(offsets[0]) != 0
        or int(offsets[-1]) != len(png_bytes)
        or np.any(np.diff(offsets) <= 0)
        or len(set(map(int, ids))) != count
        or any(int(value) < 1 for value in ids)
        or list(map(int, ids)) != sorted(map(int, ids))
    ):
        raise StaticReferenceHandoffError("P-item gallery IDs, payload, or offsets are incompatible")
    images, shapes, rgb_hashes = _decode_pngs(ids, png_bytes, offsets)
    if gallery_info.get("image_shape_count") != len(set(shapes)):
        raise StaticReferenceHandoffError("P-item image-shape count is stale")
    encoded_digest = hashlib.sha256()
    for index, business_id in enumerate(ids):
        encoded = bytes(png_bytes[int(offsets[index]) : int(offsets[index + 1])])
        encoded_digest.update(str(int(business_id)).encode("ascii"))
        encoded_digest.update(hashlib.sha256(encoded).digest())
    if encoded_digest.hexdigest().upper() != str(source["sanitized_icons_sha256"]).upper():
        raise StaticReferenceHandoffError("P-item sanitized source-set hash is stale")
    try:
        production_gallery = PItemRenderedReferenceGallery.load(component_root)
    except (PItemReferenceError, OSError, KeyError, TypeError, ValueError) as error:
        raise StaticReferenceHandoffError("P-item gallery cannot be loaded by the production consumer") from error
    if tuple(production_gallery.p_item_ids) != tuple(map(int, ids)):
        raise StaticReferenceHandoffError("P-item production loader changed ID order")

    provenance = source.get("extension_provenance")
    provenance_schema_version = (
        provenance.get("schema_version") if isinstance(provenance, Mapping) else None
    )
    if (
        not isinstance(provenance, Mapping)
        or isinstance(provenance_schema_version, bool)
        or not isinstance(provenance_schema_version, int)
        or provenance_schema_version not in {2, 3, 4, 5, 6}
    ):
        raise StaticReferenceHandoffError("P-item extension provenance is required and invalid")
    if provenance_schema_version in {3, 4, 5, 6}:
        _validate_p_item_append_provenance_public_shape(provenance)
    published = provenance_schema_version in {4, 6}
    derived = provenance_schema_version == 5
    source_key = _p_item_source_key(provenance_schema_version, provenance=True)
    base = provenance.get("base_gallery")
    catalog = provenance.get("catalog")
    official = provenance.get(source_key)
    validation = provenance.get("validation")
    if not all(isinstance(value, Mapping) for value in (base, catalog, official, validation)):
        raise StaticReferenceHandoffError("P-item extension provenance is incomplete")
    assert isinstance(base, Mapping)
    assert isinstance(catalog, Mapping)
    assert isinstance(official, Mapping)
    assert isinstance(validation, Mapping)
    candidate_ids = tuple(map(int, ids))
    candidate_id_set = set(candidate_ids)
    if provenance_schema_version == 2:
        added_ids: tuple[int, ...] = ()
        replaced_ids = _ordered_business_ids(
            base.get("replaced_business_ids"),
            label="replacement lineage",
            allow_empty=False,
        )
        base_count = count
        target_count = count
        inherited_count = count - len(replaced_ids)
        lineage_is_valid = (
            base.get("business_id_count") == target_count
            and base.get("inherited_business_id_count") == inherited_count
            and catalog.get("included_business_ids") == list(replaced_ids)
            and validation.get("source_replacement_changed_business_ids")
            == list(replaced_ids)
        )
    else:
        added_ids = _ordered_business_ids(
            base.get("added_business_ids"),
            label="addition lineage",
            allow_empty=True,
        )
        replaced_ids = _ordered_business_ids(
            base.get("replaced_business_ids"),
            label="replacement lineage",
            allow_empty=True,
        )
        base_count = base.get("base_business_id_count")
        target_count = base.get("target_business_id_count")
        inherited_count = base.get("inherited_business_id_count")
        changed = tuple(sorted((*added_ids, *replaced_ids)))
        lineage_is_valid = (
            bool(changed)
            and not set(added_ids) & set(replaced_ids)
            and not isinstance(base_count, bool)
            and isinstance(base_count, int)
            and base_count > 0
            and target_count == count == base_count + len(added_ids)
            and inherited_count == base_count - len(replaced_ids)
            and catalog.get("included_business_ids") == list(changed)
            and validation.get("source_added_business_ids")
            == list(added_ids)
            and validation.get("source_replacement_changed_business_ids")
            == list(replaced_ids)
        )
    changed_ids = tuple(sorted((*added_ids, *replaced_ids)))
    if (
        not lineage_is_valid
        or not set(changed_ids).issubset(candidate_id_set)
        or validation.get("metadata_removed_business_id_count") != count
    ):
        raise StaticReferenceHandoffError("P-item extension lineage is invalid")
    base_sha256_value = base.get("sha256")
    if not _is_sha256(base_sha256_value):
        raise StaticReferenceHandoffError("P-item base gallery SHA-256 is invalid")
    base_sha256 = str(base_sha256_value).upper()

    catalog_revision = catalog.get("revision")
    if (
        catalog.get("repository") != "https://github.com/surisuririsu/gakumas-tools"
        or catalog.get("path") != "packages/gakumas-data/json/p_items.json"
        or not _is_sha1(catalog_revision)
        or not _is_sha1(catalog.get("p_items_git_blob_sha1"))
        or not _is_sha256(catalog.get("p_items_sha256"))
    ):
        raise StaticReferenceHandoffError("P-item catalog provenance is invalid")
    expected_source_revision = f"base-gallery-sha256@{base_sha256}+gakumas-tools@{catalog_revision}"
    if derived:
        _validate_p_item_derived_source(official, expected_ids=changed_ids, catalog_revision=catalog_revision)
        try:
            derived_source.validate_public_qualification(official["qualification"], candidate_sha256=sha256_file(gallery_path), verify_current_code=True)
        except derived_source.DerivedSourceError as error:
            raise StaticReferenceHandoffError(str(error)) from error
        expected_source_revision += derived_source.SOURCE_REVISION_SUFFIX
    elif published:
        if official.get("source_type") not in ({"user_provided_ui_crops"} if provenance_schema_version == 6 else {"third_party_published_ui_crops", "mixed_verified_ui_crops"}):
            raise StaticReferenceHandoffError("P-item UI provenance schema and source origin disagree")
        _validate_p_item_published_source(
            official, expected_ids=changed_ids, catalog_revision=catalog_revision
        )
        expected_source_revision += "+user-provided-ui-crops-v1" if provenance_schema_version == 6 else "+published-ui-crops-v1"
    else:
        production_deployment = official.get("production_deployment")
        if (
            official.get("repository") != "https://github.com/surisuririsu/gakumas-tools"
            or official.get("package_path") != "packages/gakumas-images"
            or official.get("gk_img_gitlink_path") != "gk-img"
            or official.get("gk_img_gitlink_repository") != "https://github.com/surisuririsu/gk-img"
            or not _is_sha1(official.get("gk_img_gitlink_revision"))
            or not _is_sha1(official.get("first_added_revision"))
            or not _is_sha1(official.get("first_successful_production_revision"))
            or not isinstance(production_deployment, Mapping)
            or isinstance(production_deployment.get("deployment_id"), bool)
            or not isinstance(production_deployment.get("deployment_id"), int)
            or int(production_deployment["deployment_id"]) < 1
            or production_deployment.get("status") != "success"
            or production_deployment.get("revision") != catalog_revision
        ):
            raise StaticReferenceHandoffError("P-item source revision or deployment provenance is invalid")
    if source.get("revision") != expected_source_revision:
        raise StaticReferenceHandoffError("P-item source revision or deployment provenance is invalid")

    references = official.get("references")
    reference_ids = tuple(official["generated_business_ids"]) if derived else changed_ids
    if not set(reference_ids).issubset(candidate_id_set):
        raise StaticReferenceHandoffError("P-item source references are outside the candidate inventory")
    if not isinstance(references, Mapping) or set(references) != set(map(str, reference_ids)):
        raise StaticReferenceHandoffError("P-item official rendered references are incomplete")
    id_indexes = {int(value): index for index, value in enumerate(ids)}
    for business_id in reference_ids:
        reference = references.get(str(business_id))
        if not isinstance(reference, Mapping):
            raise StaticReferenceHandoffError("P-item official rendered reference is invalid")
        dimensions = reference.get("dimensions")
        if published:
            encoded = bytes(png_bytes[int(offsets[id_indexes[business_id]]) : int(offsets[id_indexes[business_id] + 1])])
            try:
                validate_published_ui_reference_png(reference, encoded)
            except PublishedUiReferenceError as error:
                raise StaticReferenceHandoffError("P-item published UI reference pixels are stale") from error
        if (
            (
                not published and not derived and (
                    set(reference) != {"dimensions", "git_blob_sha1", "path", "png_sha256", "rgb_pixel_sha256", "size"}
                    or reference.get("path") != f"packages/gakumas-images/images/pItems/icons/{business_id}.png"
                    or not _is_sha1(reference.get("git_blob_sha1"))
                )
            )
            or dimensions != list(shapes[id_indexes[business_id]])
            or not _is_sha256(reference.get("png_sha256"))
            or not _is_sha256(reference.get("rgb_pixel_sha256"))
            or str(reference["rgb_pixel_sha256"]).upper() != rgb_hashes[business_id]
            or isinstance(reference.get("size"), bool)
            or not isinstance(reference.get("size"), int)
            or int(reference["size"]) < 1
        ):
            raise StaticReferenceHandoffError("P-item official rendered reference pixels are stale")
        if derived:
            encoded = bytes(png_bytes[int(offsets[id_indexes[business_id]]) : int(offsets[id_indexes[business_id] + 1])])
            if hashlib.sha256(encoded).hexdigest().upper() != reference["png_sha256"] or len(encoded) != reference["size"]:
                raise StaticReferenceHandoffError("P-item derived rendered reference bytes are stale")

    live = validation.get("live_jjc_calibration")
    declared_rankings = validation.get("full_gallery_64px")
    if (
        not isinstance(live, Mapping)
        or live.get("status") != "PENDING"
        or live.get("runtime_detail_authority") is not False
        or not isinstance(declared_rankings, Mapping)
        or set(declared_rankings)
        != set(map(str, changed_ids)) | {"coarse_fine_guard"}
        or declared_rankings.get("coarse_fine_guard") != "fails_safe_to_full_gallery"
    ):
        raise StaticReferenceHandoffError("P-item validation provenance is invalid")

    if require_base_bytes and base_gallery_path is None:
        raise StaticReferenceHandoffError("P-item extension promotion requires the immutable base gallery")
    if base_gallery_path is not None:
        base_gallery_path = base_gallery_path.resolve()
        if not base_gallery_path.is_file() or sha256_file(base_gallery_path) != base_sha256:
            raise StaticReferenceHandoffError("P-item base gallery SHA-256 mismatch")
        try:
            with np.load(base_gallery_path, allow_pickle=False) as base_arrays:
                if set(base_arrays.files) != {"p_item_ids", "png_bytes", "png_offsets"}:
                    raise StaticReferenceHandoffError("P-item base gallery inventory is invalid")
                base_ids = np.asarray(base_arrays["p_item_ids"])
                base_payload = np.asarray(base_arrays["png_bytes"])
                base_offsets = np.asarray(base_arrays["png_offsets"])
            if (
                base_ids.dtype != np.dtype(np.int32)
                or base_ids.ndim != 1
                or base_payload.dtype != np.dtype(np.uint8)
                or base_payload.ndim != 1
                or base_offsets.dtype != np.dtype(np.int64)
                or base_offsets.shape != (len(base_ids) + 1,)
                or int(base_offsets[0]) != 0
                or int(base_offsets[-1]) != len(base_payload)
                or np.any(np.diff(base_offsets) <= 0)
                or tuple(map(int, base_ids)) != tuple(sorted(map(int, base_ids)))
                or len(set(map(int, base_ids))) != len(base_ids)
            ):
                raise StaticReferenceHandoffError(
                    "P-item base gallery inventory is invalid"
                )
            base_images, _, _ = _decode_pngs(base_ids, base_payload, base_offsets)
        except StaticReferenceHandoffError:
            raise
        except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
            raise StaticReferenceHandoffError("P-item base gallery is invalid") from error
        base_id_values = tuple(map(int, base_ids))
        if len(base_id_values) != base_count:
            raise StaticReferenceHandoffError("P-item base gallery count is stale")
        if provenance_schema_version == 2:
            if base_id_values != candidate_ids:
                raise StaticReferenceHandoffError(
                    "P-item extension changed the inherited ID order"
                )
        elif (
            tuple(value for value in candidate_ids if value not in set(added_ids))
            != base_id_values
            or set(candidate_ids) - set(base_id_values) != set(added_ids)
            or set(base_id_values) - set(candidate_ids)
        ):
            raise StaticReferenceHandoffError(
                "P-item extension changed the inherited ID order"
            )
        candidate_images_by_id = dict(zip(candidate_ids, images, strict=True))
        base_encoded_by_id = {
            business_id: bytes(
                base_payload[
                    int(base_offsets[index]) : int(base_offsets[index + 1])
                ]
            )
            for index, business_id in enumerate(base_id_values)
        }
        candidate_encoded_by_id = {
            business_id: bytes(
                png_bytes[int(offsets[index]) : int(offsets[index + 1])]
            )
            for index, business_id in enumerate(candidate_ids)
        }
        if any(
            candidate_encoded_by_id[business_id]
            != base_encoded_by_id[business_id]
            for business_id in base_id_values
            if business_id not in set(replaced_ids)
        ):
            raise StaticReferenceHandoffError(
                "P-item extension changed inherited reference bytes"
            )
        actual_replaced = tuple(
            business_id
            for business_id, before in zip(base_id_values, base_images, strict=True)
            if before.shape != candidate_images_by_id[business_id].shape
            or not np.array_equal(before, candidate_images_by_id[business_id])
        )
        if actual_replaced != replaced_ids:
            raise StaticReferenceHandoffError("P-item extension changed undeclared reference pixels")

    sample_ids = changed_ids or tuple(map(int, ids[: min(2, count)]))
    minimum_margin = float("inf")
    for business_id in sample_ids:
        image = images[list(map(int, ids)).index(business_id)]
        query = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
        ranking = production_gallery._rank_full(query, (0, 0, 64, 64))
        if len(ranking) < 2 or ranking[0].p_item_id != business_id:
            raise StaticReferenceHandoffError("P-item fixed-reference ranking failed")
        margin = float(ranking[0].similarity - ranking[1].similarity)
        if margin <= production_gallery.runtime.identity_minimum_margin:
            raise StaticReferenceHandoffError("P-item fixed-reference ranking margin is below runtime threshold")
        declared = declared_rankings.get(str(business_id))
        if (
            not isinstance(declared, Mapping)
            or set(declared)
            != {
                "margin",
                "top1_business_id",
                "top1_similarity",
                "top2_business_id",
                "top2_similarity",
            }
            or declared.get("top1_business_id") != business_id
            or declared.get("top2_business_id") != ranking[1].p_item_id
            or any(not _is_number(declared.get(key)) for key in ("margin", "top1_similarity", "top2_similarity"))
            or float(declared["margin"]) <= production_gallery.runtime.identity_minimum_margin
            or abs(float(declared["margin"]) - margin) > 0.00001
            or abs(float(declared["top1_similarity"]) - ranking[0].similarity) > 0.00001
            or abs(float(declared["top2_similarity"]) - ranking[1].similarity) > 0.00001
        ):
            raise StaticReferenceHandoffError("P-item declared full-gallery ranking is stale")
        minimum_margin = min(minimum_margin, margin)

    return {
        "array_count": 3,
        "base_gallery_sha256": base_sha256,
        "business_id_count": count,
        "changed_business_ids": list(changed_ids),
        "decoded_png_count": len(images),
        "independent_live_holdout": "PENDING",
        "metadata_free_png_count": len(images),
        "self_ranking": {
            "minimum_top1_margin": round(minimum_margin, 6),
            "passed": len(sample_ids),
            "sample_count": len(sample_ids),
        },
    }


def _p_item_source_digest(paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("ascii"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest().upper()


def _verify_p_item_production_source_files(
    evidence: Mapping[str, Any],
    *,
    base_gallery_path: Path,
    source_dir: Path,
    catalog_path: Path,
    original_root: Path | None = None,
) -> tuple[tuple[Path, ...], dict[int, np.ndarray], list[Mapping[str, Any]]]:
    base = evidence["base_gallery"]
    catalog = evidence["catalog"]
    published = evidence.get("schema_version") in {3, 5}
    derived = evidence.get("schema_version") == 4
    source_key = _p_item_source_key(evidence.get("schema_version"))
    official = evidence[source_key]
    source = evidence["source"]
    base_gallery_path = base_gallery_path.resolve()
    source_dir = source_dir.resolve()
    catalog_path = catalog_path.resolve()
    if (
        not base_gallery_path.is_file()
        or sha256_file(base_gallery_path) != str(base["sha256"]).upper()
    ):
        raise StaticReferenceHandoffError(
            "P-item immutable base gallery differs from frozen production/source evidence"
        )
    if not source_dir.is_dir() or not catalog_path.is_file():
        raise StaticReferenceHandoffError("P-item promotion source inputs are unavailable")
    all_source_files = tuple(path for path in source_dir.iterdir() if path.is_file())
    source_paths = tuple(
        sorted(
            (
                path
                for path in all_source_files
                if path.suffix.casefold() == ".png" and path.stem.isdigit()
            ),
            key=lambda path: int(path.stem),
        )
    )
    expected_source_ids = source.get("business_ids")
    if (
        len(source_paths) != len(all_source_files)
        or len(source_paths) != source["business_id_count"]
        or (
            expected_source_ids is not None
            and [int(path.stem) for path in source_paths] != expected_source_ids
        )
        or _p_item_source_digest(source_paths)
        != str(source["source_icons_sha256"]).upper()
    ):
        raise StaticReferenceHandoffError(
            "P-item promotion source bytes differ from frozen production/source evidence"
        )
    source_images: dict[int, np.ndarray] = {}
    for path in source_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise StaticReferenceHandoffError("P-item promotion source PNG is invalid")
        source_images[int(path.stem)] = image

    catalog_bytes = catalog_path.read_bytes()
    if (
        catalog_path.name != "p_items.json"
        or hashlib.sha256(catalog_bytes).hexdigest().upper()
        != str(catalog["p_items_sha256"]).upper()
        or _git_blob_sha1(catalog_bytes).casefold()
        != str(catalog["p_items_git_blob_sha1"]).casefold()
    ):
        raise StaticReferenceHandoffError(
            "P-item catalog bytes differ from frozen production/source evidence"
        )
    try:
        catalog_rows = json.loads(catalog_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise StaticReferenceHandoffError("P-item catalog JSON is invalid") from error
    if not isinstance(catalog_rows, list) or any(
        not isinstance(row, Mapping) for row in catalog_rows
    ):
        raise StaticReferenceHandoffError("P-item catalog rows are invalid")

    references = official["references"]
    changed_business_ids = tuple(
        sorted(
            (
                *base.get("added_business_ids", []),
                *base["replaced_business_ids"],
            )
        )
    )
    if published:
        if original_root is None:
            raise StaticReferenceHandoffError("P-item published UI promotion requires original images for crop replay")
        _validate_p_item_published_source(
            official,
            expected_ids=changed_business_ids,
            catalog_revision=catalog["revision"],
            catalog_rows=catalog_rows,
        )
    for business_id in changed_business_ids:
        path = source_dir / f"{business_id}.png"
        reference = references[str(business_id)]
        if not path.is_file() or business_id not in source_images:
            raise StaticReferenceHandoffError(
                "P-item official rendered source is unavailable"
            )
        raw = path.read_bytes()
        image = source_images[business_id]
        rgb_sha256 = hashlib.sha256(image[:, :, ::-1].tobytes()).hexdigest().upper()
        if (
            len(raw) != reference["size"]
            or hashlib.sha256(raw).hexdigest().upper()
            != str(reference["png_sha256"]).upper()
            or (
                not published and not derived
                and _git_blob_sha1(raw).casefold() != str(reference["git_blob_sha1"]).casefold()
            )
            or rgb_sha256 != str(reference["rgb_pixel_sha256"]).upper()
        ):
            raise StaticReferenceHandoffError(
                "P-item official rendered source bytes differ from frozen evidence"
            )
        if published:
            assert original_root is not None
            try:
                replayed = replay_published_ui_reference(reference, original_root)
            except PublishedUiReferenceError as error:
                raise StaticReferenceHandoffError("P-item original image crop replay failed") from error
            if replayed != raw:
                raise StaticReferenceHandoffError("P-item cropped PNG differs from deterministic original-image replay")
    return source_paths, source_images, catalog_rows


def _evaluate_p_item_external_evidence(
    gallery_path: Path,
    *,
    base_gallery_path: Path,
    source_dir: Path,
    catalog_path: Path,
    production_source_evidence: Mapping[str, Any],
    original_root: Path | None = None,
    derived_overlay: Path | None = None,
    scoped_report: Path | None = None,
) -> dict[str, Any]:
    source = production_source_evidence["source"]
    base = production_source_evidence["base_gallery"]
    catalog = production_source_evidence["catalog"]
    source_paths, source_images, catalog_rows = (
        _verify_p_item_production_source_files(
            production_source_evidence,
            base_gallery_path=base_gallery_path,
            source_dir=source_dir,
            catalog_path=catalog_path,
            original_root=original_root,
        )
    )
    try:
        with np.load(gallery_path, allow_pickle=False) as arrays:
            ids = np.asarray(arrays["p_item_ids"])
            payload = np.asarray(arrays["png_bytes"])
            offsets = np.asarray(arrays["png_offsets"])
        gallery_images, _, _ = _decode_pngs(ids, payload, offsets)
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        raise StaticReferenceHandoffError("P-item promotion gallery is invalid") from error
    if tuple(int(path.stem) for path in source_paths) != tuple(map(int, ids)):
        raise StaticReferenceHandoffError("P-item promotion source IDs differ from the fixed gallery")
    encoded_digest = hashlib.sha256()
    for index, path in enumerate(source_paths):
        encoded = bytes(payload[int(offsets[index]) : int(offsets[index + 1])])
        encoded_digest.update(path.stem.encode("ascii"))
        encoded_digest.update(hashlib.sha256(encoded).digest())
        if not np.array_equal(source_images[int(path.stem)], gallery_images[index]):
            raise StaticReferenceHandoffError("P-item promotion source pixels differ from the fixed gallery")
    if encoded_digest.hexdigest().upper() != str(
        source["sanitized_icons_sha256"]
    ).upper():
        raise StaticReferenceHandoffError(
            "P-item sanitized gallery bytes differ from frozen production/source evidence"
        )
    rows_by_id = {
        int(row["id"]): row
        for row in catalog_rows
        if isinstance(row.get("id"), int)
        and not isinstance(row.get("id"), bool)
    }
    included = tuple(catalog["included_business_ids"])
    arena_stage_ids = tuple(
        sorted(
            business_id
            for business_id, row in rows_by_id.items()
            if row.get("mode") == "stage"
            and row.get("sourceType") in {"pIdol", "support"}
        )
    )
    declared_arena_stage_ids = catalog.get("arena_stage_business_ids")
    if (
        declared_arena_stage_ids is not None
        and tuple(declared_arena_stage_ids) != arena_stage_ids
    ):
        raise StaticReferenceHandoffError(
            "P-item arena-stage catalog inventory is stale"
        )
    source_ids = tuple(int(path.stem) for path in source_paths)
    if "retained_missing_business_ids" in catalog:
        validate_retained_p_item_pairs(
            catalog["retained_missing_business_ids"], stage_ids=arena_stage_ids, source_ids=source_ids,
            added=base["added_business_ids"], replaced=base["replaced_business_ids"], rows_by_id=rows_by_id,
        )
    elif declared_arena_stage_ids is not None and not set(arena_stage_ids).issubset(source_ids):
        raise StaticReferenceHandoffError(
            "P-item source gallery omits arena-stage catalog IDs"
        )
    if any(
        business_id not in rows_by_id
        or rows_by_id[business_id].get("mode") != "stage"
        or rows_by_id[business_id].get("sourceType") not in {"pIdol", "support"}
        for business_id in included
    ):
        raise StaticReferenceHandoffError("P-item included catalog rows do not satisfy the stage contract")
    excluded_rows = catalog.get("excluded_current_rows")
    if not isinstance(excluded_rows, list):
        raise StaticReferenceHandoffError("P-item excluded catalog rows are invalid")
    for declaration in excluded_rows:
        if not isinstance(declaration, Mapping):
            raise StaticReferenceHandoffError("P-item excluded catalog row is invalid")
        business_id = declaration.get("business_id")
        row = rows_by_id.get(business_id)
        if (
            row is None
            or declaration.get("mode") != row.get("mode")
            or declaration.get("name") != row.get("name")
            or declaration.get("source_type") != row.get("sourceType")
            or not isinstance(declaration.get("reason"), str)
            or not declaration["reason"]
        ):
            raise StaticReferenceHandoffError("P-item excluded catalog declaration is stale")

    result = {
        "base_gallery_sha256": str(base["sha256"]).upper(),
        "catalog_git_blob_sha1": str(catalog["p_items_git_blob_sha1"]).upper(),
        "catalog_sha256": str(catalog["p_items_sha256"]).upper(),
        ("derived_reference_count" if production_source_evidence.get("schema_version") == 4 else "user_provided_ui_reference_count" if production_source_evidence.get("schema_version") == 5 else "published_ui_reference_count" if production_source_evidence.get("schema_version") == 3 else "official_reference_count"): len(included),
        "production_source_evidence_sha256": hashlib.sha256(
            canonical_json_bytes(production_source_evidence)
        ).hexdigest().upper(),
        "source_icon_count": len(source_paths),
        "source_icons_sha256": str(source["source_icons_sha256"]).upper(),
        "source_pixel_match_count": len(source_paths),
    }
    if production_source_evidence.get("schema_version") == 4:
        if derived_overlay is None or scoped_report is None:
            raise StaticReferenceHandoffError("P-item derived promotion requires overlay and private scoped qualification report")
        frozen_source = production_source_evidence[derived_source.SOURCE_KEY]
        try:
            actual_source = derived_source.build_derived_source(
                base_gallery_path=base_gallery_path, catalog_path=catalog_path,
                overlay_path=derived_overlay, source_dir=source_dir, candidate_root=gallery_path.parent,
                qualification_report=scoped_report, runtime_contract=P_ITEM_RUNTIME_CONTRACT,
                catalog_production_deployment=frozen_source["catalog_production_deployment"],
            )
        except (derived_source.DerivedSourceError, OSError, ValueError) as error:
            raise StaticReferenceHandoffError("P-item derived source/scoped qualification replay failed") from error
        if actual_source != frozen_source:
            raise StaticReferenceHandoffError("P-item derived replay differs from frozen source/qualification evidence")
        result["derived_reference_count"] = len(actual_source["references"])
        result["scoped_qualification"] = actual_source["qualification"]
    return result


def evaluate_component(
    component: str,
    component_root: Path,
    manifest: Mapping[str, Any],
    *,
    base_gallery_path: Path | None = None,
    require_base_bytes: bool = False,
) -> tuple[str, dict[str, Any]]:
    root = component_root.resolve()
    gallery_path, gallery_sha256 = _component_asset(root, manifest, component)
    if component == "arena_cost_reference":
        validation = _evaluate_cost(root, manifest, gallery_path)
    elif component == "p_item_reference":
        validation = _evaluate_p_item(
            root,
            manifest,
            gallery_path,
            base_gallery_path=base_gallery_path,
            require_base_bytes=require_base_bytes,
        )
    else:  # Defensive; _component_asset has already checked this.
        raise StaticReferenceHandoffError(f"unsupported component: {component}")
    return gallery_sha256, validation


def promote_component(
    component: str,
    candidate_root: Path,
    output_dir: Path,
    *,
    base_gallery_path: Path | None = None,
    cost_catalog_dir: Path | None = None,
    cost_replay_paths: tuple[Path, ...] = (),
    p_item_source_dir: Path | None = None,
    p_item_catalog_path: Path | None = None,
    p_item_production_source_evidence_path: Path | None = None,
    p_item_original_root: Path | None = None,
    p_item_derived_overlay: Path | None = None,
    p_item_scoped_report: Path | None = None,
) -> dict[str, Any]:
    """Evaluate one candidate and atomically create its promoted directory."""

    production_source_evidence: dict[str, Any] | None = None
    if component == "p_item_reference":
        if (
            base_gallery_path is None
            or p_item_source_dir is None
            or p_item_catalog_path is None
            or p_item_production_source_evidence_path is None
        ):
            raise StaticReferenceHandoffError(
                "P-item promotion requires immutable base, source, catalog, and frozen production/source evidence inputs"
            )
        production_source_evidence = _load_p_item_production_source_evidence(
            p_item_production_source_evidence_path
        )
    candidate_root = candidate_root.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise StaticReferenceHandoffError(f"promoted output directory already exists: {output_dir}")
    _require_file_inventory(component, candidate_root, promoted=False)
    manifest_path = candidate_root / "manifest.json"
    manifest = _load_object(manifest_path, label="candidate manifest")
    if manifest_path.read_bytes() != canonical_json_bytes(manifest):
        raise StaticReferenceHandoffError("candidate manifest does not use the builder canonical-LF byte contract")
    candidate = _candidate_manifest(component, manifest)
    if component == "p_item_reference":
        assert production_source_evidence is not None
        _validate_p_item_candidate_source_evidence(
            candidate,
            production_source_evidence,
        )
    gallery_path, gallery_sha256 = _component_asset(candidate_root, candidate, component)
    _, validation = evaluate_component(
        component,
        candidate_root,
        candidate,
        base_gallery_path=base_gallery_path,
        require_base_bytes=True,
    )
    promotion_evidence: dict[str, Any]
    if component == "arena_cost_reference":
        if cost_catalog_dir is None:
            raise StaticReferenceHandoffError("arena cost promotion requires the authoritative catalog directory")
        try:
            production_gallery = GenericCostReferenceGallery.load(candidate_root)
        except (GenericCostReferenceError, OSError, KeyError, TypeError, ValueError) as error:
            raise StaticReferenceHandoffError("arena cost gallery cannot be loaded by the production consumer") from error
        promotion_evidence = _evaluate_cost_external_evidence(
            production_gallery,
            catalog_dir=cost_catalog_dir,
            replay_paths=cost_replay_paths,
            expected_catalog_file_set_sha256=str(candidate["source"]["catalog_file_set_sha256"]),
        )
    elif component == "p_item_reference":
        assert base_gallery_path is not None
        assert p_item_source_dir is not None
        assert p_item_catalog_path is not None
        assert production_source_evidence is not None
        promotion_evidence = _evaluate_p_item_external_evidence(
            gallery_path,
            base_gallery_path=base_gallery_path,
            source_dir=p_item_source_dir,
            catalog_path=p_item_catalog_path,
            production_source_evidence=production_source_evidence,
            original_root=p_item_original_root,
            derived_overlay=p_item_derived_overlay,
            scoped_report=p_item_scoped_report,
        )
    else:  # Defensive; evaluate_component already rejected this.
        raise StaticReferenceHandoffError(f"unsupported component: {component}")
    candidate_sha256 = hashlib.sha256(canonical_json_bytes(candidate)).hexdigest().upper()
    report = {
        "artifact": {
            "path": gallery_path.name,
            "sha256": gallery_sha256,
        },
        "candidate_manifest_sha256": candidate_sha256,
        "component": component,
        "privacy": "PUBLIC_SAFE_AGGREGATE_ONLY",
        "promotion_evidence": promotion_evidence,
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "tool_contract": PROMOTION_TOOL_CONTRACT,
        "validation": validation,
    }
    contract = _contract(component)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_dir.with_name(
        f".{output_dir.name}-{secrets.token_hex(8)}.tmp"
    )
    temporary.mkdir()
    try:
        copied_gallery = temporary / gallery_path.name
        shutil.copyfile(gallery_path, copied_gallery)
        if sha256_file(copied_gallery) != gallery_sha256:
            raise StaticReferenceHandoffError("promoted gallery differs from the evaluated candidate")
        report_path = temporary / REPORT_NAME
        report_path.write_bytes(canonical_json_bytes(report))
        promoted = copy.deepcopy(candidate)
        promoted["evaluation"] = {
            "path": REPORT_NAME,
            "sha256": sha256_file(report_path),
            "status": "PASS",
            "tool_contract": PROMOTION_TOOL_CONTRACT,
        }
        promoted["production_handoff"] = {
            "reason": _promoted_reason(component, candidate),
            "status": PROMOTED_STATUS,
        }
        (temporary / "manifest.json").write_bytes(canonical_json_bytes(promoted))
        os.replace(temporary, output_dir)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return promoted


def _cost_catalog_contract_from_gallery(component_root: Path) -> str:
    try:
        gallery = GenericCostReferenceGallery.load(component_root)
    except (GenericCostReferenceError, OSError, KeyError, TypeError, ValueError) as error:
        raise StaticReferenceHandoffError("arena cost catalog contract cannot be reconstructed") from error
    rows = [
        {
            "business_id": int(card_id),
            "descriptor": [str(kind), int(base_value)],
            "hypotheses": [int(base_value), max(0, int(base_value) - 2)],
        }
        for card_id, kind, base_value in zip(
            gallery.generic_card_ids,
            gallery.cost_kinds,
            gallery.base_values,
            strict=True,
        )
    ]
    return hashlib.sha256(canonical_json_bytes({"generic_cost_rows": rows})).hexdigest().upper()


def _expected_promotion_evidence(
    component: str,
    component_root: Path,
    manifest: Mapping[str, Any],
    validation: Mapping[str, Any],
    *,
    p_item_production_source_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if component == "arena_cost_reference":
        return {
            "catalog_contract_sha256": _cost_catalog_contract_from_gallery(component_root),
            "catalog_file_set_sha256": str(manifest["source"]["catalog_file_set_sha256"]).upper(),
            "descriptor_fixture_set_sha256": COST_REPLAY_SET_SHA256,
            "descriptor_replay": {
                "expanded_positive_cases": 98,
                "family_count": 3,
                "frame_count": 14,
                "stable_family_card_cases": 21,
                "zero_capable_business_ids": [159, 161, 389, 393, 423, 587, 617],
            },
            "generic_card_count": validation["generic_card_count"],
            "negative_perturbation": {
                "fixed_two_rejection_cases": 77,
                "invalid_topology_rejection_cases": 21,
                "zero_fail_closed_cases": 14,
                "zero_measured_acceptance_cases": 217,
                "zero_total_cases": 231,
            },
        }
    if component == "p_item_reference":
        if p_item_production_source_evidence is None:
            raise StaticReferenceHandoffError(
                "P-item release validation requires frozen production/source evidence"
            )
        source = manifest["source"]
        provenance = source["extension_provenance"]
        catalog = provenance["catalog"]
        published = provenance.get("schema_version") in {4, 6}
        derived = provenance.get("schema_version") == 5
        official = provenance[_p_item_source_key(provenance.get("schema_version"), provenance=True)]
        count = validation["business_id_count"]
        result = {
            "base_gallery_sha256": str(provenance["base_gallery"]["sha256"]).upper(),
            "catalog_git_blob_sha1": str(catalog["p_items_git_blob_sha1"]).upper(),
            "catalog_sha256": str(catalog["p_items_sha256"]).upper(),
            ("derived_reference_count" if derived else "user_provided_ui_reference_count" if provenance.get("schema_version") == 6 else "published_ui_reference_count" if published else "official_reference_count"): len(official["references"]),
            "production_source_evidence_sha256": hashlib.sha256(
                canonical_json_bytes(p_item_production_source_evidence)
            ).hexdigest().upper(),
            "source_icon_count": count,
            "source_icons_sha256": str(source["source_icons_sha256"]).upper(),
            "source_pixel_match_count": count,
        }
        if derived:
            result["scoped_qualification"] = official["qualification"]
        return result
    raise StaticReferenceHandoffError(f"unsupported component: {component}")


def is_released914_placeholder_component(manifest: Mapping[str, Any]) -> bool:
    """Select the explicit 914/922 delivery, never infer a base from a directory."""
    return manifest.get("runtime", {}).get("temporary_placeholder_business_ids") == list(range(915, 923))


def is_released928_placeholder_component(manifest: Mapping[str, Any]) -> bool:
    """Select the B20/932 delivery; its source and prefix are checked separately."""
    ids = manifest.get("runtime", {}).get("temporary_placeholder_business_ids")
    return ids == [929, 930, 931, 932] and all(type(value) is int for value in ids)


def validate_temporary_placeholder_component(
    component_root: Path,
    manifest: Mapping[str, Any],
    *,
    classification_path: Path,
    preserved_classification_path: Path,
    catalog_path: Path,
    arena_component_root: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Validate the authorized inactive extension and return its unchanged base.

    This is deliberately separate from promotion: the caller must apply the
    existing release/source checks to the returned base. The 914 and B20 bases
    are verified enabled prefixes of the root NPZ. The B20 badge additionally
    retains the verified all-enabled mask and the old schema-1 evaluation.
    Disabled rows complete catalog coverage without recognition acceptance.
    """

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise StaticReferenceHandoffError(f"temporary placeholder {message}")

    def inside(root: Path, relative: object) -> Path:
        require(isinstance(relative, str) and bool(relative), "asset path is invalid")
        path = Path(relative)
        require(not path.is_absolute(), "asset path must be relative")
        resolved = (root / path).resolve()
        require(resolved.is_relative_to(root.resolve()), "asset path escapes component")
        require(resolved.is_file(), "asset is missing")
        return resolved

    def arrays(root: Path, value: Mapping[str, Any]) -> dict[str, Any]:
        info = value["gallery"]
        path = inside(root, info["path"])
        require(sha256_file(path).upper() == str(info["sha256"]).upper(), "gallery hash mismatch")
        with np.load(path, allow_pickle=False) as payload:
            return {key: payload[key] for key in payload.files}

    def validate_complete_910_base(root: Path, value: Mapping[str, Any], payload: dict[str, Any], *, inline: bool = False, b20: bool = False) -> None:
        def complete_files(directory: Path, item: Mapping[str, Any], values: dict[str, Any], *, inline: bool = False, model_root: Path | None = None) -> None:
            if "embeddings" in values:
                model = item["model"]
                require(sha256_file(inside(model_root or directory, model["path"])).upper() == str(model["sha256"]).upper(), "910 base encoder bytes changed")
                table = item["gallery"]
                if inline:
                    # The schema-1 table, like its NPZ, is an exact enabled prefix.
                    data = (json.dumps(values["class_names"].tolist(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                    digests = {hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest().upper()}
                    if b20:
                        digests.add(hashlib.sha256(data).hexdigest().upper())
                    require(str(table["class_table_sha256"]).upper() in digests, "enabled prefix class table bytes changed")
                else:
                    class_path = inside(directory, table["class_table_path"])
                    require(sha256_file(class_path).upper() == str(table["class_table_sha256"]).upper(), "910 base class table bytes changed")
                    require(json.loads(class_path.read_text(encoding="utf-8-sig")) == values["class_names"].tolist(), "910 base class table order changed")
            else:
                evaluation = item["evaluation"]
                report_path = inside(directory, evaluation["path"])
                require(evaluation.get("status") == "PASS" and sha256_file(report_path).upper() == str(evaluation["sha256"]).upper(), "910 base evaluation bytes changed")
                require(_load_object(report_path, label="910 base evaluation").get("status") == "PASS", "910 base evaluation did not pass")

        complete_files(root, value, payload, inline=inline)
        if value.get("component") != "arena_custom_card_embedding":
            return
        union = value["build"]
        require(union.get("tool_contract") == "task095-arena-full-ui-union-v1", "910 arena base must retain the full-UI union")
        nested_root = root / "preserved_base"
        nested_path = inside(nested_root, "manifest.json")
        require(sha256_file(nested_path).upper() == str(union["base_manifest_sha256"]).upper(), "910 nested manifest bytes changed")
        nested = _load_object(nested_path, label="910 arena raw base")
        require(type(nested.get("schema_version")) is int and nested["schema_version"] == 1 and nested.get("production_handoff", {}).get("status") in {"READY", PROMOTED_STATUS}, "910 nested base is not release-ready")
        require(nested.get("model") == value.get("model"), "910 nested encoder declaration changed")
        raw = arrays(nested_root, nested)
        keys = {"embeddings", "class_names", "card_ids", "visual_group_ids", "upgrade_counts", "upgrade_markers"}
        require(set(raw) == set(payload) == keys, "910 nested array inventory changed")
        require(str(nested["gallery"]["sha256"]).upper() == str(union["base_gallery_sha256"]).upper(), "910 nested gallery binding changed")
        complete_files(nested_root, nested, raw, model_root=root if b20 else None)
        count = len(raw["card_ids"])
        appended = union["appended_rows"]
        require(type(appended) is int and 0 < appended <= count and union["preserved_rows"] == count and len(payload["card_ids"]) == count + appended, "910 full-UI row counts changed")
        for key in keys:
            prefix = payload[key][:count]
            if key == "class_names":
                # The union widens Unicode storage for the _full_ui suffix.
                require(np.array_equal(prefix, raw[key]) and prefix.astype(raw[key].dtype).tobytes() == raw[key].tobytes(), "910 raw class names changed")
            else:
                require(prefix.dtype == raw[key].dtype and prefix.tobytes() == raw[key].tobytes(), f"910 raw {key} rows changed")
            if key != "embeddings":
                expected = raw[key][:appended]
                if key == "class_names":
                    expected = np.asarray([str(name) + "_full_ui" for name in expected])
                require(np.array_equal(payload[key][count:], expected), "910 frozen full-UI identities changed")

    def validate_b20_badge_base(root: Path, base: Mapping[str, Any], payload: dict[str, Any]) -> None:
        descriptor = base["build"]["inherited_validation"]
        inherited_path = inside(root, descriptor["manifest_path"])
        require(inherited_path == root / "inherited/manifest.json" and sha256_file(inherited_path).upper() == descriptor["manifest_sha256"],
                "B20 badge inherited manifest bytes changed")
        inherited = _load_object(inherited_path, label="B20 schema-1 badge")
        require(inherited["schema_version"] == 1 and inherited["component"] == base["component"]
                and inherited["gallery"]["sha256"] == descriptor["gallery_sha256"], "B20 badge inherited manifest binding differs")
        inherited_arrays = arrays(inherited_path.parent, inherited)
        require(set(inherited_arrays) == set(payload) and all(
            values.dtype == inherited_arrays[key].dtype and values.shape == inherited_arrays[key].shape
            and values.tobytes() == inherited_arrays[key].tobytes() for key, values in payload.items()
        ), "B20 badge inherited arrays changed")
        validate_complete_910_base(inherited_path.parent, inherited, inherited_arrays)
        report = inherited["evaluation"]
        require(sha256_file(inside(root, report["path"])).upper() == report["sha256"], "B20 badge evaluation mirror changed")

    try:
        root = component_root.resolve()
        require(type(manifest.get("schema_version")) is int and manifest["schema_version"] == 2, "schema must be 2")
        require(manifest.get("production_handoff") == {
            "status": TEMPORARY_PLACEHOLDER_STATUS,
            "reason": "user authorized inactive catalog placeholders; no new recognition or real-sample acceptance claimed",
        }, "handoff contract is invalid")
        released_914 = is_released914_placeholder_component(manifest)
        released_928 = is_released928_placeholder_component(manifest)
        inline = released_914 or released_928
        b20_masked_badge = released_928 and manifest.get("component") == "task410_arena_card_reference"
        base_root = root if inline else root / "preserved_base"
        base_path = inside(base_root, "inherited-manifest.json" if inline else "manifest.json")
        base = _load_object(base_path, label="temporary placeholder preserved base")
        require(type(base.get("schema_version")) is int and base["schema_version"] == (2 if b20_masked_badge else 1),
                "B20 badge base must retain schema 2" if b20_masked_badge else "base must retain the schema-1 release contract")
        require(base.get("production_handoff", {}).get("status") in {"READY", PROMOTED_STATUS}, "base is not release-ready")
        if b20_masked_badge:
            require(base.get("runtime", {}).get("temporary_placeholder_business_ids") == [], "B20 badge base must be all enabled")
        else:
            require("temporary_placeholder_business_ids" not in base.get("runtime", {}), "base already contains placeholders")
        build = manifest.get("build")
        require(isinstance(build, Mapping), "build metadata is invalid")
        new = arrays(root, manifest)
        if inline:
            approved = APPROVED_RELEASED_928_BASE_MANIFESTS if released_928 else APPROVED_RELEASED_914_BASE_MANIFESTS
            require(sha256_file(base_path).upper() == approved.get(manifest.get("component")),
                    "B20 base is not the approved source-bound delivery" if released_928 else "914 base is not the approved source-bound delivery")
            count = build.get("preserved_rows")
            require(type(count) is int and count > 0, "914 enabled prefix count is invalid")
            require("reference_enabled" in new, "914 enabled mask is missing")
            old = {key: value[:count] for key, value in new.items() if key != "reference_enabled"}
            replay = {**old, "reference_enabled": new["reference_enabled"][:count]} if b20_masked_badge else old
            encoded = io.BytesIO()
            np.savez_compressed(encoded, **replay)
            require(hashlib.sha256(encoded.getvalue()).hexdigest().upper() == str(base["gallery"]["sha256"]).upper(), "approved enabled prefix gallery bytes changed")
            if released_928:
                require(sha256_file(preserved_classification_path).upper() == APPROVED_RELEASED_928_CLASSIFICATION_SHA256, "B20 classification ancestor changed")
            else:
                require(sha256_file(preserved_classification_path).upper() == APPROVED_RELEASED_910_CLASSIFICATION_SHA256, "914 released classification ancestor changed")
            if b20_masked_badge:
                validate_b20_badge_base(base_root, base, old)
            else:
                validate_complete_910_base(base_root, base, old, inline=True, b20=released_928)
        else:
            old = arrays(base_root, base)
        embedding = "embeddings" in old
        keys = {"embeddings", "class_names", "card_ids", "visual_group_ids", "upgrade_counts", "upgrade_markers"} if embedding else {"business_ids", "visual_group_ids", "reference_names", "top_coarse", "green_masks"}
        require(set(old) == keys and set(new) == keys | {"reference_enabled"}, "array inventory is incompatible")
        id_key = "card_ids" if embedding else "business_ids"
        count = len(old[id_key])
        active_ids = set(map(int, old[id_key]))
        released_910 = active_ids == set(range(1, 911))
        require(not released_914 or active_ids == set(range(1, 915)), "914 enabled catalog coverage changed")
        active_business_count = 928 if released_928 else 914 if released_914 else 910 if released_910 else 888 if active_ids == set(range(1, 889)) else 886
        catalog_count = 932 if released_928 else 922 if released_914 or released_910 else 908
        real_card_update = active_business_count in {888, 910, 914, 928}
        placeholder_ids = tuple(range(active_business_count + 1, catalog_count + 1))
        placeholder_count = len(placeholder_ids)
        if released_910:
            require(
                sha256_file(base_path).upper() == APPROVED_RELEASED_910_BASE_MANIFESTS.get(manifest.get("component")),
                "active 910 base is not the approved source-bound delivery",
            )
            require(
                sha256_file(preserved_classification_path).upper() == APPROVED_RELEASED_910_CLASSIFICATION_SHA256,
                "active 910 classification is not the approved source-bound delivery",
            )
            validate_complete_910_base(base_root, base, old)
        elif real_card_update and not inline:
            require(
                sha256_file(base_path).upper() in (
                    APPROVED_REAL_CARD_BASE_MANIFESTS.get(manifest.get("component")),
                    APPROVED_REAL_CARD_UI_REFRESH_MANIFESTS.get(manifest.get("component")),
                ),
                "active real-card base is not the approved source-bound delivery",
            )
        expected_build = {
            "tool_contract": "task095-temporary-placeholder-append-v1",
            "mode": "GALLERY_ONLY_NO_TRAINING",
            "base_manifest_sha256": sha256_file(base_path).upper(),
            "base_gallery_sha256": str(base["gallery"]["sha256"]).upper(),
            "preserved_rows": count,
            "appended_rows": placeholder_count,
            "enabled_rows": count,
        }
        if not inline:
            expected_build["base_classification_sha256"] = sha256_file(preserved_classification_path).upper()
        if real_card_update:
            inherited_path = inside(root, "inherited-manifest.json")
            require(sha256_file(inherited_path).upper() == sha256_file(base_path).upper(), "inherited real-card evidence changed")
            active_prefix_binding = {
                "manifest_path": "inherited-manifest.json",
                "manifest_sha256": sha256_file(base_path).upper(),
                "gallery_sha256": str(base["gallery"]["sha256"]).upper(),
                "row_count": count,
                "scope": "enabled_original_rows_only",
                "array_relation": "EXACT_PREFIX",
            }
            if b20_masked_badge:
                expected_build["enabled_parent_validation"] = active_prefix_binding
                expected_build["inherited_validation"] = base["build"]["inherited_validation"]
            else:
                expected_build["inherited_validation"] = active_prefix_binding
        require(build == expected_build, "build/base binding is invalid")
        require(set(map(int, old[id_key])) == set(range(1, active_business_count + 1)), "base catalog coverage is invalid")
        for key in keys:
            require(new[key].dtype == old[key].dtype and new[key].shape == (count + placeholder_count, *old[key].shape[1:]), f"{key} array shape or dtype changed")
            require(new[key][:count].tobytes() == old[key].tobytes(), f"enabled {key} rows changed")
        flags = new["reference_enabled"]
        require(flags.dtype == np.bool_ and flags.shape == (count + placeholder_count,), "enabled mask must be a boolean row mask")
        require(flags[:count].all() and not flags[count:].any(), "only appended rows may be disabled")
        require(tuple(map(int, new[id_key][count:])) == placeholder_ids, "disabled IDs differ from the authorized range")
        groups = [f"provisional:{value - (value - placeholder_ids[0]) % 2}" for value in placeholder_ids]
        require(new["visual_group_ids"][count:].tolist() == groups, "disabled family mapping is invalid")
        require(not set(groups).intersection(map(str, old["visual_group_ids"])), "disabled and enabled families overlap")
        runtime = dict(base.get("runtime", {}))
        runtime.update(temporary_reference_rule_version=TEMPORARY_PLACEHOLDER_RULE, temporary_placeholder_business_ids=list(placeholder_ids))
        require(manifest.get("runtime") == runtime, "runtime thresholds or declaration changed")
        require(manifest.get("model") == base.get("model"), "encoder declaration changed")
        for key in set(base) - {"schema_version", "build", "gallery", "source", "runtime", "production_handoff", "promotion", "evaluation", "validation"}:
            require(manifest.get(key) == base[key], f"historical {key} metadata changed")
        require("promotion" not in manifest and "evaluation" not in manifest, "disabled rows cannot inherit promotion results")
        require(manifest.get("validation") == {
            "state": TEMPORARY_PLACEHOLDER_STATUS,
            "preserved_active_reference_rows": "ARRAY_PREFIX_IDENTICAL",
            "placeholder_recognition_acceptance": "NOT_APPLICABLE_DISABLED",
            "pending": ["verified_card_art_and_identities", "independent_live_recognition", "full_read_latency"],
        }, "validation status is invalid")
        source = manifest["source"]
        declaration = source["temporary_placeholders"]
        catalog = json.loads(catalog_path.read_text(encoding="utf-8-sig"))
        require(isinstance(catalog, list) and [row.get("id") for row in catalog] == list(range(1, catalog_count + 1)), "packaged catalog coverage differs")
        catalog_source = declaration["catalog"]
        require(isinstance(catalog_source, Mapping) and set(catalog_source) == {"repository", "revision", "sha256"}, "catalog source metadata is invalid")
        require(catalog_source["repository"] == "https://github.com/gakumas-tools/gakumas-tools" and _is_sha1(catalog_source["revision"]), "catalog source is not a fixed approved repository")
        if released_928:
            require(dict(catalog_source) == APPROVED_RELEASED_928_PLACEHOLDER_CATALOG, "B20 placeholder catalog source differs")
            canonical_catalog = json.dumps(catalog, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            require(hashlib.sha256(canonical_catalog).hexdigest().upper() == APPROVED_RELEASED_928_CATALOG_CONTENT_SHA256,
                    "B20 packed catalog content differs from the approved frozen source")
        elif released_914:
            # This immutable catalog is an identity/range anchor. Current official
            # production actions/costs are validated by the independent RIS gate.
            require(dict(catalog_source) == APPROVED_RELEASED_914_PLACEHOLDER_CATALOG, "914 placeholder identity source differs")
        elif released_910:
            require(dict(catalog_source) == APPROVED_RELEASED_910_PLACEHOLDER_CATALOG, "910 placeholder catalog is not the approved frozen source")
            canonical_catalog = json.dumps(
                catalog, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")
            require(
                hashlib.sha256(canonical_catalog).hexdigest().upper() in {
                    APPROVED_RELEASED_910_CATALOG_CONTENT_SHA256,
                    APPROVED_RELEASED_910_CORRECTED_CATALOG_CONTENT_SHA256,
                },
                "910 packaged catalog content differs from the approved frozen source",
            )
        else:
            require(str(catalog_source["sha256"]).upper() == sha256_file(catalog_path).upper(), "catalog bytes are not bound to the source")
        image_path = inside(root, declaration["image_path"])
        require(declaration["image_path"] == "temporary-card.png" and declaration["image_sha256"] == TEMPORARY_PLACEHOLDER_IMAGE_SHA256, "neutral artwork source is invalid")
        require(sha256_file(image_path).upper() == TEMPORARY_PLACEHOLDER_IMAGE_SHA256, "neutral artwork bytes changed")
        with Image.open(image_path) as image:
            require(image.mode == "RGB" and image.size == (130, 130) and not image.info, "neutral artwork format is invalid")
            pixels = np.asarray(image).copy()
        references = [{"business_id": row["id"], "name": row["name"], "upgraded": row["upgraded"], "visual_group_id": group, "reference_enabled": False} for row, group in zip(catalog[active_business_count:], groups, strict=True)]
        require(declaration == {
            "status": TEMPORARY_PLACEHOLDER_STATUS,
            "source_kind": "USER_AUTHORIZED_NEUTRAL_PLACEHOLDER_ART",
            "historical_provenance_scope": "inherited enabled rows only",
            "catalog": catalog_source,
            "image_path": "temporary-card.png",
            "image_sha256": TEMPORARY_PLACEHOLDER_IMAGE_SHA256,
            "business_ids": list(placeholder_ids),
            "references": references,
            "replacement_required": "replace placeholders with verified actual card art and matching source identities; rebuild and validate after release",
        }, "source references are inconsistent")
        inherited_domain = base.get("source", {}).get("source_domain")
        expected_source = dict(base.get("source", {}))
        if (released_910 or inline) and not embedding:
            require(arena_component_root is not None, "910 badge requires its current arena sibling")
            arena_root = arena_component_root.resolve()
            require(arena_root.parent == root.parent and arena_root != root, "910 badge arena must be an exact sibling")
            arena_path = inside(arena_root, "manifest.json")
            arena_manifest = _load_object(arena_path, label="910 badge arena sibling")
            require(arena_manifest.get("component") == "arena_custom_card_embedding", "910 badge sibling is not the arena component")
            # Preserve the badge's pinned formal parent and its raw lineage;
            # only the current source pointers follow the qualified schema-2 arena.
            validate_temporary_placeholder_component(
                arena_root, arena_manifest,
                classification_path=classification_path,
                preserved_classification_path=preserved_classification_path,
                catalog_path=catalog_path,
            )
            arena_gallery = inside(arena_root, arena_manifest["gallery"]["path"])
            require(expected_source.get("arena_component") == "arena_custom_card_embedding", "910 badge historical arena identity changed")
            expected_source.update(
                arena_component_manifest_sha256=sha256_file(arena_path).upper(),
                arena_gallery_sha256=sha256_file(arena_gallery).upper(),
            )
        all_ids = list(range(1, catalog_count + 1))
        expected_source.update(
            inherited_source_domain=inherited_domain,
            source_domain=(inherited_domain or "INHERITED_REFERENCES") + "_WITH_EXCLUDED_TEMPORARY_PLACEHOLDERS",
            business_card_ids=all_ids, business_card_id_count=catalog_count, business_card_id_min=1,
            business_card_id_max=catalog_count,
            business_card_id_set_sha256=hashlib.sha256(json.dumps(all_ids, separators=(",", ":")).encode("ascii")).hexdigest().upper(),
            temporary_placeholders=declaration,
        )
        if embedding:
            expected_source.update(image_class_count=count + placeholder_count, visual_identity_count=len(set(map(str, new["visual_group_ids"]))))
        else:
            expected_source["reference_file_count"] = count + placeholder_count
        require(dict(source) == expected_source, "historical source provenance changed")
        expected_gallery = dict(base["gallery"])
        gallery_path = inside(root, manifest["gallery"]["path"])
        expected_gallery.update(sha256=sha256_file(gallery_path).upper(), bytes=gallery_path.stat().st_size)
        if embedding:
            for root_path, value in ((base_root, base), (root, manifest)):
                model_path = inside(root_path, value["model"]["path"])
                require(sha256_file(model_path).upper() == str(value["model"]["sha256"]).upper(), "encoder bytes changed")
                if inline and value is base:
                    continue  # Exact inline class table was checked above.
                class_path = inside(root_path, value["gallery"]["class_table_path"])
                require(sha256_file(class_path).upper() == str(value["gallery"]["class_table_sha256"]).upper(), "class table hash changed")
                require(json.loads(class_path.read_text(encoding="utf-8-sig")) == (old if value is base else new)["class_names"].tolist(), "class table order changed")
            class_path = inside(root, manifest["gallery"]["class_table_path"])
            expected_gallery.update(class_table_sha256=sha256_file(class_path).upper(), class_table_bytes=class_path.stat().st_size)
            require(new["class_names"][count:].tolist() == [f"{value}_temp" for value in placeholder_ids], "disabled reference names are invalid")
            require(new["upgrade_counts"][count:].tolist() == [int(row["upgraded"]) for row in catalog[active_business_count:]], "disabled upgrade mapping changed")
            vectors = new["embeddings"][count:]
            require(np.isfinite(vectors).all() and np.array_equal(vectors, np.repeat(vectors[:1], placeholder_count, axis=0)) and abs(float(np.linalg.norm(vectors[0])) - 1) < 1e-3, "disabled neutral vectors are invalid")
            from agent.card_selection.embedding import extract_upgrade_marker
            expected_markers = np.repeat(extract_upgrade_marker(pixels)[None, :], placeholder_count, axis=0)
            require(np.array_equal(new["upgrade_markers"][count:], expected_markers), "disabled neutral markers changed")
        else:
            expected_gallery.update(business_card_id_count=catalog_count, visual_group_count=len(set(map(str, new["visual_group_ids"]))))
            require(new["reference_names"][count:].tolist() == [f"T{value:04d}" for value in placeholder_ids], "disabled reference names are invalid")
            normalized = cv2.resize(pixels[:, :, ::-1], (96, 96), interpolation=cv2.INTER_AREA)
            coarse = cv2.resize(normalized[:48], (16, 8), interpolation=cv2.INTER_AREA)
            require(np.array_equal(new["top_coarse"][count:], np.repeat(coarse[None, :], placeholder_count, axis=0)) and not new["green_masks"][count:].any(), "disabled neutral card pixels changed")
        require(manifest["gallery"] == expected_gallery, "gallery metadata is inconsistent")
        classification = _load_object(classification_path, label="temporary placeholder classification")
        previous = _load_object(preserved_classification_path, label="preserved skill classification")
        if released_914:
            require(sha256_file(classification_path).upper() == APPROVED_RELEASED_914_CLASSIFICATION_SHA256, "914 classification is not the approved source-bound delivery")
            require(classification["cards"][:910] == previous["cards"], "released real classification records changed")
            # Previously approved identities keep their historical normalization;
            # only the newly delivered range is compared with the current catalog.
            for row, record in zip(catalog[910:], classification["cards"][910:], strict=True):
                require(record["name"] == row["name"] and record["upgraded"] is row["upgraded"] and record["plan"] == row["plan"] and record["rarity"] == row["rarity"], "914 classification identity differs from current catalog")
            # The approved 914 source declares this inline active prefix; it is
            # not the stale 910 table still retained in the legacy directory.
            previous = copy.deepcopy(classification)
            previous["cards"] = previous["cards"][:914]
            previous["sources"].pop("temporary_placeholder_catalog")
        require(classification.get("status") == TEMPORARY_PLACEHOLDER_STATUS and classification.get("runtime_filtering_enabled") is False, "classification status changed")
        require(len(previous["cards"]) == active_business_count and classification["cards"][:active_business_count] == previous["cards"], "previous classification records changed")
        if released_928:
            require(canonical_json_bytes({"cards": classification["cards"][:active_business_count]})
                    == canonical_json_bytes({"cards": previous["cards"]}), "B20 classification row types changed")
        if real_card_update:
            if not released_910 and not inline:
                rows = json.dumps(previous["cards"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                require(hashlib.sha256(rows).hexdigest().upper() == APPROVED_REAL_CARD_CLASSIFICATION_ROWS_SHA256, "real-card classification differs from the approved source identities")
            require(all("temporary_placeholder" not in row["source"] for row in previous["cards"]), "active classification still declares an inactive placeholder")
        require([row["business_id"] for row in classification["cards"]] == all_ids, "classification coverage differs")
        require(classification.get("sources", {}).get("temporary_placeholder_catalog") == catalog_source, "classification catalog binding differs")
        require(classification["sources"] == {**previous["sources"], "temporary_placeholder_catalog": catalog_source}, "historical classification sources changed")
        for key in set(previous) - {"cards", "revision", "status", "sources", "indexes", "counts", "gallery_coverage"}:
            require(classification.get(key) == previous[key], f"historical classification {key} changed")
        require(classification.get("revision") == f"task095-temporary-placeholder-{catalog_count}-v1", "classification revision is invalid")
        component_name = {
            "128-dimensional card-art embedding retrieval": "skill-base",
            "arena_custom_card_embedding": "skill-arena",
            "task410_arena_card_reference": "badge-reference",
        }.get(manifest.get("component"))
        require(component_name is not None, "component identity is unsupported")
        coverage = classification.get("gallery_coverage")
        require(isinstance(coverage, list) and len(coverage) == 3 and {row.get("component") for row in coverage} == {"skill-base", "skill-arena", "badge-reference"}, "classification component coverage is invalid")
        own_coverage = next(row for row in coverage if row["component"] == component_name)
        require(own_coverage == {
            "component": component_name,
            "manifest_sha256": sha256_file(root / "manifest.json").upper(),
            "gallery_sha256": str(manifest["gallery"]["sha256"]).upper(),
            "row_count": count + placeholder_count,
            "business_id_count": catalog_count,
            "enabled_business_id_count": active_business_count,
            "temporary_placeholder_business_id_count": placeholder_count,
            "join_key": "business_id",
        }, "classification component hashes or counts differ")
        for row, record, reference in zip(catalog[active_business_count:], classification["cards"][active_business_count:], references, strict=True):
            detail = record["source"]["temporary_placeholder"]
            require(record["name"] == row["name"] and record["upgraded"] is row["upgraded"] and record["plan"] == row["plan"] and record["rarity"] == row["rarity"], "classification identity differs from catalog")
            expected_kind = "other" if row["rarity"] == "L" else "p_idol" if row["sourceType"] == "pIdol" else "support" if row["sourceType"] == "support" else "basic" if "基本" in row["name"] else "other"
            require(record["kind"] == expected_kind and record["source"]["catalog_source_type"] == row["sourceType"], "classification source facets differ")
            require(record["source"].get("catalog_p_idol_id") == (row.get("pIdolId") or None) and record["source"].get("catalog_rarity") == row["rarity"] and record["source"].get("card_type") == row["type"], "classification catalog fields differ")
            require(detail.get("status") == TEMPORARY_PLACEHOLDER_STATUS and detail.get("reference_enabled") is False and detail.get("rule_version") == TEMPORARY_PLACEHOLDER_RULE and detail.get("provisional_family_id") == reference["visual_group_id"] and detail.get("image_sha256") == TEMPORARY_PLACEHOLDER_IMAGE_SHA256 and detail.get("catalog") == catalog_source, "classification placeholder declaration differs")
            require(detail.get("gameplay_effects_status") == "NOT_VALIDATED_BY_PLACEHOLDER_UPDATE", "disabled references cannot certify gameplay effects")
            origin_fields = ("originIdolCardId", "originSupportCardId", "originPrimaStellaIdolCardId", "originCharacterId")
            if detail.get("official_identity_status") == "UNKNOWN_PENDING":
                require(record.get("internal_id") is None and record.get("asset_id") is None and record["source"].get("official_plan") is None and record["source"].get("official_rarity") is None and detail.get("decoded_master_sha256") is None and all(record["source"].get(key) is None for key in origin_fields), "unknown placeholder forged an official identity")
            else:
                # Only this frozen batch's already decoded pair has an official
                # identity. A claimed digest must not turn preview labels into
                # decoded fields, and none of these fields prove image identity.
                require(row["id"] in {887, 888} and detail.get("official_identity_status") == "FROZEN_DECODED_MASTER" and detail.get("decoded_master_sha256") == "FA18BCADC4D8E12BE21B71B29CBB75ADFA35B1009E0DEC045C0C9072C2D32AAE" and record.get("internal_id") == "p_card-02-ido-3_248" and record.get("asset_id") == "img_general_skillcard_ido-3_248" and record["source"].get("official_plan") == "ProducePlanType_Plan2" and record["source"].get("official_rarity") == "ProduceCardRarity_Ssr" and tuple(record["source"].get(key) for key in origin_fields) == ("i_card-hski-3-022", "", "", ""), "placeholder official identity provenance is invalid")
        expected_indexes = {facet: {value: [row["business_id"] for row in classification["cards"] if row[facet] == value] for value in values} for facet, values in previous["facets"].items()}
        require(classification.get("facets") == previous["facets"] and classification.get("indexes") == expected_indexes and classification.get("counts") == {facet: {value: len(ids) for value, ids in values.items()} for facet, values in expected_indexes.items()}, "classification indexes differ")
        return base_root, base
    except StaticReferenceHandoffError:
        raise
    except (OSError, EOFError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise StaticReferenceHandoffError("temporary placeholder contract is incomplete or invalid") from error


def validate_promoted_component(
    component: str,
    component_root: Path,
    manifest: Mapping[str, Any],
    *,
    cost_catalog_dir: Path | None = None,
    p_item_production_source_evidence_path: Path | None = None,
) -> None:
    """Recompute every packaged proof required by the release boundary."""

    root = component_root.resolve()
    contract = _contract(component)
    production_source_evidence: dict[str, Any] | None = None
    if component == "p_item_reference":
        if p_item_production_source_evidence_path is None:
            raise StaticReferenceHandoffError(
                "P-item release validation requires frozen production/source evidence"
            )
        production_source_evidence = _load_p_item_production_source_evidence(
            p_item_production_source_evidence_path
        )
        _validate_p_item_candidate_source_evidence(
            manifest,
            production_source_evidence,
        )
    _require_file_inventory(component, root, promoted=True)
    manifest_path = root / "manifest.json"
    if manifest_path.read_bytes() != canonical_json_bytes(dict(manifest)):
        raise StaticReferenceHandoffError(f"{component} promoted manifest is not canonical LF JSON")
    build = manifest.get("build")
    handoff = manifest.get("production_handoff")
    evaluation = manifest.get("evaluation")
    if (
        not isinstance(build, Mapping)
        or build
        != {
            "deterministic_output": "NPZ_AND_CANONICAL_LF_JSON",
            "tool_contract": _build_contract(component, manifest),
        }
        or not isinstance(handoff, Mapping)
        or handoff != {"reason": _promoted_reason(component, manifest), "status": PROMOTED_STATUS}
        or not isinstance(evaluation, Mapping)
        or evaluation.get("status") != "PASS"
        or evaluation.get("tool_contract") != PROMOTION_TOOL_CONTRACT
        or evaluation.get("path") != REPORT_NAME
        or set(evaluation) != {"path", "sha256", "status", "tool_contract"}
        or not _is_sha256(evaluation.get("sha256"))
    ):
        raise StaticReferenceHandoffError(f"{component} was not emitted by the static-reference promotion contract")
    report_path = root / REPORT_NAME
    if not report_path.is_file() or sha256_file(report_path).casefold() != str(evaluation["sha256"]).casefold():
        raise StaticReferenceHandoffError(f"{component} evaluation report hash mismatch")
    report = _load_object(report_path, label=f"{component} evaluation report")
    if report_path.read_bytes() != canonical_json_bytes(report):
        raise StaticReferenceHandoffError(f"{component} evaluation report is not canonical LF JSON")
    candidate_manifest_sha256 = report.get("candidate_manifest_sha256")
    if not _is_sha256(candidate_manifest_sha256):
        raise StaticReferenceHandoffError(f"{component} candidate manifest SHA-256 is invalid")
    gallery_sha256, validation = evaluate_component(component, root, manifest)
    if component == "arena_cost_reference":
        if cost_catalog_dir is None:
            raise StaticReferenceHandoffError(
                "arena cost release validation requires the packaged RIS catalog"
            )
        try:
            gallery = GenericCostReferenceGallery.load(root)
        except (
            GenericCostReferenceError,
            OSError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise StaticReferenceHandoffError(
                "arena cost gallery cannot be loaded for catalog validation"
            ) from error
        packaged_catalog = _load_cost_catalog_contract(
            cost_catalog_dir,
            gallery,
            expected_file_set_sha256=None,
        )
        if (
            packaged_catalog["catalog_contract_sha256"]
            != _cost_catalog_contract_from_gallery(root)
            or packaged_catalog["generic_card_count"]
            != validation["generic_card_count"]
        ):
            raise StaticReferenceHandoffError(
                "arena cost packaged RIS catalog contract is incompatible"
            )
    expected_report = {
        "artifact": {
            "path": _component_asset(root, manifest, component)[0].name,
            "sha256": gallery_sha256,
        },
        "candidate_manifest_sha256": candidate_manifest_sha256,
        "component": component,
        "privacy": "PUBLIC_SAFE_AGGREGATE_ONLY",
        "promotion_evidence": _expected_promotion_evidence(
            component,
            root,
            manifest,
            validation,
            p_item_production_source_evidence=production_source_evidence,
        ),
        "schema_version": SCHEMA_VERSION,
        "status": "PASS",
        "tool_contract": PROMOTION_TOOL_CONTRACT,
        "validation": validation,
    }
    if report != expected_report:
        raise StaticReferenceHandoffError(f"{component} evaluation report content is stale or incomplete")
    candidate = copy.deepcopy(dict(manifest))
    candidate.pop("evaluation", None)
    candidate["production_handoff"] = {
        "reason": contract["candidate_reason"],
        "status": PENDING_STATUS,
    }
    candidate = _candidate_manifest(component, candidate)
    candidate_sha256 = hashlib.sha256(canonical_json_bytes(candidate)).hexdigest().upper()
    if candidate_sha256.casefold() != str(candidate_manifest_sha256).casefold():
        raise StaticReferenceHandoffError(f"{component} evaluation report is stale for the promoted manifest")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=sorted(COMPONENT_CONTRACTS), required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--base-gallery",
        type=Path,
        help="Immutable parent P-item NPZ required for an extension lineage",
    )
    parser.add_argument(
        "--cost-catalog-dir",
        type=Path,
        help="Directory containing authoritative skill_cards/customizations JSON",
    )
    parser.add_argument(
        "--cost-replay",
        type=Path,
        action="append",
        default=[],
        help="Fixed public cost descriptor replay; pass all three files",
    )
    parser.add_argument(
        "--p-item-source-dir",
        type=Path,
        help="Builder-bound numeric PNG source directory for P-item promotion",
    )
    parser.add_argument(
        "--p-item-catalog",
        type=Path,
        help="Builder-bound authoritative p_items.json for P-item promotion",
    )
    parser.add_argument(
        "--p-item-production-source-evidence",
        type=Path,
        help="Frozen allowlisted production/source evidence for P-item promotion",
    )
    parser.add_argument(
        "--p-item-original-root",
        type=Path,
        help="Frozen original published images required to replay P-item crops at promotion",
    )
    parser.add_argument("--p-item-derived-overlay", type=Path)
    parser.add_argument("--p-item-scoped-report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    promoted = promote_component(
        args.component,
        args.candidate_root,
        args.output_dir,
        base_gallery_path=args.base_gallery,
        cost_catalog_dir=args.cost_catalog_dir,
        cost_replay_paths=tuple(args.cost_replay),
        p_item_source_dir=args.p_item_source_dir,
        p_item_catalog_path=args.p_item_catalog,
        p_item_production_source_evidence_path=(
            args.p_item_production_source_evidence
        ),
        p_item_original_root=args.p_item_original_root,
        p_item_derived_overlay=args.p_item_derived_overlay,
        p_item_scoped_report=args.p_item_scoped_report,
    )
    print(json.dumps(promoted, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
