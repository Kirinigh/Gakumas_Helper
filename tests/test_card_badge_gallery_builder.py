from __future__ import annotations

import sys
import json
import hashlib
import tempfile
import unittest
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, PngImagePlugin

from agent.arena_winrate.badge_reference import BadgeReferenceGallery

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "card-embedding" / "build_card_badge_gallery.py"
SPEC = importlib.util.spec_from_file_location("build_card_badge_gallery", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


class CardBadgeGalleryBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.base = self.root / "base"
        self.base.mkdir()
        self.base_gallery = self.base / "badge.npz"
        self.base_arrays = {
            "business_ids": np.asarray([1], dtype=np.int16),
            "visual_group_ids": np.asarray(["group-1"]),
            "reference_names": np.asarray(["1.png"]),
            "top_coarse": np.full((1, 8, 16, 3), 17, dtype=np.uint8),
            "green_masks": np.full((1, 96, 96), 1, dtype=np.uint8),
        }
        np.savez_compressed(self.base_gallery, **self.base_arrays)
        self._write_json(
            self.base / "manifest.json",
            {
                "schema_version": 1,
                "component": "arena_card_reference",
                "source": {"reference_set_sha256": "A" * 64},
                "gallery": {
                    "path": "badge.npz",
                    "sha256": _sha(self.base_gallery),
                    "business_card_id_count": 1,
                    "visual_group_count": 1,
                },
                "runtime": {
                    "maximum_coarse_error": 60.0,
                    "maximum_zero_coarse_error": 65.0,
                    "minimum_group_margin": 0.75,
                    "minimum_high_error_group_margin": 3.0,
                    "reference_rule_version": "task410-r10-card-identity-only-v1",
                },
                "production_handoff": {
                    "status": "READY_WITH_REAL_SAMPLES_PENDING"
                },
            },
        )
        self.arena = self.root / "arena"
        self.arena.mkdir()
        self.arena_gallery = self.arena / "arena.npz"
        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1", "2"]),
            visual_group_ids=np.asarray(["group-1", "group-2"]),
        )
        self._write_arena_manifest()
        self.extension = self.root / "extension"
        (self.extension / "icons").mkdir(parents=True)
        (self.extension / "art").mkdir()
        self.icon_path = self.extension / "icons" / "2.png"
        Image.new("RGB", (130, 130), (20, 180, 40)).save(self.icon_path)
        self.extension_manifest = self.extension / "dataset_manifest.json"
        self._write_extension_manifest()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def _write_json(path: Path, payload: object) -> None:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _write_arena_manifest(self) -> None:
        self._write_json(
            self.arena / "manifest.json",
            {
                "schema_version": 1,
                "component": "arena-card-fixture",
                "source": {"dataset_id": "fixture"},
                "production_handoff": {
                    "status": "READY_WITH_REAL_SAMPLES_PENDING"
                },
                "gallery": {
                    "path": "arena.npz",
                    "sha256": _sha(self.arena_gallery),
                },
            },
        )

    def _write_extension_manifest(self, business_id: int = 2) -> None:
        asset = f"asset-{business_id}"
        icon_path = self.extension / "icons" / f"{business_id}.png"
        if not icon_path.exists():
            Image.new("RGB", (130, 130), (20, 180, 40)).save(icon_path)
        self.icon_path = icon_path
        art_path = self.extension / "art" / f"{asset}.webp"
        Image.new("RGBA", (512, 512), (30, 60, 90, 255)).save(
            art_path,
            format="WEBP",
            lossless=True,
        )
        crosswalk_path = self.extension / "crosswalk.json"
        self._write_json(
            crosswalk_path,
            [
                {
                    "business_id": business_id,
                    "catalog_name": f"card-{business_id}",
                    "api_name": f"card-{business_id}",
                    "internal_id": f"internal-{business_id}",
                    "upgrade_count": 0,
                    "asset_id": asset,
                    "is_character_asset": False,
                    "asset_variants": [asset],
                }
            ],
        )
        self._write_json(
            self.extension_manifest,
            {
                "schema_version": 1,
                "dataset_id": "fixture-extension",
                "dataset_revision": "2",
                "source_domain": "OFFICIAL_RAW_CARD_ART",
                "scope": {"business_ids": [business_id]},
                "sources": {
                    "catalog": {
                        "repository": "https://example.invalid/catalog",
                        "commit": "B" * 40,
                        "license": "BSD-3-Clause",
                    },
                    "fixed_icons": {
                        "repository": "https://example.invalid/icons",
                        "commit": "C" * 40,
                        "license": "BSD-3-Clause",
                    },
                },
                "mapping": {
                    "crosswalk_path": "crosswalk.json",
                    "crosswalk_sha256": _sha(crosswalk_path),
                    "catalog_count": 1,
                    "decoded_master_count": 1,
                    "one_to_one_count": 1,
                },
                "art": {
                    "root": "art",
                    "count": 1,
                    "images": [
                        {
                            "asset_name": asset,
                            "path": art_path.name,
                            "sha256": _sha(art_path),
                        }
                    ],
                },
                "icons": {
                    "root": "icons",
                    "count": 1,
                    "images": [
                        {
                            "class_name": str(business_id),
                            "business_id": business_id,
                            "asset_variant": asset,
                            "path": icon_path.name,
                            "sha256": _sha(icon_path),
                        }
                    ],
                },
                "validation": {
                    "status": "CLEAR",
                    "expected_business_id_count": 1,
                    "missing_ids": [],
                    "surplus_classes": [],
                    "decode_failures": [],
                    "unexpected_cross_id_duplicate_groups": [],
                    "known_visual_ambiguities": [],
                },
            },
        )

    def _write_live_reference_manifest(
        self,
        *,
        samples: list[dict[str, object]] | None = None,
        rgb: tuple[int, int, int] = (200, 40, 60),
        dataset_revision: str = "1",
        hard_negative_business_ids: tuple[int, ...] = (2,),
        image_name: str = "private-capture.png",
        manifest_name: str = "live_reference_manifest.json",
    ) -> Path:
        live = self.root / "private-live"
        live.mkdir(exist_ok=True)
        image_path = live / image_name
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        image[:, :] = (5, 10, 15)
        image[8:24, 8:24] = rgb
        Image.fromarray(image, mode="RGB").save(image_path)
        if samples is None:
            samples = [
                {
                    "image_path": image_path.name,
                    "image_sha256": _sha(image_path),
                    "roi": [8, 8, 16, 16],
                    "expected_business_id": 1,
                    "expected_visual_group_id": "group-1",
                }
            ]
        manifest_path = live / manifest_name
        self._write_json(
            manifest_path,
            {
                "schema_version": 1,
                "dataset_id": "fixture-live-reference",
                "dataset_revision": dataset_revision,
                "source_kind": MODULE.LIVE_REFERENCE_SOURCE_KIND,
                "authorization": {
                    "status": MODULE.LIVE_REFERENCE_AUTHORIZATION_STATUS,
                    "raw_source_publication": MODULE.LIVE_REFERENCE_RAW_PUBLICATION,
                },
                "validation": {
                    "status": "CLEAR",
                    "identity_authority": MODULE.LIVE_REFERENCE_IDENTITY_AUTHORITY,
                    "same_card_binding": MODULE.LIVE_REFERENCE_SAME_CARD_BINDING,
                },
                "evaluation": {
                    "hard_negative_business_ids": list(
                        hard_negative_business_ids
                    ),
                },
                "samples": samples,
            },
        )
        return manifest_path

    def _bind_live_evaluation(self, component: Path, *, minimal: bool = False) -> None:
        manifest_path = component / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        last_update = manifest["source"]["live_reference_updates"][-1]
        prototype_count = last_update["added_reference_count"]
        reference_count = manifest["source"]["reference_file_count"]
        inherited_count = reference_count - prototype_count
        target_id = last_update["business_card_ids"][0]
        target_group = last_update["visual_group_ids"][0]
        hard_negative_ids = sorted(
            {
                business_id
                for update in manifest["source"]["live_reference_updates"]
                for business_id in update["hard_negative_business_ids"]
            }
        )
        hard_negative_id = hard_negative_ids[0]
        with np.load(component / manifest["gallery"]["path"], allow_pickle=False) as arrays:
            business_ids = list(map(int, arrays["business_ids"]))
            visual_groups = list(map(str, arrays["visual_group_ids"]))
        group_by_id = dict(zip(business_ids, visual_groups, strict=True))
        row_counts = {
            business_id: business_ids.count(business_id)
            for business_id in set(business_ids)
        }
        hard_negative_counts = {
            str(business_id): 1 for business_id in hard_negative_ids
        }
        confusion_ids = sorted({target_id, *hard_negative_ids})
        business_confusion = [
            {
                "expected_business_id": business_id,
                "predicted_business_id": business_id,
                "count": row_counts[business_id]
                + (1 if business_id in hard_negative_ids else 0),
            }
            for business_id in confusion_ids
        ]
        visual_confusion_counts: dict[str, int] = {}
        for row in business_confusion:
            group = group_by_id[row["expected_business_id"]]
            visual_confusion_counts[group] = (
                visual_confusion_counts.get(group, 0) + row["count"]
            )
        gates = {
            "append_only_five_array_prefix": {
                "status": "PASS",
                "inherited_row_count": inherited_count,
                "appended_prototype_count": prototype_count,
            },
            "authoritative_hard_negative_blind_test": {
                "status": "PASS",
                "sample_count": len(hard_negative_ids),
                "per_business_id_sample_count": hard_negative_counts,
                "wrong_business_id_count": 0,
                "wrong_visual_group_count": 0,
                "target_flip_count": 0,
                "low_confidence_count": 0,
            },
            "baseline_wrong_identity_reproduced": {
                "status": "PASS",
                "sample_count": prototype_count,
            },
            "candidate_live_target": {
                "status": "PASS",
                "sample_count": prototype_count,
                "wrong_business_id_count": 0,
                "wrong_visual_group_count": 0,
                "low_confidence_count": 0,
            },
            "fixed_geometry_stress": {
                "status": "PASS",
                "contract": (
                    "dx=-3..3;dy=-1..1;size_delta=0,2;exact_excluded"
                ),
                "sample_count": 41,
                "wrong_business_id_count": 0,
                "wrong_visual_group_count": 0,
                "low_confidence_count": 0,
            },
            "identity_sets_unchanged": {
                "status": "PASS",
                "business_id_count": manifest["gallery"][
                    "business_card_id_count"
                ],
                "visual_group_count": manifest["gallery"][
                    "visual_group_count"
                ],
            },
            "inherited_full_replay": {
                "status": "PASS",
                "sample_count": inherited_count,
                "candidate_changed_baseline_business_id_count": 0,
                "wrong_visual_group_count": 0,
            },
            "new_cross_group_exact_collision": {
                "status": "PASS",
                "collision_count": 0,
            },
            "sibling_reference_rows": {
                "status": "PASS",
                "row_counts": {},
            },
        }
        if minimal:
            gates = {
                gate: {"status": "PASS"}
                for gate in MODULE.LIVE_REFERENCE_REQUIRED_EVALUATION_GATES
            }
        report_path = component / "hard_negative_evaluation.json"
        self._write_json(
            report_path,
            {
                "schema_version": 1,
                "status": "PASS",
                "tool_contract": MODULE.LIVE_REFERENCE_EVALUATION_TOOL_CONTRACT,
                "components": {
                    "base": {
                        "manifest_sha256": manifest["source"][
                            "base_manifest_sha256"
                        ],
                        "gallery_sha256": "A" * 64,
                        "reference_row_count": inherited_count,
                    },
                    "candidate": {
                        "manifest_sha256": _sha(manifest_path),
                        "gallery_sha256": manifest["gallery"]["sha256"],
                        "reference_row_count": manifest["source"][
                            "reference_file_count"
                        ],
                    }
                },
                "authoritative_dataset": {
                    "dataset_id": "fixture-authoritative-cards",
                    "dataset_revision": "1",
                    "manifest_sha256": "B" * 64,
                    "source_domain": "FIXED_RENDERED_PNG",
                    "hard_negative_input": (
                        "AUTHORITATIVE_FIXED_RENDERED_ICON"
                    ),
                },
                "live_reference_batch": {
                    "dataset_id": last_update["dataset_id"],
                    "dataset_revision": last_update["dataset_revision"],
                    "prototype_count": prototype_count,
                    "raw_source_publication": "EXCLUDED",
                },
                "scope": {
                    "target_business_id": target_id,
                    "target_visual_group_id": target_group,
                    "sibling_business_ids": [],
                    "hard_negative_business_ids": hard_negative_ids,
                    "baseline_wrong_business_id": hard_negative_id,
                    "baseline_wrong_visual_group_id": group_by_id[hard_negative_id],
                    "affected_visual_group_ids": sorted(
                        {target_group, *(group_by_id[value] for value in hard_negative_ids)}
                    ),
                },
                "gates": gates,
                "confusion": {
                    "business_id_sparse": business_confusion,
                    "visual_group_sparse": [
                        {
                            "expected_visual_group_id": group,
                            "predicted_visual_group_id": group,
                            "count": count,
                        }
                        for group, count in sorted(visual_confusion_counts.items())
                    ],
                },
                "independent_live_holdout": "PENDING",
            },
        )
        manifest["evaluation"] = {
            "path": report_path.name,
            "sha256": _sha(report_path),
            "status": "PASS",
            "tool_contract": MODULE.LIVE_REFERENCE_EVALUATION_TOOL_CONTRACT,
        }
        manifest["production_handoff"] = {
            "status": "READY_WITH_REAL_SAMPLES_PENDING"
        }
        self._write_json(manifest_path, manifest)

    def test_appends_only_extension_rows_and_builds_deterministically(self) -> None:
        first = self.root / "first"
        second = self.root / "second"
        first_manifest = MODULE.build_badge_gallery(
            base_component_root=self.base,
            arena_component_root=self.arena,
            extension_manifest=self.extension_manifest,
            output_dir=first,
        )
        second_manifest = MODULE.build_badge_gallery(
            base_component_root=self.base,
            arena_component_root=self.arena,
            extension_manifest=self.extension_manifest,
            output_dir=second,
        )

        self.assertEqual(first_manifest, second_manifest)
        self.assertEqual(_sha(first / "badge.npz"), _sha(second / "badge.npz"))
        with np.load(first / "badge.npz", allow_pickle=False) as arrays:
            self.assertEqual(arrays["business_ids"].tolist(), [1, 2])
            self.assertEqual(arrays["visual_group_ids"].tolist(), ["group-1", "group-2"])
            for name, inherited in self.base_arrays.items():
                with self.subTest(array=name):
                    prefix = arrays[name][: len(inherited)]
                    self.assertEqual(prefix.dtype, inherited.dtype)
                    self.assertEqual(prefix.shape, inherited.shape)
                    self.assertEqual(prefix.tobytes(), inherited.tobytes())
        self.assertEqual(first_manifest["source"]["base_reference_file_count"], 1)
        self.assertEqual(first_manifest["source"]["added_reference_file_count"], 1)
        self.assertEqual(
            first_manifest["source"]["arena_gallery_sha256"],
            _sha(self.arena_gallery),
        )
        self.assertEqual(first_manifest["gallery"]["business_card_id_count"], 2)
        self.assertEqual(
            first_manifest["production_handoff"]["status"],
            "READY_WITH_REAL_SAMPLES_PENDING",
        )

    def _published_ui_extension(self) -> dict[str, object]:
        with Image.open(self.icon_path) as image:
            pixels = image.convert("RGB").tobytes()
        reference = {
            "business_id": 2,
            "capture_provenance": "UNKNOWN",
            "crop_box": [0, 0, 130, 130],
            "dimensions": [130, 130],
            "frozen_at": "2026-09-05",
            "kind": "skill_card",
            "name": "card-2",
            "original_dimensions": [130, 130],
            "original_file": "panel.png",
            "original_sha256": _sha(self.icon_path),
            "original_size": self.icon_path.stat().st_size,
            "original_url": "https://example.org/panel.png",
            "page_url": "https://example.org/published-cards",
            "png_sha256": _sha(self.icon_path),
            "publisher": "Third-party test publisher",
            "resampling": "PILLOW_BICUBIC",
            "rgb_pixel_sha256": hashlib.sha256(pixels).hexdigest().upper(),
            "size": self.icon_path.stat().st_size,
            "upgraded": False,
        }
        source = {
            "schema_version": 1,
            "source_type": "third_party_published_ui_crops",
            "references": {"2": reference},
        }
        payload = json.loads(self.extension_manifest.read_text(encoding="utf-8"))
        payload["sources"]["fixed_icons"] = source
        payload["sources"]["fixed_icon_provenance_sha256"] = "D" * 64
        self._write_json(self.extension_manifest, payload)
        return source

    def test_published_ui_extension_keeps_source_and_inherited_rows(self) -> None:
        expected = self._published_ui_extension()
        base_manifest = json.loads((self.base / "manifest.json").read_text(encoding="utf-8"))
        base_manifest["source"].update({
            "repository": "https://example.org/old-icons", "revision": "A" * 40, "license": "BSD-3-Clause",
        })
        self._write_json(self.base / "manifest.json", base_manifest)
        output = self.root / "published-ui"
        manifest = MODULE.build_badge_gallery(
            base_component_root=self.base,
            arena_component_root=self.arena,
            extension_manifest=self.extension_manifest,
            output_dir=output,
        )
        self.assertEqual(manifest["source"]["fixed_icons"], expected)
        self.assertEqual(manifest["source"]["fixed_icon_provenance_sha256"], "D" * 64)
        self.assertEqual(manifest["source"]["base_manifest_sha256"], _sha(self.base / "manifest.json"))
        for key in ("repository", "revision", "license"):
            self.assertNotIn(key, manifest["source"])
        with np.load(output / "badge.npz", allow_pickle=False) as arrays:
            for name, inherited in self.base_arrays.items():
                self.assertEqual(arrays[name][:len(inherited)].tobytes(), inherited.tobytes())

    def test_published_ui_extension_rejects_rebound_identity_or_pixels(self) -> None:
        for field, invalid_value in (("upgraded", True), ("rgb_pixel_sha256", "F" * 64)):
            with self.subTest(field=field):
                self._published_ui_extension()
                payload = json.loads(self.extension_manifest.read_text(encoding="utf-8"))
                payload["sources"]["fixed_icons"]["references"]["2"][field] = invalid_value
                self._write_json(self.extension_manifest, payload)
                output = self.root / f"blocked-published-{field}"
                with self.assertRaises(MODULE.BadgeGalleryBuildError):
                    MODULE.build_badge_gallery(
                        base_component_root=self.base,
                        arena_component_root=self.arena,
                        extension_manifest=self.extension_manifest,
                        output_dir=output,
                    )
                self.assertFalse(output.exists())

    def test_published_ui_extension_rejects_extra_source_fields(self) -> None:
        self._published_ui_extension()
        payload = json.loads(self.extension_manifest.read_text(encoding="utf-8"))
        payload["sources"]["fixed_icons"]["private_path"] = "private-capture.png"
        self._write_json(self.extension_manifest, payload)
        output = self.root / "blocked-extra-source-fields"
        with self.assertRaisesRegex(MODULE.BadgeGalleryBuildError, "source schema"):
            MODULE.build_badge_gallery(
                base_component_root=self.base,
                arena_component_root=self.arena,
                extension_manifest=self.extension_manifest,
                output_dir=output,
            )
        self.assertFalse(output.exists())

    def test_arena_component_must_be_promoted_before_badge_build(self) -> None:
        manifest_path = self.arena / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["production_handoff"]["status"] = "PENDING_VALIDATION"
        self._write_json(manifest_path, manifest)

        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "arena component is not release-ready: PENDING_VALIDATION",
        ):
            MODULE.build_badge_gallery(
                base_component_root=self.base,
                arena_component_root=self.arena,
                extension_manifest=self.extension_manifest,
                output_dir=self.root / "pending-arena",
            )

    def test_base_badge_must_be_promoted_before_live_build(self) -> None:
        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1"]),
            visual_group_ids=np.asarray(["group-1"]),
        )
        self._write_arena_manifest()
        base_manifest_path = self.base / "manifest.json"
        base_manifest = json.loads(
            base_manifest_path.read_text(encoding="utf-8")
        )
        base_manifest["production_handoff"]["status"] = "PENDING_VALIDATION"
        self._write_json(base_manifest_path, base_manifest)

        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "base badge is not release-ready",
        ):
            MODULE.build_badge_gallery(
                base_component_root=self.base,
                arena_component_root=self.arena,
                live_reference_manifest=self._write_live_reference_manifest(),
                output_dir=self.root / "pending-base-live",
            )

    def test_overlapping_extension_replaces_only_that_business_id(self) -> None:
        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1"]),
            visual_group_ids=np.asarray(["group-1"]),
        )
        self._write_arena_manifest()
        self._write_extension_manifest(1)

        output = self.root / "replacement"
        manifest = MODULE.build_badge_gallery(
            base_component_root=self.base,
            arena_component_root=self.arena,
            extension_manifest=self.extension_manifest,
            output_dir=output,
        )
        with np.load(output / "badge.npz", allow_pickle=False) as arrays:
            self.assertEqual(arrays["business_ids"].tolist(), [1])
            self.assertEqual(arrays["visual_group_ids"].tolist(), ["group-1"])
            self.assertFalse(
                np.array_equal(arrays["top_coarse"], self.base_arrays["top_coarse"])
            )
        self.assertEqual(manifest["source"]["replaced_reference_file_count"], 1)
        self.assertEqual(manifest["source"]["retained_reference_file_count"], 0)

    def _shared_base(self) -> None:
        self.base_arrays = {
            "business_ids": np.asarray([1, 2], dtype=np.int16),
            "visual_group_ids": np.asarray(["group-1", "group-1"]),
            "reference_names": np.asarray(["1.png", "2.png"]),
            "top_coarse": np.full((2, 8, 16, 3), 17, dtype=np.uint8),
            "green_masks": np.full((2, 96, 96), 1, dtype=np.uint8),
        }
        np.savez_compressed(self.base_gallery, **self.base_arrays)
        path = self.base / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["gallery"].update(sha256=_sha(self.base_gallery), business_card_id_count=2)
        manifest["runtime"].update(
            reference_rule_version=MODULE.SHARED_REFERENCE_RULE_VERSION,
            provisional_shared_pairs=[[1, 2]],
        )
        self._write_json(path, manifest)
        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1", "2"]),
            visual_group_ids=np.asarray(["group-1", "group-1"]),
        )
        self._write_arena_manifest()

    def _extra_pair_fixture(self):
        self._shared_base()
        self.base_arrays["top_coarse"][1] = 29
        self.base_arrays["reference_names"] = self.base_arrays["reference_names"].astype("U12")
        np.savez_compressed(self.base_gallery, **self.base_arrays)
        path = self.base / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["gallery"]["sha256"] = _sha(self.base_gallery)
        manifest["runtime"].pop("provisional_shared_pairs")
        manifest["runtime"]["reference_rule_version"] = MODULE.IDENTITY_REFERENCE_RULE_VERSION
        self._write_json(path, manifest)

        xwalk = self.extension / "crosswalk.json"
        row = json.loads(xwalk.read_bytes())[0]
        row.update(internal_id="group-1", catalog_name="card", api_name="card", business_id=1)
        self._write_json(xwalk, [row, dict(row, business_id=2, upgrade_count=1, catalog_name="card+", api_name="card+")])
        source = json.loads(self.extension_manifest.read_bytes())
        source["scope"]["business_ids"] = [1, 2]
        source["mapping"].update(crosswalk_sha256=_sha(xwalk), catalog_count=2,
                                 decoded_master_count=2, one_to_one_count=2)
        icon = self.extension / "icons" / "1.png"
        Image.new("RGB", (96, 96), (130, 50, 200)).save(icon)
        source["icons"]["count"] = 2
        source["icons"]["images"].append(dict(source["icons"]["images"][0], class_name="1",
                                               business_id=1, path=icon.name, sha256=_sha(icon)))
        source["validation"]["expected_business_id_count"] = 2
        self._write_json(self.extension_manifest, source)
        return dict(base_component_root=self.base, arena_component_root=self.arena,
                    extension_manifest=self.extension_manifest, output_dir=self.root / "joint", append_fixed_pair=True)

    def test_extra_pair_keeps_old_features_and_resolves_both_versions(self) -> None:
        args = self._extra_pair_fixture()
        report = MODULE.build_badge_gallery(**args)
        self.assertEqual(report["source"]["retained_reference_file_count"], 2)
        self.assertEqual(report["source"]["replaced_reference_file_count"], 0)
        self.assertEqual(report["source"]["added_reference_file_count"], 2)
        with np.load(args["output_dir"] / "badge.npz") as result:
            self.assertEqual(result["reference_names"].tolist(), ["1.png", "2.png", "1.v2.png", "2.v2.png"])
            self.assertEqual(result["business_ids"].tolist(), [1, 2, 1, 2])
            for key, values in self.base_arrays.items():
                self.assertEqual(values.tobytes(), result[key][:2].tobytes())
        gallery = BadgeReferenceGallery.load(args["output_dir"])
        for bid, bgr in [(1, [17] * 3), (2, [29] * 3), (1, [200, 50, 130]), (2, [40, 180, 20])]:
            query = np.tile(np.array(bgr, dtype=np.uint8), (96, 96, 1))
            self.assertEqual(gallery.measure_identity(query, (0, 0, 96, 96))["reference_business_id"], bid)
        for append in (True, False):
            with self.assertRaisesRegex(MODULE.BadgeGalleryBuildError, "existing non-character|would retire"):
                MODULE.build_badge_gallery(**dict(args, base_component_root=args["output_dir"],
                                                  append_fixed_pair=append, output_dir=self.root / "duplicate"))

    def test_additional_views_cannot_change_shared_references_or_live_mode(self) -> None:
        self._shared_base()
        output = self.root / "not-built"
        with self.assertRaisesRegex(MODULE.BadgeGalleryBuildError, "provisional shared"):
            MODULE.build_badge_gallery(base_component_root=self.base, arena_component_root=self.arena,
                                       extension_manifest=self.extension_manifest, output_dir=output, append_fixed_pair=True)
        with self.assertRaisesRegex(MODULE.BadgeGalleryBuildError, "require an extension"):
            MODULE.build_badge_gallery(base_component_root=self.base, arena_component_root=self.arena,
                                       live_reference_manifest=self.root / "unopened", output_dir=output, append_fixed_pair=True)
        self.assertFalse(output.exists())

    def test_extra_views_reject_partial_pairs_and_duplicate_pixels(self) -> None:
        output = self.root / "not-built"
        with self.assertRaisesRegex(MODULE.BadgeGalleryBuildError, "normal/"):
            MODULE.build_badge_gallery(base_component_root=self.base, arena_component_root=self.arena,
                                       extension_manifest=self.extension_manifest, output_dir=output, append_fixed_pair=True)
        args = self._extra_pair_fixture()
        source = json.loads(self.extension_manifest.read_bytes())
        icon = self.extension / "icons" / "1.png"
        Image.new("RGB", (96, 96), (17, 17, 17)).save(icon)
        source["icons"]["images"][1]["sha256"] = _sha(icon)
        self._write_json(self.extension_manifest, source)
        with self.assertRaisesRegex(MODULE.BadgeGalleryBuildError, "duplicates"):
            MODULE.build_badge_gallery(**args)
        self.assertFalse(output.exists())
        self.assertFalse(args["output_dir"].exists())

    def test_existing_reference_replacement_preserves_tie_first_and_all_row_positions(self) -> None:
        self.base_arrays = {
            "business_ids": np.asarray([1, 2, 3], dtype=np.int16),
            "visual_group_ids": np.asarray(["group-1"] * 3),
            "reference_names": np.asarray(["1.png", "2.png", "3.png"]),
            "top_coarse": np.tile(np.asarray([40, 180, 20], dtype=np.uint8), (3, 8, 16, 1)),
            "green_masks": np.ones((3, 96, 96), dtype=np.uint8),
        }
        np.savez_compressed(self.base_gallery, **self.base_arrays)
        path = self.base / "manifest.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["gallery"].update(sha256=_sha(self.base_gallery), business_card_id_count=3)
        self._write_json(path, payload)
        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1", "2", "3"]),
            visual_group_ids=np.asarray(["group-1"] * 3),
        )
        self._write_arena_manifest()
        self._write_extension_manifest(1)
        baseline = BadgeReferenceGallery.load(self.base)
        query = np.tile(np.asarray([40, 180, 20], dtype=np.uint8), (96, 96, 1))
        expected = baseline.measure_identity(query, (0, 0, 96, 96))
        self.assertEqual(expected["reference_business_id"], 1)
        output = self.root / "tie-position-replacement"
        MODULE.build_badge_gallery(
            base_component_root=self.base,
            arena_component_root=self.arena,
            extension_manifest=self.extension_manifest,
            output_dir=output,
        )
        actual = BadgeReferenceGallery.load(output).measure_identity(query, (0, 0, 96, 96))
        self.assertEqual(actual, expected)
        with np.load(output / "badge.npz") as arrays:
            for name, values in self.base_arrays.items():
                self.assertEqual(arrays[name].tobytes(), values.tobytes(), name)

    def test_multiple_reference_replacement_deletes_missing_old_names_and_appends_only_new_names(self) -> None:
        self.base_arrays = {
            "business_ids": np.asarray([1, 1, 2], dtype=np.int16),
            "visual_group_ids": np.asarray(["group-1", "group-1", "group-2"]),
            "reference_names": np.asarray(["1.png", "1_1.png", "2.png"], dtype="U16"),
            "top_coarse": np.full((3, 8, 16, 3), 17, dtype=np.uint8),
            "green_masks": np.ones((3, 96, 96), dtype=np.uint8),
        }
        np.savez_compressed(self.base_gallery, **self.base_arrays)
        path = self.base / "manifest.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["gallery"].update(sha256=_sha(self.base_gallery), business_card_id_count=2, visual_group_count=2)
        self._write_json(path, payload)
        self._write_extension_manifest(1)
        new_path = self.extension / "icons" / "1_2.png"
        Image.new("RGB", (130, 130), (40, 20, 180)).save(new_path)
        extension = json.loads(self.extension_manifest.read_text(encoding="utf-8"))
        extension["icons"]["count"] = 2
        extension["icons"]["images"].append({
            "class_name": "1_2", "business_id": 1, "asset_variant": "asset-1",
            "path": new_path.name, "sha256": _sha(new_path),
        })
        self._write_json(self.extension_manifest, extension)
        output = self.root / "multiple-position-replacement"
        manifest = MODULE.build_badge_gallery(
            base_component_root=self.base,
            arena_component_root=self.arena,
            extension_manifest=self.extension_manifest,
            output_dir=output,
        )
        with np.load(output / "badge.npz") as arrays:
            self.assertEqual(arrays["reference_names"].tolist(), ["1.png", "2.png", "1_2.png"])
            self.assertEqual(arrays["business_ids"].tolist(), [1, 2, 1])
            for name, values in self.base_arrays.items():
                self.assertEqual(arrays[name][1:2].tobytes(), values[2:3].tobytes(), name)
        self.assertEqual(manifest["source"]["replaced_reference_file_count"], 2)
        self.assertEqual(manifest["source"]["retained_reference_file_count"], 1)
        self.assertEqual(manifest["source"]["added_reference_file_count"], 2)

    def test_independent_published_replacement_retires_old_shared_pair(self) -> None:
        self._shared_base()
        self._published_ui_extension()
        output = self.root / "independent-shared-replacement"
        manifest = MODULE.build_badge_gallery(
            base_component_root=self.base,
            arena_component_root=self.arena,
            extension_manifest=self.extension_manifest,
            output_dir=output,
        )
        self.assertNotIn("provisional_shared_pairs", manifest["runtime"])
        self.assertEqual(manifest["runtime"]["reference_rule_version"], MODULE.IDENTITY_REFERENCE_RULE_VERSION)
        with np.load(output / "badge.npz") as arrays:
            for key in self.base_arrays:
                self.assertEqual(arrays[key][:1].tobytes(), self.base_arrays[key][:1].tobytes())
            self.assertNotEqual(arrays["top_coarse"][0].tobytes(), arrays["top_coarse"][1].tobytes())

    def test_same_pixels_replacement_keeps_old_shared_pair(self) -> None:
        self._shared_base()
        Image.new("RGB", (130, 130), (17, 17, 17)).save(self.icon_path)
        self._write_extension_manifest()
        self._published_ui_extension()
        manifest = MODULE.build_badge_gallery(
            base_component_root=self.base,
            arena_component_root=self.arena,
            extension_manifest=self.extension_manifest,
            output_dir=self.root / "still-shared-replacement",
        )
        self.assertEqual(manifest["runtime"]["provisional_shared_pairs"], [[1, 2]])
        self.assertEqual(manifest["runtime"]["reference_rule_version"], MODULE.SHARED_REFERENCE_RULE_VERSION)

    def test_shared_pair_update_preserves_unrelated_and_deduplicates_declared_pairs(self) -> None:
        references = (MODULE.BadgeReference("2", 2, "group-1", "2.png", np.zeros((8, 16, 3), dtype=np.uint8), np.zeros((96, 96), dtype=np.uint8), "A" * 64),)
        runtime = {
            "reference_rule_version": MODULE.SHARED_REFERENCE_RULE_VERSION,
            "provisional_shared_pairs": [[1, 2], [3, 4]],
        }
        source = {"references": {"2": {"business_id": 2, "provisional_shared_from": 1}}}
        updated = MODULE._updated_shared_runtime(
            runtime, source, references,
            np.asarray([1, 2, 3, 4]),
            np.zeros((4, 8, 16, 3), dtype=np.uint8),
        )
        self.assertEqual(updated["provisional_shared_pairs"], [[1, 2], [3, 4]])
        self.assertEqual(runtime["provisional_shared_pairs"], [[1, 2], [3, 4]])

    def test_icon_metadata_fails_closed(self) -> None:
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("source", "fixture")
        Image.new("RGB", (130, 130), (20, 180, 40)).save(
            self.icon_path,
            pnginfo=metadata,
        )
        self._write_extension_manifest()

        with self.assertRaisesRegex(MODULE.BadgeGalleryBuildError, "metadata-free PNG"):
            MODULE.build_badge_gallery(
                base_component_root=self.base,
                arena_component_root=self.arena,
                extension_manifest=self.extension_manifest,
                output_dir=self.root / "metadata",
            )

    def test_arena_gallery_must_match_its_component_manifest(self) -> None:
        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1", "2"]),
            visual_group_ids=np.asarray(["group-1", "tampered"]),
        )

        with self.assertRaisesRegex(MODULE.BadgeGalleryBuildError, "SHA-256 mismatch"):
            MODULE.build_badge_gallery(
                base_component_root=self.base,
                arena_component_root=self.arena,
                extension_manifest=self.extension_manifest,
                output_dir=self.root / "tampered-arena",
            )

    def test_longer_reference_name_preserves_complete_name_and_old_rows(self) -> None:
        name = "2_character_variant.png"
        icon = self.extension / "icons" / name
        icon.write_bytes(self.icon_path.read_bytes())
        source = json.loads(self.extension_manifest.read_bytes())
        source["icons"]["images"][0]["path"] = name
        self._write_json(self.extension_manifest, source)
        output = self.root / "long-reference-ready"
        MODULE.build_badge_gallery(
            base_component_root=self.base,
            arena_component_root=self.arena,
            extension_manifest=self.extension_manifest,
            output_dir=output,
        )
        manifest = json.loads((output / "manifest.json").read_bytes())
        self.assertEqual(manifest["build"]["unaffected_base_rows"],
                         "NUMERIC_AND_IDENTITY_BYTES_COPIED_REFERENCE_NAMES_VALUE_AND_OLD_DTYPE_BYTES_PRESERVED")
        self.assertEqual(manifest["build"]["reference_names_dtype_before"], "<U5")
        self.assertEqual(manifest["build"]["reference_names_dtype_after"], f"<U{len(name)}")
        with np.load(output / manifest["gallery"]["path"], allow_pickle=False) as arrays:
            self.assertEqual(list(map(str, arrays["reference_names"])), ["1.png", name])
            self.assertGreater(arrays["reference_names"].dtype.itemsize,
                               self.base_arrays["reference_names"].dtype.itemsize)
            for field, inherited in self.base_arrays.items():
                prefix = arrays[field][:len(inherited)]
                if field == "reference_names":
                    prefix = prefix.astype(inherited.dtype)
                self.assertEqual(prefix.dtype, inherited.dtype)
                self.assertEqual(prefix.shape, inherited.shape)
                self.assertEqual(prefix.tobytes(), inherited.tobytes(), field)
        loaded = BadgeReferenceGallery.load(output)
        self.assertEqual(tuple(map(str, loaded.reference_names)), ("1.png", name))

    def test_directory_publication_retries_only_bounded_windows_locks(self) -> None:
        actual_replace = MODULE.os.replace
        for permanent in (False, True):
            with self.subTest(permanent=permanent):
                source = self.root / f"retry-source-{permanent}"
                destination = self.root / f"retry-output-{permanent}"
                source.mkdir()
                calls = []

                def replace_once_ready(old, new):
                    calls.append((old, new))
                    if permanent or len(calls) < 3:
                        error = PermissionError("Windows sharing lock")
                        error.winerror = 5
                        raise error
                    actual_replace(old, new)

                with patch.object(MODULE.os, "replace", side_effect=replace_once_ready), patch.object(MODULE.time, "sleep") as sleep:
                    if permanent:
                        with self.assertRaises(PermissionError):
                            MODULE.publish_new_directory(source, destination)
                        self.assertTrue(source.exists())
                        self.assertFalse(destination.exists())
                    else:
                        MODULE.publish_new_directory(source, destination)
                        self.assertFalse(source.exists())
                        self.assertTrue(destination.is_dir())
                    self.assertEqual(len(calls), 3)
                    self.assertEqual(sleep.call_count, 2)

    def test_extension_strings_must_fit_the_frozen_base_dtypes(self) -> None:
        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1", "2"]),
            visual_group_ids=np.asarray(
                ["group-1", "visual-group-name-longer-than-the-base-dtype"]
            ),
        )
        self._write_arena_manifest()

        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "visual-group IDs exceed the base gallery dtype",
        ):
            MODULE.build_badge_gallery(
                base_component_root=self.base,
                arena_component_root=self.arena,
                extension_manifest=self.extension_manifest,
                output_dir=self.root / "long-group",
            )

    def test_icon_asset_variant_must_match_crosswalk(self) -> None:
        payload = json.loads(self.extension_manifest.read_text(encoding="utf-8"))
        payload["icons"]["images"][0]["asset_variant"] = "wrong-asset"
        self._write_json(self.extension_manifest, payload)

        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "identity/source contract",
        ):
            MODULE.build_badge_gallery(
                base_component_root=self.base,
                arena_component_root=self.arena,
                extension_manifest=self.extension_manifest,
                output_dir=self.root / "wrong-mapping",
            )

    def test_private_live_crop_appends_only_derived_coarse_and_is_deterministic(
        self,
    ) -> None:
        self.base_arrays = {
            "business_ids": np.asarray([1, 2, 3], dtype=np.int16),
            "visual_group_ids": np.asarray(["group-1", "group-2", "group-3"]),
            "reference_names": np.asarray(["1.png", "2.png", "3.png"]),
            "top_coarse": np.stack(
                [np.full((8, 16, 3), value, dtype=np.uint8) for value in (17, 100, 200)]
            ),
            "green_masks": np.ones((3, 96, 96), dtype=np.uint8),
        }
        np.savez_compressed(self.base_gallery, **self.base_arrays)
        base_manifest = json.loads(
            (self.base / "manifest.json").read_text(encoding="utf-8")
        )
        base_manifest["gallery"].update(
            {
                "sha256": _sha(self.base_gallery),
                "business_card_id_count": 3,
                "visual_group_count": 3,
            }
        )
        self._write_json(self.base / "manifest.json", base_manifest)
        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1", "2", "3"]),
            visual_group_ids=np.asarray(["group-1", "group-2", "group-3"]),
        )
        self._write_arena_manifest()
        live_manifest = self._write_live_reference_manifest()
        image_sha256 = _sha(live_manifest.parent / "private-capture.png")

        first = self.root / "live-first"
        second = self.root / "live-second"
        first_manifest = MODULE.build_badge_gallery(
            base_component_root=self.base,
            arena_component_root=self.arena,
            live_reference_manifest=live_manifest,
            output_dir=first,
        )
        second_manifest = MODULE.build_badge_gallery(
            base_component_root=self.base,
            arena_component_root=self.arena,
            live_reference_manifest=live_manifest,
            output_dir=second,
        )

        self.assertEqual(first_manifest, second_manifest)
        self.assertEqual(_sha(first / "badge.npz"), _sha(second / "badge.npz"))
        with np.load(first / "badge.npz", allow_pickle=False) as arrays:
            self.assertEqual(arrays["business_ids"].tolist(), [1, 2, 3, 1])
            self.assertEqual(
                arrays["visual_group_ids"].tolist(),
                ["group-1", "group-2", "group-3", "group-1"],
            )
            self.assertEqual(
                arrays["reference_names"].tolist(),
                ["1.png", "2.png", "3.png", "L0001"],
            )
            for name, inherited in self.base_arrays.items():
                with self.subTest(array=name):
                    prefix = arrays[name][: len(inherited)]
                    self.assertEqual(prefix.dtype, inherited.dtype)
                    self.assertEqual(prefix.shape, inherited.shape)
                    self.assertEqual(prefix.tobytes(), inherited.tobytes())
            expected_bgr = np.full((8, 16, 3), (60, 40, 200), dtype=np.uint8)
            np.testing.assert_array_equal(arrays["top_coarse"][3], expected_bgr)
            np.testing.assert_array_equal(
                arrays["green_masks"][3],
                self.base_arrays["green_masks"][0],
            )

        live_source = first_manifest["source"]["live_reference_updates"][0]
        self.assertEqual(live_source["dataset_id"], "fixture-live-reference")
        self.assertEqual(live_source["dataset_revision"], "1")
        self.assertEqual(live_source["business_card_ids"], [1])
        self.assertEqual(live_source["visual_group_ids"], ["group-1"])
        self.assertEqual(live_source["hard_negative_business_ids"], [2])
        self.assertEqual(live_source["added_reference_count"], 1)
        self.assertEqual(live_source["raw_source_publication"], "EXCLUDED")
        self.assertEqual(first_manifest["source"]["replaced_reference_file_count"], 0)
        self.assertEqual(
            first_manifest["production_handoff"]["status"],
            "PENDING_VALIDATION",
        )
        self.assertNotIn("evaluation", first_manifest)
        public_manifest = json.dumps(first_manifest, ensure_ascii=False, sort_keys=True)
        self.assertNotIn("private-capture.png", public_manifest)
        self.assertNotIn(str([8, 8, 16, 16]), public_manifest)
        self.assertNotIn(image_sha256, public_manifest)
        self.assertNotIn(_sha(live_manifest), public_manifest)
        self.assertNotIn("live_reference_manifest_sha256", public_manifest)

        followup_manifest = self._write_live_reference_manifest(
            rgb=(20, 200, 70),
            dataset_revision="2",
            hard_negative_business_ids=(3,),
            image_name="private-followup.png",
            manifest_name="live_reference_followup.json",
        )
        followup = self.root / "live-followup"
        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "live-reference lineage is not release-ready",
        ):
            MODULE.build_badge_gallery(
                base_component_root=first,
                arena_component_root=self.arena,
                live_reference_manifest=followup_manifest,
                output_dir=self.root / "unevaluated-live-followup",
            )
        unevaluated = json.loads(
            (first / "manifest.json").read_text(encoding="utf-8")
        )
        unevaluated["production_handoff"]["status"] = (
            "READY_WITH_REAL_SAMPLES_PENDING"
        )
        self._write_json(first / "manifest.json", unevaluated)
        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "evaluation binding is missing or invalid",
        ):
            MODULE.build_badge_gallery(
                base_component_root=first,
                arena_component_root=self.arena,
                live_reference_manifest=followup_manifest,
                output_dir=self.root / "unbound-live-followup",
            )
        self._bind_live_evaluation(first, minimal=True)
        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "evaluation gate evidence is invalid",
        ):
            MODULE.build_badge_gallery(
                base_component_root=first,
                arena_component_root=self.arena,
                live_reference_manifest=followup_manifest,
                output_dir=self.root / "minimal-pass-live-followup",
            )
        self._bind_live_evaluation(first)
        accepted_manifest = json.loads(
            (first / "manifest.json").read_text(encoding="utf-8")
        )
        wrong_live_identity = json.loads(json.dumps(accepted_manifest))
        wrong_live_identity["source"]["live_reference_updates"][0].update(
            {
                "business_card_ids": [3],
                "visual_group_ids": ["group-3"],
            }
        )
        self._write_json(first / "manifest.json", wrong_live_identity)
        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "rows disagree with their lineage identities",
        ):
            MODULE.build_badge_gallery(
                base_component_root=first,
                arena_component_root=self.arena,
                live_reference_manifest=followup_manifest,
                output_dir=self.root / "wrong-live-identity-followup",
            )
        wrong_hard_identity = json.loads(json.dumps(accepted_manifest))
        wrong_hard_identity["source"]["live_reference_updates"][0][
            "hard_negative_business_ids"
        ] = [999]
        self._write_json(first / "manifest.json", wrong_hard_identity)
        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "rows disagree with their lineage identities",
        ):
            MODULE.build_badge_gallery(
                base_component_root=first,
                arena_component_root=self.arena,
                live_reference_manifest=followup_manifest,
                output_dir=self.root / "wrong-hard-identity-followup",
            )
        self._write_json(first / "manifest.json", accepted_manifest)
        missing_lineage = json.loads(json.dumps(accepted_manifest))
        missing_lineage["source"]["live_reference_updates"] = []
        self._write_json(first / "manifest.json", missing_lineage)
        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "live-reference rows and lineage disagree",
        ):
            MODULE.build_badge_gallery(
                base_component_root=first,
                arena_component_root=self.arena,
                live_reference_manifest=followup_manifest,
                output_dir=self.root / "missing-lineage-live-followup",
            )
        self._write_json(first / "manifest.json", accepted_manifest)
        followup_output = MODULE.build_badge_gallery(
            base_component_root=first,
            arena_component_root=self.arena,
            live_reference_manifest=followup_manifest,
            output_dir=followup,
        )
        self.assertEqual(
            followup_output["source"]["live_reference_updates"][0],
            live_source,
        )
        self.assertEqual(
            [
                update["dataset_revision"]
                for update in followup_output["source"]["live_reference_updates"]
            ],
            ["1", "2"],
        )
        self.assertEqual(
            [
                update["hard_negative_business_ids"]
                for update in followup_output["source"]["live_reference_updates"]
            ],
            [[2], [3]],
        )
        with np.load(followup / "badge.npz", allow_pickle=False) as arrays:
            self.assertEqual(arrays["business_ids"].tolist(), [1, 2, 3, 1, 1])
            self.assertEqual(
                arrays["reference_names"].tolist(),
                ["1.png", "2.png", "3.png", "L0001", "L0002"],
            )
        self.assertEqual(
            followup_output["production_handoff"]["status"],
            "PENDING_VALIDATION",
        )

        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1", "2", "3"]),
            visual_group_ids=np.asarray(["group-1", "group-2", "group-3"]),
        )
        self._write_arena_manifest()
        extended = self.root / "extension-after-live"
        extended_manifest = MODULE.build_badge_gallery(
            base_component_root=first,
            arena_component_root=self.arena,
            extension_manifest=self.extension_manifest,
            output_dir=extended,
        )
        self.assertEqual(
            extended_manifest["source"]["live_reference_updates"],
            [live_source],
        )
        self.assertEqual(
            extended_manifest["production_handoff"]["status"],
            "PENDING_VALIDATION",
        )
        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1", "2", "3"]),
            visual_group_ids=np.asarray(["group-1", "group-2", "group-3"]),
        )
        self._write_arena_manifest()

        duplicate_revision = self._write_live_reference_manifest(
            rgb=(70, 180, 220),
            dataset_revision="1",
            image_name="private-duplicate-revision.png",
            manifest_name="live_reference_duplicate_revision.json",
        )
        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "dataset revision is already present",
        ):
            MODULE.build_badge_gallery(
                base_component_root=first,
                arena_component_root=self.arena,
                live_reference_manifest=duplicate_revision,
                output_dir=self.root / "duplicate-revision",
            )

    def test_private_live_manifest_fails_closed_on_invalid_or_duplicate_input(
        self,
    ) -> None:
        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1"]),
            visual_group_ids=np.asarray(["group-1"]),
        )
        self._write_arena_manifest()
        valid_manifest = self._write_live_reference_manifest()
        valid = json.loads(valid_manifest.read_text(encoding="utf-8"))
        cases: list[tuple[str, object, str]] = []

        wrong_hash = json.loads(json.dumps(valid))
        wrong_hash["samples"][0]["image_sha256"] = "A" * 64
        cases.append(("wrong-hash", wrong_hash, "SHA-256 mismatch"))
        escaping_path = json.loads(json.dumps(valid))
        escaping_path["samples"][0]["image_path"] = "../outside.png"
        cases.append(("escaping-path", escaping_path, "escapes its manifest root"))
        invalid_roi = json.loads(json.dumps(valid))
        invalid_roi["samples"][0]["roi"] = [35, 35, 16, 16]
        cases.append(("invalid-roi", invalid_roi, "ROI exceeds the image bounds"))
        absent_id = json.loads(json.dumps(valid))
        absent_id["samples"][0]["expected_business_id"] = 2
        cases.append(("absent-id", absent_id, "absent from the arena gallery"))
        wrong_group = json.loads(json.dumps(valid))
        wrong_group["samples"][0]["expected_visual_group_id"] = "missing-group"
        cases.append(("wrong-group", wrong_group, "does not match the arena mapping"))
        duplicate = json.loads(json.dumps(valid))
        duplicate["samples"].append(dict(duplicate["samples"][0]))
        cases.append(("duplicate", duplicate, "duplicate samples"))
        invalid_authorization = json.loads(json.dumps(valid))
        invalid_authorization["authorization"]["raw_source_publication"] = "ALLOWED"
        cases.append(("invalid-authorization", invalid_authorization, "authorization is invalid"))

        for name, payload, message in cases:
            with self.subTest(case=name):
                manifest_path = self.root / "private-live" / f"{name}.json"
                self._write_json(manifest_path, payload)
                with self.assertRaisesRegex(MODULE.BadgeGalleryBuildError, message):
                    MODULE.build_badge_gallery(
                        base_component_root=self.base,
                        arena_component_root=self.arena,
                        live_reference_manifest=manifest_path,
                        output_dir=self.root / f"invalid-{name}",
                    )

    def test_private_live_coarse_duplicate_is_rejected(self) -> None:
        np.savez_compressed(
            self.arena_gallery,
            card_ids=np.asarray(["1"]),
            visual_group_ids=np.asarray(["group-1"]),
        )
        self._write_arena_manifest()
        live_manifest = self._write_live_reference_manifest(rgb=(17, 17, 17))

        with self.assertRaisesRegex(
            MODULE.BadgeGalleryBuildError,
            "duplicates an existing coarse reference",
        ):
            MODULE.build_badge_gallery(
                base_component_root=self.base,
                arena_component_root=self.arena,
                live_reference_manifest=live_manifest,
                output_dir=self.root / "duplicate-coarse",
            )


if __name__ == "__main__":
    unittest.main()
