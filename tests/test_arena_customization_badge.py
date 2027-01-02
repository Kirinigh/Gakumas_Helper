"""Verify the inactive badge rows and their original recognition references."""
import json
import hashlib
import unittest
from pathlib import Path

import numpy as np

from agent.arena_winrate import BadgeReferenceError, BadgeReferenceGallery, CustomizationBadgeState

BADGE_MODEL_ROOT = Path(__file__).parents[1] / "assets/resource/base/model/embedding/arena_badge_reference"


class CustomizationBadgeTests(unittest.TestCase):
    def test_manifest_loads_current_reference_route(self) -> None:
        gallery = BadgeReferenceGallery.load(BADGE_MODEL_ROOT)

        self.assertGreater(len(gallery.business_ids), 0)
        self.assertFalse(hasattr(gallery, "measure"))
        self.assertTrue(hasattr(gallery, "measure_identity"))
        self.assertNotIn("POSITIVE", CustomizationBadgeState.__members__)

    def test_live_529_reference_and_559_hard_negative_handoff_are_bound(self) -> None:
        import io

        current_manifest = json.loads(
            (BADGE_MODEL_ROOT / "manifest.json").read_text(encoding="utf-8")
        )
        disabled_ids = [*range(942, 946), *range(956, 980)]
        self.assertEqual(current_manifest["schema_version"], 2)
        self.assertEqual(
            current_manifest["runtime"]["temporary_reference_rule_version"],
            "temporary-placeholder-reference-v1",
        )
        self.assertEqual(
            current_manifest["runtime"]["temporary_placeholder_business_ids"],
            disabled_ids,
        )
        inherited = current_manifest["build"]["inherited_validation"]
        inherited_path = (BADGE_MODEL_ROOT / inherited["manifest_path"]).resolve()
        self.assertTrue(inherited_path.is_relative_to(BADGE_MODEL_ROOT.resolve()))
        inherited_bytes = inherited_path.read_bytes()
        self.assertEqual(
            hashlib.sha256(inherited_bytes).hexdigest().upper(),
            inherited["manifest_sha256"],
        )
        self.assertEqual(inherited["row_count"], 3632)
        self.assertEqual(inherited["scope"], "enabled_original_rows_only")
        self.assertEqual(inherited["array_relation"], "EXACT_PREFIX")
        manifest = json.loads(inherited_bytes)
        self.assertEqual(manifest["schema_version"], 1)
        self.assertNotIn("inherited_validation", manifest["build"])
        self.assertNotIn("temporary_placeholder_business_ids", manifest["runtime"])
        self.assertEqual(inherited["gallery_sha256"], manifest["gallery"]["sha256"])
        current_gallery_path = BADGE_MODEL_ROOT / current_manifest["gallery"]["path"]
        self.assertEqual(
            hashlib.sha256(current_gallery_path.read_bytes()).hexdigest().upper(),
            current_manifest["gallery"]["sha256"],
        )
        with np.load(current_gallery_path, allow_pickle=False) as current:
            self.assertEqual(
                set(current.files),
                {"business_ids", "visual_group_ids", "reference_names", "top_coarse", "green_masks", "reference_enabled"},
            )
            self.assertEqual(len(current["business_ids"]), 3660)
            self.assertEqual(current_manifest["source"]["reference_file_count"], 3660)
            enabled = current["reference_enabled"]
            self.assertEqual(enabled.dtype, np.dtype(np.bool_))
            self.assertEqual(enabled.shape, (3660,))
            self.assertTrue(enabled[:3632].all())
            self.assertEqual(current["business_ids"][~enabled].tolist(), disabled_ids)
            self.assertEqual(current["business_ids"][3592:3600].tolist(), list(range(915, 923)))
            self.assertEqual(current["business_ids"][3600:3606].tolist(), list(range(923, 929)))
            inherited_arrays = {key: current[key][enabled].copy() for key in current.files if key != "reference_enabled"}
        inherited_gallery = io.BytesIO()
        np.savez_compressed(inherited_gallery, **inherited_arrays)
        inherited_gallery_bytes = inherited_gallery.getvalue()
        self.assertEqual(inherited_gallery_bytes, (inherited_path.parent / manifest["gallery"]["path"]).read_bytes())
        self.assertEqual(current_manifest["build"]["appended_rows"], 28)
        self.assertEqual(
            hashlib.sha256(inherited_gallery_bytes).hexdigest().upper(),
            inherited["gallery_sha256"],
        )
        current_arena = BADGE_MODEL_ROOT.parent / "arena_card"
        current_arena_manifest_path = current_arena / "manifest.json"
        current_arena_manifest = json.loads(current_arena_manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(
            current_manifest["source"]["arena_component_manifest_sha256"],
            hashlib.sha256(current_arena_manifest_path.read_bytes()).hexdigest().upper(),
        )
        current_arena_gallery_path = current_arena / current_arena_manifest["gallery"]["path"]
        self.assertEqual(
            current_manifest["source"]["arena_gallery_sha256"],
            current_arena_manifest["gallery"]["sha256"],
        )
        self.assertEqual(
            hashlib.sha256(current_arena_gallery_path.read_bytes()).hexdigest().upper(),
            current_manifest["source"]["arena_gallery_sha256"],
        )
        with np.load(current_arena_gallery_path, allow_pickle=False) as current_arena_arrays:
            self.assertEqual(len(current_arena_arrays["card_ids"]), 8601)
            self.assertEqual(
                current_arena_arrays["card_ids"][~current_arena_arrays["reference_enabled"]].tolist(),
                list(map(str, disabled_ids)),
            )
            new_ids = set(map(str, (*range(936, 942), *range(946, 956))))
            self.assertEqual(
                sorted(card_id for card_id in current_arena_arrays["card_ids"] if card_id in new_ids),
                sorted(new_ids),
            )
        evaluation = manifest["evaluation"]
        report_path = inherited_path.parent / evaluation["path"]
        self.assertEqual(report_path.read_bytes(), (BADGE_MODEL_ROOT / evaluation["path"]).read_bytes())
        report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(evaluation["status"], "PASS")
        self.assertEqual(
            hashlib.sha256(report_path.read_bytes()).hexdigest().upper(),
            evaluation["sha256"],
        )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(len(report["gates"]), 9)
        self.assertTrue(all(gate["status"] == "PASS" for gate in report["gates"].values()))
        self.assertEqual(report["gates"]["fixed_geometry_stress"]["sample_count"], 41)
        self.assertEqual(report["independent_live_holdout"], "PENDING")
        self.assertEqual(
            manifest["source"]["live_reference_updates"][-1][
                "hard_negative_business_ids"
            ],
            [559],
        )
        self.assertEqual(report["scope"]["hard_negative_business_ids"], [559])
        self.assertEqual(
            report["gates"]["authoritative_hard_negative_blind_test"],
            {
                "low_confidence_count": 0,
                "metrics": {
                    "maximum_top_error": 8.359375,
                    "minimum_group_margin": 10.880208,
                    "minimum_top_error": 8.356771,
                },
                "per_business_id_sample_count": {"559": 14},
                "sample_count": 14,
                "status": "PASS",
                "target_flip_count": 0,
                "unique_file_count": 2,
                "wrong_business_id_count": 0,
                "wrong_visual_group_count": 0,
            },
        )
        self.assertEqual(
            report["confusion"]["business_id_sparse"],
            [
                {"count": 1, "expected_business_id": 528, "predicted_business_id": 528},
                {"count": 2, "expected_business_id": 529, "predicted_business_id": 529},
                {"count": 1, "expected_business_id": 558, "predicted_business_id": 558},
                {"count": 15, "expected_business_id": 559, "predicted_business_id": 559},
            ],
        )
        self.assertEqual(
            hashlib.sha256(inherited_gallery_bytes).hexdigest().upper(),
            manifest["gallery"]["sha256"],
        )
        self.assertEqual(
            manifest["gallery"]["sha256"],
            report["components"]["candidate"]["gallery_sha256"],
        )
        # The new schema-one evaluation binds all real references and the live row.
        self.assertEqual(len(inherited_arrays["business_ids"]), 3632)
        loaded = BadgeReferenceGallery.load(BADGE_MODEL_ROOT)
        self.assertEqual(int(loaded.reference_enabled.sum()), 3632)
        disabled = frozenset(disabled_ids)
        self.assertEqual(set(loaded.business_ids[~loaded.reference_enabled]), disabled)
        with self.assertRaisesRegex(BadgeReferenceError, "no clean-card references"):
            loaded._eligible_scope(disabled)
        new_ids = frozenset((*range(936, 942), *range(946, 956)))
        indices, _, _ = loaded._eligible_scope(new_ids)
        self.assertEqual(set(loaded.business_ids[indices]), new_ids)
        source = manifest["source"]
        self.assertEqual(
            report["components"]["base"],
            {
                "gallery_sha256": "C212BD80F78C42F7BA35FB56C683C05375A13513665CFD9D2D2B13FC48E84F3C",
                "manifest_sha256": "4CE5E445418093026CA4382D4CD80893D907CA96063ACA0132D034165BB6CBF8",
                "reference_row_count": 3631,
            },
        )
        self.assertEqual(
            source["base_manifest_sha256"],
            report["components"]["base"]["manifest_sha256"],
        )
        self.assertEqual(
            report["components"]["candidate"]["manifest_sha256"],
            "08DB10EF16626610ED7186101F7071FC328AC08890D857CEC8B78A1498F3953A",
        )
        self.assertEqual(
            report["gates"]["append_only_five_array_prefix"],
            {"appended_prototype_count": 1, "inherited_row_count": 3631, "status": "PASS"},
        )
        inherited_replay = report["gates"]["inherited_full_replay"]
        self.assertEqual(inherited_replay["status"], "PASS")
        self.assertEqual(inherited_replay["sample_count"], 3631)
        self.assertEqual(inherited_replay["candidate_changed_baseline_business_id_count"], 0)
        self.assertEqual(inherited_replay["wrong_visual_group_count"], 0)
        arena_base = BADGE_MODEL_ROOT.parent / "arena_card" / "preserved_base"
        arena_manifest_path = arena_base / "manifest.json"
        self.assertEqual(
            hashlib.sha256(arena_manifest_path.read_bytes()).hexdigest().upper(),
            source["arena_component_manifest_sha256"],
        )
        arena_manifest = json.loads(arena_manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(
            hashlib.sha256((arena_base / arena_manifest["gallery"]["path"]).read_bytes()).hexdigest().upper(),
            source["arena_gallery_sha256"],
        )
        self.assertEqual(source["arena_gallery_sha256"], arena_manifest["gallery"]["sha256"])
        with np.load(arena_base / arena_manifest["gallery"]["path"], allow_pickle=False) as raw_arena:
            self.assertEqual(len(raw_arena["card_ids"]), 4397)
        self.assertEqual(source["base_reference_file_count"], 3631)
        self.assertEqual(source["added_reference_file_count"], 1)
        self.assertEqual(source["retained_reference_file_count"], 3631)
        self.assertEqual(source["replaced_reference_file_count"], 0)
        arrays = inherited_arrays
        # Both fixed views precede the preserved live 529 row.
        self.assertEqual(len(arrays["business_ids"]), source["reference_file_count"])
        self.assertEqual(
            len(arrays["business_ids"]),
            report["components"]["candidate"]["reference_row_count"],
        )
        self.assertEqual(len(arrays["business_ids"]), 3632)
        self.assertEqual(arrays["business_ids"][3396:3420].tolist(), list(range(865, 889)))
        self.assertEqual(set(map(int, arrays["business_ids"][3420:3586])), set(range(889, 909)))
        self.assertEqual(arrays["business_ids"][3586:3588].tolist(), [909, 910])
        self.assertEqual(arrays["business_ids"][3588:3592].tolist(), [911, 912, 913, 914])
        self.assertEqual(arrays["business_ids"][3592:3600].tolist(), list(range(915, 923)))
        self.assertEqual(arrays["business_ids"][3600:3606].tolist(), list(range(923, 929)))
        self.assertEqual(arrays["business_ids"][3606:3613].tolist(), list(range(929, 936)))
        self.assertEqual(arrays["business_ids"][3613:3617].tolist(), list(range(936, 940)))
        self.assertEqual(arrays["business_ids"][3617:3619].tolist(), [940, 941])
        self.assertEqual(arrays["business_ids"][3619:3621].tolist(), [950, 951])
        self.assertEqual(arrays["business_ids"][3621:3629].tolist(), [946, 947, 948, 949, 952, 953, 954, 955])
        self.assertEqual(current_manifest["build"]["additional_badge_references"], ["950.v2.png", "951.v2.png"])
        for bid, first, second in ((950, 3619, 3629), (951, 3620, 3630)):
            self.assertEqual(np.flatnonzero(arrays["business_ids"] == bid).tolist(), [first, second])
            self.assertEqual(arrays["reference_names"][[first, second]].tolist(), [f"{bid}.png", f"{bid}.v2.png"])
            self.assertEqual(arrays["visual_group_ids"][[first, second]].tolist(), ["p_card-01-ido-3_340"] * 2)
            self.assertFalse(np.array_equal(arrays["top_coarse"][first], arrays["top_coarse"][second]))
            for pos in (first, second):
                # Invert the 8x16 averaging grid so this exercises the consumer on both stored views.
                query = np.repeat(np.repeat(arrays["top_coarse"][pos], 6, axis=0), 6, axis=1)
                image = np.concatenate((query, np.zeros_like(query)), axis=0)
                hit = loaded.measure_identity(image, (0, 0, 96, 96))
                self.assertFalse(hit["identity_low_confidence"])
                self.assertEqual(hit["reference_business_id"], bid)
                self.assertEqual(hit["reference_name"], str(arrays["reference_names"][pos]))
        self.assertEqual(str(arrays["reference_names"][3631]), "L0001")
        self.assertEqual(set(map(int, arrays["business_ids"])), set(range(1, 942)) | set(range(946, 956)))
        self.assertEqual(int(arrays["business_ids"][3631]), 529)
        self.assertNotIn("reference_enabled", arrays)
        self.assertEqual(
            str(arrays["visual_group_ids"][3631]),
            "p_card-03-sup-3_126",
        )
