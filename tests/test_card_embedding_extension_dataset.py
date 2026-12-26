from __future__ import annotations

import sys
import json
import uuid
import shutil
import hashlib
import unittest
import importlib.util
from typing import Any
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).parents[1]
MATERIALIZER_PATH = PROJECT_ROOT / "tools" / "card-embedding" / "build_skill_card_extension_dataset.py"
MATERIALIZER_SPEC = importlib.util.spec_from_file_location(
    "task095_build_skill_card_extension_dataset",
    MATERIALIZER_PATH,
)
assert MATERIALIZER_SPEC is not None and MATERIALIZER_SPEC.loader is not None
MATERIALIZER = importlib.util.module_from_spec(MATERIALIZER_SPEC)
sys.modules[MATERIALIZER_SPEC.name] = MATERIALIZER
MATERIALIZER_SPEC.loader.exec_module(MATERIALIZER)

GALLERY_PATH = PROJECT_ROOT / "tools" / "card-embedding" / "build_card_embedding_gallery.py"
GALLERY_SPEC = importlib.util.spec_from_file_location(
    "task095_gallery_for_extension_dataset_test",
    GALLERY_PATH,
)
assert GALLERY_SPEC is not None and GALLERY_SPEC.loader is not None
GALLERY = importlib.util.module_from_spec(GALLERY_SPEC)
sys.modules[GALLERY_SPEC.name] = GALLERY
GALLERY_SPEC.loader.exec_module(GALLERY)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


class ExtensionDatasetMaterializerTests(unittest.TestCase):
    def setUp(self) -> None:
        test_root = PROJECT_ROOT / ".local" / "test-temp-card-extension"
        test_root.mkdir(parents=True, exist_ok=True)
        self.root = test_root / uuid.uuid4().hex
        self.root.mkdir()
        self.paths = self._write_fixture()

    def tearDown(self) -> None:
        shutil.rmtree(self.root)

    def _write_fixture(self) -> dict[str, Path]:
        catalog_path = self.root / "skill_cards.json"
        catalog = [
            {"id": 1, "name": "旧カード", "upgraded": False},
            {"id": 2, "name": "旧カード+", "upgraded": True},
            {"id": 3, "name": "新カード", "upgraded": False},
            {"id": 4, "name": "新カード+", "upgraded": True},
        ]
        _write_json(catalog_path, catalog)

        pcard_path = self.root / "pcard.json"
        pcard = [
            {
                "id": "p-card-old",
                "upgradeCount": 0,
                "name": "旧カード",
                "assetId": "asset-old",
                "isCharacterAsset": False,
            },
            {
                "id": "p-card-old",
                "upgradeCount": 1,
                "name": "旧カード+",
                "assetId": "asset-old",
                "isCharacterAsset": False,
            },
            {
                "id": "p-card-new",
                "upgradeCount": 0,
                "name": "新カード",
                "assetId": "asset-new",
                "isCharacterAsset": False,
            },
            {
                "id": "p-card-new",
                "upgradeCount": 1,
                "name": "新カード+",
                "assetId": "asset-new",
                "isCharacterAsset": False,
            },
        ]
        _write_json(pcard_path, pcard)

        official_manifest_path = self.root / "official-manifest.json"
        _write_json(
            official_manifest_path,
            {
                "revision": 45,
                "urlFormat": "https://official.invalid/{o}",
                "assetBundleList": [
                    {
                        "name": "asset-old",
                        "objectName": "old-object",
                        "size": 100,
                        "md5": "0" * 32,
                    },
                    {
                        "name": "asset-new",
                        "objectName": "new-object",
                        "size": 200,
                        "md5": "1" * 32,
                    },
                ],
            },
        )

        raw_art_root = self.root / "raw-art"
        raw_art_root.mkdir()
        raw_art_path = raw_art_root / "asset-new.png"
        Image.new("RGBA", (96, 96), (40, 80, 120, 255)).save(raw_art_path)
        raw_art_inventory_path = self.root / "raw-art-inventory.json"
        _write_json(
            raw_art_inventory_path,
            {
                "images": [
                    {
                        "asset_name": "asset-new",
                        "path": raw_art_path.name,
                        "sha256": _sha256(raw_art_path),
                        "width": 96,
                        "height": 96,
                        "mode": "RGBA",
                        "official_object_name": "new-object",
                        "official_bundle_size": 200,
                        "official_bundle_md5": "1" * 32,
                    }
                ],
                "duplicates": [],
            },
        )

        fixed_icon_root = self.root / "fixed-icons"
        fixed_icon_root.mkdir()
        Image.new("RGB", (130, 130), (50, 90, 130)).save(fixed_icon_root / "3.png")
        Image.new("RGB", (130, 130), (70, 110, 150)).save(fixed_icon_root / "4.png")

        base_dataset_root = self.root / "base-dataset"
        base_dataset_root.mkdir()
        base_crosswalk_path = base_dataset_root / "crosswalk.json"
        _write_json(
            base_crosswalk_path,
            [
                {
                    "business_id": 1,
                    "catalog_name": "旧カード",
                    "api_name": "旧カード",
                    "internal_id": "p-card-old",
                    "upgrade_count": 0,
                    "asset_id": "asset-old",
                    "is_character_asset": False,
                    "asset_variants": ["asset-old"],
                },
                {
                    "business_id": 2,
                    "catalog_name": "旧カード+",
                    "api_name": "旧カード+",
                    "internal_id": "p-card-old",
                    "upgrade_count": 1,
                    "asset_id": "asset-old",
                    "is_character_asset": False,
                    "asset_variants": ["asset-old"],
                },
            ],
        )
        base_dataset_manifest_path = base_dataset_root / "dataset_manifest.json"
        _write_json(
            base_dataset_manifest_path,
            {
                "schema_version": 1,
                "dataset_id": "base-fixture",
                "dataset_revision": "base",
                "scope": {"business_id_min": 1, "business_id_max": 2},
                "mapping": {
                    "crosswalk_path": base_crosswalk_path.name,
                    "crosswalk_sha256": _sha256(base_crosswalk_path),
                },
                "validation": {"status": "CLEAR"},
            },
        )

        base_gallery_manifest_path = self.root / "base-gallery-manifest.json"
        _write_json(
            base_gallery_manifest_path,
            {
                "schema_version": 1,
                "component": "fixture",
                "source": {
                    "dataset_manifest_sha256": _sha256(base_dataset_manifest_path),
                    "business_card_ids": [1, 2],
                    "business_card_id_count": 2,
                },
            },
        )
        return {
            "catalog_path": catalog_path,
            "pcard_path": pcard_path,
            "official_manifest_path": official_manifest_path,
            "raw_art_inventory_path": raw_art_inventory_path,
            "raw_art_root": raw_art_root,
            "raw_art_path": raw_art_path,
            "fixed_icon_root": fixed_icon_root,
            "base_gallery_manifest_path": base_gallery_manifest_path,
            "base_dataset_manifest_path": base_dataset_manifest_path,
        }

    def _published_ui_inputs(self) -> dict[str, Path]:
        original_root = self.root / "published-ui-originals"
        original_root.mkdir()
        catalog = json.loads(self.paths["catalog_path"].read_text(encoding="utf-8"))
        references = {}
        for row in catalog[2:]:
            business_id = row["id"]
            icon_path = self.paths["fixed_icon_root"] / f"{business_id}.png"
            with Image.open(icon_path) as image:
                original = image.convert("RGB").resize((150, 150))
            original_path = original_root / f"panel-{business_id}.png"
            original.save(original_path)
            cropped = original.crop((10, 10, 140, 140)).resize((130, 130), Image.Resampling.BICUBIC)
            cropped.save(icon_path, format="PNG", compress_level=9)
            references[str(business_id)] = {
                "business_id": business_id,
                "capture_provenance": "UNKNOWN",
                "crop_box": [10, 10, 140, 140],
                "dimensions": [130, 130],
                "frozen_at": "2026-09-05",
                "kind": "skill_card",
                "name": row["name"].removesuffix("+"),
                "original_dimensions": [150, 150],
                "original_file": original_path.name,
                "original_sha256": _sha256(original_path),
                "original_size": original_path.stat().st_size,
                "original_url": f"https://example.org/panel-{business_id}.png",
                "page_url": "https://example.org/published-cards",
                "png_sha256": _sha256(icon_path),
                "publisher": "Third-party test publisher",
                "resampling": "PILLOW_BICUBIC",
                "rgb_pixel_sha256": hashlib.sha256(cropped.tobytes()).hexdigest().upper(),
                "size": icon_path.stat().st_size,
                "upgraded": row["upgraded"],
            }
        provenance_path = self.root / "published-ui-provenance.json"
        _write_json(provenance_path, {
            "schema_version": 1,
            "source_type": "third_party_published_ui_crops",
            "references": references,
        })
        return {
            "fixed_icon_provenance_path": provenance_path,
            "published_ui_original_root": original_root,
        }

    def _build(self, output_name: str, **source_options: Path) -> object:
        return MATERIALIZER.build_extension_dataset(
            catalog_path=self.paths["catalog_path"],
            pcard_path=self.paths["pcard_path"],
            official_manifest_path=self.paths["official_manifest_path"],
            raw_art_inventory_path=self.paths["raw_art_inventory_path"],
            raw_art_root=self.paths["raw_art_root"],
            fixed_icon_root=self.paths["fixed_icon_root"],
            base_gallery_manifest_path=self.paths["base_gallery_manifest_path"],
            base_dataset_manifest_paths=[self.paths["base_dataset_manifest_path"]],
            output_dir=self.root / output_name,
            dataset_revision="pc-705100-0045",
            catalog_revision="a" * 40,
            **source_options,
        )

    def test_happy_path_emits_gallery_extension_contract(self) -> None:
        result = self._build("candidate")

        self.assertEqual(result.extension_business_ids, (3, 4))
        self.assertEqual(result.manifest["source_domain"], "OFFICIAL_RAW_CARD_ART")
        self.assertEqual(result.manifest["scope"]["business_ids"], [3, 4])
        self.assertEqual(result.manifest["validation"]["status"], "CLEAR")
        self.assertFalse(result.manifest["sources"]["credential_materialized"])
        self.assertEqual(result.manifest["sources"]["catalog"]["commit"], "a" * 40)
        self.assertEqual(result.manifest["sources"]["fixed_icons"], {
            "repository": MATERIALIZER.CATALOG_REPOSITORY,
            "commit": "a" * 40,
            "license": MATERIALIZER.CATALOG_LICENSE,
        })
        plan = GALLERY.load_dataset_plan(
            result.output_dir / "dataset_manifest.json",
            source_domain=GALLERY.SOURCE_DOMAIN_OFFICIAL_RAW_ART,
            require_explicit_id_set=True,
            inherited_business_ids=frozenset({1, 2}),
        )
        self.assertEqual(plan.business_ids, (3, 4))
        self.assertEqual(len(plan.samples), 2)

    def test_two_builds_are_byte_deterministic(self) -> None:
        first = self._build("candidate-one")
        second = self._build("candidate-two")

        first_files = sorted(path.relative_to(first.output_dir) for path in first.output_dir.rglob("*") if path.is_file())
        second_files = sorted(path.relative_to(second.output_dir) for path in second.output_dir.rglob("*") if path.is_file())
        self.assertEqual(first_files, second_files)
        for relative in first_files:
            self.assertEqual(
                (first.output_dir / relative).read_bytes(),
                (second.output_dir / relative).read_bytes(),
                relative,
            )

    def test_published_ui_records_true_source_and_rebuilds_identically(self) -> None:
        options = self._published_ui_inputs()
        first = self._build("published-one", **options)
        second = self._build("published-two", **options)
        expected_source = json.loads(options["fixed_icon_provenance_path"].read_text(encoding="utf-8"))
        self.assertEqual(first.manifest["sources"]["fixed_icons"], expected_source)
        self.assertEqual(
            first.manifest["sources"]["fixed_icon_provenance_sha256"],
            _sha256(options["fixed_icon_provenance_path"]),
        )
        for path in first.output_dir.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (second.output_dir / path.relative_to(first.output_dir)).read_bytes())

    def test_published_ui_rejects_rehashed_icon_that_does_not_replay(self) -> None:
        options = self._published_ui_inputs()
        icon_path = self.paths["fixed_icon_root"] / "4.png"
        changed = Image.new("RGB", (130, 130), (10, 25, 15))
        changed.save(icon_path, compress_level=9)
        provenance_path = options["fixed_icon_provenance_path"]
        source = json.loads(provenance_path.read_text(encoding="utf-8"))
        source["references"]["4"].update({
            "png_sha256": _sha256(icon_path),
            "rgb_pixel_sha256": hashlib.sha256(changed.tobytes()).hexdigest().upper(),
            "size": icon_path.stat().st_size,
        })
        _write_json(provenance_path, source)
        with self.assertRaises(MATERIALIZER.ExtensionDatasetError):
            self._build("blocked-published-replay", **options)
        self.assertFalse((self.root / "blocked-published-replay").exists())

    def test_published_ui_rejects_upgrade_state_mismatch(self) -> None:
        options = self._published_ui_inputs()
        provenance_path = options["fixed_icon_provenance_path"]
        source = json.loads(provenance_path.read_text(encoding="utf-8"))
        source["references"]["4"]["upgraded"] = False
        _write_json(provenance_path, source)
        with self.assertRaises(MATERIALIZER.ExtensionDatasetError):
            self._build("blocked-published-identity", **options)
        self.assertFalse((self.root / "blocked-published-identity").exists())

    def test_published_ui_options_must_be_paired(self) -> None:
        options = self._published_ui_inputs()
        for option, path in options.items():
            with self.subTest(option=option), self.assertRaisesRegex(
                MATERIALIZER.ExtensionDatasetError, "must be supplied together"
            ):
                self._build(f"blocked-{option}", **{option: path})

    def test_old_identity_field_drift_fails_closed(self) -> None:
        catalog = json.loads(self.paths["catalog_path"].read_text(encoding="utf-8"))
        pcard = json.loads(self.paths["pcard_path"].read_text(encoding="utf-8"))
        catalog[0]["name"] = "改変カード"
        pcard[0]["name"] = "改変カード"
        _write_json(self.paths["catalog_path"], catalog)
        _write_json(self.paths["pcard_path"], pcard)

        with self.assertRaisesRegex(
            MATERIALIZER.ExtensionDatasetError,
            "identity fields changed",
        ):
            self._build("blocked-old-drift")
        self.assertFalse((self.root / "blocked-old-drift").exists())

    def test_canonical_title_correction_keeps_historical_crosswalk_and_replays_lineage(self) -> None:
        manifest_path = self.paths["base_dataset_manifest_path"]
        crosswalk_path = manifest_path.parent / "crosswalk.json"
        rows = json.loads(crosswalk_path.read_text(encoding="utf-8"))
        rows[1]["catalog_name"] = "旧カード"
        _write_json(crosswalk_path, rows)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["mapping"]["crosswalk_sha256"] = _sha256(crosswalk_path)
        _write_json(manifest_path, manifest)
        gallery_path = self.paths["base_gallery_manifest_path"]
        gallery = json.loads(gallery_path.read_text(encoding="utf-8"))
        gallery["source"]["dataset_manifest_sha256"] = _sha256(manifest_path)
        _write_json(gallery_path, gallery)
        frozen_bytes = crosswalk_path.read_bytes()

        result = self._build("canonical-title")
        corrections = result.manifest["mapping"]["catalog_name_corrections"]
        self.assertEqual(len(corrections), 1)
        self.assertEqual(corrections[0]["previous"], rows[1])
        self.assertEqual(corrections[0]["current"]["catalog_name"], "旧カード+")
        self.assertEqual(crosswalk_path.read_bytes(), frozen_bytes)
        gallery["source"]["dataset_manifest_mode"] = "EXTENSION"
        gallery["source"]["dataset_manifest_sha256"] = _sha256(result.output_dir / "dataset_manifest.json")
        gallery["build"] = {"base_dataset_lineage_manifest_sha256s": [_sha256(manifest_path)]}
        effective = MATERIALIZER._load_base_crosswalk_lineage(
            gallery, [manifest_path, result.output_dir / "dataset_manifest.json"],
        )
        self.assertEqual(effective[2]["catalog_name"], "旧カード+")
        self.assertEqual(effective[2]["api_name"], rows[1]["api_name"])

    def test_non_contiguous_append_fails_closed(self) -> None:
        catalog = json.loads(self.paths["catalog_path"].read_text(encoding="utf-8"))
        catalog[2]["id"] = 4
        catalog[3]["id"] = 5
        _write_json(self.paths["catalog_path"], catalog)

        with self.assertRaisesRegex(
            MATERIALIZER.ExtensionDatasetError,
            "contiguous append-only",
        ):
            self._build("blocked-non-append")
        self.assertFalse((self.root / "blocked-non-append").exists())

    def test_missing_raw_art_fails_without_partial_output(self) -> None:
        self.paths["raw_art_path"].unlink()

        with self.assertRaisesRegex(
            MATERIALIZER.ExtensionDatasetError,
            "source file is unavailable",
        ):
            self._build("blocked-missing-art")
        self.assertFalse((self.root / "blocked-missing-art").exists())

    def test_raw_art_hash_mismatch_fails_closed(self) -> None:
        Image.new("RGBA", (96, 96), (200, 10, 10, 255)).save(self.paths["raw_art_path"])

        with self.assertRaisesRegex(
            MATERIALIZER.ExtensionDatasetError,
            "SHA-256 mismatch",
        ):
            self._build("blocked-hash-mismatch")
        self.assertFalse((self.root / "blocked-hash-mismatch").exists())


if __name__ == "__main__":
    unittest.main()
