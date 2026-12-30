from __future__ import annotations

import io
import sys
import json
import uuid
import shutil
import hashlib
import zipfile
import unittest
import importlib.util
from typing import Any
from pathlib import Path
from unittest.mock import patch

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

    def _role_case(self, *, mixed=False, roles=("zoe",), supplied=None):
        """Two old grade rows, one deprecated alias and arbitrary future idol suffixes."""

        def read(key):
            return json.loads(self.paths[key].read_bytes())

        catalog = read("catalog_path")
        cards = read("pcard_path")
        if not mixed:
            catalog, cards = catalog[:2], cards[:2]
        for row in cards[:2]:
            row.update(isCharacterAsset=True, libraryHidden=False, isRefine=False)
        _write_json(self.paths["catalog_path"], catalog)
        _write_json(self.paths["pcard_path"], cards)
        old = ["asset-old-nasr", "asset-old-vet"]
        base_path = self.paths["base_dataset_manifest_path"]
        mapping = base_path.parent / "crosswalk.json"
        old_rows = json.loads(mapping.read_bytes())
        for row in old_rows:
            row.update(is_character_asset=True, asset_variants=old)
        _write_json(mapping, old_rows)
        art = base_path.parent / "art"
        art.mkdir(exist_ok=True)
        official = read("official_manifest_path")
        objects = [r for r in official["assetBundleList"] if r["name"] == "asset-new"]
        inventory = read("raw_art_inventory_path")
        inventory["images"] = [r for r in inventory["images"] if mixed and r["asset_name"] == "asset-new"]
        accepted = []
        for name in old + ["asset-old-" + role for role in roles]:
            value = hashlib.md5(name.encode(), usedforsecurity=False).hexdigest()
            objects.append({"name": name, "objectName": name + "_pc", "size": 100, "md5": value})
            if name not in old and supplied is not None and name.removeprefix("asset-old-") not in supplied:
                continue
            file = (art if name in old else self.paths["raw_art_root"]) / (name + ".webp")
            Image.new("RGB", (512, 512), "#" + value[:6]).save(file, lossless=True)
            item = {
                "asset_name": name,
                "path": file.name,
                "sha256": _sha256(file),
                "official_object_name": name + "_pc",
                "official_bundle_md5": value,
                "official_bundle_size": 100,
            }
            (accepted if name in old else inventory["images"]).append(item)
        base = read("base_dataset_manifest_path")
        base["art"] = {"root": "art", "count": len(accepted), "images": accepted}
        base["mapping"]["crosswalk_sha256"] = _sha256(mapping)
        _write_json(base_path, base)
        gallery = read("base_gallery_manifest_path")
        gallery["source"]["dataset_manifest_sha256"] = _sha256(base_path)
        _write_json(self.paths["base_gallery_manifest_path"], gallery)
        official["assetBundleList"] = objects
        _write_json(self.paths["official_manifest_path"], official)
        _write_json(self.paths["raw_art_inventory_path"], inventory)
        self.role_catalog = self.root / "catalog.tables"
        self.tables = {
            "Character": [{"id": role, "isPlayable": role != "nasr"} for role in ("vet", "nasr", "zoe", "aya")],
            "ProduceCard": cards[:2],
        }
        self._write_role_tables()
        self.classification = {
            "cards": [
                {
                    "business_id": r["business_id"],
                    "internal_id": r["internal_id"],
                    "asset_id": r["asset_id"],
                    "name": r["catalog_name"],
                    "upgraded": bool(r["upgrade_count"]),
                    "source": {},
                }
                for r in old_rows
            ]
        }
        self.bindings = {("p-card-old", grade): ("asset-old", True, set(old)) for grade in (0, 1)}

    def _write_role_tables(self, revision="new-character"):
        hashes = {}
        with zipfile.ZipFile(self.role_catalog, "w") as archive:
            for key, rows in self.tables.items():
                data = b"".join((json.dumps([r["id"], r.get("upgradeCount", -1), i, r]) + "\n").encode() for i, r in enumerate(rows))
                hashes[key] = hashlib.sha256(data).hexdigest()
                archive.writestr(f"tables/{key}.jsonl", data)
            snapshot = {"commit": revision, "table_counts": {key: len(rows) for key, rows in self.tables.items()}}
            archive.writestr("stored-metadata.json", json.dumps([["snapshot", json.dumps(snapshot)], ["table_sha256", json.dumps(hashes)]]))

    def _read_role_art(self, directory, pin):
        from skill_card_role_art import load_role_art

        return load_role_art(directory, pin, self.classification, self.bindings)

    def test_role_only_adds_multiple_idols_without_issuing_icons_or_training_rows(self):
        self._role_case(roles=("zoe", "aya"))
        result = self._build("role-only", role_catalog=self.role_catalog)
        self.assertEqual(result.extension_business_ids, ())
        self.assertEqual(result.role_art_dir, result.output_dir)
        self.assertFalse((result.output_dir / "icons").exists())
        self.assertEqual(result.manifest["scope"], {"business_ids": [1, 2], "roles": ["aya", "zoe"]})
        self.assertEqual(result.manifest["validation"]["status"], "LOCAL_VALIDATION_ONLY")
        path = result.output_dir / "dataset_manifest.json"
        with self.assertRaises(GALLERY.GalleryBuildError):
            GALLERY.load_dataset_plan(path, source_domain=GALLERY.SOURCE_DOMAIN_OFFICIAL_RAW_ART)
        rows = json.loads((result.role_art_dir / "crosswalk.json").read_bytes())
        self.assertEqual([r["upgrade_count"] for r in rows], [0, 1])
        for row in rows:
            self.assertEqual(row["asset_variants"], ["asset-old-nasr", "asset-old-vet", "asset-old-aya", "asset-old-zoe"])
        payloads = self._read_role_art(result.role_art_dir, _sha256(path))
        self.assertEqual(set(payloads), {"asset-old-zoe", "asset-old-aya"})
        for name, image in payloads.items():
            self.assertEqual(image, (self.paths["raw_art_root"] / (name + ".webp")).read_bytes())
        self.assertEqual(self.bindings["p-card-old", 0][2], {"asset-old-nasr", "asset-old-vet"})

    def test_role_and_new_card_coexist_without_bypassing_new_card_checks(self):
        self._role_case(mixed=True)
        with self.assertRaisesRegex(MATERIALIZER.ExtensionDatasetError, "identity fields changed"):
            self._build("missing-role-proof")
        result = self._build("mixed", role_catalog=self.role_catalog)
        self.assertEqual(result.extension_business_ids, (3, 4))
        self.assertEqual(result.role_art_dir, result.output_dir / "role_art")
        self.assertEqual(result.manifest["art"]["count"], 1)
        self.assertEqual(result.manifest["icons"]["count"], 2)
        info = result.manifest["sources"]["role_art"]
        self.assertEqual(info["manifest_sha256"], _sha256(result.output_dir / info["path"]))
        self.assertEqual(set(self._read_role_art(result.role_art_dir, info["manifest_sha256"])), {"asset-old-zoe"})
        plan = GALLERY.load_dataset_plan(
            result.output_dir / "dataset_manifest.json",
            source_domain=GALLERY.SOURCE_DOMAIN_OFFICIAL_RAW_ART,
            require_explicit_id_set=True,
            inherited_business_ids=frozenset({1, 2}),
        )
        self.assertEqual(plan.business_ids, (3, 4))
        (self.paths["fixed_icon_root"] / "4.png").unlink()
        with self.assertRaisesRegex(MATERIALIZER.ExtensionDatasetError, "fixed PNG"):
            self._build("no-icon", role_catalog=self.role_catalog)
        self.assertFalse((self.root / "no-icon").exists())

    def test_next_idol_inherits_exact_prior_bytes_and_cannot_delete_or_replace_a_role(self):
        self._role_case()
        prior = self._build("prior", role_catalog=self.role_catalog).role_art_dir
        old_file = prior / "art/asset-old-zoe.webp"
        pin = _sha256(prior / "dataset_manifest.json")
        options = {"role_catalog": self.role_catalog, "base_role_art": (prior, pin)}
        self._role_case(roles=("zoe", "aya"), supplied={"aya"})
        next_batch = self._build("next", **options)
        self.assertEqual(old_file.read_bytes(), (next_batch.role_art_dir / "art" / old_file.name).read_bytes())
        for row in json.loads((next_batch.role_art_dir / "crosswalk.json").read_bytes()):
            self.assertEqual(row["added_variants"], ["asset-old-zoe", "asset-old-aya"])
        for label, roles, supplied in [("deleted", ("aya",), {"aya"}), ("replace", ("aya", "zoe"), {"aya", "zoe"}), ("empty", ("zoe",), set())]:
            self._role_case(roles=roles, supplied=supplied)
            with self.subTest(label=label), self.assertRaises(MATERIALIZER.ExtensionDatasetError):
                self._build(label, **options)
        self._role_case(roles=("zoe", "aya"), supplied={"aya"})
        old_file.write_bytes(b"changed")
        with self.assertRaisesRegex(MATERIALIZER.ExtensionDatasetError, "SHA-256"):
            self._build("tampered", **options)

    def test_role_rejects_changed_grade_hidden_asset_inactive_character_and_missing_proof(self):
        for label in ("unknown", "inactive", "hidden", "moved", "missing", "renamed", "non-role", "refinement"):
            self._role_case()
            row = self.tables["ProduceCard"][1]
            if label == "unknown":
                self.tables["Character"][2]["id"] = "other"
            elif label == "inactive":
                self.tables["Character"][2]["isPlayable"] = False
            elif label == "missing":
                self.tables["ProduceCard"].pop()
            else:
                row.update(
                    {
                        "hidden": {"libraryHidden": True},
                        "moved": {"assetId": "other"},
                        "renamed": {"name": "other"},
                        "non-role": {"isCharacterAsset": False},
                        "refinement": {"isRefine": True},
                    }[label]
                )
            self._write_role_tables()
            with self.subTest(label=label), self.assertRaises(MATERIALIZER.ExtensionDatasetError):
                self._build(label, role_catalog=self.role_catalog)
            self.assertFalse((self.root / label).exists())
        self._role_case(supplied=set())
        with self.assertRaisesRegex(MATERIALIZER.ExtensionDatasetError, "Missing verified original"):
            self._build("no-image", role_catalog=self.role_catalog)

    def test_role_rejects_previous_image_drift_and_non_role_identity_changes(self):
        original = {key: self.paths[key].read_bytes() for key in ("catalog_path", "pcard_path")}
        for fault in ("old-bytes", "lost-alias", "raw-bytes", "swapped-id", "old-object", "old-title"):
            self._role_case()
            official = json.loads(self.paths["official_manifest_path"].read_bytes())
            objects = official["assetBundleList"]
            if fault == "old-bytes":
                (self.paths["base_dataset_manifest_path"].parent / "art/asset-old-vet.webp").write_bytes(b"wrong")
            elif fault == "raw-bytes":
                (self.paths["raw_art_root"] / "asset-old-zoe.webp").write_bytes(b"wrong")
            elif fault == "lost-alias":
                objects[:] = [o for o in objects if o["name"] != "asset-old-nasr"]
            elif fault == "old-object":
                next(o for o in objects if o["name"] == "asset-old-vet")["objectName"] = "changed"
            else:
                catalog = json.loads(self.paths["catalog_path"].read_bytes())
                cards = json.loads(self.paths["pcard_path"].read_bytes())
                if fault == "old-title":
                    catalog[0]["name"] = cards[0]["name"] = "改変"
                else:
                    cards[0]["id"] = "wrong"
                _write_json(self.paths["catalog_path"], catalog)
                _write_json(self.paths["pcard_path"], cards)
            _write_json(self.paths["official_manifest_path"], official)
            with self.subTest(fault=fault), self.assertRaises(MATERIALIZER.ExtensionDatasetError):
                self._build(fault, role_catalog=self.role_catalog)
            # The next subcase starts from fresh accepted identities.
            for key, body in original.items():
                self.paths[key].write_bytes(body)

    def test_pinned_sprite_original_and_new_official_role_survive_master_change(self):
        self._role_case(supplied=set())
        self.tables["Tower"] = [{"id": f"tower-{k}", "characterId": k} for k in ("vet", "zoe")]
        self._write_role_tables()
        directory = self.root / "sprites"
        directory.mkdir()
        manifest = directory / "dataset_manifest.json"
        archive = directory / "skill_cards.zip"
        members = {}
        with zipfile.ZipFile(archive, "w") as z:
            for suffix, color in [("vet", "blue"), ("zoe", "red")]:
                name = f"asset-old-{suffix}.png"
                data = io.BytesIO()
                Image.new("RGBA", (256, 256), color).save(data, format="PNG")
                raw = data.getvalue()
                z.writestr(name, raw)
                members["skill_cards/" + name] = {"size": len(raw), "md5": hashlib.md5(raw, usedforsecurity=False).hexdigest()}
        _write_json(manifest, {"version": "new-character", "files": members})
        # Import through the same path as the builder, including direct unittest invocation.
        with self.assertRaisesRegex(MATERIALIZER.ExtensionDatasetError, "sprite release"):
            self._build("wrong-version", role_catalog=self.role_catalog, role_sprites=directory)
        from skill_card_role_art import formation

        with patch.multiple(
            formation,
            SPRITE_MASTER="new-character",
            SPRITE_MANIFEST=_sha256(manifest).lower(),
            SPRITE_ARCHIVE=_sha256(archive).lower(),
            SPRITE_DATASET="kaa-game-data/skill_cards@new-character",
        ):
            prior = self._build("first", role_catalog=self.role_catalog, role_sprites=directory).role_art_dir
            pin = _sha256(prior / "dataset_manifest.json")
            self.assertEqual(self._read_role_art(prior, pin), {"asset-old-zoe": raw})
            archive.write_bytes(b"damaged")
            with self.assertRaisesRegex(MATERIALIZER.ExtensionDatasetError, "archive SHA-256 mismatch"):
                self._build("wrong-payload", role_catalog=self.role_catalog, role_sprites=directory)
            self._role_case(roles=("zoe", "aya"), supplied={"aya"})
            self._write_role_tables("future")
            result = self._build("later", role_catalog=self.role_catalog, base_role_art=(prior, pin))
            restored = self._read_role_art(result.role_art_dir, _sha256(result.role_art_dir / "dataset_manifest.json"))
            self.assertEqual(restored["asset-old-zoe"], raw)
            self.assertEqual(restored["asset-old-aya"], (self.paths["raw_art_root"] / "asset-old-aya.webp").read_bytes())

    def test_rehashed_display_thumbnail_cannot_supply_the_256px_role_reader(self):
        self._role_case()
        photo = self.paths["raw_art_root"] / "asset-old-zoe.webp"
        Image.new("RGB", (72, 72), "orange").save(photo, lossless=True)
        inventory_path = self.paths["raw_art_inventory_path"]
        inventory = json.loads(inventory_path.read_bytes())
        inventory["images"][0]["sha256"] = _sha256(photo)
        _write_json(inventory_path, inventory)
        with self.assertRaisesRegex(MATERIALIZER.ExtensionDatasetError, "Invalid role illustration"):
            self._build("thumbnail", role_catalog=self.role_catalog)
        self.assertFalse((self.root / "thumbnail").exists())

    def test_role_reader_refuses_wrong_parent_grade_pin_and_tampered_files(self):
        self._role_case()
        folder = self._build("batch", role_catalog=self.role_catalog).role_art_dir
        pin = _sha256(folder / "dataset_manifest.json")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self._read_role_art(folder, "0" * 64)
        self.bindings["p-card-old", 1][2].remove("asset-old-nasr")
        with self.assertRaisesRegex(ValueError, "identity"):
            self._read_role_art(folder, pin)
        self.bindings["p-card-old", 1][2].add("asset-old-nasr")
        self.classification["cards"][1]["upgraded"] = False
        with self.assertRaisesRegex(ValueError, "identity"):
            self._read_role_art(folder, pin)
        self.classification["cards"][1]["upgraded"] = True
        extra = folder / "art/unexpected.png"
        extra.write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "surplus"):
            self._read_role_art(folder, pin)
        extra.unlink()
        (folder / "art/asset-old-zoe.webp").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self._read_role_art(folder, pin)

    def test_role_publish_retries_a_windows_lock_but_never_replaces_a_competing_directory(self):
        staged = self.root / "staged"
        staged.mkdir()
        expected = self.root / "published"
        busy = PermissionError("sharing violation")
        busy.winerror = 5
        with patch.object(MATERIALIZER.os, "replace", side_effect=[busy, None]) as publish, patch.object(MATERIALIZER.time, "sleep"):
            MATERIALIZER._finish_dataset(staged, expected)
            self.assertEqual(publish.call_count, 2)
        with patch.object(MATERIALIZER.os, "replace", side_effect=busy) as publish, patch.object(
            MATERIALIZER.time, "sleep", side_effect=lambda _: expected.mkdir()
        ):
            with self.assertRaises(FileExistsError):
                MATERIALIZER._finish_dataset(staged, expected)
            self.assertEqual(publish.call_count, 1)
        self.assertTrue(staged.is_dir())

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
