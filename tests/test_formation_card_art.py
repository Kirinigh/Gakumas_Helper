import io
import json
import hashlib
import zipfile
import tempfile
import unittest
import importlib.util
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("formation_art", ROOT / "tools/card-embedding/build_formation_card_art.py")
BUILDER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILDER)

SHARED = "img_general_skillcard_sup-1_001"
ROLE = "img_general_skillcard_act-2_002"


def digest(data):
    return hashlib.sha256(data).hexdigest().upper()


def write_json(path, value):
    data = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(data)
    return digest(data)


def webp(color, size=(96, 96)):
    buffer = io.BytesIO()
    Image.new("RGBA", size, color).save(buffer, "WEBP", lossless=True)
    return buffer.getvalue()


class FormationArtTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "managed" / "card-art"
        self.catalog = self.root / "catalog.tables"
        self.classification = self.root / "classification.json"
        self.roles = ["aa", "bb", "cc"]
        self.cards = [
            {"id": "shared", "upgradeCount": 0, "assetId": SHARED, "isCharacterAsset": False},
            *[
                {"id": "role", "upgradeCount": grade, "assetId": ROLE, "isCharacterAsset": True, "libraryHidden": grade == 3}
                for grade in range(4)
            ],
        ]
        self.write_catalog()
        red, blue = webp((200, 20, 30, 160)), webp((10, 20, 180, 200))
        self.add_dataset("first", {SHARED: red}, [(1, "shared", 0, SHARED)])
        self.add_dataset(
            "extra",
            {ROLE + "-aa": blue, ROLE + "-bb": red, ROLE + "-cc": blue, ROLE + "-old": red},
            [(2, "role", 0, ROLE), (3, "role", 1, ROLE)],
        )
        self.pin()

    def write_catalog(self, *, wrong_role=False, bad_hash=False, appended=0):
        towers = [{"id": f"tower_001-{role}", "characterId": role} for role in self.roles]
        if wrong_role:
            towers[0]["characterId"] = self.roles[1]
        tables = {"Tower": towers, "ProduceCard": self.cards}
        snapshot = {"commit": "fixture", "table_counts": {key: len(rows) for key, rows in tables.items()}}
        if appended:
            snapshot["arena_additions"] = {"ProduceCard": appended}
        hashes = {}
        with zipfile.ZipFile(self.catalog, "w") as z:
            for table, rows in tables.items():
                encoded = b"".join((json.dumps([r["id"], r.get("upgradeCount", -1), i, r]) + "\n").encode() for i, r in enumerate(rows))
                hashes[table] = digest(encoded + b"invalid" if bad_hash else encoded)
                z.writestr(f"tables/{table}.jsonl", encoded)
            z.writestr("stored-metadata.json", json.dumps([["snapshot", json.dumps(snapshot)], ["table_sha256", json.dumps(hashes)]]))

    def add_dataset(self, label, data, identities):
        root = self.root / label
        (root / "art").mkdir(parents=True)
        rows = []
        for name, raw in data.items():
            (root / "art" / (name + ".webp")).write_bytes(raw)
            rows.append({"asset_name": name, "path": name + ".webp", "width": 96, "height": 96, "mode": "RGBA", "sha256": digest(raw)})
        crosswalk = [
            {
                "business_id": bid,
                "internal_id": cid,
                "upgrade_count": grade,
                "is_character_asset": asset == ROLE,
                "asset_id": asset,
                "asset_variants": list(data),
            }
            for bid, cid, grade, asset in identities
        ]
        write_json(
            root / "dataset_manifest.json",
            {
                "dataset_id": label,
                "mapping": {"crosswalk_sha256": write_json(root / "crosswalk.json", crosswalk)},
                "validation": {"status": "CLEAR"},
                "art": {"root": "art", "images": rows, "count": len(rows)},
                "sources": {"official_asset_server": {"redistribution": "local validation only"}},
            },
        )

    def pin(self):
        datasets, cards = [], []
        self.datasets = [self.root / "first", self.root / "extra"]
        for root in self.datasets:
            datasets.append({"dataset_id": root.name, "manifest_sha256": digest((root / "dataset_manifest.json").read_bytes())})
            for row in json.loads((root / "crosswalk.json").read_bytes()):
                cards.append(
                    {
                        "business_id": row["business_id"],
                        "internal_id": row["internal_id"],
                        "upgraded": bool(row["upgrade_count"]),
                        "asset_id": row["asset_id"],
                    }
                )
        cards.append({"business_id": 4, "internal_id": None, "upgraded": False, "asset_id": None})
        write_json(self.classification, {"revision": "fixture", "sources": {"datasets": datasets}, "cards": cards})

    def build(self, verify=False):
        return BUILDER.build(self.catalog, self.classification, self.datasets, self.output, verify)

    def set_sources(self, dataset, sources):
        path = self.root / dataset / "dataset_manifest.json"
        manifest = json.loads(path.read_bytes())
        if sources is None:
            manifest.pop("sources", None)
        else:
            manifest["sources"] = sources
        write_json(path, manifest)

    def sprite_fixture(self):
        self.roles.append("hkne")
        self.refine = "img_general_skillcard_ref-1_096"
        self.cards.extend(
            dict(id="p_card-01-ref-1_096", assetId=self.refine, isRefine=True, libraryHidden=True, isCharacterAsset=False, upgradeCount=grade)
            for grade in (0, 1)
        )
        self.write_catalog()
        self.sprite = self.root / "display"
        self.sprite.mkdir()
        self.datasets.insert(0, self.sprite)
        self.archive = self.sprite / "skill_cards.zip"
        self.source = self.sprite / "dataset_manifest.json"
        files = {}
        with zipfile.ZipFile(self.archive, "w") as z:
            for i, name in enumerate([SHARED, self.refine, *(ROLE + "-" + role for role in self.roles)]):
                stream = io.BytesIO()
                mode = "RGB" if name == self.refine else "RGBA"
                Image.new(mode, (256, 256), (10 + i, 180, 80)).save(stream, "PNG")
                data = stream.getvalue()
                z.writestr(name + ".png", data)
                files["skill_cards/" + name + ".png"] = {"size": len(data), "md5": hashlib.md5(data, usedforsecurity=False).hexdigest()}
        manifest = write_json(self.source, {"version": "fixture", "files": files})
        self.enterContext(
            patch.multiple(BUILDER, SPRITE_MASTER="fixture", SPRITE_MANIFEST=manifest, SPRITE_ARCHIVE=digest(self.archive.read_bytes()))
        )

    def test_display_supplement_is_separate_from_classifier_and_restricted_to_gaps(self):
        self.build()
        old = {p.name: p.read_bytes() for p in self.output.iterdir()}
        self.output = self.root / "with-sprites"
        self.sprite_fixture()
        report = self.build()
        self.assertEqual([r["selected_names"] for r in report["datasets"]], [1, 3, 2])
        self.assertEqual([report[k] for k in ("definitions", "positions", "names", "png", "aliases")], [7, 28, 6, 4, 2])
        extra = report["datasets"][-1]
        self.assertEqual((extra["source_type"], extra["role_variants"], extra["hidden_refinements"]), ("formation_display_only", 1, 1))
        self.assertIsNone(extra["redistribution"])
        self.assertEqual(report["usage"], "LOCAL_VALIDATION_ONLY")
        for filename, data in old.items():
            self.assertEqual((self.output / filename).read_bytes(), data)
        for name in (ROLE + "-hkne", self.refine):
            with Image.open(self.output / (name + ".png")) as im:
                self.assertEqual((im.mode, im.size), ("RGBA", (72, 72)))
        self.assertEqual(self.build(verify=True)["action"], "verify")
        with self.assertRaisesRegex(ValueError, "Cannot replace"):
            BUILDER.render({ROLE}, {ROLE: None}, {ROLE: b"other"})

    def test_appended_arena_cards_require_primary_art_not_a_new_sprite_release(self):
        self.sprite_fixture()
        asset = "img_general_skillcard_new"
        self.add_dataset("new", {asset: webp((10, 20, 30, 160))}, [(5, "new", 0, asset), (6, "new", 1, asset)])
        folder = self.root / "new"
        self.datasets.append(folder)
        classification = json.loads(self.classification.read_bytes())
        classification["sources"]["datasets"].append({
            "dataset_id": "new", "manifest_sha256": digest((folder / "dataset_manifest.json").read_bytes())})
        for grade in range(2):
            classification["cards"].append(dict(business_id=5 + grade, internal_id="new", upgraded=bool(grade), asset_id=asset))
        write_json(self.classification, classification)
        self.cards.extend(dict(id="new", assetId=asset, isCharacterAsset=False, upgradeCount=g) for g in range(4))
        self.write_catalog(appended=4)
        report = self.build()
        self.assertEqual((report["names"], report["datasets"][-1]["art_names"]), (7, 6))
        self.assertTrue((self.output / (asset + ".png")).is_file())
        self.cards[-1]["assetId"] = self.refine
        self.write_catalog(appended=4)
        with self.assertRaisesRegex(ValueError, "Unbound card or changed art"):
            self.build(verify=True)

    def test_display_source_never_grants_its_own_use(self):
        for label in ("first", "extra"):
            self.set_sources(label, {"official_asset_server": {"redistribution": "PUBLIC_DISPLAY"}})
        self.pin()
        self.sprite_fixture()
        self.assertEqual(self.build()["usage"], "LOCAL_VALIDATION_ONLY")

    def test_missing_primary_and_unreviewed_suffixes_still_fail_with_sprites(self):
        self.sprite_fixture()
        self.datasets.append(self.sprite)
        with self.assertRaisesRegex(ValueError, "Duplicate display"):
            self.build()
        self.datasets.pop()
        primary = self.datasets.pop()
        with self.assertRaisesRegex(ValueError, "Missing datasets"):
            self.build()
        self.datasets.append(primary)
        self.roles.append("unreviewed")
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "missing variants"):
            self.build()
        self.roles.pop()
        self.write_catalog()
        (primary / "art" / (ROLE + "-aa.webp")).unlink()
        with self.assertRaises(FileNotFoundError):
            self.build()
        self.assertFalse(self.output.exists())

    def test_no_unbound_ordinary_card_or_incomplete_refinement(self):
        self.sprite_fixture()
        original = self.cards[-1].copy()
        for key, value in (
            ("libraryHidden", False),
            ("isRefine", False),
            ("isCharacterAsset", True),
            ("id", "ordinary"),
            ("assetId", SHARED),
            ("upgradeCount", 2),
        ):
            with self.subTest(field=key):
                self.cards[-1] = {**original, key: value}
                self.write_catalog()
                with self.assertRaisesRegex(ValueError, "Unbound card"):
                    self.build()
        self.cards.pop()
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "Incomplete hidden refinement pair"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_display_release_pins_archive_manifest_and_member(self):
        self.sprite_fixture()
        with patch.object(BUILDER, "SPRITE_MASTER", "wrong"):
            with self.assertRaisesRegex(ValueError, "does not match this catalog"):
                self.build()
        with self.archive.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "archive SHA-256"):
            self.build()
        manifest = json.loads(self.source.read_bytes())
        del manifest["files"]["skill_cards/" + SHARED + ".png"]
        revised = write_json(self.source, manifest)
        with self.assertRaisesRegex(ValueError, "manifest: SHA-256"):
            self.build()
        with patch.object(BUILDER, "SPRITE_MANIFEST", revised):
            with self.assertRaisesRegex(ValueError, "full tower inventory"):
                self.build()
        self.assertFalse(self.output.exists())

    def test_sprite_member_check_survives_repacked_archive(self):
        self.sprite_fixture()
        manifest = json.loads(self.source.read_bytes())
        manifest["files"]["skill_cards/" + self.refine + ".png"]["md5"] = "a" * 32
        with patch.object(BUILDER, "SPRITE_MANIFEST", write_json(self.source, manifest)):
            with self.assertRaisesRegex(ValueError, "differs from manifest"):
                self.build()
        with zipfile.ZipFile(self.archive, "a") as z:
            z.writestr("../hidden.png", b"not a member")
        with patch.multiple(BUILDER, SPRITE_MANIFEST=digest(self.source.read_bytes()), SPRITE_ARCHIVE=digest(self.archive.read_bytes())):
            with self.assertRaisesRegex(ValueError, "file list"):
                self.build()
        self.assertFalse(self.output.exists())

    def test_usage_requires_explicit_grant_even_for_an_alias_only_source(self):
        public = {"official_asset_server": {"redistribution": "PUBLIC_DISPLAY"}}
        self.set_sources("extra", public)
        self.pin()
        mixed = self.build()
        self.assertEqual(mixed["usage"], "LOCAL_VALIDATION_ONLY")
        self.assertEqual([r["selected_names"] for r in mixed["datasets"]], [1, 3])
        self.assertIn(SHARED, json.loads((self.output / "aliases.json").read_bytes()))
        self.set_sources("first", public)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.build(verify=True)
        self.pin()
        self.assertEqual(self.build(verify=True)["usage"], "PUBLIC_DISPLAY")
        for sources in (
            None,
            {},
            {"official_asset_server": {}},
            {"official_asset_server": "PUBLIC_DISPLAY"},
            {"official_asset_server": {"redistribution": False}},
            {"official_asset_server": {"redistribution": "DISABLED"}},
            {"official_asset_server": {"redistribution": "public_display"}},
        ):
            with self.subTest(sources=sources):
                self.set_sources("first", sources)
                self.pin()
                self.assertEqual(self.build(verify=True)["usage"], "LOCAL_VALIDATION_ONLY")

    def test_usage_ignores_unselected_batches_without_dropping_their_pins(self):
        self.cards = self.cards[1:]
        self.write_catalog()
        self.set_sources("extra", {"official_asset_server": {"redistribution": "PUBLIC_DISPLAY"}})
        self.pin()
        report = self.build()
        self.assertEqual(report["usage"], "PUBLIC_DISPLAY")
        self.assertEqual([(row["dataset"], row["selected_names"]) for row in report["datasets"]], [("first", 0), ("extra", 3)])
        pins = json.loads(self.classification.read_bytes())["sources"]["datasets"]
        self.assertEqual([row["manifest_sha256"] for row in report["datasets"]], [pin["manifest_sha256"] for pin in pins])

    def test_usage_never_attributes_permission_to_an_empty_selection(self):
        self.assertEqual(BUILDER._usage([]), "LOCAL_VALIDATION_ONLY")
        self.assertEqual(BUILDER._usage([{"selected_names": 0, "redistribution": "PUBLIC_DISPLAY"}]), "LOCAL_VALIDATION_ONLY")

    def test_offline_all_roles_and_grades_share_only_exact_illustrations(self):
        result = self.build()
        self.assertEqual(result["usage"], "LOCAL_VALIDATION_ONLY")
        self.assertEqual(result["datasets"][0]["redistribution"], "local validation only")
        self.assertEqual([result[k] for k in ("definitions", "positions", "names", "png", "aliases")], [5, 15, 4, 2, 2])
        aliases = json.loads((self.output / "aliases.json").read_bytes())
        self.assertEqual(aliases, {ROLE + "-cc": ROLE + "-aa", SHARED: ROLE + "-bb"})
        self.assertEqual({p.name for p in self.output.iterdir()}, {ROLE + "-aa.png", ROLE + "-bb.png", "aliases.json"})
        with Image.open(self.output / (aliases[SHARED] + ".png")) as decoded:
            self.assertEqual((decoded.format, decoded.size), ("PNG", (72, 72)))
            self.assertEqual(decoded.getpixel((20, 20))[3], 160)
        self.assertNotIn(str(self.root), json.dumps(result))
        self.datasets.reverse()
        self.assertEqual(self.build(verify=True)["action"], "verify")
        with self.assertRaises(FileExistsError):
            self.build()

    def test_missing_character_does_not_reuse_an_unrelated_suffix(self):
        self.roles.append("missing")
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "missing variants.*002-missing"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_display_delivery_retries_only_transient_windows_locks(self):
        rename = Path.rename
        for code, attempts in ((5, 3), (32, 3), (33, 3), (13, 1)):
            with self.subTest(code=code):
                target = self.root / f"test-{code}"
                error = PermissionError("directory locked")
                error.winerror = code
                with patch.object(Path, "rename", side_effect=error) as move, patch.object(BUILDER.time, "sleep") as wait:
                    with self.assertRaises(PermissionError):
                        BUILDER.deliver({"a.png": b"candidate"}, target, False)
                    self.assertEqual(move.call_count, attempts)
                    self.assertEqual(wait.call_count, attempts - 1)
                self.assertFalse(target.exists())

        calls = []

        def locked_then_ready(staged, target):
            calls.append(target)
            if len(calls) < 3:
                error = PermissionError("temporary sharing lock")
                error.winerror = 32
                raise error
            return rename(staged, target)

        with patch.object(Path, "rename", locked_then_ready):
            BUILDER.deliver({"a.png": b"new"}, self.output, False)
        self.assertEqual(calls, [self.output] * 3)
        with self.assertRaises(FileExistsError):
            BUILDER.deliver({"a.png": b"overwrite"}, self.output, False)
        BUILDER.deliver({"a.png": b"new"}, self.output, True)

    def test_new_role_and_rollback_keep_old_files_and_aliases_separate(self):
        self.roles = ["bb"]
        self.write_catalog()
        previous = self.output
        first = self.build()
        self.assertEqual((first["png"], first["aliases"]), (1, 1))
        self.roles.append("aa")
        self.write_catalog()
        self.output = self.root / "new" / "card-art"
        second = self.build()
        self.assertEqual((second["png"], second["aliases"]), (2, 1))
        for item in previous.iterdir():
            self.assertEqual(item.read_bytes(), (self.output / item.name).read_bytes())
        self.output = previous
        with self.assertRaisesRegex(ValueError, "Wrong files"):
            self.build(verify=True)
        self.roles = ["bb"]
        self.write_catalog()
        self.assertEqual(self.build(verify=True)["positions"], 5)

    def test_mismatched_tower_id_and_damaged_catalog_are_rejected(self):
        self.write_catalog(wrong_role=True)
        with self.assertRaisesRegex(ValueError, "tower character"):
            self.build()
        self.write_catalog(bad_hash=True)
        with self.assertRaisesRegex(ValueError, "Tower: SHA-256 mismatch"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_unknown_role_syntax_and_duplicate_definitions_are_rejected(self):
        self.roles.append("../aa")
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "tower character"):
            self.build()
        self.roles.pop()
        self.cards.append(self.cards[-1])
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "Duplicate card"):
            self.build()

    def test_grade_change_or_placeholder_cannot_borrow_a_shared_image(self):
        self.cards[-1]["assetId"] = SHARED
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "changed art"):
            self.build()
        self.cards[-1] = dict(self.cards[0], id="placeholder")
        self.write_catalog()
        with self.assertRaisesRegex(ValueError, "Unbound card"):
            self.build()

    def test_frozen_dataset_crosswalk_and_alias_source_are_all_checked(self):
        for relative in ["dataset_manifest.json", "crosswalk.json", "art/" + ROLE + "-cc.webp"]:
            path = self.root / "extra" / relative
            before = path.read_bytes()
            with self.subTest(relative=relative):
                path.write_bytes(before + b" ")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    self.build()
                path.write_bytes(before)
                self.assertFalse(self.output.exists())

    def test_classification_conflict_and_unpinned_sources_are_rejected(self):
        index = json.loads(self.classification.read_bytes())
        index["cards"][0]["internal_id"] = "another-id"
        write_json(self.classification, index)
        with self.assertRaisesRegex(ValueError, "conflicting card"):
            self.build()
        self.datasets.pop()
        with self.assertRaisesRegex(ValueError, "Missing datasets"):
            self.build()
        self.datasets.append(self.datasets[0])
        with self.assertRaisesRegex(ValueError, "duplicate dataset"):
            self.build()

    def test_reject_path_injection_even_when_manifest_is_pinned(self):
        file = self.root / "first" / "dataset_manifest.json"
        manifest = json.loads(file.read_bytes())
        manifest["art"]["images"][0]["path"] = "../icons/other.webp"
        write_json(file, manifest)
        self.pin()
        with self.assertRaisesRegex(ValueError, "invalid art path"):
            self.build()

    def test_blank_art_or_incorrect_dimensions_fail_without_partial_output(self):
        for raw in [webp((0, 0, 0, 0)), webp((20, 10, 5, 100), (96, 95)), b"not an image"]:
            file = self.root / "first" / "dataset_manifest.json"
            manifest = json.loads(file.read_bytes())
            manifest["art"]["images"][0]["sha256"] = digest(raw)
            (self.root / "first" / "art" / (SHARED + ".webp")).write_bytes(raw)
            write_json(file, manifest)
            self.pin()
            with self.assertRaises((ValueError, OSError)):
                self.build()
            self.assertFalse(self.output.exists())

    def test_read_only_verification_rejects_valid_but_wrong_alias_and_swapped_png(self):
        self.build()
        file = self.output / "aliases.json"
        original = file.read_bytes()
        aliases = json.loads(original)
        aliases[SHARED] = ROLE + "-aa"
        write_json(file, aliases)
        with self.assertRaisesRegex(ValueError, "Unexpected content: aliases.json"):
            self.build(verify=True)
        file.write_bytes(original)
        first = self.output / (ROLE + "-aa.png")
        second = self.output / (ROLE + "-bb.png")
        first.write_bytes(second.read_bytes())
        with self.assertRaisesRegex(ValueError, "Unexpected content: .*aa.png"):
            self.build(verify=True)

    def test_read_only_verification_detects_missing_stale_and_edited_files(self):
        self.build()
        for name in ("aliases.json", ROLE + "-aa.png"):
            path = self.output / name
            before = path.read_bytes()
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Unexpected content"):
                self.build(True)
            self.assertEqual(path.read_bytes(), b"{}")
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Wrong files"):
                self.build(True)
            path.write_bytes(before)
        (self.output / "stale.png").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Wrong files"):
            self.build(True)
