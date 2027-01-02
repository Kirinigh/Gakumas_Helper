"""Run the real Maa controls against a private copy of the packaged runtime."""

import os
import sys
import json
import time
import shutil
import hashlib
import sqlite3
import argparse
import tempfile
import subprocess
from pathlib import Path
from contextlib import closing

PROJECT = Path(__file__).with_name("RoadSmoke.csproj")


def _panel(client, sdk, build, work, sandbox, frames, feature):
    # Same build-only dependency as the tower's gallery probe. No package download or loadout.
    sys.path.insert(0, str(PROJECT.resolve().parents[3]))
    from formation_probe import HEADLESS_SHA256, _environment

    if not os.environ.get("GKH_AVALONIA_HEADLESS"):
        raise ValueError("Set GKH_AVALONIA_HEADLESS to the offline gallery probe's Avalonia.Headless.dll")
    headless = Path(os.environ["GKH_AVALONIA_HEADLESS"]).resolve(strict=True)
    if hashlib.sha256(headless.read_bytes()).hexdigest() != HEADLESS_SHA256:
        raise ValueError("Unexpected Avalonia.Headless assembly")
    # Resolve the toolkit next to an empty plugin directory even if the supplied client has plugins.
    native = Path("runtimes/win-x64/native")
    (sandbox / native / "plugins").mkdir(parents=True)
    for dll in (client / native).glob("*.dll"):
        shutil.copyfile(dll, sandbox / native / dll.name)
    env = _environment(sandbox, work, sdk)
    env["PATH"] += os.pathsep + str(client / "libs")
    subprocess.run([*build, f"-p:HeadlessPath={headless}"], env=env, check=True)
    if feature == "arena":
        (sandbox / "arena-smoke-only").touch()
    if feature == "planner":
        (sandbox / "planner-smoke-only").touch()
        for folder in ("assets/arena-gka", "assets/arena-winrate", "resource/base/model/classify/card_embedding",
                       "resource/base/model/embedding/arena_card"):
            shutil.copytree(client / folder, sandbox / folder)
        for file in ("resource/base/model/shared_upgrade_markers_v1.npz", "data/p_item_detail_text.json", "tasks/produce.json"):
            (sandbox / file).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(client / file, sandbox / file)
    if feature in ("memory", "strategy", "planner"):
        for folder in ("python", "agent", "data/idol_road/card-art", "data/idol_road/rust_gnrpa"):
            shutil.copytree(client / folder, sandbox / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copyfile(client / "data/idols_cards.json", sandbox / "data/idols_cards.json")
    if feature in ("memory", "planner"):
        for path in ("data/hif_item_icons", "resource/base/model/embedding/p_item_reference"):
            if (client / path).is_dir():
                shutil.copytree(client / path, sandbox / path)
        for file in ("skill_cards.csv", "customizations.json", "skill_card_classification.json", "p_item_classification.json"):
            shutil.copyfile(client / "data" / file, sandbox / "data" / file)
    if feature == "strategy":
        # A fresh offline snapshot exercises the same bridge without contacting the provider.
        directory = sandbox / ".local/runtime-data/guides"
        directory.mkdir(parents=True, exist_ok=True)
        entry = dict(id="offline", decision="card_pick", scope=dict(mode="hif"),
                     content=dict(prefer=[dict(id="p_card-02-act-3_050", weight=91)]))
        attr = dict(id="attribute", decision="formation.main_attr", kind="stat",
                    scope=dict(mode="hif", idol_card="i_card-jsna-3-017"),
                    content=dict(prefer=[dict(id="da", stat=dict(share=.78))]))
        data = dict(pack=dict(name="hif-1", version="offline.1"), checked=time.time(), updated=time.time(),
                    body=dict(schema=1, mode="hif", entries=[entry, attr]))
        (directory / "hif.json").write_text(json.dumps(data), encoding="utf-8")
    shutil.copyfile(client / "interface.json", sandbox / "interface.json")
    try:
        for language in ("zh-CN", "zh-Hant"):
            subprocess.run([sdk, sandbox / "RoadSmoke.dll", client, f"--{feature}", language],
                           cwd=sandbox, env=env, check=True, timeout=120)
    finally:
        if frames:
            frames.mkdir(parents=True, exist_ok=False)
            for image in sandbox.glob(f"{feature}-zh-*"):
                if image.suffix == ".png" or feature in ("memory", "strategy", "planner") and image.suffix == ".json":
                    shutil.copyfile(image, frames / image.name)


def check(client, sdk, loadout, nuget_config, *, memory=False, arena=False, strategy=False, planner=False, frames=None):
    client = client.resolve(strict=True)
    if not memory and not arena and not strategy and not planner:
        if loadout is None or loadout.suffix.lower() != ".json":
            raise ValueError("Use a single verified loadout JSON as the fixture")
        loadout = loadout.resolve(strict=True)
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary).resolve()
        sandbox = work / "test"
        build = [sdk, "build", PROJECT, "-c", "Release", "-o", sandbox, "--disable-build-servers",
                 "--artifacts-path", work / "build", f"-p:ClientRoot={client}"]
        if memory or arena or strategy or planner:
            feature = "planner" if planner else "strategy" if strategy else "arena" if arena else "memory"
            return _panel(client, sdk, build, work, sandbox, frames, feature)
        if nuget_config:
            build.extend(["--configfile", nuget_config])
        subprocess.run(build, check=True)
        # Do not let a personal gallery or pointer mask missing packaged thumbnails.
        # Exclude all local data, config, logs, databases and the launcher.
        for folder in ("python", "agent", "data", "resource", "runtimes/win-x64/native", "tools/idol_road"):
            shutil.copytree(client / folder, sandbox / folder, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "plugins"))
        # Keep the native loader on an empty local directory. UI tests need no device plugins.
        (sandbox / "runtimes/win-x64/native/plugins").mkdir(exist_ok=True)
        subprocess.run([sandbox / "python/python.exe", "-B", "-X", "utf8", "tools/idol_road/manage.py",
                        "--import-file", loadout], cwd=sandbox, check=True)
        # Seed only the isolated archive so the real queue worker can search without a controller.
        setup = """
import sys
from contextlib import closing
sys.path[:0] = [".", "agent"]
from agent.idol_road_search.store import Archive
with closing(Archive()) as store:
    store.lock(store.get(1), store.clock(), 12345)
"""
        subprocess.run([sandbox / "python/python.exe", "-B", "-X", "utf8", "-c", setup], cwd=sandbox, check=True)
        subprocess.run([sdk, sandbox / "RoadSmoke.dll", client], cwd=sandbox, check=True, timeout=120)
        database = sandbox / ".local/runtime-data/idol-road-search/1/formations.sqlite3"
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            assert db.execute("SELECT deck, objective FROM best").fetchall() == [(1, "score")]
            assert db.execute("SELECT deck FROM selected").fetchall() == [(2,)]
            assert db.execute("SELECT id FROM decks ORDER BY id").fetchall() == [(1,), (2,)]
            assert db.execute("SELECT deck FROM deck_order ORDER BY position").fetchall() == [(2,), (1,)]
            assert not db.execute("SELECT * FROM checkpoint").fetchall()
    print("Maa controls and archive smoke test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("client", type=Path)
    parser.add_argument("dotnet", type=Path)
    parser.add_argument("loadout", type=Path, nargs="?")
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument("--planner", action="store_true", help="Test offline lineup editing and scoring")
    panel.add_argument("--arena", action="store_true", help="Test arena controls with synthetic score archives")
    panel.add_argument("--memory", action="store_true", help="Test only the memory picker without an archive or device")
    panel.add_argument("--strategy", action="store_true", help="Test HIF route and card ordering without a device")
    parser.add_argument("--frames", type=Path, help="New directory for rendered panel frames")
    parser.add_argument("--nuget-config", type=Path)
    args = parser.parse_args()
    check(args.client, args.dotnet.resolve(strict=True), args.loadout, args.nuget_config,
          memory=args.memory, arena=args.arena, strategy=args.strategy, planner=args.planner, frames=args.frames)
