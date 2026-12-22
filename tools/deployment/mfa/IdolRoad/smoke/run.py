"""Run the real Maa controls against a private copy of the packaged runtime."""

import shutil
import sqlite3
import argparse
import tempfile
import subprocess
from pathlib import Path
from contextlib import closing

PROJECT = Path(__file__).with_name("RoadSmoke.csproj")


def check(client, sdk, loadout, nuget_config):
    client = client.resolve(strict=True)
    loadout = loadout.resolve(strict=True)
    if loadout.suffix.lower() != ".json":
        raise ValueError("Use a single verified loadout JSON as the fixture")
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary).resolve()
        sandbox = work / "test"
        build = [sdk, "build", PROJECT, "-c", "Release", "-o", sandbox, "--disable-build-servers",
                 "--artifacts-path", work / "build", f"-p:ClientRoot={client}"]
        if nuget_config:
            build.extend(["--configfile", nuget_config])
        subprocess.run(build, check=True)
        # Do not copy config, logs, existing databases or the launcher.
        for folder in ("python", "agent", "data", "resource", "runtimes/win-x64/native", "tools/idol_road"):
            shutil.copytree(client / folder, sandbox / folder, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "plugins"))
        # Keep the native loader on an empty local directory. UI tests need no device plugins.
        (sandbox / "runtimes/win-x64/native/plugins").mkdir(exist_ok=True)
        if (client / ".local/card-art.txt").is_file():
            (sandbox / ".local").mkdir(exist_ok=True)
            shutil.copyfile(client / ".local/card-art.txt", sandbox / ".local/card-art.txt")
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
    parser.add_argument("loadout", type=Path)
    parser.add_argument("--nuget-config", type=Path)
    args = parser.parse_args()
    check(args.client, args.dotnet.resolve(strict=True), args.loadout, args.nuget_config)
