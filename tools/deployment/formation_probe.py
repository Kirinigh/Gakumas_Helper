"""Exercise the packaged formation bridge and Avalonia control in a clean offline process."""

from __future__ import annotations

import os
import json
import shutil
import hashlib
import tempfile
import subprocess
from pathlib import Path

PROJECT = Path(__file__).parent / "mfa/IdolRoad/art-check/ArtCheck.csproj"
HEADLESS_SHA256 = "06ba3447f6e87f70c42d162081d301bb614b18eae87898d84178f7faca623c7b"  # 11.3.12, build only
BRIDGE = "tools/idol_road/library_bridge.py"
# Import only the read-only definition provider. Calling serve() would open a user's archive.
_READ_DEFINITIONS = """
import json, runpy, sys
from pathlib import Path
def offline(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'subprocess.Popen'):
        raise RuntimeError('Unexpected external access in formation bridge')
sys.addaudithook(offline)
bridge = runpy.run_path(sys.argv[1])
data = bridge['definitions']()
data['towers'] = sorted(row['id'] for row in bridge['catalog']().master.rows('Tower'))
Path(sys.argv[2]).write_text(json.dumps(data), encoding='utf-8')
"""


def _run(command, cwd, env):
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, timeout=180,
                            encoding="utf-8", errors="replace")
    if result.returncode:
        raise ValueError(f"Formation display check failed ({result.returncode}): "
                         f"{result.stdout[-1500:]} {result.stderr[-1500:]}")
    return result.stdout


def _environment(root, work, dotnet):
    env = {k: v for k, v in os.environ.items() if k.upper() in {
        "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS",
        "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "PROGRAMDATA",
    }}
    for key in ("APPDATA", "LOCALAPPDATA", "HOME", "USERPROFILE", "TEMP", "TMP", "DOTNET_CLI_HOME", "NUGET_PACKAGES"):
        env[key] = str(work)
    env.update(DOTNET_ROOT=str(dotnet.parent), DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1",
               DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE="true", DOTNET_GENERATE_ASPNET_CERTIFICATE="false",
               DOTNET_ADD_GLOBAL_TOOLS_TO_PATH="false", AVALONIA_TELEMETRY_OPTOUT="1", DOTNET_MULTILEVEL_LOOKUP="0")
    env["PATH"] = os.pathsep.join(str(p) for p in (
        dotnet.parent, root / "libs", root / "runtimes/win-x64/native", Path(os.environ["SystemRoot"]) / "System32",
    ))
    return env


def _definitions(root: Path, work: Path, env: dict, hiro: str) -> dict:
    # packed_master restores SQLite under .local on a cold start. Only a disposable
    # projection gets that write. Its only inputs are bytes from this candidate.
    clean = work / "cold"
    for relative in ("agent", "tools/idol_road", hiro + "/src", hiro + "/vendor"):
        shutil.copytree(root / relative, clean / relative)
    for relative in ("interface.json", "data/skill_cards.csv", "data/skill_card_classification.json",
                     "data/customizations.json", hiro + "/tower_bindings.json"):
        shutil.copyfile(root / relative, clean / relative)
    output = work / "definitions.json"
    _run([root / "python/python.exe", "-I", "-B", "-X", "utf8", "-c", _READ_DEFINITIONS, BRIDGE, output], clean, env)
    return json.loads(output.read_bytes())


def _pixels(root: Path, regions: Path, physical: dict, roles: int, count: int) -> None:
    """Catch blank/obscured rows even if Image.Source itself is correct."""
    from PIL import Image, ImageStat, ImageChops

    samples = json.loads(regions.read_bytes())
    if len(samples) != roles or sum(map(len, samples)) != count or not all(samples):
        raise ValueError("Missing formation frames")
    allowed = set(physical.values())
    for index, rows in enumerate(samples):
        with Image.open(f"{regions}.{index}.png") as shot:
            for row in rows:
                name = row["asset"]
                if name not in allowed:
                    raise ValueError("Unexpected formation sample")
                x, y = row["x"], row["y"]
                actual = shot.crop((x, y, x + 36, y + 36)).convert("RGB")
                with Image.open(root / "data/idol_road/card-art" / (name + ".png")) as png:
                    source = Image.alpha_composite(Image.new("RGBA", png.size, "white"), png)
                    expected = source.convert("RGB").resize(actual.size, Image.Resampling.BOX)
                # Skia and Pillow round the 2x downsample and alpha blend differently.
                error = ImageStat.Stat(ImageChops.difference(actual, expected)).mean
                if max(error) > 3 or all(lo == hi for lo, hi in actual.getextrema()):
                    raise ValueError(f"Wrong or blank rendered thumbnail: {name}, RGB error {error}")


def display(root: Path, hiro: str, towers: list, cards: dict, physical: dict, *, frame: Path | None = None) -> dict:
    """Use only the actual candidate DLLs. No installed UI, SDK cache or user archive."""
    root = root.resolve(strict=True)
    if any((root / name).exists() for name in (".local", "config", "appsettings.json", "config.json")):
        raise ValueError("Formation display validation requires a clean payload without profiles")
    if not os.environ.get("GKH_AVALONIA_HEADLESS") or not os.environ.get("DOTNET_ROOT"):
        raise ValueError("Set DOTNET_ROOT and GKH_AVALONIA_HEADLESS for the offline formation display check")
    dotnet = (Path(os.environ["DOTNET_ROOT"]) / "dotnet.exe").resolve(strict=True)
    headless = Path(os.environ["GKH_AVALONIA_HEADLESS"]).resolve(strict=True)
    if hashlib.sha256(headless.read_bytes()).hexdigest() != HEADLESS_SHA256:
        raise ValueError("Unexpected build-only Avalonia.Headless 11.3.12 assembly")
    with tempfile.TemporaryDirectory(prefix="gkh-art-") as scratch:
        work = Path(scratch).resolve()
        env = _environment(root, work, dotnet)
        if _run([dotnet, "--version"], work, env).strip().split(".") != ["10", "0", "400"]:
            raise ValueError("Use the pinned MFA build SDK")
        config = work / "NuGet.Config"
        config.write_text("<configuration><packageSources><clear /></packageSources></configuration>", encoding="utf-8")
        _run([dotnet, "build", PROJECT.resolve(), "-o", work / "bin", "--artifacts-path", work / "obj",
              "-m:1", "--disable-build-servers", f"-p:RestoreConfigFile={config}",
              f"-p:LibDir={root / 'libs'}", f"-p:HeadlessPath={headless}"], work, env)
        data = _definitions(root, work, env, hiro)
        actual = {(c["id"], c["grade"]): (c["name"], c["asset"], c["character"]) for c in data["cards"]}
        if data["towers"] != towers or len(data["cards"]) != len(cards) or actual != cards:
            raise ValueError("Packaged formation bridge disagrees with the shipped master")
        catalog = work / "catalog.json"
        catalog.write_text(json.dumps(dict(data, physical=physical)), encoding="utf-8")
        rendered = work / "regions.json"
        result = _run([dotnet, work / "bin/ArtCheck.dll", root, headless, catalog, rendered], work, env)
        fields = result.strip().splitlines()[-1].split() if result.strip() else []
        counts = [len(towers), len(cards), len(towers) * len(cards), len(physical)]
        if (len(fields) != 7 or fields[:5] != ["ART_OK", *map(str, counts)] or int(fields[5]) < len(towers)
                or not rendered.is_file() or not rendered.stat().st_size):
            raise ValueError(f"Incomplete formation display probe: {result[-300:]}")
        _pixels(root, rendered, physical, len(towers), int(fields[5]))
        if frame is not None:
            with frame.open("xb") as out:
                out.write(Path(f"{rendered}.0.png").read_bytes())
        return dict(roles=counts[0], definitions=counts[1], positions=counts[2], names=counts[3],
                    rendered=int(fields[5]), module_id=fields[6])
