"""Build the local Maa GUI extension from a verified source archive and two ordered patches."""

import os
import json
import shutil
import hashlib
import zipfile
import argparse
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
MFA = TOOLS / "deployment/mfa"
EXTENSION = MFA / "IdolRoad"
BASE_PATCH = MFA / "MFAAvalonia-v2.15.2-resource-update-github-fallback.patch"
SOURCE_HASH = "76dd02afe4b1529b1d4f6416b3442e1bd7e64f13b72d8a3b428f955b5e26f67a"
BASE_PATCH_HASH = "12a06b292e142ab6514956c7d5e831f753e7d69c7a393a16ff924aff457321f9"
REVISION = "6065fe33798b72906c5079fa6f210646801d9a5c"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inputs():
    return {p.name: digest(p) for p in sorted(EXTENSION.iterdir()) if p.suffix in (".cs", ".patch")}


def checked_patch(base_patch=None):
    # The private development tree deliberately does not carry the public MFA patch.
    path = BASE_PATCH if base_patch is None else base_patch
    if not path.is_file():
        raise FileNotFoundError("Missing GKH v1.0.5 MFA patch. Supply --base-patch from the pinned public source.")
    if digest(path) != BASE_PATCH_HASH:
        raise ValueError("Expected the original GKH v1.0.5 MFA patch (SHA-256 mismatch)")
    return path.resolve(strict=True)


def build(archive, sdk, work, output, source, *, base_patch=None):
    baseline = checked_patch(base_patch)
    if digest(archive) != SOURCE_HASH:
        raise ValueError("Expected the pinned MFAAvalonia v2.15.2 source archive")
    if source is not None and not source.is_dir():
        raise FileNotFoundError("Expected a local directory of NuGet packages for --source")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Use a new or empty GUI output directory")
    expected = inputs()
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as package:
        package.extractall(work)
    tree = work.resolve() / "MFAAvalonia-2.15.2"
    project = tree / "MFAAvalonia"
    target = project / "MFAAvalonia.csproj"
    dotnet = sdk.resolve()
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(tree.parent),
               DOTNET_CLI_TELEMETRY_OPTOUT="1", AVALONIA_TELEMETRY_OPTOUT="1",
               DOTNET_GENERATE_ASPNET_CERTIFICATE="false", DOTNET_ADD_GLOBAL_TOOLS_TO_PATH="false",
               DOTNET_ROOT=str(dotnet.parent), DOTNET_CLI_HOME=str(work / "home"),
               DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE="true", MSBUILDDISABLENODEREUSE="1",
               NUGET_HTTP_CACHE_PATH=str(work / "http"), TEMP=str(work), TMP=str(work))
    if source is not None:
        env["NUGET_PACKAGES"] = str(work / "packages")
    env["PATH"] = str(dotnet.parent) + os.pathsep + env["PATH"]

    def run(*cmd):
        subprocess.run(cmd, env=env, cwd=tree, check=True)

    version = subprocess.check_output([dotnet, "--version"], env=env, cwd=tree, encoding="utf-8").strip()
    expected_sdk = ".".join(map(str, (10, 0, 400)))
    if version != expected_sdk:
        raise ValueError(f"Expected SDK {expected_sdk}, got {version}")
    for patch in (baseline, EXTENSION / "integration.patch"):
        run("git", "apply", "--check", patch)
        run("git", "apply", patch)
    destination = project / "Helper/IdolRoad"
    destination.mkdir()
    for filename in EXTENSION.glob("*.cs"):
        shutil.copyfile(filename, destination / filename.name)
    if ("new RoadSettings(" not in (project / "Helper/TaskOptionGenerator.cs").read_text(encoding="utf-8")
            or "RoadControls.MigrateClimb(" not in
            (project / "Extensions/MaaFW/TaskLoader.cs").read_text(encoding="utf-8")):
        raise ValueError("Incomplete Idol Road controls or task loader migration")
    packages = []
    if source is not None:
        config = work.resolve() / "NuGet.Config"
        settings = ET.Element("configuration")
        feeds = ET.SubElement(settings, "packageSources")
        ET.SubElement(feeds, "clear")
        ET.SubElement(feeds, "add", key="local-cache", value=str(source.resolve(strict=True)))
        mapping = ET.SubElement(settings, "packageSourceMapping")
        feed = ET.SubElement(mapping, "packageSource", key="local-cache")
        ET.SubElement(feed, "package", pattern="*")
        ET.ElementTree(settings).write(config, encoding="utf-8", xml_declaration=True)
        packages = ["--configfile", str(config)]
    run(dotnet, "restore", target, "-m:1", "-p:Configuration=Release",
        "--disable-build-servers", *packages)
    common = [target, "-c", "Release", "-r", "win-x64", "--disable-build-servers", "-m:1"]
    run(dotnet, "clean", *common)
    run(dotnet, "build", *common, "--no-restore", "--no-incremental", "-p:UseSentryCLI=false",
        f"-p:SourceRevisionId={REVISION}", "-p:ContinuousIntegrationBuild=true", "-p:Deterministic=true",
        f"-p:PathMap={project}=/_/MFAAvalonia/")
    if inputs() != expected or digest(baseline) != BASE_PATCH_HASH:
        raise ValueError("GUI sources changed during the build. Use a fresh work directory.")
    output.mkdir(parents=True, exist_ok=True)
    dll = output / "MFAAvalonia.Core.dll"
    shutil.copyfile(project / "bin/Release/net10.0/win-x64" / dll.name, dll)
    report = dict(revision=REVISION, sdk=version, base_patch=BASE_PATCH_HASH, inputs=expected, sha256=digest(dll))
    (output / "build.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(dll, report["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("dotnet", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-patch", type=Path, help="Original v1.0.5 MFA patch, if absent from this checkout")
    parser.add_argument("--source", type=Path, help="Use this local NuGet feed exclusively")
    args = parser.parse_args()
    build(args.archive, args.dotnet, args.work, args.output, args.source, base_patch=args.base_patch)
