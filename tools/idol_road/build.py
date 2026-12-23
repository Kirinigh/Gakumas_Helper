"""Build the independent seedlock-fast scanner from the pinned engine source."""

import hashlib
import argparse
import tempfile
import subprocess
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
REVISION = "b9d8a91a6326a56b91e7497f2e20f805179469fa"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(repo: Path, filename: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{REVISION}:{filename}"], encoding="utf-8"
    )


def build_scanner(repo: Path, output: Path, *, portable=False) -> None:
    base = "crates/engine-bench/src/seedlock"
    tracker = source(repo, base + "/scan.rs")
    opening = source(repo, base + "/opening.rs")
    helpers = tracker[tracker.index("#[inline(always)]\npub(super) fn advance"):tracker.index("#[cfg(test)]")]
    helpers = helpers.replace("pub(super) fn ", "fn ")
    kernel = opening[opening.index("const LANES:"):opening.index("#[cfg(test)]\nmod tests")]
    # The standalone scanner needs only the ordinary hand filter.
    # Tower uses regular opening deals. Generated cards are checked during replay.
    kernel = kernel[:kernel.index("    pub(super) fn expanded")] + kernel[kernel.index("    fn build(mut remaining"):]
    kernel = "\n".join(line for line in kernel.splitlines()
                       if "Expanded(" not in line and "OpeningHand::Expanded" not in line)
    # Upstream uses targets.len() for the entire random schedule. We only observe its prefix.
    denominator = "let rem = (targets.len() - i) as u32;"
    if kernel.count(denominator) != 1:
        raise ValueError("Unrecognized opening scanner")
    kernel = kernel.replace(denominator, "let rem = remaining.iter().map(|&v| u32::from(v)).sum::<u32>();")
    license_text = source(repo, "LICENSE")
    driver = Path(__file__).with_name("seedlock.rs").read_text(encoding="utf-8")
    generated = f"/*{license_text}*/\n{helpers}\nmod opening {{\nuse super::*;\n{kernel}\n}}\n{driver}"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        source_file = Path(scratch) / "seedlock_fast.rs"
        source_file.write_text(generated, encoding="utf-8")
        flags = portable_flags(Path(scratch)) if portable else []
        subprocess.run(["rustc", "--edition=2021", "-O", *flags, source_file, "--out-dir", output], check=True)
    (output / "LICENSE.seedlock-fast").write_text(license_text, encoding="utf-8")


def portable_flags(scratch: Path) -> list[str]:
    """Discard MSVC debug paths, timestamps and Rust panic locations under the temporary root."""
    return ["-Cstrip=symbols", "-Clink-arg=/Brepro", f"--remap-path-prefix={scratch.resolve()}=/_/tower"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=Path, help="Local checkout of gakumas-engine containing the pinned commit")
    parser.add_argument("--output", type=Path, default=TOOLS.parent / ".local/idol-road/bin")
    parser.add_argument("--portable", action="store_true", help="Path-independent Windows MSVC release input")
    args = parser.parse_args()
    build_scanner(args.engine, args.output, portable=args.portable)


if __name__ == "__main__":
    main()
