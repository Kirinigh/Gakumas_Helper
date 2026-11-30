"""Keep Maa's first-launch installer on the OpenCV shipped with a compact Hiro gallery."""

from __future__ import annotations

import re
import json
import argparse
import subprocess
from pathlib import Path


class HiroOpenCVBindingError(RuntimeError):
    pass


_DIST = "opencv-python-headless"
_REQUIREMENT = re.compile(r"(?mi)^[ \t]*opencv-python-headless(?=[ \t<>=!~;#@\[\r\n]|$)[^\r\n]*")
_GALLERY_ARCHIVES = (
    "resources/game_data/skill_card_indices/sift.npz",
    "resources/game_data/skill_card_indices/grid.npz",
    "assets/pack/card-index-v1/features.npz",
)
_PROBE = """
import json
import sys
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

root, *paths = sys.argv[1:]
if not Path(cv2.__file__).resolve().is_relative_to(Path(root).resolve() / "python"):
    raise ValueError("OpenCV was imported from outside the staged package")
indexes = {}
for path in paths:
    with np.load(path, allow_pickle=False) as archive:
        indexes[path] = str(archive["opencv"].item())
print(json.dumps([version("opencv-python-headless"), cv2.__version__, indexes]))
"""


def bind_hiro_opencv(root: Path, *, write: bool = False) -> str | None:
    """Verify the embedded library against the indexes, then write or check its pip pin."""
    root = root.resolve()
    runtimes = root / "data" / "idol_road" / "rust_gnrpa"
    galleries = sorted(path for name in _GALLERY_ARCHIVES for path in runtimes.glob(f"*/{name}"))
    if not galleries:
        return None
    python = root / "python" / "python.exe"
    try:
        run = subprocess.run(
            [str(python), "-I", "-B", "-c", _PROBE, str(root), *map(str, galleries)],
            cwd=root, capture_output=True, encoding="utf-8", timeout=30, check=True,
        )
        distribution_version, loaded_version, indexes = json.loads(run.stdout)
    except subprocess.CalledProcessError as error:
        raise HiroOpenCVBindingError(f"could not inspect packaged OpenCV: {error.stderr.strip()}") from error
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        raise HiroOpenCVBindingError(f"could not inspect packaged OpenCV: {error}") from error

    for name, expected in indexes.items():
        if expected != loaded_version:
            path = Path(name).relative_to(root)
            raise HiroOpenCVBindingError(f"{path} was generated with OpenCV {expected}; package loads {loaded_version}")
    if not re.fullmatch(re.escape(loaded_version) + r"(?:\.\d+)?", distribution_version):
        raise HiroOpenCVBindingError(f"OpenCV wheel {distribution_version} does not match cv2 {loaded_version}")

    requirements = root / "requirements.txt"
    try:
        content = requirements.read_bytes().decode("utf-8-sig")
        matches = list(_REQUIREMENT.finditer(content))
        if len(matches) != 1:
            raise HiroOpenCVBindingError("packaged requirements must contain exactly one OpenCV headless entry")
        pin = f"{_DIST}=={distribution_version}"
        match = matches[0]
        if match.group() == pin:
            return pin
        if not write:
            raise HiroOpenCVBindingError(f"packaged requirements must use {pin}")
        requirements.write_bytes((content[:match.start()] + pin + content[match.end():]).encode("utf-8"))
    except (OSError, UnicodeError) as error:
        raise HiroOpenCVBindingError(f"could not read or bind packaged requirements: {error}") from error
    return pin


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--write", action="store_true", help="generate the pin before freezing the candidate")
    options = parser.parse_args()
    try:
        print(bind_hiro_opencv(options.candidate, write=options.write) or "no compact Hiro gallery in candidate")
    except HiroOpenCVBindingError as error:
        parser.exit(1, f"{error}\n")
