"""同一次培育的分段读回顺序。对照 Hiro df0d2ae9 runtime/segments.py (AGPL-3.0-or-later)。"""

import re
from pathlib import Path


def prior_trace_dirs(cur: Path) -> list[Path]:
    """仅接受完整基名和数字续段。当前段已有本局步骤时最后读它。"""
    current = Path(cur)
    name = re.sub(r"-r\d+$", "", current.name)
    family = re.compile(re.escape(name) + r"(?:-r(\d+))?")
    segments = []
    if current.parent.is_dir():
        for path in current.parent.iterdir():
            if path == current:
                continue
            match = family.fullmatch(path.name)
            if match and path.is_dir():
                segments.append((int(match[1] or 0), path))
    ordered = [path for _, path in sorted(segments)]
    steps = current / "steps.jsonl"
    if steps.is_file() and steps.stat().st_size:
        ordered.append(current)
    return ordered
