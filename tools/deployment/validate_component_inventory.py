"""Read-only component admission for a prepared release program directory."""

from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.deployment.build_release_asset import ReleaseBuildError, validate_component_inventory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path, help="Unpacked program root, with data/ and resource/")
    parser.add_argument("--gallery-baseline", type=Path, help="Gallery assets root before the retained placeholders were activated")
    parser.add_argument("--source-assets", type=Path, help="Trusted release source assets directory (default: this checkout)")
    parser.add_argument("--expected-inventory", type=Path, help="Require an exact match with a previously verified inventory")
    args = parser.parse_args(argv)
    try:
        result = validate_component_inventory(args.candidate, gallery_baseline=args.gallery_baseline, source_assets=args.source_assets)
        if args.expected_inventory is not None:
            expected = json.loads(args.expected_inventory.read_text(encoding="utf-8-sig"))
            if json.dumps(expected, sort_keys=True) != json.dumps(result, sort_keys=True):
                raise ReleaseBuildError("component inventory differs from the verified reference")
    except (ReleaseBuildError, OSError, ValueError) as error:
        print(f"Component inventory rejected: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
