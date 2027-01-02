"""Local calculator invoked only by the lineup editor. One JSON request per process."""

import sys
import json
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "agent"), str(root)]

from arena_winrate.config import DEFAULT_BUNDLE_DIR
from arena_winrate._planner_catalog import Library, PlannerError
from arena_winrate.upstream_component import ArenaComponentError, ArenaComponentManager
from arena_winrate._planner_simulation import compare


def handle(request):
    action = request["action"]
    if action not in ("choices", "compare", "import", "training"):
        raise PlannerError("无法识别试算请求。")
    selection = "latest" if action == "choices" else request["season"]
    local = ArenaComponentManager(include_packaged_seasons=True)
    component = local.resolve_local(DEFAULT_BUNDLE_DIR, selection)
    library = Library(component)
    if action == "choices":
        return library.choices()
    if action in ("import", "training"):
        from arena_winrate._planner_transfer import transfer

        return transfer(request, library)
    return compare(request, library)


def main():
    try:
        request = json.loads(sys.stdin.buffer.read())
        result = handle(request)
    except PlannerError as error:
        result = {"error": str(error)}
    except (ArenaComponentError, OSError):
        result = {"error": "本地赛季或引擎资料不可用，请检查竞技场组件。"}
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        result = {"error": "试算数据不完整，请核对赛季、道具和卡片。"}
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False, allow_nan=False).encode())


if __name__ == "__main__":
    main()
