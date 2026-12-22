r"""Stage the reviewed Sora public V2 actor locally. Do not unpack its launchers.

    python -I -B tools/task275/prepare_chinai77_opening.py <archive-dir>/千奈开局小模型V2.zip
"""
import io
import sys
import json
import zipfile
import argparse
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agent.route.chinai77_policy import checked_bytes  # noqa: E402
from agent.live_decision.high_score.chinai77_opening import FILES, load_opening  # noqa: E402

ARCHIVE_SHA = 'e663f97c003e11301955f8d3efa34c0edd55b3291bf5c15931fd9a0c8d66d831'


def prepare(archive: Path, *, root=ROOT / '.local/chinai77'):
    target = root / 'opening-v2'
    data = checked_bytes(archive, ARCHIVE_SHA)
    if target.exists():
        load_opening(root)
        return target
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='stage-opening-', dir=root) as tmp:
        folder = Path(tmp) / target.name
        folder.mkdir()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in FILES:
                (folder / name).write_bytes(z.read('开局小模型2/' + name))
            example = json.loads(z.read('开局小模型2/example.json'))
        action = load_opening(folder.parent).choose(example)
        if list(action) not in example['legal']:
            raise ValueError('Invalid action in the opening V2 example')
        folder.rename(target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    print(prepare(parser.parse_args().archive))
