r"""Stage the reviewed December bundle in its own local resource directory.

    python -I -B tools/task276/prepare_chinai_hif8.py <archive-dir>/Chinai-GKH-HIF8-V3-20261221.zip

Does not install a runtime, load old policy modules, or change any game settings.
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
from agent.route.chinai77_bundle import Bundle  # noqa: E402
from agent.route.chinai77_policy import checked_bytes  # noqa: E402

ARCHIVE_SHA = 'c49fa958722c5b2813202b3f300174726b61f762af026814ed4d1460ec21ecdf'


def verify(root):
    bundle = Bundle(root)
    frame = json.loads((root / 'exam/example.json').read_bytes())
    if bundle.exam(frame)['action'] != ['play', 0]:
        raise ValueError('Unexpected V3 example result')


def prepare(archive: Path, *, root=ROOT / '.local/chinai-hif8'):
    target = root / 'Chinai-GKH'
    data = checked_bytes(archive, ARCHIVE_SHA)
    if target.exists():
        verify(target)
        return target
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='stage-', dir=root) as tmp:
        folder = Path(tmp) / target.name
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for entry in z.infolist():
                parts = entry.filename.split('/')
                if parts[0] != target.name or any(p in ('', '..', '.') or '\\' in p or ':' in p for p in parts):
                    raise ValueError('Unexpected ChinAI archive path')
                path = Path(tmp).joinpath(*parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as out:
                    out.write(z.read(entry))
        verify(folder)
        folder.rename(target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    print(prepare(parser.parse_args().archive))
