r"""Stage only the reviewed user-supplied archive under .local. No downloads/installation.

Run in a separate process with torch and onnx, e.g.
    python -I -B tools/task275/prepare_chinai77.py <archive-dir>/chinai-solver77.zip
An existing verified export can be supplied with --model instead.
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
from agent.route.chinai77_policy import MODEL_SHA, ARCHIVE_SHA, checked_bytes, verify_solver  # noqa: E402


def export_model(policy: Path, path: Path):
    import importlib

    import onnx
    import torch

    # The supplied exporter modules use bare imports, including "agent". Keep
    # them in this one-off process, away from the product's package namespace.
    torch.set_num_threads(1)
    sys.path.insert(0, str(policy))
    sys.modules.pop('agent', None)
    routed = importlib.import_module('rl_routed')
    packer = importlib.import_module('agent')
    summary = json.loads((policy / 'summary.json').read_bytes())
    model = routed.restore_routed(policy, summary, 'cpu')
    # Both experts and the residual shop head must appear in the traced graph.
    batch = [json.loads((policy / f'{name}.json').read_bytes())['observation']
             for name in ('example', 'synthetic_shop')]
    packed = packer._pack([packer._observation(obs, model.config) for obs in batch], 'cpu')
    inputs, outputs = ['state', 'entities', 'actions', 'keep'], ['scores', 'estimate']
    dims = {key: {0: 'batch'} for key in inputs + outputs}
    for key, dim in (('entities', 'n_entity'), ('actions', 'n_action'), ('keep', 'n_total'), ('scores', 'n_action')):
        dims[key][1] = dim
    with torch.no_grad():
        torch.onnx.export(model, packed, str(path), input_names=inputs, output_names=outputs,
                          dynamic_axes=dims, opset_version=17, dynamo=False, external_data=False)
    onnx.checker.check_model(str(path))


def prepare(archive: Path, *, model=None):
    target = ROOT / '.local/chinai77'
    data = checked_bytes(archive, ARCHIVE_SHA)
    if target.exists():
        verify_solver(target / 'solver77')
        checked_bytes(target / 'menu.onnx', MODEL_SHA)
        return target
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='stage-chinai77-', dir=target.parent) as tmp:
        folder = Path(tmp) / 'chinai77'
        solver = folder / 'solver77'
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                file = solver / name.removeprefix('chinai-solver77/')
                if not file.resolve().is_relative_to(solver.resolve()):
                    raise ValueError(name)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(z.read(name))
        verify_solver(solver)
        onnx = folder / 'menu.onnx'
        if model is None:
            export_model(solver / 'policy', onnx)
        else:
            onnx.write_bytes(checked_bytes(model, MODEL_SHA))
        checked_bytes(onnx, MODEL_SHA)
        folder.rename(target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--model', type=Path)
    args = parser.parse_args()
    print(prepare(args.archive, model=args.model))
