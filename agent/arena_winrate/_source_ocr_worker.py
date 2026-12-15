"""Pixel-only Maa OCR for the frozen member page. Never attach a controller."""

import os
import sys
import json
import base64
from pathlib import Path


def serve():
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def emit(**fields):
        print(json.dumps(fields, allow_nan=False), file=output, flush=True)

    root = Path(sys.executable).resolve().parents[1]
    native = root / "runtimes/win-x64/native"
    os.environ["MAAFW_BINARY_PATH"] = str(native)
    import numpy as np
    from maa.tasker import Tasker
    from maa.library import Library
    from maa.pipeline import JOCR
    from maa.resource import Resource

    Library.open(native)
    if not (Tasker.set_log_dir("") and Tasker.set_debug_mode(False)
            and Tasker.set_save_draw(False) and Tasker.set_save_on_error(False)):
        raise RuntimeError("could not disable recognition traces")
    resource = Resource()
    if not resource.use_auto_ep():
        raise RuntimeError("automatic execution provider unavailable")
    for bundle in ("base", "DMM"):
        if resource.post_bundle(root / "resource" / bundle).wait().succeeded is not True:
            raise RuntimeError("could not load the packaged arena resource")
    task = Tasker()
    fw = Library.framework()
    if (not resource.loaded or not fw.MaaTaskerBindResource(task._handle, resource._handle)
            or fw.MaaTaskerGetController(task._handle) or not task.inited):
        raise RuntimeError("expected a resource-only tasker")
    emit(ready=True, pid=os.getpid(), controller=False, version=Library.version(), revision=resource.hash,
         recognition=resource.get_node_data("ArenaReaderOCR")["recognition"])
    params = JOCR(expected=[".+"], order_by="Vertical")

    def pack(rows):
        return [[row.text, list(row.box), row.score] for row in rows or ()]

    for line in sys.stdin:
        request = json.loads(line)
        height = request["height"]
        if (set(request) != {"key", "width", "height", "pixels"}
                or request["width"] != 720 or height not in (1279, 1280, 1281)):
            raise ValueError("invalid source frame")
        pixels = np.frombuffer(base64.b64decode(request["pixels"], validate=True), np.uint8)
        frame = pixels.reshape(height, 720, 3)
        job = task.post_recognition("OCR", params, frame).wait()
        if job.succeeded is not True:
            raise RuntimeError("source OCR did not succeed")
        result = job.get()
        if not result or len(result.nodes) != 1 or result.nodes[0].recognition is None:
            raise RuntimeError("missing OCR result")
        detail = result.nodes[0].recognition
        emit(key=request["key"], succeeded=True, hit=detail.hit,
             raw=pack(detail.all_results), filtered=pack(detail.filtered_results))


if __name__ == "__main__":
    serve()
