"""Run the shared OCR worker inside standard Maa pipeline recognition nodes."""

import json

from maa.pipeline import JOCR
from maa.agent.agent_server import AgentServer
from maa.custom_recognition import CustomRecognition

from agent.live_decision.ocr_nodes import read_simd_node
from agent.live_decision.maa_cpu_ocr import read_native_cpu_ocr


@AgentServer.custom_recognition("LiveSimdOCR")
class LiveSimdOCR(CustomRecognition):
    def analyze(self, context, argv):
        options = json.loads(argv.custom_recognition_param)
        x, y, width, height = argv.roi
        roi = [x, y, width, height]
        full_frame = (x, y, width, height) == (0, 0, argv.image.shape[1], argv.image.shape[0])
        # A resolved outer crop takes precedence. When it is the whole
        # frame, keep any explicit inner ROI on the fallback path too.
        inner = options.pop("roi", None)
        if full_frame and inner is not None:
            roi = inner
        worker_params = options if full_frame and inner is None else {**options, "roi": roi}
        # Existing text predicates can reject a GPU misread on the same frame.
        # Free text and numeric readers keep the more accurate CPU path by default.
        result = read_simd_node(argv.image, worker_params, prefer_gpu=bool(options.get("expected")))
        if result is not None:
            row = result.best
            return self.AnalyzeResult(box=list(row.box), detail={
                "backend": "simd", "text": row.text, "score": row.score,
            })

        native = context.run_recognition_direct("OCR", JOCR(roi=roi, **options), argv.image)
        if native is not None:
            if native.hit:
                row = native.best_result
                return self.AnalyzeResult(box=list(native.box), detail={
                    "backend": "maa", "text": row.text, "score": row.score,
                })
            return None

        response = read_native_cpu_ocr(argv.image, {"roi": roi, **options})
        if response and (match := response["match"]):
            return self.AnalyzeResult(box=match["box"], detail={
                "backend": "maa-cpu", "text": match["text"], "score": match["score"],
            })
        return None
