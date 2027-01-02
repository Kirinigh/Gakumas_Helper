"""Arena pipeline recognition on Maa's current frame."""

import json

from maa.agent.agent_server import AgentServer
from maa.custom_recognition import CustomRecognition

from agent.arena_winrate.task_log import arena_task_log
from agent.live_decision.simd_ocr import without_vulkan_cold_wait
from agent.live_decision.ocr_nodes import read_ocr_node
from agent.arena_winrate.cancellation import ArenaTaskCancelled
from agent.arena_winrate.challenge_flow import ArenaChallengeFlowError, ArenaChallengeRecordStore
from agent.arena_winrate.maa_challenge_actions import (
    observe_finish_rating,
    recognize_pending_outcome,
    recognize_result_communication,
)


@AgentServer.custom_recognition("ArenaChallengeFinishRating")
class ArenaChallengeFinishRating(CustomRecognition):
    def analyze(self, context, argv):
        finish = context.run_recognition("ChallengeFinishButton", argv.image)
        if not finish or not finish.hit or finish.box is None:
            return None
        detail = {}
        state = arena_task_log.current(context)
        if state is not None and state.enabled:
            try:
                pending = ArenaChallengeRecordStore().load_pending()
                if (
                    pending and pending.get("capture_rating_points") is True
                    and pending.get("origin_run_id") == state.run_id
                ):
                    reward = observe_finish_rating(context, argv.image)
                    if reward is not None:
                        detail = {"capture_id": pending["capture_id"], "rating_reward": reward}
            except ArenaTaskCancelled:
                return None
            except (ArenaChallengeFlowError, AttributeError, OSError, RuntimeError, ValueError, TypeError):
                # Optional OCR cannot change the independently matched Finish button.
                pass
        return self.AnalyzeResult(box=list(finish.box), detail=detail)


@AgentServer.custom_recognition("ArenaChallengeOutcomePage")
class ArenaChallengeOutcomePage(CustomRecognition):
    def analyze(self, context, argv):
        try:
            evidence = recognize_pending_outcome(context, argv.image)
        except ArenaTaskCancelled:
            return None
        if evidence is None:
            return None
        detail = {"capture_id": evidence["capture_id"]}
        if "retry_box" in evidence:
            detail["retry_box"] = list(evidence["retry_box"])
        return CustomRecognition.AnalyzeResult(box=evidence["box"], detail=detail)


@AgentServer.custom_recognition("ArenaPipelineText")
class ArenaPipelineText(CustomRecognition):
    @without_vulkan_cold_wait()
    def analyze(self, context, argv):
        override = {
            "expected": json.loads(argv.custom_recognition_param)["expected"],
            "roi": list(argv.roi),
            "order_by": "Horizontal",
        }
        observed = read_ocr_node(
            context, argv.image, "ArenaReaderOCR", override=override,
            accept=lambda rows: len(rows) == 1, prefer_gpu=True,
        )
        if observed.best is None:
            return None
        return self.AnalyzeResult(box=list(observed.best.box), detail={"text": observed.best.text})


@AgentServer.custom_recognition("ArenaResultCommunication")
class ArenaResultCommunication(CustomRecognition):
    @without_vulkan_cold_wait()
    def analyze(self, context, argv):
        box = recognize_result_communication(context, argv.image)
        if box is None:
            return None
        return self.AnalyzeResult(box=list(box), detail={})
