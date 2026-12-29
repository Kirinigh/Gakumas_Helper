import json
import unicodedata
from typing import Union, Optional
from difflib import SequenceMatcher

from utils import logger
from maa.define import RectType
from maa.context import Context
from maa.agent.agent_server import AgentServer
from maa.custom_recognition import CustomRecognition


@AgentServer.custom_recognition("ProduceChooseIdolAuto")
class ProduceChooseIdolAuto(CustomRecognition):
    """
    自动识别当前偶像名称和歌曲
    """

    # 文本相似度阈值，低于该值视为识别失败
    SIMILARITY_THRESHOLD = 0.7

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> Union[CustomRecognition.AnalyzeResult, Optional[RectType]]:
        choice = json.loads(argv.custom_recognition_param)
        idol_name = choice["idol_name"]
        song_name = choice["song_name"]
        recognized_name = ""
        recognized_song = ""

        true_end_detail = context.run_recognition(
            "ProduceChooseIdolTrueEnd",
            argv.image,
            pipeline_override={
                "ProduceChooseIdolTrueEnd": {
                    "recognition": "OCR",
                    "expected": ["True", "End"],
                    "roi": [430, 34, 266, 48],
                }
            },
        )
        if true_end_detail and true_end_detail.hit:
            logger.debug("识别到True End")
            idol_name_roi = [440, 128, 280, 64]
            song_name_roi = [380, 90, 320, 45]
        else:
            logger.debug("未识别到True End")
            idol_name_roi = [400, 98, 320, 64]
            song_name_roi = [340, 60, 380, 45]

        name_detail = context.run_recognition(
            "ProduceChooseIdolName",
            argv.image,
            pipeline_override={"ProduceChooseIdolName": {"recognition": "OCR", "roi": idol_name_roi}},
        )
        name_score = 0.0
        if name_detail and name_detail.hit:
            recognized_name = "".join([item.text for item in name_detail.all_results]).replace(" ", "")
            name_score = self.similarity_ratio(recognized_name, idol_name)
            logger.info(f"识别到偶像名称: {recognized_name}，相似度: {name_score:.2f}")

        song_detail = context.run_recognition(
            "ProduceChooseIdolSong",
            argv.image,
            pipeline_override={"ProduceChooseIdolSong": {"recognition": "OCR", "roi": song_name_roi}},
        )
        song_score = 0.0
        if song_detail and song_detail.hit:
            recognized_song = "".join([item.text for item in song_detail.all_results]).replace("[", "").replace("]", "")
            song_score = self.song_similarity_ratio(recognized_song, song_name)
            # 旧译名只匹配当前卡片的完整标题，避免短别名命中其他歌曲的片段。
            if aliases := choice.get("song_aliases"):
                actual = self.normalize_text(recognized_song)
                if actual and any(actual == self.normalize_text(alias) for alias in aliases):
                    song_score = 1.0
            logger.info(f"识别到歌曲名称: {recognized_song}，相似度: {song_score:.2f}")

        if name_score >= self.SIMILARITY_THRESHOLD and song_score >= self.SIMILARITY_THRESHOLD:
            return CustomRecognition.AnalyzeResult(box=[0, 0, 1, 1], detail={"detail": "识别偶像卡成功"})
        else:
            logger.debug(f"识别偶像卡失败，偶像相似度: {name_score:.2f}，歌曲相似度: {song_score:.2f}")
            return CustomRecognition.AnalyzeResult(box=None, detail={"detail": "识别偶像卡失败"})

    @staticmethod
    def normalize_text(text: str) -> str:
        """
        归一化 OCR 文本，抹平特殊符号带来的差异

        OCR 对特殊符号识别不稳定，例如「36℃ U･B･U」常被识别成「36°C U・B・U」，
        直接比较相似度只有 0.63，会导致该偶像卡无法被识别。
        NFKC 会先把全角转半角、把 ℃ 拆成 °C、把 ･ 转成 ・，
        之后只保留字母、数字、假名与汉字，符号与空格一律忽略。
        """
        return "".join(ch for ch in unicodedata.normalize("NFKC", text) if ch.isalnum())

    @staticmethod
    def similarity_ratio(str1, str2):
        """返回0-1之间的相似度分数，1表示完全相同（比较前先归一化，忽略符号差异）"""
        left = ProduceChooseIdolAuto.normalize_text(str1)
        right = ProduceChooseIdolAuto.normalize_text(str2)
        if not left or not right:
            return 0.0
        return SequenceMatcher(None, left, right).ratio()

    @classmethod
    def song_similarity_ratio(cls, recognized_song: str, song_name: str) -> float:
        """歌曲名完整包含时忽略皮肤附加文案，否则沿用相似度比较。"""
        recognized = cls.normalize_text(recognized_song)
        configured = cls.normalize_text(song_name)
        if not recognized or not configured:
            return 0.0
        if configured in recognized:
            return 1.0
        return SequenceMatcher(None, recognized, configured).ratio()


@AgentServer.custom_recognition("ProduceShowStart")
class ProduceShowStart(CustomRecognition):
    """
    检测通过屏幕是否旋转判断演出开始
    """

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> Union[CustomRecognition.AnalyzeResult, Optional[RectType]]:
        image = argv.image
        height, width = image.shape[0], image.shape[1]
        if height < width:
            return CustomRecognition.AnalyzeResult(box=[0, 0, 1, 1], detail={"detail": "屏幕旋转"})
        return CustomRecognition.AnalyzeResult(box=None, detail={"detail": "屏幕未旋转"})


@AgentServer.custom_recognition("ProduceMemoryConfigured")
class ProduceMemoryConfigured(CustomRecognition):
    def analyze(self, context, argv):
        from agent.route.memory_settings import options
        from agent.production.brain.memory_targets import configured

        active = configured(options(context))
        return CustomRecognition.AnalyzeResult(box=[0, 0, 1, 1] if active else None, detail={})


@AgentServer.custom_recognition("ProduceShowEnd")
class ProduceShowEnd(CustomRecognition):
    """
    检测通过屏幕是否旋转判断演出结束
    """

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> Union[CustomRecognition.AnalyzeResult, Optional[RectType]]:
        image = argv.image
        height, width = image.shape[0], image.shape[1]
        if height > width:
            return CustomRecognition.AnalyzeResult(box=[0, 0, 1, 1], detail={"detail": "屏幕旋转"})
        return CustomRecognition.AnalyzeResult(box=None, detail={"detail": "屏幕未旋转"})


@AgentServer.custom_recognition("IdolRoadSavedChallenge")
class IdolRoadSavedChallenge(CustomRecognition):
    def analyze(self, context, argv):
        from agent.live_decision.inventory import _inventory_ocr
        from agent.live_decision.idol_road_navigation import tower_resume_button

        def ocr(image, **kwargs):
            return _inventory_ocr(context, image, 'IdolRoadResultOCR', **kwargs)

        box = tower_resume_button(argv.image, ocr)
        return CustomRecognition.AnalyzeResult(box=list(box) if box else None, detail={})


@AgentServer.custom_recognition("IdolRoadDateNotice")
class IdolRoadDateNotice(CustomRecognition):
    def analyze(self, context, argv):
        from agent.live_decision.inventory import _inventory_ocr
        from agent.live_decision.idol_road_navigation import tower_date_button

        def ocr(image):
            return _inventory_ocr(context, image, 'IdolRoadResultOCR')

        point = tower_date_button(argv.image, ocr)
        return CustomRecognition.AnalyzeResult(box=[*point, 1, 1] if point else None, detail={})


@AgentServer.custom_recognition("IdolRoadExamVisible")
class IdolRoadExamVisible(CustomRecognition):
    def analyze(self, context, argv):
        from agent.live_decision.live_core.tower_vision import tower_exam_visible

        def classify(image):
            from agent.production.runtime import tower_play as runtime_tower_play
            from agent.live_decision.inventory import _inventory_ocr
            from agent.live_decision.hiro_maa_device import hiro_maa_ocr

            def ocr(frame, **kwargs):
                return _inventory_ocr(context, frame, 'IdolRoadResultOCR', **kwargs)

            with hiro_maa_ocr(ocr):
                return runtime_tower_play.tower_classify(image).name

        image = argv.image
        matched = False
        if getattr(image, 'shape', ()) == (1280, 720, 3):
            try:
                params = json.loads(getattr(argv, 'custom_recognition_param', '') or '{}')
            except (TypeError, json.JSONDecodeError):
                params = {}
            in_tower = isinstance(params, dict) and params.get('in_tower') is True
            try:
                matched = tower_exam_visible(image, in_tower=in_tower, context=context, classify=classify)
            except (ImportError, FileNotFoundError):
                pass
        return CustomRecognition.AnalyzeResult(box=[0, 0, 1, 1] if matched else None, detail={})


@AgentServer.custom_recognition("IdolRoadFormationVisible")
class IdolRoadFormationVisible(CustomRecognition):
    def analyze(self, context, argv):
        from agent.live_decision.inventory import _inventory_ocr
        from agent.live_decision.idol_road_formation import read_formation_overview

        rows = _inventory_ocr(context, argv.image, 'IdolRoadOCR')
        found = read_formation_overview(dict(text=row.text, box=row.box) for row in rows)
        return CustomRecognition.AnalyzeResult(box=[0, 0, 1, 1] if found is not None else None, detail={})


@AgentServer.custom_recognition("IdolRoadFloorVisible")
class IdolRoadFloorVisible(CustomRecognition):
    def analyze(self, context, argv):
        from agent.live_decision.inventory import _inventory_ocr
        from agent.live_decision.idol_road_navigation import read_floor_overview

        rows = _inventory_ocr(context, argv.image, 'IdolRoadOCR')
        found = read_floor_overview(argv.image, rows, None)
        return CustomRecognition.AnalyzeResult(box=[0, 0, 1, 1] if found is not None else None, detail={})


@AgentServer.custom_recognition("IdolRoadRankingVisible")
class IdolRoadRankingVisible(CustomRecognition):
    def analyze(self, context, argv):
        from agent.live_decision.inventory import _inventory_ocr
        from agent.live_decision.idol_road_battle import read_idol_road_result

        params = json.loads(argv.custom_recognition_param or '{}') or {}
        failed = params.get('failed', False)
        result = read_idol_road_result(_inventory_ocr(context, argv.image, 'IdolRoadResultOCR'))
        matched = result is not None and (result['rank'] > 3) == failed
        return CustomRecognition.AnalyzeResult(box=[0, 0, 1, 1] if matched else None, detail={})


@AgentServer.custom_recognition("IdolRoadClearVisible")
class IdolRoadClearVisible(CustomRecognition):
    def analyze(self, context, argv):
        from agent.live_decision.inventory import _inventory_ocr
        from agent.live_decision.idol_road_navigation import read_tower_clear_title

        titles = json.loads(argv.custom_recognition_param)['titles']
        rows = _inventory_ocr(context, argv.image, 'IdolRoadOCR')
        matched = read_tower_clear_title(rows) in titles
        return CustomRecognition.AnalyzeResult(box=[0, 0, 1, 1] if matched else None, detail={})


@AgentServer.custom_recognition("ProduceCardsFlagAuto")
class ProduceCardsFlagAuto(CustomRecognition):
    """
    自动识别出牌场景
    """

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> Union[CustomRecognition.AnalyzeResult, Optional[RectType]]:
        health = context.run_recognition("ProduceRecognitionHealthFlag", argv.image)
        if health and health.hit:
            for node in ("ProduceRecognitionCards", "ProduceRecognitionNoCards"):
                hand = context.run_recognition(node, argv.image)
                if hand and hand.hit:
                    logger.success("事件: 出牌场景")
                    return CustomRecognition.AnalyzeResult(box=[0, 0, 1, 1], detail={"detail": "识别到出牌场景"})
        return CustomRecognition.AnalyzeResult(box=None, detail={"detail": "未识别到选择场景"})
