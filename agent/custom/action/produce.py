import re
import json
import time
import random
from typing import Any, Dict, List, Optional
from collections import Counter

from utils import logger, log_diagnostic
from maa.context import Context
from maa.custom_action import CustomAction
from maa.agent.agent_server import AgentServer

from agent.utils import task_control
from agent.route.battle_policy import FAST_PROFILE, STRONG_PROFILE, UINET21_PROFILE, cultivation_algorithm
from agent.live_decision.ocr_nodes import read_ocr_node
from agent.live_decision.hif_capture_adapter import MAA_CAPTURE_ERROR_PREFIX

_cultivation_entries = {}


def _cultivation_stage(label):
    if not isinstance(label, str):
        return '培育考试'
    label = label.partition('#')[0]
    if match := re.fullmatch(r'qualify-([1-3])', label):
        return f'HIF 选拔第 {match[1]} 场'
    if match := re.fullmatch(r'r([12])', label):
        return f'HIF 本战第 {match[1]} 轮'
    if label.startswith(('hajime-lesson', 'lesson-')):
        return '培育练习'
    return {
        'hajime-mid1': '初中间试镜', 'hajime-final': '初最终试镜',
        'nia-mid1': 'NIA 第一场试镜', 'nia-mid2': 'NIA 第二场试镜', 'nia-final': 'NIA 最终试镜',
    }.get(label, '培育考试')


def _report_cultivation(row, *, show_result=True):
    """Write the original event locally and publish only confirmed progress."""
    log_diagnostic(json.dumps(row, ensure_ascii=False))
    event = row.get('event')
    stage = _cultivation_stage(row.get('label') or row.get('exam') or '')
    if event == 'exam_enter':
        logger.info(f'{stage}开始。')
    elif event == 'memory_settlement':
        logger.info(row['message'])
    elif event == 'hiro_cultivation_settled':
        logger.info('自动培育已完成。')
    elif show_result:
        if event in ('cultivation_exam_result', 'produce_exam_result'):
            score = row.get('score')
            if row.get('failed') and score is None:
                logger.info(f'{stage}不合格。')
                return
        elif event == 'hiro_formal_hif_result' and row.get('status') == 'TERMINAL_VERIFIED':
            stage = _cultivation_stage(f'r{row.get("round_number")}')
            score = row.get('score')
        elif event == 'finals_round_result' and row.get('page_kind') == 'final':
            stage = 'HIF 本战总成绩'
            score = row.get('score')
        else:
            return
        if type(score) is int and score >= 0:
            rank = row.get('rank')
            placement = f'，第 {rank} 名' if type(rank) is int and rank > 0 else ''
            logger.info(f'{stage}结算：{score:,} 分{placement}。')


_CULTIVATION_STOP_REASONS = {
    'fast_runtime_frozen_resource_missing:shuki_uinet.onnx': '未找到本机薯ki v1.0 权重。请准备对应模型或选择已有策略。',
    'fast_runtime_frozen_resource_changed:shuki_uinet.onnx': '本机薯ki权重与所选版本不符。',
    'fast_runtime_frozen_resource_missing:gkms_uinet_2.1hn.onnx': '未找到本机 UINet 2.1hn 权重。请准备对应模型或选择已有策略。',
    'fast_runtime_frozen_resource_changed:gkms_uinet_2.1hn.onnx': '本机 UINet 2.1hn 权重与所选版本不符。',
    'cultivation_exam_scenario_unknown': '无法确认当前培育模式。',
    'cultivation_exam_policy_unknown': '无法识别所选出牌策略，请重新选择。',
    'cultivation_legend_idol_unsupported': '初 LEGEND 的首个支持组合为花海咲季「ガラクタロード」。',
    'cultivation_legend_resume_unverified': '无法验证初 LEGEND 存档的身份，请从大厅开始新一局。',
    'cultivation_exam_launch_not_observed': '缺少本次培育的开局读数。',
    'cultivation_exam_launch_idol_unread': '无法确认当前培育的偶像。',
    'cultivation_exam_max_stamina_unread': '无法读取体力上限。',
    'cultivation_exam_audition_binding_ambiguous': '无法确认当前试镜场次。',
    'cultivation_exam_audition_configuration_unread': '无法读取当前试镜配置。',
    'cultivation_hajime_opening_deck_unverified': '初试镜开局牌组未能完整确认，已停止出牌。',
    'cultivation_hajime_opening_changed_after_deck_review': '确认牌组后开局画面已变化，已停止出牌。',
    'cultivation_hajime_resume_opening_unverified': '无法确认当前画面仍是原试镜首回合，已停止出牌。',
    'cultivation_hajime_deck_control_changed': '牌组按钮状态已变化，已停止操作。',
    'cultivation_hajime_deck_panel_changed': '牌组页面已变化，已停止操作。',
    'cultivation_exam_lesson_master_ambiguous': '无法确认当前练习课程。',
    'idol_road_displayed_result_unread': '无法读取游戏结算。',
    'idol_road_no_progress:tower-ranking-update-confirm': '无法确认排名积分弹窗已关闭并返回结算页。',
    'Maa exam returned without a settlement': '未读到考试结算。',
    'current battle capture failed': '无法读取游戏画面。',
    'current page is not a playable HIF opening': '当前画面还未进入可出牌的本战。',
    'HIF finals not settled': '未能确认本战结算。',
    'ChinAI ACTION_SELECT：initial item missing or inconsistent with potential_rank':
        '首日固有 P 道具缺失或与才能开花等级冲突。请保留当前进度，核对偶像和才能开花等级，不要重新开局。',
    'ChinAI HIF 编成：无法按才能开花等级确定初始 P 道具':
        '无法按才能开花等级确定初始 P 道具，请核对偶像资料和主表。',
    'the existing HIF input receipt is unresolved': '有一笔游戏操作尚待确认。',
    'the existing HIF fast and strong finals profiles require a Sense idol': '所选本战策略仅支持感性偶像。',
    '本战确认页的偶像与客户端所选偶像不一致，请检查游戏中的编成。': '本战确认页的偶像与设置不一致。',
    'failed': '未通过考试。',
    'exam_scene_unresolved': '无法确认当前选拔画面。',
    'qualifier_memory_unread': '无法读取选拔回忆。',
    'qualifier_eliminated': '选拔未通过，本次未获得可接入本战的选拔回忆。',
    'exam_no_progress': '游戏画面未继续推进。',
    'cultivation_unsettled_hif_segment:main': '本战仍有未结算的考试记录，请从本战入口继续。',
    'cultivation_unsettled_hif_segment:qualify': '选拔仍有未结算的考试记录，请从选拔入口继续。',
}

_EXAM_RECOVERY_MESSAGES = {
    '沿用存档策略只能继续已有的本战。',
    '原本战出牌回执尚未结算。',
    '原本战回执属于另一局。',
    '原本战存档未记录已确认的偶像。',
    '最近的本战存档已结束或属于另一位偶像。',
    '原培育仍有待核的页面或资源派发，已保留原始记录。',
    '当前本战记录缺少原出牌策略。',
    '没有找到与当前游戏和偶像对应的未结束本战存档。',
    '上次考试输入的 Maa 回执缺失，无法核销。',
    '当前考试画面与上次已结算的手牌或状态不符。',
    '当前选择页与上次已派发的效果不符。',
    '上次考试的状态效果与当前画面无法对账。',
    '存档的选牌回执与当前待结算效果不符。',
    '本战开始已提交，仍显示开始确认页。',
    '本战缺少当前场次的策略回执，画面也未确认是开场。',
}


def _capture_stop_reason(detail):
    # The controller can include an OS error and a local file path after this prefix.
    reason = detail.removeprefix(MAA_CAPTURE_ERROR_PREFIX)
    if reason in ('窗口尺寸已变化，请重新读取画面', '画面已被替换，请重新读取画面', '窗口尺寸尚未稳定',
                  '控制器未成功截图', '控制器未返回 8 位图像'):
        return detail
    return MAA_CAPTURE_ERROR_PREFIX + '请检查游戏窗口和控制器连接。'


def _cultivation_stop_reason(detail):
    if detail.startswith('回忆结算：'):
        return detail
    if detail.startswith(MAA_CAPTURE_ERROR_PREFIX):
        return _capture_stop_reason(detail)
    if detail in _EXAM_RECOVERY_MESSAGES:
        return detail
    if detail.startswith('cultivation_exam_record_write_failed: '):
        return '无法保存本次考试的动作记录，已停止后续操作。'
    if re.fullmatch(r'上次考试输入 \d+ 已派发，当前后态尚不能核销。', detail):
        return '上次操作已发送，当前画面还无法确认结果。'
    if match := re.fullmatch(r'当前考试仍有 ([\w.-]+) 的未结算记录，请用该策略续跑。', detail):
        labels = {FAST_PROFILE: '快速', STRONG_PROFILE: '高分参考', UINET21_PROFILE: 'UINet 2.1',
                  'shuki-v1': '薯ki v1.0', 'daishuki-v1': '大薯ki', 'uinet-2.1hn': 'UINet 2.1hn',
                  'uinet-2.1': 'UINet 2.1', 'uinet-1.1': 'UINet 1.1', 'recommended': '游戏推荐'}
        prior = labels.get(match[1])
        return f'上次考试尚未结算，请选择「{prior}」继续。' if prior else '上次考试尚未结算，请选择原出牌策略继续。'
    return _CULTIVATION_STOP_REASONS.get(detail, '请核对当前游戏画面。')


def _report_cultivation_stop(context, phase, error, *, message=None):
    detail = str(error)
    log_diagnostic(json.dumps(dict(event='cultivation_stopped', phase=phase, reason=detail), ensure_ascii=False))
    if getattr(getattr(context, 'tasker', None), 'stopping', False):
        return
    reason = _cultivation_stop_reason(detail)
    logger.error(message or f'{phase}已停止：{reason}')


def _record_recommended_input(action, job):
    job_id = getattr(job, 'job_id', getattr(job, 'task_id', None))
    succeeded = _recommended_input_succeeded(job)
    _report_cultivation(dict(event='produce_recommended_input', action=action,
        job_id=job_id if type(job_id) is int else None,
        succeeded=succeeded if type(succeeded) is bool else None))


def _recommended_input_succeeded(job):
    succeeded = getattr(job, 'succeeded', None)
    if succeeded is None:
        succeeded = getattr(getattr(job, 'status', None), 'succeeded', None)
    return succeeded


def _cultivation_option(context, argv):
    task = getattr(argv, 'task_detail', None)
    if getattr(task, 'entry', None) != 'Produce':
        return None, {}
    node = context.get_node_data('ProduceCultivationBattleSettings') or {}
    scenario = context.get_node_data('ProduceCultivationScenarioSettings') or {}
    return task.task_id, {**(node.get('attach') or {}), **(scenario.get('attach') or {})}


@AgentServer.custom_action("ProduceBindCultivationExam")
class ProduceBindCultivationExam(CustomAction):
    def run(self, context, argv):
        task, settings = _cultivation_option(context, argv)
        try:
            algorithm = cultivation_algorithm(settings.get('algorithm'))
            if task is not None and argv.node_name == 'ProduceLauncher':
                from agent.route.memory_settings import prepare_classic

                prepare_classic(context)
        except (ImportError, KeyError, OSError, RuntimeError, StopIteration, TypeError, ValueError) as error:
            _report_cultivation_stop(context, '培育考试开局读取', error)
            return False
        if task is not None and algorithm != 'recommended':
            from live_decision.inventory import _inventory_ocr

            from agent.live_decision.cultivation_maa_exam import (
                _stamina,
                _parameters,
                cultivation_master,
                read_cultivation_entry,
                read_cultivation_briefing,
            )

            try:
                image = context.tasker.controller.post_screencap().wait().get()
                rows = tuple(_inventory_ocr(context, image, 'ProduceRecognitionScore'))
                if argv.node_name == 'ProduceLauncher':
                    _cultivation_entries.pop(task, None)
                    _cultivation_entries[task] = read_cultivation_entry(rows, settings['produce'], cultivation_master())
                elif (entry := _cultivation_entries.get(task)) is not None:
                    phase, number = read_cultivation_briefing(rows)
                    if phase:
                        if entry.round_key != phase:
                            entry.audition_number = None
                        entry.round_key = phase
                        entry.audition_number = number if number is not None else entry.audition_number
                        entry.parameters = _parameters(rows) or entry.parameters
                        entry.max_stamina = _stamina(rows) or entry.max_stamina
            except (KeyError, TypeError, ValueError, RuntimeError, OSError, ImportError) as error:
                _report_cultivation_stop(context, '培育考试开局读取', error)
                return False
        click_params = {'target_offset': [0, 0, 0, -10]} if argv.node_name in (
            'ProduceButton', 'ProduceNIAButton') else {}
        original = {'action': {'type': 'Click', 'param': click_params}}
        action = None
        try:
            action = context.run_action(argv.node_name, box=argv.box, pipeline_override={argv.node_name: original})
        finally:
            _report_cultivation(dict(event='cultivation_entry_input', node=argv.node_name,
                                     action_id=getattr(action, 'action_id', None),
                                     succeeded=getattr(action, 'success', None)))
        return bool(action and action.success)


@AgentServer.custom_action("ProduceSettleMemory")
class ProduceSettleMemory(CustomAction):
    def run(self, context, argv):
        from agent.route.memory_settings import after_generation

        try:
            return after_generation(context, argv, _report_cultivation)
        except (ImportError, KeyError, OSError, RuntimeError, StopIteration, TypeError, ValueError) as error:
            _report_cultivation_stop(context, '回忆结算', error)
            return False


def _ocr_score_pair(context, image, roi):
    return read_ocr_node(context, image, "ProduceRecognitionScore", override={"roi": roi},
                         accept=lambda rows: len(rows) == 2).rows


class ProduceChooseEventBase(CustomAction):
    """
    培育事件选择基类。

    子类需定义以下类属性：
    - SUGGESTION_CONFIG: 老师建议匹配配置
    - EVENT_CONFIG: 事件图片配置
    - RUN_TASK_MAP: 需要执行run_task的事件映射

    可覆盖的钩子方法：
    - _get_preference: 获取属性偏好设置
    - _choose_extra_before_attrs: SP之后、属性课程之前的额外优先事件
    - _choose_extra_after_outing: 外出之后的额外优先事件
    """

    # 子类需覆盖
    SUGGESTION_CONFIG: dict = {}
    EVENT_CONFIG: dict = {}
    RUN_TASK_MAP: dict = {}
    SUGGESTION_ROI: list = [270, 160, 350, 80]
    EVENT_ICON_OFFSET = (0, 0)
    REST_COUNT_ROI = [580, 755, 135, 75]

    # 阈值常量
    CLICK_DELAY = 0.5
    ACTION_DELAY = 3.0
    PREFERENCE_LIST = ["Da", "Vi", "Vo"]
    FIRST_NEAR_FULL_RATIO = 0.85
    ATTR_STOP_RATIO = 0.8
    LOW_HEALTH_RATIO = 0.2
    LOW_HEALTH_VALUE = 8

    def __init__(self):
        super().__init__()
        self.first = "Vi"
        self.second = "Da"

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        if context.tasker.stopping:
            return False
        logger.success("事件: 选择事件")

        preference = self._get_preference(context, argv)
        self.first = preference["first"]
        self.second = preference["second"]
        log_diagnostic(f"第一属性: {self.first}, 第二属性: {self.second}")

        image = self._get_screenshot(context)
        if image is None or context.tasker.stopping:
            return False

        suggestion = ""
        if context.get_node_data("ProduceSuggestion").get("enabled", True):
            suggestion = self._get_suggestion(context, image)

        observed_health = self._get_health(context, image)
        health_data = observed_health or {"current": 34, "max": 34, "ratio": 1.0}
        points = self._get_current_points(context, image) or 0
        score = self._get_current_score(context, image) or {"Vo": 0, "Da": 0, "Vi": 0, "max": 1}
        events = self._get_available_events(context, image)

        best_event = self._choose_best_event(suggestion, health_data, points, score, events)
        if not best_event:
            logger.info("无可用事件")
            return True

        # 休息前检查：次数用完（检测到"あと0回"）时不可休息，改选其他事件
        if best_event.get("run_task") == "ProduceChooseRest" and not self._is_rest_available(context, image):
            log_diagnostic("休息次数已用完，改选其他事件")
            best_event = self._choose_best_event(suggestion, health_data, points, score, events, allow_rest=False)
            if not best_event:
                logger.info("无可用事件")
                return True

        # 老师建议和保底分支也保留实际课程的 SP 标记，不改变选择优先级。
        name = best_event["name"]
        if name in ("Vo", "Da", "Vi") and any(event.get("SP") and event.get(name) == best_event["box"] for event in events):
            best_event["name"] = name + "_SP"
        box = best_event["box"]
        log_diagnostic(f"选择事件: {best_event['name']}, 坐标: ({box[0] + box[2] // 2}, {box[1] + box[3] // 2})")

        task, _ = _cultivation_option(context, argv)
        if (entry := _cultivation_entries.get(task)) is not None:
            values = tuple(score[key] for key in ('Vo', 'Da', 'Vi'))
            if all(value > 0 for value in values):
                entry.parameters = values
            if observed_health is not None and observed_health['max'] > 0:
                entry.max_stamina = observed_health['max']
            label = best_event['name']
            entry.lesson_kind = ('sp' if label.endswith('_SP') else 'normal'
                                 if label in ('Vo', 'Da', 'Vi') else None)

        return self._execute_event(context, best_event)

    def _get_preference(self, context: Context, argv: CustomAction.RunArg) -> dict:
        """获取偏好设置，默认从argv解析。"""
        try:
            params = json.loads(argv.custom_action_param)
            first = params.get("first") if isinstance(params, dict) else None
            second = params.get("second") if isinstance(params, dict) else None
            return {"first": first if first in self.PREFERENCE_LIST else "Vi", "second": second if second in self.PREFERENCE_LIST else "Da"}
        except (json.JSONDecodeError, AttributeError):
            log_diagnostic("偏好设置解析失败，使用默认值")
            return {"first": "Vi", "second": "Da"}

    def _is_rest_available(self, context: Context, image) -> bool:
        """检测休息是否可用：休息按钮剩余次数区域出现「あと0回」时不可休息。"""
        reco_detail = context.run_recognition(
            "ProduceRecognitionRestCount",
            image,
            pipeline_override={
                "ProduceRecognitionRestCount": {
                    "recognition": "OCR",
                    "roi": self.REST_COUNT_ROI,
                    "expected": ["あと[0０]回", "剩余[0０]次"],  # 兼容全角/半角 0
                }
            },
        )
        if reco_detail and reco_detail.hit:
            log_diagnostic("休息次数已用完")
            return False
        return True

    def _choose_best_event(
        self, suggestion: str, health_data: dict, points: int, score: dict, events: list, allow_rest: bool = True
    ) -> Optional[dict]:
        """
        根据获取到的信息从可用事件中选择最佳事件。

        Returns:
            dict: {"name": str, "box": [x, y, w, h], "run_task": str}，None表示无事件可选
        """
        max_score = score.get("max", 1)
        first_ratio = score.get(self.first, 0) / max_score if max_score > 0 else 0
        second_ratio = score.get(self.second, 0) / max_score if max_score > 0 else 0
        is_first_near_full = first_ratio >= self.FIRST_NEAR_FULL_RATIO
        is_first_stopped = first_ratio >= self.ATTR_STOP_RATIO
        is_second_stopped = second_ratio >= self.ATTR_STOP_RATIO

        # 0. 低体力处理
        current_health = health_data["current"] if health_data else 0
        ratio_health = health_data["ratio"] if health_data else 1.0
        if current_health < self.LOW_HEALTH_VALUE or ratio_health < self.LOW_HEALTH_RATIO:
            go_out = self._find_event_by_name(events, "外出")
            if go_out and points >= 100:
                return self._make_event("外出", go_out)
            if allow_rest:
                log_diagnostic("体力过低，选择休息")
                return {"name": "rest", "box": [0, 0, 0, 0], "run_task": "ProduceChooseRest"}
            # 休息不可用（次数用完），继续走后续优先级

        # 1. 老师建议
        suggestion_attr = self._parse_suggestion(suggestion)
        if suggestion_attr:
            event = self._find_attr_event(events, suggestion_attr)
            if event:
                return self._make_event(suggestion_attr, event)

        # 2. SP（第一属性，仅当属性未达80%时）
        if not is_first_stopped:
            event = self._find_attr_event(events, self.first, need_sp=True)
            if event:
                return self._make_event(f"{self.first}_SP", event)

        # 3. SP（第二属性，仅当属性未达80%时）
        if not is_second_stopped:
            event = self._find_attr_event(events, self.second, need_sp=True)
            if event:
                return self._make_event(f"{self.second}_SP", event)

        # 钩子：SP之后、属性课程之前的额外优先事件（NIA的"营业"）
        extra = self._choose_extra_before_attrs(events)
        if extra:
            return extra

        # 4. 第一属性课程（属性未达80%时）
        if not is_first_stopped:
            event = self._find_attr_event(events, self.first, need_sp=False)
            if event:
                return self._make_event(self.first, event)

        # 5. 第二属性课程（第一属性停止或快满时，且第二属性未达80%）
        if (is_first_stopped or is_first_near_full) and not is_second_stopped:
            event = self._find_attr_event(events, self.second, need_sp=False)
            if event:
                return self._make_event(self.second, event)

        # 6. 交谈/活动（优先交谈，不满足则活动）
        if points >= 100:
            event = self._find_event_by_name(events, "交谈")
            if event:
                return self._make_event("交谈", event)
        event = self._find_event_by_name(events, "活动")
        if event:
            return self._make_event("活动", event)

        # 7. 上课（部分子类无此事件，由EVENT_CONFIG控制）
        event = self._find_event_by_name(events, "上课")
        if event:
            return self._make_event("上课", event)

        # 8. 外出
        event = self._find_event_by_name(events, "外出")
        if event:
            return self._make_event("外出", event)

        # 钩子：外出之后、其他属性SP之前的额外优先事件（NIA的"指导"）
        extra = self._choose_extra_after_outing(events)
        if extra:
            return extra

        # 9. SP（其他属性）
        for attr in ["Vo", "Da", "Vi"]:
            if attr not in [self.first, self.second]:
                event = self._find_attr_event(events, attr, need_sp=True)
                if event:
                    return self._make_event(f"{attr}_SP", event)

        # 保底：从剩余事件中随机选择
        if events:
            fallback = self._find_any_event(events)
            if fallback:
                log_diagnostic(f"所有优先级未命中，保底选择: {fallback['name']}")
                return fallback

        return None

    def _choose_extra_before_attrs(self, events: list) -> Optional[dict]:
        """钩子：SP之后、属性课程之前的额外优先事件。子类可覆盖。"""
        return None

    def _choose_extra_after_outing(self, events: list) -> Optional[dict]:
        """钩子：外出之后的额外优先事件。子类可覆盖。"""
        return None

    def _execute_event(self, context: Context, event: dict) -> bool:
        """休息由流水线定位。其他事件在首击成功后确认。"""
        run_task = event.get("run_task")
        tasker = context.tasker
        if run_task == "ProduceChooseRest":
            if tasker.stopping:
                return False
            task = context.run_task("ProduceRestEntry")
            return bool(task and task.status.succeeded and not tasker.stopping)
        box = event["box"]

        x = box[0] + box[2] // 2
        y = box[1] + box[3] // 2
        if not task_control.double_click_running(tasker, x, y, self.CLICK_DELAY):
            return False
        if not task_control.wait_running(tasker, self.ACTION_DELAY):
            return False
        if run_task:
            log_diagnostic(f"执行任务{run_task}")
            context.run_task(run_task)
        return not tasker.stopping

    def _find_attr_event(self, events: list, attr: str, need_sp: bool = False) -> Optional[list]:
        """查找指定属性事件的坐标。need_sp=True时只返回有SP标记的属性事件。"""
        for event in events:
            if attr in event:
                if need_sp and not event.get("SP"):
                    continue
                return event[attr]
        return None

    def _find_event_by_name(self, events: list, event_name: str) -> Optional[list]:
        """从事件列表中查找指定名称事件的坐标。"""
        for event in events:
            for key in event:
                if event_name in key:
                    return event[key]
        return None

    def _find_any_event(self, events: list) -> Optional[dict]:
        """从事件列表中获取任意第一个可用事件。"""
        for event in events:
            for key in event:
                if key not in ["SP"] and isinstance(event[key], list):
                    run_task = self.RUN_TASK_MAP.get(key, "")
                    return self._make_event(key, event[key], run_task=run_task)
        return None

    def _make_event(self, name: str, box: list, run_task: str = "") -> dict:
        """创建事件字典，run_task默认为空时从RUN_TASK_MAP自动获取。"""
        return {"name": name, "box": box, "run_task": run_task or self.RUN_TASK_MAP.get(name, "")}

    def _parse_suggestion(self, suggestion: str) -> Optional[str]:
        """从老师建议中解析属性名称，匹配SUGGESTION_CONFIG中的关键词。"""
        if not suggestion:
            return None
        for attr in ["Vo", "Da", "Vi"]:
            for keyword in self.SUGGESTION_CONFIG[attr].get("keyword", []):
                if keyword in suggestion:
                    return attr
        return None

    @staticmethod
    def _get_screenshot(context: Context):
        """获取屏幕截图"""
        return context.tasker.controller.post_screencap().wait().get()

    def _get_suggestion(self, context: Context, image) -> str:
        """获取建议课程"""
        reco_detail = context.run_recognition(
            "ProduceChooseEventSuggestion",
            image,
            pipeline_override={"ProduceChooseEventSuggestion": {"recognition": "OCR", "roi": self.SUGGESTION_ROI}},
        )

        if not (reco_detail and reco_detail.hit):
            return ""

        suggestion_text = "".join(item.text for item in reco_detail.filtered_results)
        log_diagnostic(f"老师建议: {suggestion_text}")
        return suggestion_text

    @staticmethod
    def _get_health(context: Context, image) -> Optional[dict]:
        """获取体力比例"""
        found = read_ocr_node(context, image, "ProduceRecognitionHealth").best
        if not found:
            return None

        try:
            health_parts = found.text.split("/")
            current_health = int("".join(filter(str.isdigit, health_parts[0])))
            max_health = int("".join(filter(str.isdigit, health_parts[1])))
            ratio = current_health / max_health
            log_diagnostic(f"体力: {current_health}/{max_health} ({ratio:.2%})")
            return {"current": current_health, "max": max_health, "ratio": ratio}
        except (ValueError, IndexError, ZeroDivisionError):
            log_diagnostic("体力数据解析失败")
            return None

    @staticmethod
    def _get_current_points(context: Context, image) -> Optional[int]:
        """获取当前积分"""
        found = read_ocr_node(context, image, "ProduceRecognitionPoint",
                              override={"roi": [320, 90, 130, 54]}).best
        if not found:
            return None
        try:
            points = int(found.text.replace(",", ""))
            log_diagnostic(f"积分: {points}")
            return points
        except ValueError:
            log_diagnostic("积分数据解析失败")
            return None

    @staticmethod
    def _get_current_score(context: Context, image) -> Optional[dict]:
        """获取当前得分"""
        score = {
            "Vo": 0,
            "Da": 0,
            "Vi": 0,
            "max": 0,
        }
        for i in range(3):
            rows = _ocr_score_pair(context, image, [150 + i * 150, 668, 136, 80])
            if len(rows) == 2:
                current_score = int("".join(filter(str.isdigit, rows[0].text)))
                max_score = int("".join(filter(str.isdigit, rows[1].text)))
                log_diagnostic(f"第{i + 1}列得分: {current_score} / {max_score}")
                score[["Vo", "Da", "Vi"][i]] = current_score
                score["max"] = max_score if score["max"] < max_score < 9999 else score["max"]
        try:
            log_diagnostic(f"当前得分: Vo={score['Vo']}, Da={score['Da']}, Vi={score['Vi']}, Max={score['max']}")
            return score
        except ValueError:
            log_diagnostic("积分数据解析失败")
            return None

    def _get_available_events(self, context: Context, image) -> List[Dict[str, Any]]:
        """逐项识别可用事件，按课程图标的位置检查 SP，兼容不同按钮数量。"""
        available_events = []

        for event_name, event_img in self.EVENT_CONFIG.items():
            reco_detail = context.run_recognition(
                "ProduceRecognitionEvent",
                image,
                pipeline_override={
                    "ProduceRecognitionEvent": {"recognition": "TemplateMatch", "template": event_img, "roi": [0, 880, 720, 220]}
                },
            )
            if reco_detail and reco_detail.hit:
                box = list(reco_detail.best_result.box)
                event = {event_name: box}
                if event_name in ["Da", "Vi", "Vo"]:
                    # 从图标本体还原按钮锚点，徽标范围同时覆盖初/NIA。
                    offset_x, offset_y = self.EVENT_ICON_OFFSET
                    sp_roi = [max(0, box[0] - offset_x - 50), max(0, box[1] - offset_y - 100), 110, 140]
                    event["SP"] = self._get_sp_course(context, image, sp_roi)
                available_events.append(event)

        log_diagnostic("可用事件: " + ", ".join(name for event in available_events for name in event if name != "SP"))
        log_diagnostic(str(available_events))
        return available_events

    def _get_sp_course(self, context: Context, image, sp_roi: List[int]) -> bool:
        """获取SP课程选择"""
        reco_detail = context.run_recognition(
            "ProduceChooseEventSp",
            image,
            pipeline_override={"ProduceChooseEventSp": {"recognition": "TemplateMatch", "template": "produce/sp.png", "roi": sp_roi}},
        )
        if reco_detail and reco_detail.hit:
            log_diagnostic(f"{sp_roi}存在SP课程")
            return True
        return False


@AgentServer.custom_action("ProduceChooseEventAuto")
class ProduceChooseEventAuto(ProduceChooseEventBase):
    """
    自动选择培育事件。

    选择优先级顺序（从高到低）：
    1. 低体力保护：体力 < 20% 或体力值 < 8时，优先外出恢复体力，其次休息
    2. 老师建议：根据OCR结果匹配Vo/Da/Vi属性关键词
    3. SP课程（第一属性，仅当该属性分数占比 < 80%时）
    4. SP课程（第二属性，仅当该属性分数占比 < 80%时）
    5. 第一属性课程（仅当该属性分数占比 < 80%时）
    6. 第二属性课程（仅当第一属性分数占比 >= 85%时，且第二属性占比 < 80%）
    7. 交谈/活动：优先交谈消耗points商店购物（需points >= 100），不满足则活动获得points
    8. 上课：提升Vo/Da/Vi
    9. 外出：恢复体力
    10. SP课程（非第一/第二属性）
    保底：以上均未命中时，从剩余事件中任选一个
    """

    SUGGESTION_CONFIG = {
        "Vo": {"img": "produce/Vo.png", "keyword": ["ボーカル", "唱歌"]},
        "Da": {"img": "produce/Da.png", "keyword": ["ダンス", "舞蹈"]},
        "Vi": {"img": "produce/Vi.png", "keyword": ["ビジュアル", "视觉"]},
        "体力": {"img": "produce/rest.png", "keyword": ["体力"]},
        "交谈": {"img": "produce/chat.png", "keyword": ["先生に相談して", "咨询"]},
    }

    # 只匹配图标正文，排除渐变底色、边角及事件标签对相关系数的干扰。
    EVENT_ICON_OFFSET = (30, 20)
    EVENT_CONFIG = {
        "Vo": "produce/Vo.png",
        "Da": "produce/Da.png",
        "Vi": "produce/Vi.png",
        "交谈": "produce/chat.png",
        "上课": "produce/lesson.png",
        "活动": "produce/event.png",
        "外出": "produce/go_out.png",
    }

    RUN_TASK_MAP = {
        "交谈": "ProduceShoppingEntry",
    }

    def _get_preference(self, context: Context, argv: CustomAction.RunArg) -> dict:
        preference = context.get_node_data("ProduceChooseNIAEventFlag").get("action", {}).get("param", {}).get("custom_action_param", {})
        if "first" not in preference or "second" not in preference:
            log_diagnostic("偏好设置解析失败，使用默认值")
        return {"first": preference.get("first", "Vi"), "second": preference.get("second", "Da")}


@AgentServer.custom_action("ProduceChooseNIAEventAuto")
class ProduceChooseNIAEventAuto(ProduceChooseEventBase):
    """
    自动选择NIA培育事件。

    选择优先级顺序（从高到低）：
    1. 低体力保护：体力 < 20% 或体力值 < 8时，优先外出恢复体力，其次休息
    2. 老师建议：根据OCR结果匹配Vo/Da/Vi属性关键词
    3. SP课程（第一属性，仅当该属性分数占比 < 80%时）
    4. SP课程（第二属性，仅当该属性分数占比 < 80%时）
    5. 营业：获得score
    6. 第一属性课程（仅当该属性分数占比 < 80%时）
    7. 第二属性课程（仅当第一属性分数占比 >= 85%时，且第二属性占比 < 80%）
    8. 交谈/活动：优先交谈消耗points商店购物（需points >= 100），不满足则活动获得points
    9. 外出：恢复体力
    10. 指导
    11. SP课程（非第一/第二属性）
    保底：以上均未命中时，从剩余事件中任选一个
    """

    SUGGESTION_CONFIG = {
        "Vo": {"img": "produce/NIA/Vo.png", "keyword": ["ボーカル", "唱歌"]},
        "Da": {"img": "produce/NIA/Da.png", "keyword": ["ダンス", "舞蹈"]},
        "Vi": {"img": "produce/NIA/Vi.png", "keyword": ["ビジュアル", "视觉"]},
        "体力": {"img": "produce/rest.png", "keyword": ["体力"]},
        "指导": {"img": "produce/NIA/guide.png", "keyword": ["特别指導", "特别指导"]},
        "交谈": {"img": "produce/NIA/chat.png", "keyword": ["相談", "咨询"]},
    }

    EVENT_CONFIG = {
        "Vo": "produce/NIA/Vo.png",
        "Da": "produce/NIA/Da.png",
        "Vi": "produce/NIA/Vi.png",
        "交谈": "produce/NIA/chat.png",
        "活动": "produce/NIA/activity.png",
        "指导": "produce/NIA/guide.png",
        "外出": "produce/NIA/go_out.png",
        "工作": "produce/NIA/work.png",
    }

    RUN_TASK_MAP = {
        "交谈": "ProduceShoppingEntry",
        "指导": "ProduceGuideEntry",
        "工作": "ProduceWorkEntry",
    }

    def _choose_extra_before_attrs(self, events: list) -> Optional[dict]:
        """营业：获得score"""
        event = self._find_event_by_name(events, "工作")
        if event:
            return self._make_event("工作", event)
        return None

    def _choose_extra_after_outing(self, events: list) -> Optional[dict]:
        """指导（点击后需执行任务）"""
        event = self._find_event_by_name(events, "指导")
        if event:
            return self._make_event("指导", event)
        return None


@AgentServer.custom_action("ProduceSkipShowAuto")
class ProduceSkipShowAuto(CustomAction):
    """按固定坐标尝试右上角两次、左上角一次，并限制点击在当前画面内。"""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        for target_x, target_y in ((1192, 80), (1192, 80), (20, 20)):
            if context.tasker.stopping:
                return False
            image = context.tasker.controller.post_screencap().wait().get()
            if context.tasker.stopping:
                return False
            if image is None or image.size == 0:
                return False
            height, width = image.shape[:2]
            if height >= width:
                # 演出已结束或尚在切屏，交还流水线判断，避免点击结算页面。
                return True

            x = max(0, min(width - 1, target_x))
            y = max(0, min(height - 1, target_y))
            if not context.tasker.controller.post_click(x, y).wait().succeeded:
                return False
            time.sleep(0.3)

        return True


@AgentServer.custom_action("ProduceCardsAuto")
class ProduceCardsAuto(CustomAction):
    """
    自动识别根据系统提示出牌
    15秒未检测到提示牌，则打出最高分的牌
    识别不到体力退出函数
    处理是否打出该牌的弹窗
    """

    # 阈值常量
    CLICK_DELAY = 0.3
    TIME_OUT = 15.0

    # 卡牌Y轴位置边界（超出范围视为识别异常，不点击）
    CARD_Y_MIN = 840
    CARD_Y_MAX = 1000

    def __init__(self):
        super().__init__()
        self.start_time = time.time()

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        raw_live_params = argv.custom_action_param
        try:
            if raw_live_params is None:
                live_params = {}
            elif type(raw_live_params) is dict:
                live_params = raw_live_params
            elif type(raw_live_params) is str:
                live_params = json.loads(raw_live_params or "{}")
                if live_params is None:
                    live_params = {}
            else:
                raise TypeError("custom_action_param must be an object or JSON string")
        except (json.JSONDecodeError, TypeError):
            logger.error(
                json.dumps(
                    {
                        "event": "live_decision_custom_stop",
                        "reason": "invalid_custom_action_params",
                        "fallback": "disabled",
                        "executed": False,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return False
        if not isinstance(live_params, dict):
            logger.error(
                json.dumps(
                    {
                        "event": "live_decision_custom_stop",
                        "reason": "custom_action_params_not_object",
                        "fallback": "disabled",
                        "executed": False,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return False
        live_mode = live_params.get("live_decision_mode")
        if live_params and live_mode not in (
            "observe",
            "selection_observe",
            "shadow_transaction",
            "debug_execute",
        ):
            logger.error(
                json.dumps(
                    {
                        "event": "live_decision_custom_stop",
                        "reason": "unsupported_live_decision_mode",
                        "fallback": "disabled",
                        "executed": False,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return False
        if live_mode in {"observe", "selection_observe", "shadow_transaction"}:
            from .live_decision import ProduceLiveDecisionObserve

            return ProduceLiveDecisionObserve().run(context, argv)
        # 调试执行只授权出牌，不消耗饮料。
        if live_mode == "debug_execute":
            logger.info(
                json.dumps(
                    {
                        "event": "live_decision_debug_preserve_drinks",
                        "mode": "debug_execute",
                        "executed": False,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            from .live_decision import ProduceLiveDecisionObserve

            executed = ProduceLiveDecisionObserve().run(context, argv)
            if not executed:
                logger.error(
                    json.dumps(
                        {
                            "event": "live_decision_custom_stop",
                            "mode": "debug_execute",
                            "fallback": "disabled",
                            "reason": "custom_decision_not_executed",
                            "executed": False,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                )
                return False
            logger.info(
                json.dumps(
                    {
                        "event": "single_play_committed_stop",
                        "mode": "debug_execute",
                        "fallback": "disabled",
                        "reason": "business_delta_confirmed",
                        "executed": True,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return False
        else:
            task, settings = _cultivation_option(context, argv)
            try:
                algorithm = cultivation_algorithm(settings.get('algorithm'))
            except ValueError as error:
                _report_cultivation_stop(context, '培育考试', error)
                return False
            if algorithm != 'recommended':
                return self._run_cultivation_policy(context, task, algorithm)

        if getattr(argv, 'node_name', None) == 'IdolRoadAuto':
            return self._run_recommended_tower(context, argv.node_name)
        return self._run_recommended_exam(context, use_opening_drinks=True)

    def _run_recommended_cultivation(self, context):
        from agent.route.hiro_exam import standalone_cultivation_exam
        from agent.production.vision import classify as vision_classify
        from agent.live_decision.exam_hud import read_exam_ranking, exam_failed_header, lesson_turns_shown
        from agent.live_decision.exam_loop import ExamSettlement
        from agent.live_decision.hiro_runtime import hiro_route_file
        from agent.live_decision.hiro_maa_exam import run_maa_screen_exam
        from agent.live_decision.cultivation_maa_exam import _lesson_attribute, read_lesson_result

        try:
            hiro_route_file('assets/pack/ui/templates.json')
        except (ImportError, FileNotFoundError) as error:
            _report_cultivation_stop(context, '游戏推荐出牌', error, message='游戏推荐出牌已停止：无法加载 Hiro 考试识别资源。')
            return False
        try:
            battle, _ = _open_idol_road_maa(context, _report_cultivation, guard_tower_controls=False)
            lesson = None

            def read_result(image):
                nonlocal lesson
                if lesson_turns_shown(image, battle.remaining_turns):
                    lesson = _lesson_attribute(image) or lesson
                if battle.recognition('ProduceRecognitionHealthFlag', image):
                    return None
                if lesson:
                    result = read_lesson_result(battle.ocr(image), lesson)
                    if result is not None:
                        return ExamSettlement(None, result['score'], None)
                result = read_exam_ranking(image, battle.ocr)
                if result is not None:
                    return ExamSettlement(result['rank'], result['score'], None, failed=result.get('failed', False))
                if exam_failed_header(image, battle.ocr):
                    return ExamSettlement(None, None, None, failed=True)
                if lesson is None:
                    # A task can join at the result. The displayed gain is
                    # enough without the attribute from an earlier turn.
                    result = read_lesson_result(battle.ocr(image), None)
                    if result is not None:
                        return ExamSettlement(None, result['score'], None)
                return None

            classifier = vision_classify.classify
            with standalone_cultivation_exam(battle, _report_cultivation, screen=True) as (session, capture):
                result = run_maa_screen_exam(battle, read_result, label='cultivation-recommended', session=session,
                                            capture=capture, classify=classifier, policy='recommended', opening_drinks=True)
            _report_cultivation(dict(event='produce_exam_result', rank=result.rank, score=result.score,
                                     failed=result.failed))
            return True
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            _report_cultivation_stop(context, '游戏推荐出牌', error)
            return False

    def _run_recommended_tower(self, context, node):
        return IdolRoadPolicyBattle.run_challenge(context, node, {'resume': True})

    def _run_cultivation_policy(self, context, task, algorithm):
        from agent.route.hiro_exam import standalone_cultivation_exam
        from agent.live_decision.cultivation_maa_exam import CultivationMaaExam

        from .live_decision import _ocr_live_score, _locate_live_self_rank

        def read_score(ctx, image):
            result = _ocr_live_score(ctx, image, _locate_live_self_rank(ctx, image))
            return result.get('value') if result.get('accepted') else None

        try:
            entry = _cultivation_entries.get(task)
            if entry is None:
                raise ValueError('cultivation_exam_launch_not_observed')

            def factory(ctx, verify, *, log, client_size):
                return CultivationMaaExam(ctx, verify, log=log, entry=entry, algorithm=algorithm,
                                         client_size=client_size, score_reader=read_score)

            logger.info('培育考试开始。')
            battle, _ = _open_idol_road_maa(context, _report_cultivation, factory=factory)
            with standalone_cultivation_exam(battle, _report_cultivation) as (session, capture):
                battle.capture, battle.session = capture, session
                result = battle.run_cultivation(hiro_session=session)
            if result is None:
                _report_cultivation_stop(context, '培育考试', 'Maa exam returned without a settlement')
                return False
            _report_cultivation(dict(event='cultivation_exam_result', produce=entry.produce, idol=entry.idol,
                                     rank=result.rank, score=result.score, failed=getattr(result, 'failed', False),
                                     algorithm=algorithm))
            return True
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            _report_cultivation_stop(context, '培育考试', error)
            return False

    def _run_recommended_exam(self, context, *, result_reader=None, authorize=None, capture=None,
                              use_opening_drinks=False):
        if result_reader is None and authorize is None and capture is None:
            info = getattr(getattr(context.tasker, 'controller', None), 'info', None)
            if isinstance(info, dict) and info.get('type') == 'win32':
                return self._run_recommended_cultivation(context)

        from live_decision.exam_hud import read_lesson_goal, read_exam_ranking, lesson_turns_shown
        from live_decision.exam_hand import anchor_exam_hand
        from live_decision.exam_loop import (
            LESSON_END_DELAY,
            EXAM_STALL_TIMEOUT,
            EXAM_CHANGE_TIMEOUT,
            ExamCycle,
            ExamOutcome,
            ExamRecovery,
            run_exam_session,
        )
        from live_decision.inventory import _inventory_ocr
        from live_decision.hif_card_retry import same_retry_scene, read_exam_select_markers
        from live_decision.hif_entry_round import read_entry_turn
        from live_decision.upstream_hif_card_ui import BattleRecognitionMixin
        from live_decision.high_score.policy_factory import build_battle_policy

        self.start_time = time.time()
        choose = build_battle_policy('recommended', backend='maa', card_info=self._get_card_info)
        if authorize is None:
            logger.info('游戏推荐出牌开始。')
        recovery = ExamRecovery()
        detector = BattleRecognitionMixin()
        opening = lesson = latest = None
        pending = None
        force_skip = False
        opening_drinks = None if use_opening_drinks else 0
        last_drink_count = None
        move_confirmed = False
        last_progress = time.monotonic()
        exit_seen = None

        def ocr(image, **kwargs):
            return _inventory_ocr(context, image, 'ProduceRecognitionScore', **kwargs)

        def hit(node, image):
            return getattr(context.run_recognition(node, image), 'hit', False)

        def click_stage(point):
            if authorize is not None:
                authorize()
            job = context.tasker.controller.post_click(*point).wait()
            _record_recommended_input('advance-animation', job)

        if capture is None:
            def capture():
                return context.tasker.controller.post_screencap().wait().get()

        def handle_move(image):
            nonlocal move_confirmed
            stage = self._handle_move_cards(context, image, authorize=authorize, confirmed=move_confirmed)
            move_confirmed = stage == 'confirmed'
            return bool(stage)

        def snapshot(image, rows, current_lesson):
            if getattr(image, 'shape', ()) != (1280, 720, 3):
                return None
            turn = read_entry_turn(context, image)
            if turn is None:
                return None
            marks = tuple(sorted((row.box[0] // 10, row.box[1] // 10, row.label)
                                 for row in rows
                                 if self.CARD_Y_MIN <= row.box[1] <= self.CARD_Y_MAX))
            return dict(turns_remaining=turn, marks=marks, stamina=None, shield=None, lesson=current_lesson)

        def execute(_index):
            nonlocal opening, lesson, latest, pending, force_skip, opening_drinks, last_progress, exit_seen
            nonlocal last_drink_count, move_confirmed
            if context.tasker.stopping:
                return "finished"
            image = capture()
            playing = self._is_playing_card(context, image)
            if not playing and lesson is not None:
                playing = lesson_turns_shown(image, lambda frame: read_entry_turn(context, frame))
            stalled = time.monotonic() - last_progress >= EXAM_STALL_TIMEOUT
            if not playing:
                result = result_reader(image) if result_reader is not None else read_exam_ranking(image, ocr)
                if result is not None:
                    _report_cultivation(dict(event='produce_exam_result', opening=opening,
                        last_live=latest, **result), show_result=result_reader is None)
                    return 'result', result
                if not stalled and handle_move(image):
                    return None
                if result_reader is not None:
                    if stalled:
                        return "stalled"
                    recovery.advance_animation(context, image,
                        is_animating=lambda: hit('ProduceRecognitionHealthFlag', image), click=click_stage)
                    return None
                if opening is not None or (opening_drinks is None and getattr(image, 'shape', ()) == (1280, 720, 3)):
                    # Like Hiro's lesson detector, a disappearing HUD can be
                    # a transition. Leave the result page for the outer task.
                    exit_seen = time.monotonic() if exit_seen is None else exit_seen
                    if time.monotonic() - exit_seen < (LESSON_END_DELAY if lesson is not None else EXAM_CHANGE_TIMEOUT):
                        return None
                if lesson is not None:
                    self.exam_result = dict(opening=opening, last_live=latest, lesson=lesson)
                    _report_cultivation(dict(event='produce_lesson_hud', opening=opening,
                        last_live=latest, **lesson))
                return "finished"

            exit_seen = None
            current_lesson = read_lesson_goal(image, ocr)
            if current_lesson is not None:
                lesson = current_lesson
            hand = context.run_recognition("ProduceRecognitionCards", image)
            rows = hand.all_results if hand and hand.hit else ()
            anchored = anchor_exam_hand(image, rows, detector)
            if anchored is not None:
                rows = anchored
            current = snapshot(image, rows, current_lesson)
            if current is not None:
                opening = opening or current
                if latest != current:
                    last_progress = time.monotonic()
                latest = current
            if time.monotonic() - last_progress >= EXAM_STALL_TIMEOUT:
                return "stalled"

            if getattr(image, 'shape', ()) == (1280, 720, 3):
                skip_ready = hit('ProduceRecognitionSkipRound', image)
                if not skip_ready:
                    if handle_move(image):
                        return None
                    if hit('ProduceButton', image):
                        if authorize is not None:
                            authorize()
                        _record_recommended_input('close-dialog', context.run_task('ProduceButton'))
                        return None
                    recovery.advance_animation(context, image,
                        is_animating=lambda: hit('ProduceRecognitionHealthFlag', image), click=click_stage)
                    return None
                move_confirmed = False
                if opening_drinks != 0:
                    bottles = context.run_recognition('ProduceCheckDrinkButton', image)
                    visible = tuple(getattr(bottles, 'filtered_results', ()) or ())
                    if opening_drinks is None:
                        opening_drinks = len(visible)
                        log_diagnostic(f'识别到{opening_drinks}瓶饮料')
                    if visible and opening_drinks and (last_drink_count is None or len(visible) < last_drink_count):
                        if authorize is not None:
                            authorize()
                        target = list(min(visible, key=lambda row: row.box[0]).box)
                        job = context.run_task('ProduceUseDrink',
                            pipeline_override={'ProduceUseDrink': {'action': 'Click', 'target': target}})
                        _record_recommended_input('drink', job)
                        opening_drinks = opening_drinks - 1 if _recommended_input_succeeded(job) else 0
                        last_drink_count = len(visible)
                        return None
                    opening_drinks = 0
                if pending is not None:
                    before, until = pending
                    if current is None or read_exam_select_markers(context, image)[1]:
                        return None
                    unchanged = same_retry_scene(before, current) and before['lesson'] == current['lesson']
                    if unchanged and time.monotonic() < until:
                        return None
                    force_skip = recovery.record(no_effect=unchanged)
                    pending = None

            if rows:
                skip, box = choose(rows, wait_elapsed=time.time() - self.start_time > self.TIME_OUT)
            else:
                no_cards = context.run_recognition("ProduceRecognitionNoCards", image)
                skip, box = bool(no_cards and no_cards.hit), None

            if skip or force_skip:
                skip_button = context.run_recognition("ProduceRecognitionSkipRound", image)
                if skip_button and skip_button.hit:
                    if authorize is not None:
                        authorize()
                    job = context.run_task("ProduceRecognitionSkipRound")
                    _record_recommended_input('skip', job)
                    if _recommended_input_succeeded(job) is not False:
                        if force_skip:
                            log_diagnostic("连续三次动作无效，跳过当前回合")
                        force_skip = False
                        pending = (current, time.monotonic() + EXAM_CHANGE_TIMEOUT) if current is not None else None
                        return "skip"
            elif box is not None and self.CARD_Y_MIN <= box[1] <= self.CARD_Y_MAX:
                self._recommended_selection_attempted = False
                if authorize is not None:
                    authorize()
                confirmed = (self._play_a_card(context, box, authorize=authorize) if authorize is not None
                             else self._play_a_card(context, box))
                if current is not None and (confirmed or self._recommended_selection_attempted):
                    pending = (current, time.monotonic() + EXAM_CHANGE_TIMEOUT)
                if confirmed:
                    return "play"
            return None

        def observe(action):
            if action in ("finished", "stalled") or isinstance(action, tuple):
                return ExamCycle(ExamOutcome.RESULT, action)
            if action == "skip":
                self.start_time = time.time()
            return ExamCycle(ExamOutcome.PROGRESS if action else ExamOutcome.REOBSERVE, action)

        def recover(_):
            time.sleep(self.CLICK_DELAY)
            return True

        def commit(action):
            if action == "stalled":
                _report_cultivation(dict(event='produce_recommended_stalled', opening=opening, last_live=latest))
                if authorize is None:
                    _report_cultivation_stop(context, '游戏推荐出牌', 'exam_no_progress')
                return False
            if action == "finished":
                if authorize is None and not context.tasker.stopping:
                    logger.info('游戏推荐出牌结束。')
                return result_reader is None
            if isinstance(action, tuple):
                self.exam_result = dict(opening=opening, last_live=latest, display=action[1])
                return action[1] if result_reader is not None else True
            time.sleep(self.CLICK_DELAY)
            return None

        return run_exam_session(execute=execute, observe=observe, commit=commit, recover=recover)

    @classmethod
    def _get_card_info(cls, results: list):
        """
        从手牌区域内的识别结果中获取卡牌信息，忽略场景中的误检

        Args:
            results (list): 识别结果列表

        Returns:
            suggestions (int): 建议牌数量
            useless (int): 无用牌数量
            cards (int): 可用牌数量
            suggestions_box (list): 建议牌区域，格式为[x, y, w, h]（x、y为区域左上角的坐标）
            best_box (list): 可用牌区域，格式为[x, y, w, h]（x、y为区域左上角的坐标）
        """
        label_counts = Counter()
        suggestions_box = [0, 0, 1, 1]
        best_box = [0, 0, 1, 1]
        best_score = -1
        suggestions_score = 0
        for result in results:
            # 先过滤再计数/选牌。越界推荐牌不能阻止有效普通牌的超时兜底，
            # 越界高分普通牌也不能覆盖手牌区域内的候选。
            if not cls.CARD_Y_MIN <= result.box[1] <= cls.CARD_Y_MAX:
                continue
            label_counts[result.label] += 1
            if result.label == "suggestions" and result.score > suggestions_score:
                suggestions_score = result.score
                suggestions_box = result.box
            if result.label == "cards":
                # 选出识别分数最高分的卡牌，避免错误
                if result.score > best_score:
                    best_score = result.score
                    best_box = result.box
        suggestions = label_counts["suggestions"]
        useless = label_counts["useless"]
        cards = label_counts["cards"]
        return suggestions, useless, cards, suggestions_box, best_box

    def _play_a_card(self, context: Context, box: list, *, authorize=None) -> bool:
        """Play the current recommendation using the shared SELECT sequence."""
        from live_decision.exam_hand import anchor_exam_hand, playable_exam_boxes
        from live_decision.exam_loop import ExamNoProgress, select_exam_card
        from live_decision.hif_card_retry import same_retry_scene, read_exam_select_markers
        from live_decision.hif_entry_round import read_entry_turn
        from live_decision.upstream_hif_card_ui import BattleRecognitionMixin

        controller = context.tasker.controller
        detector = BattleRecognitionMixin()

        def stopped():
            return context.tasker.stopping

        def capture():
            return controller.post_screencap().wait().get()

        def hand(image):
            result = context.run_recognition("ProduceRecognitionCards", image)
            rows = result.all_results if result else ()
            anchored = anchor_exam_hand(image, rows, detector)
            return detector._hif_card_boxes(rows) if anchored is None else playable_exam_boxes(anchored)

        def target(rows):
            matches = [card for card, _ in rows if detector._hif_duplicate_box(box, card)]
            return matches[0] if len(matches) == 1 else None

        def selected(image):
            current = target(hand(image))
            if current is not None and detector._hif_has_select(context, image, current):
                return tuple(current), True
            markers, present = read_exam_select_markers(context, image)
            if current is not None:
                center = current[0] + current[2] // 2
                if any(abs(x + width // 2 - center) <= 70 for x, _, width, _ in markers):
                    return tuple(current), True
            return None, present

        def signature(image, rows):
            turns = read_entry_turn(context, image)
            return dict(turns_remaining=turns, marks=detector._hif_geometry(rows), stamina=None, shield=None) if turns else None

        image = capture()
        rows = hand(image)
        current = target(rows)
        if current is None or stopped():
            return False

        def retry_target(retry):
            later = hand(retry)
            candidate = target(later)
            if (candidate is not None and not any(detector._hif_has_select(context, retry, card) for card, _ in later)
                    and same_retry_scene(signature(image, rows), signature(retry, later))):
                return tuple(candidate)
            return None

        confirmed = False

        def tap(card, *, purpose):
            nonlocal confirmed
            x, y, width, height = card
            if authorize is not None:
                authorize()
            if stopped():
                raise ExamNoProgress(purpose)
            job = controller.post_click(x + width // 2, y + height // 2).wait()
            _record_recommended_input(purpose, job)
            if not job.succeeded:
                raise ExamNoProgress(purpose)
            self._recommended_selection_attempted = True
            confirmed = purpose == 'confirm-card'

        initial = tuple(current) if detector._hif_has_select(context, image, current) else None
        try:
            select_exam_card(tuple(current), tap=tap, capture=capture, stopping=stopped, read_select=selected,
                             retry_target=retry_target, reconcile=lambda: None, initial_selection=initial)
        except ExamNoProgress:
            return False
        if not confirmed:
            return False
        log_diagnostic("出牌 耗时:{:.2f}秒".format(time.time() - self.start_time))
        self.start_time = time.time()
        return True

    @staticmethod
    def _handle_move_cards(context: Context, image, *, authorize=None, confirmed=False):
        """Handle a current move dialog using Hiro's visible A/M/T targets."""
        if getattr(image, 'shape', ()) != (1280, 720, 3):
            return None

        def click(point, action):
            if context.tasker.stopping:
                return
            if authorize is not None:
                authorize()
            _record_recommended_input(action, context.tasker.controller.post_click(*point).wait())

        confirm = context.run_recognition('ProduceMoveCards', image)
        if confirm and confirm.hit:
            if not confirmed:
                x, y, width, height = confirm.best_result.box
                click((x + width // 2, y + height // 2), 'confirm-card-move')
            return 'confirmed'
        title = context.run_recognition('ProduceRecognitionChooseMoveCards', image)
        if not (title and title.hit):
            return None

        from agent.live_decision.hif_choice_panel import CHOICE_BOXES

        centers = tuple(x + width // 2 for x, _, width, _ in CHOICE_BOXES[:4])
        from agent.production.vision import ui_templates as templates

        cards = [match.center for kind in ('A', 'M', 'T')
                 for match in templates.tpl(f'InProduce.{kind}').find_all(image, region=(40, 375, 640, 735))
                 if any(abs(match.center.x - center) <= 12 for center in centers)]
        if cards:
            point = cards[-1]
            click((point.x, point.y), 'move-card')
        return 'selecting'

    @staticmethod
    def _is_playing_card(context: Context, image=None) -> bool:
        """
        判断是否处于出牌场景

        Args:
            context: maa的Context类
            image: 截图

        Returns:
            bool: 如果处于出牌场景，返回True；否则返回False。
        """
        if image is None:
            image = context.tasker.controller.post_screencap().wait().get()

        reco_detail = context.run_recognition("ProduceRecognitionHealthFlag", image)
        if reco_detail and reco_detail.hit:
            return True
        # reco_detail = context.run_recognition('ProduceRecognitionChooseMoveCards', image)
        # if reco_detail and reco_detail.hit:
        #     return True
        return False


def _report_idol_road(row):
    log_diagnostic(json.dumps(row, ensure_ascii=False))
    event = row.get('event')
    if event == 'idol_road_policy_fallback':
        logger.warning('当前楼层缺少搜索策略所需资料，已改用 UINet 2.1。')
    elif event == 'idol_road_screen_resume':
        logger.info('偶像之路从当前画面续跑，使用 Hiro 本地规则。')
    elif event in ('hiro_tower_result', 'idol_road_battle_finished', 'idol_road_result_seen'):
        result = row.get('result') if event == 'idol_road_result_seen' else row
        if result is None:
            return
        floor = row.get('layer')
        layer = f'第 {floor} 层' if type(floor) is int and floor > 0 else ''
        rank, score = result.get('rank'), result.get('score')
        details = []
        if type(rank) is int and rank > 0:
            details.append(f'第 {rank} 名')
        if type(score) is int and score >= 0:
            details.append(f'{score:,} 分')
        if result.get('failed'):
            details.append('不合格')
        message = f'偶像之路{layer}结算'
        message += '：' + '，'.join(details) + '。' if details else '已读取。'
        if row.get('verdict') == 'retry':
            message += '将使用同一编成重试。'
        elif row.get('verdict') == 'stop':
            message += '已达到重试上限。'
        logger.info(message)


_IDOL_ROAD_STOP_REASONS = {
    'idol_road_unsupported_policy': '无法识别所选的爬塔策略，请重新选择。',
    'idol_road_retry_formation_changed': '再挑战编成与原偶像或楼层不符，已停止。',
    'idol_road_engine_unavailable': '请核对 gakumas-engine 0.6.0 和配套塔主表是否可用。',
    'idol_road_engine_stage_unbound': '无法核对当前偶像、楼层和场地的对应关系。',
    'idol_road_engine_formation_unverified': '无法确认当前编成，请返回编成页重新识别。',
    'idol_road_engine_customization_ambiguous': '有相同牌面和等级的卡使用了不同定制，暂时无法区分。',
    'idol_road_engine_resume_unverified': '无法确认本局进度，未继续操作，请核对当前画面。',
    'idol_road_engine_active_strategy_mismatch': '本局使用 gakumas-engine，请用相同策略继续。',
    'idol_road_no_progress:formation-page-1': '未能切换到编成第 1 页。',
    'idol_road_no_progress:formation-page-2': '未能切换到编成第 2 页。',
    'idol_road_no_progress:formation-deck-rows': '编成第 2 页的卡行未稳定，请核对画面。',
    'idol_road_formation_deck_rows_unread': '无法确认编成第 2 页的卡行位置。',
    'idol_road_native_gimmick_variant_unread': '无法确认当前楼层的场地效果。',
    'idol_road_formation_fixed_items_unread': '无法确认编成中的固定 P 道具。',
    'idol_road_formation_fixed_items_mismatch': '编成的固定 P 道具与场地规则不一致。',
    'idol_road_formation_has_unread_or_unsupported_card': '无法确认编成中的部分卡牌。',
    'idol_road_formation_turns_or_resources_unread': '无法确认编成中的回合数或资源。',
    'idol_road_retry_saved_formation_missing': '找不到本次挑战的编成。',
    'idol_road_retry_saved_formation_version': '已保存的编成无法用于重试，请返回编成页重新开始。',
    'idol_road_retry_dialog_shows_cost': '重试界面显示需要消耗资源。',
    'idol_road_retry_limit_reached': '本轮自动重试已达设定上限。',
    'idol_road_displayed_result_unread': '无法读取游戏结算。',
    'idol_road_maa_capture_failed': '无法读取游戏画面，请确认游戏窗口可用。',
    'idol_road_entry_did_not_reach_target': '未找到所选偶像的挑战页面。',
    'idol_road_data_link_required': '游戏要求本人完成数据关联，请在游戏内处理。',
    'idol_road_date_recovery_exhausted': '游戏多次中断并要求返回标题页。',
    '偶像之路总览未找到可挑战的未满三星楼层': '未找到可挑战的未满三星楼层。',
}


def _report_idol_road_stop(context, phase, error):
    detail = str(error)
    log_diagnostic(json.dumps(dict(event='idol_road_stopped', phase=phase, reason=detail), ensure_ascii=False))
    if getattr(getattr(context, 'tasker', None), 'stopping', False):
        return  # Maa already reports the requested stop.
    reason = (_capture_stop_reason(detail) if detail.startswith(MAA_CAPTURE_ERROR_PREFIX)
              else _IDOL_ROAD_STOP_REASONS.get(detail, '请核对当前游戏画面。'))
    logger.error(f'偶像之路{phase}已停止：{reason}')


def _open_idol_road_maa(context, log, *, factory=None, require_calibrated_size=False, guard_tower_controls=True):
    from route.bootstrap import _endpoint, _PinnedContext, _product_paths, _maa_client_size

    from agent.live_decision.idol_road_maa import IdolRoadMaaBattle
    from agent.live_decision.hif_capture_adapter import adapt_hif_context

    maa = _product_paths()[2]
    # Tower navigation can resize between captures. Cultivation holds one
    # endpoint and size while Hiro normalizes its frames and maps its taps.
    track_window_size = factory is None and guard_tower_controls and not require_calibrated_size
    # A raw lookup replaces Maa's borrowed RemoteController. The cultivation
    # factory and the tower both share that handle with the Hiro screen loop.
    if not isinstance(context, _PinnedContext):
        context = _PinnedContext(context)
    controller = context.tasker.controller
    controller_info = controller.info
    endpoint = _endpoint(context, expected_maa=maa, controller_info=controller_info,
                         require_calibrated_size=require_calibrated_size)
    if controller.set_screenshot_target_long_side(1280) is not True:
        raise ValueError('idol_road_maa_screenshot_profile_unavailable')

    def identity(verified):
        return {**verified, 'game': {key: value for key, value in verified['game'].items()
                                    if not key.endswith('client_size')}}

    def verify_input(bound_controller):
        current_info = bound_controller.info
        if track_window_size and current_info != controller_info:
            return False
        current = _endpoint(context, expected_maa=maa, controller_info=current_info,
                            require_calibrated_size=require_calibrated_size)
        return identity(current) == identity(endpoint) if track_window_size else current == endpoint

    if factory is not None:
        return factory(context, verify_input, log=log,
                       client_size=tuple(endpoint['game']['observed_client_size'])), endpoint
    if track_window_size:
        context = adapt_hif_context(context)
        context.gkh_hif_capture_adapter.bind_window_size(lambda: _maa_client_size(controller_info['hwnd']))
    battle = IdolRoadMaaBattle(context, verify_input, log=log)
    battle.guard_tower_controls = guard_tower_controls
    return battle, endpoint


def _tower_step(context, argv, battle, action):
    from agent.production.loop import comm_error as loop_comm_error
    from agent.live_decision.idol_road_maa import TowerDateChanged
    from agent.live_decision.idol_road_navigation import tower_game_day

    day = tower_game_day()
    battle.tower_date_watch = True
    battle.tower_navigation = True
    try:
        action()
    except (TowerDateChanged, loop_comm_error.CommErrorToTitle):
        return _resume_idol_road_after_date(context, argv.node_name, battle, day)
    return True


def _tower_target_stars(context):
    get_node = getattr(context, 'get_node_data', lambda _: None)
    settings = (get_node('IdolRoad') or {}).get('attach') or {}
    return 1 if settings.get('require_three_stars') is False else 3


def _tower_action_params(node):
    from agent.idol_road_search.options import tower_action_params

    return tower_action_params(node)


def _tower_attempt_limit(context):
    get_node = getattr(context, 'get_node_data', lambda _: None)
    budget = (get_node('IdolRoadRetryConfirm') or {}).get('max_hit')
    # Maa returns UINT32_MAX when the ordinary retry node has no max_hit.
    return budget + 1 if type(budget) is int and 0 <= budget < 0xFFFFFFFF else None


def _tower_attempts(context):
    from utils.local_data import DEFAULT_RUNTIME_ROOT

    from agent.live_decision.live_core import tower as tower_runtime
    from agent.live_decision.idol_road_navigation import TowerAttempts

    limit = _tower_attempt_limit(context) or tower_runtime.MAX_TRIES
    return TowerAttempts(DEFAULT_RUNTIME_ROOT / 'idol-road', limit, target_stars=_tower_target_stars(context))


def _advance_tower_floor(context, layer, day):
    from agent.live_decision.idol_road_navigation import tower_game_day

    prior = _tower_action_params(context.get_node_data('IdolRoadFloorOverview'))
    current_day = tower_game_day()
    advanced = set(prior.get('advanced_floors', ())) if prior.get('progress_day', day) == current_day else set()
    if layer is not None:
        advanced.add(layer)
    params = dict(prior, advanced_floors=sorted(advanced), progress_day=current_day)
    params.setdefault('hiro', True)
    return context.override_pipeline({'IdolRoadFloorOverview': {'custom_action_param': params}})


def _report_idol_road_search(message):
    """Keep the workflow's detailed string callback local, including legacy route output."""
    log_diagnostic(message)
    # Only published numeric milestones can contribute to Maa's summary.
    if match := re.fullmatch(r'从 T1 开始搜索，预算 ([0-9]+) 秒', message):
        logger.info(f'偶像之路开始离线搜索，预算 {match[1]} 秒。')
    elif re.fullmatch(r'本次完成 [0-9,]+ 次推演，评估 [0-9,]+ 个尾局节点，本次最佳 [0-9,]+', message):
        logger.info('偶像之路离线搜索完成，已核对最佳路线。')
    elif re.fullmatch(r'已保存并选用编成 [0-9]+，共 [0-9]+ 张技能卡', message):
        logger.info('偶像之路编成已保存。')
    elif re.fullmatch(r'执行已保存的 [0-9,]+ 分路线，共 [0-9]+ 步', message):
        logger.info('偶像之路开始重放已保存的路线。')
    elif match := re.fullmatch(r'第 ([0-9]+) 层完成，预计 [0-9,]+，实机 ([0-9,]+)，分差 [+-][0-9,]+，([0-3]) 星', message):
        logger.info(f'偶像之路第 {match[1]} 层已登记，实分 {match[2]}，{match[3]} 星。')


def _idol_road_search_stop_reason(error):
    detail = str(error)
    if detail.startswith(MAA_CAPTURE_ERROR_PREFIX):
        return _capture_stop_reason(detail)
    if detail in _IDOL_ROAD_STOP_REASONS:
        return _IDOL_ROAD_STOP_REASONS[detail]
    if match := re.fullmatch(r'偶像之路参数 (layer|deck|profile|seconds|threads) 应在 ([0-9]+) 到 ([0-9]+) 之间', detail):
        field = {'layer': '楼层', 'deck': '编成编号', 'profile': '档案编号', 'seconds': '搜索秒数', 'threads': '搜索线程数'}
        return f'{field[match[1]]}应在 {match[2]} 到 {match[3]} 之间。'
    # Keep actionable, fixed messages. Dynamic exceptions can contain both
    # hands, the selected idol, action names, worker output or file paths.
    if detail in {
        '已选编成、目标偶像或楼层不一致', '识别编成需要从挑战前页面开始',
        '当前编成没有今日种子。请打开「重新锁种」后再搜索', '今日没有对应的最高分打法，请先搜索',
        '未找到对应目标的今日最高分打法，请先搜索', '当前有弹窗或其他未完成的挑战，未自动确认',
        '上次正式局的出牌或结算待确认，未开始新挑战', '当前考试缺少匹配任务，请指定已核对的编成编号并停在 T1',
        '没有与选择弹窗对应的出牌记录', '上次挑战尚未确认，未重新进场', '上次采样输入尚未确认，未重新进场',
        '已跨过北京时间 04:00，原任务已停止', '无法读取实机终分', '未确认本层实机星数',
        '失败名次与通关星数冲突，保留原结算记录', '未取得完整搜索结果，已验证的纪录仍保留',
        '请选择有效的偶像之路运行模式', '请选择有效的搜索目标', '请选择有效的主搜方式',
        'gakumas-engine 响应超时', '没有可重放的已验证路线',
    }:
        return detail
    for markers, reason in (
        (('input ownership', 'input endpoint', 'Maa context'), '无法确认当前任务的输入权限，请核对窗口和控制器。'),
        (('gakumas-engine', '缺少偶像之路高分组件'), '高分引擎或配套数据不可用，请检查本地诊断。'),
        (('画面与预期不符', '画面与路线不符'), '当前画面与保存的路线不符，请核对回合和分数。'),
        (('回执', '待观察', '尚未确认', '未重复'), '上一笔操作的结果尚未确认，请核对当前画面。'),
        (('同名', '定制', '手牌', '技能卡', '卡片'), '无法确认卡牌或定制信息，请核对当前编成。'),
        (('选择', '选牌', '面板'), '当前选择页与保存的路线不符，请核对画面。'),
        (('结算', '名次', '星数'), '无法核对本层结算，请检查分数、名次和星数。'),
        (('编成', '楼层', '档案'), '无法核对目标楼层或编成，请检查任务设置和存档。'),
        (('种子', '采样'), '无法确认本层今日的采样记录，请核对当前进度。'),
        (('组件', '主表'), '缺少高分任务的配套数据，请核对安装文件。'),
        (('参数', '搜索目标'), '高分任务参数无效，请核对设置。'),
    ):
        if any(marker in detail for marker in markers):
            return reason
    if isinstance(error, ImportError):
        return '无法加载高分任务组件，请核对安装文件。'
    return '无法继续当前任务，请查看本地诊断中的停止原因。'


@AgentServer.custom_action("IdolRoadSearch")
class IdolRoadSearch(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        import sqlite3

        def connect():
            # An offline search must never bind a controller or change its capture profile.
            battle, endpoint = _open_idol_road_maa(context, _report_idol_road)
            battle.client_size = tuple(endpoint['game']['observed_client_size'])
            battle.algorithm = 'recorded'
            return battle

        try:
            from agent.idol_road_search.options import Options
            from agent.idol_road_search.workflow import MODE_NAMES, run_task

            options = Options.from_maa(context, argv)
            if not context.tasker.stopping:
                logger.info(f'偶像之路高分任务开始，{MODE_NAMES[options.mode]}。')
            run_task(options, connect, lambda: context.tasker.stopping, _report_idol_road_search)
            return True
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, LookupError, sqlite3.Error) as error:
            if not context.tasker.stopping:
                logger.error(f'偶像之路高分任务已停止。{_idol_road_search_stop_reason(error)}')
            log_diagnostic(json.dumps(dict(event='idol_road_search_stopped', reason=str(error)), ensure_ascii=False))
            return False


@AgentServer.custom_action("IdolRoadChooseFloor")
class IdolRoadChooseFloor(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            navigation, _ = _open_idol_road_maa(context, _report_idol_road)
            params = getattr(argv, 'custom_action_param', None)
            params = json.loads(params) if isinstance(params, str) else params
            if (params or {}).get('hiro', True):
                params = params or {}
                from agent.live_decision.live_core import tower as tower_runtime
                from agent.live_decision.idol_road_navigation import tower_game_day

                run = tower_runtime.TowerRun(tower_id='idol-road')
                day = tower_game_day()
                if params.get('progress_day', day) == day:
                    run.gave_up_three.extend(params.get('advanced_floors', ()))
                # Direct entry at the overview retains the user's centered
                # choice. Navigation and cross-floor continuations seek the frontier.
                run.prefer_current = not (params.get('entered_from_navigation') or run.gave_up_three)
                attempts = _tower_attempts(context)
                return _tower_step(context, argv, navigation, lambda: navigation.enter_challengeable_floor(
                    run, attempts=attempts))
            else:
                return _tower_step(context, argv, navigation, lambda: navigation.enter_challengeable_floor(
                    target_stars=_tower_target_stars(context)))
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            _report_idol_road_stop(context, '选层', error)
            return False


@AgentServer.custom_action("IdolRoadTap")
class IdolRoadTap(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            battle, endpoint = _open_idol_road_maa(context, _report_idol_road)

            def challenge_cache():
                from route.bootstrap import _process_instance

                from agent.live_decision.idol_road_navigation import TowerLoadoutCache

                return TowerLoadoutCache(_tower_attempts(context).directory,
                                         _process_instance(endpoint['game']['pid'])['created_at_100ns'])

            def start_screen(formation):
                idol = formation.idol_name if formation is not None else None
                battle.screen_idol_name = idol
                challenge_cache().start_screen_challenge(formation.layer if formation is not None else None, idol)

            def tap():
                if argv.node_name == 'IdolRoadStart':
                    battle.tap_visible_control(argv.node_name, start_screen=start_screen)
                    return
                resume = argv.node_name == 'IdolRoadResumeSaved'
                algorithm = _tower_resume_options(context).get('algorithm') if resume else None
                engine = algorithm == 'gakumas-engine'
                if resume:
                    # The dialog may lead to either a live hand or a settlement.
                    cache = challenge_cache()
                    cache.require_active_strategy(algorithm)
                    if engine:
                        _prepare_engine_resume(context, battle, cache)
                job = battle.tap_visible_control(argv.node_name)
                if engine:
                    from agent.live_decision.hiro_maa_exam import confirmed_tower_job

                    confirmed_tower_job(job)
                if resume and job is not None:
                    # The validated Tower dialog was just resumed. Keep the
                    # white-frame match inside this task's Tower context.
                    context.override_pipeline({'IdolRoadResumeBattle': {
                        'custom_recognition_param': {'in_tower': True}}})

            return _tower_step(context, argv, battle, tap)
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            _report_idol_road_stop(context, '导航', error)
            return False


@AgentServer.custom_action("IdolRoadNavigate")
class IdolRoadNavigate(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            params = argv.custom_action_param
            params = json.loads(params) if isinstance(params, str) else params
            idol = (params or {}).get('idol', '').strip()
            if not idol:
                return False
            navigation, _ = _open_idol_road_maa(context, _report_idol_road)
            from agent.live_decision.exam_hud import battle_dialog_header

            def enter():
                navigation.enter_idol_road(idol, header=battle_dialog_header)
                override = getattr(context, 'override_pipeline', None)
                if override is not None:
                    prior = _tower_action_params(context.get_node_data('IdolRoadFloorOverview'))
                    if override({'IdolRoadFloorOverview': {'custom_action_param': dict(
                            prior, entered_from_navigation=True)}}) is False:
                        raise ValueError('无法保留自动选层设置，未开始挑战。')

            return _tower_step(context, argv, navigation, enter)
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            _report_idol_road_stop(context, '入场', error)
            return False


def _tower_engine_target(context):
    node = getattr(context, 'get_node_data', lambda _: None)('IdolRoadNavigate')
    idol = _tower_action_params(node).get('idol')
    # The explicit "current" choice disables navigation and keeps an empty target.
    if not isinstance(idol, str) or (idol and not idol.strip()) or node.get('enabled', bool(idol)) is not bool(idol):
        raise ValueError('idol_road_engine_target_unverified')
    return idol.strip()


def _tower_algorithm(params):
    from agent.live_decision.high_score.policy_factory import supports_native_policy

    algorithm = params.get('algorithm')
    # A screen resume can lack a formation and therefore skip battle.prepare().
    if algorithm is not None and algorithm != 'strong' and not supports_native_policy(algorithm):
        raise ValueError('idol_road_unsupported_policy')
    return algorithm


def _tower_resume_options(context):
    node = getattr(context, 'get_node_data', lambda _: None)('IdolRoadResumeBattle')
    params = _tower_action_params(node)
    # Old recommended-play pipelines have no strategy options. An active
    # engine receipt still requires the matching strategy at the call site.
    if not params:
        return {}
    if params.get('resume') is not True:
        raise ValueError('idol_road_engine_resume_unverified')
    _tower_algorithm(params)
    return params


def _prepare_engine_resume(context, battle, cache):
    if not cache.active_id():
        raise ValueError('idol_road_engine_resume_unverified')
    battle.target_idol = _tower_engine_target(context)
    battle.prepare('gakumas-engine', cached=cache.load(require_verified=True))


@AgentServer.custom_action("IdolRoadPolicyBattle")
class IdolRoadPolicyBattle(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        return self.run_challenge(context, getattr(argv, 'node_name', 'IdolRoadStart'), argv.custom_action_param)

    @staticmethod
    def run_challenge(context, node, params):
        from agent.production.loop import comm_error as loop_comm_error
        from agent.live_decision.idol_road_maa import TowerDateChanged
        from agent.live_decision.idol_road_navigation import tower_game_day

        day = tower_game_day()
        try:
            params = json.loads(params) if isinstance(params, str) else params
            algorithm = _tower_algorithm(params)
            is_retry = params.get('retry') is True
            resume = params.get('resume') is True
            battle, endpoint = _open_idol_road_maa(context, _report_idol_road)
            battle.tower_date_watch = True
            from route.bootstrap import _process_instance
            from utils.local_data import DEFAULT_RUNTIME_ROOT

            from agent.live_decision.idol_road_navigation import TowerAttempts, TowerLoadoutCache

            directory = DEFAULT_RUNTIME_ROOT / 'idol-road'
            cache = TowerLoadoutCache(directory, _process_instance(endpoint['game']['pid'])['created_at_100ns'])
            if resume or is_retry:
                cache.require_active_strategy(algorithm)
            unbound_retry = is_retry and (not algorithm or not cache.active_id())
            if algorithm == 'gakumas-engine':
                route = 'IdolRoadResumeBattle' if resume else 'IdolRoadRetryConfirm' if is_retry else 'IdolRoadStart'
                if (node != route or (resume and is_retry) or (not resume and params.get('hiro') is not True)
                        or unbound_retry or (resume and not cache.active_id())):
                    raise ValueError('idol_road_engine_resume_unverified')
                battle.target_idol = _tower_engine_target(context)
            client_size = tuple(endpoint['game']['observed_client_size'])
            if params.get('hiro') or resume or unbound_retry:
                from agent.live_decision.live_core import tower as tower_runtime

                battle.hiro_policy_route = True
                attempts = _tower_attempts(context)
                restored = bool(resume and algorithm and battle.restore_tower_position(algorithm, client_size, cache))
                opening = bool(resume and not restored and algorithm and battle.restore_tower_opening(
                    algorithm, client_size, cache))
                screen_mode = (resume and not (restored or opening)) or unbound_retry
                if screen_mode and algorithm == 'gakumas-engine':
                    raise ValueError('idol_road_engine_resume_unverified')
                if screen_mode and algorithm and cache.committed_position() is not None:
                    cache.record_position(None)
                screen_run = tower_runtime.TowerRun(tower_id='idol-road') if screen_mode else None
                active = cache.active_loadout() if screen_mode and algorithm and not unbound_retry else None
                if screen_mode:
                    if active is not None:
                        battle.screen_tower_idol = active.idol.idol_card_id.split('-')[1]
                        battle.screen_idol_name = getattr(active.overview, 'idol_name', None)
                        battle.last_settled_layer = active.overview.layer
                        battle._tower_result_cache = cache
                    else:
                        progress = cache.screen_challenge()
                        battle._screen_attempt_cache = cache
                        battle._screen_retry_limit = attempts.limit
                        battle.screen_idol_name = progress.get('idol')
                        if progress['layer'] is not None:
                            battle.last_settled_layer = progress['layer']
                        if is_retry and progress['count'] >= attempts.limit:
                            raise ValueError('idol_road_retry_limit_reached')
                    if algorithm:
                        _report_idol_road(dict(event='idol_road_screen_resume',
                            reason='current_exam' if resume else 'formation_cache_missing'))
                while True:
                    if restored:
                        restored = False
                        result = battle.run_live_exam(hiro_label=f'tower-{battle.loadout.overview.layer}')
                        verdict = battle.settle_hiro_tower(result, attempts)
                    elif screen_mode:
                        if algorithm:
                            result = battle.run_hiro_screen_tower(retry=is_retry)
                        else:
                            result = battle.run_hiro_screen_tower(retry=is_retry, recommended=True,
                                                                  opening_drinks=is_retry or node == 'IdolRoadAuto')
                        verdict = battle.settle_hiro_tower(result, attempts, screen_run=screen_run)
                    else:
                        result = battle.run(algorithm, client_size=client_size, attempts=attempts, saved=(cache, is_retry),
                                            settle_in_route=True)
                        verdict = battle.settle_hiro_tower(result, attempts)
                    if verdict == 'stop':
                        return False
                    if verdict == 'next':
                        layer = (battle.last_settled_layer if screen_mode else battle.loadout.overview.layer)
                        return _advance_tower_floor(context, layer, day)
                    if screen_mode and active is not None:
                        # A live resume can lack the prior turn's state while
                        # retaining a verified formation. Start the next exam
                        # through its selected policy and fresh opening receipt.
                        screen_mode = False
                    is_retry = True
            limit = _tower_attempt_limit(context)
            attempts = TowerAttempts(directory, limit) if limit is not None else None
            result = battle.run(algorithm, client_size=client_size, attempts=attempts, saved=(cache, is_retry))
            _report_idol_road(dict(event='idol_road_battle_finished', algorithm=battle.algorithm,
                                   rank=result.rank, score=result.score))
            return True
        except (TowerDateChanged, loop_comm_error.CommErrorToTitle):
            try:
                return _resume_idol_road_after_date(context, node, battle, day)
            except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
                _report_idol_road_stop(context, '日切恢复', error)
                return False
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            _report_idol_road_stop(context, '挑战', error)
            return False


def _resume_idol_road_after_date(context, node, battle, interrupted_day):
    from agent.production.runtime import play as runtime_play
    from agent.route.hiro_cultivation import maa_next_nodes
    from agent.live_decision.idol_road_navigation import tower_game_day

    state = (context.get_node_data('IdolRoad') or {}).get('attach') or {}
    count = state.get('date_changes', 0)
    if count >= runtime_play.MAX_DATE_CHANGES:
        raise ValueError('idol_road_date_recovery_exhausted')
    start = _tower_action_params(context.get_node_data('IdolRoadFloorOverview'))
    overview = getattr(getattr(battle, 'loadout', None), 'overview', None)
    target = getattr(overview, 'idol_name', None) or getattr(battle, 'screen_idol_name', None)
    if not target:
        target = _tower_action_params(context.get_node_data('IdolRoadNavigate')).get('idol', '').strip()
    battle.resume_tower_after_date(target)
    resumed = ('IdolRoadResumeDate', 'IdolRoadResumeSaved', 'IdolRoadResumeBattle', 'IdolRoadFloorOverview',
               'IdolRoadFormationPage')
    override = {
        'IdolRoad': {'attach': dict(state, date_changes=count + 1)},
        node: {'next': list(dict.fromkeys((*resumed, *maa_next_nodes(context, node))))},
    }
    if tower_game_day() != start.get('progress_day', interrupted_day):
        override['IdolRoadFloorOverview'] = {'custom_action_param': dict(start, advanced_floors=[])}
    return context.override_pipeline(override)


@AgentServer.custom_action("IdolRoadResumeDate")
class IdolRoadResumeDate(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        from agent.live_decision.idol_road_navigation import tower_game_day

        try:
            battle, _ = _open_idol_road_maa(context, _report_idol_road)
            return _resume_idol_road_after_date(context, argv.node_name, battle, tower_game_day())
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            _report_idol_road_stop(context, '日切恢复', error)
            return False


@AgentServer.custom_action("IdolRoadConfirmRankingUpdate")
class IdolRoadConfirmRankingUpdate(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            battle, _ = _open_idol_road_maa(context, _report_idol_road)
            return _tower_step(context, argv, battle, battle.confirm_ranking_update)
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            _report_idol_road_stop(context, '结算', error)
            return False


@AgentServer.custom_action("IdolRoadResultContinue")
class IdolRoadResultContinue(CustomAction):
    @staticmethod
    def _settle_recorded_result(context, node):
        from route.bootstrap import _process_instance

        from agent.production.loop import comm_error as loop_comm_error
        from agent.live_decision.live_core import tower as tower_runtime
        from agent.live_decision.idol_road_maa import TowerDateChanged
        from agent.live_decision.idol_road_navigation import TowerLoadoutCache, tower_game_day

        if node not in ('IdolRoadAutoNext', 'IdolRoadRetry', 'IdolRoadResumeRanking', 'IdolRoadResumeFailedRanking',
                        'IdolRoadResumeClearRetry', 'IdolRoadResumeClear'):
            return False
        config = _tower_action_params(context.get_node_data('IdolRoadFloorOverview'))
        attempts = _tower_attempts(context)
        battle, endpoint = _open_idol_road_maa(context, _report_idol_road)
        battle.hiro_policy_route = True
        battle.tower_date_watch = True
        resume = _tower_resume_options(context)
        native = bool(resume.get('algorithm'))
        cache = TowerLoadoutCache(attempts.directory, _process_instance(endpoint['game']['pid'])['created_at_100ns'])
        cache.require_active_strategy(resume.get('algorithm'))
        if resume.get('algorithm') == 'gakumas-engine':
            _prepare_engine_resume(context, battle, cache)
            active = battle.loadout
        else:
            active = cache.active_loadout() if native else None
        if active is not None:
            battle.loadout = active
            battle.last_settled_layer = active.overview.layer
            battle.screen_tower_idol = active.idol.idol_card_id.split('-')[1]
            battle.screen_idol_name = getattr(active.overview, 'idol_name', None)
            battle._tower_result_cache = cache
        else:
            progress = cache.screen_challenge()
            battle._screen_attempt_cache = cache
            battle._screen_retry_limit = attempts.limit
            battle.last_settled_layer = progress['layer']
            battle.screen_idol_name = progress.get('idol')
        battle.screen_clear = None
        day = tower_game_day()
        try:
            result = battle.read_hiro_tower_settlement(battle.capture())
            if result is None:
                return False
            run = tower_runtime.TowerRun(tower_id='idol-road')
            verdict = battle.settle_hiro_tower(result, attempts, screen_run=run)
        except (TowerDateChanged, loop_comm_error.CommErrorToTitle):
            return _resume_idol_road_after_date(context, node, battle, day)
        if verdict == 'stop':
            return False
        if (verdict == 'next' and config.get('hiro', True)
                and not _advance_tower_floor(context, battle.last_settled_layer, day)):
            return False
        overrides = {node: {'next': ['IdolRoadResumeDate', 'IdolRoadRetryConfirm']
            if verdict == 'retry' else ['IdolRoadResumeDate', 'IdolRoadFloorOverview',
                                       'IdolRoadFormationPage', 'IdolRoadStartNextFlag']}}
        return context.override_pipeline(overrides)

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            return self._settle_recorded_result(context, argv.node_name)
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
            _report_idol_road_stop(context, '结算', error)
            return False


@AgentServer.custom_action("ProduceChooseWorkAuto")
class ProduceChooseWorkAuto(CustomAction):
    """
    处理选择工作类型的窗口

    选择逻辑：
    - 体力 > 10 时：选择会扣除体力对应的工作（health_position 指定的位置）
      - 单个位置 [2] 或 [3]：选择对应的工作
      - 无位置或多位置 [2,3]：随机选择
    - 体力 <= 10 时：选择不扣除体力对应的工作
      - [2] → 选择第三个（位置3不扣体力）
      - [3] → 选择第二个（位置2不扣体力）
      - 其他情况 → 选择第一个
    """

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        first_roi = [100, 760]
        second_roi = [100, 880]
        third_roi = [100, 1000]
        if context.tasker.stopping:
            return False
        image = context.tasker.controller.post_screencap().wait().get()
        if image is None or context.tasker.stopping:
            return False
        health_data = self._get_health(context, image)
        current = health_data["current"] if health_data else 0

        health_position = self._get_health_position(context, image)

        if current > 10:
            if health_position and len(health_position) == 1:
                box = second_roi if health_position[0] == 2 else third_roi
            else:
                box = random.choice([first_roi, second_roi, third_roi])
        else:
            if health_position == [2]:
                box = third_roi
            elif health_position == [3]:
                box = second_roi
            else:
                box = first_roi
        return task_control.click_running(context.tasker, *box) and not context.tasker.stopping

    @staticmethod
    def _get_health(context: Context, image) -> Optional[dict]:
        """获取当前体力数值"""
        found = read_ocr_node(context, image, "ProduceRecognitionHealth").best
        if not found:
            return None

        try:
            health_parts = found.text.split("/")
            current_health = int("".join(filter(str.isdigit, health_parts[0])))
            max_health = int("".join(filter(str.isdigit, health_parts[1])))
            ratio = current_health / max_health
            log_diagnostic(f"体力: {current_health}/{max_health} ({ratio:.2%})")
            return {"current": current_health, "max": max_health, "ratio": ratio}
        except (ValueError, IndexError, ZeroDivisionError):
            log_diagnostic("体力数据解析失败")
            return None

    @staticmethod
    def _get_health_position(context: Context, image) -> Optional[list]:
        """
        获取扣除体力的图标位置

        Returns:
            None: 未检测到扣体力图标
            [2]: 第二个位置扣体力
            [3]: 第三个位置扣体力
            [2,3]: 第二和第三个位置都扣体力
        """
        reco_detail = context.run_recognition(
            "ProduceRecognitionHealthFlag",
            image,
            pipeline_override={"ProduceRecognitionHealthFlag": {"roi": [370, 830, 320, 290]}},
        )
        if reco_detail.hit:
            position = []
            for result in reco_detail.filtered_results:
                health_box_y = result.box[1]
                if health_box_y > 970:
                    position.append(3)
                else:
                    position.append(2)
            return position
        return None


@AgentServer.custom_action("ProduceChooseOptionsAuto")
class ProduceChooseOptionsAuto(CustomAction):
    """
    处理选择选项的窗口

    根据当前得分自动选择属性选项：
    1. 获取第一、第二、第三属性的当前分数
    2. THIRD_ATTR_PROBABILITY 概率选择第三属性，剩余概率选择第二属性
    3. 在可用选项中执行双击选择
    4. 若目标选项不可用，按优先级 fallback：null > 第二属性 > 第三属性 > 随机
    """

    OPTIONS_CONFIG = {
        "Vo": "produce/choose_Vo.png",
        "Da": "produce/choose_Da.png",
        "Vi": "produce/choose_Vi.png",
        "null": "produce/choose_null.png",
    }
    CLICK_DELAY = 0.5
    THIRD_ATTR_PROBABILITY = 0.6  # 选择第三属性的概率，剩余概率选择第二属性

    def __init__(self):
        super().__init__()
        self.first = "Vi"
        self.second = "Da"

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        """
        执行自动选择选项

        Returns:
            bool: 选择成功返回 True，否则返回 False
        """
        if context.tasker.stopping:
            return False
        preference = (
            context.get_node_data("ProduceChooseNIAEventFlag")
            .get("action", {})
            .get("param", {})
            .get("custom_action_param", {"first": "Vo", "second": "Vi"})
        )
        self.first = preference["first"]
        self.second = preference["second"]
        image = context.tasker.controller.post_screencap().wait().get()
        if image is None or context.tasker.stopping:
            return False
        score = self._get_current_score(context, image) or {"Vo": 0, "Da": 0, "Vi": 0, "max": 1}
        options = self._get_available_options(context, image)

        # 计算选择
        first_score = score.get(self.first, 0)
        second_score = score.get(self.second, 0)
        # 计算第三属性（Vo、Da、Vi 中非 first/second 的那个）
        all_attrs = ["Vo", "Da", "Vi"]
        third = next(attr for attr in all_attrs if attr != self.first and attr != self.second)
        third_score = score.get(third, 0)
        log_diagnostic(f"第一属性 {self.first}={first_score}, 第二属性 {self.second}={second_score}, 第三属性 {third}={third_score}")

        # 判断逻辑：根据 THIRD_ATTR_PROBABILITY 概率选择第三属性，剩余概率选择第二属性
        if random.random() < self.THIRD_ATTR_PROBABILITY:
            choice = third
            log_diagnostic(f"随机数 < {self.THIRD_ATTR_PROBABILITY}，选择第三属性: {choice}")
        else:
            choice = self.second
            log_diagnostic(f"随机数 >= {self.THIRD_ATTR_PROBABILITY}，选择第二属性: {choice}")

        # 找到目标选项
        target_box = None
        for opt in options:
            if choice in opt:
                target_box = opt[choice]
                break

        # 如果目标选项不可用，尝试 fallback（null 优先）
        if target_box is None:
            log_diagnostic(f"选项 {choice} 不可用，尝试 fallback")
            # 按 null > 第二属性 > 第三属性 > 随机的优先级选择
            priority = ["null", self.second, third, None]
            for p in priority:
                if p is None:
                    # 最后从所有可用选项中随机选择
                    if options:
                        random_opt = random.choice(options)
                        choice = next(iter(random_opt.keys()))
                        target_box = random_opt[choice]
                        log_diagnostic(f"Fallback 随机选择: {choice}")
                    break
                for opt in options:
                    if p in opt:
                        target_box = opt[p]
                        choice = p
                        log_diagnostic(f"Fallback 选择 {p}")
                        break
                if target_box:
                    break

        # 执行双击
        if target_box:
            # box 格式为 [x, y, w, h]，计算中心点
            center_x = target_box[0] + target_box[2] // 2
            center_y = target_box[1] + target_box[3] // 2
            if not self._double_click(context, center_x, center_y):
                return False
            log_diagnostic(f"已选择选项: {choice}, 坐标: ({center_x}, {center_y})")
        else:
            logger.warning("没有可用选项，无法选择")
            return True  # 没有选项可选时默认返回True，避免卡死在这里
        return True

    @staticmethod
    def _get_current_score(context: Context, image) -> Optional[dict]:
        """获取当前得分"""
        score = {
            "Vo": 0,
            "Da": 0,
            "Vi": 0,
            "max": 0,
        }
        roi0_list = [[70 + i * 230, 430, 136, 80] for i in range(3)]
        roi1_list = [[150 + i * 150, 325, 136, 80] for i in range(3)]
        first_rows = _ocr_score_pair(context, image, roi0_list[0])
        use_roi_list = roi0_list if first_rows else roi1_list

        for i in range(3):
            rows = first_rows if i == 0 and first_rows else _ocr_score_pair(context, image, use_roi_list[i])
            if len(rows) == 2:
                current_score = int("".join(filter(str.isdigit, rows[0].text)))
                max_score = int("".join(filter(str.isdigit, rows[1].text)))
                log_diagnostic(f"第{i + 1}列得分: {current_score} / {max_score}")
                score[["Vo", "Da", "Vi"][i]] = current_score
                score["max"] = max_score if score["max"] < max_score < 9999 else score["max"]
        try:
            log_diagnostic(f"当前得分: Vo={score['Vo']}, Da={score['Da']}, Vi={score['Vi']}, Max={score['max']}")
            return score
        except ValueError:
            log_diagnostic("积分数据解析失败")
            return None

    def _get_available_options(self, context: Context, image) -> List[Dict[str, Any]]:
        """获取可用选项列表"""
        available_options = []
        available_options_name = ""

        for option_name, option_img in self.OPTIONS_CONFIG.items():
            reco_detail = context.run_recognition(
                "ProduceRecognitionWorkOptions",
                image,
                pipeline_override={"ProduceRecognitionWorkOptions": {"template": option_img, "focus": None}},
            )
            if reco_detail and reco_detail.hit:
                available_options.append({option_name: reco_detail.best_result.box})
                available_options_name += f"{option_name}, "

        log_diagnostic(f"可用选项: {available_options_name.rstrip(', ')}")
        return available_options

    def _double_click(self, context: Context, x: int, y: int) -> bool:
        """满体力提示可能覆盖首击位置，应当点击当前确认按钮。"""
        tasker = context.tasker
        if not task_control.click_running(tasker, x, y) or not task_control.wait_running(tasker, self.CLICK_DELAY):
            return False
        image = tasker.controller.post_screencap().wait().get()
        if tasker.stopping or image is None:
            return False
        confirm = context.run_recognition("ProduceStaminaFullPopup", image)
        if confirm and confirm.hit:
            if tasker.stopping:
                return False
            action = context.run_action("ProduceStaminaFullPopup", box=confirm.box)
            return bool(action and action.success and not tasker.stopping)
        return task_control.click_running(tasker, x, y) and not tasker.stopping


@AgentServer.custom_action("ProduceChooseMirrorAuto")
class ProduceChooseMirrorAuto(CustomAction):
    """
    自动选择试镜挑战难度

    根据当前投票数在对应试镜的阈值列表中选择满足条件的最高难度：
    - 获取当前投票数和试镜各门槛分数及坐标
    - 选取满足 vote >= threshold 的最高门槛
    - 根据降档配置先跳过指定档数，再检测锁定，锁定则继续降档
    - 降档至 threshold=0 或找到未锁定选项为止
    """

    CLICK_DELAY = 0.5

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        image = context.tasker.controller.post_screencap().wait().get()
        vote = self._get_current_vote(context, image) or 1
        mirror = self._get_current_mirror(context, image)
        lowering_difficulty = self._get_lowering_difficulty(context, argv)

        # 门槛分数降序排列
        thresholds = sorted((int(k) for k in mirror.keys()), reverse=True)

        # 找到满足当前投票的最高门槛索引
        start_idx = 0
        for i, threshold in enumerate(thresholds):
            if vote >= threshold:
                start_idx = i
                break

        # 先降指定档数，再检查锁定，锁定则继续降档直至成功或为0档
        target_threshold = 0
        x = y = 0
        start = min(start_idx + lowering_difficulty, len(thresholds) - 1)
        for i in range(start, len(thresholds)):
            target_threshold = thresholds[i]
            target_box = mirror[str(target_threshold)]
            x = target_box[0] + target_box[2] // 2
            y = target_box[1] + target_box[3] // 2

            if target_threshold == 0:
                break
            if not self._check_lock(context, image, target_box):
                break

            log_diagnostic(f"分数 {target_threshold:,} 已锁定，继续降档")

        # 在点击前判断当前是第几镜，若启用 focus 则点击后进入手动接管
        mirror_idx = self._get_focus_mirror_index(context, image)
        task, _ = _cultivation_option(context, argv)
        entry = _cultivation_entries.get(task)
        stage = None
        if entry is not None:
            stage = mirror_idx or self._read_mirror_index(context, image)

        log_diagnostic(f"当前投票: {vote:,}, 目标分数: {target_threshold:,}, 点击坐标: ({x}, {y - 20})")
        if not self._double_click(context, x, y - 20):
            return False
        if stage and target_threshold in thresholds:
            entry.round_key = {1: 'mid1', 2: 'mid2', 3: 'final'}[stage]
            entry.audition_number = sorted(thresholds).index(target_threshold) + 1

        if not mirror_idx:
            return True

        self.focus(context, mirror_idx)
        return True

    @staticmethod
    def focus(context, mirror_idx):
        logger.info(f"第 {mirror_idx} 场试镜等待手动接管。")
        return context.run_action(
            "ProduceMirrorFocus",
            pipeline_override={
                "ProduceMirrorFocus": {
                    "focus": {
                        "Node.ActionNode.Succeeded": {
                            "content": f"[color:LimeGreen]已暂停自动培育进入手动接管状态（第{mirror_idx}镜）[/color]\n"
                            '退出手动接管请点击下方"确定"按钮',
                            "display": ["log", "modal", "notification"],
                        }
                    }
                }
            },
        )

    @staticmethod
    def _get_focus_mirror_index(context: Context, image) -> int:
        """获取当前试镜对应的 focus 镜号。"""
        node_data = context.get_node_data("ProduceMirrorFlag")
        if not node_data:
            return 0
        attach = node_data.get("attach", {})
        log_diagnostic(f"focus 配置: {attach}")
        # 仅当有 focus_x 为 true 时才识别
        has_focus = any(attach.get(f"focus_{i}", False) for i in range(1, 4))
        if not has_focus:
            return 0
        index = ProduceChooseMirrorAuto._read_mirror_index(context, image)
        return index if attach.get(f"focus_{index}", False) else 0

    @staticmethod
    def _read_mirror_index(context: Context, image) -> int:
        for i in range(1, 4):
            reco_detail = context.run_recognition(
                f"ProduceMirrorFlag_{i}",
                image,
                pipeline_override={
                    f"ProduceMirrorFlag_{i}": {
                        "recognition": "TemplateMatch",
                        "roi": [12, 630, 696, 530],
                        "template": f"produce/NIA/mirror_{i}.png",
                        "threshold": 0.9,
                    }
                },
            )
            if reco_detail and reco_detail.hit:
                return i
        return 0

    @staticmethod
    def _check_lock(context: Context, image, target_box) -> bool:
        """检查目标分数附近是否有锁定图标"""
        roi = [
            target_box[0] + 330,
            target_box[1] - 80,
            100,
            100,
        ]
        reco_detail = context.run_recognition(
            "ProduceRecognitionLock",
            image,
            pipeline_override={
                "ProduceRecognitionLock": {
                    "recognition": "TemplateMatch",
                    "roi": roi,
                    "template": "produce/lock.png",
                    "green_mask": True,
                }
            },
        )
        return reco_detail is not None and reco_detail.hit

    @staticmethod
    def _get_lowering_difficulty(context: Context, argv) -> int:
        """检查是否启动降档"""
        params = json.loads(argv.custom_action_param)
        lowering_level = params.get("level") if isinstance(params, dict) else None
        if not lowering_level:
            return 0
        else:
            log_diagnostic(f"检测到启动降档，降低{lowering_level}档")
            return int(lowering_level)

    @staticmethod
    def _get_current_mirror(context: Context, image):
        """获取当前试镜"""
        mirror = {"0": [360, 1050, 1, 1]}
        for result in read_ocr_node(context, image, "ProduceRecognitionMirror").rows:
            box = result.box
            text = "".join(filter(str.isdigit, result.text))
            mirror[text] = [box[0], box[1], box[2], box[3]]
        mirror = dict(sorted(mirror.items(), key=lambda x: int(x[0])))
        log_diagnostic(f"当前试镜门槛分数: {list(mirror.keys())}")
        return mirror

    @staticmethod
    def _get_current_vote(context: Context, image) -> Optional[int]:
        """获取当前投票"""
        found = read_ocr_node(context, image, "ProduceRecognitionVote",
                              accept=lambda rows: rows[0].text.replace(",", "").isdecimal()).best
        if found:
            try:
                vote = int(found.text.replace(",", ""))
                return vote
            except ValueError:
                log_diagnostic("投票数据解析失败")
                return None

    def _double_click(self, context: Context, x: int, y: int) -> bool:
        controller = context.tasker.controller
        for step in ('select', 'confirm'):
            job = None
            success = None
            try:
                job = controller.post_click(x, y)
                success = job.wait().succeeded
            except (OSError, RuntimeError) as error:
                log_diagnostic(f'NIA 试镜选择未收到点击回执：{error}')
            finally:
                _report_cultivation(dict(event='nia_audition_input', step=step,
                                         job_id=getattr(job, 'job_id', None), succeeded=success))
            if success is not True:
                return False
            if step == 'select':
                time.sleep(self.CLICK_DELAY)
        return True


@AgentServer.custom_action("ProduceKeepDrinkAuto")
class ProduceKeepDrinkAuto(CustomAction):
    """
    处理保留饮料的窗口
    原本是在ProduceButton节点直接按保留按钮处理
    但是需要处理只有2瓶饮料时，一次性获得2瓶饮料时不会自动勾选3瓶的特殊情况
    所以转为独立处理
    """

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        tasker = context.tasker
        if tasker.stopping:
            return False
        image = tasker.controller.post_screencap().wait().get()
        if image is None or tasker.stopping:
            return False
        reco_detail = context.run_recognition("ProduceRecognitionUncheckedMark", image)
        if reco_detail and reco_detail.hit:
            for result in reco_detail.filtered_results:
                x, y, width, height = result.box
                if not task_control.click_running(tasker, x + width // 2, y + height // 2):
                    return False
                if not task_control.wait_running(tasker, 0.1):
                    return False
        if tasker.stopping:
            return False
        task = context.run_task("ProduceDrinkNoButton")
        return bool(task and task.status.succeeded and not tasker.stopping)
