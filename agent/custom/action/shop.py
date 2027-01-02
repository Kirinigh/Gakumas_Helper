import re
import time

from maa.context import Context
from maa.custom_action import CustomAction
from maa.agent.agent_server import AgentServer

from agent.utils import logger


@AgentServer.custom_action("ShoppingCoinGachaAuto")
class ShoppingCoinGachaAuto(CustomAction):
    """按同一帧中的扭蛋标题、抽取按钮和按钮下方的持有数判断是否兑换。"""

    # 顶部币种顺序和卡池顺序不一致。先匹配全部标题，再应用用户的勾选。
    POOLS = {
        "Activity": ("活动", ("期限",)),
        "Friend": ("好友", ("フレンドガシャ", "好友扭蛋")),
        "Sense": ("感性", ("センスガシャ", "感性扭蛋")),
        "Logic": ("理性", ("ロジックガシャ", "理性扭蛋")),
        "Anomaly": ("非凡", ("アノマリーガシャ", "非凡扭蛋")),
    }

    @staticmethod
    def _next_banner_visible(titles, buttons, image) -> bool:
        # 高版活动卡片没有「期限」。原始 OCR 仅作翻页证据，不提供可点击的池名或坐标。
        if len(buttons.filtered_results) != 1:
            return False
        x, y, w, h = buttons.filtered_results[0].box
        if not x <= image.shape[1] // 2 < x + w:
            return False
        labels = [row for row in titles.all_results if row.score >= 0.9]
        return any("コインガシャ" in row.text and row.box[1] + row.box[3] < y for row in labels) and any(
            "ピックアップ報酬" in row.text and row.box[1] > y + h + 34 for row in labels
        )

    def _scan_page(self, context: Context, image, *, allow_event_scroll: bool) -> dict[str, tuple[int, int]] | None:
        """返回可定位的卡池。空字典仅允许翻页，None 表示画面不明，停止。"""
        titles = context.run_recognition("ShoppingCoinGachaBuy", image)
        if not titles or (not titles.hit and not allow_event_scroll):
            return None
        buttons = context.run_recognition("ShoppingCoinButton", image)
        if not buttons or not buttons.hit:
            return None
        if not titles.hit:
            if not self._next_banner_visible(titles, buttons, image):
                return None
            logger.info("限定扭蛋下方还有卡池，翻页后重新识别")
            return {}

        matches = {}
        for button in buttons.filtered_results:
            x, y, w, h = button.box
            cx, cy = x + w // 2, y + h // 2
            # 720 宽的标准画面上，标题在按钮中心上方约 115px，活动期限在下一行。
            if not (x <= image.shape[1] // 2 < x + w) or cy + 68 > image.shape[0]:
                continue
            keys = {
                key
                for title in titles.filtered_results
                if 60 <= cy - title.box[1] <= 140
                for key, (_, texts) in self.POOLS.items()
                if any(text in (title.text or "") for text in texts)
            }
            if len(keys) == 1:
                key = keys.pop()
                matches.setdefault(key, set()).add((cx, cy))
        return {key: next(iter(points)) for key, points in matches.items() if len(points) == 1} or None

    @staticmethod
    def _balance(context: Context, image, cx: int, cy: int) -> int | None:
        # 只读本按钮下的灰色持有栏，不包含橙色按钮中的单抽价格「1回10」。
        roi = [cx - 68, cy + 34, 158, 34]
        detail = context.run_recognition(
            "ShoppingCoinGachaCount",
            image,
            pipeline_override={"ShoppingCoinGachaCount": {"roi": roi}},
        )
        if not detail or not detail.hit:
            return None
        # 标签和数字可能合框。保留框间空格，遇到多个数字、奖励进度或价格时拒绝拼接。
        text = " ".join((result.text or "").strip() for result in detail.filtered_results)
        match = re.fullmatch(r"(?:所持|持有|拥有|擁有)\s*(\d+|\d{1,3}(?:,\d{3})+)", text.replace("，", ","))
        return int(match[1].replace(",", "")) if match else None

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        remaining = {
            key
            for key in self.POOLS
            if (context.get_node_data(f"ShoppingCoinGacha{key}Gacha") or {}).get("enabled", False)
        }
        controller = context.tasker.controller
        page = 1
        while remaining and not context.tasker.stopping:
            image = controller.post_screencap().wait().get()
            if image is None:
                logger.warning("未取得扭蛋画面，停止兑换")
                return False
            buttons = self._scan_page(context, image, allow_event_scroll=page == 1 and remaining != {"Activity"})
            if buttons is None:
                break
            for key, (cx, cy) in sorted(buttons.items(), key=lambda item: item[1][1]):
                if key not in remaining:
                    continue
                if context.tasker.stopping:
                    return True
                name = self.POOLS[key][0]
                remaining.remove(key)
                count = self._balance(context, image, cx, cy)
                if count is None:
                    logger.warning(f"{name}扭蛋持有数未确认，跳过购买")
                    continue
                if count < 10:
                    logger.info(f"{name}硬币数量为{count}，不足10，跳过购买")
                    continue

                if context.tasker.stopping:
                    return True
                logger.info(f"{name}硬币数量为{count}，开始购买{name}扭蛋")
                if not controller.post_click(cx, cy).wait().succeeded:
                    logger.warning(f"{name}扭蛋点击失败，停止兑换")
                    return False
                if context.tasker.stopping:
                    return False
                result = context.run_task("ShoppingCoinGachaDecide")
                if not result or not result.status.succeeded:
                    logger.warning(f"{name}扭蛋确认流程失败，停止兑换")
                    return False
                logger.info(f"{name}扭蛋确认流程完成")
                time.sleep(0.8)
                # 购买可能改变页面，剩余卡池必须重新定位，不能复用旧帧坐标。
                break
            else:
                # 普通四池和含活动的五池最多需要三屏。
                if not remaining or page >= 3 or context.tasker.stopping:
                    break
                result = context.run_task("ShoppingNextPage")
                if not result or not result.status.succeeded:
                    return False
                time.sleep(0.5)
                page += 1

        if remaining and not context.tasker.stopping:
            logger.warning(f"未定位到唯一的扭蛋按钮，跳过购买: {[self.POOLS[k][0] for k in sorted(remaining)]}")
        return True


@AgentServer.custom_action("ShoppingDailyExchangeMoneyAuto")
class ShoppingDailyExchangeMoneyAuto(CustomAction):
    """自动执行每日金币商店的商品兑换。

    根据用户配置的启用状态遍历金币商品列表（推荐物品、各色碎片、笔记、券等），
    通过模板匹配在商店页面中定位目标商品，检测并点击加号按钮后执行购买。
    支持多页浏览，最多翻页 2 次。
    """

    # 商品显示名，与任务配置中的名称保持一致，仅用于日志
    ITEM_NAMES = {
        "recommend": "推荐物品",
        "sense_blue": "感性笔记(舞蹈)",
        "sense_red": "感性笔记(声乐)",
        "sense_yellow": "感性笔记(形象)",
        "logic_blue": "理性笔记(舞蹈)",
        "logic_red": "理性笔记(声乐)",
        "logic_yellow": "理性笔记(形象)",
        "anomaly_blue": "非凡笔记(舞蹈)",
        "anomaly_red": "非凡笔记(声乐)",
        "anomaly_yellow": "非凡笔记(形象)",
        "lesson_note": "课程笔记",
        "veteran_note": "资深笔记",
        "support_point": "支援强化Pt",
        "challenge_ticket": "再挑战卷",
        "record_key": "记录钥匙",
        "hanami_ume_shards": "[The rolling Riceball]花海佑芽",
        "katuragi_ririya_shards": "[白线]葛城莉莉亚",
        "sasazawa_hiro_shards": "[光景]篠泽广",
        "sion_sumika_shards": "[Tame-Lie-One-Step]紫云清夏",
        "tukimura_temari_shards": "[Luna say maybe]月村手毬",
        "huzita_kotone_shards": "[世界一可愛い私]藤田琴音",
        "kuramoto_tina_shards": "[Wonder Scale]仓本千柰",
        "hanami_saki_shards": "[Fighting My Way]花海咲季",
        "arimura_mao_shards": "[Fluorite]有村麻央",
        "himezaki_rinami_shards": "[clumsy trick]姬崎莉波",
        "misuzu_hataya_shards": "[ツキノカメ]秦谷美鈴",
        "sena_juo_shards": "[小さな野望]十王星南",
    }

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        """执行金币商店每日兑换流程。

        流程：读取各商品启用状态 → 构建购买清单 → 遍历页面匹配商品 →
        点击商品 → 检测加号按钮 → 确认购买。

        Args:
            context: MAA 任务上下文，提供控制器、识别和任务执行能力。
            argv: 自定义动作运行参数。

        Returns:
            True 表示动作执行完毕（无论是否实际购买）。
        """
        params = {
            "recommend": context.get_node_data("ShoppingDailyExchangeItemsRecommend").get("enabled", True),
            "sense_blue": context.get_node_data("ShoppingDailyExchangeItemsSenseBlue").get("enabled", False),
            "sense_red": context.get_node_data("ShoppingDailyExchangeItemsSenseRed").get("enabled", False),
            "sense_yellow": context.get_node_data("ShoppingDailyExchangeItemsSenseYellow").get("enabled", False),
            "logic_blue": context.get_node_data("ShoppingDailyExchangeItemsLogicBlue").get("enabled", False),
            "logic_red": context.get_node_data("ShoppingDailyExchangeItemsLogicRed").get("enabled", False),
            "logic_yellow": context.get_node_data("ShoppingDailyExchangeItemsLogicYellow").get("enabled", False),
            "anomaly_blue": context.get_node_data("ShoppingDailyExchangeItemsAnomalyBlue").get("enabled", False),
            "anomaly_red": context.get_node_data("ShoppingDailyExchangeItemsAnomalyRed").get("enabled", False),
            "anomaly_yellow": context.get_node_data("ShoppingDailyExchangeItemsAnomalyYellow").get("enabled", False),
            "lesson_note": context.get_node_data("ShoppingDailyExchangeItemsLessonNote").get("enabled", False),
            "veteran_note": context.get_node_data("ShoppingDailyExchangeItemsVeteranNote").get("enabled", False),
            "support_point": context.get_node_data("ShoppingDailyExchangeItemsSupportPoint").get("enabled", True),
            "challenge_ticket": context.get_node_data("ShoppingDailyExchangeItemsChallengeTicket").get("enabled", False),
            "record_key": context.get_node_data("ShoppingDailyExchangeItemsRecordKey").get("enabled", False),
            "hanami_ume_shards": context.get_node_data("ShoppingDailyExchangeItemsHanamiUme").get("enabled", False),
            "katuragi_ririya_shards": context.get_node_data("ShoppingDailyExchangeItemsKaturagiRiriya").get("enabled", False),
            "sasazawa_hiro_shards": context.get_node_data("ShoppingDailyExchangeItemsSasazawaHiro").get("enabled", False),
            "sion_sumika_shards": context.get_node_data("ShoppingDailyExchangeItemsSionSumika").get("enabled", False),
            "tukimura_temari_shards": context.get_node_data("ShoppingDailyExchangeItemsTukimuraTemari").get("enabled", False),
            "huzita_kotone_shards": context.get_node_data("ShoppingDailyExchangeItemsHuzitaKotone").get("enabled", False),
            "kuramoto_tina_shards": context.get_node_data("ShoppingDailyExchangeItemsKuramotoTina").get("enabled", False),
            "hanami_saki_shards": context.get_node_data("ShoppingDailyExchangeItemsHanamiSaki").get("enabled", False),
            "arimura_mao_shards": context.get_node_data("ShoppingDailyExchangeItemsArimuraMao").get("enabled", False),
            "himezaki_rinami_shards": context.get_node_data("ShoppingDailyExchangeItemsHimezakiRinami").get("enabled", False),
            "misuzu_hataya_shards": context.get_node_data("ShoppingDailyExchangeItemsMisuzuHataya").get("enabled", False),
            "sena_juo_shards": context.get_node_data("ShoppingDailyExchangeItemsSenaJuo").get("enabled", False),
        }

        wishlist = []
        for key, value in params.items():
            if value:
                wishlist.append((key, value))
        if not wishlist:
            logger.info("没有选择任何金币物品，跳过购买")
            return True
        logger.debug("购买金币物品")
        found = set()
        max_page = 2
        for i in range(max_page):
            logger.debug(f"第{i + 1}页")
            time.sleep(2)
            image = context.tasker.controller.post_screencap().wait().get()
            for key, value in wishlist:
                name = self.ITEM_NAMES.get(key, key)
                if key == "recommend":
                    reco_override = {
                        "recognition": "OCR",
                        "expected": ["おすすめ", "推荐"],
                        "replace": [["薦", "荐"]],
                        "roi": [30, 300, 660, 698],
                    }
                else:
                    reco_override = {
                        "recognition": "TemplateMatch",
                        "template": f"items/{key}.png",
                        "roi": [30, 300, 660, 698],
                        "threshold": 0.93,
                    }

                reco_detail = context.run_recognition(
                    "ShoppingDailyExchangeMoneyRecognition",
                    image,
                    pipeline_override={"ShoppingDailyExchangeMoneyRecognition": reco_override},
                )

                if context.tasker.stopping:
                    logger.error("任务中断")
                    return True

                if reco_detail and reco_detail.hit:
                    logger.info(f"购买{name}")
                    found.add(key)
                    for result in reco_detail.filtered_results:
                        box = result.box
                        if key == "recommend":
                            context.tasker.controller.post_click(box[0] + box[2] // 2, box[1] + box[3] + 40).wait()
                        else:
                            context.tasker.controller.post_click(box[0] + 70, box[1] + 70).wait()
                        time.sleep(0.5)

                        image_plus = context.tasker.controller.post_screencap().wait().get()
                        reco_detail = context.run_recognition("ShoppingPlus", image_plus)
                        if reco_detail and reco_detail.hit:
                            box = reco_detail.best_result.box
                            context.tasker.controller.post_click(box[0], box[1]).wait()
                        context.run_task("ShoppingDailyExchangeBuy")
                        time.sleep(0.8)

                    time.sleep(0.5)
                else:
                    # 该页未找到该物品，静默跳过，待所有页遍历完再汇总
                    pass
            if i + 1 == max_page:
                break
            context.run_task("ShoppingNextPage")

        # 商品列表每日变化，未出现的商品只汇总一行，避免逐条刷屏
        missing = [self.ITEM_NAMES.get(key, key) for key, _ in wishlist if key not in found]
        if missing:
            logger.debug(f"本次未找到{len(missing)}件物品: {missing}")

        logger.debug("结束购买")
        return True


@AgentServer.custom_action("ShoppingDailyExchangeAPAuto")
class ShoppingDailyExchangeAPAuto(CustomAction):
    """自动执行每日 AP 商店的体力物品兑换。

    根据用户配置的启用状态遍历 AP 商品列表（支援点增量、笔记增量、挑战券、回忆券），
    通过模板匹配在商店页面中定位目标商品，检测并点击加号按钮后执行购买。
    """

    # 商品显示名，与任务配置中的名称保持一致，仅用于日志
    ITEM_NAMES = {
        "support_point_increased": "支援强化Pt提升",
        "note_increased": "笔记数量提升",
        "challenge_ticket": "再挑战卷",
        "memory_ticket": "回忆生成卷",
    }

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> bool:
        """执行 AP 商店每日兑换流程。

        流程：读取各商品启用状态 → 构建购买清单 → 截图匹配商品 →
        点击商品 → 检测加号按钮 → 确认购买。

        Args:
            context: MAA 任务上下文，提供控制器、识别和任务执行能力。
            argv: 自定义动作运行参数。

        Returns:
            True 表示动作执行完毕（无论是否实际购买）。
        """
        params = {
            "support_point_increased": context.get_node_data("ShoppingDailyExchangeAPSupportPointIncreased").get("enabled", False),
            "note_increased": context.get_node_data("ShoppingDailyExchangeAPNoteIncreased").get("enabled", False),
            "challenge_ticket": context.get_node_data("ShoppingDailyExchangeAPChallengeTicket").get("enabled", False),
            "memory_ticket": context.get_node_data("ShoppingDailyExchangeAPMemoryTicket").get("enabled", False),
        }

        wishlist = []
        for key, value in params.items():
            if value:
                wishlist.append((key, value))
        if not wishlist:
            logger.info("没有选择任何AP物品，跳过购买")
            return True
        logger.debug("购买AP物品")
        items_image = context.tasker.controller.post_screencap().wait().get()
        for key, value in wishlist:
            name = self.ITEM_NAMES.get(key, key)
            file_name = f"items/{key}.png"
            reco_detail = context.run_recognition(
                "ShoppingDailyExchangeAPRecognition",
                items_image,
                pipeline_override={
                    "ShoppingDailyExchangeAPRecognition": {
                        "recognition": "TemplateMatch",
                        "template": file_name,
                        "roi": [27, 311, 669, 230],
                        "threshold": 0.93,
                    }
                },
            )

            if context.tasker.stopping:
                logger.error("任务中断")
                return True

            if reco_detail and reco_detail.hit:
                logger.info(f"购买{name}")
                box = reco_detail.best_result.box
                context.tasker.controller.post_click(box[0] + 80, box[1] + 80).wait()
                time.sleep(0.8)
                image = context.tasker.controller.post_screencap().wait().get()
                reco_detail = context.run_recognition("ShoppingPlus", image)
                if reco_detail and reco_detail.hit:
                    box = reco_detail.best_result.box
                    context.tasker.controller.post_click(box[0], box[1]).wait()
                context.run_task("ShoppingDailyExchangeBuy")
                time.sleep(0.5)
                # 购买成功
            else:
                # 未找到该物品
                pass

        logger.debug("结束购买")
        return True
