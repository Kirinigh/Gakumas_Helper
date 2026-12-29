"""培育选项预估用的 HIF 日程与价格，不用估值覆盖实读的价格。

公开攻略数值和选项顺序参考 matto49/hiro-gakumas-hero df0d2ae9
brain/hif_rules.py (AGPL-3.0-or-later)，与固定的 gakumas_produce 社区规则一致。
"""

# 选项次序与授業 A / B 两格相同。日程使用各阶段内的天数。
PLAN_EFFECTS = {
    'ProducePlanType_Plan1': ('ExamParameterBuff', 'ExamLessonBuff'),
    'ProducePlanType_Plan2': ('ExamReview', 'ExamCardPlayAggressive'),
    'ProducePlanType_Plan3': ('ExamConcentration', 'ExamFullPower'),
}
CLASS_GAIN_DAYS = {('produce-007', 3), ('produce-007', 6)}
CLASS_PARAMETER = {
    **dict.fromkeys(CLASS_GAIN_DAYS, 120),
    ('produce-007', 10): 150,
    ('produce-007', 17): 150,
    ('produce-008', 1): 180,
    ('produce-008', 4): 180,
}
OUTING_RECOVER_PERMIL = 600
PRESENT_POINTS = 80
SERVICE_PRICES = (100, 125, 150, 175, 200, 250)


def sub_parameter_weights(main: str, trend_order) -> dict[str, float]:
    first, second = (attr for attr in trend_order if attr != main)
    return {first: 0.75, second: 0.25}


def service_price(times_done: int) -> int:
    """相談中强化和删除各自计次，第六次起价格不变。"""
    index = max(0, min(len(SERVICE_PRICES) - 1, times_done))
    return SERVICE_PRICES[index]


def interval_recover_price(hp: int) -> int:
    """轮间按需补的体力收费，每两点一档，尾数单独一档。"""
    return ((max(0, hp) + 1) // 2) * 10
