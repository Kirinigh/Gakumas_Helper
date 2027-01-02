"""Short task-log messages. Detailed evidence stays in the local tracker log."""

_STAGES = {
    **{f"qualify-{n}": f"HIF 选拔第 {n} 场" for n in range(1, 4)},
    **{f"r{n}": f"HIF 本战第 {n} 轮" for n in range(1, 3)},
}


def notify(profile, stage, text):
    """Keep the worker independent of the Maa context and the campaign report."""
    try:
        from agent.utils import logger

        if profile == "tower":
            title = f"偶像之路第 {stage} 层" if str(stage).isdecimal() else "偶像之路"
        else:
            title = _STAGES.get(stage, "HIF")
        logger.info(f"【锁种跟踪】{title} · {text}")
    except Exception:
        # Logging must not interrupt a running strategy, even during shutdown.
        pass


def _summary(row):
    """Use the engine verdict, never infer a verified lock from a count alone."""
    if row.get("status") == "unavailable":
        return {
            "missing_binary": "缺少跟踪程序，本场继续使用原策略。",
            "missing_master": "缺少跟踪主表，本场继续使用原策略。",
            "result_without_action": "已读取结算分，缺少末步回执，无法验证。",
        }.get(row.get("reason"), "跟踪暂不可用，详情已记入本地诊断。")
    if row.get("mode") == "observe":
        missing = row.get("missing", ())
        if row.get("verification_issue") == "schedule_mismatch":
            return "回合属性与场次配额不符，仅记录已见局面。"
        if row.get("verification_issue") == "tower_setup_unavailable":
            return "未能用楼层主表核对编成，仅记录已见局面。"
        if "opening_before_resume" in missing:
            return "续局缺少开场记录，仅记录已见局面。"
        if "tower_stage_unbound" in missing or "tower_stage_unread" in missing:
            return "楼层资料未确认，仅记录已见局面。"
        if not row.get("order_verified"):
            return "洗牌前牌序未确认，仅记录已见局面。"
        return "开局资料不足，仅记录已见局面。"
    status = row.get("status")
    n = row.get("candidates")
    count = f"候选 {n:,} 个，" if type(n) is int and n >= 0 else ""
    if row.get("reason") == "opening_bank_overflow":
        return "候选过多，尚未锁定。"
    if row.get("receipt_issue") or status == "state_only":
        return count + "动作回执未能核实。"
    if row.get("public_gauge_repaired"):
        return count + "已按画面校正数值，尚未独立验证。"
    if status == "unverified":
        return count + "复演与已见局面不一致。"
    if status == "closed":
        if row.get("verified_before_result") is not True or n != 1:
            return count + "结算前未能确认唯一候选。"
        delta = row.get("observed_minus_model")
        if type(delta) is not int:
            return count + "缺少可比的结算分。"
        if delta:
            return count + f"实分与复演相差 {abs(delta):,} 分。"
    if status in ("verified", "closed") and n == 1:
        if not row.get("resources_verified") or not row.get("order_verified"):
            return count + "编成资料不完整，仅供参考。"
        if status == "closed":
            return count + "复演验证通过，结算分一致。"
        if row.get("compared") and not row.get("eligible_at_capture"):
            return count + "规则 77 尚未确认，继续旁路跟踪。"
        return count + "本步复演验证通过。"
    return count + "尚未锁定。"


class Progress:
    """One per exam attempt. Never retain a controller, image or private candidate."""

    def __init__(self, exam):
        self.profile, self.stage = exam.profile, exam.stage
        self.last = None
        self.finished = False
        notify(self.profile, self.stage, "已开启，仅在后台验证，出牌策略不变。")

    def update(self, row):
        final = row.get("observed_score") is not None
        if self.finished and not final:
            return
        message = _summary(row)
        if message == self.last and not final:
            return
        self.last = message
        # An older prefix may finish after the next tap. Label its exact
        # replay boundary instead of presenting it as the current screen.
        steps = row["steps"]
        where = "结算" if final else f"第 {steps} 步回放" if steps else "开局回放"
        notify(self.profile, self.stage, f"{where} · {message}")
