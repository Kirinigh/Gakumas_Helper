"""Sample a seed, then return to formation settings or replay the saved route."""

from dataclasses import asdict, dataclass

from agent.live_decision.idol_road_maa import _center
from agent.live_decision.hiro_maa_device import hiro_maa_vision
from agent.live_decision.live_core.choices import covers_point
from agent.live_decision.live_core.session import TargetChanged
from agent.live_decision.live_core.receipts import checked_job
from agent.live_decision.idol_road_formation import read_formation_overview

from .engine import Route
from .playback import ATTRS, Playback
from .seedlock import Observation, MoreEvidence, confirm, check_opening
from .navigation import result_page


@dataclass
class Settlement:
    stars: int | None = None

    def hiro_result(self, formation, result, *, stars, receipt, series):
        self.stars = stars
        return "stop"


class Session:
    def __init__(self, battle, store, deck, engine, day, options, check, report):
        self.battle = battle
        self.store = store
        self.deck = deck
        self.engine = engine
        self.day = day
        self.options = options
        self.check = check
        self.report = report
        self.player = Playback(battle, engine, check, report)
        battle.screen_clear = None
        battle.last_settled_layer = deck.document["layer"]

    def _save(self, phase, **state):
        self.check()
        self._bind(dict(phase=phase, **state))
        self.store.checkpoint(self.deck, self.day, self.current)

    def _bind(self, state):
        self.current = state
        # A partial deal belongs only to this running attempt. Keep receipt
        # checks in memory, then persist the first uniquely confirmed seed.
        if state.get("phase") in (None, "sample"):
            self.player.inputs.bind(state, None)
        else:
            self.player.inputs.bind(state, lambda: self.store.checkpoint(self.deck, self.day, state))

    def _withdraw(self, error, repeated, *, restore=None, **state):
        # Only an explicit withdrawal before the first tap disproves the saved
        # intent. A lost receipt (including a pending send) is never a miss.
        pending = self.player.inputs.pending
        if (error.args not in (("select-card",), ("open-drink",), ("tower-route-skip",), ("tower-sample-skip",))
                or "sending" in pending or pending.get("taps") or "job" in pending):
            raise error
        if restore is not None:
            # A withdrawn tap cannot advance this attempt's observations.
            self._bind(restore)
        else:
            self._save(**state)
        self.player.pending_action = None
        if repeated:
            raise ValueError("点前画面连续变化，本步未派发") from error

    def _formation_page(self, image):
        overview = read_formation_overview(self.battle.formation_ocr(image))
        if overview and overview.layer == self.deck.document["layer"]:
            return overview
        return None

    def _challenge(self, play=None):
        def ready(image):
            button = self.battle.target("IdolRoadStart", image)
            if button and self._formation_page(image):
                return _center(button)
            return None

        point = self.battle.poll(ready, "tower-challenge")
        if play is not None:
            self._save("play", **play)
        def same_challenge(image):
            return covers_point(self.battle.target("IdolRoadStart", image), point) and self._formation_page(image)

        self.player.inputs.tap("challenge", point, "tower-enter-challenge", revalidate=same_challenge)

    def _read_sample(self, previous, waiting):
        number = len(previous) + 1 if waiting else max(1, len(previous))
        sample = self.player.wait(f"采样 T{number}", remaining=self.engine.turns - number + 1)
        screen = sample.screen
        obs = screen.observation
        row = Observation(number, ATTRS[obs.attribute], self.player.hand(screen))
        if number == 1:
            check_opening(self.engine, row.hand)
        if not waiting and previous and previous[-1] != row:
            raise ValueError("已保存的采样进度与游戏画面不符")
        if not previous or waiting:
            previous.append(row)
        self.report(f"T{number} {row.attribute}，" + "、".join(self.engine.name(face) for face in row.hand))
        return sample

    def _sample(self, resume):
        rows = [Observation.decode(row) for row in resume.get("rows", [])]
        waiting = resume.get("waiting", False)
        candidates = None
        repeated = False
        while True:
            observed = rows.copy()
            sample = self._read_sample(observed, waiting)
            data = [asdict(row) for row in observed]
            filtered = candidates
            if len(observed) >= min(4, self.engine.turns):
                try:
                    filtered = confirm(self.engine, observed, self.options.threads, self.check, self.report, candidates)
                except MoreEvidence as error:
                    self.report(str(error))
                if filtered and len(filtered) == 1:
                    seed = filtered[0]
                    self.store.lock(self.deck, self.day, seed)
                    self._save("locked", seed=seed, rows=data)
                    self.report(f"编成 {self.deck.number} 今日种子 {seed} 已保存")
                    return seed, observed
            if len(observed) >= self.engine.turns:
                raise ValueError("未取得唯一种子，保留最后一回合")
            # Keep the prior hand and candidate set until the controller acknowledges the tap.
            previous = getattr(self, "current", resume)
            self._bind(dict(phase="sample", rows=data, waiting=True))
            try:
                self.player.skip(sample)
            except TargetChanged as error:
                self._withdraw(error, repeated, restore=previous)
                repeated = True
                continue
            rows, candidates = observed, filtered
            repeated = False
            waiting = True

    def _finish_sample(self, seed, turns_done, *, rebuild, route=None):
        destination = "返回编成设置" if rebuild else "同编成再挑战"
        self.report(f"采样结束，从回合菜单选择再挑战，{destination}")
        expected = self.engine.sample_frame(seed, turns_done)
        self.player.wait("核对采样局", expected=[expected])
        self.check()
        self._save("retry", seed=seed, rebuild=rebuild, route=route.encode() if route else None)
        inputs = self.player.inputs
        with inputs.observe("retry"):
            result = self.battle.retry_from_exam(expected.remaining, rebuild=rebuild, check=self.check)
        inputs.pending["retry_job"] = inputs.retry_receipt(rebuild, result)
        inputs.save()
        if rebuild:
            # Wait for the configuration page but never press its challenge button.
            self.battle.poll(self._formation_page, "tower-return-to-formation", duration=35.)
            self.check()
            self.store.complete_sample(self.deck, self.day, seed, checkpoint=self.current)
            self.report(f"已返回第 {self.deck.document['layer']} 层编成页，开始离线搜索")

    def _resume_retry(self, page, seed, plan):
        state = self.current
        pending = self.player.inputs.pending
        if pending.get("sending") or not (pending.get("retry_job") or pending.get("taps")):
            raise ValueError("再挑战进度无法唯一确认，请核对当前游戏页面")
        self.player.inputs.retry_receipt(state.get("rebuild"), pending.get("retry_job"))
        if state.get("rebuild") is True and page == "formation" and self.options.mode == "search":
            self.store.complete_sample(self.deck, self.day, seed, checkpoint=state)
            self.check()
            plan()
            self.check()
            return
        if (state.get("rebuild") is False and page == "exam" and self.options.mode in ("play", "auto")
                and state.get("route")):
            self._perform(seed, Route.decode(state["route"]))
            return
        raise ValueError("再挑战进度与当前页面不符，未重复确认")

    def _perform(self, seed, route, *, offset=0, in_flight=False, resume_choice=False):
        self.engine.verify(seed, route)
        self.report(f"执行已保存的 {route.score:,} 分路线，共 {len(route.moves)} 步")
        exam = self.engine.open(seed)
        if (type(offset) is not int or not 0 <= offset <= len(route.moves)
                or type(in_flight) is not bool or (in_flight and offset == len(route.moves))):
            raise ValueError("已保存的步骤编号无效")
        for move in route.moves[:offset]:
            exam, _ = self.engine.advance(exam, move)
        screen = None
        snapshot = route.encode()
        for index in range(offset, len(route.moves)):
            self.check()
            move = route.moves[index]
            before = exam.frame
            after, menus = self.engine.advance(exam, move)
            if in_flight:
                # Only accept an unambiguous successor. Never click an
                # operation again when its previous receipt is missing.
                expected = after.frame
                if resume_choice:
                    if result := self.player.resume_choice(exam, menus, move.choices):
                        return self._settle(seed, route, result)
                    resume_choice = False
                    if after.ended:
                        break
                if after.ended:
                    if self.player.inputs.pending.get("taps"):
                        break
                    raise ValueError("最后一步已发出，请核对游戏结算")
                screen = self.player.wait("恢复已发出的操作", expected=[expected], feedback_from=before)
                if not hasattr(screen, "observation"):
                    return self._settle(seed, route, screen)
                exam = after
                in_flight = False
                self._save("play", seed=seed, route=snapshot, offset=index + 1, in_flight=False)
                continue
            if screen is None:
                screen = self.player.wait(f"第 {index + 1} 步开手", expected=[before])
            label = move.token[0]
            if label == "play":
                label = self.engine.name(before.hand[move.token[1]])
            elif label == "end":
                label = "结束回合"
            elif label == "drink":
                label = f"使用饮料 {move.token[1] + 1}"
            self.report(f"第 {index + 1}/{len(route.moves)} 步，T{before.turn} {label}")

            def ready(offset=index):
                self._save("play", seed=seed, route=snapshot, offset=offset, in_flight=True)

            for repeated in (False, True):
                try:
                    result = self.player.dispatch(exam, move, menus, screen, on_ready=ready)
                    break
                except TargetChanged as error:
                    self._withdraw(error, repeated, phase="play", seed=seed, route=snapshot, offset=index, in_flight=False)
                    screen = self.player.wait(f"第 {index + 1} 步重读", expected=[before])
            if result:
                return self._settle(seed, route, result)
            exam = after
            if not exam.ended:
                expected = exam.frame
                screen = self.player.wait(f"第 {index + 1} 步反馈", expected=[expected], feedback_from=before)
                if not hasattr(screen, "observation"):
                    return self._settle(seed, route, screen)
                self._save("play", seed=seed, route=snapshot, offset=index + 1, in_flight=False)
        self._settle(seed, route, self.player.wait("正式局结算", settlement=True))

    def _settle(self, seed, route, result):
        if result.score is None:
            raise ValueError("无法读取实机终分")
        self._save("settling", seed=seed, route=route.encode(), score=result.score, rank=getattr(result, "rank", None),
                   failed=result.failed)
        settlement = Settlement()
        with self.player.inputs.observe("settlement"):
            self.battle.settle_hiro_tower(result, settlement)
        self._finish(seed, route, settlement.stars)

    def _finish(self, seed, route, stars):
        if type(stars) is not int or not 0 <= stars <= 3:
            raise ValueError("未确认本层实机星数")
        rank = self.current["rank"]
        if stars and (self.current["failed"] or rank is not None and rank > 3):
            raise ValueError("失败名次与通关星数冲突，保留原结算记录")
        score = self.current["score"]
        self.store.finish(self.deck, self.day, seed, route, score, stars, checkpoint=self.current)
        self.report(f"第 {self.deck.document['layer']} 层完成，预计 {route.score:,}，实机 {score:,}，"
                    f"分差 {score - route.score:+,}，{stars} 星")

    def _resume_result(self, page, seed, route):
        self.engine.verify(seed, route)
        state = self.current
        if state["phase"] == "settling":
            pending = self.player.inputs.pending
            if page == "clear":
                # The first receipt is the ranking. The second page can only add stars.
                if (state["failed"] is not False or type(state["rank"]) is not int
                        or not 1 <= state["rank"] <= 3):
                    raise ValueError("已记录的名次未证明通关，不能合并本页星数")
                if not any(tap.get("phase") == "settlement" and tap.get("purpose") == "tower-ranking-next"
                           and tap.get("run") and type(tap.get("job")) is int and tap["job"] > 0
                           for tap in pending.get("taps", ())):
                    raise ValueError("缺少本局从名次页进入通关页的回执，未合并星数")

                def clear(image):
                    seen = result_page(self.battle, image)
                    if not seen:
                        return None
                    kind, data = seen
                    if kind == "ranking":
                        if (data.failed or data.rank not in (None, state["rank"])
                                or data.score not in (None, state["score"])):
                            raise ValueError("重读名次与本局结算冲突，未合并星数")
                        return None
                    if data[0] != self.deck.document["layer"] or data[1] not in (1, 2, 3):
                        raise ValueError("通关页楼层或星数与本局不符")
                    return data

                _, stars = self.battle.poll(clear, "tower-resume-clear")
                return self._finish(seed, route, stars)
            if page != "ranking" or pending.get("sending") or pending.get("taps"):
                raise ValueError("结算页正在切换，未重复确认")
        elif (page != "ranking" or state["in_flight"] is not True or type(state["offset"]) is not int
              or not 0 <= state["offset"] < len(route.moves)):
            raise ValueError("当前结算页没有对应的实机分数或出牌记录")
        result = self.player.wait("恢复正式局结算", settlement=True)
        if state["phase"] == "settling" and (result.score, getattr(result, "rank", None), result.failed) != (
                state["score"], state["rank"], state["failed"]):
            raise ValueError("重读结算与已登记的实机结果不符")
        self._settle(seed, route, result)

    def run(self, page, resume, plan):
        with hiro_maa_vision(self.battle.ocr):
            self._run(page, resume or {}, plan)

    def _run(self, page, resume, plan):
        self.player._check_host()
        if page == "formation" and resume.get("phase") == "sample" and resume.get("waiting"):
            # The workflow has re-read and matched this formation. A SKIP belongs
            # to the previous exam, never to a new challenge or its first deal.
            pending = resume.get("pending", {})
            taps = pending.get("taps", ())
            if "sending" not in pending and taps and taps[0].get("purpose") == "tower-sample-skip":
                for tap in taps:
                    checked_job(tap.get("job"))
                resume = {}
        phase = resume.get("phase")
        seed = self.store.seed(self.deck, self.day)
        if phase and phase != "sample" and (seed is None or resume["seed"] != seed):
            raise ValueError("当前考试的种子与记录不一致")
        if phase:
            self._bind(resume)
        if phase in ("play", "settling"):
            if self.options.mode not in ("auto", "play"):
                raise ValueError("存在未完成的正式局，不能重新采样")
            if phase == "settling" or page in ("ranking", "clear"):
                return self._resume_result(page, seed, Route.decode(resume["route"]))
            if page not in ("exam", "choice"):
                raise ValueError("上次挑战尚未确认，未重新进场")
            self._perform(seed, Route.decode(resume["route"]), offset=resume["offset"],
                          in_flight=resume["in_flight"], resume_choice=page == "choice")
            return
        if phase == "retry":
            return self._resume_retry(page, seed, plan)
        if phase and page == "formation" and self.player.inputs.pending:
            raise ValueError("上次采样输入尚未确认，未重新进场")
        mode = self.options.mode
        if mode == "play" and phase == "sample" and not self.options.relock:
            raise ValueError("上次采样尚未完成，仅重放不会继续采样")
        if mode == "play" and self.options.relock:
            # A fresh sample cannot create a missing route in replay-only mode.
            if seed is None or self.store.best(self.deck, self.day, seed, self.options.objective) is None:
                raise ValueError("今日没有对应的最高分打法，请先搜索")
        turns_done = None
        if phase == "finishing":
            turns_done = resume["turn"]
        elif phase == "locked" and not self.options.relock:
            old = [Observation.decode(row) for row in resume["rows"]]
            self._read_sample(old, False)
            turns_done = len(old) - 1
        elif phase == "sample" or self.options.relock or (mode == "auto" and seed is None):
            if page == "formation":
                self._bind(dict(phase="sample", rows=[], waiting=False))
                self._challenge()
            previous_seed = seed
            seed, rows = self._sample(resume)
            turns_done = len(rows) - 1
            if mode == "play" and seed != previous_seed:
                raise ValueError("重新锁种后种子改变，原打法已失效。仅重放不会执行搜索")
        if mode == "search":
            if turns_done is not None:
                self._finish_sample(seed, turns_done, rebuild=True)
            self.check()
            plan()
            self.check()
            return
        route = plan()
        self.check()
        if seed is None or self.store.seed(self.deck, self.day) != seed:
            raise ValueError("正式挑战前今日种子发生变化")
        if route is None:
            raise ValueError("没有可重放的已验证路线")
        self.engine.verify(seed, route)
        play = dict(seed=seed, route=route.encode(), offset=0, in_flight=False)
        if turns_done is not None:
            self._finish_sample(seed, turns_done, rebuild=False, route=route)
        if page == "formation" and turns_done is None:
            self._challenge(play)
        else:
            self._save("play", **play)
        self._perform(seed, route)
