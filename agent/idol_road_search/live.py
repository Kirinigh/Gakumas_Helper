"""Sample a seed, then return to formation settings or replay the saved route."""

from dataclasses import asdict, dataclass

from agent.live_decision.idol_road_maa import _center
from agent.live_decision.hiro_maa_device import hiro_maa_vision
from agent.live_decision.idol_road_formation import read_formation_overview

from .engine import Move, Route
from .playback import ATTRS, Playback
from .seedlock import Observation, MoreEvidence, confirm, check_opening


@dataclass
class Settlement:
    retry: bool
    stars: int | None = None

    def hiro_result(self, formation, result, *, stars, receipt, series):
        self.stars = stars
        return "retry" if self.retry else "stop"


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
        self.store.checkpoint(self.deck, self.day, dict(phase=phase, **state))

    def _formation_page(self, image):
        overview = read_formation_overview(self.battle.formation_ocr(image))
        if overview and overview.layer == self.deck.document["layer"]:
            return overview
        return None

    def _challenge(self):
        def ready(image):
            button = self.battle.target("IdolRoadStart", image)
            if button and self._formation_page(image):
                return _center(button)
            return None

        point = self.battle.poll(ready, "tower-challenge")
        self.check()
        self.battle.click(point, purpose="tower-enter-challenge")

    def _read_sample(self, previous, waiting):
        number = len(previous) + 1 if waiting else max(1, len(previous))
        screen = self.player.wait(f"采样 T{number}", remaining=self.engine.turns - number + 1)
        obs = screen.observation
        row = Observation(number, ATTRS[obs.attribute], self.player.hand(screen))
        if number == 1:
            check_opening(self.engine, row.hand)
        if not waiting and previous and previous[-1] != row:
            raise ValueError("已保存的采样进度与游戏画面不符")
        if not previous or waiting:
            previous.append(row)
        self.report(f"T{number} {row.attribute}，" + "、".join(self.engine.name(face) for face in row.hand))
        return screen

    def _sample(self, resume):
        rows = [Observation.decode(row) for row in resume.get("rows", [])]
        waiting = resume.get("waiting", False)
        candidates = None
        while True:
            screen = self._read_sample(rows, waiting)
            data = [asdict(row) for row in rows]
            self._save("sample", rows=data, waiting=False)
            if len(rows) >= min(4, self.engine.turns):
                try:
                    candidates = confirm(self.engine, rows, self.options.threads, self.check, self.report, candidates)
                except MoreEvidence as error:
                    self.report(str(error))
                if candidates and len(candidates) == 1:
                    seed = candidates[0]
                    self.store.lock(self.deck, self.day, seed)
                    self._save("locked", seed=seed, rows=data)
                    self.report(f"编成 {self.deck.id} 今日种子 {seed} 已保存")
                    return seed, rows
            if len(rows) >= self.engine.turns:
                raise ValueError("未取得唯一种子，保留最后一回合")
            # Persist the intent first. If interrupted, require a later turn
            # before another SKIP so an unacknowledged click cannot be doubled.
            self._save("sample", rows=data, waiting=True)
            self.player.skip(screen)
            waiting = True

    def _finish_sample(self, seed, turns_done, *, rebuild):
        destination = "返回编成设置" if rebuild else "同编成再挑战"
        self.report(f"采样结束，自动跳过本局剩余回合，随后{destination}")
        exam = self.engine.open(seed)
        if not 0 <= turns_done < 256:
            raise ValueError("已保存的采样回合无效")
        for _ in range(turns_done):
            exam, _ = self.engine.advance(exam, Move(("end",)))
        # Search can take minutes. Re-observe before acting on the sample run.
        self.player.wait("核对采样局", expected=[exam.frame])
        while not exam.ended:
            after, _ = self.engine.advance(exam, Move(("end",)))
            self._save("finishing", seed=seed, turn=exam.current_turn)
            self.player.skip_current(exam.remain_turn)
            exam = after
            if not exam.ended:
                self.player.wait_skip_ready(exam.frame)
        result = self.player.wait("采样局结算", settlement=True)
        self.check()
        self._save("retry", seed=seed)
        self.battle.settle_hiro_tower(result, Settlement(retry=True))
        self.check()
        self.battle.enter_formation_retry(rebuild=rebuild)
        if rebuild:
            # Wait for the configuration page but never press its challenge button.
            self.battle.poll(self._formation_page, "tower-return-to-formation", duration=35.)
            self.check()
            self.store.complete_sample(self.deck, self.day, seed)
            self.report(f"已返回第 {self.deck.document['layer']} 层编成页，开始离线搜索")

    def _perform(self, seed, route, *, offset=0, in_flight=False, resume_choice=False):
        self.engine.verify(seed, route)
        self.report(f"执行已保存的 {route.score:,} 分路线，共 {len(route.moves)} 步")
        exam = self.engine.open(seed)
        if not 0 <= offset <= len(route.moves):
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
                if after.ended:
                    raise ValueError("最后一步已发出，请核对游戏结算")
                expected = after.frame
                if expected == before:
                    raise ValueError("无法确定上次操作是否生效")
                if resume_choice:
                    self.player.resume_choice(exam, menus, move.choices)
                    resume_choice = False
                screen = self.player.wait("恢复已发出的操作", expected=[expected])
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
            self._save("play", seed=seed, route=snapshot, offset=index, in_flight=True)
            self.player.dispatch(exam, move, menus, screen)
            exam = after
            if not exam.ended:
                expected = exam.frame
                screen = self.player.wait(f"第 {index + 1} 步反馈", expected=[expected])
                self._save("play", seed=seed, route=snapshot, offset=index + 1, in_flight=False)
        result = self.player.wait("正式局结算", settlement=True)
        if result.score is None:
            raise ValueError("无法读取实机终分")
        settlement = Settlement(retry=False)
        self.battle.settle_hiro_tower(result, settlement)
        self.store.finish(self.deck, self.day, seed, route, result.score, settlement.stars)
        self.report(f"第 {self.deck.document['layer']} 层完成，预计 {route.score:,}，实机 {result.score:,}，{settlement.stars} 星")
        if result.score != route.score:
            raise ValueError("实机终分与路线不一致，已单独记录")

    def run(self, page, resume, plan):
        with hiro_maa_vision(self.battle.ocr):
            self._run(page, resume or {}, plan)

    def _run(self, page, resume, plan):
        phase = resume.get("phase")
        seed = self.store.seed(self.deck, self.day)
        if phase and phase != "sample" and (seed is None or resume["seed"] != seed):
            raise ValueError("当前考试的种子与记录不一致")
        if phase == "play":
            if self.options.mode not in ("auto", "play"):
                raise ValueError("存在未完成的正式局，不能重新采样")
            self._perform(seed, Route.decode(resume["route"]), offset=resume["offset"],
                          in_flight=resume["in_flight"], resume_choice=page == "choice")
            return
        if phase == "retry":
            raise ValueError("再挑战进度无法唯一确认，请核对当前游戏页面")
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
                self._save("sample", rows=[], waiting=False)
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
        if turns_done is not None:
            self._finish_sample(seed, turns_done, rebuild=False)
        elif page == "formation":
            self._challenge()
        self._save("play", seed=seed, route=route.encode(), offset=0, in_flight=False)
        self._perform(seed, route)
