"""Sample a seed, then return to formation settings or replay the saved route."""

from uuid import uuid4
from collections import Counter
from dataclasses import asdict, dataclass

from agent.live_decision.hiro_maa_exam import confirmed_tower_job
from agent.live_decision.idol_road_maa import _center
from agent.live_decision.hiro_maa_device import hiro_maa_vision
from agent.live_decision.idol_road_formation import read_formation_overview

from .store import VERSION
from .engine import Move, Route
from .playback import ATTRS, Playback, submitted_action
from .seedlock import Observation, MoreEvidence, confirm, check_opening
from .formation import recheck_formation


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
        self._stop_check = check
        self.report = report
        self.previous = None
        self.entry_job = None
        self.run_id = uuid4().hex
        self.cache = None
        self.player = Playback(battle, engine, self.check, report)
        self.player.on_receipt = self._record_input
        battle.screen_clear = None
        battle.last_settled_layer = deck.document["layer"]

    def check(self):
        self._stop_check()
        if self.previous is not None:
            self.store.require_checkpoint(self.deck, self.day, self.previous)

    def _save(self, phase, **state):
        self.check()
        revision = (self.previous or {}).get("revision", 0) + 1
        state.update(phase=phase, revision=revision, run_id=self.run_id, objective=self.options.objective,
                     mode=self.options.mode, game=self.cache.game_created_at if self.cache is not None else None,
                     entry_job=self.entry_job)
        if getattr(self.battle, "_observed_formation", None) == (self.day, self.deck.fingerprint):
            state["observed_formation"] = self.deck.fingerprint
        self.previous = self.store.checkpoint(self.deck, self.day, state, previous=self.previous)

    def _record_input(self, receipt):
        # The host invokes this before submitting each job and again after
        # receiving its id. Never lose the parent move during a choice panel.
        state = dict(self.previous or {})
        phase = state.pop("phase", None)
        if not ((phase == "sample" and state.get("waiting")) or (phase == "play" and state.get("in_flight"))):
            raise ValueError("派发动作缺少对应的采样或重放进度")
        state["receipt"] = receipt
        self._save(phase, **state)

    @staticmethod
    def _require_receipt(state, move, before=None):
        receipt = state.get("receipt") or {}
        jobs = [tap.get("job") for tap in receipt.get("taps", ())]
        kind = move.token[0]
        wanted = {"play": "PLAY_CARD", "end": "END_TURN", "drink": "USE_DRINK"}[kind]
        if (not receipt.get("frame") or not jobs or not submitted_action(receipt, wanted)
                or receipt.get("reobserved") or "menu" in receipt or any(not tap.get("frame") for tap in receipt["taps"])
                or any(type(job) is not int or job <= 0 for job in jobs) or len(set(jobs)) != len(jobs)):
            raise ValueError("未确认原动作的派发回执，未推进路线")
        slot = receipt.get("slot")
        if kind == "play" and (before is None or type(slot) is not int or not 0 <= slot < len(before.hand)
                               or receipt.get("card") != before.instances[move.token[1]]):
            raise ValueError("派发回执与本步卡牌实例不符")
        if kind == "drink" and (type(slot) is not int or slot != move.token[1] or not receipt.get("drink")):
            raise ValueError("派发回执与饮料位置不符")
        choices = receipt.get("choices", ())
        if len(choices) != len(move.choices):
            raise ValueError("选牌回执不完整")
        previous = -1
        for result, selection in zip(choices, move.choices, strict=True):
            job = result.get("job_id")
            if (result.get("effect") != selection.effect or type(job) is not int or job not in jobs
                    or tuple(guid for _, guid in result.get("slots", ())) != selection.targets):
                raise ValueError("选牌回执与预期不符")
            index = jobs.index(job)
            tap = receipt["taps"][index]
            phases = ("confirm-move-choice", "confirm-recorded-copy") if selection.targets else ("cancel-move-choice",)
            if index <= previous or tap["frame"] != result.get("frame_id") or tap.get("phase") not in phases:
                raise ValueError("选牌回执与确认步骤不符")
            previous = index

    def _recheck_formation(self):
        self.check()
        recheck_formation(self.battle, self.deck.document, report=self.report)
        self.check()

    def _finish_retry(self):
        if self.cache is not None:
            doc = self.deck.document
            self.cache.finish_sample_challenge(doc["layer"], doc["idol_card_id"], self.run_id)

    def _formation_page(self, image):
        overview = read_formation_overview(self.battle.formation_ocr(image))
        if overview and overview.layer == self.deck.document["layer"]:
            return overview
        return None

    def _challenge(self, phase, **state):
        def ready(image):
            button = self.battle.target("IdolRoadStart", image)
            if button and self._formation_page(image):
                return _center(button)
            return None

        if self.cache is not None:
            self._recheck_formation()
        point = self.battle.poll(ready, "tower-challenge")
        self.check()
        if self.previous is not None:
            raise ValueError("已有任务进度，不能重新入场")
        reserved = None
        if self.cache is not None and phase == "sample":
            limit = getattr(self.battle, "_screen_retry_limit", None)
            if type(limit) is not int or limit <= 1:
                raise ValueError("未授权重试次数，无法开始采样")
            doc = self.deck.document
            reserved = self.cache.start_screen_challenge(
                doc["layer"], doc["idol_card_id"], sample_id=self.run_id, require_new=True)
            if not reserved or reserved.get("sample_id") != self.run_id:
                raise ValueError("无法确认新采样局的预留，未点击")
        try:
            if reserved is not None:
                self.battle.check_screen_retry_budget(sample=True)
            self._save("starting", target_phase=phase, **state)
            self.check()
        except BaseException:
            # No call to click yet. Each release compares the exact snapshot we wrote.
            if self.previous is not None:
                self.store.clear_reviewed((self.deck.id, self.day, VERSION, self.previous))
                self.previous = None
            if reserved is not None:
                self.cache.cancel_sample_start(reserved)
            raise
        # A raised dispatch can still mean Maa accepted the job. Keep both records.
        self.entry_job = confirmed_tower_job(self.battle.click(point, purpose="tower-enter-challenge"))
        self._save(phase, **state)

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
        if waiting:
            self._require_receipt(resume, Move(("end",)))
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
                    self.check()
                    self.store.lock(self.deck, self.day, seed, previous=self.previous)
                    self._save("locked", seed=seed, rows=data)
                    self.report(f"编成 {self.deck.number} 今日种子 {seed} 已保存")
                    return seed, rows
            if len(rows) >= self.engine.turns:
                raise ValueError("未取得唯一种子，保留最后一回合")
            # Persist the intent first. If interrupted, require a later turn
            # before another SKIP so an unacknowledged click cannot be doubled.
            self._save("sample", rows=data, waiting=True)
            self.player.skip(screen)
            self._require_receipt(self.previous, Move(("end",)))
            waiting = True

    def _finish_sample(self, seed, turns_done, *, rebuild):
        destination = "返回编成设置" if rebuild else "同编成再挑战"
        self.report(f"采样结束，从回合菜单选择再挑战，{destination}")
        expected = self.engine.sample_frame(seed, turns_done)
        self.player.wait("核对采样局", expected=[expected])
        self.check()
        self._save("retry", seed=seed)
        receipt = self.battle.retry_from_exam(expected.remaining, rebuild=rebuild, check=self.check)
        self.entry_job = confirmed_tower_job(receipt)
        if rebuild:
            # Wait for the configuration page but never press its challenge button.
            self.battle.poll(self._formation_page, "tower-return-to-formation", duration=35.)
            self.check()
            if self.cache is not None:
                self._recheck_formation()
            self._finish_retry()
            self.store.complete_sample(self.deck, self.day, seed, previous=self.previous)
            self.previous = None
            self.report(f"已返回第 {self.deck.document['layer']} 层编成页，开始离线搜索")
        elif self.cache is not None:
            self.player.wait("核对再挑战开局", expected=[self.engine.open(seed).frame])
            self.check()
            self._finish_retry()

    def _successor(self, before, expected, title):
        # A repeated stale frame can pass a stability test. Use the same visible
        # evidence as Playback.matches, never game-internal ids or action counts.
        screen = self.player.wait(title, expected=[expected])
        if self.player.matches(screen, before) or not self.player.matches(screen, expected):
            raise ValueError("无法从实机画面确认上次操作是否生效，未推进路线")
        return screen

    @staticmethod
    def _visible(frame):
        return (frame.remaining, frame.attribute, frame.score, frame.stamina, frame.block, Counter(frame.hand))

    def _perform(self, seed, route, *, offset=0, in_flight=False, resume_choice=False):
        self.engine.verify(seed, route)
        self.report(f"执行已保存的 {route.score:,} 分路线，共 {len(route.moves)} 步")
        exam = self.engine.open(seed)
        if resume_choice:
            raise ValueError("选择弹窗缺少原派发任务的完整回执，未继续点击")
        if type(offset) is not int or type(in_flight) is not bool or not 0 <= offset < len(route.moves):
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
            if not after.ended and self._visible(after.frame) == self._visible(before):
                raise ValueError("前后可见状态相同，无法确认操作是否生效，未推进路线")
            if in_flight:
                self._require_receipt(self.previous or {}, move, before)
                if after.ended:
                    raise ValueError("最后一步已发出，请核对游戏结算，未重复操作")
                screen = self._successor(before, after.frame, "恢复已发出的操作")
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
            self._require_receipt(self.previous, move, before)
            exam = after
            if not exam.ended:
                screen = self._successor(before, exam.frame, f"第 {index + 1} 步反馈")
                self._save("play", seed=seed, route=snapshot, offset=index + 1, in_flight=False)
        result = self.player.wait("正式局结算", settlement=True)
        if type(result.score) is not int or result.score < 0:
            raise ValueError("无法读取实机终分")
        self._save("settlement", seed=seed, route=snapshot, actual=result.score)
        settlement = Settlement()
        self.check()
        self.battle.settle_hiro_tower(result, settlement)
        self.check()
        if (self.battle.last_settled_layer != self.deck.document["layer"] or type(settlement.stars) is not int
                or not 0 <= settlement.stars <= 3):
            raise ValueError("结算楼层或星级不能确认，请核对实际结果")
        self.store.finish(self.deck, self.day, seed, route, result.score, settlement.stars, previous=self.previous)
        self.previous = None
        self.report(f"第 {self.deck.document['layer']} 层完成，预计 {route.score:,} 分 {route.stars} 星，"
                    f"实机 {result.score:,} 分 {settlement.stars} 星")
        if result.score != route.score:
            raise ValueError("实机终分与路线不一致，已单独记录，请核对后再挑战")

    def run(self, page, resume, plan):
        self.cache = self.battle._screen_attempt_cache
        if self.cache is None or not self.cache.game_created_at:
            raise ValueError("无法确认游戏进程，本次未入场")
        self.store.require_checkpoint(self.deck, self.day, resume)
        if resume is not None:
            if (page != "exam" or resume.get("game") != self.cache.game_created_at
                    or resume.get("objective") != self.options.objective or resume.get("mode") != self.options.mode
                    or not resume.get("run_id")
                    or resume.get("phase") not in ("sample", "locked", "play")):
                raise ValueError("未完成的任务与当前进程、目标或页面不符，已停止")
            self.entry_job = confirmed_tower_job(resume.get("entry_job"))
            self.previous = resume
            self.run_id = resume["run_id"]
        elif page != "formation":
            raise ValueError("当前考试没有可核对的任务记录，未继续操作")
        self.battle.sample_id = self.run_id
        if resume and resume["phase"] in ("sample", "locked"):
            self.battle.check_screen_retry_budget(sample=True)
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
        if phase in ("retry", "settlement"):
            raise ValueError("再挑战进度无法唯一确认，请核对当前游戏页面")
        mode = self.options.mode
        first_sample = mode == "auto" and seed is None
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
        elif phase == "sample" or self.options.relock or first_sample:
            if not self.options.relock and not first_sample:
                raise ValueError("采样尚未结束，请明确选择重新锁种后继续")
            if page == "formation":
                if first_sample:
                    self.report("当前编成首次锁种，将跳过多个回合采样，再用同一编成免费再挑战")
                self._challenge("sample", rows=[], waiting=False)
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
        if seed is None:
            raise ValueError("尚无今日种子，未进入挑战")
        route = plan()
        self.engine.verify(seed, route)
        self.check()
        if self.store.seed(self.deck, self.day) != seed:
            raise ValueError("正式挑战前今日种子发生变化")
        start = dict(seed=seed, route=route.encode(), offset=0, in_flight=False)
        if turns_done is not None:
            self._finish_sample(seed, turns_done, rebuild=False)
        if turns_done is None and page == "formation":
            self._challenge("play", **start)
        else:
            self._save("play", **start)
        self._perform(seed, route)
