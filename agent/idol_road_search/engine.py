"""A single source of Tower rules for sampling, search, replay and live expectations."""

from __future__ import annotations

from typing import NamedTuple
from functools import cache
from dataclasses import dataclass

from . import worker
from .setup import card_name, build_setup

ATTRIBUTES = ("Vo", "Da", "Vi")


def require_seed(seed):
    if type(seed) is not int or not 0 < seed < 2**32:
        raise ValueError("种子超出有效范围")


class Face(NamedTuple):
    card_id: str
    upgrade: int


class Selection(NamedTuple):
    effect: str
    targets: tuple[str, ...]


@dataclass(frozen=True)
class Move:
    token: tuple
    choices: tuple[Selection, ...] = ()

    def encode(self):
        return {"token": list(self.token), "choices": [[choice.effect, list(choice.targets)] for choice in self.choices]}

    @classmethod
    def decode(cls, data):
        return cls(tuple(data["token"]), tuple(Selection(effect, tuple(guids)) for effect, guids in data["choices"]))


@dataclass(frozen=True)
class Frame:
    turn: int
    remaining: int
    attribute: str
    hand: tuple[Face, ...]
    instances: tuple[str, ...]
    score: int
    stamina: int
    block: int
    review: int
    aggressive: int
    actions: int


@dataclass(frozen=True)
class Route:
    score: int
    stars: int
    moves: tuple[Move, ...]

    def rank(self, objective):
        return (self.stars if objective == "stars" else 0, self.score)

    def encode(self):
        return {"score": self.score, "stars": self.stars, "moves": [move.encode() for move in self.moves]}

    @classmethod
    def decode(cls, data):
        if (type(data["score"]) is not int or data["score"] < 0 or type(data["stars"]) is not int
                or not 0 <= data["stars"] <= 3 or not isinstance(data["moves"], list) or not data["moves"]):
            raise ValueError("存档路线的分数、星级或动作无效")
        moves = tuple(Move.decode(row) for row in data["moves"])
        for move in moves:
            action_index(move.token)
        return cls(data["score"], data["stars"], moves)


def action_index(token):
    if token == ("end",):
        return -1
    if len(token) != 2 or type(token[1]) is not int or not 0 <= token[1] < 64:
        raise ValueError("出牌参数无效")
    if token[0] == "play":
        return token[1]
    if token[0] == "drink":
        return -2 - token[1]
    raise ValueError("未知出牌操作")


def action_token(action):
    if type(action) is not int or not -65 <= action < 64:
        raise ValueError("引擎动作编号超出范围")
    if action == -1:
        return ("end",)
    if action < -1:
        return "drink", -2 - action
    return "play", action


@cache
def _effect_info(effect):
    # The Maa choice recognizer uses the numeric codes from the shared catalog.
    from hiro.search.exam_env import _master

    row = _master().effect(effect)
    return row["effectType"], row["movePositionType"]


def _menu(data):
    effect = data["effect"]
    kind, destination = _effect_info(effect)
    if kind not in (9, 11, 21, 24, 30, 156, 187):
        raise ValueError(f"当前界面不支持选择效果 {effect}")
    options = tuple((guid, cid, grade, zone) for guid, cid, grade, zone, *_ in data["cards"])
    return effect, kind, destination, data["minimum"], data["maximum"], options


@dataclass(frozen=True)
class Position:
    seed: int
    index: int
    frame: Frame
    ended: bool
    hand: dict[str, tuple]

    @classmethod
    def decode(cls, seed, index, data):
        if type(data["attribute"]) is not int or not 1 <= data["attribute"] <= len(ATTRIBUTES):
            raise ValueError("复演回合属性无效")
        hand = {guid: tuple(values) for guid, *values in data["hand"]}
        if len(hand) != len(data["hand"]):
            raise ValueError("复演手牌实例编号重复")
        frame = Frame(data["turn"], data["remaining"], ATTRIBUTES[data["attribute"] - 1],
                      tuple(Face(*values[:2]) for values in hand.values()), tuple(hand),
                      data["score"], data["stamina"], data["block"], data["review"],
                      data["aggressive"], data["plays"])
        return cls(seed, index, frame, data["ended"], hand)

    @property
    def score(self):
        return self.frame.score

    @property
    def current_turn(self):
        return self.frame.turn

    @property
    def remain_turn(self):
        return self.frame.remaining


@dataclass(frozen=True)
class Trace:
    positions: tuple[Position, ...]
    moves: tuple[Move, ...]
    menus: tuple[tuple, ...]
    commands: tuple[dict, ...]
    stars: int

    @classmethod
    def decode(cls, seed, actions, response):
        positions = tuple(Position.decode(seed, index, data) for index, data in enumerate(response["frames"]))
        if len(positions) != len(actions) + 1 or len(response["menus"]) != len(actions):
            raise ValueError("引擎返回的路线长度异常")
        commands = []
        moves = []
        menus = []
        for action, prompts in zip(actions, response["menus"], strict=True):
            choices = tuple(Selection(prompt["effect"], tuple(prompt["targets"])) for prompt in prompts)
            moves.append(Move(action_token(action), choices))
            menus.append(tuple(_menu(prompt) for prompt in prompts))
            commands.append(dict(action=action, selects=[prompt["slots"] for prompt in prompts]))
        return cls(positions, tuple(moves), tuple(menus), tuple(commands), response["stars"])

    def route(self):
        last = self.positions[-1]
        if not last.ended:
            raise ValueError("路线尚未正常结算")
        return Route(last.score, self.stars, self.moves)


class TowerEngine:
    """gakumas-engine is the only simulator used by the high-score task.

    The subprocess executes a complete line, including Select prompts. Keeping
    the immutable frames in memory avoids subprocess work between live clicks.
    """

    def __init__(self, document):
        self.document = document
        self.setup, self.initial = build_setup(document)
        self.turns = sum(self.setup["counts"]) + 3
        self.counts = self.setup["counts"]
        self.order = self.setup["order"]
        self.npc_draws = self.setup["npc_draws"]
        self.faces = tuple(Face(c["id"], c["upgradeCount"]) for c in self.setup["opening"]["deck"])
        self.trace: Trace | None = None

    def name(self, face):
        return card_name(face)

    def _load(self, seed, commands, *, skip=False):
        require_seed(seed)
        if skip:
            response = worker.request("skip", self.setup, seed)
            actions = [-1] * len(response["menus"])
        else:
            response = worker.request("replay", self.setup, seed, moves=commands)
            actions = [item["action"] for item in commands]
        trace = Trace.decode(seed, actions, response)
        self.trace = trace
        return trace

    def from_commands(self, seed, commands):
        return self._load(seed, commands).route()

    def sample_frame(self, seed, turns_done):
        """Replay only the observed skips, leaving the planned route in memory."""
        if type(turns_done) is not int or not 0 <= turns_done < self.turns:
            raise ValueError("已保存的采样回合无效")
        commands = [dict(action=-1) for _ in range(turns_done)]
        response = worker.request("replay", self.setup, seed, moves=commands)
        position = Trace.decode(seed, [-1] * turns_done, response).positions[-1]
        if position.ended or position.current_turn != turns_done + 1:
            raise ValueError("采样局已结束或回合不符")
        return position.frame

    def open(self, seed):
        if self.trace is None or self.trace.positions[0].seed != seed:
            self._load(seed, [])
        return self.trace.positions[0]

    def advance(self, before, move):
        trace = self.trace
        index = before.index
        if trace is None or index >= len(trace.positions) or trace.positions[index] != before:
            raise ValueError("当前局面与复演进度不符")
        if index >= len(trace.moves) or trace.moves[index] != move:
            if move != Move(("end",)) or any(step != move for step in trace.moves[:index]):
                raise ValueError("当前操作不在已验证路线中")
            trace = self._load(before.seed, [], skip=True)
            if index >= len(trace.moves) or trace.positions[index] != before or trace.moves[index] != move:
                raise ValueError("无法按采样进度跳过当前回合")
        return trace.positions[index + 1], trace.menus[index]

    def finish(self, exam, moves):
        if self.trace is None or self.trace.positions[-1] != exam or self.trace.moves != tuple(moves):
            raise ValueError("结算步骤与已复演的路线不一致")
        return self.trace.route()

    def verify(self, seed, route):
        trace = self.trace
        if trace is None or trace.positions[0].seed != seed or trace.moves != route.moves:
            commands = [dict(action=action_index(step.token), targets=[pick.targets for pick in step.choices])
                        for step in route.moves]
            trace = self._load(seed, commands)
        if trace.route() != route:
            raise ValueError("路线中的选择、分数或星级与存档不符")
        return trace.commands

    def confirm_candidates(self, candidates, observations, check):
        result = worker.request("confirm", self.setup, 0, candidates=candidates, observations=observations, check=check)
        return result["matches"]
