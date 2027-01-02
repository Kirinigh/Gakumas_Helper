"""离线验证培育奖励。只替换页面读数、宿主和操作边界，使用本地动作、主表查询和确认框识别。"""

import sqlite3
from types import SimpleNamespace as Obj
from collections import Counter
from unittest.mock import ANY, Mock, call

import pytest

from agent.production import vision, produce
from agent.production.state import catalog
from agent.production.produce import ops
from agent.production.contracts import Action, Decision, Candidate, GameState, ActionKind, ExecutionResult
from agent.production.vision.ocr import Box, Text
from agent.production.loop.errors import ResumeBlocked
from agent.production.devices.base import DeviceError
from agent.production.vision.card_select import CardOption
from agent.production.produce.hif_rewards import RewardPages


def _offer(*ids):
    return dict(options=[dict(slot=i, card_id=key, upgrade=0) for i, key in enumerate(ids)])


def _word(label, x=480, y=1150):
    return Text(label, Box(x - 40, y - 10, x + 40, y + 10))


class _Campaign(RewardPages):
    def __init__(self):
        self.now = 5.0
        self.taps, self.waits, self.frames, self.records = [], [], [], []
        self.s = Obj(state=GameState(), observe=self.observe, recover=Mock(), note=Mock(),
                     record=lambda obs, **data: self.records.append((obs, data)))
        self.rec = Obj(log=Mock())
        self.deciders = Obj(decide=Mock(return_value=Decision(Action.activate_effect(1))), picked_musts=set(), farm_picked=Counter())
        self._note_fallback = Mock()
        self._settings_dialog = Mock(return_value=False)
        self.device = Obj(screenshot=Mock(return_value="offer"), click=lambda *xy: self.taps.append(xy))
        self.words = Mock(return_value=[])
        self.host = Obj(device=self.device, time=Obj(monotonic=lambda: self.now), sleep=self.sleep,
                        screen_texts=self.words, ops=ops, _card_summary=lambda c: c._id, _acquire_overlay=lambda _: None)
        self.options = [CardOption(Box(80 + i*180, 600, 140 + i*180, 700), Obj(_id=key)) for i, key in enumerate("abc")]
        self.cards = Obj(select_card_options=Mock(return_value=self.options), recommended_index=Mock(return_value=0))
        self.extract = Mock(return_value=(_offer("a", "b", "c"), 0.0))
        self.card_ops = Obj(card_select_commit=Mock(return_value=True), pitem_commit=Mock(return_value=True))
        self.exclude = Mock()
        self.read_dialog = Mock()
        self.pouch = Obj(candidates_present=Mock(return_value=[True]*3), custom_names=Mock(return_value=["ロボ（緑）", None, "花ロボ（緑）"]))
        self.settled = 1

    def observe(self, *, scene, img, fields):
        self.frames.append((scene, img, fields))
        if len(self.frames) >= self.settled:
            self.s.state.page.name = scene
            target = "candidates" if scene == "SELECT_CARD" else "pitems"
            self.s.state.page_fields[target] = fields["options"]
        return self.frames[-1]

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds

    def _act(self, commit, action, *, page_before, taps):
        commit()
        return ExecutionResult(action, True, taps=taps, page_before=page_before)

    def _stop(self, page, why, **data):
        raise ResumeBlocked(f"{page} {why}")

    @property
    def last(self):
        return self.records[-1][1]["execution"]


@pytest.fixture
def page(monkeypatch):
    p = _Campaign()
    monkeypatch.setattr(_Campaign, "exclude_failures", 0)
    monkeypatch.setattr(produce, "hif", p.host, raising=False)
    monkeypatch.setattr(produce, "card_ops", p.card_ops, raising=False)
    monkeypatch.setattr(produce, "card_exclude", Obj(exclude_card=p.exclude), raising=False)
    monkeypatch.setattr(vision, "card_select", p.cards, raising=False)
    monkeypatch.setattr(vision, "extract", Obj(extract=p.extract, select_card_options=p.cards.select_card_options), raising=False)
    monkeypatch.setattr(vision, "pitem_custom", p.pouch, raising=False)
    monkeypatch.setattr(vision, "deck", Obj(read_card_dialog=p.read_dialog), raising=False)
    monkeypatch.setattr(vision, "ocr", Obj(screen_texts=p.words))
    monkeypatch.setattr(ops, "fast_acquire", Mock(return_value=True))
    monkeypatch.setattr(ops, "confirm_acquire", Mock(return_value=0))
    return p


def test_best_observation_waits_for_state_then_uses_actual_pick(page):
    page.device.screenshot.side_effect = ["entry", "faint", "clear"]
    page.cards.select_card_options.side_effect = [[], page.options, page.options]
    page.extract.side_effect = [(_offer("a", None, None), 0), (_offer("a", "b", "c"), 0)]
    page.settled = 3
    page.on_select_card()
    assert page.waits == [1.0, .5]
    assert len(page.frames) == 3 and all(img == "clear" for _, img, _ in page.frames)
    assert page.frames[-1][2]["recommended"] == 0
    page.deciders.decide.assert_called_once_with("SELECT_CARD", page.s.state, n_options=3)
    ops.fast_acquire.assert_called_once_with((290, 650))
    ops.confirm_acquire.assert_not_called()
    assert page.last.ok and page.last.taps == [[290, 650]] and page.last.action == Action.activate_effect(1)
    assert page.deciders.picked_musts == {"b"} and page.deciders.farm_picked == {"b": 1}
    assert page.rec.log.call_args.kwargs["choice"] == "b"


@pytest.mark.parametrize("ids,residual", [(("a", None, "c"), True), (("b",), True), ((None, None, None), False), (("a", "d"), False)])
def test_residual_requires_a_known_subset(page, ids, residual):
    page._last_pick = (("a", "b", "c"), page.now)
    page.extract.return_value = _offer(*ids), 0
    page.on_select_card()
    assert page.taps == ([page.RESIDUAL_TAP] if residual else [])
    assert page.deciders.decide.called is not residual


def test_overlay_then_missing_locations_do_not_issue_a_decision(page):
    page.host._acquire_overlay = lambda _: {"name": "楽観的"}
    page.on_select_card()
    assert page.taps == [(12, 12)] and "楽観的" in page.s.recover.call_args.args[1]
    page.host._acquire_overlay = lambda _: None
    page.cards.select_card_options.return_value = []
    page.on_select_card()
    assert page.cards.select_card_options.call_count == 4 and page.s.recover.call_args.args[0] == "missing_fields"
    assert not page.frames and not page.records


def test_invalid_short_offer_only_reobserves_three_times(page):
    page.cards.recommended_index.return_value = None
    page.cards.select_card_options.return_value = page.options[:1]
    page.extract.return_value = _offer("a"), 0
    for _ in range(3):
        page.on_select_card()
    assert page.s.recover.call_count == 3 and not page.records
    with pytest.raises(ResumeBlocked, match="决策没给出可拿"):
        page.on_select_card()
    ops.fast_acquire.assert_not_called()


def test_settings_reopens_fast_path_and_grey_commit_never_counts_as_acquired(page):
    page._settings_dialog.return_value = True
    ops.fast_acquire.side_effect = [False, False, False, True]
    page.card_ops.card_select_commit.return_value = False
    page.on_select_card()
    assert not page.last.ok and "灰" in page.last.error and not page.deciders.picked_musts and not hasattr(page, "_last_pick")
    page.on_select_card()
    assert page.last.ok and page.deciders.farm_picked == {"b": 1}
    page.card_ops.card_select_commit.assert_called_once_with(page.options[1].rect)
    ops.confirm_acquire.assert_called_once_with(3)


def test_submitted_timeout_is_not_a_new_slow_acquire(page):
    ops.fast_acquire.side_effect = TimeoutError("已提交")
    with pytest.raises(TimeoutError):
        page.on_select_card()
    assert not page.records and not page.deciders.picked_musts
    page.card_ops.card_select_commit.assert_not_called()
    page._settings_dialog.assert_not_called()
    ops.confirm_acquire.assert_not_called()


@pytest.mark.parametrize("cancel", [True, False])
def test_cost_takes_priority_over_confirm(page, cancel):
    notice = [_word("→ 再抽選する"), _word("ジュエルを使いますか", 260, 710)]
    if cancel:
        notice.append(_word("キャンセル", 205))
    page.words.side_effect = [[_word("再抽選", 600)], notice]
    decision = Decision(Action(ActionKind.REROLL))
    if cancel:
        assert not page._reroll(None, decision, page.now)
        assert page.taps == [(600, 1150), (205, 1150)] and "ジュエル" in decision.warnings[0]
    else:
        with pytest.raises(ResumeBlocked, match="ジュエル"):
            page._reroll(None, decision, page.now)
        assert page.taps == [(600, 1150)]
    assert not page.records and not page._rerolls_this_page


def test_change_grid_refresh_carries_its_own_page_and_dispatched_taps(page):
    page.s.state.page_fields["rerolls_left"] = 1
    page.words.side_effect = [[_word("再抽選", 120)], [_word("→ 再抽選する")]]
    assert page._reroll("seen", Decision(Action(ActionKind.REROLL)), page.now, page="SKILL_CARD_CHANGE_1", taps=page.taps)
    assert page.last.taps == [page.REROLL_BUTTON, (480, 1150)] and page._rerolls_this_page == 1
    assert page.last.page_before == page.last.page_after == "SKILL_CARD_CHANGE_1"
    assert page.waits == [.8, 1.5]


@pytest.mark.parametrize("left", [None, 0])
def test_no_fixed_refresh_tap_without_a_known_remaining_count(page, left):
    page.s.state.page_fields["rerolls_left"] = left
    assert not page._reroll(None, Decision(Action(ActionKind.REROLL)), page.now)
    assert not page.taps and not page.records


def test_rejected_dispatch_cannot_advance_refresh(page):
    page.s.state.page_fields["rerolls_left"] = 2
    page.device.click = Mock(return_value=Obj(succeeded=False, job_id=7))
    with pytest.raises(DeviceError):
        page._reroll(None, Decision(Action(ActionKind.REROLL)), page.now)
    assert not page.waits and not page.records and not page._rerolls_this_page


def test_refresh_cap_reasks_before_using_lower_ranked_candidate(page):
    page.s.state.page_fields["rerolls_left"] = 1
    page._rerolls_this_page = 5
    page.deciders.decide.side_effect = [
        Decision(Action(ActionKind.REROLL), candidates=[Candidate(Action.activate_effect(0))]), Decision(Action.activate_effect(2)),
    ]
    page.on_select_card()
    assert [c.args[1].page_fields["rerolls_left"] for c in page.deciders.decide.call_args_list] == [1, 0]
    assert page.last.action == Action.activate_effect(2) and not page._rerolls_this_page


@pytest.mark.parametrize("ok", [True, False])
def test_exclude_keeps_its_own_receipt_before_any_replacement(page, ok):
    action = Action.exclude_card(1)
    page.exclude.return_value = ExecutionResult(action, ok=ok)
    page.deciders.decide.return_value = Decision(action)
    page.words.side_effect = [[_word("再抽選")], [_word("決定")]]
    page.on_select_card()
    page.exclude.assert_called_once_with(1, candidates=[(110, 650), (290, 650), (470, 650)], shoot=ANY)
    assert page.records[0][1]["execution"] == page.exclude.return_value
    assert page.last.action.kind is (ActionKind.EXCLUDE_CARD if ok else ActionKind.REROLL)
    assert page.exclude_failures == int(not ok)
    ops.fast_acquire.assert_not_called()


@pytest.mark.parametrize("reroll", [True, False])
def test_exclusion_fallback_reuses_the_last_read_without_reusing_its_receipt(page, reroll):
    from agent.production.loop.session import Session

    seq = iter((70, 71))
    recorded = []
    page.s = Session(Obj(next_seq=seq.__next__, write=recorded.append, save_frame=lambda *_: None),
                     shoot=lambda: pytest.fail("不补拍除去回执"))
    fields = _offer("a", "b", "c") | dict(rerolls_left=int(reroll), excludes_left=1)
    page._read_offer = lambda: ("first", fields, page.options, None, ("a", "b", "c"))
    action = Action.exclude_card(1)
    page.deciders.decide.return_value = Decision(action, candidates=[Candidate(Action.activate_effect(2))])

    def failed(*_, shoot=None, **kwargs):
        take = shoot or page.device.screenshot
        assert [take(), take()] == ["before", "after"]
        return ExecutionResult(action, ok=False, page_before="SELECT_CARD", taps=[[290, 650], [133, 1096]])

    page.exclude.side_effect = failed
    page.device.screenshot.side_effect = ["before", "after", "refresh", "dialog"]
    page.words.side_effect = [[_word("再抽選")], [_word("決定")]]
    page.on_select_card()
    assert [r.seq for r in recorded] == [70, 71]
    first, second = recorded
    assert first.execution.action == action and not first.execution.ok
    assert second.execution.action == (Action(ActionKind.REROLL) if reroll else Action.activate_effect(2))
    assert second.observation.fields == {} and second.state.seq == second.observation.seq
    assert second.state.page_fields["candidates"] == first.state.page_fields["candidates"]
    assert page.s.img == "after"
    assert page.device.screenshot.call_count == (4 if reroll else 2)
    assert not first.events
    assert [e.kind for e in second.events] == (["CARD_REROLL"] if reroll else ["CARD_ACQUIRE"])


def test_previously_failed_exclusions_use_policy_pick_if_no_refresh(page):
    page.exclude_failures = 2
    page.s.state.page_fields["rerolls_left"] = 0
    page.deciders.decide.return_value = Decision(Action.exclude_card(0), candidates=[Candidate(Action.activate_effect(2))])
    page.on_select_card()
    page.exclude.assert_not_called()
    assert page.last.action == Action.activate_effect(2)


@pytest.mark.parametrize("submitted", [True, False])
def test_slow_pick_checks_current_receive_button_after_selection(page, submitted):
    ops.fast_acquire.return_value = False
    ops.confirm_acquire.return_value = 1
    page.card_ops.card_select_commit.return_value = submitted
    page.on_select_card()
    ops.confirm_acquire.assert_called_once_with(3)
    assert page.last.ok and page.deciders.farm_picked == {"b": 1}


def _cells():
    return [dict(card_id=key, name=key.upper(), upgrade=i, rect=(30 + 140*i, 510, 110, 156))
            for i, key in enumerate("abc")]


def test_copy_excludes_all_no_dup_forms_and_uses_original_rect(page, monkeypatch):
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE ProduceCard(id TEXT, noDeckDuplication INTEGER)")
        db.executemany("INSERT INTO ProduceCard VALUES(?, ?)", [("a", 0), ("a", 1), ("b", 0), ("c", 0)])
        master = catalog.Catalog(db)
        monkeypatch.setattr(catalog, "catalog", lambda: master)
        cells = _cells()
        page.read_dialog.side_effect = [dict(cards=cells), dict(selected_card=cells[2]), {}]
        page.words.side_effect = [[_word("コピー", 150, 700), _word("→ コピー", 350)], []]
        page.on_skill_card_copy()
    finally:
        db.close()
    assert page.taps == [(365, 588), (350, 1150)]
    assert page.frames[-1][2] == dict(options=[dict(slot=0, card_id="b", upgrade=1), dict(slot=1, card_id="c", upgrade=2)],
                                      recommended=None, rerolls_left=0, excludes_left=0)
    assert page.last.ok and page.last.page_before == "SKILL_CARD_COPY" and not page.deciders.farm_picked


@pytest.mark.parametrize("copy", [True, False])
def test_no_cards_copy_stops_legend_returns_to_loop(page, copy):
    page.read_dialog.return_value = dict(cards=[])
    if copy:
        with pytest.raises(ResumeBlocked, match="没有能复制"):
            page.on_skill_card_copy()
    else:
        page.on_legend_card_pick()
        assert page.s.recover.call_args.args[0] == "missing_fields"
    assert not page.taps and not page.frames and len(page.waits) == 3


@pytest.mark.parametrize("failure", ["unknown", "wrong", "no_button"])
def test_legend_never_submits_an_unknown_or_wrong_target(page, failure):
    cells = _cells()
    if failure == "unknown":
        cells[1]["card_id"] = None
        page.read_dialog.return_value = dict(cards=cells)
    else:
        selected = cells[0] if failure == "wrong" else cells[1]
        page.read_dialog.side_effect = [dict(cards=cells), dict(selected_card=selected), dict(selected_card=selected)]
    with pytest.raises(ResumeBlocked, match="LEGEND_CARD_PICK"):
        page.on_legend_card_pick()
    assert all(y < 1100 for x, y in page.taps) and not page.records
    assert len(page.taps) == {"unknown": 0, "wrong": 2, "no_button": 1}[failure]


@pytest.mark.parametrize("remaining", ["selected", "button", None])
def test_legend_needs_both_selected_card_and_button_gone(page, remaining):
    cells = _cells()
    page.LEGEND_PICK_WAIT = .5
    page.read_dialog.side_effect = [dict(cards=cells), dict(selected_card=cells[1]),
                                    dict(selected_card=cells[1] if remaining == "selected" else None)]
    page.words.side_effect = [[_word("獲得")], [_word("獲得")] if remaining == "button" else []]
    page.on_legend_card_pick()
    assert page.taps == [(225, 588), (480, 1150)]
    assert page.last.ok is (remaining is None) and page.last.page_before == "LEGEND_CARD_PICK"
    assert page.deciders.picked_musts == ({"b"} if not remaining else set())
    assert page.deciders.farm_picked == ({"b": 1} if not remaining else {})


def test_grid_receipt_includes_selection_retry_but_only_one_confirmation(page):
    cells = _cells()
    page.read_dialog.side_effect = [dict(cards=cells), dict(selected_card=None), dict(selected_card=cells[1]), {}]
    page.words.side_effect = [[_word("獲得")], []]
    page.on_legend_card_pick()
    assert page.last.taps == [[225, 588], [225, 588], [480, 1150]]
    assert page.deciders.farm_picked == {"b": 1}


def test_pouch_name_and_item_commit_failure_take_precedence_over_generic_verification(page):
    page.settled = 3
    page.extract.return_value = {"options": [{"color": "red"}, {"color": "green"}, {"name": "既存", "color": "yellow"}]}, 0
    page.card_ops.pitem_commit.return_value = False
    page.on_select_pitem(None)
    assert len(page.frames) == 3
    assert [row["name"] for row in page.frames[-1][2]["options"]] == ["ポーチ（赤）", "ポーチ（緑）", "既存"]
    page.card_ops.pitem_commit.assert_called_once_with(None, 1)
    assert not page.last.ok and page.last.page_before == "SELECT_PITEM"


@pytest.mark.parametrize("force,title", [(False, "カスタム　後 を 選択"), (False, "カスタムを選択して"), (True, "ノイズ")])
def test_custom_page_waits_for_actual_candidates_and_rereads_wait(page, force, title):
    page.s.state.page_fields["pouch_color"] = "green"
    page.words.return_value = [_word(title)]
    page.pouch.candidates_present.side_effect = [[False, True, True], [True]*3, [True]*3]
    page.extract.return_value = dict(options=[dict(color="red")]), 0
    page.deciders.decide.side_effect = [Decision(Action(ActionKind.WAIT)), Decision(Action.activate_effect(2))]
    page.on_select_pitem(None, custom=force)
    assert not page._is_custom_pitem_title("カスタムPアイテム")
    assert page.waits == [.5, 1.0]
    assert page.pouch.custom_names.call_args_list == [call("offer", "緑")]*2
    choices = page.frames[-1][2]["options"]
    assert choices[1] == dict(name=None, custom=True, slot=1) and choices[2]["name"] == "花ロボ（緑）"
    page.card_ops.pitem_commit.assert_called_once_with(None, 2)
    assert page.last.ok and page.last.action == Action.activate_effect(2)


def test_item_invalid_choice_stops_without_choosing_first_slot(page):
    page.deciders.decide.return_value = Decision(Action.activate_effect(3))
    with pytest.raises(ResumeBlocked, match="重读 3 次"):
        page.on_select_pitem(None)
    assert page.deciders.decide.call_count == 3 and not page.records
    page.card_ops.pitem_commit.assert_not_called()


def _lit_frames(closed, roi):
    import numpy as np

    from agent.production.produce import hif

    sim = _Campaign()
    core = object.__new__(hif.HifCore)
    core.s, core.rec, core.deciders = sim.s, sim.rec, sim.deciders
    core.s.verify = Mock(side_effect=lambda action, **kw: ExecutionResult(action, closed and kw["left_ok"], taps=kw["taps"]))
    before = np.zeros((1280, 720, 3), dtype=np.uint8)
    lit = before.copy()
    x, y, width, height = roi
    lit[y:y + height, x:x + width] = (0, 140, 255)

    def frame():
        return Obj(img=lit if sim.taps and (len(sim.taps) == 1 or not closed) else before)

    def submit(x, y):
        sim.taps.append((x, y))
        return len(sim.taps)

    runtime = Obj(clock=lambda: sim.now, sleep=sim.sleep, checkpoint=lambda: None, device=Obj(tap=submit), screen=Obj(shot=frame))
    return sim, core, runtime


@pytest.mark.parametrize("closed,lingers", [(False, True), (True, False), (True, True)])
def test_bound_offer_reader_and_host_submit_once_even_when_lit_button_lingers(monkeypatch, closed, lingers):
    """实际宿主、任务绑定、字段提取和领取操作。只在内存里模拟牌格、按钮和回执。"""
    from agent.production.master import Card
    from agent.production.vision import extract, card_select
    from agent.production.devices import active
    from agent.production.produce import hif

    sim, core, runtime = _lit_frames(closed, ops.RECEIVE_ROI)
    if lingers:
        core.s.verify.side_effect = lambda action, **kw: ExecutionResult(
            action, False, taps=kw["taps"], page_after="SELECT_CARD")
    options = [CardOption(row.rect, Card(row.card._id, 0, row.card._id.upper())) for row in sim.options]
    read = Mock(return_value=options)
    monkeypatch.setattr(hif, "_acquire_overlay", lambda _: None)
    monkeypatch.setattr(ops, "find_receive", lambda _: None)
    monkeypatch.setattr(card_select, "recommended_flags", lambda *_: [True, False, False])
    # select_card_options 负责当前任务的读数分派，只有默认的底层读数应被替代。
    base = Mock(return_value=[])
    monkeypatch.setattr(card_select, "base_card_options", base)
    monkeypatch.setattr(extract, "_dialog_counter", lambda *_: 0)
    with active.bound(runtime), extract.readers(select_card_options=read):
        core.on_select_card()
    assert read.call_count == 2
    base.assert_not_called()
    assert extract.select_card_options("after") == []
    assert base.call_count == 1 and read.call_count == 2
    assert [o["card_id"] for o in sim.frames[0][2]["options"]] == ["a", "b", "c"]
    assert sim.taps == [(290, 650), ops.RECEIVE_TAP]
    if closed and lingers:
        assert not sim.last.ok and not sim.deciders.farm_picked
        assert core._last_pick[0] == ("a", "b", "c")
        core.s.verify.assert_called_once()
    elif closed:
        assert sim.last.ok and sim.deciders.farm_picked == {"b": 1}
        assert core.s.verify.call_count == 1 and core.s.verify.call_args.kwargs["retries"] == 0
    else:
        assert not sim.last.ok and not sim.deciders.farm_picked
        assert core._last_pick[0] == ("a", "b", "c")
        core.s.verify.assert_called_once()


@pytest.mark.parametrize("closed", [False, True])
def test_hosted_item_uses_two_attempts_only_while_button_is_unchanged(monkeypatch, closed):
    from agent.production.vision import extract
    from agent.production.devices import active
    from agent.production.produce import hif, card_ops

    sim, core, runtime = _lit_frames(closed, card_ops.PITEM_ACQUIRE_BTN)
    monkeypatch.setattr(hif, "screen_texts", lambda _: [])
    monkeypatch.setattr(extract, "extract", lambda *_: (dict(options=[dict(color=k) for k in ("red", "yellow", "green")]), 0))
    with active.bound(runtime):
        core.on_select_pitem(None)
        assert sim.last.ok is closed and sim.last.action == Action.activate_effect(1)
        core.s.verify.assert_called_once()
    assert sim.taps == [card_ops.PITEM_CENTERS[1]] + [ops.center(card_ops.PITEM_ACQUIRE_BTN)] * (1 if closed else 2)
