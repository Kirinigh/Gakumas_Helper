"""Synthetic campaign receipts. No model, game or local master required."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent.route.hif_history import project, final_scores, selection_gain, tracked_history
from agent.route.chinai77_state import ChinaiState
from agent.route.chinai77_state_master import IDOL, MAIN, SELECTION


def tracker(*, idol=IDOL, history=True):
    t = ChinaiState(SimpleNamespace(catalog=None), idol=idol, history=history)
    t.thresholds = {(SELECTION, "Audition" + phase): 2 for phase in ("Mid1", "Mid2", "Final")}
    t.thresholds.update({(MAIN, "AuditionMid1"): 3, (MAIN, "AuditionFinal"): 1})
    return t


def qualify(t):
    t.update(star_permil=500)
    # A displayed rank need not be on the smaller scale of the model.
    t.note_exam("qualify-1", score=3000, rank=7)
    t.note_exam("qualify-2", score=150000, rank=1)
    t.note_exam("qualify-3", score=400000, rank=None)


@pytest.mark.parametrize("phase,score,bonus,expected", [
    ("mid1", 0, 0, 0), ("mid1", 1, 500, 1), ("mid1", 3000, 500, 30),
    ("mid1", 3001, 0, 21), ("mid1", 7000, 500, 48), ("mid1", 15000, 500, 60),
    ("mid2", 30000, 500, 82), ("mid2", 70000, 0, 88), ("mid2", 150001, 500, 165),
    ("final", 100000, 0, 55), ("final", 200000, 0, 88), ("final", 400000, 500, 165),
])
def test_star_rounding_and_caps(phase, score, bonus, expected):
    assert selection_gain(phase, score, bonus) == expected


def test_missing_bonus_retry_and_duplicate_receipts():
    t = tracker()
    t.note_exam("qualify-1", score=None, rank=None, failed=True)
    assert not t.export_state()["exams"]
    with pytest.raises(ValueError, match="star_permil"):
        t.note_exam("qualify-1", score=3000, rank=1)
    with pytest.raises(ValueError, match="out-of-order"):
        t.note_exam("qualify-2", score=40000, rank=2, star_gain=25)
    t.note_exam("qualify-1", score=3000, rank=1, star_gain=30)
    before = t.export_state()
    assert before["exams"]["qualify-1"]["star_source"] == "observed"
    t.note_exam("qualify-1", score=3000, rank=1)
    with pytest.raises(ValueError, match="conflicting"):
        t.note_exam("qualify-1", score=3001, rank=1, star_gain=30)
    with pytest.raises(ValueError, match="failure"):
        t.note_exam("qualify-1", score=None, rank=None, failed=True)
    assert t.export_state() == before


@pytest.mark.parametrize("kwargs", [
    dict(score=True, rank=2), dict(score=400, rank=False), dict(score=400, rank=None),
    dict(score=400, rank=1, failed=1), dict(score=400, rank=1, star_gain=True),
])
def test_unknown_inputs_do_not_enter_history(kwargs):
    t = tracker()
    t.update(star_permil=500)
    with pytest.raises(ValueError):
        t.note_exam("qualify-1", **kwargs)
    assert t.export_state()["exams"] == {}


def test_confirm_star_does_not_silently_change_a_prior_observation():
    t = tracker()
    t.update(star_permil=500)
    t.note_exam("qualify-1", score=3000, rank=2)
    assert t.export_state()["exams"]["qualify-1"]["star_source"] == "calculated"
    with pytest.raises(ValueError, match="conflicts"):
        t.note_exam("qualify-1", score=3000, rank=2, star_gain=31)
    t.note_exam("qualify-1", score=3000, rank=2, star_gain=30)
    assert t.export_state()["exams"]["qualify-1"]["star_source"] == "observed"


def test_two_segments_and_round_increment_recovery():
    t = tracker()
    qualify(t)
    t.begin_trace()
    saved = json.loads(json.dumps(t.export_state()))
    t = tracker()
    t.restore_state(saved)
    # 5 is not a possible floor(1.2 * integer) ranking increment.
    with pytest.raises(ValueError, match="increment"):
        t.note_exam("r1", score=5, rank=2, drinks=["a"])
    assert t.export_state() == saved
    t.note_exam("r1", score=1200, rank=2, drinks=["a"])
    t.update(drinks=["b"])
    t.note_exam("r1", score=1200, rank=2, drinks=["a"])
    assert t.export_state()["facts"]["drinks"] == ["b"]
    t.note_exam("r2", score=2450, rank=None)
    final = t.export_state()
    assert final["exams"]["r1"] == dict(score=1000, rank=2, threshold=3, ranking_points=1200)
    assert final["exams"]["r2"]["score"] == 2450
    t.restore_state(json.loads(json.dumps(final)))
    assert t.export_state() == final


@pytest.mark.parametrize("mutation", [
    lambda d: d["exams"].pop("qualify-1"),
    lambda d: d["exams"]["qualify-2"].update(star_gain=1),
    lambda d: d["exams"]["qualify-3"].update(seed=0),
    lambda d: d["exams"]["qualify-3"].update(score=True),
    lambda d: d["exams"]["r1"].update(score=1200),
    lambda d: d["facts"].update(star_permil=1500),
    lambda d: d.update(idol="i_card-other"),
])
def test_reject_mixed_or_corrupt_history(mutation):
    t = tracker()
    qualify(t)
    t.note_exam("r1", score=1200, rank=1)
    saved = t.export_state()
    mutation(saved)
    fresh = tracker()
    with pytest.raises(ValueError):
        fresh.restore_state(saved)
    assert not fresh.export_state()["exams"]


def test_legacy_record_stays_separate():
    old = tracker(history=False)
    qualify(old)
    old.note_exam("r1", score=1200, rank=1)
    saved = old.export_state()
    assert saved["revision"] == 1
    assert set(saved["exams"]) == {"qualify-1", "qualify-2", "r1"}
    assert saved["exams"]["r1"]["score"] == 1200
    assert "star_gain" not in saved["exams"]["qualify-1"]
    with pytest.raises(ValueError):
        tracker().restore_state(saved)
    with pytest.raises(ValueError):
        old.restore_state(tracker().export_state())


def test_formation_idol_is_instance_local():
    catalog = SimpleNamespace(by_id=lambda table, key: [dict(id=key)])
    master = SimpleNamespace(catalog=catalog)
    t = ChinaiState(master, idol="i_card-alternate", history=True)
    assert t.idol["id"] == t.idol_id == t.export_state()["idol"] == "i_card-alternate"
    assert ChinaiState(master).idol["id"] == IDOL
    with pytest.raises(ValueError, match="formation idol"):
        t.bind_formation(dict(idol=dict(id=IDOL)))
    t.bind_formation(dict(idol=dict(id=t.idol_id)))
    assert t.export_state()["bound"]


def test_public_cross_segment_rows_are_detached_and_filtered():
    t = tracker()
    qualify(t)
    passed = t.export_state()["exams"]
    results = {key: dict(passed[f"qualify-{i}"], seed=42, after_base={"hidden": True})
               for i, key in enumerate(("mid1", "mid2", "final"), 1)}
    state = dict(produce_id=MAIN, step=8, formation={"opaque": True},
                 queue=[dict(t="interval", after=[1]), dict(t="exam")], seed=17,
                 auditions=dict(mid1=dict(score=1000, rank=2, threshold=3, seed=9)),
                 selection_auditions=results, log=[dict(kind="gain", step=4, src="a", text="b", seed=22),
                                                dict(kind="card", step=9, card="c")])
    public = project("interval", state)
    assert public["auditions"] == dict(mid1=dict(score=1000, rank=2, threshold=3))
    assert public["selection_auditions"] == {k: passed[f"qualify-{i}"] for i, k in enumerate(results, 1)}
    assert set(public) == {"auditions", "selection_auditions"}
    assert "seed" not in json.dumps(public) and "formation" not in public
    public["selection_auditions"]["mid1"]["score"] = 0
    assert state["selection_auditions"]["mid1"]["score"] == 3000
    with pytest.raises(ValueError, match="final"):
        bad = deepcopy(state)
        del bad["selection_auditions"]["final"]
        project("interval", bad)


def test_future_qualifier_is_never_in_a_menu():
    rec = dict(score=3000, rank=1, threshold=2, star_gain=30)
    state = dict(step=7, auditions=dict(mid1=rec, mid2=rec))
    assert project("selection", state)["auditions"] == {"mid1": rec}
    assert not project("selection", dict(state, step=1))["auditions"]
    with pytest.raises(ValueError, match="final"):
        project("selection", dict(state, step=20))


def test_host_refuses_stale_pages_and_missing_intermission_receipt():
    t = tracker()
    qualify(t)
    exams = t.export_state()["exams"]
    with pytest.raises(ValueError, match="precedes"):
        tracked_history(exams, "selection", 13)
    with pytest.raises(ValueError, match="mid1"):
        tracked_history(exams, "interval", 8)
    done = tracked_history(exams, "selection", 20)["auditions"]
    main = tracked_history(exams, "main", 1)
    assert main == dict(selection_auditions=done, auditions={})
    t.note_exam("r1", score=1200, rank=3)
    exams = t.export_state()["exams"]
    with pytest.raises(ValueError, match="precedes"):
        tracked_history(exams, "main", 2)
    interval = tracked_history(exams, "interval", 8)
    assert interval["selection_auditions"] == done
    assert interval["auditions"]["mid1"] == dict(score=1000, rank=3, threshold=3)
    t.note_exam("r2", score=1700, rank=1)
    with pytest.raises(ValueError, match="precedes"):
        tracked_history(t.export_state()["exams"], "interval", 8)


def test_discard_receipt_does_not_grant_a_drink_or_a_card():
    t = tracker()
    t.update(wappen=5, drinks=["a", "b", "c"])
    t._events([dict(kind="DRINK_DISCARD", seq=1, origin="action", confirmed=True,
                    args=dict(discard=[0], index=0, drink_id="a"))])
    assert t.export_state()["facts"] == dict(wappen=5, drinks=["a", "b", "c"])


def test_ranking_is_weighted_once_and_estimate_is_optional():
    assert final_scores('r1', 275955) == dict(raw_score=229963, raw_source='inverted_exact',
        ranking_points=275955, model_estimate=None, raw_minus_estimate=None)
    assert final_scores('r2', 324316, 324310)['raw_minus_estimate'] == 6
    assert final_scores('r1', 5)['raw_score'] is None
    for raw in range(500):
        assert final_scores('r1', raw * 6 // 5)['raw_score'] == raw
    for invalid in (None, False, -1):
        with pytest.raises(ValueError):
            final_scores('r2', invalid)
