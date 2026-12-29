from types import SimpleNamespace
from collections import Counter
from unittest.mock import Mock

import numpy as np
import pytest

from agent.live_decision import cultivation_maa_exam as cultivation
from agent.live_decision.idol_road_native import LessonDrawInventory
from agent.live_decision.high_score.contracts import PlanType
from agent.live_decision.high_score.tower_gnrpa import load_native_tower


@pytest.mark.parametrize(('remaining', 'turn', 'horizon', 'condition', 'icon', 'verified'), [
    (4, 8, '2ターン後', '変更回数3↓', True, True),
    (4, 7, '2ターン後', '変更回数3↓', True, False),
    (4, 8, '1ターン後', '変更回数3↓', True, False),
    (4, 8, '2ターン後', '変更回数4↓', True, False),
    (4, 8, '2ターン後', '変更回数3↑', True, False),
    (4, 8, '2ターン後', '変更回数3↓', False, False),
])
def test_late_hard_forecast_needs_exact_future_master_row(remaining, turn, horizon, condition, icon, verified):
    load_native_tower()
    from agent.production.search.exam_env import _master

    battle = object.__new__(cultivation.CultivationMaaExam)
    battle.entry = SimpleNamespace(produce='produce-003')
    battle.loadout = SimpleNamespace(idol=SimpleNamespace(plan=PlanType.ANOMALY))
    battle.label = 'hajime-lesson-da-hard'
    battle.timeline = dict.fromkeys(range(1, 12))
    battle.native_rules = SimpleNamespace(master=_master())
    battle.ocr = lambda _, roi: [SimpleNamespace(score=.99, text=horizon if roi[1] == 142 else condition)]
    battle._hajime_hard_forecast_icon = Mock(return_value=icon)

    found = battle._hajime_hard_forecast(np.zeros((1280, 720, 3), np.uint8), remaining, turn)

    if not verified:
        assert found is None
    else:
        assert found == (10, {
            'id': 'p_exam_gimmick-produce-002-exam_concentration_01-lesson_hard-after_mid',
            'produceExamEffectId': 'e_effect-exam_stamina_reduce_fix-0001',
            'fieldStatusType': 48,
            'fieldStatusValue': 4,
            'fieldStatusCheckType': 1,
            'fieldStatusProduceCardSearchId': '',
        })


def test_forecast_without_bound_lesson_label_is_optional():
    battle = object.__new__(cultivation.CultivationMaaExam)
    assert battle._hajime_hard_forecast(None, 4, 8) is None


@pytest.mark.parametrize(('new_frame', 'second_forecast', 'attested'), [
    ('after-2', (10, {'id': 'fixed-rule'}), True),
    ('after-1', (10, {'id': 'fixed-rule'}), False),
    ('after-2', (11, {'id': 'other-rule'}), False),
    ('after-2', None, False),
])
def test_lesson_recovery_attaches_only_matching_independent_forecasts(new_frame, second_forecast, attested):
    forecast = (10, {'id': 'fixed-rule'})
    inventory = LessonDrawInventory(Counter(), Counter(), {}, zones={'hand': ()})
    initial = SimpleNamespace(observation=SimpleNamespace(frame_id='after-1', turns=4))
    next_view = SimpleNamespace(observation=SimpleNamespace(frame_id=new_frame, turns=4))
    request = SimpleNamespace(state=SimpleNamespace(turn=7))
    battle = SimpleNamespace(
        inspect_confirmed_lesson_growth=Mock(return_value=None),
        _inspect_lesson_draw_inventory=Mock(return_value=inventory),
        _hajime_hard_forecast=Mock(side_effect=(forecast, second_forecast)),
        _same_growth_inspection_screen=Mock(return_value=True),
        capture=Mock(return_value='next'),
        observe_live=Mock(return_value=next_view),
        observe_native_successor=Mock(return_value='verified'),
    )

    result = cultivation.CultivationMaaExam.reconcile_confirmed_lesson(
        battle, request, 'action', 'initial', initial, SimpleNamespace(turns=5), {'confirmed': 42})

    assert result == 'verified'
    args = battle.observe_native_successor.call_args.kwargs
    assert args['draw_inventory'].future_gimmick == (forecast if attested else None)
    assert args['confirmed'] is True
