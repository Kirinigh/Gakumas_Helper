"""Self-contained SKIP regressions using the shipped pixels, without an input endpoint."""

import json
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from agent.route.hiro_hif_exam import HifMaaExam
from agent.live_decision.idol_road_maa import IdolRoadMaaBattle
from agent.live_decision.hif_upstream_ui import HIF_SKIP_RECOGNITION
from agent.live_decision.live_core.ports import ScreenPort
from agent.live_decision.live_core.actions import ExamActions

BASE = Path(__file__).resolve().parents[1] / 'assets/resource/base'
NODE = 'ProduceRecognitionSkipRound'
TEMPLATES = tuple(f'produce/skip_round{variant}.png' for variant in ('', '_1', '_2', '_plain', '_3'))


def make_frame(name, *, center=(664, 781)):
    image = np.zeros((1280, 720, 3), np.uint8)
    template = cv2.imdecode(np.frombuffer((BASE / 'image' / name).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    h, w = template.shape[:2]
    x, y = center[0] - w // 2, center[1] - h // 2
    image[y:y + h, x:x + w] = template
    return image, template, (x, y, w, h)


def test_skip_override_preserves_the_complete_ordered_maa_definition():
    definition = json.loads((BASE / 'pipeline/ProduceUtils.json').read_bytes())[NODE]['recognition']
    assert definition['type'] == 'TemplateMatch'
    assert definition['param']['roi'] == [590, 720, 130, 120]
    assert tuple(definition['param']['template']) == TEMPLATES
    assert HIF_SKIP_RECOGNITION == dict(recognition=definition['type'], **definition['param'])


@pytest.mark.parametrize('name', TEMPLATES)
def test_skip_pixels_at_native_position_with_badges_and_wrong_turn(name):
    frame, template, box = make_frame(name)
    # A nearby resource badge and card border may coexist with the button.
    frame[760:780, 595:610] = (50, 255, 255)
    frame[825:835, 610:680] = 255

    def recognize(node, image, *, pipeline_override):
        assert node == NODE and pipeline_override == {NODE: HIF_SKIP_RECOGNITION}
        options = pipeline_override[NODE]
        assert name in options['template']
        x, y, w, h = options['roi']
        # Test this one original template independently. The Maa engine owns
        # arbitration between overlapping templates when several match.
        scores = cv2.matchTemplate(image[y:y + h, x:x + w], template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        found = (x + u, y + v, template.shape[1], template.shape[0])
        return SimpleNamespace(hit=score >= .7, best_result=SimpleNamespace(box=found))

    host = object.__new__(IdolRoadMaaBattle)
    host.context = SimpleNamespace(run_recognition=recognize)
    host.remaining_turns = lambda image: 7
    screen = object.__new__(ScreenPort)
    screen.host = host
    assert host.current_skip(frame, 7) == box
    assert host.current_skip(frame, 6) is None
    initial = SimpleNamespace(img=frame, remaining=7)
    assert screen._point(initial, 'skip', initial=initial) == (664, 781)
    for turn in (6, None):
        changed = SimpleNamespace(img=frame, remaining=turn)
        assert screen._point(changed, 'skip', initial=initial) is None
    covered = frame.copy()
    covered[720:840, 590:720] = 160
    assert host.current_skip(covered, 7) is None
    elsewhere, _, _ = make_frame(name, center=(350, 1110))
    assert host.current_skip(elsewhere, 7) is None


def test_visible_skip_under_a_dialog_cannot_be_submitted():
    frame, _, _ = make_frame(TEMPLATES[2])
    frame //= 3
    # The button remains visible through the dim layer above a retirement
    # dialog. Normalized template correlation alone cannot rule this out.
    frame[912:960, 30:690] = (0, 140, 255)
    frame[925:942, 50:145] = 255
    port = object.__new__(ScreenPort)
    port.tap = Mock(side_effect=AssertionError('dialog must preclude dispatch'))
    assert port.dialog_top(frame) == 912
    action = ExamActions(port).skip(frame, (664, 781))
    assert not action.confirmed and action.reason == 'skip-target-unavailable'
    port.tap.assert_not_called()


def test_skip_visibility_does_not_broaden_the_opening_stamina_probe():
    exam = object.__new__(HifMaaExam)
    exam.entry = SimpleNamespace(max_stamina=None)
    exam.session = SimpleNamespace(state=SimpleNamespace(produce={}))
    exam.target = Mock(side_effect=[None, (631, 749, 66, 64)])
    heart, _, _ = make_frame(TEMPLATES[2])
    with pytest.raises(ValueError, match='cultivation_exam_max_stamina_unread'):
        exam._opening_stamina(heart, {'hp': 30})
    assert exam.entry.max_stamina is None
    arrow, _, _ = make_frame(TEMPLATES[-1])
    exam._opening_stamina(arrow, {'hp': 42})
    assert exam.entry.max_stamina == exam.session.state.produce['max_stamina'] == 42
    for call in exam.target.call_args_list:
        assert call.args[0] == NODE
        assert call.args[2] == dict(HIF_SKIP_RECOGNITION, template=[TEMPLATES[-1]])
