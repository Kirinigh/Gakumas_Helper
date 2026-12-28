"""Synthetic 2/2 memory panels. No game frames, OCR or controller are used."""
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from agent.route.chinai77_roster import MemorySkills
from agent.route.hif_memory_banner import read_truncated_banner
from agent.route.chinai77_formation import memory_abilities
from agent.route.chinai77_state_master import Rules

HEADER = '試験ごとに、以降1回まで、テストカード'
EFFECT = '使用後、スキルカード使用数追加+1・スキ'
TAIL = 'ルカードを引く'
TEXT = HEADER + EFFECT + TAIL
TRIGGER = 'p_trigger-start_audition-for_hif_memory'
REGULAR = '初期ボーカル上昇+20'


def tracker_for(*banners):
    entries = dict(MemoryAbility=[], ProduceSkill=[], ProduceEffect=[])
    for i, text in enumerate((*banners, REGULAR)):
        sid = f'p_memory_skill-{i}'
        active = text != REGULAR
        entries['MemoryAbility'].append(dict(skillId=sid, level=1, produceGroupIds=['produce_group-003'],
                                             id=f'memory_ability-{i}'))
        entries['ProduceSkill'].append(dict(id=sid, level=1, produceDescriptions=[dict(text=text)],
                                           produceTriggerId1=TRIGGER if active else '', produceEffectId1=str(i)))
        entries['ProduceEffect'].append(dict(id=str(i), produceExamStatusEnchantId=f'enchant-{i}'))
    db = NS(rows=entries.__getitem__, by_id=lambda key, uid: [r for r in entries[key] if r['id'] == uid])
    return Rules(NS(catalog=db))


@pytest.fixture
def sample():
    img = np.full((1280, 720, 3), 244, np.uint8)
    cv2.rectangle(img, (19, 175), (701, 270), (255, 105, 66), 3)
    boxes = [('H.I.F', .99, (25, 169, 71, 193)), (HEADER, .99, (151, 184, 590, 207)),
             ('30', .99, (30, 199, 59, 215)), (EFFECT, .99, (152, 209, 606, 232)),
             (TAIL + '...', .99, (151, 233, 324, 260)), ('もっとみる', .99, (509, 237, 609, 260)),
             (REGULAR, .99, (85, 315, 296, 337)), ('2/2', .99, (324, 513, 394, 551))]
    regular = [dict(text=REGULAR, disabled=False)]

    def parse(rows):
        assert rows == [boxes[6]]
        return regular

    details = dict(ability_truncated=True, ability=TEXT+'...', stats=[dict(active=True, truncated=False)])
    return NS(memory=NS(PANEL_Y=(165, 515), ABILITY_Y=(170, 275), LINE_PITCH_MAX=38),
              picker=NS(read_ability_page=parse), frame=NS(img=img, boxes=boxes), details=details,
              regular=regular, tracker=tracker_for(TEXT))


def read(sample):
    return read_truncated_banner(sample.memory, sample.picker, sample.frame, sample.details, sample.tracker)


@pytest.mark.parametrize('disabled', [False, True])
@pytest.mark.parametrize('cost', [False, True])
@pytest.mark.parametrize('dots', ['...', '…'])
def test_complete_visible_effect_uses_the_run_catalogue_and_preserves_disabled(sample, disabled, cost, dots):
    boxes = sample.frame.boxes
    boxes[4] = (TAIL+dots, *boxes[4][1:])
    if not cost:
        boxes[2] = ('not in panel', .9, (130, 540, 180, 557))
    sample.details['stats'][0]['active'] = not disabled
    sample.regular[0]['disabled'] = disabled
    item = read(sample)
    assert item['ability'] == TEXT and item['ability_truncated'] is True
    assert item['abilities'] == [dict(text=TEXT, disabled=False), dict(text=REGULAR, disabled=disabled)]
    seen = memory_abilities(item, NS(tracker=sample.tracker))
    mapped = MemorySkills(sample.tracker).read(item, seen)
    expected = [dict(id='memory_ability-0', level=1)]
    if not disabled:
        expected.append(dict(id='memory_ability-1', level=1))
    assert mapped == expected


@pytest.mark.parametrize('banners', [
    (), (TEXT, TEXT), (TEXT, TEXT+'追加'), (TEXT+'追加',), (TEXT[:-1],), (TEXT.replace('1回', '2回'),),
    (TEXT.replace('+1', '+2'),), (TEXT.replace('テストカード', '別のカード'),),
])
def test_never_complete_a_partial_effect_or_resolve_ambiguous_prefixes(sample, banners):
    sample.tracker = tracker_for(*banners)
    with pytest.raises(ValueError):
        read(sample)


def test_different_skills_with_same_enchant_are_not_interchangeable(sample):
    sample.tracker = tracker_for(TEXT, TEXT)
    sample.tracker.db.rows('ProduceEffect')[1]['produceExamStatusEnchantId'] = 'enchant-0'
    assert sample.tracker.displayed_memory_ability(TEXT+'...') == TEXT
    with pytest.raises(ValueError):
        read(sample)


@pytest.mark.parametrize('fault', [
    'no_master', 'full_text', 'non_hif', 'missing_marker', 'extra_marker', 'merged_marker',
    'bad_marker', 'wrong_badge', 'unsure', 'repeated', 'spill', 'low_line', 'missing_line',
    'short', 'disabled', 'icon_conflict', 'two_costs', 'body_mismatch', 'dots_missing',
    'inactive_stat', 'truncated_stat', 'zero_stat', 'flat', 'small', 'partial_edge', 'uniform_blue',
])
def test_require_complete_geometry_and_clear_consistent_observations(sample, fault):
    boxes, details, img = sample.frame.boxes, sample.details, sample.frame.img
    if fault == 'no_master':
        sample.tracker = None
    elif fault == 'full_text':
        details['ability_truncated'] = False
    elif fault == 'non_hif':
        sample.tracker.db.rows('MemoryAbility')[0]['produceGroupIds'] = ['produce_group-002']
    elif fault == 'missing_marker':
        boxes.pop(5)
    elif fault == 'extra_marker':
        boxes.append(boxes[5])
    elif fault == 'merged_marker':
        boxes[4] = (TAIL+'...もっとみる', *boxes[4][1:])
    elif fault == 'bad_marker':
        boxes[5] = ('もっとみる', .99, (120, 226, 250, 242))
    elif fault == 'wrong_badge':
        boxes[0] = ('H.L.F', *boxes[0][1:])
    elif fault == 'unsure':
        boxes[4] = (TAIL+'...', .64, boxes[4][2])
    elif fault == 'repeated':
        boxes.append(boxes[1])
    elif fault == 'spill':
        boxes[3] = (EFFECT, .98, (99, 210, 600, 230))
    elif fault == 'low_line':
        boxes[4] = (TAIL+'...', .95, (150, 268, 401, 283))
    elif fault == 'missing_line':
        boxes.pop(4)
    elif fault in ('short', 'disabled', 'dots_missing'):
        replacement = {'short': TAIL[:-1]+'...', 'disabled': TAIL+'発動不可...', 'dots_missing': TAIL}[fault]
        boxes[4] = (replacement, *boxes[4][1:])
        details['ability'] = HEADER+EFFECT+replacement
    elif fault == 'icon_conflict':
        boxes[2] = ('発動不可', *boxes[2][1:])
    elif fault == 'two_costs':
        boxes.append(boxes[2])
    elif fault == 'body_mismatch':
        details['ability'] = TEXT[:-1]+'…'
    elif fault == 'inactive_stat':
        details['stats'][0]['active'] = False
    elif fault == 'truncated_stat':
        details['stats'][0]['truncated'] = True
    elif fault == 'zero_stat':
        details['stats'] = []
    elif fault == 'flat':
        img[:] = 244
    elif fault == 'small':
        sample.frame.img = img[:-1]
    elif fault == 'partial_edge':
        img[165:185] = 244
    elif fault == 'uniform_blue':
        img[:] = (255, 105, 66)
    with pytest.raises(ValueError):
        read(sample)
