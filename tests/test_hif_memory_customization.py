"""Same-frame evidence for an unmodified memory with green illustration details."""
from types import SimpleNamespace as NS
from dataclasses import replace

import cv2
import numpy as np
import pytest
from produce_action_stub import stub_services

from agent.route import chinai77_formation as formation


@pytest.fixture
def sample(monkeypatch, tmp_path):
    y, x = np.indices((148, 148))
    crop = np.stack([100+x//2, 130+y//2, 160+x//2], axis=-1).astype('uint8')
    for i in range(54, 95, 6):
        cv2.line(crop, (i, 94), (i+2, 125), (85, 185, 48), 1)
    template = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
    archive = tmp_path / 'archive.npz'
    np.savez(archive, names=['target', 'other'], imgs=[template, 255-template])
    modules = {
        'vision.prebuilt_card_art': NS(render_archive=lambda: archive),
        'vision.memory_icons': NS(card_key=lambda cid: 'act-2_100' if cid == 'id' else None),
    }
    stub_services(monkeypatch, modules)
    icon = dict(asset='target', card='act-2_100', known=True, method='render')
    boxes = [('センスのみ', .95, (248, 270, 370, 293)), ('集中消費3', .99, (252, 320, 340, 348)),
             ('★', .35, (224, 360, 240, 380)), ('元気+9', .98, (290, 358, 390, 384)),
             ('レッスン中1回', .98, (200, 463, 450, 489))]
    resolver = object.__new__(formation.MemoryBranches)
    resolver.ambiguous = set()
    resolver.mapping = {'id': (12, {'key': 'choice'})}
    resolver.catalog = NS(skill_card_title=lambda number: '対象+',
                          has_complete_skill_card_effect_view=lambda number, text: True,
                          resolve_effective_customizations_unconstrained=lambda number, text: {})
    body = dict(produceDescriptions=[dict(text='集中消費3元気+9レッスン中1回')])
    resolver.tracker = NS(cards={('id', 1): (2, ('choice',))}, _by_id=lambda *a, **kw: body)
    return NS(crop=crop, icon=icon, boxes=boxes, resolver=resolver, card=dict(card_id='id', upgrade=1),
              effect=[row[0] for row in boxes], source=modules['vision.prebuilt_card_art'])


def evidence(data):
    return formation.unbadged_effect(data.crop, data.icon, data.boxes)


def test_complete_unchanged_effect_and_same_art_are_both_required(sample):
    proof = evidence(sample)
    assert proof is not None
    assert proof.printed == '集中消費3元気+9レッスン中1回'
    assert sample.resolver.verified_unbadged(sample.card, sample.effect, proof)


@pytest.mark.parametrize('fault', [
    'other', 'weak', 'art_only', 'no_archive', 'empty', 'unknown', 'solid_badge', 'covered',
    'inline_digit', 'detached_star', 'weak_line', 'cropped',
])
def test_visual_and_text_conflicts_do_not_erase_customization(sample, fault):
    if fault == 'other':
        sample.icon['asset'] = 'other'
    elif fault == 'weak':
        sample.icon['known'] = False
    elif fault == 'art_only':
        sample.icon['method'] = 'art'
    elif fault == 'no_archive':
        sample.source.render_archive = lambda: None
    elif fault == 'empty':
        sample.boxes = []
    elif fault == 'unknown':
        sample.icon['asset'] = 'absent'
    elif fault == 'solid_badge':
        cv2.circle(sample.crop, (73, 111), 13, (74, 187, 31), -1)
        cv2.putText(sample.crop, '2', (68, 116), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 2)
    elif fault == 'covered':
        sample.crop[95:123, 59:89] = 134
    elif fault == 'inline_digit':
        sample.boxes[2] = ('1', .35, (374, 360, 391, 381))
    elif fault == 'detached_star':
        sample.boxes[2] = ('★', .35, (226, 398, 240, 417))
    elif fault == 'weak_line':
        sample.boxes[1] = ('集中消費3', .38, (252, 320, 340, 348))
    else:
        sample.crop = sample.crop[:120]
    assert evidence(sample) is None


@pytest.mark.parametrize('fault', [
    'raw', 'different', 'changed_effect', 'missing_line', 'form', 'cap', 'unmapped', 'ambiguous',
    'positive', 'raw_positive', 'partial',
])
def test_exact_zero_requires_agreement_with_both_catalogs(sample, fault):
    proof = evidence(sample)
    resolver = sample.resolver
    if fault == 'raw':
        proof = dict(key=proof.key, lines=proof.lines, printed=proof.printed)
    elif fault == 'different':
        proof = replace(proof, key='act-2_101')
    elif fault == 'changed_effect':
        sample.effect[1] = '集中消費2'
    elif fault == 'missing_line':
        proof = replace(proof, printed=proof.printed.removesuffix('レッスン中1回'))
    elif fault == 'form':
        sample.card['upgrade'] = 0
    elif fault == 'cap':
        resolver.tracker.cards['id', 1] = (1, ('choice',))
    elif fault == 'unmapped':
        resolver.tracker.cards['id', 1] = (2, ('choice', 'extra'))
    elif fault == 'ambiguous':
        resolver.ambiguous.add('key')
    elif fault == 'positive':
        resolver.catalog.resolve_effective_customizations_unconstrained = lambda *_: {'key': 1}
    elif fault == 'raw_positive':
        resolver.catalog.resolve_effective_customizations_unconstrained = lambda _, text: {'key': 1} if '★' in text else {}
    else:
        resolver.catalog.has_complete_skill_card_effect_view = lambda *_: False
    assert not resolver.verified_unbadged(sample.card, sample.effect, proof)
