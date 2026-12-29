"""Controlled P-item renderings. These exercise the readers, not live acceptance."""

import json
import zipfile
from types import SimpleNamespace
from dataclasses import replace

import cv2
import numpy as np
import pytest

from agent.live_decision import item_hud as hud
from agent.live_decision import idol_road_formation as formation
from agent.live_decision import cultivation_maa_exam as cultivation
from agent.live_decision.idol_road_maa import _data
from agent.p_item_recognition.identity import PLAN_ITEM_IDS, stage_item_forms, stage_item_aliases
from agent.live_decision.high_score.contracts import PlanType

ICONS = _data('hif_item_icons')
ITEMS = _data('p_items.csv')


def render(art, size, background):
    path = ICONS / 'official-art' / f'img_general_pitem_{art}.webp'
    pixels = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    tile = cv2.resize(pixels, (size, size), interpolation=cv2.INTER_AREA)
    alpha = tile[:, :, 3:4].astype(np.float32) / 255
    return np.rint(tile[:, :, :3] * alpha + background * (1 - alpha)).astype(np.uint8)


def memory(art, plus=False):
    frame = np.full((1280, 720, 3), 220, np.uint8)
    frame[600:644, 116:160] = render(art, 44, 255)
    if plus:
        frame[594:597, 149:162] = (0, 0, 255)
        frame[591:600, 154:157] = (0, 0, 255)
    return frame


def read_memory(frame, plan):
    metadata = formation.formation_item_metadata(ITEMS)
    return formation.read_formation_items(frame, ICONS, metadata, plan, fixed_items=())


def test_arena_artwork_extends_memory_slots_without_replacing_original_gallery_or_grade():
    from agent.p_item_recognition import PItemRenderedReferenceGallery
    from agent.p_item_recognition.preprocess import P_ITEM_ART_BOX

    root = ICONS.parent.parent / 'resource/base/model/embedding/p_item_reference'
    source = PItemRenderedReferenceGallery.load(root)
    references = dict(zip(source.p_item_ids, source.rendered_bgr, strict=True))
    _, old = hud.load_hud_references(ICONS, frozenset(), (44,))
    added, art = formation._arena_memory_items(ICONS)
    assert not old.keys() & art.keys()
    # A future HUD update may own some or all of the currently missing pairs.
    hud_ids = {key for group in old.values() for key in group}
    added_ids = {str(row['business_id']) for row in added}
    assert not hud_ids & added_ids
    for plain in (520, 522, 526, 528, 530, 534, 536):
        assert {str(plain), str(plain + 1)} <= hud_ids | added_ids
    left, top, right, bottom = P_ITEM_ART_BOX
    # This earlier pair exists even in the original, pre-projection master.
    # Use the raw arena crop, not the mask prepared for the Tower matcher.
    for n, grade in ((520, 0), (521, 1)):
        frame = np.full((1280, 720, 3), 220, np.uint8)
        frame[600:644, 116:160] = cv2.resize(references[n][top:bottom, left:right], (44, 44), interpolation=cv2.INTER_AREA)
        if grade:
            frame[594:597, 149:162] = (0, 0, 255)
            frame[591:600, 154:157] = (0, 0, 255)
        assert read_memory(frame, PlanType.SENSE) == (f'pitem_01-3-394-{grade}',)
        with pytest.raises(ValueError, match='formation_item_icon_unread'):
            read_memory(frame, PlanType.LOGIC)
    frame[591:603, 151:166] = 220
    frame[594:596, 154:157] = (0, 0, 255)
    with pytest.raises(ValueError, match='formation_item_identity_unread'):
        read_memory(frame, PlanType.SENSE)


@pytest.mark.parametrize(('plan', 'art', 'plain'), [
    (PlanType.SENSE, '1-015', 120), (PlanType.SENSE, '1-018', 128), (PlanType.SENSE, '1-022', 304),
    (PlanType.LOGIC, '1-013', 116), (PlanType.LOGIC, '1-014', 118), (PlanType.LOGIC, '1-016', 152),
    (PlanType.LOGIC, '1-021', 130), (PlanType.LOGIC, '1-023', 302), (PlanType.LOGIC, '1-024', 300),
    (PlanType.LOGIC, '3-268', 429),
])
def test_same_shape_memory_items_keep_both_grades_and_counter_keys(plan, art, plain):
    metadata = formation.formation_item_metadata(ITEMS)
    for grade in ((0, 1) if art.startswith('1-') else (0,)):
        wire = f'pitem_{1 if plan == PlanType.SENSE else 2:02}-{art}-{grade}'
        result = read_memory(memory(art, grade), plan)
        assert result == (wire,)
        assert list(formation.local_formation_items(ICONS, metadata, plan, result)) == [(str(plain + grade), wire)]


def test_memory_refuses_wrong_plan_incomplete_plus_and_obscured_art():
    frame = memory('1-022', True)
    with pytest.raises(ValueError, match='formation_item_icon_unread'):
        read_memory(frame, PlanType.LOGIC)
    frame[591:597, 148:163] = 220  # Nine remaining red pixels cannot prove a normal item.
    with pytest.raises(ValueError, match='formation_item_identity_unread'):
        read_memory(frame, PlanType.SENSE)
    frame = memory('1-022')
    frame[611:633, 127:149] = 220
    with pytest.raises(ValueError, match='formation_item_icon_unread'):
        read_memory(frame, PlanType.SENSE)
    frame[600:644, 116:160] = 220
    assert read_memory(frame, PlanType.SENSE) == ()
    # A transition between two other plans can look like the green baton.
    transition = cv2.addWeighted(memory('3-268'), .5, memory('3-270'), .5, 0)
    with pytest.raises(ValueError, match='formation_item_icon_unread'):
        read_memory(transition, PlanType.SENSE)


def test_fixed_pair_fallback_cannot_accept_two_copies_of_a_transition():
    frame = np.full((1280, 720, 3), 222, np.uint8)
    frame[160:230, 273:575] = (225, 213, 207)
    for x, y in ((283, 172), (116, 522)):
        tile = frame[y:y+44, x:x+44]
        tile[:] = cv2.addWeighted(render('0-001', 44, tile), .35, render('0-005', 44, tile), .65, 0)
    with pytest.raises(ValueError, match='formation_fixed_items_unread'):
        formation.read_formation_fixed_item_assets(frame, ICONS)


def sidebar(layout, art):
    frame = np.full((1280, 720, 3), 180, np.uint8)
    x, y, size = layout.left, layout.top, layout.icon_size
    frame[y:y+size, x:x+size] = render(art, size, 180)
    cv2.circle(frame, (697, y+2), 12, (49, 49, 49), -1)
    cv2.putText(frame, '2', (692, y+8), 0, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


@pytest.mark.parametrize('layout', [hud.COMPACT, hud.REGULAR, *hud.HAJIME_LESSON_LAYOUTS])
def test_opaque_interior_and_colour_recover_original_art_but_not_the_grade(monkeypatch, layout):
    layout = replace(layout, slots=1)
    frame = sidebar(layout, '1-022')
    references, crosswalk = hud.load_hud_references(ICONS, frozenset())
    monkeypatch.setattr(hud, 'read_badge', lambda *_: {'value': 2, 'reads': [('2', .99)]})
    row, = hud.observe_frame(None, frame, layout, references, crosswalk)
    assert row['accepted_asset'] == 'img_general_pitem_1-022'
    assert row['candidates'] == ['304', '305']
    assert row['p_item_id'] is None
    assert row['top_assets'][0][0] - row['top_assets'][1][0] < .15
    # Detail must still agree with a recovered artwork and an independently read count.
    def confirm():
        return [dict(item_id='116', remaining_uses=2)], [dict(accepted=True, complete_list=True, returned_unchanged=True)]

    with pytest.raises(ValueError, match='disagree'):
        hud.resolve_item_inventory([row], [], SimpleNamespace(items={}), plan='sense', confirm=confirm)


@pytest.mark.parametrize('layout', [hud.COMPACT, hud.REGULAR])
def test_bound_badges_reject_other_colours_and_blended_icons(monkeypatch, layout):
    layout = replace(layout, slots=1)
    monkeypatch.setattr(hud, 'read_badge', lambda *_: {'value': 0})

    def counts(frame, *keys):
        return hud.read_bound_item_uses(None, frame, ICONS, set(keys), layouts=(layout,))

    red = sidebar(layout, '1-013')
    coral = sidebar(layout, '1-022')
    assert counts(coral, '304') == {'304': 0}
    assert counts(coral, '304', '305') == {}
    assert counts(coral, '116') == {}
    assert counts(sidebar(layout, '3-268'), '428') == {}
    assert counts(sidebar(layout, '3-268'), '429') == {'429': 0}
    # A shifted fragment of 2-041 scores .67 against an isolated 2-117.
    assert counts(sidebar(layout, '2-041'), '354') == {}
    # Both best edge match and nearest single colour may point at a third icon.
    assert counts(cv2.addWeighted(red, .5, sidebar(layout, '1-024'), .5, 0), '304') == {}
    assert counts(cv2.addWeighted(red, .8, sidebar(layout, '1-015'), .2, 0), '304') == {}
    assert counts(cv2.addWeighted(coral, .45, np.zeros_like(coral), .55, 0), '304') == {}
    monkeypatch.setattr(hud, 'read_badge', lambda *_: {'value': None})
    assert counts(coral, '304') == {}


@pytest.mark.parametrize('layout', [hud.COMPACT, hud.REGULAR])
def test_translucent_icon_can_anchor_a_slot_but_not_supply_a_count(monkeypatch, layout):
    layout = replace(layout, slots=1)
    refs, crosswalk = hud.load_hud_references(ICONS, frozenset())
    x, y, n = layout.left, layout.top, layout.icon_size
    frame = np.full((1280, 720, 3), 180, np.uint8)
    yellow, cyan = (render(art, n, 180) for art in ('3-268', '3-270'))
    tile = frame[y:y+n, x:x+n]
    tile[:] = cv2.addWeighted(yellow, .5, tile, .5, 0)
    badge = dict(value=None, edge_support=3, reads=[])
    monkeypatch.setattr(hud, 'read_badge', lambda *_: badge)

    def observe():
        row, = hud.observe_frame(None, frame, layout, refs, crosswalk)
        return row

    row = observe()
    assert row['accepted_asset'] == 'img_general_pitem_3-268'
    assert row['candidates'] == ['429']
    assert row['artwork_only']
    assert row['p_item_id'] is row['remaining_uses'] is None
    assert row['top_assets'][0][0] - row['top_assets'][1][0] < .15
    badge.update(edge_support=6, reads=[('2', .5)])
    assert observe()['accepted_asset'] is None
    badge.update(value=2, reads=[('2', .99)])
    assert hud.read_bound_item_uses(None, frame, ICONS, {'429'}, layouts=(layout,)) == {}
    badge.update(value=None, edge_support=3, reads=[])
    # This overlay has a green silhouette, even after fitting the background.
    tile[:] = cv2.addWeighted(yellow, .25, cyan, .25, 90)
    assert observe()['accepted_asset'] is None


def test_colour_cannot_override_weak_or_tied_shapes_or_missing_references():
    frame = memory('1-013')
    gallery = hud.load_hud_references(ICONS, frozenset(), (44,))[0][44]
    asset, rival = 'img_general_pitem_1-013', 'img_general_pitem_1-022'
    box = (116, 600, 44, 44)
    assert not gallery.confirms_colour(frame[600:644, 116:160], asset, 'missing')
    assert not gallery.confirms_colour(frame[600:644, 116:160], rival, asset)
    for first, second in ((.49, .1), (.9, .9), (np.nan, .8), (.8, np.nan)):
        assert hud._confirmed_icon(frame, gallery, [(first, asset, box), (second, rival, box)]) is None


@pytest.mark.parametrize(('art', 'bound', 'other'), [
    ('3-189', '375', '377'), ('3-191', '377', '375'), ('1-017', '126', '130'),
])
def test_subtle_colour_requires_the_right_base_and_intact_interior(monkeypatch, art, bound, other):
    layout = replace(hud.REGULAR, slots=1)
    monkeypatch.setattr(hud, 'read_badge', lambda *_: {'value': 1})
    frame = sidebar(layout, art)
    assert hud.read_bound_item_uses(None, frame, ICONS, {bound}, layouts=(layout,)) == {bound: 1}
    assert hud.read_bound_item_uses(None, frame, ICONS, {other}, layouts=(layout,)) == {}
    frame[layout.top+40:layout.top+66, layout.left:layout.left+66] = 180
    assert hud.read_bound_item_uses(None, frame, ICONS, {bound}, layouts=(layout,)) == {}


def test_corrupt_compact_gallery_cannot_exclude_a_competing_asset(tmp_path):
    (tmp_path / 'crosswalk.json').write_text('[]')
    with zipfile.ZipFile(tmp_path / 'hud.library', 'w') as archive:
        archive.writestr('order.json', json.dumps(['a', 'b']))
    with pytest.raises(ValueError, match='template archive'):
        hud.load_hud_references(tmp_path, frozenset())


def test_shared_pixels_do_not_bypass_a_scene_catalog_check():
    gallery = hud.load_hud_references(ICONS, frozenset(), (44,))[0][44]
    assert hud.load_hud_references(ICONS, {'429'}, (44,))[0][44] is gallery
    with pytest.raises(hud.ItemHudCatalogCoverageError):
        hud.load_hud_references(ICONS, {'missing'}, (44,))


@pytest.mark.parametrize('plan', list(PlanType))
def test_cultivation_and_tower_bind_the_same_local_forms_and_plan_specific_charm(plan):
    battle = object.__new__(cultivation.CultivationMaaExam)
    _, forms = battle._produce_item_forms(plan, ITEMS)
    _, aliases = formation._formation_item_catalog(ICONS, formation.formation_item_metadata(ITEMS), plan)
    assert forms == aliases
    assert all(forms.values())
    assert forms[str(PLAN_ITEM_IDS[plan.value.lower()])] == 'pitem_00-3-325-0'
    assert set(forms).intersection({'406', '407', '408'}) == {str(PLAN_ITEM_IDS[plan.value.lower()])}
    if plan == PlanType.SENSE:
        assert (forms['242'], forms['243']) == ('pitem_01-3-115-0', 'pitem_01-3-115-1')


@pytest.mark.parametrize('layout', [hud.REGULAR, hud.HAJIME_LESSON_LAYOUTS[1]])
def test_restored_cultivation_uses_exact_checkpoint_key_for_a_visible_zero(monkeypatch, layout):
    battle = object.__new__(cultivation.CultivationMaaExam)
    battle.entry = cultivation.CultivationEntry('produce-003', 'i_card-misz-3-001', 42)
    battle.context, battle.lesson = None, {} if layout in hud.HAJIME_LESSON_LAYOUTS else None
    battle.image = sidebar(layout, '1-022')
    wire = 'pitem_01-1-022-0'
    monkeypatch.setattr(hud, 'read_badge', lambda _ctx, _img, _gray, y: {'value': 0 if y == layout.top + 2 else None})
    for key in (wire, '304'):
        battle.item_uses = {key: 2}
        assert battle._native_item_bindings(None, PlanType.SENSE, ITEMS) == {key: wire}
        assert battle.observed_item_uses() == {key: 0}
    battle.item_uses = {wire: 2, '305': None}
    battle._native_item_bindings(None, PlanType.SENSE, ITEMS)
    assert battle.observed_item_uses() == {}
    for invalid in ({'193': 2}, {'pitem_02-3-071-1': 2}, {wire: 2, '304': 2}):
        battle.item_uses = invalid
        with pytest.raises(ValueError, match='identity_unread'):
            battle._native_item_bindings(None, PlanType.SENSE, ITEMS)


def test_cultivation_corroboration_cannot_import_a_different_run_or_plan(monkeypatch):
    battle = object.__new__(cultivation.CultivationMaaExam)
    battle.entry = cultivation.CultivationEntry('produce-003', 'i_card-misz-3-001', 42)
    battle.context, battle.lesson = None, None
    wire, other = 'pitem_02-3-268-0', 'pitem_01-3-267-0'
    observed = dict(accepted_asset='img_general_pitem_3-268', candidates=['429'],
                    artwork_only=True, remaining_uses=None)
    monkeypatch.setattr(cultivation, 'observe_frame', lambda *_: [observed])
    for produce in (dict(mode='produce-003', items=[]), dict(items=[wire]),
                    dict(mode='produce-003', idol_card_id='other', items=[wire]),
                    dict(mode='produce-003', items=[other])):
        battle.item_uses = {}
        battle.session = SimpleNamespace(state=SimpleNamespace(produce=produce))
        assert battle._native_item_bindings(object(), PlanType.LOGIC, ITEMS) == {}
    battle.session.state.produce = dict(mode='produce-003', idol_card_id=battle.entry.idol, items=[wire])
    assert battle._native_item_bindings(object(), PlanType.LOGIC, ITEMS) == {'429': wire}
    assert battle.item_uses == {'429': None}
    with pytest.raises(ValueError, match='formation_item_identity_unread'):
        list(formation.local_formation_items(ICONS, formation.formation_item_metadata(ITEMS), PlanType.LOGIC, [other]))


def test_lesson_requires_current_run_for_master_only_grade(monkeypatch):
    battle = object.__new__(cultivation.CultivationMaaExam)
    battle.entry = cultivation.CultivationEntry('produce-003', 'i_card-misz-3-001', 42)
    battle.context, battle.lesson = None, {}
    battle.image = sidebar(hud.HAJIME_LESSON_LAYOUTS[0], '3-336')
    wire, plus = 'pitem_02-3-336-0', 'pitem_02-3-336-1'

    def observe(_context, _frame, layout, *_):
        assert layout in hud.HAJIME_LESSON_LAYOUTS
        return [dict(accepted_asset='img_general_pitem_3-336', candidates=[wire, plus], remaining_uses=1)]

    monkeypatch.setattr(cultivation, 'observe_frame', observe)
    for mode, items, expected in [('produce-002', [wire], {}), ('produce-003', [], {}),
                                  ('produce-003', [wire], {wire: 1}), ('produce-003', [plus], {plus: 1}),
                                  ('produce-003', [wire, plus], {wire: None, plus: None})]:
        battle.session = SimpleNamespace(state=SimpleNamespace(produce=dict(mode=mode, items=items)))
        battle.item_uses = {}
        assert battle._native_item_bindings(battle.image, PlanType.LOGIC, ITEMS) == {k: k for k in expected}
        assert battle.item_uses == expected


def test_unknown_master_alias_must_not_leave_a_false_unique_numeric_form(tmp_path):
    records = [dict(business_id=1, asset_name='same'),
               dict(business_id='pitem_01-1-099-0', asset_name='same', plan='sense', upgraded=False)]
    (tmp_path / 'crosswalk.json').write_text(json.dumps(records))
    master = [dict(id='pitem_01-1-001-0', assetId='same', isUpgraded=False, planType='ProducePlanType_Plan1')]
    _, aliases = stage_item_aliases(tmp_path, (('1', 'sense', False),), PlanType.SENSE, master, formation._PLANS)
    assert aliases == {'1': None, 'pitem_01-1-099-0': None}
    with pytest.raises(ValueError, match='grade'):
        stage_item_forms([dict(id='1', plan='sense', upgraded='')])
    with pytest.raises(ValueError, match='plan'):
        stage_item_forms([dict(id='407', plan='sense', upgraded='FALSE')])
