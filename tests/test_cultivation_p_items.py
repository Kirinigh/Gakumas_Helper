"""Cultivation sidebar, cross-revision binding and exact item descriptions. No device."""

import csv
import json
import shutil
from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from agent.live_decision import item_hud as hud
from agent.live_decision import item_panel as panel
from agent.live_decision import item_catalog, item_supplements
from agent.live_decision import cultivation_maa_exam as exam
from agent.live_decision.status_panel import _normalize_status_text as norm
from agent.live_decision.high_score.contracts import PlanType
from agent.live_decision.high_score.catalog_v2 import compile_item_catalog

DATA = Path(__file__).resolve().parents[1] / 'assets/data'
ICONS = DATA / 'hif_item_icons'
ITEMS = DATA / 'p_items.csv'
META = list(csv.DictReader(ITEMS.read_text(encoding='utf-8-sig').splitlines()))
TEXT = {str(row['id']): row for row in json.loads((DATA / 'p_item_detail_text.json').read_bytes())['rows']}


def page(key, *, count=0):
    ref = TEXT[key]
    counter = panel.ItemRemainingCounter(count, (113, 59, 24, 24), .99)
    title = norm(ref['name'])
    limit = panel._item_limit_semantics(norm(ref['paragraphs'][-1]))[1]
    row = panel.ItemDescriptionRow((40, 44, 640, 353), title, counter, limit, .99,
                                   observed_body=norm(''.join(ref['paragraphs'])))
    header = panel.ItemDescriptionHeader(row.box, title, counter)
    return panel.ItemDescriptionPage((row,), (34, 734), True, True, 0, (header,))


def edited(original, **changes):
    row = replace(original.rows[0], **changes)
    header = replace(original.headers[0], name=row.name, remaining=row.remaining)
    return replace(original, rows=(row,), headers=(header,))


def resolve(observation, plan='logic', *, metadata=META, source=ITEMS):
    compiled = compile_item_catalog(source, plan_type=PlanType(plan.upper()))
    return panel.resolve_item_descriptions([observation], metadata, compiled, plan=plan)[0]


@pytest.mark.parametrize('key,plan', [('174', 'anomaly'), ('192', 'logic'), ('193', 'logic'), ('380', 'sense')])
def test_canonical_title_and_complete_body_can_bind_an_old_catalog_label(key, plan):
    actual = resolve(page(key), plan)
    assert (actual['item_id'], actual['upgraded'], actual['remaining_uses']) == (key, key == '193', 0)
    assert actual['name'] == norm(TEXT[key]['name'])
    for partial in (None, '', page(key).rows[0].observed_body[1:]):
        with pytest.raises(ValueError, match='missing or ambiguous'):
            resolve(edited(page(key), observed_body=partial), plan)


def test_description_uses_separate_title_body_and_counter_evidence(monkeypatch):
    observed = page('193')
    row, = observed.rows
    image = np.zeros((1280, 720, 3), np.uint8)
    image[44:397, 40:680] = 255
    monkeypatch.setattr(panel, 'status_panel_geometry', lambda *_a, **_kw: ((row.box,), (34, 734), True, True, 0))
    monkeypatch.setattr(panel, 'read_explicit_item_counter', lambda *_a, **_kw: row.remaining)
    tokens = [SimpleNamespace(text=row.name, box=(144, 62, 260, 30), score=.99)]
    for i, value in enumerate(TEXT['193']['paragraphs']):
        tokens.append(SimpleNamespace(text=value, box=(75, 160 + i*36, 300, 27), score=.99))
    # Detection order differs from reading order, even within a line.
    tokens.append(SimpleNamespace(text=tokens[1].text[4:], box=(175, 161, 190, 28), score=.99))
    tokens[1] = SimpleNamespace(text=tokens[1].text[:4], box=(75, 160, 95, 28), score=.99)
    complete = panel.read_item_description(None, image, text_rows=tokens[::-1])
    assert resolve(complete)['item_id'] == '193'
    tokens[1].score = .949
    weak = panel.read_item_description(None, image, text_rows=tokens)
    assert weak.rows[0].observed_body is None
    for mixed in (weak, edited(complete, observed_body=page('192').rows[0].observed_body)):
        consensus = panel.item_panel_consensus([mixed, complete, complete])
        with pytest.raises(ValueError, match='ambiguous'):
            resolve(consensus)


def test_title_cannot_override_grade_count_or_a_conflicting_complete_body():
    for wrong in (edited(page('192'), observed_body=page('193').rows[0].observed_body),
                  edited(page('193'), observed_body=page('192').rows[0].observed_body),
                  edited(page('193'), confidence=.94), edited(page('193'), use_limit=4),
                  edited(page('193'), remaining=None), page('193', count=4), page('193', count=True)):
        with pytest.raises(ValueError):
            resolve(wrong)
    with pytest.raises(ValueError, match='ambiguous'):
        resolve(page('193'), 'sense')
    with pytest.raises(ValueError, match='title and body'):
        resolve(edited(page('442'), observed_body=page('443').rows[0].observed_body), 'sense')
    # Old receipts lack the body. Unambiguous legacy fields remain sufficient.
    assert resolve(edited(page('442'), observed_body=None), 'sense')['item_id'] == '442'


def test_weak_sidebar_may_not_contradict_the_grade_returned_by_the_panel():
    observed = dict(slot=1, p_item_id=None, remaining_uses=0, accepted_asset='img_general_pitem_3-313',
                    artwork_only=True, candidates=['442', '443'])
    compiled = compile_item_catalog(ITEMS, plan_type=PlanType.SENSE)
    detail = resolve(page('443'), 'sense')
    event = dict(accepted=True, complete_list=True, returned_unchanged=True)
    confirm = Mock(return_value=([detail], [event]))
    assert hud.resolve_item_inventory([observed], META, compiled, plan='sense', confirm=confirm)[1] == ['detail']
    confirm.assert_called_once_with()
    for wrong in (dict(upgraded=False), dict(remaining_uses=1), dict(item_id='295')):
        confirm.return_value = [detail | wrong], [event]
        with pytest.raises(ValueError, match='disagree'):
            hud.resolve_item_inventory([observed], META, compiled, plan='sense', confirm=confirm)


@pytest.fixture
def inputs(tmp_path):
    for file in ('p_items.csv', 'p_item_detail_text.json', 'p_item_classification.json'):
        shutil.copy2(DATA / file, tmp_path / file)
    icons = tmp_path / 'hif_item_icons'
    icons.mkdir()
    for file in ('manifest.json', 'crosswalk.json'):
        shutil.copy2(ICONS / file, icons / file)
    return tmp_path / 'p_items.csv', icons


def overwrite(path, data):
    # Atomic replacement, including the case of two same-length revisions.
    swap = path.with_suffix('.next')
    swap.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    swap.replace(path)


def test_partial_gallery_update_cannot_make_a_shared_grade_unique(inputs):
    items, icons = inputs
    item_catalog.check_cultivation_gallery(icons, META)
    path = icons / 'crosswalk.json'
    mapping = json.loads(path.read_bytes())
    for key in ('193', 'pitem_02-3-071-1'):
        overwrite(path, [r for r in mapping if str(r['business_id']) != key])
        with pytest.raises(ValueError, match='Incomplete'):
            item_catalog.check_cultivation_gallery(icons, META)
        if key == '193':
            with pytest.raises(hud.ItemHudCatalogCoverageError):
                hud.read_bound_item_uses(None, np.zeros((1280, 720, 3), np.uint8), icons, {'192', '193'}, cultivation=True)
    next(r for r in mapping if r['business_id'] == 193)['asset_name'] = 'img_general_pitem_3-068'
    overwrite(path, mapping)
    with pytest.raises(ValueError, match='Conflicting'):
        item_catalog.check_cultivation_gallery(icons, META)
    with pytest.raises(ValueError, match='ambiguous'):
        resolve(page('193'), source=items)


@pytest.mark.parametrize('damage', [dict(plan='sense'), dict(upgraded=False), dict(asset_name='img_general_pitem_3-068')])
def test_a_stale_master_alias_cannot_supply_a_badge(inputs, damage):
    _, icons = inputs
    item_catalog.check_cultivation_gallery(icons)
    path = icons / 'crosswalk.json'
    mapping = json.loads(path.read_bytes())
    next(r for r in mapping if r['business_id'] == TEXT['193']['source_id']).update(damage)
    overwrite(path, mapping)
    with pytest.raises(ValueError, match='Conflicting cultivation item alias'):
        hud.read_bound_item_uses(None, np.zeros((1280, 720, 3), np.uint8), icons, {'193'}, cultivation=True)


@pytest.mark.parametrize('damage', ['id', 'grade', 'plan', 'rule', 'source', 'paragraphs'])
def test_old_detail_binding_is_rechecked_after_updates_in_the_same_directory(inputs, damage):
    items, _ = inputs
    assert resolve(page('193'), source=items)['upgraded']
    path = items.with_name('p_item_detail_text.json')
    doc = json.loads(path.read_bytes())
    row = next(row for row in doc['rows'] if row['id'] == 193)
    if damage == 'id':
        row['active']['id'] = 192
    elif damage == 'grade':
        row['active']['upgraded'] = False
    elif damage == 'plan':
        row['active']['plan'] = 'sense'
    elif damage == 'rule':
        row['active']['effects'] += ' changed'
    elif damage == 'source':
        row['source_id'] = TEXT['192']['source_id']
    else:
        row['paragraphs'][1] = '好印象+2'
    overwrite(path, doc)
    with pytest.raises(ValueError, match='ambiguous'):
        resolve(page('193'), source=items)


def test_cache_is_scoped_to_snapshot_and_returns_no_mutable_session_state(inputs, monkeypatch):
    items, icons = inputs
    rows = [i['source']['official'].copy() for i in item_catalog._classification(items.parent).values()
            if i.get('source', {}).get('official')]
    by_id = {row['id']: row for row in rows}
    reader = Mock(return_value={'ProduceItem': list(by_id.values())})
    monkeypatch.setattr(item_catalog, 'read_master_tables', reader)
    revision = ['first']
    monkeypatch.setattr(item_catalog, '_master_version', lambda: (items, revision[0]))

    def forms(plan):
        return item_catalog.cultivation_item_forms(plan, items, icons, exam._PLANS)

    official, aliases = forms(PlanType.LOGIC)
    wire = TEXT['193']['source_id']
    assert aliases['193'] == wire
    aliases['193'] = 'other'
    official[wire]['assetId'] = 'other'
    official, aliases = forms(PlanType.LOGIC)
    assert aliases['193'] == wire and official[wire]['assetId'] == 'img_general_pitem_3-071'
    assert '193' not in forms(PlanType.SENSE)[1]
    reader.assert_called_once_with('ProduceItem')
    revision[0] = 'second'
    by_id[wire]['assetId'] = 'wrong'
    assert forms(PlanType.LOGIC)[1]['193'] is None
    assert reader.call_count == 2
    changed = items.read_text(encoding='utf-8-sig').replace('193,あたしだけの一番星,SSR,TRUE', '193,あたしだけの一番星,SSR,FALSE')
    items.write_text(changed, encoding='utf-8')
    with pytest.raises(ValueError, match='Conflicting'):
        forms(PlanType.LOGIC)


def test_template_views_are_reused_but_required_ids_and_missing_competitors_are_rechecked(tmp_path):
    from agent.live_decision import item_hud as other_import

    art = tmp_path / 'official-art'
    art.mkdir()
    for index, key in enumerate(('a', 'b', 'c')):
        pixels = np.full((32, 32, 4), 255, dtype=np.uint8)
        pixels[:2, :, 3] = 0
        pixels[3:8, 5:15, index] = 0
        (art / f'{key}.webp').write_bytes(cv2.imencode('.webp', pixels)[1].tobytes())
    overwrite(tmp_path / 'manifest.json', dict(rendered_sha256={f'{key}.webp': '' for key in 'abc'}))
    path = tmp_path / 'crosswalk.json'
    mapping = [dict(business_id=i, asset_name=key) for i, key in enumerate(('a', 'b'), 1)]
    overwrite(path, mapping)
    first, candidates = hud.load_hud_references(tmp_path, {'1'})
    candidates['a'].clear()
    again, candidates = other_import.load_hud_references(tmp_path, {'2'}, (52,))
    assert again[52] is first[52]
    assert candidates['a'] == ['1']
    with pytest.raises(hud.ItemHudCatalogCoverageError):
        hud.load_hud_references(tmp_path, {'9'})
    overwrite(path, mapping[1:])
    with pytest.raises(hud.ItemHudCatalogCoverageError):
        hud.load_hud_references(tmp_path, {'1'})
    (art / 'c.webp').unlink()
    with pytest.raises(ValueError, match='incomplete'):
        hud.load_hud_references(tmp_path, {'2'})


def sidebar(layout, asset, dx=0, dy=0, *, background=180):
    pixels = cv2.imread(str(ICONS / 'official-art' / (asset + '.webp')), cv2.IMREAD_UNCHANGED)
    n = layout.icon_size
    icon = cv2.resize(pixels, (n, n), interpolation=cv2.INTER_AREA)
    alpha = icon[:, :, 3:].astype(np.float32) / 255
    frame = np.full((1280, 720, 3), background, np.uint8)
    x, y = layout.left + dx, layout.top + dy
    frame[y:y+n, x:x+n] = np.rint(icon[:, :, :3]*alpha + frame[y:y+n, x:x+n]*(1-alpha)).astype(np.uint8)
    cv2.circle(frame, (697, layout.top+2), 12, (49, 49, 49), -1)
    cv2.putText(frame, '2', (692, layout.top+8), 0, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


@pytest.mark.parametrize(('icon', 'dx', 'dy', 'expected'), [
    ('2-041', 0, 0, None), ('2-041', 4, -4, None),
    ('2-117', 0, 0, '2-117'), ('2-117', -4, 4, '2-117'),
])
def test_scaled_icon_cannot_borrow_an_unrelated_edge_or_grade(monkeypatch, icon, dx, dy, expected):
    layout = hud.COMPACT
    refs, mapping = hud.load_hud_references(ICONS, frozenset())
    source = sidebar(layout, 'img_general_pitem_' + icon)
    x, y, n = layout.left, layout.top, layout.icon_size
    small = cv2.resize(source[y:y+n, x:x+n], (28, 28), interpolation=cv2.INTER_AREA)
    frame = np.full_like(source, 180)
    frame[y+dy:y+dy+n, x+dx:x+dx+n] = cv2.resize(small, (n, n), interpolation=cv2.INTER_NEAREST)
    badge = Mock(return_value=dict(value=1, reads=[('1', .99)], edge_support=9))
    monkeypatch.setattr(hud, 'read_badge', badge)
    row = hud.observe_frame(None, frame, layout, refs, mapping)[0]
    assert row['accepted_asset'] == ('img_general_pitem_' + expected if expected else None)
    assert row['p_item_id'] is None and row['remaining_uses'] == 1
    assert badge.call_count == layout.slots


@pytest.mark.parametrize(('layout', 'icon', 'expected'), [
    (hud.COMPACT, '2-073', None), (hud.COMPACT, '2-067', '2-067'), (hud.REGULAR, '0-015', '0-015'),
])
def test_colour_veto_needs_strong_evidence_even_at_the_search_edge(monkeypatch, layout, icon, expected):
    refs, mapping = hud.load_hud_references(ICONS, frozenset())
    source = sidebar(layout, 'img_general_pitem_' + icon, background=(235, 215, 205))
    frame = np.roll(source, (4, -4), axis=(0, 1))
    monkeypatch.setattr(hud, 'read_badge', lambda *_: dict(value=2, reads=[('2', .99)], edge_support=9))
    row = hud.observe_frame(None, frame, replace(layout, slots=1), refs, mapping)[0]
    assert tuple(row['icon_box'][:2]) == (layout.left - 4, layout.top + 4)
    assert row['accepted_asset'] == ('img_general_pitem_' + expected if expected else None)


def lit_rail(art='3-313'):
    """Synthetic low-resolution rail with a bright background and two independent anchors."""
    source = cv2.imread(str(ICONS / 'official-art' / f'img_general_pitem_{art}.webp'), cv2.IMREAD_UNCHANGED)
    icon = cv2.resize(source, (44, 44), interpolation=cv2.INTER_AREA)
    alpha = icon[:, :, 3].astype(np.float32) / 255
    alpha = (.65 * alpha + .35 * cv2.erode(alpha, np.ones((3, 3), np.uint8)))[:, :, None]
    colour = np.clip((icon[:, :, :3].astype(np.float32) - 128) * 1.15 + 128, 0, 255)
    bg = (255, 143, 141)
    pixels = colour * alpha + np.array(bg, np.float32) * (1-alpha)
    tile = cv2.warpAffine(pixels, np.float32([[52/44, 0, 3], [0, 52/44, 3]]), (58, 58), borderValue=bg)
    small = np.full((638, 359, 3), bg, np.uint8)
    small[120:149, 321:350] = np.rint(cv2.resize(cv2.GaussianBlur(tile, (0, 0), .55), (29, 29), interpolation=cv2.INTER_AREA))
    frame = cv2.resize(small, (720, 1280), interpolation=cv2.INTER_AREA)
    cv2.circle(frame, (697, 246), 13, (130, 130, 130), -1)
    cv2.putText(frame, '3', (692, 252), 0, .55, (255, 255, 255), 1, cv2.LINE_AA)
    for top, name in ((300, '3-136'), (356, '3-322')):
        anchor = sidebar(replace(hud.COMPACT, top=top), 'img_general_pitem_' + name)
        frame[top:top+52, 647:699] = anchor[top:top+52, 647:699]
    return frame


def test_lit_first_slot_only_adds_art_after_layout_and_preserves_detail(monkeypatch):
    frame = lit_rail()
    run = SimpleNamespace(idol='篠澤広(ガラクタロード)', plan='sense')
    context = SimpleNamespace(gkh_hif_live_context=run, gkh_hif_client_size=(359, 638))

    def read(_context, _frame, _gray, y):
        value = {246: 3, 302: 1, 358: 1}.get(y)
        return dict(value=value, reads=[(str(value), .99), (str(value), .87)] if value else [], edge_support=9 if value else 0)

    badge = Mock(side_effect=read)
    monkeypatch.setattr(hud, 'read_badge', badge)
    refs, crosswalk = hud.load_hud_references(ICONS, {'442', '443'})
    before = hud.observe_frame(context, frame, hud.COMPACT, refs, crosswalk)
    assert before[0]['accepted_asset'] is None
    assert [r['p_item_id'] for r in before[1:]] == ['295', '426', None, None]
    badge.reset_mock()
    result = hud.observe_default_item_slots(context, frame, directory=ICONS, metadata=META)
    assert badge.call_count == hud.REGULAR.slots + hud.COMPACT.slots
    first = result[0]
    assert first == before[0] | dict(accepted_asset='img_general_pitem_3-313', artwork_only=True)
    assert first['candidates'] == ['442', '443'] and first['p_item_id'] is None and first['remaining_uses'] == 3
    assert result[1:] == before[1:] and not any(r['accepted_asset'] for r in result[3:])
    compiled = compile_item_catalog(ITEMS, plan_type=PlanType.SENSE)
    for key in first['candidates']:
        detail = resolve(page(key, count=3), 'sense')
        confirm = Mock(return_value=([detail], [dict(accepted=True, complete_list=True, returned_unchanged=True)]))
        items, sources, _ = hud.resolve_item_inventory([first], META, compiled, plan='sense', confirm=confirm)
        confirm.assert_called_once_with()
        assert items == (detail,) and sources == ['detail']
    context.gkh_hif_client_size = (480, 854)
    assert hud.observe_default_item_slots(context, frame, directory=ICONS, metadata=META) == before


def test_lit_art_requires_current_idol_both_grades_and_matching_silhouette(monkeypatch, tmp_path):
    run = SimpleNamespace(idol='篠澤広(ガラクタロード)', plan='sense')
    frame = lit_rail()
    refs, crosswalk = hud.load_hud_references(ICONS, set())
    badge = dict(value=3, reads=[('3', .99), ('3', .86)], edge_support=9)
    monkeypatch.setattr(hud, 'read_badge', lambda *_: badge)
    first, *anchors = hud.observe_frame(None, frame, hud.COMPACT, refs, crosswalk)

    def added(image=frame, *, head=first, tail=anchors, session=run, icons=ICONS, mapping=crosswalk):
        rows = hud.confirm_compact_art(image, [head.copy(), *tail], refs, mapping, META, session, icons)
        return rows[0]['accepted_asset']

    assert added() == 'img_general_pitem_3-313'
    assert not added(session=None)
    assert not added(session=SimpleNamespace(idol=run.idol, plan='anomaly'))
    assert not added(session=SimpleNamespace(idol='十王星南(「ねえ、言っちゃうよ。」)', plan='sense'))
    assert not added(tail=[anchors[0] | dict(p_item_id=None), *anchors[1:]])
    assert not added(tail=[anchors[0] | dict(icon_box=(649, 300, 52, 52)), *anchors[1:]])
    assert not added(head=first | dict(candidates=['442']))
    assert not added(head=first | dict(badge=badge | dict(reads=[('3', .99), ('2', .91)])))
    assert not added(head=first | dict(badge=dict(value=None, reads=[], edge_support=0), remaining_uses=None))
    for value in (0, 4):
        evidence = dict(value=value, reads=[(str(value), .99)] * 2, edge_support=9)
        assert bool(added(head=first | dict(badge=evidence, remaining_uses=value))) is (value == 0)
    (score, art, box), (second, rival, other) = first['top_assets']
    for pair in ([(second, art, box), (second, rival, other)], [(score, art, box), (second, rival, box)],
                 [(score, art, box), (second, rival, (643, 244, 52, 52))]):
        assert not added(head=first | dict(top_assets=pair))
    for keys in ([], ['295'], ['75'], ['999999']):
        assert not added(mapping=crosswalk | {rival: keys})
    for image in (np.zeros_like(frame), lit_rail('2-090'), np.roll(frame, 6, axis=1),
                  cv2.addWeighted(frame, .9, lit_rail('3-320'), .1, 0),
                  cv2.addWeighted(lit_rail('3-268'), .5, lit_rail('3-270'), .5, 0)):
        assert not added(image)
    blocked = frame.copy()
    blocked[244:265, 647:699] = 180
    assert not added(blocked)
    shutil.copyfile(DATA / 'p_item_classification.json', tmp_path / 'p_item_classification.json')
    path = tmp_path / 'p_item_detail_text.json'
    shutil.copyfile(DATA / path.name, path)
    assert added(icons=tmp_path / 'icons')
    data = json.loads(path.read_bytes())
    data['rows'] = [r for r in data['rows'] if r['id'] != 443]
    overwrite(path, data)
    assert not added(icons=tmp_path / 'icons')
    monkeypatch.setattr(item_catalog, '_idol_tables', Mock(side_effect=FileNotFoundError))
    assert not added()


@pytest.mark.parametrize('layout,art,keys', [
    (hud.COMPACT, '3-043', ['145', '146']), (hud.REGULAR, '2-112', ['340']),
    (hud.HAJIME_LESSON_LAYOUTS[1], '3-043', ['145', '146']),
])
def test_low_edge_score_can_recover_only_bound_art_and_a_visible_badge(monkeypatch, layout, art, keys):
    layout = replace(layout, slots=1)
    refs, crosswalk = hud.load_hud_references(ICONS, set(keys))
    asset = 'img_general_pitem_' + art
    frame = sidebar(layout, asset, dx=2, dy=-2)
    badge = Mock(return_value=dict(value=2, reads=[('2', .99)], edge_support=8))
    monkeypatch.setattr(hud, 'read_badge', badge)
    row, = hud.observe_frame(None, frame, layout, refs, crosswalk)
    assert row['top_assets'][0][0] < .50
    assert row['artwork_only'] and row['accepted_asset'] == asset
    assert row['p_item_id'] is None and row['candidates'] == keys
    assert row['icon_box'][:2] == (layout.left+2, layout.top-2)
    # The shared, non-cultivation caller retains its previous threshold.
    assert hud.read_bound_item_uses(None, frame, ICONS, {keys[0]}, layouts=(layout,)) == {}

    def bound(image, ids):
        return hud.read_bound_item_uses(None, image, ICONS, ids, layouts=(layout,), cultivation=True)

    assert bound(frame, {keys[0]}) == {keys[0]: 2}
    if len(keys) == 2:
        assert bound(frame, set(keys)) == {}
    assert bound(frame, {'75'}) == {}
    visible = sidebar(layout, 'img_general_pitem_2-117')
    assert bound(cv2.addWeighted(frame, .5, visible, .5, 0), {keys[0]}) == {}
    blocked = frame.copy()
    x, y, n = layout.left, layout.top, layout.icon_size
    blocked[y+n//4:y+3*n//4, x+n//4:x+3*n//4] = 180
    assert bound(blocked, {keys[0]}) == {}
    badge.return_value = dict(value=0, reads=[('0', .97)], edge_support=8)
    assert bound(frame, {keys[0]}) == {keys[0]: 0}
    badge.return_value = dict(value=None, reads=[('2', .94)], edge_support=6)
    assert bound(frame, {keys[0]}) == {}
    assert hud.observe_frame(None, frame, layout, refs, crosswalk)[0]['accepted_asset'] is None


@pytest.mark.parametrize('layout', [hud.REGULAR, hud.COMPACT])
def test_batched_sidebar_keeps_the_original_two_peaks_and_ties(layout):
    n = layout.icon_size
    bank = hud.load_hud_references(ICONS, set(), (n,))[0][n]
    for asset, dx, dy in [('3-014', -4, 4), ('1-022', 2, 0), ('3-043', 0, -1)]:
        frame = sidebar(layout, 'img_general_pitem_' + asset, dx, dy)
        original = hud.rank_icons(frame, list(bank), layout.left, layout.top, n)
        assert hud.rank_icons(frame, bank, layout.left, layout.top, n) == original
    blank = np.zeros_like(frame)
    result = hud.rank_icons(blank, bank, layout.left, layout.top, n)
    assert len(result) == 2 and result[0][0] == result[1][0] == -1


@pytest.fixture(scope='module')
def art_views():
    from agent.p_item_recognition import PItemRenderedReferenceGallery

    gallery = PItemRenderedReferenceGallery.load(DATA.parent / 'resource/base/model/embedding/p_item_reference')
    return dict(zip(gallery.p_item_ids, gallery.rendered_bgr, strict=True))


def rendered_slot(image, layout):
    from agent.p_item_recognition.preprocess import P_ITEM_ART_BOX

    # Use the stored raw illustration, not the prepared candidate mask.
    left, top, right, bottom = P_ITEM_ART_BOX
    tile = image[top:bottom, left:right]
    size = layout.icon_size
    x, y = layout.left, layout.top
    frame = np.full((1280, 720, 3), 180, np.uint8)
    frame[y:y+size, x:x+size] = cv2.resize(tile, (size, size), interpolation=cv2.INTER_AREA)
    cv2.circle(frame, (697, y+2), 12, (49, 49, 49), -1)
    cv2.putText(frame, '1', (692, y+8), 0, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def test_rendered_supplements_require_both_grades_current_master_and_one_known_counter(art_views, monkeypatch):
    forms, _ = item_supplements._available(ICONS)
    existing = {str(row['business_id']) for row in json.loads((ICONS / 'crosswalk.json').read_bytes())}
    assert not existing.intersection(forms)
    monkeypatch.setattr(hud, 'read_badge', lambda *_: dict(value=1, reads=[('1', .99)]))
    for plain in (520, 522, 526, 528, 530):
        wires = {TEXT[str(k)]['source_id'] for k in (plain, plain+1)}
        if wires <= existing:
            continue  # A future native pack takes precedence over the same render pair.
        assert wires <= forms.keys()
        for key in (plain, plain+1):
            wire = TEXT[str(key)]['source_id']
            for layout in (hud.COMPACT, hud.REGULAR):
                layout = replace(layout, slots=1)
                frame = rendered_slot(art_views[key], layout)
                assert hud.read_bound_item_uses(None, frame, ICONS, {wire}, layouts=(layout,), cultivation=True) == {wire: 1}
                assert hud.read_bound_item_uses(None, frame, ICONS, wires, layouts=(layout,), cultivation=True) == {}
                assert hud.read_bound_item_uses(None, frame, ICONS, {wire}, layouts=(layout,)) == {}


def test_rendered_supplement_cannot_introduce_ownership_or_a_conflicting_count(monkeypatch, art_views):
    battle = object.__new__(exam.CultivationMaaExam)
    battle.context, battle.lesson = None, {}
    battle.entry = exam.CultivationEntry('produce-003', 'i_card-atbm-3-020', 42)
    battle.image = rendered_slot(art_views[520], hud.HAJIME_LESSON_LAYOUTS[1])
    wire = TEXT['520']['source_id']
    plus = TEXT['521']['source_id']
    badge = Mock(return_value=dict(value=1, reads=[('1', .99)]))
    monkeypatch.setattr(hud, 'read_badge', badge)
    for mode, held, expected in [('produce-002', [wire], {}), ('produce-003', [], {}),
                                 ('produce-003', [wire, plus], {wire: None, plus: None}),
                                 ('produce-003', [wire], {wire: 1})]:
        battle.item_uses = {}
        battle.session = SimpleNamespace(state=SimpleNamespace(produce=dict(mode=mode, items=held)))
        battle._native_item_bindings(battle.image, PlanType.SENSE, ITEMS)
        assert battle.item_uses == expected
    assert battle.observed_item_uses() == {wire: 1}
    badge.return_value = dict(value=4, reads=[('4', .99)])
    assert battle.observed_item_uses() == {}
    badge.return_value = dict(value=0, reads=[('0', .99)])
    assert battle.observed_item_uses() == {wire: 0}
    original = battle.image
    other = rendered_slot(art_views[528], hud.HAJIME_LESSON_LAYOUTS[1])
    for weight in (.5, .9):
        battle.image = cv2.addWeighted(original, weight, other, 1-weight, 0)
        assert battle.observed_item_uses() == {}
    battle.image = rendered_slot(art_views[522], hud.HAJIME_LESSON_LAYOUTS[1])
    assert battle.observed_item_uses() == {}
    with pytest.raises(ValueError, match='identity_unread'):
        battle._native_item_bindings(None, PlanType.LOGIC, ITEMS)


def test_missing_or_provisional_pair_never_becomes_a_counter(monkeypatch, art_views):
    # A future master may support 534-537. Simulate the missing native record
    # explicitly, without treating a historical absence as a permanent ban.
    rows = item_catalog._item_rows(item_catalog._master_version()).copy()
    rows.pop(TEXT['520']['source_id'])
    version = item_supplements._version(ICONS)
    monkeypatch.setattr(item_supplements, '_item_rows', lambda *_: rows)
    images = dict(art_views)
    images.pop(522)
    images[527] = images[530]
    fake = SimpleNamespace(p_item_ids=tuple(images), rendered_bgr=tuple(images.values()), provisional_p_item_ids=(528,))
    monkeypatch.setattr(item_supplements.PItemRenderedReferenceGallery, 'load', lambda *_: fake)
    forms, _ = item_supplements._supplements.__wrapped__(ICONS, version)
    for key in (520, 521, 522, 523, 526, 527, 528, 529):
        assert TEXT[str(key)]['source_id'] not in forms


def test_cultivation_audit_requires_native_identity_and_reports_new_unbound_rows():
    from tools.audit_cultivation_p_items import audit

    report = audit(DATA.parent)
    review = report['review']
    assert not review.get('unresolved') and not review.get('text_identity_conflicts')
    assert report['counts']['local'] == sum(row['mode'] == 'stage' for row in META)
    assert set(review.get('missing_master', ())) <= {534, 535, 536, 537}
    for group, keys in [('no_fixed_counter', (534, 535)), ('multiple_schedules', (536, 537))]:
        assert set(review.get(group, ())) <= set(keys)
        assert not set(review.get('owned_counter_only', ())).intersection(keys)
    assert set(review.get('local_text_conflicts', ())) <= {123, 217, 218, 261, 262, 352, 353, 402, 403}
    assert set(review.get('owned_counter_only', ())).isdisjoint(review.get('master_only', ()))
    assert all(row['sourceType'] == 'produce' for row in META
               if int(row['id']) in review.get('local_without_body', ()))


@pytest.mark.parametrize('key,expected', [('520', 3), ('526', 2), ('527', 3),
                                         ('534', 'no_fixed_counter'), ('535', 'no_fixed_counter'),
                                         ('536', 'multiple_schedules'), ('537', 'multiple_schedules')])
def test_rule_classification_distinguishes_absent_master_from_no_single_counter(key, expected):
    entry = item_catalog._classification(DATA)[key]
    native = item_catalog._official(entry)
    assert item_supplements.counter_rule(entry, TEXT[key], native) == expected
    assert item_supplements.counter_rule(entry, TEXT[key], None) is None
    wrong = native | dict(isUpgraded=not entry['upgraded'])
    assert item_supplements.counter_rule(entry, TEXT[key], wrong) is None
