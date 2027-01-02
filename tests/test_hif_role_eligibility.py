"""HIF role eligibility applies equally to new and saved runs."""

import json
from types import SimpleNamespace

import pytest

from agent.live_decision.hif_session import observe_hif_notebook_identity


@pytest.mark.parametrize(('song', 'plan'), [('クライアイ', 'anomaly'), ('理論武装して', 'logic')])
def test_hif_notebook_reads_the_catalog_plan_without_a_focus_badge(song, plan):
    rows = [dict(text=label, score=.99, box=box) for label, box in [
        ('H.I.F本戦', (45, 28, 96, 22)), ('ラウンド1', (35, 80, 115, 22)),
        ('HatsuboshiIDOLFESTIVAL', (30, 197, 345, 30)), (song, (300, 250, 138, 24)),
        ('雨夜燕', (291, 285, 84, 24)), ('29/37', (332, 55, 82, 23)),
    ]]
    assert observe_hif_notebook_identity(rows) == (f'雨夜燕({song})', plan, 29, 37)


def test_shipped_master_covers_both_hif_rounds_for_each_catalog_role():
    from agent.live_decision.hif_profiles import _catalog_profiles
    from agent.live_decision.hif_gkms_runtime import battle_identity_master
    from agent.live_decision.high_score.hif_fast_native import _master_exam_fields

    tables = battle_identity_master()
    roles = _catalog_profiles()
    assert {role.plan for role in roles} == {'sense', 'logic', 'anomaly'}
    for role in roles:
        observed = SimpleNamespace(idol=role.identity, plan=role.plan)
        first = _master_exam_fields(observed, 1, 9, tables)
        second = _master_exam_fields(observed, 2, 12, tables)
        assert (first[0], second[0]) == ('AUDITION_MID1', 'AUDITION_FINAL')
        assert first[3] == second[3]


def test_hif_excludes_only_the_ineligible_character_from_the_shared_catalog(tmp_path, monkeypatch):
    from agent.route.hif import known_hif_role
    from agent.live_decision import hif_profiles
    from agent.live_decision.hif_gkms_runtime import battle_identity_master
    from agent.live_decision.high_score.hif_fast_native import _master_exam_fields

    songs = ('メタモルフォーゼ', '憧れを抱いて一歩ずつ', '学園生活')
    rows = [{'偶像名称': '氷渡香名江', '歌曲名称': song, '推荐效果': '感性'} for song in songs]
    rows.extend([{'偶像名称': '有村麻央', '歌曲名称': song, '推荐效果': '感性'}
                 for song in ('学園生活', '未収録')])
    catalog = tmp_path / 'idols_cards.json'
    catalog.write_text(json.dumps({'cards': rows}), encoding='utf-8')
    monkeypatch.setattr(hif_profiles, 'resolve_runtime_path', lambda *_: catalog)
    hif_profiles._catalog_profiles.cache_clear()
    try:
        profiles = hif_profiles._catalog_profiles()
        assert [(p.idol, p.song) for p in profiles if p not in hif_profiles.HIF_IDENTITY_PROFILES] == [
            ('有村麻央', '学園生活'), ('有村麻央', '未収録')]
        tables = battle_identity_master()
        for song in songs:
            run = SimpleNamespace(idol=f'氷渡香名江({song})', plan='sense')
            assert not known_hif_role(run.idol, run.plan)
            with pytest.raises(ValueError, match='excluded'):
                hif_profiles.notebook_hif_identity(song, '氷渡 香名江')
            for number, turns in ((1, 9), (2, 12)):
                with pytest.raises(ValueError, match='excluded'):
                    _master_exam_fields(run, number, turns, tables)
        other = hif_profiles.notebook_hif_identity('学園生活', '有村麻央')
        run = SimpleNamespace(idol=other.identity, plan=other.plan)
        assert _master_exam_fields(run, 1, 9, tables)[3] == 'i_card-amao-1-000'
        with pytest.raises(ValueError, match='fast_exam_idol_master_match_missing'):
            _master_exam_fields(SimpleNamespace(idol='有村麻央(未収録)', plan='sense'), 1, 9, tables)
    finally:
        hif_profiles._catalog_profiles.cache_clear()


@pytest.mark.parametrize('source', ['live_context', 'recovery_identity', 'cultivation_start'])
def test_hif_excluded_save_never_resumes_as_the_default_idol(source):
    from agent.route.hif import active_hif_role

    role = '氷渡香名江(学園生活)', 'sense'
    state = dict(request=dict(identity=role)) if source == 'cultivation_start' else dict(idol=role[0], plan=role[1])
    host = dict(run_id='same-save', handoff={source: state})
    with pytest.raises(ValueError, match='excluded'):
        active_hif_role(host)


def test_hif_preselection_default_does_not_mask_an_unknown_or_incomplete_saved_role():
    from agent.route.hif import SUPPORTED_IDOL, active_hif_role

    assert active_hif_role(dict(run_id='before-selection', handoff={})) == (SUPPORTED_IDOL, 'sense')
    for handoff in (dict(live_context=dict(idol='氷渡香名江別人(学園生活)', plan='sense')),
                    dict(cultivation_start=dict(request=dict(identity=[SUPPORTED_IDOL])))):
        with pytest.raises(ValueError, match='outside the observed profiles|incomplete'):
            active_hif_role(dict(run_id='same-save', handoff=handoff))


def test_banner_navigation_selects_one_complete_observed_layout(monkeypatch):
    import re

    import numpy as np

    from agent.live_decision import hif_recovery

    # Synthetic notebook with a campaign banner and the two shifted fields.
    rows = [dict(text=text, score=.99, box=box) for text, box in [
        ('H.I.F本戦', (48, 35, 100, 26)), ('ラウンド1', (41, 85, 104, 22)),
        ('HatsuboshiIDOLFESTIVAL', (33, 194, 270, 28)),
        ('「ねえ、言っちゃうよ。」', (310, 331, 195, 22)), ('十王星南', (298, 365, 101, 21)),
        ('36/36', (335, 60, 78, 25)), ('スケジュール', (65, 1094, 104, 29)),
        ('編成・イベント', (488, 1093, 175, 25)),
    ]]
    recovery_context = object()

    def no_live_rank(image, *, context):
        assert context is recovery_context
        return {'accepted': False}

    def observed_field(context, image, name, roi, pattern):
        x, y, w, h = roi
        hits = [row for row in rows if re.fullmatch(pattern, ''.join(row['text'].split()))
                and x <= row['box'][0] and y <= row['box'][1]
                and row['box'][0]+row['box'][2] <= x+w
                and row['box'][1]+row['box'][3] <= y+h]
        if len(hits) != 1:
            raise ValueError('no complete observed field')
        return hits[0]

    monkeypatch.setattr(hif_recovery, 'locate_hif_opening_self_rank', no_live_rank)
    monkeypatch.setattr(hif_recovery, '_field', observed_field)
    monkeypatch.setattr(hif_recovery, '_close_target', lambda *args: (321, 1158, 68, 67))
    page = hif_recovery.read_recovery_page(recovery_context, np.zeros((1280, 720, 3), dtype=np.uint8))
    assert page['phase'] == 'identity' and page['notebook_layout'] == 'campaign_banner'
    assert page['identity'] == ('十王星南(「ねえ、言っちゃうよ。」)', 'sense', 36, 36)
