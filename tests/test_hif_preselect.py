"""No live controller or OCR service. Optional playback uses only installed templates."""

import re
from types import SimpleNamespace as Obj
from collections import deque, namedtuple

import pytest

from agent.route import hif_preselect as guard

SKIN = 'i_card-skin-abcd-3-001'
QUALIFY = (125, 890)
NEXT = (353, 1093)
Point = namedtuple('Point', 'x y')


class Blocked(Exception):
    pass


def row(text, x=350, y=112, conf=.98):
    return Obj(text=text, rect=Obj(x1=x, x2=x + 130, center=Point(x + 65, y)), conf=conf)


TITLE, IDOL = row('【青い空】'), row('山田 花子', 353, 152)
MODE = row('Ｈ.Ｉ.Ｆ. 選抜', 35, 46)


def page(name, *texts, enabled=True, extra=(), dialog=False):
    labels = {
        'step1': {guard._STEP1, guard._NEXT}, 'step2': {guard._STEP2},
        'scenario': {guard._LOGO, guard._QUALIFY},
        'list': {guard._CONFIRM, 'Common.ButtonConfirmNoIcon'},
        'insufficient': {'Produce.TextAPInsufficient'},
    }
    return Obj(img=Obj(shape=(1280, 720, 3), enabled=enabled), has_dialog=dialog,
               name=name, texts=texts, labels=labels.get(name, set()) | set(extra))


HOME = page('home')
HIF = page('scenario')
LIST = page('list', TITLE, IDOL)
OTHER = page('step1', TITLE, row('山田次郎', y=152))
READY = page('step1', TITLE, IDOL)
DIRECT = page('step1', MODE, TITLE, IDOL)
SUPPORT = page('step2')


def find(frame, label):
    if label in frame.labels:
        point = QUALIFY if label == guard._QUALIFY else NEXT
        return Obj(rect=Obj(center=point))


def unexpected(*args, **kwargs):
    raise AssertionError('unexpected automatic selection, interruption or navigation')


class Rig:
    def __init__(self, monkeypatch):
        self.queue, self.inputs, self.events = deque(), [], []
        self.now = 0.
        self.sequence = 0
        self.refresh = None
        self.raw_device = self
        self.screen = Obj(frame=None, shot=self.shot)
        self.tick = self.drive = self.swipe = unexpected
        self.entered = self.scenarios = 0
        self.nav = Obj(find=find, at_home=lambda f: f.name == 'home', tap_match=self.tap_match)
        self.opening = Obj(nav=self.nav, STEP_TIMEOUT=3., on_start_confirm=lambda f: f.name == 'finals',
                           enter_produce=self.enter, select_hif=self.scenario, choose_mode=unexpected,
                           step1=unexpected, select_idol=unexpected,
                           step1_next_disabled=lambda img: img.enabled is False,
                           _tap_step1_next=lambda rt, frame: self.tap_match(rt, find(frame, guard._NEXT)))
        self.selector = Obj(card_names=lambda skin: ('青い空', '山田花子') if skin == SKIN else None,
                            sibling_titles=lambda _: {'朝日'}, _all_charas=lambda: {'山田花子', '山田次郎'})
        modules = {
            'runtime.opening': self.opening, 'runtime.loop': Obj(ResumeBlocked=Blocked),
            'produce.idol_select': self.selector,
            'produce.idol_scan': Obj(_title_key=lambda s: re.sub(r'[【】 ]', '', s)),
            'vision.textnorm': Obj(fold=lambda s: s.replace(' ', '')),
            'vision.ui_templates': Obj(primary_button_enabled=lambda image, match: image.enabled),
        }
        monkeypatch.setattr(guard, 'hiro_module', modules.__getitem__)
        self.portrait = dict(status='candidate', box=[200, 600, 345, 790], reason='require_title_and_idol',
                             clipped=.08, score=.92)
        monkeypatch.setattr(guard, 'preview_portrait', lambda img, skin: self.portrait)

    def enter(self, rt, *, new):
        self.entered += 1
        return 'new'

    def scenario(self, rt):
        self.scenarios += 1

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def checkpoint(self):
        pass

    def shot(self):
        if self.queue:
            self.last = self.queue.popleft()
        self.sequence += 1
        self.now += .01
        self.screen.frame = Obj(**vars(self.last), t=self.now)
        return self.screen.frame

    def tap_match(self, rt, match):
        if match.rect.center == NEXT and self.refresh:
            self.queue.appendleft(self.refresh)
            self.shot()
        self.tap(*match.rect.center)

    def tap(self, x, y):
        self.inputs.append(((x, y), self.sequence))

    def run(self, *frames, mode='qualify', skin=SKIN, scope='hif'):
        self.queue.extend(frames)
        o = self.opening
        with guard.guard_preselected(o, self, SKIN, log=self.events.append):
            assert o.enter_produce(self, new=True) == 'new'
            o.select_hif(self)
            assert o.choose_mode(self, mode) is True
            o.step1(self, skin, scope=scope)


@pytest.fixture
def rt(monkeypatch):
    return Rig(monkeypatch)


def test_only_proven_qualifying_step_can_skip_home(rt):
    rt.queue.extend([HOME, DIRECT, LIST, READY, page('step1', MODE, row('本戦', y=60)), SUPPORT])
    assert guard.preselect_entry(rt) is False
    assert guard.preselect_entry(rt) is True
    for _ in range(4):
        with pytest.raises(Blocked, match='首页'):
            guard.preselect_entry(rt)
    assert not rt.inputs


def test_previews_are_read_only_even_with_a_candidate_and_matching_overview_text(rt):
    rt.queue.extend([LIST, DIRECT, HOME, OTHER, LIST])
    result = guard.preview_preselection(rt, SKIN, log=rt.events.append)
    assert result['page'] == 'list' and result['state'] == 'portrait'
    assert result['portrait'] == rt.portrait and rt.events == [result]
    assert '第 2 列' in result['message'] and '尚未确认选中' in result['message']
    for expected in ('selected', 'home', 'rejected'):
        assert guard.preview_preselection(rt, SKIN)['state'] == expected
    with pytest.raises(Blocked, match='只读预览'):
        with guard.guard_preselected(rt.opening, rt, SKIN, preview=True):
            unexpected()
    assert not rt.inputs


def test_heading_accepts_only_known_ocr_variant_and_still_rejects_finals():
    variant = row('H.I.F. 選拔編', 35, 46, .898)
    assert guard._heading(page('step1', variant)) == 'qualify'
    assert guard._heading(page('step1', variant, row('本戰', y=40))) == 'conflict'
    assert guard._heading(page('step1', row('H.I.F. 選拔編', 35, 46, .6))) == 'unverified'


def test_direct_heading_must_not_join_unrelated_text_regions(rt):
    rt.queue.extend([page('step1', row('HIF', 50, 45), row('選抜', 195, 48)),
                     page('step1', row('HIF', 50, 45), row('選抜', 530, 48)),
                     page('step1', row('HIF', 50, 45), row('選抜', 195, 85))])
    assert guard.preselect_entry(rt)
    for _ in range(2):
        with pytest.raises(Blocked, match='^HIF 选人：'):
            guard.preselect_entry(rt)
    assert not rt.inputs


def test_home_waits_through_the_manual_decision_and_only_then_advances_once(rt):
    rt.run(HOME, HIF, OTHER, *([LIST] * 60), READY, OTHER, READY, READY, SUPPORT)
    assert rt.now > 20 and rt.inputs == [(QUALIFY, 2), (NEXT, 67)]
    assert [event['state'] for event in rt.events] == ['waiting', 'portrait', 'verified', 'advanced']
    assert rt.entered == rt.scenarios == 1
    assert rt.opening.step1 is unexpected and rt.opening.choose_mode is unexpected


def test_direct_entry_requires_current_mode_on_both_reads_and_never_reopens_list(rt):
    rt.run(DIRECT, DIRECT, READY, DIRECT, DIRECT, SUPPORT)
    assert rt.inputs == [(NEXT, 5)] and rt.entered == rt.scenarios == 0


@pytest.mark.parametrize('texts', [
    (TITLE,), (IDOL,), (TITLE, row('山田次郎', y=150)), (row('朝日'), IDOL),
    (TITLE, IDOL, row('朝日')), (TITLE, IDOL, row('【異名】')), (TITLE, IDOL, row('山田次郎')),
    (TITLE, IDOL, IDOL), (TITLE, row('山田花子', 545, 150)),
    (row('青い空', y=70), IDOL), (IDOL, row('青い空', y=161)), (row('青い空', 30), IDOL),
    (row('青い空', conf=.6), IDOL), (TITLE, row('山田花子', y=150, conf=.5)),
    (row('青い空【朝日】'), IDOL), (row('青い空山田花子'),),
])
def test_titles_and_idols_cannot_be_stitched_or_ambiguously_read(rt, texts):
    assert guard.preview_frame(page('step1', *texts), SKIN)['state'] == 'rejected'


@pytest.mark.parametrize('middle', [
    page('step1', TITLE), page('step1', IDOL), page('step1', TITLE, IDOL, enabled=None),
    page('step1', TITLE, IDOL, enabled=False), page('unknown'), LIST,
    page('step1', row('青い空', 365), row('山田花子', 368, 152)),
])
def test_a_single_inconclusive_or_moving_frame_breaks_the_pair(rt, middle):
    rt.run(HOME, HIF, READY, middle, READY, READY, SUPPORT)
    assert rt.inputs == [(QUALIFY, 2), (NEXT, 6)]


def test_missing_reference_never_enables_a_swipe_or_automatic_pick(rt):
    rt.portrait.update(status='rejected', reason='missing_reference', box=None)
    with pytest.raises(Blocked, match='超时'):
        rt.run(HOME, HIF, OTHER, LIST)
    assert rt.inputs == [(QUALIFY, 2)] and 120 <= rt.now < 121
    assert [event['state'] for event in rt.events] == ['waiting', 'portrait']
    assert rt.opening.step1 is unexpected


@pytest.mark.parametrize('frame', [LIST, OTHER, page('step1', TITLE, IDOL, enabled=False), HOME])
def test_dispatch_revalidates_hiro_guard_refresh(rt, frame):
    rt.refresh = frame
    with pytest.raises(Blocked, match='点击前'):
        rt.run(DIRECT, DIRECT, DIRECT)
    assert not rt.inputs


@pytest.mark.parametrize('frames', [
    [HOME, READY], [HOME, page('scenario', extra=['Produce.LogoNia'])], [HOME, page('unknown')],
    [READY], [LIST], [DIRECT, page('step1', TITLE, IDOL, row('H.I.F. 本戦', y=35))],
])
def test_requested_mode_does_not_prove_actual_qualifying_route(rt, frames):
    with pytest.raises(Blocked):
        rt.run(*frames)
    assert not rt.inputs


@pytest.mark.parametrize('change', [{'mode': 'main'}, {'skin': 'different'}, {'scope': 'nia'}])
def test_unexpected_route_or_skin_cannot_continue(rt, change):
    with pytest.raises(Blocked):
        rt.run(DIRECT, DIRECT, DIRECT, **change)
    assert not rt.inputs


def test_missing_catalog_or_stale_frame_stops_before_navigation(rt):
    rt.selector.card_names = lambda skin: None
    with pytest.raises(Blocked, match='主表'):
        rt.run(HOME, HIF)
    assert rt.entered == 0
    rt.screen.frame = HOME
    rt.screen.shot = lambda: HOME
    with pytest.raises(Blocked, match='新的游戏画面'):
        guard.preselect_entry(rt)
    assert not rt.inputs


def test_never_retries_the_button_or_confirms_an_unexpected_popup(rt):
    with pytest.raises(Blocked, match='不再补点'):
        rt.run(DIRECT, DIRECT, DIRECT, page('step1', dialog=True))
    assert rt.inputs == [(NEXT, 3)]


@pytest.mark.parametrize('after', [HOME, SUPPORT, page('insufficient'), HIF, page('unknown'),
                                   page('step1', TITLE, IDOL, dialog=True),
                                   page('step1', TITLE, IDOL, extra=['Common.ButtonConfirmNoIcon']),
                                   page('unknown', extra=['Produce.LogoNia'])])
def test_leaving_step_or_insufficient_ap_aborts_before_any_next_tap(rt, after):
    with pytest.raises(Blocked, match='^HIF 选人：'):
        rt.run(HOME, HIF, OTHER, after)
    assert rt.inputs == [(QUALIFY, 2)]


def test_installed_hiro_new_produce_and_prepare_use_the_protected_step(monkeypatch):
    """Replay the pinned new_produce call chain with synthetic panels and an inert device."""
    from agent.live_decision.hiro_runtime import hiro_module, hiro_runtime_root, hiro_ui_templates

    if not (hiro_runtime_root() / 'assets/pack/ui/templates.json').is_file():
        pytest.skip('optional Hiro templates are absent')
    import cv2
    import numpy as np

    opening = hiro_module('runtime.opening')
    ocr = hiro_module('vision.ocr')
    frame_type = hiro_module('runtime.frame').Frame
    calls = []

    class Playback:
        sequence = 0
        now = 0.
        name = 'inert'

        def __init__(self, frames):
            self.raw_device = self
            self.frames = deque(frames)
            self.screen = Obj(frame=None, shot=self.shot, clock=self.clock)
            self.device = hiro_module('runtime.guard').GuardedDevice(self, self.screen)

        def clock(self):
            return self.now

        def sleep(self, seconds):
            self.now += seconds

        def checkpoint(self):
            pass

        def shot(self):
            image, texts = self.frames.popleft()
            self.sequence += 1
            self.now += .03
            self.screen.frame = frame_type(image, self.now)
            self.screen.frame.texts = texts
            return self.screen.frame

        def tap(self, x, y):
            calls.append((x, y))

    def panel(keys, texts=()):
        image = np.full((1280, 720, 3), 180, np.uint8)
        for key in keys:
            template = ui.tpl(key)
            x, y, w, h = template.slice_rect
            pixels = cv2.imdecode(np.fromfile(ui.PACK / template.file, dtype=np.uint8), cv2.IMREAD_COLOR)
            image[y:y + h, x:x + w] = pixels
        return image, texts

    monkeypatch.setattr(guard, '_target', lambda _: guard._Target('青い空', '山田花子', frozenset(), {'山田花子'}))
    monkeypatch.setattr(hiro_module('runtime.guard'), 'word_at', lambda frame, x, y: '次へ' if (x, y) == NEXT else '選抜')
    monkeypatch.setattr(opening, 'enter_produce', lambda rt, *, new: 'new')
    monkeypatch.setattr(opening, 'select_hif', lambda rt: None)
    monkeypatch.setattr(opening, 'select_idol', unexpected)
    for name in ('step2', 'step3', 'step4', 'start'):
        monkeypatch.setattr(opening, name, lambda *a, method=name, **kw: calls.append(method))
    with hiro_ui_templates() as ui:
        labels = [ocr.Text('【青い空】', ocr.Box(370, 105, 500, 126)),
                  ocr.Text('山田 花子', ocr.Box(373, 140, 503, 168))]
        first = panel([guard._STEP1, guard._NEXT, 'Produce.ButtonPIdolOverview'], labels)
        direct = first[0], [*labels, ocr.Text('H.I.F.選抜', ocr.Box(196, 30, 320, 58))]
        support = panel([guard._STEP2])
        for start, expected in (([direct, direct, direct], [NEXT]),
                                ([panel(['Daily.ButtonHomeCurrent']), panel([guard._LOGO, guard._QUALIFY]),
                                  first, first], [(124, 890), NEXT])):
            calls.clear()
            rt = Playback([*start, support])
            with guard.guard_preselected(opening, rt, SKIN):
                opening.new_produce(rt, 'qualify', idol=SKIN)
            assert calls == [*expected, 'step2', 'step3', 'step4', 'start']
            assert not rt.frames
