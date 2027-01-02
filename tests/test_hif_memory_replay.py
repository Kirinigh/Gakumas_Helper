"""Offline Step 2 -> 3 -> 4 replay against the pinned Hiro implementation.

The device supplies synthetic panels and OCR boxes only. No SDK, window, model,
account inventory or network is needed. Step 4 is observed but never started.
"""
import json
import unittest
from types import SimpleNamespace as NS
from contextlib import ExitStack
from unittest.mock import patch

import cv2
import numpy as np

from agent.route import hif_rental
from agent.route import chinai77_formation as formation
from agent.route import hif_preselect_memory as memory
from agent.production.paths import root as rule_root
from agent.route.chinai77_state import ChinaiState
from agent.route.chinai77_roster import MemorySkills, preflight_formation
from agent.route.chinai77_state_master import PANEL

TEAM = tuple(f's_card-3-{n:04}' for n in (30, 44, 46, 64, 69, 70))
GIFTS = ('ひと呼吸+', '前途洋々+', '仕切り直し+', 'テレビ出演+')
BANNER = '試験ごとに、以降1回まで、ひと呼吸使用後、ランダムな山札か捨札の眠気を除外に移動'
EFFECTS = ('初期ボーカル上昇+20', 'ダンスパラメータボーナス+3.5%', 'ビジュアルパラメータボーナス+2.8%')
BUTTON = (353, 1093)
CANCEL = (220, 1160)


def banner_boxes(text=BANNER):
    # A line break changes the OCR centre from Hiro's right column to its
    # left column. The left-hand badge is a third, independent text box.
    return [('H.I.F', .99, (32, 195, 108, 217)), (text[:26], .99, (150, 187, 696, 209)),
            (text[26:], .99, (150, 212, 150 + 21*len(text[26:]), 234))]


def tiles():
    return [(text, .99, (x - 142, y - 11, x + 142, y + 11))
            for text, (x, y) in zip(EFFECTS, ((178, 319), (530, 319), (178, 402)))]


class Replay:
    """A closed set of legal inputs. Every unexpected tap fails the replay."""

    def __init__(self, ui, bank, icons):
        from agent.production.vision import support_screens
        from agent.production.produce import memory_picker, formation_writer
        from agent.production.runtime import frame, guard

        self.ui, self.bank, self.icons = ui, bank, icons
        self.team = TEAM
        self.sequence, self.time, self.number = 0, 0., 10
        self.step, self.slot, self.page, self.entered = 2, None, None, 0
        self.inputs, self.events = [], []
        self.log = self.events.append
        self.picker = memory_picker
        self.slots = formation_writer.STEP3_SLOTS
        self.screens = support_screens
        self.art = np.random.default_rng(91).integers(0, 255, size=(4, 118, 210, 3), dtype=np.uint8)
        self.screen = frame.Screen(self, self.clock)
        self.name, self.raw_device = 'recording-double', self
        self.device = guard.GuardedDevice(self, self.screen)

    def clock(self):
        return self.time

    def sleep(self, seconds):
        self.time += seconds

    def checkpoint(self):
        pass

    def drive(self, callback, timeout, label):
        start = self.clock()
        while self.clock() - start < timeout:
            result = callback(self.screen.shot())
            if result is not None:
                return result
            self.sleep(.25)
        raise AssertionError(label)

    def tap(self, x, y):
        point = (x, y)
        self.inputs.append(point)
        if self.step == 2 and self.number == 10 and point == (14, 832):
            self.number = 9
        elif self.step == 2 and self.number == 9 and point == BUTTON:
            self.step, self.number = 3, 12
        elif self.step == 3 and self.slot is None and self.number < 14 and point == (702, 832):
            assert self.entered >= 7
            self.number += 1
        elif self.step == 3 and self.number == 14 and self.slot is None and point in self.slots:
            self.slot = self.slots.index(point)
            self.page = self.slot % 2 + 1
        elif self.slot is not None and point == CANCEL:
            self.slot = self.page = None
        elif self.slot is not None and point == (self.picker.PAGE_NEXT if self.page == 1 else self.picker.PAGE_PREV):
            self.page = 3 - self.page
        elif self.step == 3 and self.slot is None and self.number == 14 and point == BUTTON:
            self.step = 4
        else:
            raise AssertionError(f'Unexpected input at step {self.step}: {point}')

    def stamp(self, image, key, dx=0):
        template = self.ui.tpl('Produce.' + key)
        x, y, w, h = template.slice_rect
        pixels = cv2.imdecode(np.fromfile(self.ui.PACK / template.file, np.uint8), cv2.IMREAD_COLOR)
        image[y:y+h, x+dx:x+dx+w] = pixels

    def screenshot(self):
        from agent.production.vision import memory_icons

        self.time += .09
        self.sequence += 1
        image = np.full((1280, 720, 3), 250, np.uint8)
        # Reserved markers allow the synthetic OCR backend to answer a request
        # for the original captured image even after Next has been dispatched.
        image[0, 0] = (self.step, self.page or 0, self.slot or 0)
        image[651, 66] = self.number
        if self.step == 4:
            self.stamp(image, 'TextStepIndicator4Or2')
            return image
        if self.slot is not None:
            return self.detail(image)
        # The Step 2 template itself shows a disabled button. The orange
        # Next artwork on Step 3 is matched and scored by both native readers.
        self.stamp(image, 'Step3.ButtonNext')
        if self.step == 2:
            self.stamp(image, 'TextStepIndicator2')
            for sid, (x, y) in zip(self.team, (*self.screens.STEP2_TILES, self.screens.STEP2_RENTAL)):
                image[y:y+58, x:x+211] = cv2.cvtColor(cv2.resize(self.bank[sid], (211, 58)), cv2.COLOR_GRAY2BGR)
                image[y+75:y+105, x:x+170] = 32
                for k in range(4):
                    cv2.circle(image, (x + 61 + 25*k, y + 95), 9, (250, 250, 250), -1)
        else:
            self.entered += 1
            # Hiro first detects the heading anywhere. During a slide it can
            # be outside the header region or overlap the previous heading.
            if self.entered == 3:
                self.stamp(image, 'TextStepIndicator3', 132)
            elif self.entered == 4:
                self.stamp(image, 'TextStepIndicator2', -44)
                self.stamp(image, 'TextStepIndicator3', 76)
            elif self.entered != 5:
                self.stamp(image, 'TextStepIndicator3')
            for i, (x, y, right, bottom) in enumerate(memory_icons.STEP3_ICONS):
                left, top = x - 216 + i % 3, y - 16 - i % 2
                image[top:top+118, left:left+210] = self.art[i]
                image[y:bottom, x:right] = cv2.resize(self.icons[i], (87, 87))
        return image

    def detail(self, image):
        if self.page == 1:
            image[222:370, 44:192] = cv2.resize(self.icons[self.slot], (148, 148))
        x, y = 35 + self.slot % 3 * 220, 586 + (self.slot // 3) * 137
        for row in range(2):
            for col in range(3):
                i, j = 35 + col * 220, 586 + row * 137
                image[j:j+118, i:i+210] = self.art[(3*row + col) % 4]
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            a, b = x + (210 if sx < 0 else 0), y + (118 if sy < 0 else 0)
            for w, h in ((30, -2), (-2, 30)):
                cv2.rectangle(image, (a-7*sx, b-7*sy), (a+w*sx, b+h*sy), (0, 140, 255), -1)
        return image

    @staticmethod
    def ocr(image, **kwargs):
        if image.shape[:2] == (35, 73):
            return [(str(int(image[0, 0, 0])), .99, (2, 4, 29, 30)), ('/20', .99, (30, 4, 69, 30))]
        if image.shape[:2] != (1280, 720):
            return []
        step, page, slot = map(int, image[0, 0])
        if not page:
            return [('2.サポート選択' if step == 2 else '3.メモリー選択', .99, (40, 30, 200, 69)),
                    (f'- {int(image[651, 66, 0])}/20', .99, (60, 654, 137, 684)),
                    ('親愛度37/37', .99, (520, 90, 690, 118))]
        boxes = [('編成詳細', .99, (80, 1030, 180, 1060)), ('決定', .99, (420, 1140, 530, 1180)),
                 ('キャンセル', .99, (150, 1140, 290, 1180)), (f'{page}/2', .99, (340, 510, 380, 540))]
        if page == 1:
            boxes.extend([('中間試験後に獲得' if slot % 2 else '開始時に獲得', .99, (300, 185, 470, 205)),
                          (GIFTS[slot], .99, (230, 230, 460, 250))])
            boxes.extend([('20', .99, (x-16, 58, x+16, 84)) for x in (190, 326, 468, 630)])
        else:
            boxes += (banner_boxes() if slot == 0 else []) + tiles()
        return boxes


class TestHifMemoryReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from agent.production.vision import deck as names
        from agent.production.vision import support as service_vision_support
        from agent.production.vision import memory_icons as icon
        from agent.production.vision import prebuilt_card_art as stock
        from agent.production.produce import memory_picker

        assets = rule_root() / 'assets/pack'
        if not (assets / 'card-index-v1/rendered-memory.npz').is_file():
            raise unittest.SkipTest('requires the optional pinned Hiro runtime with memory indexes')
        from agent.production import paths as rule_paths
        rule_paths.prepare_rules()
        from gakumas_exam.master import Master

        cls.master = Master()
        cls.addClassCleanup(cls.master.catalog.db.close)
        cls.picker = memory_picker
        cls.archive = assets / 'card-index-v1/rendered-memory.npz'
        assert stock.bound_archive(stock._manifest(), stock.RENDER) == cls.archive
        index = json.loads((assets / 'support/index.json').read_bytes())
        with np.load(assets / 'support/support_features.npz', allow_pickle=False) as data:
            keys, rows = data['keys'].tolist(), data['hiro']
            cls.bank = {index[k]['id']: row for k, row in zip(keys, rows)}
            cls.support_features = None
            if str(data['opencv']) != cv2.__version__:
                # Development venv only. The bundled interpreter runs the
                # unmodified library loader, including its version check.
                normalize = service_vision_support._normalize
                cls.support_features = keys, np.stack([normalize(row) for row in rows]), index
            else:
                assert stock.render_archive() == cls.archive
        with np.load(cls.archive, allow_pickle=False) as data:
            ids = {icon.card_key(str(name)): i for i, name in enumerate(data['names'])}
            cls.gifts = [names.card_from_name(name)['card_id'] for name in GIFTS]
            cls.icons = data['imgs'][[ids[icon.card_key(cid)] for cid in cls.gifts]]

    def setUp(self):
        self.tracker = ChinaiState(self.master, history=True)
        self.tracker.update(level_limit_rank=6, potential_rank=1, dearness_level=37,
                            growth_panel={PANEL + '04': 5, PANEL + '06': 0})

    def test_support_to_memory_and_preflight_before_any_start(self):
        self._check_saved_roster('fixed', TEAM)

    def test_automatic_rental_keeps_the_observed_sixth_slot(self):
        self._check_saved_roster('auto', TEAM)

    def test_pale_memory_still_requires_both_detail_pages_and_the_issued_card(self):
        # This variant and its closest rival have pale backgrounds at both sizes.
        with np.load(self.archive, allow_pickle=False) as data:
            index = data['names'].tolist().index('img_general_skillcard_men-2_012-kcna')
            self.icons = self.icons.copy()
            self.icons[3] = data['imgs'][index]
        self.gifts = [*self.gifts[:3], 'p_card-00-men-2_012']
        with patch(__name__ + '.GIFTS', (*GIFTS[:3], 'アイドル宣言+')):
            self._check_saved_roster('auto', TEAM)

    def test_manual_rental_uses_the_new_sixth_slot_without_any_extra_tap(self):
        self._check_saved_roster('manual', (*TEAM[:5], 's_card-3-0055'))

    def _check_saved_roster(self, mode, expected_team):
        from agent.production.vision import ocr as service_vision_ocr
        from agent.production.vision import digits, support, memory_icons, prebuilt_card_art
        from agent.production.produce import formation_steps
        from agent.production.runtime import guard, opening

        confirmed = []

        def confirm(form):
            confirmed.append((form, preflight_formation(self.tracker, form)))

        def fail(area, reason):
            self.fail(f'{area} {reason}')

        options = dict(mode=mode, support_id=TEAM[-1], min_level='60')
        context = NS(get_node_data=lambda key: dict(attach=options) if key == 'ProduceHifRentalSettings' else {})
        request = hif_rental.rental_request(context, self.tracker.db, self.tracker.idol_id)
        advisor = NS(formation=dict(preselect_set=14, record_roster=confirm),
                     idol=self.tracker.idol_id, tracker=self.tracker,
                     save=lambda **_: None, issue=fail, blocked=fail)
        if request is not None:
            advisor.formation['rental_request'] = (request, 9)
        prior = opening._handlers.get()
        with ExitStack() as scope:
            from agent.production.vision import ui_templates as ui
            rt = Replay(ui, self.bank, self.icons)
            if mode == 'manual':
                def player_choice(event):
                    rt.events.append(event)
                    if event.get('event') == 'hif_rental' and event.get('state') == 'waiting':
                        rt.team = expected_team

                rt.log = player_choice
            if self.support_features is not None:
                # The optional development environment uses a different OpenCV.
                # Supply the two fixture indexes, keeping recognition and the
                # production runtime's version checks separate.
                scope.enter_context(patch.object(support, '_library', lambda: self.support_features))
                cache = memory_icons._render_index
                cache.cache_clear()
                scope.callback(cache.cache_clear)
                scope.enter_context(patch.object(prebuilt_card_art, 'render_archive', lambda: self.archive))
            ocr = service_vision_ocr
            scope.enter_context(patch.object(ocr, 'ocr_boxes', rt.ocr))
            scope.enter_context(patch.object(ocr, 'ocr', lambda *_a, **_kw: [('60', .99)]))
            scope.enter_context(patch.object(ocr, 'ocr_digits', lambda *_a, **_kw: 60))
            scope.enter_context(patch.object(digits, 'read_dddd', lambda *_: 60))
            scope.enter_context(patch.object(guard, 'FRESH_S', -1))
            scope.enter_context(patch.object(formation_steps, 'rental_pick',
                                             side_effect=AssertionError('unexpected rental fallback')))
            scope.enter_context(memory.guard_saved_sets(rt))
            scope.enter_context(formation.watch_formation(advisor, None, rt=rt))
            opening.step2(rt, set_no=9)
            opening.step3(rt, set_no=14)
            self.assertEqual(rt.step, 4)
            self.assertFalse(confirmed)
            advisor.formation['verify']()
        self.assertIs(opening._handlers.get(), prior)
        self.assertNotIn('verify', advisor.formation)
        self.assertEqual(rt.inputs, [(14, 832), BUTTON, (702, 832), (702, 832),
                                     *[p for i, slot in enumerate(rt.slots)
                                       for p in (slot, self.picker.PAGE_PREV if i % 2 else self.picker.PAGE_NEXT, CANCEL)], BUTTON])
        (form, receipt), = confirmed
        state = 'observed' if mode == 'auto' else 'verified'
        self.assertEqual([(event['mode'], event['support_id']) for event in rt.events
                          if event.get('event') == 'hif_rental' and event.get('state') == state],
                         [(mode, expected_team[-1])])
        self.assertEqual([item['id'] for item in form['supports']], list(expected_team))
        self.assertEqual([item['rental'] for item in form['supports']], [False] * 5 + [True])
        self.assertEqual([item['produce_card']['id'] for item in form['memories']], self.gifts)
        self.assertEqual([item['produce_card_phase_type'] for item in form['memories']], [1, 2, 1, 2])
        self.assertEqual([len(item['abilities']) for item in form['memories']], [4, 3, 3, 3])
        self.assertEqual(len(receipt['memory_enchants']), 1)
        self.assertEqual([event['evidence'] for event in rt.events if event['event'] == 'hif_preselect_view'],
                         ['set_heading_outside', 'set_heading_overlap', 'set_heading_missing', 'set_ready'])

    def test_custom_badge_overlaps_original_mask_without_overriding_other_art(self):
        from agent.production.vision import memory as parser
        from agent.production.vision import memory_icons as icons
        from agent.production.vision import prebuilt_card_art as stock

        with np.load(self.archive, allow_pickle=False) as data:
            originals = [img for img, key in zip(data['imgs'], data['names'], strict=True)
                         if icons.card_key(str(key)) == 'men-2_011']
        self.assertTrue(originals)
        icons._render_index.cache_clear()
        self.addCleanup(icons._render_index.cache_clear)
        with patch.object(stock, 'render_archive', lambda: self.archive):
            crop = cv2.resize(originals[-1], (148, 148))
            crop[96:118, 55:101] = (0, 204, 0)
            page = np.zeros((1280, 720, 3), np.uint8)
            page[222:370, 44:192] = crop
            self.assertTrue(parser._customized(page))
            hit = icons.read_icon(crop)
            self.assertEqual(hit['card'], 'men-2_011')
            self.assertFalse(hit['known'])
            self.assertTrue(memory._custom_icon_matches(icons, parser, crop, hit, 'men-2_011'))
            self.assertFalse(memory._custom_icon_matches(icons, parser, crop, hit, 'act-1_022'))
            self.assertFalse(memory._custom_icon_matches(icons, parser, crop, dict(hit, margin=0.), 'men-2_011'))
            wrong = cv2.resize(self.icons[1], (148, 148))
            wrong[96:118, 55:101] = (0, 204, 0)
            self.assertFalse(memory._custom_icon_matches(icons, parser, wrong, hit, 'men-2_011'))
            self.assertFalse(memory._custom_icon_matches(icons, parser, np.zeros_like(crop), hit, 'men-2_011'))

    def test_real_disabled_button_and_mismatched_picker_illustration_cannot_advance(self):
        from agent.production.vision import ui_templates as ui
        from agent.production.runtime import nav
        rt = Replay(ui, self.bank, self.icons)
        rt.step, rt.entered, rt.number = 3, 10, 14
        frame = rt.screen.shot()
        self.assertIsNotNone(memory._overview(frame))
        rt.stamp(frame.img, 'Step2.ButtonNext')
        self.assertIsNotNone(nav.find(frame, memory.NEXT))
        self.assertIsNone(memory._overview(frame))
        rt.slot, rt.page = 0, 1
        detail = rt.screen.shot()
        self.assertEqual(memory._check_illustration(frame.img, 0, detail.img, self.picker), (0, 0))
        with self.assertRaises(memory.MemoryReadError):
            memory._check_illustration(frame.img, 1, detail.img, self.picker)
        self.assertFalse(rt.inputs)

    def test_full_width_banner_is_not_two_passive_tiles(self):
        skills = MemorySkills(self.tracker)
        frame = NS(img=None, boxes=banner_boxes() + tiles())
        native = self.picker.read_ability_page(frame.boxes)
        self.assertNotIn(BANNER, [row['text'] for row in native])
        item = memory._read_abilities(self.picker, frame)
        ids = skills.read(item, [item['ability']])
        self.assertCountEqual([skills.by_id[row['id'], row['level']] for row in ids], [BANNER, *EFFECTS])

    def test_every_split_banner_in_the_pinned_master_maps_back_to_its_own_skill(self):
        skills = MemorySkills(self.tracker)
        banners = [text for text in skills.by_text if text.startswith('試験ごとに')]
        self.assertGreater(len(banners), 100)
        for text in banners:
            with self.subTest(text=text):
                boxes = banner_boxes(text) + tiles()
                item = memory._read_abilities(self.picker, NS(img=None, boxes=boxes))
                ids = skills.read(item, [item['ability']])
                self.assertCountEqual([skills.by_id[row['id'], row['level']] for row in ids], [text, *EFFECTS])

    def test_disabled_ordinary_tile_does_not_become_an_active_ability(self):
        skills = MemorySkills(self.tracker)
        ordinary = tiles()
        text, conf, box = ordinary[1]
        ordinary[1] = ('発動不可' + text, conf, box)
        item = memory._read_abilities(self.picker, NS(img=None, boxes=banner_boxes() + ordinary))
        ids = skills.read(item, [item['ability']])
        self.assertCountEqual([skills.by_id[row['id'], row['level']] for row in ids], [BANNER, EFFECTS[0], EFFECTS[2]])

    def test_incomplete_or_conflicting_banner_is_not_accepted(self):
        skills = MemorySkills(self.tracker)
        badge, first, second = banner_boxes()
        for wrong in ([(second[0], .4, second[2])], [(second[0] + 'もっとみる', .99, second[2])],
                      [(second[0][:-1] + '違', .99, second[2])], [(second[0], .99, (150, 262, 445, 284))],
                      [(second[0], .99, (95, 212, 445, 234))], [second, badge], [second, first],
                      [(second[0][:-1] + '…', .99, second[2])], [second, ('発動不可', .99, (25, 224, 105, 248))],
                      [second, (second[0], .99, (150, 445, 405, 469))],
                      [second, ('H.I.F専用H.I.F専用', .99, (150, 239, 405, 261))], []):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                item = memory._read_abilities(self.picker, NS(img=None, boxes=[badge, first, *wrong, *tiles()]))
                skills.read(item, [item['ability']])
