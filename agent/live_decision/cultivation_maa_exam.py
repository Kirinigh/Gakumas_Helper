"""Hiro's cultivation scenario fields over Maa's shared live exam executor."""
from __future__ import annotations

import re
import csv
import json
import time
from types import SimpleNamespace
from pathlib import Path
from datetime import datetime
from functools import cache, partial, cached_property
from itertools import product
from collections import Counter, defaultdict
from dataclasses import asdict, replace, dataclass

import cv2

from agent.p_item_recognition.identity import local_counter_keys

from .upgrade import compact_ocr_text
from .exam_hud import valid_stamina, read_lesson_goal, read_exam_ranking, exam_failed_header, lesson_turns_shown
from .item_hud import COMPACT, REGULAR, HAJIME_LESSON_LAYOUTS, observe_frame, load_hud_references, read_bound_item_uses
from .exam_loop import ExamNoProgress
from .live_core import schedule as exam_schedule
from .drink_icons import EVENT_GREEN_JUICE_ID, load_default_drink_icons
from .item_catalog import cultivation_item_forms
from .live_core.hud import note_items, live_ranking, note_ranking, schedule_texts, read_multiplier
from .hif_upstream_ui import HIF_SKIP_RECOGNITION
from .opening_support import opening_support_upgrade_visible
from .idol_road_battle import _wire_card, read_idol_road_live_ranking
from .idol_road_native import NativeTowerRules, LessonDrawInventory
from .idol_road_status import VisibleStatus, read_hajime_lesson_concentration
from .live_core.finals import HIF_MODES
from .live_core.master import read_master_tables
from .high_score.kernel import PythonNiaProKernel
from .idol_road_runtime import ATTRIBUTES
from .idol_road_runtime import TowerFrame as TowerFrame
from .idol_road_timeline import TowerTurnHint
from .live_core.maa_host import TowerScreen as TowerScreen
from .live_core.maa_host import MaaBattleHost, _data, read_exam_card_catalog
from .idol_road_formation import FormationIdol
from .high_score.contracts import PlanType, ActionKind
from .high_score.catalog_v2 import compile_item_catalog, compile_drink_catalog
from .live_core.cultivation import sync_audition_rates
from .high_score.tower_gnrpa import load_native_tower
from .high_score.gkms_master_forms import PLAN_CODES

HAJIME_LEGEND = 'produce-006'
_HAJIME_MODES = {'produce-001', 'produce-002', 'produce-003', HAJIME_LEGEND}
_DECK_UNVERIFIED = 'cultivation_hajime_opening_deck_unverified'

_CARD_INVENTORY_CHANGES = {
    'CARD_AUTO_PROCESS', 'CARD_CHANGE', 'CARD_CUSTOMIZE', 'CARD_DELETE', 'CARD_UPGRADE',
    'INTERVAL_DELETE', 'INTERVAL_UPGRADE', 'SHOP_DELETE', 'SHOP_UPGRADE',
}
_CARD_INVENTORY_ACTIONS = {'ChangeCard', 'CustomizeCard', 'EnhanceCard', 'IntervalChangeCard',
                           'IntervalUpgradeCard', 'RemoveCard', 'ShopUpgradeCard'}


def _lesson_card_form(wire, grade):
    if isinstance(wire, str) and wire.startswith('p_card-') and type(grade) is int and grade >= 0:
        return wire, grade
    return None


def initial_lesson_draw_copies(catalog, *, produce, idol):
    """Count the fixed base cards. The idol's rank and selected memories are separate evidence."""
    from agent.production.state import events as state_events

    if produce not in _HAJIME_MODES or not isinstance(idol, str):
        return Counter()
    try:
        idol = idol.replace('i_card-skin-', 'i_card-', 1)
        idol_row = catalog.one('IdolCard', idol)
        effect = idol_row['examEffectType']
        rows = [row for row in catalog.rows('ProduceInitialDeck')
                if row['produceId'] == produce and row['examEffectType'] == effect]
        if len(rows) > 1:
            return Counter()
        deck_id = rows[0]['examInitialDeckId'] if rows else idol_row['examInitialDeckId']
        deck = catalog.one('ExamInitialDeck', deck_id)
        wires = deck['produceCardIds']
        grades = deck.get('produceCardUpgradeCounts') or ()
        if not isinstance(wires, (tuple, list)) or not isinstance(grades, (tuple, list)) or len(grades) > len(wires):
            return Counter()
        forms = [_lesson_card_form(wire, grades[index] if index < len(grades) else 0)
                 for index, wire in enumerate(wires)]
        if None in forms:
            return Counter()
        if replacement := state_events.IDOL_START_CHANGE.get(idol):
            sources, target, grade = replacement
            for index, (wire, _) in enumerate(forms):
                if wire in sources:
                    form = _lesson_card_form(target, grade)
                    if form is None:
                        return Counter()
                    forms[index] = form
                    break
        return Counter(forms)
    except (AttributeError, ImportError, KeyError, TypeError, ValueError, RuntimeError):
        return Counter()


def _lesson_changed_card(event):
    args = event.get('args') or {}
    kind = event['kind']
    if kind in ('CARD_AUTO_PROCESS', 'UNMODELED_CHANGE'):
        return None, None
    if kind == 'CARD_CHANGE':
        return args.get('remove_card_id'), args.get('remove_upgrade')
    grade = args.get('upgrade')
    if kind in ('CARD_UPGRADE', 'INTERVAL_UPGRADE', 'SHOP_UPGRADE') and event.get('origin') == 'observed':
        if (event.get('ref') or {}).get('page') == 'UPGRADE_RESULT' and type(grade) is int and grade > 0:
            grade -= 1
        elif args.get('source') != 'memory':
            grade = None
    return args.get('card_id'), grade


def confirmed_lesson_draw_copies(position_path, *, starting_copies=None):
    """Keep a lower bound of exact forms supported by the same run's trace."""
    if position_path is None:
        return None
    inventory = Counter(starting_copies or {})
    offered = {}
    acquired = set()
    changes = set()
    entries = 0
    try:
        with position_path.with_name('steps.jsonl').open(encoding='utf-8') as steps:
            for line in steps:
                entry = json.loads(line)
                entries += 1
                execution = entry.get('execution') or {}
                executed = execution.get('ok') is True
                action = execution.get('action') or {}
                action_kind, action_args = action.get('kind'), action.get('args') or {}
                mutation_expected = executed and not action_args.get('cancel') and (
                    action_kind in _CARD_INVENTORY_ACTIONS
                    or action_kind == 'ShopBuy' and action_args.get('service') in ('delete', 'upgrade', 'change'))
                events = entry.get('events', ())
                mutations = [event for event in events
                             if (event.get('kind') in _CARD_INVENTORY_CHANGES or event.get('kind') == 'UNMODELED_CHANGE'
                                 and 'deck' in str((event.get('args') or {}).get('field', 'deck')))
                             and (event.get('origin') != 'action' or executed and not action_args.get('cancel'))]
                if mutations or mutation_expected:
                    # A later acquisition result may predate this change. Only credit new pairs.
                    offered.clear()
                if mutation_expected and not any(event.get('origin') == 'action' for event in mutations):
                    inventory.clear()
                for event in mutations:
                    wire, grade = _lesson_changed_card(event)
                    if not isinstance(wire, str) or not wire.startswith('p_card-'):
                        inventory.clear()
                        continue
                    ref = event.get('ref') or {}
                    change = (event.get('seq') if event.get('origin') == 'action' else ref.get('paired'))
                    form = _lesson_card_form(wire, grade)
                    # Charge a paired mutation once. Conflicting targets still
                    # each lose a possible copy from their lower bound.
                    affected = (form,) if form else tuple(key for key in inventory if key[0] == wire)
                    for key in affected:
                        receipt = change, key
                        if type(change) is not int or receipt not in changes:
                            inventory[key] -= 1
                            if type(change) is int:
                                changes.add(receipt)
                for event in events:
                    kind = event.get('kind')
                    if kind not in ('CARD_ACQUIRE', 'SHOP_BUY'):
                        continue
                    args = event.get('args') or {}
                    form = _lesson_card_form(args.get('card_id'), args.get('upgrade'))
                    if form is None or mutations or mutation_expected:
                        continue
                    if (event.get('origin') == 'action' and executed and not action_args.get('cancel')
                            and type(event.get('seq')) is int):
                        offered[event['seq']] = form
                    if event.get('origin') == 'observed' and event.get('confirmed') is True:
                        choice = (event.get('ref') or {}).get('paired')
                        if type(choice) is int and choice not in acquired and offered.pop(choice, None) == form:
                            acquired.add(choice)
                            inventory[form] = max(0, inventory[form]) + 1
                        elif type(choice) is not int and kind == 'CARD_ACQUIRE' and args.get('memory_effect') is True:
                            # Hiro journals the original observation even when
                            # it could be an upgrade of an existing lower form.
                            wire, grade = form
                            for key in inventory.keys():
                                if key[0] == wire and key[1] < grade:
                                    inventory[key] -= 1
                            offered = {seq: picked for seq, picked in offered.items() if picked[0] != wire}
    except (OSError, ValueError, AttributeError, TypeError):
        return None
    return +inventory if entries else None


_MODES = _HAJIME_MODES | {'produce-004', 'produce-005'}
_PHASES = {'mid1': 'AUDITION_MID1', 'mid2': 'AUDITION_MID2', 'final': 'AUDITION_FINAL'}
_MASTER_PHASES = {'mid1': 'ProduceStepType_AuditionMid1', 'mid2': 'ProduceStepType_AuditionMid2',
                  'final': 'ProduceStepType_AuditionFinal'}
_ATTRS = {'ボーカル': 'vocal', 'ダンス': 'dance', 'ビジュアル': 'visual'}
_PLANS = {f'ProducePlanType_Plan{code - 1}': PlanType(name) for name, code in PLAN_CODES.items()}
_SHARED_HAJIME_LESSON = re.compile(
    r'p_step_lesson_level-(?:produce_)?(00[123])-plan\d(?:-aggressive)?-(normal|sp|hard)-\d+'
)


def _shared_hajime_lesson_rows(lookup, idol, kind, clear):
    """Prefer the idol's rows before checking the shared Hajime levels."""
    modes = ('produce-003',) if kind == 'hard' else ('produce-001', 'produce-002', 'produce-003')

    def rows(owner):
        return [row for mode in modes
                for row in lookup(mode, owner, kind, clear)
                if (match := _SHARED_HAJIME_LESSON.fullmatch(row['id']))
                and match.groups() == (mode.removeprefix('produce-'), kind)]

    return rows(idol) or rows(None)


def _confirmed_final_hard_choice(position_path, attr, parameter, stamina):
    if position_path is None or type(parameter) is not int or type(stamina) is not int:
        return False
    try:
        rows = position_path.with_name('steps.jsonl').read_text(encoding='utf-8').splitlines()
        last = json.loads(rows[-1])
        observation, execution = last['observation'], last['execution']
        fields = observation['fields']
        action = execution['action']
        args = action['args']
        selected = [option['center'] for option in fields['options'] if option['attr'] == attr
                    and option['option'] == 'training' and option.get('oikomi') is True]
        return (observation['page']['name'] == execution['page_before'] == 'ACTION_SELECT'
                and fields['exam_next'] == 'final' and fields['weeks_left'] == 1
                and fields['params'][attr] == parameter and fields['stamina'] == stamina
                and execution['ok'] is True and execution['expected_transition'] is True
                and execution['page_after'] in ('DIALOG', 'PRACTICE', 'HIF_EXAM')
                and action['kind'] == 'ProduceNext' and args['option'] == 'training' and args['attr'] == attr
                and len(selected) == 1 and execution['taps'] == selected)
    except (OSError, IndexError, KeyError, TypeError, ValueError, AttributeError):
        return False


@dataclass
class CultivationEntry:
    produce: str
    idol: str
    max_stamina: int | None
    parameters: tuple[int, int, int] | None = None
    round_key: str | None = None
    audition_number: int | None = None
    lesson_kind: str | None = None


def cultivation_master():
    return read_master_tables('Character', 'IdolCard', 'ProduceStepAuditionDifficulty', 'ProduceExamBattleConfig')


def _observe_item_rail(context, image, layouts):
    refs, crosswalk = load_hud_references(_data('hif_item_icons'), frozenset())
    return max((observe_frame(context, image, layout, refs, crosswalk) for layout in layouts),
               key=lambda rows: sum(bool(row['accepted_asset']) for row in rows))


def _text(row):
    return compact_ocr_text(row.text)


def _y(row):
    return row.box[1] + row.box[3] // 2


def read_cultivation_briefing(rows):
    """Hiro's stage and vote tier from the expanded, selected audition."""
    head = ''.join(_text(row) for row in rows if _y(row) < 290)
    if not re.search(r'オーディション|試験', head):
        return None, None
    phase = ('final' if '最終' in head else 'mid2' if re.search(r'[2２]次|中間[2２]', head)
             else 'mid1' if re.search(r'[1１]次|中間', head) else None)
    start = next((row for row in rows if 'オーディション開始' in _text(row)), None)
    if start is None:
        return phase, None
    votes = []
    for row in rows:
        if _y(row) < 700 or not 250 <= row.box[0] + row.box[2] // 2 <= 470:
            continue
        label = _text(row)
        match = re.search(r'([0-9,]+)以上', label)
        if match or '条件なし' in label:
            votes.append((_y(row), int(match[1].replace(',', '')) if match else 0))
    chosen = {n for y, n in votes if 0 < y - _y(start) < 120}
    order = sorted({n for _, n in votes})
    return phase, order.index(chosen.pop()) + 1 if len(chosen) == 1 and (0 in order or len(order) > 1) else None


def _stamina(rows):
    labels = [row for row in rows if '体力' in _text(row)]
    values = set()
    for row in rows:
        if '体力' not in _text(row) and not any(abs(_y(row) - _y(label)) <= 28 for label in labels):
            continue
        match = re.search(r'(?:最大体力|体力)[+：:]?(\d{2,3})$|\d{1,3}[/／](\d{2,3})$', _text(row))
        if match:
            values.add(int(match[1] or match[2]))
    return next(iter(values)) if len(values) == 1 else None


def _parameters(rows):
    values = {}
    for label, attr in _ATTRS.items():
        found = set()
        for row in rows:
            match = re.fullmatch(label + r'[:：]?(\d{1,5})', _text(row))
            if match:
                found.add(int(match[1]))
            elif label == _text(row):
                found.update(int(_text(value)) for value in rows if value.box[0] > row.box[0]
                    and abs(_y(value) - _y(row)) <= 16 and re.fullmatch(r'\d{1,5}', _text(value)))
        if len(found) == 1:
            values[attr] = found.pop()
    return tuple(values[attr] for attr in ATTRIBUTES) if len(values) == 3 else None


def read_cultivation_entry(rows, produce, tables):
    if produce not in _MODES:
        raise ValueError('cultivation_exam_scenario_unknown')
    return CultivationEntry(produce, cultivation_idol(rows, tables, localized=True), _stamina(rows), _parameters(rows))


@cache
def _translated_card_titles(path):
    """Use the same name and song pairs as sync_cards.py, including its untranslated song fallback."""
    catalog = json.loads(path.read_text(encoding='utf-8-sig'))
    return tuple(
        (compact_ocr_text(card['偶像中文']), compact_ocr_text(title),
         (card['偶像名称'], card['歌曲名称']))
        for group in catalog.values() if isinstance(group, list)
        for card in group
        for title in (card['歌曲中文'] or card['歌曲名称'], *card.get('歌曲中文别名', ()))
    )


def localized_cultivation_idol(values, tables, *, ordered=False):
    """A known title/name layout must match its fields, not just the set of words."""
    words = tuple(compact_ocr_text(value).strip('[]【】') for value in values)
    names = set(words)
    catalog = _data('idols_cards.json')
    if not catalog.is_file():
        return None
    matches = {original for name, song, original in _translated_card_titles(catalog)
               if name in names and song in names and (not ordered or (name, song) == words)}
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError('cultivation_exam_launch_idol_unread')
    return cultivation_idol([SimpleNamespace(text=value) for value in matches.pop()], tables)


def cultivation_idol(rows, tables, *, localized=False):
    names = {_text(row).strip('[]【】') for row in rows}
    text = ' '.join(names)
    people = {row['id'] for row in tables['Character']
              if ''.join((row['lastName'] + row['firstName']).split()) in text}
    idols = {row['id'] for row in tables['IdolCard']
             if row['characterId'] in people and any(
                 name == (title := compact_ocr_text(row['name']))
                 or f'({title})' in name or f'「{title}」' in name or f'[{title}]' in name for name in names)}
    # A frame can contain both languages. A matching original title cannot
    # override a conflicting translated title for another P card.
    if localized and (translated := localized_cultivation_idol(names, tables)) is not None:
        idols.add(translated)
    if len(idols) != 1:
        raise ValueError('cultivation_exam_launch_idol_unread')
    return idols.pop()


def _cultivation_card_catalog(plan, produce):
    cards = read_exam_card_catalog(plan, native=True)
    if produce == 'produce-008':
        # HIF exchanges can put a different plan's card in a real hand. Keep
        # the idol's plan for artwork, drinks and policy, but let Hiro's
        # recognized IDs bind to their own native master rows in both rounds.
        for other in PlanType:
            if other is not plan:
                for cid, card in read_exam_card_catalog(other, native=True).items():
                    if card.plan is other:
                        cards.setdefault(cid, card)
    return cards


def bind_audition(entry, turns, tables, master, audition_row, score_bonus_permils, *, observed_bonus=None):
    """Bind the selected idol, mode and exam in Hiro's engine master."""
    idol, = [row for row in tables['IdolCard'] if row['id'] == entry.idol]
    rows = [row for row in tables['ProduceStepAuditionDifficulty']
            if row['id'] == idol['produceStepAuditionDifficultyId'] and row['produceId'] == entry.produce]
    configs = {row['id']: row for row in tables['ProduceExamBattleConfig']}
    phases = (entry.round_key,) if entry.round_key else tuple(_PHASES)
    candidates = []
    for phase in phases:
        for row in rows:
            config = configs.get(row['produceExamBattleConfigId'])
            if (row['stepType'] == _MASTER_PHASES[phase] and config and int(config['turn']) == turns
                    and (entry.audition_number is None or int(row['number']) == entry.audition_number)):
                candidates.append((phase, row))
    if len(candidates) != 1:
        raise ValueError('cultivation_exam_audition_binding_ambiguous')
    phase, local = candidates[0]
    row = audition_row(entry.idol, entry.produce, phase, int(local['number']))
    config = master.battle_config(row['produceExamBattleConfigId'])
    if not config or config['turn'] != turns or (observed_bonus is None and entry.parameters is None):
        raise ValueError('cultivation_exam_audition_configuration_unread')
    bonus = (observed_bonus if observed_bonus is not None
             else score_bonus_permils(row['produceExamBattleConfigId'], entry.parameters))
    if isinstance(bonus, dict):
        bonus = tuple(int(bonus.get(i, bonus.get(str(i)))) for i in (1, 2, 3))
    return dict(step=_PHASES[phase], crit=[int(config[k]) for k in ATTRIBUTES]), tuple(bonus), row


def _lesson_attribute(image):
    from agent.production.vision import hajime as vision_hajime

    attr = vision_hajime.lesson_attr(image)
    return {'Vo': 'vocal', 'Da': 'dance', 'Vi': 'visual'}.get(attr)


def read_opening_schedule(image, *, texts=None):
    """Use Hiro's schedule reader and reread only the missing multiplier cells."""
    from agent.production.vision import ocr
    from agent.production.vision import schedule as vision
    if texts is None:
        texts = ocr.screen_texts(image)
    texts = schedule_texts(vision, texts)
    panel = vision.read_schedule_panel(image, texts)
    if panel is None:
        return None
    known = panel.get('permil') or {}
    if len(known) == 3:
        return panel
    top, bottom = vision.PERMIL_Y
    for attr, (left, right) in zip(('Vo', 'Da', 'Vi'), vision.PERMIL_X, strict=True):
        if attr in known:
            continue
        rows = ocr.screen_texts(image, (left, top, right - left, bottom - top), scale=3.0)
        if rows:
            texts = [row for row in texts if not (left <= row.rect.center.x < right
                    and top <= row.rect.center.y <= bottom)] + rows
    reread = vision.read_schedule_panel(image, schedule_texts(vision, texts))
    if reread is not None:
        added = {attr: value for attr, value in (reread.get('permil') or {}).items() if attr not in known}
        panel['permil'] = {**known, **added} or None
    return panel


def _hajime_schedule_controls(texts, close):
    x, y = close
    return [row for row in texts if row.text.strip() in {'X', 'x', '×', '✕', '✖'}
            and abs(row.rect.center.x - x) <= 25 and abs(row.rect.center.y - y) <= 25]


def _hajime_schedule_heading(texts):
    return {int(match[1]) for row in texts if 35 <= row.rect.center.x <= 350
            and 120 <= row.rect.center.y <= 170
            and (match := re.fullmatch(r'現在(\d{1,2})ターン目', compact_ocr_text(row.text)))}


def read_current_hajime_schedule(image, label):
    """Read an open audition schedule even after its past rows turn gray."""
    from agent.production.vision import ocr as vision_ocr

    stage = {'hajime-mid1': '中間試験突破', 'hajime-final': '最終試験突破'}.get(label)
    if stage is None or getattr(image, 'shape', ()) != (1280, 720, 3):
        return None
    from agent.production.vision import schedule as vision
    texts = vision_ocr.screen_texts(image)
    heading = _hajime_schedule_heading(texts)
    conditions = {compact_ocr_text(row.text) for row in texts if 35 <= row.rect.center.x <= 645
                  and 165 <= row.rect.center.y <= 215 and compact_ocr_text(row.text).endswith(stage)}
    if len(heading) != 1 or len(conditions) != 1 or len(_hajime_schedule_controls(texts, vision.CLOSE)) != 1:
        return None
    panel = read_opening_schedule(image, texts=texts)
    if panel is None or panel.get('current_turn') not in heading or panel.get('pass_text') not in conditions:
        return None
    multipliers = panel.get('permil') or {}
    rows = panel.get('rows') or {}
    if (next(iter(heading)) <= 0 or not all(type(multipliers.get(attr)) is int and multipliers[attr] > 0
                                         for attr in ('Vo', 'Da', 'Vi'))
            or any(rows.get(offset) not in multipliers for offset in (0, 1))):
        return None
    return panel


def close_observed_schedule(before, *, expect, shoot, tap, clock, sleep):
    """Reuse the verified panel as Hiro's pre-click frame and close it once."""
    from agent.production.exec import step
    from agent.production.exec import schedule_probe as schedule

    def frames():
        yield before
        while True:
            yield shoot()

    return step.press('schedule_probe_close_x', schedule.CLOSE_X, kind='advance', retries=0, settle=False,
                      expect=expect, timeout=schedule.CLOSE_WAIT, shoot=frames().__next__, click=tap, clock=clock, sleep=sleep)


def close_held_hajime_schedule(shoot, tap, sleep, label):
    """Close a positively identified schedule once and require the audition underneath."""
    first = shoot()
    panel = read_current_hajime_schedule(first, label)
    if panel is None:
        return None
    sleep(0.2)
    second = shoot()
    checked = read_current_hajime_schedule(second, label) if second is not first else None
    if checked is None or any(checked[key] != panel[key] for key in ('current_turn', 'pass_text', 'permil')):
        return None
    rows, checked_rows = panel['rows'], checked['rows']
    if any(rows[index] != checked_rows[index] for index in rows.keys() & checked_rows.keys()):
        return None

    from agent.production.exec import schedule_probe as schedule
    from agent.production.vision import ocr
    from agent.production.devices import active

    def audition_visible(image):
        if (getattr(image, 'shape', ()) != (1280, 720, 3) or not schedule.back_in_exam(image)
                or schedule.screen_diff(second, image) < schedule.CHANGED_MIN):
            return False
        texts = ocr.screen_texts(image)
        return not (_hajime_schedule_heading(texts) or _hajime_schedule_controls(texts, schedule.CLOSE_X))

    result = close_observed_schedule(second, expect=audition_visible, shoot=shoot, tap=tap, clock=active.clock, sleep=sleep)
    if not result.ok:
        raise ValueError('cultivation_hajime_schedule_close_unverified')
    return result.img, {**checked, 'rows': {**rows, **checked_rows}}


def read_lesson_result(rows, attribute):
    """Close a lesson on its actual gained value, including a split score row."""
    headers = sorted((row for row in rows if _y(row) < 450), key=lambda row: row.box[0])
    titles = (''.join(_text(part) for part in headers if abs(_y(part) - _y(row)) <= 16)
              for row in headers if re.search(r'レッスン|PERFECT|CLEAR', _text(row)))
    if not any(re.search(r'レッスン(?:結果|完了)|(?:PERFECT|CLEAR)(?!まで)', text) for text in titles):
        return None
    label = next((name for name, value in _ATTRS.items() if value == attribute), None)
    gain = r'獲得スコア[+:：]?|獲得値[+:：]?'
    if label is not None:
        gain += rf'|{label}\+'
    output = set()
    names = ('獲得スコア', '獲得値', label)
    for row in rows:
        text = _text(row)
        if match := re.fullmatch(rf'(?:{gain})([0-9,]+)', text):
            output.add(int(match[1].replace(',', '')))
        if text in names:
            pattern = r'\+[0-9,]+' if text == label else r'\+?[0-9,]+'
            output.update(int(_text(value).lstrip('+').replace(',', ''))
                          for value in rows if value.box[0] > row.box[0] and abs(_y(value) - _y(row)) <= 16
                          and re.fullmatch(pattern, _text(value)))
    return dict(rank=None, score=output.pop()) if len(output) == 1 else None


def pending_exam_panel(context, image, saved):
    from .exam_hud import battle_choice_buttons
    from .inventory import _inventory_ocr
    from .live_core.dialogs import resolve_overlay

    pending = saved.get('pending')
    if not pending:
        return None
    kind = ActionKind(pending['action']['kind'])
    reader = SimpleNamespace(context=context, ocr=lambda frame, **kw: _inventory_ocr(context, frame, 'IdolRoadOCR', **kw))
    overlay = resolve_overlay(reader, image, kind=kind, restoring=battle_choice_buttons(image) is None)
    progress = pending.get('choice_progress') or {}
    moving = ((pending.get('move_limit') and pending.get('awaiting_choice_close'))
              or progress.get('steps', {}).get('confirm', {}).get('job'))
    if overlay is not None:
        if overlay.reason == 'move-limit' and not moving:
            return None
        # Interrupts belong to the route. Never infer a selected card through an unrelated dialog.
        return {'auxiliary': 'cancel', 'dialog-confirm': 'confirmation', 'drink-use': 'drink',
                'choice': 'choice', 'detail-close': 'detail'}.get(overlay.phase)
    if moving:
        from .idol_road_choice import move_limit_prompt

        if move_limit_prompt(image, read_ocr=reader.ocr):
            return 'choice'
    if kind is ActionKind.PLAY_CARD and any(
            MaaBattleHost._hif_has_select(context, image, tuple(box)) for box in saved['boxes']):
        return 'select'
    return None


class CultivationMaaExam(MaaBattleHost):
    """Reuse the actual card, drink, secondary-choice and receipt loop."""

    shared_exam = True
    opening_bonus = None
    capture_exam = None

    @cached_property
    def capture(self):
        capture = super().capture

        def grab():
            callback = self.capture_exam
            return capture() if callback is None else callback(capture)

        return grab

    def __init__(self, context, verify_input, *, log, entry, algorithm, client_size, score_reader):
        super().__init__(context, verify_input, log=log)
        self.entry, self.algorithm, self.client_size = entry, algorithm, client_size
        self.score_reader = score_reader
        self.lesson = None
        self.lesson_base = None
        self._lesson_successor_observation = None
        self._confirmed_lesson_copies = None
        self._lesson_opening_bases = None
        self._lesson_opening_items = {}
        self.position_path = None
        self.position_owner = None

    def exam_position_cache(self):
        return self if getattr(self, 'position_path', None) is not None else None

    def _write_position(self, record):
        from agent.route.ownership import write_hif_record

        try:
            write_hif_record(self.position_path, record, retry_publication=True)
        except OSError as error:
            # These records identify dispatched inputs across Maa tasks. A
            # failed write cannot be treated as an optional tower cache miss.
            raise RuntimeError(f'cultivation_exam_record_write_failed: {error}') from error

    def record_position(self, position):
        if position is None:
            # A communication or stage-animation tap does not spend an action.
            # The ordinary fresh-frame check still applies on restart.
            return
        stage = self.native_rules.stage
        if recovered := getattr(self.native_session, 'recovered_item_uses', None):
            # Recovered items join the rules after the initial counter binding.
            numbers = local_counter_keys(self._item_form_wires)
            for key, wire in self.native_rules.items:
                if wire in recovered:
                    self.item_uses.setdefault(key, recovered[wire])
                    if wire in numbers:
                        self._counter_keys[numbers[wire]] = key
            self._lesson_opening_items = {}
        binding = dict(exam=self.native_session.exam, plan=self.loadout.idol.plan.value,
                       turns=self.loadout.overview.turns, multipliers=self.multipliers,
                       max_stamina=self.entry.max_stamina, lesson=self.lesson, lesson_base=self.lesson_base,
                       stage=stage.identity if stage else None, items=self.item_uses, deck=self.deck_ids,
                       timeline=[asdict(row) for row in self.timeline.values()])
        if self.lesson is None and getattr(self, 'multiplier_sources', None):
            binding.update(multiplier_sources=self.multiplier_sources,
                           base_multipliers=getattr(self, '_base_multipliers', None))
        frame = self.live_screen.observation
        self._write_position(dict(position, binding=binding, label=self.exam_label(binding['exam']),
            frame_id=frame.frame_id, run=self.position_owner, skip_recovery=frame.skip_recovery, end_available=frame.end_available,
            boxes=self.live_screen.boxes,
            faint_slots=[row.slot for row in frame.status_slots if row.faint],
            explicit_upgrade_slots=sorted(frame.explicit_upgrade_slots)))
        self.pending_record = None

    def _read_position(self):
        return json.loads(self.position_path.read_bytes())

    def click(self, point, *, purpose):
        if getattr(self.context.tasker, 'stopping', False) is True:
            raise ExamNoProgress('maa_exam_stopped')
        return super().click(point, purpose=purpose)

    def _legacy_lesson_opening_bases(self, saved):
        """Recover omitted opening evidence from this course's original stop image."""
        if self.lesson is None or self.entry.produce not in _HAJIME_MODES:
            return None
        label = saved['label']
        course = {'vocal': 'Vo', 'dance': 'Da', 'visual': 'Vi'}[self.timeline[1].attribute]
        from agent.production.runtime import hajime
        opened = first_exam = None
        try:
            with self.position_path.with_name('steps.jsonl').open(encoding='utf-8') as steps:
                for line in steps:
                    entry = json.loads(line)
                    execution = entry.get('execution') or {}
                    action = execution.get('action') or {}
                    args = action.get('args') or {}
                    if execution.get('ok') is True and action.get('kind') == 'ProduceNext':
                        opened = first_exam = None
                        observation = entry.get('observation') or {}
                        options = (observation.get('fields') or {}).get('options') or []
                        chosen = hajime.lesson_label(course, SimpleNamespace(sp=args.get('sp')), options)
                        if (execution.get('taps') and args.get('option') == 'training'
                                and args.get('attr') == course and chosen == label):
                            opened = entry['t']
                    observation = entry.get('observation') or {}
                    session = (entry.get('state') or {}).get('exam_session') or {}
                    if (opened is not None and first_exam is None and session.get('label') == label
                            and (observation.get('page') or {}).get('name') == 'HIF_EXAM'):
                        first_exam = observation
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return None
        if not isinstance(opened, (float, int)) or first_exam is None:
            return None
        first_exam_time = first_exam.get('t')
        if not isinstance(first_exam_time, (float, int)):
            return None
        fields = first_exam.get('fields') or {}
        hand = fields.get('hand') or ()
        if (fields.get('remaining_turns') != saved['binding']['turns'] or fields.get('score') != 0
                or fields.get('estimated_upgrade_slots') != [] or len(hand) != 3
                or [card.get('slot') for card in hand] != list(range(3))):
            return None
        archive = getattr(self, '_lesson_archive_dir', Path(__file__).resolve().parents[2] / 'debug/on_error')
        native_cards = {card['guid']: card for card in json.loads(saved['native'])['cards']}
        proof = None
        item_proof = None
        for path in archive.glob('*_ProduceHiroCampaignEntry.png'):
            try:
                captured = datetime.strptime(path.name.split('_', 1)[0], '%Y.%m.%d-%H.%M.%S.%f').timestamp()
            except ValueError:
                continue
            if not opened <= captured <= first_exam_time:
                continue
            image = cv2.imread(str(path))
            initial = self.observe_live(image) if image is not None else None
            if initial is None or self.read_lesson_goal(image) != self.lesson:
                continue
            frame = initial.observation
            if ((frame.turns, frame.stamina, frame.genki, frame.score, frame.hand) != (
                    fields['remaining_turns'], fields.get('hp'), fields.get('genki'), fields['score'],
                    tuple(card['card_id'] for card in hand)) or frame.estimated_upgrade_slots):
                continue
            bases = {}
            for slot in self._opening_temporary_upgrade_slots(image, initial) if not self.deck_ids else ():
                guid = f'formation:{slot}'
                card = native_cards.get(guid)
                cid = frame.hand[slot]
                wire, grade = _wire_card(self.kernel, cid, self.kernel.cards[cid].name.endswith('+'), native=True)
                if (grade > 0 and card is not None and card['card_id'] == wire and card['base_upgrade'] == grade
                        and not card['play_count'] and not card['support_upgrades']):
                    bases[guid] = (wire, grade - 1)
            if proof is not None and proof != bases:
                return None
            proof = bases
            if (saved['public']['state']['turn'] == 1 and saved['frame'][:7] == [
                    frame.turns, frame.attribute, frame.score, frame.stamina, frame.genki,
                    list(frame.hand), [list(pair) for pair in frame.drinks]]):
                items = self._opening_held_items(image, saved['binding']['items'])
                if item_proof is not None and item_proof != items:
                    return None
                item_proof = items
        if item_proof:
            self._lesson_opening_items = item_proof
            self.log(dict(event='hajime_lesson_archived_opening_items', exam=label, items=item_proof))
        if proof:
            self.log(dict(event='hajime_lesson_archived_opening_grades', exam=label, cards=proof))
        return proof

    def _late_hif_deal(self, prior, fresh, *, image=None):
        """Recognize a deal that finished after the previous effect was observed."""
        from dataclasses import replace

        frame = fresh.observation
        if (self.entry.produce not in HIF_MODES or not frame.end_available
                or not 0 < len(prior.hand) < len(frame.hand)
                or (frame.turns, frame.attribute, frame.genki, frame.drinks) !=
                (prior.turns, prior.attribute, prior.genki, prior.drinks)
                or (frame.score != prior.score and not (self.native_session
                    and (self.native_session.settling_draw_effects(prior, frame)
                         or self.native_session.late_card_draw(prior, frame))))):
            return None
        # Appending a card covers the right edge of the retained cards. Keep
        # their known grades only when the ordered identities still agree.
        for slot, old in enumerate(prior.hand):
            seen = frame.hand[slot]
            if seen == old:
                continue
            if (slot in prior.estimated_upgrade_slots
                    or (self.kernel.cards[old].base_card_id or old) != (self.kernel.cards[seen].base_card_id or seen)):
                return None
            if slot in frame.explicit_upgrade_slots:
                # A visible first '+' does not rule out a second one behind
                # the incoming card. Check the actual centered name as well.
                if image is None or slot + 1 >= len(fresh.boxes):
                    return None
                box = fresh.boxes[slot]
                if (fresh.boxes[slot + 1][0] >= box[0] + box[2] - 4
                        or self.hiro_visible_grade(image, box, slot, old) is None):
                    return None
        hand = prior.hand + frame.hand[len(prior.hand):]
        estimated = frozenset(i for i in frame.estimated_upgrade_slots if i >= len(prior.hand))
        return replace(fresh, observation=replace(frame, hand=hand, estimated_upgrade_slots=estimated))

    def reobserve_visible(self, image, request, fresh):
        if self.live_screen is not None:
            deal = self._observed_hif_deal(image, request, self.live_screen.observation, fresh)
            if deal is not None:
                return deal
        return super().reobserve_visible(image, request, fresh)

    def _observed_hif_deal(self, image, request, prior, fresh):
        """Resolve the preceding effect before a generic reorder can consume the new hand."""
        session, frame = self.native_session, fresh.observation
        if (self.entry.produce not in HIF_MODES or not session or frame.turns != prior.turns
                or (frame.hand, frame.stamina) == (prior.hand, prior.stamina)):
            return None
        appended = self._late_hif_deal(prior, fresh, image=image)
        if appended is not None:
            # An append leaves the original slots in place, unlike a redeal.
            observed = super().reobserve_visible(image, request, appended)
            if observed is not None:
                return observed
        if (paid := self._late_drink_draw(request, fresh, prior)) is not None:
            return paid
        # A bottle or card can replace the whole row, including all three
        # old slots. Use the same receipt and piles after a process restart.
        if frame.hand != prior.hand and session.provisional_exchange():
            from .live_core.hif_memory import last_consumed_drink

            drink = last_consumed_drink(self.position_path.with_name('steps.jsonl'), self.label, prior,
                                        self.native_rules.drink_forms)
            current = session.observed_exchange(request, frame, drink=drink)
            if drink or current is not None:
                return (current, fresh) if current is not None else None
        return self._late_extended_deal(image, request, fresh)

    def _late_drink_draw(self, request, fresh, prior):
        """Complete a paid draw's HUD and support grades, retaining the original hand identities."""
        from .live_core.hif_memory import last_consumed_drink

        session, frame = self.native_session, fresh.observation
        path = getattr(self, 'position_path', None)
        if (self.entry.produce not in HIF_MODES or not path or not session or not prior
                or frame.stamina >= prior.stamina or frame.score < prior.score
                or (frame.turns, frame.attribute, frame.genki, frame.drinks, len(frame.hand)) !=
                (prior.turns, prior.attribute, prior.genki, prior.drinks, len(prior.hand))):
            return None
        receipt = last_consumed_drink(path.with_name('steps.jsonl'), self.label, prior,
                                      self.native_rules.drink_forms, appended=True)
        if not receipt or receipt[1] != prior.stamina or receipt[1] - frame.stamina != session.draw_drink_cost(receipt[0]):
            return None
        forms = {cid: form for form, ids in self.native_rules.cards.items() for cid in ids}
        hand, grades = list(frame.hand), {}
        for slot, (old, seen) in enumerate(zip(prior.hand, frame.hand, strict=True)):
            if old == seen:
                continue
            if old not in forms or seen not in forms or forms[old][0] != forms[seen][0]:
                return None
            if slot in frame.explicit_upgrade_slots and forms[seen][1] > forms[old][1]:
                grades[slot] = forms[seen][1]
            elif slot not in fresh.visible_titles and slot not in frame.explicit_upgrade_slots:
                hand[slot] = old
            else:
                return None
        updated = replace(frame, hand=tuple(hand))
        current = session.observed_grades(request, updated, grades, visible_titles=fresh.visible_titles)
        if current is None:
            return None
        self.log(dict(event='hif_drink_draw_settled', frame_id=frame.frame_id, drink=receipt[0],
                      stamina=frame.stamina, hand=hand, grades=grades))
        return current, replace(fresh, observation=updated)

    def _late_extended_deal(self, image, request, fresh):
        """Resolve a completed HIF turn animation without another action."""
        session, frame = self.native_session, fresh.observation
        if (self.entry.produce not in HIF_MODES or session is None
                or frame.turns != request.state.turns_remaining or len(frame.hand) < 3
                or not (getattr(session.native, 'extra_turn', 0) or getattr(session, 'followup_play', None))
                or not session.provisional_exchange(request)):
            return None
        # The neighbouring card can hide the entire suffix. Like Hiro, use
        # deck then older discards for such slots, never a guessed downgrade.
        covered = {i for i, (box, right) in enumerate(zip(fresh.boxes, fresh.boxes[1:]))
                   if right[0] < box[0] + box[2] - 4 and i not in frame.explicit_upgrade_slots}
        if image is not None and covered:
            # Even with the right edge hidden, Hiro can measure a grade
            # from the left edge of the centered name. Preserve that evidence.
            hand, measured = list(frame.hand), {}
            for slot in covered:
                box = fresh.boxes[slot]
                known = self.kernel.cards[hand[slot]]
                form = self.hiro_card_id(image, box, slot)
                if form is None or (grade := self.hiro_visible_grade(image, box, slot, form)) is None:
                    continue
                if (self.kernel.cards[form].base_card_id or form) == (known.base_card_id or hand[slot]):
                    hand[slot] = form
                    measured[slot] = grade
            if measured:
                covered.difference_update(measured)
                frame = replace(frame, hand=tuple(hand), estimated_upgrade_slots=frame.estimated_upgrade_slots.difference(measured),
                                explicit_upgrade_slots=frame.explicit_upgrade_slots |
                                {i for i, grade in measured.items() if grade})
                fresh = replace(fresh, observation=frame)
        rebound = session.observed_exchange(request, frame, late_turn=True, covered=covered)
        if rebound is None:
            corrected = self.read_overlapping_forms(image, fresh, session.drawable_card_forms())
            if corrected.observation.hand != frame.hand:
                fresh, frame = corrected, corrected.observation
                rebound = session.observed_exchange(request, frame, late_turn=True, covered=covered)
        if rebound is None:
            return None
        bound = tuple(c.card_id for c in rebound.state.deck.hand)
        if bound != frame.hand:
            inferred = frozenset(i for i in covered if bound[i] != frame.hand[i])
            frame = replace(frame, hand=bound, estimated_upgrade_slots=frame.estimated_upgrade_slots | inferred)
            fresh = replace(fresh, observation=frame)
        if image is not None:
            self._hand_frame(image).reconcile(fresh.boxes, bound, frame.estimated_upgrade_slots)
        self.log(dict(event='hif_late_turn_deal', frame_id=frame.frame_id, remaining=frame.turns,
                      old_hand=tuple(c.card_id for c in request.state.deck.hand), hand=frame.hand, score=frame.score))
        return rebound, fresh

    def restore_committed_exam(self, label):
        from .exam_hud import battle_choice_buttons
        from .exam_loop import ExamSettlement
        from .live_core.hand import retained_idle_hand
        from .live_core.ports import deal_progress, turn_end_in_flight
        from .live_core.rules import require_position_rules
        from .live_core.timing import possible_turn_end
        from .live_core.maa_exam import _settled_exam_frame
        from .live_core.policies import confirmed_dispatch
        from .live_core.receipts import verify_pending_dispatch
        from .idol_road_navigation import TowerLoadoutCache
        from .high_score.decision_box import open_native_decision_box

        if not self.position_path.is_file():
            return False
        saved = json.loads(self.position_path.read_bytes())
        binding = saved['binding']
        exam = binding['exam']
        if (saved['label'] != label or self.algorithm != saved['algorithm']
                or exam['produce'] != self.entry.produce or exam['idol'] != self.entry.idol):
            return False
        require_position_rules(saved)
        self.entry.max_stamina = binding['max_stamina']
        self.lesson, self.lesson_base = binding['lesson'], binding['lesson_base']
        self.timeline = {row['turn']: TowerTurnHint(**row) for row in binding['timeline']}
        self.item_uses = binding['items']
        self.configure_resources(None, PlanType(binding['plan']), binding['turns'], tuple(binding['multipliers']),
                                 binding['stage'])
        self.multiplier_sources = tuple(binding.get('multiplier_sources') or ('checkpoint',) * 3)
        self._base_multipliers = binding.get('base_multipliers')
        self.deck_ids = tuple(binding['deck'])
        state = saved['public']['state']
        if (total := state['turn'] + state['turns_remaining'] - 1) != binding['turns']:
            exam_schedule.bind_public(self, total)
        self._recovered_hand = ((state['turns_remaining'], state['stamina'], state['genki'], state['score']),
                                tuple(saved['frame'][5]))
        pending = saved.get('pending')
        prior = self._prior_frame(saved)
        image = self.capture()
        fresh = self.observe_live(image)
        panel = None
        for reread in (False, True):
            current = TowerLoadoutCache._opening_key(fresh.observation) if fresh is not None else None
            unchanged = current is not None and saved['frame'][:7] == current[:7]
            if pending and pending['job'] and (fresh is None or unchanged or battle_choice_buttons(image) is not None):
                # An already consumed bottle may disappear from the HUD behind
                # its still-open choice panel. The topmost dialog owns the tap.
                panel = pending_exam_panel(self.context, image, saved)
                if (not panel and unchanged and pending.get('taps')
                        and pending['taps'][-1]['phase'] == 'card-deselect'):
                    # The marker has just cleared. Let the exam port verify the
                    # unchanged playable hand and record a miss, without a tap.
                    panel = 'card-deselect'
                if not panel and unchanged and not pending['confirmed']:
                    # A first tap without SELECT or a bottle detail still needs the
                    # running loop's missed-action observation before a new decision.
                    phases = {tap['phase'] for tap in pending['taps']}
                    if phases == {'card-open'}:
                        panel = 'first-card-tap'
                    elif phases == {'drink-open'}:
                        panel = 'first-drink-tap'
            if panel:
                break
            if fresh is not None:
                # A committed tap may still show the old counters for one capture.
                # Reuse the existing read-only settle before declaring it unresolved.
                if reread or not pending or not pending['job'] or pending.get('sending'):
                    break
                if current != saved['frame'] and not (
                        pending['confirmed'] and pending['action']['kind'] == ActionKind.PLAY_CARD.value
                        and possible_turn_end(prior.turns, prior.hand, fresh.observation.turns, fresh.observation.hand,
                                              actions_remaining=state['actions_remaining'])):
                    break
            elif self.result_page_ready(image):
                result = self.read_result_page(image)
                if result and (result['score'] is not None or result.get('failed')):
                    self.recovered_result = ExamSettlement(result['rank'], result['score'], None,
                                                           failed=result.get('failed', False))
                    self.log(dict(event='cultivation_exam_result_restored', exam=label, source_run=saved['run'],
                                  prior_job=(pending or {}).get('job'), frame_id=self.frame_id,
                                  rank=result['rank'], score=result['score'], failed=result.get('failed', False)))
                    return True
            if not reread:
                # Use the running exam's read-only settle for a transition.
                image = _settled_exam_frame(self.capture)
                fresh = self.observe_live(image)
        fresh_key = current
        if fresh_key is None and not panel:
            raise ValueError('当前考试画面与上次已结算的手牌或状态不符。')
        grades, check_exchange = {}, False
        if pending:
            verify_pending_dispatch(pending, choice_panel=panel == 'choice')
        elif saved['frame'][:7] != fresh_key[:7] and not retained_idle_hand(prior, fresh.observation):
            # A turn can finish after the play was already saved. Let the
            # normal idle observer reconcile that deal without another tap.
            if not (exam['produce'] in HIF_MODES and fresh.observation.turns == prior.turns - 1):
                grades = self.verified_hand_grades(image, fresh, prior)
                if not grades:
                    if exam['produce'] not in HIF_MODES or fresh.observation.turns != prior.turns:
                        raise ValueError('当前考试画面与上次已结算的手牌或状态不符。')
                    check_exchange = True
        # A changed status icon also needs a transition from the saved frame.
        # Giving the restored box the new frame ID would reuse it on reobserve.
        reobserve = not pending and self.needs_reobservation(saved, fresh_key)
        before = prior if pending or reobserve else fresh.observation
        if (exam['produce'] in HIF_MODES and not panel
                and (not pending or not pending['confirmed'] and pending['action']['kind'] == ActionKind.PLAY_CARD.value)):
            from .live_core.hif_memory import restore_late_memory

            saved = restore_late_memory(self, saved, prior, fresh)
        self._restored_exam_box, self.native_session = open_native_decision_box(
            self.algorithm, self.native_rules, None, self.loadout, self.observed_types, item_uses={}, statuses=(),
            exam=exam, resumed=(saved, before), label=label, multiplier_sources=self.multiplier_sources)
        if pending:
            if pending['confirmed'] and pending['action']['kind'] == ActionKind.PLAY_CARD.value:
                self._lesson_opening_bases = self._legacy_lesson_opening_bases(saved)
            self.pending_record = saved
            self.bind_dispatched_exam_action(before, saved)
            if not panel and confirmed_dispatch(pending):
                box = self._restored_exam_box
                progress = deal_progress(self, box, fresh)
                if progress.partial or progress.item_pending or turn_end_in_flight(self, box, fresh):
                    # Keep the physical job. Let the normal observer finish
                    # the deal rather than committing a partial hand here.
                    panel = 'turn-ending'
            if not panel:
                panel = self.observe_dispatched_exam_action(image, fresh, before, pending)
            if panel:
                box = self._restored_exam_box
                if (panel == 'choice' and not pending.get('awaiting_choice_close')
                        and self.native_session.pending_choice(box.request, box.pending_action) is None
                        and self.observed_move_choice(image, box.request, box.pending_action, saved) is None):
                    raise ValueError('当前选择页与上次已派发的效果不符。')
                self._saved_exam_frame = None
                self.resume_panel = saved
                self.log(dict(event='cultivation_exam_pending_panel_restored', exam=label, panel=panel,
                              prior_job=pending['job']))
                return True
        else:
            # The live masks choose today's legal moves. OCR of a faint buff
            # can also change; reconcile its current value through the normal
            # idle observation instead of requiring an identical status row.
            if reobserve:
                box = self._restored_exam_box
                exchange = self._observed_hif_deal if check_exchange else None
                if not self.restore_idle_screen(box, saved, prior, image, fresh, grades=grades, exchange=exchange):
                    if check_exchange:
                        raise ValueError('当前考试画面与上次已结算的手牌或状态不符。')
                    raise ValueError('上次考试的状态效果与当前画面无法对账。')
                if box.request.state.turn != state['turn']:
                    self._recovered_hand = None
            else:
                self.live_screen = fresh
        self._saved_exam_frame = None
        sync_audition_rates(self, self.live_screen, box=self._restored_exam_box)
        self.save_committed_exam(self._restored_exam_box.request, self.live_screen.observation)
        self.log(dict(event='cultivation_exam_position_restored', exam=label, algorithm=self.algorithm,
                      source_run=saved['run'], source_frame=saved['frame_id'], prior_job=(pending or {}).get('job'),
                      frame_id=self.live_screen.observation.frame_id, remaining=self.live_screen.observation.turns))
        return True

    def observe_native_successor(self, image, before, action, fresh, previous_frame, *, confirmed,
                                 confirmed_draw_cost_growth=None, confirmed_draw_status_slots=(), draw_inventory=None):
        frame = fresh.observation
        prior = getattr(self, '_lesson_successor_observation', None)
        self._lesson_successor_observation = None
        confirmed_genki = None
        confirmed_full_power = None
        confirmed_draw_copies = None
        confirmed_support_draw = frozenset()
        confirmed_beginning_items = None
        if (confirmed and self.lesson is not None and self.entry.produce in _HAJIME_MODES
                and action.kind is ActionKind.PLAY_CARD and previous_frame.frame_id == before.snapshot_id
                and frame.frame_id != previous_frame.frame_id and frame.turns == previous_frame.turns - 1
                and frame.end_available and frame.hand and not frame.estimated_upgrade_slots):
            # Require two separately captured copies of this complete battle state.
            support_draw = self._opening_temporary_upgrade_slots(image, fresh)
            full_power = dict(frame.statuses).get('full_power')
            opening_items = getattr(self, '_lesson_opening_items', None)
            items = self._matching_opening_item_uses(image) if opening_items else None
            if opening_items and not items:
                return None
            restriction = self._lesson_block_restriction(image) if draw_inventory is not None else None
            observed = (before.snapshot_id, action, replace(frame, frame_id='', status_slots=(), statuses=()),
                        self._hajime_opening_statuses(frame), support_draw, items, restriction)
            self._lesson_successor_observation = (observed, frame.frame_id)
            if prior is not None and prior[0] == observed and prior[1] != frame.frame_id:
                confirmed_genki = (frame.frame_id, frame.genki)
                if full_power is not None:
                    confirmed_full_power = (frame.frame_id, full_power)
                confirmed_support_draw = support_draw
                confirmed_beginning_items = items
                if getattr(self, '_confirmed_lesson_copies', None) is None:
                    starting = initial_lesson_draw_copies(load_native_tower()[1].master().cat,
                                                          produce=self.entry.produce, idol=self.entry.idol)
                    self._confirmed_lesson_copies = confirmed_lesson_draw_copies(
                        getattr(self, 'position_path', None), starting_copies=starting)
                confirmed_draw_copies = (replace(draw_inventory, block_restriction=restriction,
                                                  confirmed_permanent_copies=self._confirmed_lesson_copies)
                                         if draw_inventory is not None else self._confirmed_lesson_copies)
            elif support_draw or full_power is not None or items:
                return None
        from .live_core.cultivation import draw_badges, nia_frame_matches

        with draw_badges(self, image, before, fresh):
            if self.entry.produce in ('produce-004', 'produce-005') and not nia_frame_matches(self, image, before, fresh):
                return None
            observed = super().observe_native_successor(image, before, action, fresh, previous_frame, confirmed=confirmed,
                confirmed_genki=confirmed_genki, confirmed_draw_copies=confirmed_draw_copies,
                confirmed_support_draw=confirmed_support_draw, confirmed_full_power=confirmed_full_power,
                confirmed_opening_bases=getattr(self, '_lesson_opening_bases', None),
                confirmed_beginning_items=confirmed_beginning_items, confirmed_draw_cost_growth=confirmed_draw_cost_growth,
                confirmed_draw_status_slots=confirmed_draw_status_slots if confirmed_genki is not None else ())
            if (observed is None and self.entry.produce in HIF_MODES and action.kind is ActionKind.END_TURN
                    and not confirmed and previous_frame is not None and previous_frame.frame_id == before.snapshot_id
                    and frame.turns == previous_frame.turns and frame.hand != previous_frame.hand):
                from .exam_loop import ExamReobserved

                extended = self._late_extended_deal(image, before, fresh)
                if extended is not None:
                    rebound, fresh = extended
                    self.accept_live_screen(fresh, rebound)
                    return ExamReobserved(rebound)
            return observed

    def observe_dispatched_exam_action(self, image, fresh, before, pending):
        from .exam_loop import ExamReobserved
        from .live_core.hand import same_skip_turn, changed_under_hand
        from .live_core.policies import confirmed_dispatch

        box = self._restored_exam_box
        request, action = box.request, box.pending_action
        confirmed = confirmed_dispatch(pending) if action.kind is ActionKind.PLAY_CARD else bool(pending['confirmed'])
        lesson_confirmation = (getattr(self, 'lesson', None) is not None and self.entry.produce in _HAJIME_MODES
                               and action.kind is ActionKind.PLAY_CARD and pending['confirmed'])

        def reconcile(image, fresh):
            if fresh is None or self.same_live(fresh, self.live_screen):
                return None
            if action.kind is ActionKind.PLAY_CARD and not confirmed:
                return self.reobserve_pending(image, request, action, first_tap=True)
            return self.observe_native_successor(image, request, action, fresh, before, confirmed=confirmed)

        observed = reconcile(image, fresh)
        if (observed is None and fresh is not None and action.kind is ActionKind.END_TURN
                and not confirmed and {tap['phase'] for tap in pending.get('taps', ())} == {'primary'}
                and same_skip_turn(before, fresh.observation)):
            # Preserve the original job. The common loop still checks for a
            # confirmation dialog, turn change or visible SKIP before deciding.
            return 'skip-observation'
        if (observed is None and fresh is not None and action.kind is ActionKind.PLAY_CARD
                and not confirmed and {t['phase'] for t in pending.get('taps', ())} == {'card-open'}
                and changed_under_hand(before, fresh.observation)):
            # One changed HUD does not settle a first tap. Let the ordinary
            # loop see SELECT, an actual play or Hiro's unchanged hand again.
            return 'first-card-tap'
        if observed is None and lesson_confirmation:
            # The stage is still animating while the restored position is read.
            # Let fresh frames settle the old confirmation without resending it.
            for _ in range(4):
                image = self.capture()
                fresh = self.observe_live(image)
                observed = reconcile(image, fresh)
                if observed is not None:
                    break
            if observed is None and fresh is not None:
                observed = self.reconcile_confirmed_lesson(request, action, image, fresh, before, pending)
        if observed is None and fresh is not None:
            observed = self.reconcile_confirmed_audition(request, action, fresh, before, pending)
        if observed is None:
            if lesson_confirmation and fresh is not None:
                frame = fresh.observation
                self.log(dict(event='hajime_lesson_confirmation_unreconciled', job=pending['job'],
                              hand=frame.hand, turns=frame.turns, attribute=frame.attribute, score=frame.score,
                              stamina=frame.stamina, genki=frame.genki, end_available=frame.end_available,
                              statuses=dict(frame.statuses), playable=frame.playable,
                              estimated_upgrade_slots=sorted(frame.estimated_upgrade_slots),
                              explicit_upgrade_slots=sorted(frame.explicit_upgrade_slots),
                              status_slots=[asdict(slot) for slot in frame.status_slots]))
            raise ValueError(f"上次考试输入 {pending['job']} 已派发，当前后态尚不能核销。")
        if isinstance(observed, ExamReobserved):
            box.reobserve_unsubmitted(request, action, observed.request)
        else:
            box.observe_transition(request.state, action, observed)

    def reconcile_confirmed_lesson(self, request, action, image, fresh, previous, pending):
        evidence = self.inspect_confirmed_lesson_growth(image, fresh, previous, pending)
        if evidence is not None:
            growth, frames = evidence
            for image, fresh, slots in frames:
                step = self.observe_native_successor(image, request, action, fresh, previous, confirmed=True,
                    confirmed_draw_cost_growth=growth, confirmed_draw_status_slots=slots)
                if step is not None:
                    return step
        inventory = self._inspect_lesson_draw_inventory(image, fresh, previous, pending, action)
        if inventory is None:
            return None
        previous_turn = getattr(request.state, 'turn', None)
        current_turn = previous_turn + 1 if type(previous_turn) is int else None
        forecast = (self._hajime_hard_forecast(image, fresh.observation.turns, current_turn)
                    if inventory.zones and current_turn is not None
                    and fresh.observation.turns == previous.turns - 1 else None)
        for _ in range(4):
            image = self.capture()
            current = self.observe_live(image)
            if current is None:
                continue
            if not self._same_growth_inspection_screen(current, fresh):
                return None
            confirmed_forecast = (forecast if forecast is not None
                                  and current.observation.frame_id != fresh.observation.frame_id
                                  and forecast == self._hajime_hard_forecast(
                                      image, current.observation.turns, current_turn) else None)
            step = self.observe_native_successor(image, request, action, current, previous, confirmed=True,
                draw_inventory=replace(inventory, future_gimmick=confirmed_forecast) if confirmed_forecast else inventory)
            if step is not None:
                return step
        return None

    def _hajime_hard_forecast(self, image, remaining, current_turn):
        # In MASTER the late HARD course can reuse the previous difficulty's
        # rule. A matching banner only proves the one future row it displays.
        if (not re.fullmatch(r'hajime-lesson-(?:vo|da|vi)-hard', getattr(self, 'label', '') or '')
                or self.entry.produce not in ('produce-002', 'produce-003')
                or self.loadout.idol.plan is not PlanType.ANOMALY
                or len(self.timeline) != 11 or current_turn + remaining - 1 != len(self.timeline)
                or getattr(image, 'shape', ()) != (1280, 720, 3)):
            return None
        horizon = [match for row in self.ocr(image, roi=(85, 142, 164, 42)) if row.score >= .95
                   and (match := re.fullmatch(r'([1-9])ターン後', _text(row)))]
        condition = [match for row in self.ocr(image, roi=(124, 181, 142, 38)) if row.score >= .95
                     and (match := re.fullmatch(r'変更回数([1-9])↓', _text(row)))]
        if len(horizon) != 1 or len(condition) != 1 or not self._hajime_hard_forecast_icon(image):
            return None
        turn = current_turn + int(horizon[0][1])
        if turn > len(self.timeline):
            return None
        threshold = int(condition[0][1]) + 1
        from gakumas_exam.master import E
        from gakumas_exam.triggers import FS, NOT

        master = self.native_rules.master
        groups = {f'p_exam_gimmick-{produce}-exam_concentration_01-lesson_hard-after_mid'
                  for produce in ('produce-002', self.entry.produce)}
        type_name = 'ProduceExamFieldStatusType_ConcentrationChangeCountUp'
        rows = [row for group in groups for row in master.catalog.by_id('ProduceExamGimmickEffectGroup', group)
                if (row.get('startTurn'), row.get('remainingTurn'), row.get('remainingTurnPermil'),
                    row.get('fieldStatusType'), row.get('fieldStatusValue'), row.get('fieldStatusCheckType')) == (
                        turn, 0, 0, type_name, threshold, 'ProduceExamTriggerCheckType_Not')
                and row.get('isPositive') is False and row.get('fieldStatusProduceCardSearchId') == '']
        if len(rows) != 1:
            return None
        row, = rows
        effect = master.get('ProduceExamEffect', row.get('produceExamEffectId')) or {}
        if (effect.get('effectType'), effect.get('effectValue1'), effect.get('effectTurn')) != (
                E('ProduceExamEffectType')['ExamStaminaReduceFix'], 1, 0):
            return None
        return turn, dict(id=row['id'], produceExamEffectId=row['produceExamEffectId'],
                          fieldStatusType=FS['ConcentrationChangeCountUp'], fieldStatusValue=threshold,
                          fieldStatusCheckType=NOT, fieldStatusProduceCardSearchId='')

    @staticmethod
    def _hajime_hard_forecast_icon(image):
        from agent.production.vision import status
        banner = cv2.cvtColor(image[178:226, 50:275], cv2.COLOR_BGR2HSV)
        red_counts = status._red_mask(banner).sum(axis=1)
        if max(red_counts[:10]) < 140 or max(red_counts[-10:]) < 140:
            return False
        icon = image[184:218, 89:127]
        hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
        orange = cv2.inRange(hsv, (10, 83, 172), (34, 255, 255))
        if not 200 <= cv2.countNonZero(orange) <= 400:
            return False
        # The forecast uses a miniature icon over a white banner. Restrict
        # matching to the colored diamond and scale the pinned flame glyph.
        hull = orange.copy()
        hull.fill(0)
        cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(orange)), 1)
        glyph = status._glyph(icon) * hull
        _, templates = status._icon_index()
        alternatives = ('examconcentration', 'examstancelockconcentration',
                        'examconcentrationlessonmultipleadditive', 'examfullpower', 'exampreservation')
        if any(key not in templates for key in alternatives):
            return False
        scores = [max(cv2.minMaxLoc(cv2.matchTemplate(glyph, cv2.resize(
            templates[key][0], (size, size), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED))[1]
            for size in range(16, 25)) for key in alternatives]
        return scores[0] >= .88 and scores[0] - max(scores[1:]) >= .09

    def _inspect_lesson_draw_inventory(self, image, fresh, previous, pending, action=None):
        review = getattr(self, 'review_hajime_deck', None)
        observed = fresh.observation
        if (review is None or not pending['confirmed'] or not self._authorized()
                or observed.turns != previous.turns - 1 or not observed.end_available or not observed.hand
                or observed.estimated_upgrade_slots):
            return None
        native = self.native_session.native
        draw_pile = native.zone('deck')
        reshuffle_possible = bool(native.zone('grave')) and len(draw_pile) < len(observed.hand)
        if self.native_session.unread_formation_cards == 0 and not reshuffle_possible:
            return None
        played_form = self._unverified_lesson_played_form(action)
        if draw_pile and played_form is None and not reshuffle_possible:
            return None
        temporary = self._opening_temporary_upgrade_slots(image, fresh)
        seen_wires = {wire for _, wire, _, _ in native.cards_info()}
        hand_forms = tuple(_wire_card(self.kernel, card, self.kernel.cards[card].name.endswith('+'), native=True)
                           for card in observed.hand)
        if played_form is None and not (seen_wires & {wire for wire, _ in hand_forms}):
            return None
        checked = self._wait_hajime_deck_review_opening(fresh, temporary_slots=temporary, exact_status=False)
        plan_type = next(key for key, plan in _PLANS.items() if plan is self.loadout.idol.plan)
        if reshuffle_possible:
            offhand = set(draw_pile) | set(native.zone('grave'))
            cards = json.loads(native.export_json())['cards']
            copies = Counter(card['card_id'] for card in cards)
            expected = {card['card_id']: {card['base_upgrade']} for card in cards
                        if card['guid'] in offhand and copies[card['card_id']] == 1}
            result = review(plan_type, verify_offhand_forms=expected)
        else:
            result = review(plan_type)
        zones = result.get('zone_witness') or {}
        if (result.get('opened') is not True or result.get('closed') is not True
                or not {'hand', 'lost'} <= zones.keys() or zones.keys() - {'hand', 'deck', 'grave', 'lost', 'hold'}
                or any(zone.get('complete') is not True or type(zone.get('count')) is not int
                       or not isinstance(zone.get('cards'), list) or len(zone['cards']) != zone['count']
                       for zone in zones.values())):
            self.log(dict(event='hajime_lesson_draw_deck_unverified', job=pending['confirmed'],
                          problems=result.get('problems') or ()))
            return None
        rows = [card for zone in zones.values() for card in zone['cards']]
        if self._hajime_deck_ids(rows, allow_customizations=True) is None:
            return None
        hand = zones['hand']['cards']

        def form(card):
            return card['card_id'], card['upgrade']

        def variant(card):
            return tuple(sorted(card.get('customizations', {}).items()))

        panel = self._hajime_deck_ids(hand, allow_customizations=True)
        pairing = self._pair_hajime_opening_hand(observed.hand, panel, temporary) if panel is not None else None
        if pairing is None:
            return None
        permanent = tuple(_wire_card(self.kernel, card, self.kernel.cards[card].name.endswith('+'), native=True)
                          for card in pairing[0])
        normalized = [dict(card) for card in hand]
        for slot in temporary:
            family = permanent[slot][0]
            candidates = [card for card in normalized if card['card_id'] == family
                          and form(card) in (permanent[slot], hand_forms[slot])]
            if len(candidates) != 1:
                return None
            candidates[0]['upgrade'] = permanent[slot][1]
        observed_forms = Counter(permanent)
        if Counter(map(form, normalized)) != observed_forms:
            return None
        variants = defaultdict(set)
        for card in normalized:
            variants[form(card)].add(variant(card))
        if any(len(readings) != 1 for readings in variants.values()):
            return None
        self._wait_hajime_deck_review_opening(checked, temporary_slots=temporary, exact_status=False)
        others = [card for name, zone in zones.items() if name != 'hand' for card in zone['cards']]
        families = Counter(card['card_id'] for card in (*others, *normalized))
        copies = Counter(map(form, (*others, *normalized)))
        customs = {key: dict(next(iter(readings))) for key, readings in variants.items() if () not in readings}
        exact_zones = None
        size = result.get('deck_size')
        if (type(size) is int and size == sum(zone['count'] for zone in zones.values())
                and {'hand', 'deck', 'grave', 'lost'} <= zones.keys() and not zones.get('hold', {}).get('count')):
            exact_zones = {name: tuple((*form(card), variant(card)) for card in zone['cards'])
                           for name, zone in zones.items() if name != 'hand'}
            exact_zones['hand'] = tuple((*key, next(iter(variants[key]))) for key in permanent)
        verified_offhand = frozenset((name, *form(card)) for name, zone in zones.items() if name != 'hand'
                                     for card in zone['cards'] if card.get('offhand_grade_verified') is True
                                     and families[card['card_id']] == 1) if exact_zones else frozenset()
        played = None
        if played_form is not None:
            destinations = [(name, card) for name in ('grave', 'lost') for card in zones.get(name, {}).get('cards', ())
                            if form(card) == played_form]
            if copies[played_form] != 1 or len(destinations) != 1:
                return None
            (name, card), = destinations
            if card.get('customizations'):
                played = played_form, name, card['customizations']
        self.log(dict(event='hajime_lesson_draw_deck_verified', job=pending['confirmed'],
                      zones={name: zone['count'] for name, zone in zones.items()},
                      forms=[(key, copies[key], customs.get(key, {})) for key in observed_forms],
                      played=played, zone_forms=exact_zones, verified_offhand_forms=sorted(verified_offhand)))
        return LessonDrawInventory(copies, families, customs, hand=permanent, played=played, zones=exact_zones,
                                   verified_offhand_forms=verified_offhand)

    def _unverified_lesson_played_form(self, action):
        if action is None or action.card_instance_id is None:
            return None
        native = self.native_session.native
        cards = json.loads(native.export_json())['cards']
        for card in cards:
            if (card['guid'] == action.card_instance_id and not card['play_count']
                    and not any(card[key] for key in ('custom_override', 'customize_counts', 'tmp_upgrade', 'support_upgrades'))):
                form = card['card_id'], card['base_upgrade']
                forms = [(wire, grade) for _, wire, grade, _ in native.cards_info()]
                definition = self.native_rules.master.get('ProduceCard', *form)
                if forms.count(form) == 1 and definition and definition['produceCardCustomizeIds']:
                    return form
                break
        return None

    def _lesson_growth_control(self, image, screen, previous):
        frame = screen.observation
        if (getattr(image, 'shape', ()) != (1280, 720, 3) or frame.turns != previous.turns - 1
                or self.same_live(screen, self.live_screen) or frame.estimated_upgrade_slots or not frame.end_available):
            return None
        native = self.native_session.native
        pile = set(native.zone('deck'))
        copies = Counter((wire, grade) for guid, wire, grade, _ in native.cards_info() if guid in pile)
        duplicates = []
        for slot, cid in enumerate(frame.hand):
            wire, grade = _wire_card(self.kernel, cid, self.kernel.cards[cid].name.endswith('+'), native=True)
            if copies[wire, grade] > 1:
                duplicates.append(slot)
        if len(duplicates) != 1:
            return None
        slot, = duplicates
        x, y, width, height = screen.boxes[slot]
        if width != 192 or height != 248 or abs(y - 884) > 2 or x < 24:
            return None
        # The pinned ExamCardButtonImage layout has a separate growth control
        # over the top-left corner. Aim inside its part above the card body.
        roi = image[y-28:y-3, x-20:x+16]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (38, 100, 140), (90, 255, 255))
        if cv2.countNonZero(green) < 190:
            return None
        return slot, (x - 2, y - 14)

    @staticmethod
    def _same_growth_inspection_screen(left, right):
        fields = ('turns', 'attribute', 'score', 'stamina', 'genki', 'hand', 'drinks', 'playable',
                  'available_drinks', 'end_available', 'explicit_upgrade_slots', 'estimated_upgrade_slots')
        return (len(left.boxes) == len(right.boxes) and all(
                    abs(a - b) <= 2 for one, two in zip(left.boxes, right.boxes, strict=True)
                    for a, b in zip(one, two, strict=True))
                and all(getattr(left.observation, field) == getattr(right.observation, field) for field in fields))

    def _read_lesson_hand_growth(self, image):
        region = (15, 108, 681, 415)
        rows = self.ocr(image, roi=region)
        badge = self._lesson_growth_cost_badge(image, region)
        values = set()
        headings = []
        for row in rows:
            if not .95 <= row.score <= 1:
                continue
            raw = compact_ocr_text(row.text).replace('−', '-').replace('－', '-').replace('＋', '+')
            if raw == '成長効果':
                headings.append(row.box)
            match = re.fullmatch(r'(?:体力|ハート|♡)?コスト値(減少|増加)([+-]?)([1-9][0-9]?)', raw)
            if match:
                if match[1] == '減少' and match[2] != '+':
                    values.add(-int(match[3]))
                if match[1] == '増加' and match[2] != '-':
                    values.add(int(match[3]))
            signed = re.fullmatch(r'(?:消費)?([+-][1-9][0-9]?)', raw)
            if badge is not None and signed:
                x, y, width, height = row.box
                bx, by, bw, bh = badge
                if bx - 4 <= x <= bx + bw + 12 and abs(y + height / 2 - by - bh / 2) <= 15 and width <= bw + 72:
                    values.add(int(signed[1]))
        heart = set()
        if badge is not None and len(headings) == 1:
            hx, hy, hw, hh = headings[0]
            bx, by, _, _ = badge
            if 0 <= by - (hy + hh) <= 40 and hx - 28 <= bx <= hx + hw + 420:
                heart = self._read_lesson_growth_heart(image, badge)
        witness = set()
        if heart is not None and len(values) <= 1:
            witness = values & heart if values and heart else values or heart
        value = next(iter(witness)) if len(witness) == 1 else None
        if len(witness) == 2 and min(witness) == -max(witness):
            value = tuple(sorted(witness))
        self.log(dict(event='hajime_hand_growth_detail_text', value=value, cost_badge=badge,
                      rows=[(row.text, row.box, row.score) for row in rows[:24]]))
        return value

    def _read_lesson_growth_heart(self, image, badge):
        from agent.production.vision import digits as vision_digits

        from .hif_skill_support import _read_printed_cost

        x, y, width, height = badge
        # The detail widget places the amount on the right side of the heart.
        # Include its complete outline without bringing the label itself in.
        left = x + round(width * .30)
        top = y + round(height * .86)
        width, height = round(width * 2.35), round(height * 1.80)
        if left + width + 3 > image.shape[1] or top + height + 3 > image.shape[0]:
            return set()
        values, unsigned, probes = set(), set(), []
        for roi in ((left, top, width, height), (left - 2, top + 5, width + 5, height - 4)):
            rows, raw, source = _read_printed_cost(self.context, image, roi, require_signed=True)
            if len(rows) == 1 and .98 <= rows[0]['confidence'] <= 1:
                text = compact_ocr_text(rows[0]['text']).replace('−', '-').replace('－', '-').replace('＋', '+')
                if re.fullmatch(r'[+-][1-9][0-9]?', text):
                    values.add(int(text))
                elif re.fullmatch(r'[1-9][0-9]?', text):
                    unsigned.add(int(text))
            probes.append(dict(roi=roi, source=source, rows=rows, raw=raw))
        span = (left, top, left + width, top + height)
        glyph, uncertain, outline = vision_digits._read_glyphs(image, span, align=True)
        sign = magnitude = None
        geometry = None
        if outline is not None:
            geometry = dict(span=tuple(map(int, outline['span'])), glyphs=int(outline['glyphs']),
                            parts=[(char, float(score), int(w), int(h)) for char, score, w, h in outline['parts']],
                            occluded=bool(outline['occluded']))
        if geometry is not None and not uncertain and re.fullmatch(r'[1-9][0-9]?', glyph):
            parts = geometry['parts']
            gx, gy, gr, gb = geometry['span']
            if (geometry['glyphs'] == len(glyph) and all(score >= .83 for _, score, _, _ in parts)
                    and left < gx < gr < left + width and top < gy < gb < top + height
                    and 10 <= gb - gy <= 32):
                magnitude = int(glyph)
                sign = self._lesson_growth_glyph_sign(image, geometry['span'], span)
                if sign is not None and unsigned <= {magnitude}:
                    values.add(sign * magnitude)
        self.log(dict(event='hajime_hand_growth_heart', probes=probes, glyph=glyph,
                      uncertain=bool(uncertain), outline=geometry, glyph_sign=sign))
        if len(values) > 1 or (values and (unsigned - {abs(value) for value in values}
                or (not uncertain and glyph.isdecimal() and any(abs(value) != int(glyph) for value in values)))):
            return None
        if not values and magnitude and unsigned <= {magnitude}:
            # The subsequent native replay must resolve the sign by matching a
            # unique previously tracked card across both numeric possibilities.
            return {-magnitude, magnitude}
        return values

    @staticmethod
    def _lesson_growth_glyph_sign(image, digit, area):
        x, y, right, bottom = digit
        left, top, end_x, end_y = area
        if not (left < x < right <= end_x and top <= y < bottom <= end_y and 10 <= bottom - y <= 32):
            return None
        glyph_height = bottom - y
        start = max(left, x - glyph_height)
        mask = cv2.inRange(image[y:bottom, start:x, :3], (220, 220, 220), (255, 255, 255))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        signs = []
        for label, (sx, sy, sw, sh, ink) in enumerate(stats[1:], 1):
            if (sx == 0 or sy == 0 or sy + sh == glyph_height or not 1 <= x - start - sx - sw <= 8
                    or abs(sy + sh / 2 - glyph_height / 2) > glyph_height * .16
                    or not 5 <= sw <= glyph_height * .85):
                continue
            if 2 <= sh <= glyph_height * .32 and sw >= 2.2 * sh and ink >= .75 * sw * sh:
                signs.append(-1)
            elif 6 <= sh <= glyph_height * .75 and .75 <= sw / sh <= 1.3:
                cross = labels[sy:sy + sh, sx:sx + sw] == label
                if (cross[sh // 2].sum() >= .8 * sw and cross[:, sw // 2].sum() >= .8 * sh
                        and not any((cross[0, 0], cross[0, -1], cross[-1, 0], cross[-1, -1]))):
                    signs.append(1)
        return signs[0] if len(signs) == 1 else None

    @staticmethod
    def _lesson_growth_cost_badge(image, region):
        # Use the pinned detail widget's label. The normal card's stamina
        # heart has no such label, and its clamped number cannot prove growth.
        from agent.production.vision import assets as vision_assets

        assets = vision_assets.sprites_dir()
        if assets is None:
            return None
        left, top, width, height = region
        crop = image[top:top + height, left:left + width, :3]
        hits = []
        for name in ('cost_text_negative', 'cost_text_positive'):
            asset = assets / 'ProduceAtlas' / f'{name}.png'
            if not asset.is_file():
                return None
            sprite = cv2.imread(str(asset), cv2.IMREAD_UNCHANGED)
            if sprite is None or sprite.ndim != 3 or sprite.shape[2] != 4:
                return None
            for width, height in ((38, 23), (43, 25), (48, 29)):
                pixels = cv2.resize(sprite, (width, height), interpolation=cv2.INTER_AREA)
                mask = cv2.inRange(pixels[:, :, 3], 225, 255)
                matches = cv2.matchTemplate(crop, pixels[:, :, :3], cv2.TM_SQDIFF_NORMED, mask=mask)
                _, good = cv2.threshold(matches, .035, 255, cv2.THRESH_BINARY_INV)
                xys = cv2.findNonZero(good.astype('uint8'))
                if xys is not None:
                    hits.extend((left + int(x), top + int(y), width, height) for x, y in xys.reshape(-1, 2))
        if not hits:
            return None
        first, *rest = hits
        if any(abs(x + w / 2 - first[0] - first[2] / 2) > 8
               or abs(y + h / 2 - first[1] - first[3] / 2) > 6 for x, y, w, h in rest):
            return None
        return first

    def _lesson_growth_status_slots(self, image):
        if self.loadout.idol.plan is not PlanType.ANOMALY:
            return ()
        from agent.production.vision import digits, status
        effects = {'examenthusiasticadditive': 'ProduceExamEffectType_ExamEnthusiasticAdditive',
                   'examgimmickenthusiastic': 'ProduceExamEffectType_ExamGimmickEnthusiastic',
                   'examenthusiastic': 'ProduceExamEffectType_ExamEnthusiastic'}
        slots = []
        for slot in range(status.MAX_SLOTS):
            ranked = status.match_status_icon(status._slot(image, slot, half=29, dy=-6))
            if (len(ranked) < 2 or ranked[0][1] not in effects
                    or ranked[0][0] < .83 or ranked[0][0] - ranked[1][0] < .09):
                continue
            key = ranked[0][1]
            x, y = status.SLOT_X, status._slot_y(slot)
            if key == 'examenthusiasticadditive':
                value, unit = digits.read_leading_int(image, (x + 12, y - 13, x + 70, y + 22))
                if value is not None and unit is None:
                    slots.append(VisibleStatus(slot, 'status', effects[key], None, value, None, None, (), False, False))
            else:
                value = digits.read_int(image, (x + 12, y - 2, x + 60, y + 26))
                turns = status._turns_above(image, slot)
                if value is not None and turns is not None:
                    slots.append(VisibleStatus(slot, 'status', effects[key], None, value, None, turns, (), False, False))
        return tuple(slots)

    def inspect_confirmed_lesson_growth(self, image, fresh, previous, pending):
        inspect = getattr(self, 'inspect_lesson_hand_growth', None)
        if inspect is None or not pending['confirmed'] or not self._authorized():
            return None
        target = self._lesson_growth_control(image, fresh, previous)
        if target is None:
            return None
        image = self.capture()
        checked = self.observe_live(image)
        if checked is None or not self._same_growth_inspection_screen(checked, fresh):
            return None
        current = self._lesson_growth_control(image, checked, previous)
        if current is None or current[0] != target[0]:
            return None
        slot, _ = current
        hand = tuple(_wire_card(self.kernel, cid, self.kernel.cards[cid].name.endswith('+'), native=True)
                     for cid in checked.observation.hand)
        wire, grade = hand[slot]
        plan_type = next(key for key, plan in _PLANS.items() if plan is self.loadout.idol.plan)
        view = inspect(plan_type, (wire, grade, tuple(card for card, _ in hand), self._read_lesson_hand_growth))
        value = view.get('hand_growth')
        self.log(dict(event='hajime_confirmed_growth_inspection', job=pending['confirmed'], slot=slot,
                      wire=wire, opened=view.get('opened'), closed=view.get('closed'), value=value))
        if view.get('opened') is not True or view.get('closed') is not True or value is None:
            return None
        views = self._lesson_growth_successor_views(checked)
        if views is not None:
            return {slot: value}, views
        return None

    def _lesson_growth_successor_views(self, checked):
        # An effect with one turn remaining blinks independently of the HUD.
        # Keep waiting for two complete matches while the same hand is visible.
        anomaly = self.loadout.idol.plan is PlanType.ANOMALY
        deadline = time.monotonic() + 4
        views, partial = [], []
        known_slots = {}
        known_gauge = None
        while time.monotonic() < deadline:
            image = self.capture()
            restored = self.observe_live(image)
            if restored is None:
                time.sleep(.15)
                continue
            if not self._same_growth_inspection_screen(restored, checked):
                return None
            slots = self._lesson_growth_status_slots(image)
            gauge = dict(restored.observation.statuses).get('full_power') if anomaly else None
            partial.append((gauge, slots))
            if any(row.slot in known_slots and row != known_slots[row.slot] for row in slots):
                return None
            known_slots.update((row.slot, row) for row in slots)
            if gauge is not None:
                if known_gauge is not None and gauge != known_gauge:
                    return None
                known_gauge = gauge
            if anomaly and (gauge is None or len(slots) != 2):
                time.sleep(.15)
                continue
            if views and slots != views[0][2]:
                return None
            known_types = {row.effect_type for row in slots}
            merged = (*[row for row in restored.observation.status_slots if row.effect_type not in known_types], *slots)
            restored = replace(restored, observation=replace(restored.observation, status_slots=merged))
            views.append((image, restored, slots))
            if len(views) == 2:
                return views
            time.sleep(.15)
        self.log(dict(event='hajime_growth_successor_hud_unverified', complete=len(views),
                      observed=[(gauge, [asdict(row) for row in slots]) for gauge, slots in partial[-8:]]))
        return None

    def recover_stalled_exam_action(self, request, action, fresh):
        raw = getattr(self, 'pending_record', None)
        if raw is None or self.live_screen is None:
            return None
        pending = raw['pending']
        previous = self.live_screen.observation
        # A resumed task owns *new* taps. The restored action still belongs to
        # its original position, whose tap chain was checked during restore.
        if (not pending['confirmed'] or not pending['job'] or pending.get('sending') or pending.get('dispatch')
                or not pending['run'] or pending['run'] != raw.get('run')
                or action.kind is not ActionKind.PLAY_CARD
                or pending['action'] != asdict(action) or previous.frame_id != request.snapshot_id
                or fresh.observation.frame_id == previous.frame_id or self.same_live(fresh, self.live_screen)):
            return None
        if pending['run'] != self.position_owner:
            from .live_core.receipts import verify_pending_dispatch

            if previous.frame_id != f"{raw['run']}:{raw['frame_id']}":
                return None
            verify_pending_dispatch(pending)
        if getattr(self, 'lesson', None) is not None and self.entry.produce in _HAJIME_MODES:
            return self.reconcile_confirmed_lesson(request, action, self.image, fresh, previous, pending)
        return self.reconcile_confirmed_audition(request, action, fresh, previous, pending, stabilize_draw=True)

    @staticmethod
    def _lesson_block_restriction(image):
        from agent.production.vision import digits, status
        values = []
        for slot in range(status.MAX_SLOTS):
            patch = status._slot(image, slot, half=29, dy=-6)
            red = status._red_mask(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
            if red.mean() < status.RED_MIN_RATIO:
                continue
            ranked = status.match_status_icon(patch)
            if (len(ranked) < 2 or ranked[0][1] != 'examblockrestriction'
                    or ranked[0][0] < .83 or ranked[0][0] - ranked[1][0] < .08):
                continue
            x, y = status.SLOT_X, status._slot_y(slot)
            turns, unit = digits.read_leading_int(image, (x + 15, y, x + 70, y + 35))
            if type(turns) is int and 1 <= turns <= 9 and unit == 'text':
                values.append(turns)
        return values[0] if len(values) == 1 else None

    def reconcile_confirmed_audition(self, request, action, fresh, previous, pending, *, stabilize_draw=False):
        if (self.lesson is not None or self.entry.produce not in _MODES
                or not pending['confirmed'] or action.kind is not ActionKind.PLAY_CARD
                or previous.frame_id != request.snapshot_id or fresh.observation.frame_id == request.snapshot_id):
            return None
        if fresh.observation.turns != previous.turns:
            return self.reconcile_confirmed_audition_draw(request, action, fresh, pending, stabilize=stabilize_draw)
        return self.reconcile_confirmed_audition_turn_count(request, action, fresh, previous, pending)

    def reconcile_confirmed_audition_draw(self, before, action, fresh, pending, *, stabilize=False):
        frame = fresh.observation
        if (self.lesson is not None or self.entry.produce not in _MODES or not pending['confirmed']
                or getattr(self, 'review_hajime_deck', None) is None
                or action.kind is not ActionKind.PLAY_CARD or frame.turns != before.state.turns_remaining - 1
                or not frame.end_available or frame.estimated_upgrade_slots
                or self.native_session.unread_formation_cards != 0):
            return None
        if stabilize:
            fresh = self._wait_hajime_deck_review_opening(fresh, exact_status=False)
        plan_type = next(key for key, plan in _PLANS.items() if plan is self.loadout.idol.plan)
        result = self.review_hajime_deck(plan_type)
        page = result.get('page') or {}
        groups = page.get('zones') or {}
        size = result.get('deck_size')
        if (result.get('opened') is not True or result.get('closed') is not True
                or type(size) is not int or size != page.get('total_cards')
                or not {'hand', 'deck', 'grave'} <= groups.keys()
                or groups.keys() - {'hand', 'deck', 'grave', 'lost', 'hold'}
                or any(group.get('complete') is not True or type(group.get('count')) is not int
                       or not isinstance(group.get('cards'), list) or group['count'] != len(group['cards'])
                       for group in groups.values())
                or sum(group['count'] for group in groups.values()) != size):
            self.log(dict(event=self._audition_event('draw_zones_unverified'), job=pending['job'],
                          problems=result.get('problems') or ()))
            return None
        zones = {name: self._hajime_deck_ids(groups[name]['cards']) if name in groups and groups[name]['cards'] else ()
                 for name in ('hand', 'deck', 'grave', 'lost', 'hold')}
        if any(cards is None for cards in zones.values()):
            return None
        fresh = self._wait_hajime_deck_review_opening(fresh)
        step = self.native_session.observe_confirmed_audition_zones(before, action, fresh.observation, zones)
        self.log(dict(event=self._audition_event('draw_zones_reviewed'), job=pending['job'], zones=zones,
                      confirmed=step is not None))
        if step is not None:
            self.accept_live_screen(fresh, step.request)
        return step

    def _audition_event(self, name):
        return ('hajime_audition_' if self.entry.produce in _HAJIME_MODES else 'nia_audition_') + name

    @staticmethod
    def _audition_turn_durations(frame):
        values = defaultdict(list)
        for row in frame.status_slots:
            if not row.faint and not row.alternatives and row.effect_type and not row.debuff:
                turns = row.turns if row.turns is not None else row.value if row.unit == 'ターン' else None
                if type(turns) is int:
                    values[row.effect_type].append(turns)
        return {kind: readings[0] for kind, readings in values.items() if len(readings) == 1}

    def reconcile_confirmed_audition_turn_count(self, before, action, fresh, previous, pending):
        frame = fresh.observation
        # A utility card need not score. The schedule, effect durations and
        # the native post-action zones establish an extra turn, not a point gain.
        if (self.lesson is not None or self.entry.produce not in _MODES or not pending['confirmed']
                or action.kind is not ActionKind.PLAY_CARD or frame.turns != previous.turns or not frame.end_available
                or frame.estimated_upgrade_slots or not frame.hand or frame.hand == previous.hand
                or frame.score < previous.score or not self.deck_ids):
            self.log(dict(event=self._audition_event('turn_count_observation_unready'), job=pending['job'],
                          turns=frame.turns, previous_turns=previous.turns, score=frame.score,
                          previous_score=previous.score, skip=frame.end_available,
                          estimated_upgrade_slots=sorted(frame.estimated_upgrade_slots),
                          hand=frame.hand, previous_hand=previous.hand, opening_deck=len(self.deck_ids)))
            return None
        # A transient status label can be unreadable. Use the settled HUD
        # and the authoritative absolute turn in the schedule for the receipt.
        held = self._wait_hajime_deck_review_opening(fresh, exact_status=False)
        resumed = getattr(self, 'resume_audition_schedule', None)
        if resumed and resumed['job'] == pending['job'] and resumed['label'] == self.label:
            panel, checked = resumed['panel'], held
        else:
            panel = self.probe_opening_schedule(self.image, frame.turns, reader=read_opening_schedule, apply=False)
            checked = self._wait_hajime_deck_review_opening(held, exact_status=False)
        old = self._audition_turn_durations(previous)
        ticks = set()
        for observed in (fresh, held, checked):
            new = self._audition_turn_durations(observed.observation)
            ticks.update(kind for kind in old.keys() & new.keys() if new[kind] == old[kind] - 1)
        schedule_types = exam_schedule.receipt_types(panel, before.state.turn, checked.observation)
        if schedule_types is None:
            self.log(dict(event=self._audition_event('turn_count_schedule_mismatch'), job=pending['job'],
                          current_turn=panel.get('current_turn'), attribute=checked.observation.attribute))
            return None
        step = self.native_session.observe_confirmed_audition_turn_count(before, action, checked.observation,
            schedule_turn=panel.get('current_turn'), schedule_types=schedule_types,
            observed_turn_boundary=bool(ticks))
        self.log(dict(event=self._audition_event('turn_count_reviewed'), job=pending['job'],
                      expected_turn=before.state.turn + 1, current_turn=panel.get('current_turn'),
                      remaining=checked.observation.turns, ticks=sorted(ticks), confirmed=step is not None))
        if step is not None:
            self.accept_live_screen(checked, step.request)
            if getattr(self, 'native_rules', None) is not None:
                turn = panel['current_turn']
                for index, attr in enumerate(schedule_types, turn):
                    if attr is not None:
                        self.timeline[index] = TowerTurnHint(index, exam_schedule.ATTRIBUTES[attr])
                exam_schedule.accept_review(self, checked, panel, turn + checked.observation.turns - 1)
        return step

    def accept_live_screen(self, fresh, request):
        super().accept_live_screen(fresh, request)
        # Ordinary rule transitions can add turns without a second panel.
        # Extend the public table with unknowns, not the engine's last colour.
        known = getattr(getattr(self, 'native_rules', None), 'public_turn_types', None)
        if known is not None and len(known) != (total := request.state.turn + fresh.observation.turns - 1):
            exam_schedule.bind_public(self, total)

    def apply_opening_schedule(self, panel):
        from agent.production.exec import schedule_probe as exec_schedule_probe
        from agent.production.vision import schedule as vision

        from .live_core.timing import schedule_probed
        if 'turn_types' not in panel:
            panel = {**panel, 'turn_types': vision.turn_types([panel], None),
                     'turn_effects': vision.turn_effects([panel], None)}
        self.opening_panel = panel
        schedule_probed().add(self.label)
        exec_schedule_probe.apply_panel(panel, self.session, None)
        attrs = dict(zip(('Vo', 'Da', 'Vi'), ATTRIBUTES, strict=True))
        self.timeline = {turn: TowerTurnHint(turn, attrs[attr])
                         for turn, attr in enumerate(panel.get('turn_types') or (), 1) if attr in attrs}
        permil = panel.get('permil') or {}
        if all(type(permil.get(attr)) is int and permil[attr] > 0 for attr in attrs):
            self.opening_bonus = tuple(permil[attr] for attr in attrs)

    def probe_opening_schedule(self, image, turns, *, reader=None, apply=True):
        from agent.production.exec import schedule_probe as schedule
        from agent.production.vision import schedule as vision_schedule
        from agent.production.devices import active
        from agent.production.produce import ops as produce_ops

        from .live_core.timing import schedule_probed
        device = active.device
        pages = []
        read = reader or vision_schedule.read_schedule_panel

        def current(image):
            page = read(image)
            if page is not None:
                pages.append(page)
            return page

        schedule_probed().add(self.label)
        result = schedule.probe(image, exam=self.label, shoot=device.screenshot, click=device.click,
            ocr_boxes=produce_ops.ocr_boxes, is_exam=schedule.back_in_exam,
            read_panel=read if apply else current,
            swipe=device.swipe, total_turns=turns, sleep=active.sleep,
            log=lambda event, *, image=None, **details: self.log(dict(event=event, **details)))
        panel = result.get('panel') or {}
        if not apply and pages:
            panel = exam_schedule.current_panel(panel, pages, turns)
        if not apply and not result.get('opened'):
            late = close_held_hajime_schedule(device.screenshot, device.click, active.sleep, self.label)
            if late is not None:
                _, panel = late
                result.update(opened=True, closed=True)
        self.log(dict(event='hiro_exam_opening_schedule' if apply else 'hiro_exam_current_schedule', exam=self.label,
                      opened=result.get('opened'), closed=result.get('closed'), current_turn=panel.get('current_turn'),
                      multipliers=panel.get('permil') or {}))
        # The Hajime opening has to match the first row and the HUD under
        # the panel before its multipliers and pass line enter the session.
        if panel and apply and self.label not in ('hajime-mid1', 'hajime-final'):
            self.apply_opening_schedule(panel)
        return panel

    def current_audition_multiplier(self, image):
        return read_multiplier(self, image)

    def verify_hajime_opening_schedule(self, image, turns, attribute, calculated):
        from .live_core.cultivation import hajime_opening_bonus

        current = self.current_audition_multiplier(image)
        index = ATTRIBUTES.index(attribute)
        required = (getattr(self, 'require_unplayed_hajime_opening', False)
                    or current is not None and current != calculated[index])
        from agent.production.exec import schedule_probe as schedule
        if not required and not schedule.enabled():
            return calculated, image
        # Loading a previous route row gives the chosen scene and HP ceiling,
        # but its attributes can predate the last lesson's gains.
        if self.read_exam_position(image) != (attribute, 0):
            raise ValueError('cultivation_hajime_resume_opening_unverified')
        panel = self.probe_opening_schedule(image, turns, reader=read_opening_schedule)
        fresh = self.capture()
        bonus = hajime_opening_bonus(self.label, panel, attribute)
        if (bonus is None or current is not None and bonus[index] != current
                or not self.opening_skip_visible(fresh) or self.remaining_turns(fresh) != turns
                or self.read_exam_position(fresh) != (attribute, 0)):
            raise ValueError('cultivation_hajime_opening_schedule_unverified')
        self.apply_opening_schedule(panel)
        return bonus, fresh

    def bind_opening(self, image):
        from agent.production.state import modes as state_modes

        from .live_core.timing import schedule_probed
        from .live_core.cultivation import lesson_step, lesson_attribute

        _, upstream = load_native_tower()
        from agent.production.search.exam_env import audition_row, lesson_levels_by_clear

        tables = cultivation_master()
        idol, = [row for row in tables['IdolCard'] if row['id'] == self.entry.idol]
        plan = _PLANS[idol['planType']]
        turns = self.remaining_turns(image)
        if turns is None:
            return None
        label = getattr(self, 'label', None)
        hajime_audition = self.entry.produce in _HAJIME_MODES and label in ('hajime-mid1', 'hajime-final')
        from agent.production.exec import schedule_probe as schedule
        if (not hajime_audition and schedule.enabled() and schedule.should_probe(label)
                and label not in schedule_probed()
                and getattr(self, 'recovered_position', None) is None):
            self.probe_opening_schedule(image, turns, reader=read_opening_schedule)
            image = self.capture()
        if self.entry.max_stamina is None:
            self.entry.max_stamina = _stamina(self.ocr(image, roi=(480, 130, 240, 135)))
            if self.entry.max_stamina is None:
                raise ValueError('cultivation_exam_max_stamina_unread')
        expected_lesson = bool(label and label.startswith('hajime-lesson'))
        # A transiently missing CLEAR line does not turn a practice into an audition.
        can_be_lesson = self.entry.produce in _HAJIME_MODES and (not label or expected_lesson)
        self.lesson = self.read_lesson_goal(image) if can_be_lesson else None
        if expected_lesson and self.lesson is None:
            return None
        gimmick = None
        if self.lesson is not None:
            from agent.production.runtime import hajime
            attr = _lesson_attribute(image)
            if attr is None and expected_lesson:
                attr = lesson_attribute(label)
            if attr is None or self.lesson['goal'] != 'clear' or self.lesson['left'] is None:
                return None
            kinds_to_read = (self.entry.lesson_kind,) if self.entry.lesson_kind else ('normal', 'sp', 'hard')
            lesson_levels = partial(lesson_levels_by_clear, turns=turns)
            if self.entry.produce == HAJIME_LEGEND:
                lesson_levels = state_modes.lesson_levels
            kinds = {kind for kind in kinds_to_read
                     for row in lesson_levels(self.entry.produce, self.entry.idol, kind, self.lesson['left'])
                     if 0 <= turns - row['limitTurn'] <= hajime.EXTRA_TURN_MAX}
            if not kinds and self.entry.produce == 'produce-003':
                # The observed turn count binds the engine. A cross-plan HARD
                # row still needs the selected kind and the MASTER source.
                kinds = {kind for kind in kinds_to_read if kind != 'hard' or self.entry.lesson_kind == 'hard'
                         for row in _shared_hajime_lesson_rows(
                             lesson_levels_by_clear, self.entry.idol, kind, self.lesson['left'])
                         if 0 <= turns - row['limitTurn'] <= hajime.EXTRA_TURN_MAX}
                if not kinds and self.entry.lesson_kind == 'hard' and self._final_hard_opening(image, turns, attr):
                    kinds = {'hard'}
            if len(kinds) != 1:
                raise ValueError('cultivation_exam_lesson_master_ambiguous')
            kind = kinds.pop()
            step = lesson_step(self.entry.produce, attr, kind)
            exam = dict(step=step, lesson=True, crit=[0, 0, 0])
            bonus = (1000, 1000, 1000)
            self.timeline = {turn: TowerTurnHint(turn, attr) for turn in range(1, turns + 1)}
            self.lesson_base = self.lesson['parameter']
            if self.lesson_base is None:
                return None
        else:
            if (attribute := self._audition_attribute(image)) is None:
                return None
            binding = self.bind_audition_opening(image, turns, tables, upstream, audition_row)
            if binding is None:
                return None
            exam, bonus, row = binding
            if hajime_audition:
                bonus, image = self.verify_hajime_opening_schedule(image, turns, attribute, bonus)
            observed = (getattr(self, 'opening_panel', None) or {}).get('permil') or {}
            bonus = tuple(observed.get(attr) or value for attr, value in zip(('Vo', 'Da', 'Vi'), bonus, strict=True))
            if self.entry.produce in _MODES:
                self.multiplier_sources = tuple(
                    'schedule' if observed.get(key) == value else source
                    for key, value, source in zip(('Vo', 'Da', 'Vi'), bonus, self.multiplier_sources, strict=True))
            gimmick = row.get('produceExamGimmickEffectGroupId') or None
        exam.update(produce=self.entry.produce, idol=self.entry.idol, plan=PLAN_CODES[plan.value])
        self.configure_resources(image, plan, turns, bonus, gimmick)
        return exam

    def _final_hard_opening(self, image, turns, attr):
        # The pinned MASTER table lacks the final course threshold for some
        # plans. Confirm the selected route and the original unplayed HUD.
        levels = read_master_tables('ProduceStepLessonLevel')['ProduceStepLessonLevel']
        routes = [row['id'] for row in levels if _SHARED_HAJIME_LESSON.fullmatch(row['id'])
                  and row['id'].startswith(('p_step_lesson_level-003-', 'p_step_lesson_level-produce_003-'))
                  and row['id'].endswith('-hard-2') and row['limitTurn'] == turns]
        if not routes or _lesson_attribute(image) != attr or not self.opening_skip_visible(image):
            return False
        stamina = self.read_stamina(image)
        key = dict(zip(ATTRIBUTES, ('Vo', 'Da', 'Vi'), strict=True))[attr]
        if not _confirmed_final_hard_choice(getattr(self, 'position_path', None), key, self.lesson['parameter'], stamina):
            return False
        fresh = self.capture()
        if (_lesson_attribute(fresh) != attr or not self.opening_skip_visible(fresh)
                or self.remaining_turns(fresh) != turns or self.read_stamina(fresh) != stamina
                or self.read_lesson_goal(fresh) != self.lesson):
            return False
        self.log(dict(event='hajime_lesson_final_hard_verified', rounds=turns, goal=self.lesson,
                      route_attr=key, table_turn_witnesses=routes))
        return True

    def configure_resources(self, image, plan, turns, bonus, gimmick):
        self.loadout = SimpleNamespace(idol=FormationIdol(self.entry.idol, plan, None),
            overview=SimpleNamespace(turns=turns, multiplier_permils=bonus, max_stamina=self.entry.max_stamina),
            exam_type=0 if self.lesson is not None else 1)
        self.multipliers = bonus
        drinks_path = _data('p_drinks.csv')
        items_path = _data('p_items.csv')
        cards = _cultivation_card_catalog(plan, self.entry.produce)
        drinks = compile_drink_catalog(drinks_path, plan_type=plan).drinks
        self.item_catalog = compile_item_catalog(items_path, plan_type=plan)
        self.kernel = PythonNiaProKernel(cards, drinks, self.item_catalog.items)
        observed_items = self._native_item_bindings(image, plan, items_path)
        self.native_rules = NativeTowerRules(self.kernel, SimpleNamespace(identity=gimmick) if gimmick else None,
                                              items=observed_items)
        exam_schedule.bind_public(self, turns)
        self.art = self._art()
        self.drink_reader = load_default_drink_icons(_data('hif_drink_icons'),
            (*tuple(row['id'] for row in self._csv(drinks_path)), EVENT_GREEN_JUICE_ID))
        self.deck_ids = ()
        self.unread_formation_cards = None

    def _uses_lesson_hud(self, image):
        return (getattr(image, 'shape', ()) == (1280, 720, 3)
                and self.entry.produce in _HAJIME_MODES
                and (self.lesson is not None or (getattr(self, 'label', '') or '').startswith('hajime-lesson')))

    def _read_live(self, image, blocked_drink_slot):
        screen = super()._read_live(image, blocked_drink_slot)
        if screen is None or not self._uses_lesson_hud(image):
            return screen
        frame = screen.observation
        statuses = dict(frame.statuses)
        loadout = getattr(self, 'loadout', None)
        if loadout is not None and loadout.idol.plan is PlanType.ANOMALY:
            if (value := self._read_lesson_full_power(image)) is not None:
                statuses['full_power'] = value
        if ('concentration' not in statuses
                and sum(slot.effect_type == 'ProduceExamEffectType_ExamLessonBuff' for slot in frame.status_slots) <= 1
                and (value := read_hajime_lesson_concentration(image, self.read_status_value)) is not None):
            statuses['concentration'] = value
        if statuses == dict(frame.statuses):
            return screen
        return replace(screen, observation=replace(frame, statuses=tuple(statuses.items())))

    def _read_lesson_full_power(self, image):
        from agent.production.vision import layout as vision_layout

        suffix = 'FullPowerPointRoot/FullPowerPointBase/FullPowerGauge/Value'
        try:
            x, y, right, bottom = vision_layout.box('ExamTypeView', suffix)
        except KeyError:
            return None
        values = []
        for roi, only_rec in (((x, y, right - x, bottom - y), False),
                              ((x - 7, y, right - x + 12, bottom - y + 1), False)):
            rows = self.ocr(image, roi=roi, expected=r'^[0-9]{1,2}$', only_rec=only_rec)
            numbers = [int(row.text) for row in rows if row.score >= .95 and re.fullmatch(r'[0-9]{1,2}', row.text)]
            if len(numbers) > 1:
                return None
            values.extend(numbers)
        if len(values) == 2:
            return values[0] if values[0] == values[1] else None
        from agent.production.vision import digits
        narrow = digits.read_int(image, (x, y, right, bottom))
        wide = digits.read_int(image, (x - 8, y, right + 5, bottom + 2))
        return narrow if narrow is not None and narrow == wide and (not values or values[0] == narrow) else None

    @staticmethod
    def _lesson_digit(image, field):
        from .live_core.cultivation import lesson_digit

        return lesson_digit(image, field)

    def remaining_turns(self, image):
        if not self._uses_lesson_hud(image):
            return super().remaining_turns(image)
        from .live_core.cultivation import lesson_turns

        turns = lesson_turns(image)
        return turns if turns is not None and turns >= 1 else None

    def read_stamina(self, image):
        from agent.production.vision import ui_templates as vision_ui_templates

        if not self._uses_lesson_hud(image):
            return super().read_stamina(image)
        value = self._lesson_digit(image, 'BoxHp')
        if value is None:
            # The active lesson bar can cover the digit templates while its
            # numeric text remains readable inside the original HP box.
            x, y, right, bottom = vision_ui_templates.box('InProduce.InLesson.BoxHp')
            value = self.numbers(image, (x, y, right - x, bottom - y), only_rec=True)
        loadout = getattr(self, 'loadout', None)
        maximum = loadout.overview.max_stamina if loadout is not None else self.entry.max_stamina
        return value if valid_stamina(value, maximum) else None

    def read_genki(self, image):
        if self._uses_lesson_hud(image):
            return self._lesson_digit(image, 'BoxGenki')
        return super().read_genki(image)

    def read_lesson_goal(self, image):
        from agent.production.vision import hajime as vision_hajime

        if self._uses_lesson_hud(image):
            hud = vision_hajime.read_lesson_hud(image)
            if hud is not None:
                current = dict(goal=hud['goal'], left=hud['left'], parameter=hud['param'])
                if None in (current['left'], current['parameter']):
                    alternate = read_lesson_goal(image, self.ocr)
                    if alternate and alternate['goal'] == current['goal']:
                        for key in ('left', 'parameter'):
                            if current[key] is None:
                                current[key] = alternate[key]
                return current
        return read_lesson_goal(image, self.ocr)

    def bind_audition_opening(self, image, turns, tables, upstream, audition_row):
        from .live_core.finals import ATTRS, observed_multipliers

        state = getattr(getattr(self, 'session', None), 'state', None)
        briefing = getattr(state, 'exam_session', None)
        seen, sources = {}, {}
        label = getattr(self, 'label', None)
        if label and self.entry.produce in ('produce-004', 'produce-005') and getattr(briefing, 'label', None) == label:
            seen, sources = observed_multipliers(label, state, getattr(self, 'opening_panel', None))
        supplied = self.opening_bonus
        if supplied is None and len(seen) == len(ATTRS):
            supplied = tuple(seen[k] for k in ATTRS)
        exam, bonus, row = bind_audition(self.entry, turns, tables, upstream.master(), audition_row,
                                        upstream.score_bonus_permils, observed_bonus=supplied)
        self._base_multipliers = tuple(bonus) if supplied is None else None
        origin = 'base' if supplied is None else 'bound'
        self.multiplier_sources = tuple(sources.get(k, origin) for k in ATTRS)
        bonus = tuple(seen.get(k, x) for k, x in zip(ATTRS, bonus, strict=True))
        return exam, bonus, row

    @staticmethod
    def _csv(path):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return tuple(csv.DictReader(stream))

    def _produce_item_forms(self, plan, items_path):
        return cultivation_item_forms(plan, items_path, _data('hif_item_icons'), _PLANS)

    def _native_item_bindings(self, image, plan, items_path):
        from agent.production.search import loadout as search_loadout

        official, aliases = self._produce_item_forms(plan, items_path)
        forms = {key: wire for key, wire in aliases.items() if key.isdecimal()}
        self._item_form_wires = forms
        numbers = local_counter_keys(forms)
        if image is not None:
            state = getattr(getattr(self, 'session', None), 'state', None)
            produce = getattr(state, 'produce', None) or {}
            owned = ()
            if (produce.get('mode') == self.entry.produce
                    and produce.get('idol_card_id') in (None, self.entry.idol)):
                loadout, _ = search_loadout.run_loadout(produce, None)
                owned = tuple(wire for wire in loadout['items'] if wire in official)
            # An owned master-only item can carry its own counter. Do not
            # present an additional alias for an already mapped numeric key.
            extra = {wire: wire for wire in owned if aliases.get(wire) == wire and wire not in forms.values()}
            self._items(image, forms | extra, owned)
            visible_wires = {forms.get(cid, cid) for cid in self.item_uses}
            for wire in owned:
                if wire not in visible_wires:
                    self.item_uses[numbers.get(wire, wire)] = None  # use the Rust master limit
                    visible_wires.add(wire)
        # A checkpoint's item keys belong to that exam. Bind them without importing new acquisitions.
        bindings = {cid: forms.get(cid) if cid.isdecimal() else cid for cid in self.item_uses}
        if any(wire not in official for wire in bindings.values()) or len(set(bindings.values())) != len(bindings):
            raise ValueError('cultivation_item_identity_unread')
        # Only a validated artwork alias can supply a badge. Keep the original
        # checkpoint keys even if a master ID is drawn under its local number.
        self._counter_keys = {numbers.get(wire, key): key for key, wire in bindings.items()
                              if wire in numbers or aliases.get(key) == wire}
        missing = set(bindings) - set(self._counter_keys.values())
        if missing:
            from .item_supplements import supplemental_keys

            icons = _data('hif_item_icons')
            added = supplemental_keys(icons, missing)
            self._counter_keys.update({key: key for key in added})
            if added and image is not None:
                layouts = HAJIME_LESSON_LAYOUTS if self._uses_lesson_hud(image) else (REGULAR, COMPACT)
                self.item_uses.update(read_bound_item_uses(self.context, image, icons, added, layouts=layouts, cultivation=True))
        return bindings

    def _items(self, image, metadata, owned=()):
        lesson = getattr(self, 'lesson', None) is not None and self.entry.produce in _HAJIME_MODES
        layouts = HAJIME_LESSON_LAYOUTS if lesson else (REGULAR, COMPACT)
        for row in _observe_item_rail(self.context, image, layouts):
            found = set(row['candidates']) & metadata.keys()
            if any(metadata[cid] is None for cid in found):
                continue
            # A colour-only confirmation can locate an item already owned.
            # It cannot introduce a new item, even when only one ID fits.
            if len(found) > 1 or row.get('artwork_only'):
                found = {cid for cid in found if metadata[cid] in owned}
            if row['accepted_asset'] and len(found) == 1:
                cid, = found
                self.item_uses[cid] = row['remaining_uses']
        return {cid: metadata.get(cid, cid) for cid in self.item_uses}

    def _opening_held_items(self, image, bound_items):
        # Require the art, its unambiguous official form, and a visible finite
        # count at the archived beginning of the confirmed action.
        official = {wire for wire in self._item_form_wires.values()}
        bound = {self._item_form_wires.get(key, key) for key in bound_items}
        result = {}
        for row in _observe_item_rail(self.context, image, HAJIME_LESSON_LAYOUTS):
            asset, count = row['accepted_asset'], row['remaining_uses']
            wires = {self._item_form_wires.get(key, key) for key in row['candidates']}
            if asset and not row.get('artwork_only') and type(count) is int and count > 0 and len(wires) == 1:
                wire, = wires
                if wire and wire in official and wire not in bound and row['top_assets'][0][0] >= .80:
                    result[wire] = (row['slot'], asset, count)
        return result

    def _matching_opening_item_uses(self, image):
        observed = {row['slot']: row for row in _observe_item_rail(self.context, image, HAJIME_LESSON_LAYOUTS)}
        result = {}
        for wire, (slot, asset, before) in self._lesson_opening_items.items():
            row = observed.get(slot)
            if (row is None or row.get('artwork_only') or row['accepted_asset'] != asset
                    or row['top_assets'][0][0] < .80):
                return None
            after = row['remaining_uses']
            if after is None and row['badge']['edge_support'] <= 2 and not row['badge']['reads']:
                # Exhausted items stay in the same rail slot, with the badge removed.
                after = 0
            if type(after) is not int or not 0 <= after <= before:
                return None
            result[wire] = (before, after)
        return result

    def observed_item_uses(self):
        from .live_core.hud import counted_items

        image = getattr(self, 'image', None)
        keys = self._counter_keys
        limited = counted_items(self)
        if not limited.intersection(keys.values()):
            return note_items(self, {})
        # Both grades sharing one picture must compete even when only one
        # of their counters has a known limit.
        layouts = HAJIME_LESSON_LAYOUTS if self._uses_lesson_hud(image) else (REGULAR, COMPACT)
        try:
            reads = read_bound_item_uses(self.context, image, _data('hif_item_icons'), set(keys),
                                         layouts=layouts, cultivation=True)
        except (OSError, ValueError, cv2.error):
            return note_items(self, {})
        return note_items(self, {keys[key]: count for key, count in reads.items() if keys[key] in limited})

    def _audition_attribute(self, image):
        return self.read_audition_attribute(image, (95, 38, 172, 62))

    def _hard_lesson_score(self, image, remaining):
        from agent.production.runtime import hajime
        attr, kind = hajime.lesson_kind(getattr(self, 'label', '') or '')
        if kind != 'hard' or attr is None:
            return None
        clear = self.lesson['left']
        rows = [_text(row) for row in self.ocr(image, roi=(510, 25, 193, 72))]
        header = ''.join(rows).replace('ボ一ナス', 'ボーナス')
        if '追い込' in header and 'ボーナス' in header:
            # Official hard-lesson help: the bonus counts the progress earned
            # after CLEAR, before it is distributed to all three attributes.
            bonuses = {int(match[1]) for text in rows
                       if (match := re.fullmatch(r'(?:.*ボ[ー一]ナス)?(\d{1,4})', text))}
            if len(bonuses) == 1:
                return clear + bonuses.pop()
        state = self.session.state.exam_session.lesson if getattr(self, 'session', None) is not None else None
        if (state and state.get('clear_target') == clear and state.get('param_start') == self.lesson_base
                and type(target := state.get('perfect_target')) is int and type(remaining) is int
                and target - remaining >= clear):
            return target - remaining
        return None

    def read_exam_position(self, image):
        if self.lesson is not None:
            lesson = self.read_lesson_goal(image)
            if lesson is None:
                return None, None
            if lesson['goal'] == 'perfect':
                if (score := self._hard_lesson_score(image, lesson['left'])) is not None:
                    return self.timeline[1].attribute, score
            if lesson['parameter'] is not None and lesson['parameter'] >= self.lesson_base:
                return self.timeline[1].attribute, lesson['parameter'] - self.lesson_base
            return None, None
        rank = live_ranking(self, image, read_idol_road_live_ranking, hiro=self.entry.produce in _MODES)
        score = rank['score'] if rank and rank['score'] is not None else self.score_reader(self.context, image)
        note_ranking(self, image, rank, score=score)
        return self._audition_attribute(image), score

    def result_page_ready(self, image):
        return not (self.recognition('ProduceRecognitionHealthFlag', image)
                    or (self.lesson is not None and lesson_turns_shown(image, self.remaining_turns)))

    def read_result_page(self, image):
        if self.lesson is None:
            return read_exam_ranking(image, self.ocr) or self.read_unscored_failure(image)
        return read_lesson_result(self.ocr(image), self.timeline[1].attribute)

    def read_unscored_failure(self, image):
        if (self.lesson is None and self.entry.produce in _MODES
                and exam_failed_header(image, self.ocr)):
            return dict(rank=None, score=None, failed=True)
        return None

    def _hajime_deck_ids(self, rows, *, allow_customizations=False):
        if not isinstance(rows, (tuple, list)) or not rows:
            return None
        ids = []
        for card in rows:
            if (not isinstance(card, dict) or not isinstance(card.get('card_id'), str)
                    or type(card.get('upgrade')) is not int or card['upgrade'] < 0):
                return None
            customized = card.get('customized')
            variants = card.get('customizations', {})
            if (type(customized) is not bool or not isinstance(variants, dict) or bool(variants) != customized
                    or customized and (not allow_customizations or any(
                        not isinstance(wire, str) or not wire.startswith('p_card_custom-')
                        or type(count) is not int or count < 1 for wire, count in variants.items()
                    ))):
                return None
            candidates = self.native_rules.cards.get((card['card_id'], card['upgrade']), ())
            if len(candidates) != 1:
                return None
            ids.append(candidates[0])
        return tuple(ids)

    def _reviewed_deck_rows(self, session):
        state = getattr(session, 'state', None)
        produce = getattr(state, 'produce', None) or {}
        key = 'gkh_verified_hajime_deck' if self.entry.produce in _HAJIME_MODES else 'gkh_verified_nia_deck'
        certificate = getattr(session, key, None)
        if (certificate is None or produce.get('mode') != self.entry.produce
                or produce.get('idol_card_id', self.entry.idol) != self.entry.idol
                or 'produce.deck' in state.pending_review):
            return None
        try:
            rows = json.loads(certificate)
        except (TypeError, ValueError):
            return None
        return rows if rows == produce.get('deck') else None

    @staticmethod
    def _hajime_opening_statuses(frame):
        effects = defaultdict(Counter)
        for row in frame.status_slots:
            if row.faint or row.alternatives or not (row.effect_type or row.card_id):
                continue
            if row.value is None and row.turns is None:
                continue
            effect = (row.kind, row.effect_type, row.card_id)
            effects[effect][(row.value, row.unit, row.turns, row.debuff)] += 1
        return dict(frame.statuses), dict(effects)

    def _opening_temporary_upgrade_slots(self, image, opening):
        frame = opening.observation
        if getattr(image, 'shape', ()) != (1280, 720, 3) or len(opening.boxes) != 3:
            return frozenset()
        slots = set()
        disabled_hand = None
        for slot in frame.explicit_upgrade_slots - frame.estimated_upgrade_slots:
            x, y, width, height = opening.boxes[slot]
            title = compact_ocr_text(self.kernel.cards[frame.hand[slot]].name)
            matches = [row for row in self.ocr(image, roi=(x, y + height - 42, width, 42))
                       if compact_ocr_text(row.text) == title]
            if len(matches) != 1:
                continue
            row, = matches
            observed = SimpleNamespace(text=title, score=row.score, box=row.box)
            if opening_support_upgrade_visible(
                    image, slot=slot, title_row=observed, frame_id=frame.frame_id, title=title):
                slots.add(slot)
            elif slot not in frame.playable:
                if disabled_hand is None:
                    disabled_hand = self._opening_disabled_hand(image, opening)
                if disabled_hand and opening_support_upgrade_visible(
                        image, slot=slot, title_row=observed, frame_id=frame.frame_id, title=title,
                        disabled_hand=disabled_hand):
                    slots.add(slot)
            elif self._reread_opening_support_title(image, x, slot, frame.frame_id, title):
                slots.add(slot)
        return frozenset(slots)

    @staticmethod
    def _reread_opening_support_title(image, left, slot, frame_id, title):
        from agent.production.vision import ocr as vision_ocr

        from .hif_visual import _hif_unselected_title_plates

        plates = [box for box in _hif_unselected_title_plates(image) if abs(box[0] - left) <= 5]
        if len(plates) != 1:
            return False
        # Use actual text bounds from a second detection on the complete card
        # plate. A broad OCR box can include white space after the blue mark.
        rows = vision_ocr.screen_texts(image, plates[0], scale=1.0)
        if len(rows) != 1 or compact_ocr_text(rows[0].text) != title:
            return False
        row, = rows
        observed = SimpleNamespace(text=title, score=row.conf, box=row.rect.xywh)
        return opening_support_upgrade_visible(image, slot=slot, title_row=observed, frame_id=frame_id, title=title)

    def _opening_disabled_hand(self, image, opening):
        from agent.card_selection.types import CandidateBox

        recognition = self.recognition('ProduceRecognitionCards', image)
        detections = recognition.all_results if recognition else ()
        cards = []
        for slot, (seen, x) in enumerate(zip(opening.boxes, (48, 265, 482), strict=True)):
            box = (x, 884, 190, 250)
            if any(abs(old - new) > 6 for old, new in zip(seen, box, strict=True)):
                return ()
            playable = slot in opening.observation.playable
            labels = ('cards', 'suggestions') if playable else ('useless',)
            owners = [row for row in detections if row.label in labels and 0 < row.score <= 1
                      and self._hif_duplicate_box(seen, row.box)]
            if len(owners) != 1:
                return ()
            owner, = owners
            cards.append(CandidateBox(slot, box, owner.label, owner.score, clickable=playable))
        return tuple(cards)

    def _pair_hajime_opening_hand(self, effective, panel_hand, temporary_slots):
        forms = {ids[0]: identity for identity, ids in self.native_rules.cards.items() if len(ids) == 1}
        panel_options = [(card,) for card in effective]
        permanent, grades = list(effective), {}
        for slot in temporary_slots:
            if (identity := forms.get(effective[slot])) is None:
                return None
            wire, grade = identity
            candidates = self.native_rules.cards.get((wire, grade - 1), ())
            if len(candidates) != 1 or candidates[0] == effective[slot]:
                return None
            permanent[slot] = candidates[0]
            grades[slot] = grade
            # The deck panel may display the support boost on this physical hand card.
            panel_options[slot] = (permanent[slot], effective[slot])
        observed = Counter(panel_hand)
        if not any(Counter(cards) == observed for cards in product(*panel_options)):
            return None
        return tuple(permanent), grades

    @staticmethod
    def _opening_customization_receipts(hand, draw, base_hand, effective_hand):
        customizations = {identifier: ((card['card_id'], card['upgrade']), dict(card['customizations']))
                          for identifier, card in draw if card['customized']}
        if any(card['customized'] for _, card in hand):
            panel_counts = Counter(identifier for identifier, _ in hand)
            panel_options = [(base, effective) if base != effective else (base,)
                             for base, effective in zip(base_hand, effective_hand, strict=True)]
            possible_bases = defaultdict(set)
            for panel_hand in product(*panel_options):
                if Counter(panel_hand) == panel_counts:
                    for identifier, base in zip(panel_hand, base_hand, strict=True):
                        possible_bases[identifier].add(base)
            # The panel can sort the hand and display a support-enhanced grade.
            # A customized row must identify one permanent form in every pairing.
            for identifier, card in hand:
                if not card['customized']:
                    continue
                bases = possible_bases[identifier]
                if len(bases) != 1:
                    return None
                base, = bases
                grade = card['upgrade']
                if base != identifier:
                    grade -= 1
                customizations[base] = (card['card_id'], grade), dict(card['customizations'])

        permanent_counts = Counter(base_hand)
        permanent_counts.update(identifier for identifier, _ in draw)
        if any(permanent_counts[identifier] != 1 for identifier in customizations):
            return None
        return dict(customizations.values())

    def _wait_hajime_deck_review_opening(self, opening, *, temporary_slots=None, exact_status=True):
        before = opening.observation
        fields = ('turns', 'attribute', 'hand', 'drinks', 'score', 'stamina', 'genki', 'playable',
                  'end_available', 'available_drinks')
        expected_statuses = self._hajime_opening_statuses(before)
        previous = None
        mismatch = ('opening-unread',)

        def conflicts(left, right):
            return any(old[key] != new[key] for old, new in zip(left, right, strict=True)
                       for key in old.keys() & new.keys())

        def read(image):
            nonlocal previous, mismatch
            current = self.observe_live(image)
            if current is None:
                mismatch = ('opening-unread',)
                previous = None
                return None
            after = current.observation
            mismatch = tuple(field for field in fields if getattr(before, field) != getattr(after, field))
            if after.frame_id == before.frame_id:
                mismatch = (*mismatch, 'frame_id')
            if (temporary_slots is not None
                    and self._opening_temporary_upgrade_slots(image, current) != temporary_slots):
                mismatch = (*mismatch, 'temporary_upgrade_slots')
            if mismatch:
                previous = None
                return None
            statuses = self._hajime_opening_statuses(after)
            if conflicts(expected_statuses, statuses):
                mismatch = ('status-conflict',)
                previous = None
                return None
            if (statuses == expected_statuses and not after.estimated_upgrade_slots
                    and before.explicit_upgrade_slots == after.explicit_upgrade_slots):
                # The verified pre-panel frame and this fresh HUD already
                # agree. A third copy would add no information.
                return current
            if previous is not None and previous[0] != after.frame_id:
                if previous[1] == statuses or (not exact_status and not conflicts(previous[1], statuses)):
                    return current
            # The panel may close before the underlying status effects have been redrawn.
            # Build the model from a fresh, stable pair and keep the newer frame's UI masks.
            mismatch = ('opening-not-stable',)
            previous = (after.frame_id, statuses)
            return None

        try:
            return self.poll(read, 'cultivation-deck-review-opening')
        except ExamNoProgress as error:
            self.log(dict(event='hajime_exam_opening_changed_after_deck_review', fields=mismatch))
            raise ValueError('cultivation_hajime_opening_changed_after_deck_review') from error

    def _review_combat_opening_deck(self, review, opening):
        plan_type = next(key for key, plan in _PLANS.items() if plan is self.loadout.idol.plan)
        result = review(plan_type)
        page = result.get('page') or {}
        zones = page.get('zones') or {}
        size = result.get('deck_size')

        def unverified(reason, **evidence):
            self.log(dict(event='hajime_combat_deck_unverified', reason=reason,
                          opened=result.get('opened'), closed=result.get('closed'), expected=page.get('total_cards'),
                          deck_size=size, zones={name: zone.get('count') for name, zone in zones.items()},
                          problems=result.get('problems') or (), **evidence))
            raise ValueError(_DECK_UNVERIFIED)

        if (result.get('opened') is not True or result.get('closed') is not True
                or type(size) is not int or size < 1 or page.get('total_cards') != size
                or not isinstance(result.get('deck'), list) or len(result['deck']) != size
                or not {'hand', 'deck', 'grave'} <= zones.keys()
                or any(zone.get('complete') is not True or type(zone.get('count')) is not int
                       or not isinstance(zone.get('cards'), list) or zone['count'] != len(zone['cards'])
                       for zone in zones.values())
                or any(zone['count'] for name, zone in zones.items() if name not in ('hand', 'deck', 'hold'))
                or zones.get('hold', {}).get('count', 0) > 2
                or sum(zone['count'] for zone in zones.values()) != size):
            unverified('incomplete_observation')
        deck_cards = result['deck']
        hand_cards = zones['hand']['cards']
        held_cards = zones.get('hold', {}).get('cards', ())
        # Both non-hand zones describe permanent forms. Keep their boundary
        # when binding physical instances to the first native request.
        draw_cards = [*zones['deck']['cards'], *held_cards]
        deck_ids = self._hajime_deck_ids(deck_cards, allow_customizations=True)
        hand_ids = self._hajime_deck_ids(hand_cards, allow_customizations=True)
        draw_ids = self._hajime_deck_ids(draw_cards, allow_customizations=True) if draw_cards else ()
        if deck_ids is None or hand_ids is None or draw_ids is None:
            unverified('unsupported_or_unread_card_form')

        def card_shapes(cards, identifiers):
            return Counter((identifier, tuple(sorted(card.get('customizations', {}).items())))
                           for card, identifier in zip(cards, identifiers, strict=True))

        if card_shapes(deck_cards, deck_ids) != card_shapes(hand_cards, hand_ids) + card_shapes(draw_cards, draw_ids):
            unverified('opening_hand_or_zone_mismatch', mismatch='deck_zones')

        temporary_slots = self._opening_temporary_upgrade_slots(getattr(self, 'image', None), opening)
        pairing = self._pair_hajime_opening_hand(opening.observation.hand, hand_ids, temporary_slots)
        if pairing is None:
            unverified('opening_hand_or_zone_mismatch', mismatch='live_hand', hand=opening.observation.hand,
                       panel_hand=hand_ids, temporary_slots=sorted(temporary_slots))
        base_hand, grades = pairing
        customizations = self._opening_customization_receipts(
            tuple(zip(hand_ids, hand_cards, strict=True)), tuple(zip(draw_ids, draw_cards, strict=True)),
            base_hand, opening.observation.hand)
        if customizations is None:
            unverified('unsupported_or_unread_card_form')
        fresh = self._wait_hajime_deck_review_opening(opening, temporary_slots=temporary_slots or None)
        # The complete zone counts already account for every physical card.
        # A zero-size section can be omitted by the game.
        self.reviewed_holds = tuple(draw_ids[-len(held_cards):]) if held_cards else ()
        if customizations:
            self.loadout.opening_customizations = customizations
        if not grades:
            return deck_ids, fresh
        self.opening_base_hand = base_hand
        self.opening_support_grades = grades
        self.log(dict(event='hajime_exam_opening_support_upgrade', base=base_hand,
                      effective=fresh.observation.hand, grades=grades))
        return (*base_hand, *draw_ids), fresh

    def bind_hajime_opening_deck(self, session, opening):
        deck_ids = self._hajime_deck_ids(self._reviewed_deck_rows(session))
        source = 'hiro_produce_review'
        if (deck_ids is None or not opening.observation.hand or Counter(opening.observation.hand) - Counter(deck_ids)
                or self._opening_temporary_upgrade_slots(getattr(self, 'image', None), opening)):
            review = getattr(self, 'review_hajime_deck', None)
            if review is None:
                raise ValueError(_DECK_UNVERIFIED)
            deck_ids, opening = self._review_combat_opening_deck(review, opening)
            source = 'hiro_combat_review'
        self.deck_ids, self.unread_formation_cards = deck_ids, 0
        self.log(dict(event='hajime_exam_opening_deck', source=source, count=len(deck_ids)))
        return opening

    def opening_skip_visible(self, image):
        return bool(self.target('ProduceRecognitionSkipRound', image, HIF_SKIP_RECOGNITION))

    def run_cultivation(self, *, exam_session=None):
        from .live_core.cultivation import run_native

        return run_native(self, exam_session)

    def bind_opening_cards(self, session, exam):
        mode = self.entry.produce
        if mode not in _MODES:
            return
        if mode in _HAJIME_MODES and not exam.get('lesson'):
            self.live_screen = self.bind_hajime_opening_deck(session, self.live_screen)
            return

        hand = self.live_screen.observation.hand
        slots = self._opening_temporary_upgrade_slots(getattr(self, 'image', None), self.live_screen)
        if slots:
            self.live_screen = self._wait_hajime_deck_review_opening(self.live_screen, temporary_slots=slots)
            pair = self._pair_hajime_opening_hand(hand, hand, slots)
            if pair is None:
                raise ValueError('cultivation_hajime_opening_support_upgrade_unverified')
            self.opening_base_hand, self.opening_support_grades = pair
            hand = self.opening_base_hand
        if mode not in _HAJIME_MODES:
            # NIA has no mandatory combat review. An existing exact route review
            # can supply composition, never draw order or an unobserved hand.
            rows = self._reviewed_deck_rows(session)
            deck = self._hajime_deck_ids(rows, allow_customizations=True)
            if not deck or not hand or Counter(hand) - Counter(deck):
                return
            # The route list is a set of permanent forms. The panel does not
            # specify which of two equal faces received a customization.
            customs = self._opening_customization_receipts((), tuple(zip(deck, rows, strict=True)), (), ())
            if customs is None:
                return
            if customs:
                self.loadout.opening_customizations = customs
            self.deck_ids, self.unread_formation_cards = deck, 0
            self.log(dict(event='nia_exam_opening_deck', source='hiro_produce_review', count=len(deck)))

    def exam_label(self, exam):
        from .live_core.cultivation import exam_label

        return exam_label(self.entry, exam)
