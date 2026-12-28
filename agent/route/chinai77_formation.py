"""Collect formation facts from the existing Hiro selection and inventory reads."""
from __future__ import annotations

import re
import inspect
from pathlib import Path
from functools import cached_property
from contextlib import ExitStack, contextmanager
from collections import Counter, defaultdict
from dataclasses import dataclass

from agent.live_decision.hiro_runtime import hiro_module


@contextmanager
def match_memory_banners():
    """Keep Hiro's numeric sibling check, excluding a double-read of the HIF badge."""
    from agent.route.hiro_cultivation import _replace

    writer = hiro_module('produce.formation_writer')
    read = writer._abilities_text

    def text(key):
        return re.sub(r'H\.I\.F[A-Za-z0-9]*(?=H\.I\.F専用重複発動不可)', '', read(key))

    with _replace(writer, '_abilities_text', text):
        yield


def observe_picker(picker, advisor):
    """Use the two images already read by Picker.read_selected, without extra swipes or OCR."""
    from agent.route.hiro_cultivation import _replace

    vision = hiro_module('vision.memory')
    entry_key = hiro_module('produce.memory_picker').entry_key
    read, flip = picker.read_selected, picker.to_page

    def selected():
        extra = {}

        def observe(page, **kw):
            img, boxes = flip(page, **kw)
            try:
                if page == 1:
                    extra['customized'] = vision._customized(img)
                else:
                    details = vision.read_ability_page(img, [(text, box) for text, _, box in boxes])
                    if details['ability']:
                        extra.update(ability=details['ability'], ability_truncated=details['ability_truncated'])
            except Exception as error:
                advisor.issue('memory page', error)
            return img, boxes

        with _replace(picker, 'to_page', observe):
            item = read()
        if item.get('card') and extra:
            # Preserve the upstream inventory/selection key. A fresh selection
            # can supply the missing badge of an older cached inventory.
            key = entry_key(item)
            seen = advisor.formation.setdefault('observed', {})
            if key in seen and seen[key] != extra:
                seen[key] = None
            else:
                seen[key] = extra
            item.update(extra)
        return item

    picker.read_selected = selected
    return picker


@dataclass(frozen=True)
class _UnbadgedEffect:
    key: str
    lines: tuple[str, ...]
    printed: str


def _matches_unbadged_art(crop, template):
    """Reject a green count disc, even when the card illustration is green too."""
    import cv2
    import numpy as np

    if (crop.shape != (148, 148, 3) or crop.dtype != np.uint8
            or template.shape != (48, 48, 3) or template.dtype != np.uint8):
        return False
    # The 27px badge sits at approximately (73, 112) in the detail icon.
    # A diffuse pattern of green lines is different from a solid count disc.
    hsv = cv2.cvtColor(crop[90:130, 47:99], cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (45, 120, 120), (85, 255, 255))
    areas = cv2.connectedComponentsWithStats(green, connectivity=8)[2][1:, cv2.CC_STAT_AREA]
    if not areas.size or areas.max() >= 100:
        return False
    # Compare the center normally masked out of the gallery search. Text
    # and count occlusion must not be taken as evidence of the original art.
    small = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
    patch = np.s_[31:39, 20:28]

    def lab(image):
        return cv2.cvtColor(image[patch], cv2.COLOR_BGR2LAB).astype(np.float32)

    observed, original = lab(small), lab(template)
    if min(observed.std(axis=(0, 1)).max(), original.std(axis=(0, 1)).max()) < 6:
        return False
    distances = np.linalg.norm(observed - original, axis=2)
    return distances.mean() <= 18 and np.percentile(distances, 90) <= 35


def unbadged_effect(crop, icon, boxes):
    """Collect same-frame evidence for a possible false positive green badge."""
    import numpy as np

    from .chinai77_state_master import text_key

    if (icon.get('method') != 'render' or not icon.get('known') or not icon.get('asset')
            or not icon.get('card') or crop.shape != (148, 148, 3)):
        return None
    path = hiro_module('vision.prebuilt_card_art').render_archive()
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as data:
        indexes = np.flatnonzero(data['names'] == icon['asset'])
        if len(indexes) != 1 or not _matches_unbadged_art(crop, data['imgs'][indexes[0]]):
            return None
    rows = sorted(((y1+y2)//2, x1, x2, text, score) for text, score, (x1, y1, x2, y2) in boxes
                  if 270 <= (y1+y2)//2 <= 510)
    printed = []
    for y, left, right, text, score in rows:
        if y < 305 and text_key(text).endswith('のみ'):
            continue
        # A small star to the left of a printed effect is sometimes returned
        # as one weak digit. Do not discard an inline number or an entire row.
        if (210 <= left < right <= 250 and right-left <= 28 and len(text_key(text)) == 1 and 0 <= score < .65
                and any(x >= 275 and abs(yy-y) <= 6 and conf >= .9 for yy, x, _, _, conf in rows)):
            continue
        if left < 190 or not .8 <= score <= 1:
            return None
        printed.append(text)
    if not printed:
        return None
    return _UnbadgedEffect(icon['card'], tuple(row[3] for row in rows), text_key(''.join(printed)))


class MemoryBranches:
    """Join Arena's printed effects to master branches, with no global numeric-ID assumption."""
    def __init__(self, tracker):
        from agent.route.customization import CustomizationCatalog
        from agent.utils.runtime_paths import resolve_runtime_path

        local = CustomizationCatalog.load(*(
            resolve_runtime_path(Path('assets/data') / name, Path('data') / name)
            for name in ('skill_cards.csv', 'customizations.json')))
        self.catalog = local.identity_catalog
        self.tracker = tracker
        self.mapping = {}
        signatures = defaultdict(set)
        for row in tracker.db.rows('ProduceCard'):
            options = row['produceCardCustomizeIds']
            if row['upgradeCount'] != 1 or not options:
                continue
            try:
                number = self.catalog.resolve_skill_card(row['name'], upgraded=True)
            except ValueError:
                continue
            local_ids = self.catalog.available_customization_ids(number)
            if len(local_ids) != len(options):
                continue
            # Both data sources expose the game's displayed left-to-right order.
            # Check every price level, then rule out inconsistent translations
            # of the same local effect across different cards and wrappers.
            mapping = dict(zip(map(str, local_ids), options, strict=True))
            paired = {}
            for key, branch in mapping.items():
                costs = tuple(map(int, str(local.options[key]['price']).split(',')))
                steps = sorted(tracker.db.by_id('ProduceCardCustomize', branch), key=lambda r: r['customizeCount'])
                if tuple(r['producePoint'] for r in steps) != costs:
                    break
                paired[key] = tuple(tuple(r['produceCardGrowEffectIds']) for r in steps)
            else:
                for key, signature in paired.items():
                    signatures[key].add(signature)
                self.mapping[row['id']] = (number, mapping)
        self.ambiguous = {key for key, values in signatures.items() if len(values) != 1}

    def _compare_print(self, key, effect):
        from agent.route.chinai77_state_master import text_key

        row = self.tracker._by_id('ProduceCard', key[0], upgradeCount=key[1])
        lines = effect[1:] if effect[0].endswith('のみ') else effect
        printed = text_key(''.join(lines)).replace('絕', '絶')
        text = text_key(''.join(part['text'] for part in row['produceDescriptions']))
        return row, printed, text

    @cached_property
    def _effect_text(self):
        """Only reuse an added effect's text when all its printed forms agree."""
        from agent.route.chinai77_state_master import text_key

        variants = defaultdict(set)
        for row in self.tracker.db.rows('ProduceCard'):
            pieces = defaultdict(list)
            for part in row['produceDescriptions']:
                effect = part.get('originProduceExamEffectId')
                if effect:
                    pieces[effect].append(part['text'])
            for effect, words in pieces.items():
                variants[effect].add(text_key(''.join(words)))
        return {effect: next(iter(forms)) for effect, forms in variants.items() if len(forms) == 1}

    def _visible_additions(self, row, text, branches):
        """Prove every single alteration changes the visible body before the footer."""
        from agent.route.chinai77_state_master import text_key

        if not text.endswith('重複不可') or row['maxCustomizeCount'] != 1:
            return {}
        cost = text_key(''.join(p['text'] for p in row['produceDescriptions'] if p['isCost']))
        reduce_cost = 'ProduceCardGrowEffectType_Cost' + row['costType'].removeprefix('ExamCostType_Exam') + 'Reduce'
        additions = {}
        for branch in branches:
            ids = self.tracker._by_id('ProduceCardCustomize', branch, customizeCount=1)['produceCardGrowEffectIds']
            if len(ids) != 1:
                return {}
            grow = self.tracker._by_id('ProduceCardGrowEffect', ids[0])
            if (grow['effectType'] == reduce_cost and 0 < grow['value'] <= row['costValue']
                    and cost and cost.endswith(str(row['costValue'])) and cost in text):
                continue
            if grow['effectType'] != 'ProduceCardGrowEffectType_EffectAdd':
                return {}
            body = self._effect_text.get(grow['playProduceExamEffectId'])
            if not body or body in text:
                return {}
            additions[branch] = body
        return additions

    def _printed_form(self, key, effect, branches):
        """Compare the picker's green badge against this form's printed effects."""
        from agent.route.chinai77_state_master import text_key

        row, printed, text = self._compare_print(key, effect)
        if not branches and key[1] == 0:
            # Green artwork can overlap Hiro's badge crop. Only accept the
            # entire unmodified description of a form with no custom slots.
            return {} if text and printed == text else None
        if row['maxCustomizeCount'] != 1 or not row['costValue'] or not text.endswith('レッスン中1回'):
            return None
        # Some cards offer either a printed cost reduction or removal of the
        # once-only limit. Require positive evidence of the *unchanged* cost.
        cost = text_key(''.join(p['text'] for p in row['produceDescriptions'] if p['isCost']))
        body = text.removesuffix('レッスン中1回')
        if not cost or cost not in body or printed != body:
            return None
        reduce_cost = 'ProduceCardGrowEffectType_Cost' + row['costType'].removeprefix('ExamCostType_Exam') + 'Reduce'
        remove_limit = []
        for branch in branches:
            ids = self.tracker._by_id('ProduceCardCustomize', branch, customizeCount=1)['produceCardGrowEffectIds']
            if len(ids) != 1:
                return None
            grow = self.tracker._by_id('ProduceCardGrowEffect', ids[0])
            if (grow['effectType'] == 'ProduceCardGrowEffectType_PlayMovePositionTypeChange'
                    and grow['playMovePositionType'] == 'ProduceCardMovePositionType_Grave'):
                remove_limit.append(branch)
            elif grow['effectType'] != reduce_cost or grow['value'] <= 0:
                return None
        return {remove_limit[0]: 1} if len(remove_limit) == 1 else None

    def verified_unbadged(self, card, effect, proof):
        """Check for one legal, unmodified body on the same fully observed form."""
        from .chinai77_state_master import text_key

        cid, up = card['card_id'], card['upgrade']
        if (not isinstance(proof, _UnbadgedEffect) or up != 1 or cid not in self.mapping
                or not effect or proof.lines != tuple(effect)
                or hiro_module('vision.memory_icons').card_key(cid) != proof.key):
            return False
        cap, branches = self.tracker.cards[cid, up]
        number, mapping = self.mapping[cid]
        if (cap <= 1 or not branches or set(mapping.values()) != set(branches)
                or self.ambiguous.intersection(mapping)):
            return False
        body = self.tracker._by_id('ProduceCard', cid, upgradeCount=up)['produceDescriptions']
        if not proof.printed or proof.printed != text_key(''.join(part['text'] for part in body)):
            return False
        title = self.catalog.skill_card_title(number)
        text = '\n'.join((title, proof.printed))
        raw = '\n'.join((title, *effect))
        return (self.catalog.has_complete_skill_card_effect_view(number, text)
                and self.catalog.resolve_effective_customizations_unconstrained(number, text) == {}
                and self.catalog.resolve_effective_customizations_unconstrained(number, raw) == {})

    def resolve(self, card, badge, effect):
        key = (card['card_id'], card['upgrade'])
        cap, branches = self.tracker.cards[key]
        if badge is False or not branches and badge is None:
            return {}
        if badge is True and effect and (not branches or cap == 1):
            printed = self._printed_form(key, effect, branches)
            if printed is not None:
                return printed
        if key[1] != 1 or key[0] not in self.mapping or not effect:
            return None
        number, mapping = self.mapping[key[0]]
        text = '\n'.join([self.catalog.skill_card_title(number), *effect])
        if badge is True and cap == 1:
            # Never force a positive branch from green artwork. The effect
            # interpreter must also distinguish zero from all positive counts.
            row, printed, original = self._compare_print(key, effect)
            additions = self._visible_additions(row, original, branches)
            if original and printed == original:
                # A green illustration can trip the badge. The arena parser
                # cannot always distinguish "extra play" from "upgrade hand".
                if additions:
                    return {}
                levels = self.catalog.resolve_effective_customizations_unconstrained(number, text)
                return None if levels else {}
            resolve = self.catalog.resolve_effective_customizations
            # The installed strict-only reader has no completion switch.
            options = {'allow_positive_completion': False} if 'allow_positive_completion' in inspect.signature(
                resolve).parameters else {}
            from agent.arena_winrate.catalog import ArenaCatalogError
            try:
                levels = resolve(number, text, expected_count=1, **options)
            except ArenaCatalogError:
                # A non-unique result from the installed strict reader is unknown.
                return None
            if any(mapping[k] in additions and additions[mapping[k]] not in printed for k in levels):
                return None
        elif badge is True:
            levels = self.catalog.resolve_effective_customizations_without_badge_count(number, text)
        else:
            levels = self.catalog.resolve_effective_customizations_unconstrained(number, text)
        if levels.keys() & self.ambiguous or sum(levels.values()) > cap:
            return None
        return {mapping[k]: v for k, v in levels.items()}


def memory_abilities(item, advisor):
    if item.get('ability_truncated'):
        body = advisor.tracker.displayed_memory_ability(item.get('ability')) if advisor is not None else None
        return [body] if body else None
    # Detail keeps the HIF banner intact. The ordinary picker can split
    # that same banner across the two stat columns.
    return [item['ability']] if item.get('ability') else item.get('abilities')


def selected_memories(plan, inventory, advisor=None):
    """Match detailed inventory rows before the planner drops disabled/custom flags."""
    chosen = (plan.get('memory') or {}).get('chosen') or []
    if not chosen:
        return None
    entries = inventory.get('entries', ()) if isinstance(inventory, dict) else inventory
    by_key = {}
    if entries:
        key_for = hiro_module('produce.memory_picker').entry_key
        for item in entries:
            if item.get('card') and isinstance(item.get('stats'), dict):
                by_key.setdefault(key_for(item), []).append(item)
    result, resolver, skills = [], None, None
    if getattr(advisor, 'hif8', False) is True or getattr(advisor, 'package_mode', False) is True:
        from .chinai77_roster import MemorySkills

        skills = MemorySkills(advisor.tracker)
    for pick in chosen:
        matches = by_key.get(pick.get('key'), [])
        if len(matches) > 1:
            matches = [m for m in matches if m.get('slice') == pick.get('slice')
                       and list(m.get('cell') or ()) == pick.get('cell')]
        if len(matches) != 1:
            if pick.get('key') or skills is not None:
                raise ValueError('memory inventory key not unique')
            result.append(pick)
            continue
        item, = matches
        if advisor is not None and (fresh := advisor.formation.get('observed', {}).get(pick.get('key'))):
            item = {**item, **fresh}
        if (item['card']['card_id'], item['card']['upgrade']) != (pick['card_id'], pick['upgrade']):
            raise ValueError('memory identity mismatch')
        abilities = memory_abilities(item, advisor)
        if skills is not None:
            abilities = skills.read(item, abilities)
        card = dict(item['card'])
        for key in ('customize', 'cz', 'customizes'):
            if item.get(key):
                card[key] = item[key]
        badge = item.get('customized')
        if (advisor is not None and badge is not False
                and not any(card.get(k) for k in ('customize', 'cz', 'customizes'))):
            try:
                if resolver is None:
                    resolver = MemoryBranches(advisor.tracker)
                proof = item.get('unbadged_effect')
                if badge is True and proof and resolver.verified_unbadged(card, item.get('effect'), proof):
                    levels = {}
                else:
                    levels = resolver.resolve(card, badge, item.get('effect'))
                if levels is not None:
                    card['customize'] = levels
                    badge = bool(levels)
            except (KeyError, TypeError, ValueError, OSError) as error:
                advisor.issue('memory customization', error)
        result.append(dict(card=card, timing=item.get('timing'), abilities=abilities, customized=badge))
    return result


def _memories_verified(expected, seen, written):
    # Hiro's write_memory returns after reading the whole set back. Only
    # corroborate a low-margin icon with the same slot written on this run.
    slots = {row['slot']: row['to'] for row in written
             if not row.get('dry_run') and row.get('slot') is not None and row.get('to')}
    cards = Counter(row['card'] for row in seen if row.get('card') and not row.get('plan_mismatch')
                    and (row.get('known') or slots.get(row.get('slot')) == row['card']))
    return bool(expected) and cards == Counter(expected)


def _team(support, actual, borrowed, *, detailed=False):
    own = support.get('own') or []
    known = {row['support_card_id']: row.get('level_now') or row.get('level') for row in own}
    slots = actual.get('slots') or []
    tile = (actual.get('rental') or {}).get('tile') or {}
    rental = borrowed or tile
    if detailed and tile.get('support_card_id'):
        if borrowed and any(borrowed.get(k) is not None and tile.get(k) is not None and borrowed[k] != tile[k]
                            for k in ('support_card_id', 'level')):
            raise ValueError('租借确认记录与最终编成不一致')
        rental = tile
        if borrowed and borrowed.get('support_card_id') == tile['support_card_id']:
            rental = {**borrowed, **{k: v for k, v in tile.items() if v is not None}}
    # The recommendation for the sixth slot is often an estimated max-level
    # card. Only the chosen rental or an occupied slot is a real observation.
    if not rental:
        raise ValueError('missing actual rental')
    if not slots:
        raise ValueError('no observed support slots')
    verified = []
    for i, slot in enumerate([*slots, rental]):
        key = slot.get('support_card_id')
        level = slot.get('level') or (known.get(key) if i < 5 else None)
        if not key or type(level) is not int:
            raise ValueError('unidentified support or level')
        item = {'support_card_id': key, 'level': level}
        if detailed:
            from .chinai77_roster import support_rank

            sources = [slot]
            if i < 5 and known.get(key) == level:
                sources.extend(row for row in own if row['support_card_id'] == key)
            if i == 5 and borrowed and borrowed.get('support_card_id') == key:
                sources.append(borrowed)
            rank = support_rank(*sources)
            if rank is not None:
                item['limit_rank'] = rank
        verified.append(item)
    if len(verified) != 6 or len({c['support_card_id'] for c in verified}) != 6:
        raise ValueError('incomplete support team')
    return verified


def _manual_inventory(advisor, entries, seen, icons):
    from .chinai77_roster import manual_plan

    manual = manual_plan(entries, seen, icons, hiro_module('produce.memory_picker').entry_key)
    return selected_memories(manual, entries, advisor)


def _inspect_saved_set(rt, advisor, icons, set_no):
    from .hif_preselect_memory import MemoryReadError, read_step3_memories

    saved = advisor.formation.get('manual') or []
    entries = saved.get('entries', []) if isinstance(saved, dict) else saved

    def validate(row, item):
        try:
            memory, = _manual_inventory(advisor, [item], [row], icons)
            card = advisor.tracker.card(memory['card'])
        except (LookupError, TypeError, ValueError, OSError):
            raise MemoryReadError('回忆能力或赠牌未通过规则表校验') from None
        if memory.get('customized') is not False and not card['cz']:
            raise MemoryReadError('回忆定制分支未知')
        if memory.get('timing') not in ('start', 'mid') or memory.get('abilities') is None:
            raise MemoryReadError('回忆发放时点或能力未知')

    def cached(row):
        matches = [item for item in entries if (cid := (item.get('card') or {}).get('card_id'))
                   and icons.card_key(cid) == row['card']]
        if len(matches) == 1:
            try:
                validate(row, matches[0])
                return matches[0]
            except (LookupError, TypeError, ValueError, OSError):
                pass  # A partial inventory needs a fresh observation of this slot.
        return None

    return read_step3_memories(rt, set_no=set_no, cached=cached, validate=validate, tracker=advisor.tracker)


@contextmanager
def watch_formation(advisor, plan, *, rt=None):
    """Observe Step 2/3 and inspect missing saved-set evidence before leaving Step 3."""
    from agent.route.hiro_cultivation import _replace

    steps = hiro_module('produce.formation_steps')
    screens = hiro_module('vision.support_screens')
    icons = hiro_module('vision.memory_icons')
    rental = hiro_module('produce.rental')
    opening = hiro_module('runtime.opening')
    advance = opening._tap_next_once
    check_support, read_support = steps.check_support, screens.read_support_formation
    read_icons, confirm = icons.read_step3_icons, rental._tap_and_decide
    data = {}
    plan = plan or {}
    package = getattr(advisor, 'package_mode', False) is True
    full = getattr(advisor, 'hif8', False) is True or package
    preselect = package and not plan.get('memory') and 'preselect_set' in advisor.formation
    requested = advisor.formation.get('rental_request') if package else None
    gate = None
    if requested is not None:
        from .hif_rental import RentalSession

        if not preselect or rt is None:
            raise ValueError('HIF 借卡：未能绑定此次支援编成，未启用自动替代。')
        request, support_set = requested
        gate = RentalSession(request, rt, support_set, read_support, getattr(rt.raw_device, 'log', None))

    if preselect:
        from .hif_preselect_memory import MemoryReadError, memory_guard, guard_step3_next

        set_no = advisor.formation['preselect_set']
        check_memory = steps.check_memory_set

        def checked_memory(*args, **kwargs):
            result = check_memory(*args, **kwargs)
            # The next-button loop has a 20-second timeout. Inspect the slots
            # before it begins, then recheck the actual frame used for Next.
            data.pop('confirmed_step3', None)
            with memory_guard(advisor):
                if rt is None:
                    raise MemoryReadError('回忆核对缺少当前运行环境')
                data['reference'], data['entries'] = _inspect_saved_set(rt, advisor, icons, set_no)
            return result

    def verify():
        from .chinai77_roster import issued

        try:
            if data.get('account_error'):
                raise ValueError(data['account_error'])
            if package and (advisor.idol != advisor.tracker.idol_id or not data.get('final_support')):
                raise ValueError('策略包偶像或最终支援编成未确认')
            if data.get('rental_empty'):
                raise ValueError('最终支援编成的租借格为空')
            if gate is not None:
                if not gate.sent:
                    raise ValueError('缺少已核实的支援页提交记录')
                gate.verify(data.get('support'))
            team = _team(plan.get('support') or {}, data.get('support') or {}, data.get('rental'), detailed=True)
            seen = data.get('memories') or []
            inventory = advisor.formation.get('memories')
            if not plan.get('memory'):
                if preselect and not data.get('confirmed_step3'):
                    raise ValueError('未完成第 3 步最终回忆核对')
                saved = data['entries'] if preselect else advisor.formation.get('manual') or []
                entries = saved.get('entries', []) if isinstance(saved, dict) else saved
                inventory = _manual_inventory(advisor, entries, seen, icons)
            roster = issued(advisor.tracker, team, inventory, seen, advisor.formation.get('written', ()), icons)
            advisor.policy.confirm_formation(roster)
            advisor.save(flush=True)
        except (LookupError, TypeError, ValueError, OSError) as error:
            advisor.blocked('编成核对', error)

    def formation(image, *args, **kw):
        observed = read_support(image, *args, **kw)
        if observed and observed.get('view') == 'step2':
            data['support'] = observed
        return observed

    def checked(image, *args, **kw):
        outcome = check_support(image, *args, **kw)
        try:
            if 'support' not in data:
                formation(image)
            texts = hiro_module('vision.ocr').screen_texts(image)
            observed = advisor.tracker.visible_account(texts)
            if full:
                account = advisor.tracker.export_state()['account']
                if any(k in account and account[k] != v for k, v in observed.items()):
                    raise ValueError('偶像设置与编成读数冲突')
            advisor.tracker.update(**observed)
        except Exception as error:
            if full:
                data['account_error'] = str(error)
            advisor.issue('formation', error)
        if gate is not None:
            # Even an existing rental makes Hiro skip rental_pick. Check it here
            # before either that branch or the Step 2 navigation loop can run.
            data['rental'] = gate.choose()
        return outcome

    def selected(row, ctrl):
        ok = confirm(row, ctrl)
        if ok:
            data['rental'] = row.get('card')
        return ok

    def next_once(rt, frame, indicator, match, step):
        if gate is not None and step == 2:
            sent = gate.advance(rt, frame, match, lambda: advance(rt, frame, indicator, match, step))
        elif preselect and step == 3:
            with memory_guard(advisor):
                if data.get('confirmed_step3'):
                    return False
                if hiro_module('runtime.nav').find(frame, indicator) is None:
                    return False
                if 'reference' not in data:
                    raise MemoryReadError('未读取第 3 步回忆详情')
                with guard_step3_next(rt, frame, set_no, data['reference']) as receipt:
                    sent = advance(rt, frame, indicator, match, step)
                if bool(sent) != bool(receipt):
                    raise MemoryReadError('回忆页提交回执不一致，已停止。')
                if sent:
                    data['memories'] = receipt
                    data['confirmed_step3'] = True
        else:
            sent = advance(rt, frame, indicator, match, step)
        if sent and step == 2:
            # check_support runs *before* the rental. The existing next-button
            # frame shows the selected team, even when the list row was partial.
            data['final_support'] = False
            try:
                final = gate.final if gate is not None else read_support(frame.img)
                if final and final.get('view') == 'step2':
                    if full:
                        data['support'] = final
                        data['final_support'] = True
                        data['rental_empty'] = (final.get('rental') or {}).get('empty') is True
                        if package and gate is None and callable(log := getattr(getattr(rt, 'raw_device', None), 'log', None)):
                            from .hif_rental import note_automatic

                            note_automatic(final, log)
                    else:
                        data['final_team'] = _team(plan.get('support') or {}, final, None)
            except (LookupError, TypeError, ValueError, OSError):
                pass  # The observed own slots and rental remain available.
        if full and not preselect and sent and step == 3:
            # Reuse the very frame on which the host verified the final Next button.
            memories(frame.img, expect=(plan.get('memory') or {}).get('cards') or None)
            data['confirmed_step3'] = True
        return sent

    def memories(*args, **kwargs):
        result = read_icons(*args, **kwargs)
        if not preselect:
            data['memories'] = result
        return result

    with ExitStack() as scope:
        if gate is not None:
            scope.enter_context(_replace(steps, 'rental_pick', gate.forbid_fallback))
        if preselect:
            scope.enter_context(_replace(steps, 'check_memory_set', checked_memory))
        if full:
            advisor.formation['verify'] = verify
            scope.callback(advisor.formation.pop, 'verify', None)
        if not package and (plan.get('support') or {}).get('method') == 'chinai77':
            from .chinai77_lineup import prefer_rental

            select = hiro_module('brain.support_select')
            original = select.rental_scorer

            def reference_scorer(own, main, plan, *, any_attr):
                return prefer_rental(original(own, main, plan, any_attr=True))

            scope.enter_context(_replace(select, 'rental_scorer', reference_scorer))
        scope.enter_context(_replace(screens, 'read_support_formation', formation))
        scope.enter_context(_replace(steps, 'check_support', checked))
        scope.enter_context(_replace(icons, 'read_step3_icons', memories))
        scope.enter_context(_replace(rental, '_tap_and_decide', gate.forbid_fallback if gate is not None else selected))
        scope.enter_context(_replace(opening, '_tap_next_once', next_once))
        yield

    if full:
        return  # This path commits the confirmed team once, before the charged start.

    try:
        rows = data.get('final_team') or _team(plan.get('support') or {}, data.get('support') or {}, data.get('rental'))
        advisor.tracker.bind_formation({'supports': rows})
    except (LookupError, TypeError, ValueError) as error:
        advisor.issue('support', error)
    try:
        inventory = advisor.formation.get('memories')
        seen = data.get('memories') or []
        expected = (plan.get('memory') or {}).get('cards') or []
        if not _memories_verified([icons.card_key(k) for k in expected], seen, advisor.formation.get('written', ())):
            raise ValueError('selected memories not verified')
        if not inventory or any(row.get('abilities') is None for row in inventory):
            raise ValueError('memory abilities unavailable')
        advisor.tracker.bind_formation({'memories': inventory})
    except (LookupError, TypeError, ValueError) as error:
        advisor.issue('memory', error)
    advisor.save(flush=True)
