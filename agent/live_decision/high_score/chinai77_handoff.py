"""Read-only HIF handoff assessment. Never import a tracker board into a policy.

Call from the host's background observer, after settlement. Only the isolated
child receives the private candidate. No search, sampling or actions are issued.
"""
from __future__ import annotations

import os
import sys
import json
import threading
import subprocess
from types import SimpleNamespace
from pathlib import Path
from collections import Counter

_IDOL = 'i_card-kcna-3-014'
_STAGES = {
    'qualify-1': ('produce-007', 'mid1'),
    'qualify-2': ('produce-007', 'mid2'),
    'qualify-3': ('produce-007', 'final'),
    'r1': ('produce-008', 'mid1'),
    'r2': ('produce-008', 'final'),
}
_ZONES = ('hand', 'deck', 'grave', 'lost', 'hold')
_EFFECTS = ('stance', 'status', 'ench', 'timers', 'costs', 'pcount')
_OBSERVED = {'turn', 'permil', 'num', 'legal', 'drinks', *_ZONES, *_EFFECTS}
_RESOURCES = ('produce_item_ids', 'drink_ids', 'support_cards', 'main_item_enchant_ids',
              'memory_ability_ids', 'lesson_start_enchant_ids', 'research_card_ids')
_BUSY = threading.Lock()


class _Mismatch(ValueError):
    """Only fixed local field names, never input values or vendor messages."""


def _require(ok, field):
    if not ok:
        raise _Mismatch(field)


def _name(value):
    return isinstance(value, str) and value.strip().casefold() not in ('', 'unknown')


def _index(value):
    return type(value) is int and value >= 0


def _job(owner, job, seen):
    _require(_name(owner) and _index(job) and job > 0, 'receipt')
    _require((owner, job) not in seen, 'duplicate_receipt')
    seen.add((owner, job))


def _diagnosis(reason, steps=0, *, compared=False, difference=None, missing=()):
    return dict(eligible=reason == 'eligible', reason=reason, steps=steps, compared=compared,
                difference=difference, missing=sorted(missing))


def _gate(request, result, selections):
    binding = request.get('binding') or {}
    _require(binding.get('profile') == 'hif' and binding.get('stage') in _STAGES, 'not_hif')
    _require(_name(binding.get('run')) and _name(binding.get('attempt')), 'attempt')
    _require(request.get('mode') == 'verify', 'observation_only')
    events = request['events']
    _require(isinstance(events, list), 'events')
    _require(not any('result_score' in row['after'] for row in events)
             and result.get('status') != 'closed', 'already_closed')
    _require(result.get('status') == 'verified' and result.get('scope') == 'wire_replay', 'not_verified')
    _require(result.get('public_gauge_repaired') is False, 'public_gauge')
    _require(not result.get('receipt_issue') and not result.get('difference'), 'tracker_difference')
    _require(_same(binding, result.get('binding')), 'binding')
    _require(not binding.get('pending') and not request.get('pending')
             and binding.get('handoff', {}).get('settled') is not False, 'pending')
    jobs = set()
    receipts = binding.get('receipts')
    _require(isinstance(receipts, list) and len(receipts) == len(events), 'receipt_count')
    for owner, job in receipts:
        _job(owner, job, jobs)
    _require(len({owner for owner, _ in jobs}) <= 1, 'receipt_owner')
    candidate = result.get('candidate') or {}
    _require(_index(candidate.get('seed')) and candidate['seed'] < 2**32
             and _index(candidate.get('burn')), 'candidate')
    trace = result.get('trace')
    _require(isinstance(trace, list) and len(trace) == len(events) + 1, 'trace_length')
    _require(trace[-1].get('verified') is True and type(trace[-1].get('candidates')) is int
             and trace[-1]['candidates'] == 1, 'not_unique')
    doc = request['loadout']
    _require(doc['idol_card_id'] == _IDOL and request['initial']['exam']['idol'] == _IDOL, 'not_chinai')
    _require((doc['produce_id'], doc['round']) == _STAGES[binding['stage']], 'stage')
    measured = request['initial']['exam']['types']
    _require(isinstance(measured, list) and measured and all(
        v is None or type(v) is int and v in (1, 2, 3) for v in measured), 'schedule')
    _require(request['initial']['exam']['turn'] == 1, 'not_opening')
    for i, mark in enumerate(trace):
        obs = request['initial'] if not i else events[i - 1]['after']
        _require('select' not in obs and not obs.get('pending'), 'pending')
        exam = obs['exam']
        turn = exam['turn']
        _require(_index(turn) and turn > 0 and _index(mark.get('step')) and mark['step'] == i
                 and _index(mark.get('turn')) and mark['turn'] == turn, 'trace_binding')
        _require(_same(exam['types'], measured) and turn <= len(measured)
                 and None not in measured[:turn], 'schedule')
        public = mark.get('public_state')
        if public is not None:
            _require(public.get('piles_match') is True and all(
                _same(public[k], obs['num'][k]) for k in ('score', 'stamina', 'block')), 'public_state')
    _require('pool' in request or None not in measured, 'missing_pool')
    mapped = {}
    for key, menus in selections.items():
        index = int(key)
        _require((_index(key) or str(index) == key) and 0 <= index < len(events)
                 and index not in mapped and isinstance(menus, (list, tuple)), 'selection_step')
        mapped[index] = menus
    return mapped


def assess_handoff(request: dict, result: dict, *, selections=None) -> dict:
    """Compare a Replay.request and track response. A match alone grants nothing."""
    try:
        menus = _gate(request, result, {} if selections is None else selections)
        candidate = {k: result['candidate'][k] for k in ('seed', 'burn')}
        return _isolated(dict(request=request, candidate=candidate, selections=menus))
    except _Mismatch as exc:
        return _diagnosis(str(exc))
    except (KeyError, IndexError, ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        return _diagnosis('invalid_evidence')


def hif_pool(loadout: dict) -> dict:
    """Shared HIF quota by idol and stage. Neither validates the deck nor proves its order."""
    return _isolated(dict(pool=loadout))


def _isolated(payload):
    # Do not keep a large second master resident between assessments or
    # queue stale checks behind a busy worker. Use the same fixed resource
    # directory and original manifest check as the installed ChinAI solver.
    from agent.route.chinai77_policy import resource_root, verify_solver

    if not _BUSY.acquire(blocking=False):
        raise _Mismatch('rule77_busy')
    try:
        root = verify_solver((resource_root() / 'solver77').resolve(strict=True))
        script = Path(__file__).resolve()
        # On Windows the venv executable may be a launcher. A timeout must
        # terminate the actual worker, not leave its master alive as an orphan.
        python = getattr(sys, '_base_executable', None) or sys.executable
        command = [python, '-I', '-B', '-S', '-X', 'utf8', str(script), str(root)]
        env = {k: os.environ[k] for k in ('SystemRoot', 'WINDIR') if k in os.environ}
        # Match the existing 77 interpreter. A below-normal Windows process
        # can starve even on a quota lookup while the host is under load.
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        run = subprocess.run(command, cwd=script.parent, env=env, timeout=30, check=True,
                             input=json.dumps(payload, allow_nan=False, separators=(',', ':')).encode('ascii'),
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=flags)
        row = json.loads(run.stdout)
        if 'error' in row:
            raise _Mismatch(row['error'])
        return row
    except _Mismatch:
        raise
    except subprocess.TimeoutExpired:
        raise _Mismatch('rule77_timeout') from None
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        raise _Mismatch('rule77_unavailable') from None
    finally:
        _BUSY.release()


def _face(card):
    return (card['id'], card['u'], tuple(sorted(map(tuple, card.get('c', ())))), tuple(card.get('g', ())))


def _quota(session):
    from GakumasCLI.tools import hif_seed_solve as solver

    pool, mutable = solver.turn_pool(session)
    values = session.deck.audition_parameter_values
    order = sorted(values, key=values.get, reverse=True)
    _require(sorted(order) == [1, 2, 3] and len(pool) == mutable == session.deck.audition_limit_turn - 3, 'pool')
    return dict(order=order, counts=[pool.count(i) for i in order])


def _stage(doc):
    from GakumasCLI import paths
    from GakumasCLI.scenario import hif

    _require(doc.get('schema') == 'gkms.hif_loadout.v1' and _name(doc.get('idol_card_id'))
             and (doc['produce_id'], doc['round']) in _STAGES.values(), 'loadout')
    _require(not doc.get('include_produce_default') and doc.get('resolve_initial_cards', True) is True and not {
        'seed', 'burn', 'rng', 'randomState', 'action_path', 'future_hands', 'battle_record',
        'turn_parameter_types', 'npc_rng_advances', 'initial_card_id', 'initial_card_ids',
    }.intersection(doc), 'opening_override')
    declared = doc['deck_cards']
    _require(isinstance(declared, list) and declared, 'opening_deck')
    key = hif.difficulty_id_for_idol_card(paths.MASTER_DIR, doc['idol_card_id'])
    _require(doc.get('difficulty_id', key) == key, 'difficulty')
    return key


def _stage_pool(doc):
    """Read only the upstream audition catalog. The full replay rechecks this quota."""
    from GakumasCLI import paths
    from GakumasCLI.scenario import hif
    from GakumasCLI.engine.audition import AuditionCatalog

    key = _stage(doc)
    catalog = AuditionCatalog.load(paths.MASTER_DIR)
    battle = catalog.battle_config_of(key, hif.ROUNDS[doc['round']][0], doc['produce_id'])
    values = catalog.criteria(battle['id'])
    if 'audition_parameter_values' in doc:
        _require(_same({int(k): v for k, v in doc['audition_parameter_values'].items()}, values), 'pool')
    deck = SimpleNamespace(audition_parameter_values=values, audition_limit_turn=int(battle['turn']))
    return _quota(SimpleNamespace(deck=deck))


def _opening(doc, candidate):
    """Resolve cards, fixed placements, attempt costs and quota from the same master."""
    from uinet import uiobs
    from GakumasCLI.tools import hif_seed_solve as solver
    from GakumasCLI.scenario.exam_session import deferred_open

    _stage(doc)
    _require(doc['idol_card_id'] == _IDOL, 'not_chinai')
    declared = doc['deck_cards']
    master = solver.master()
    with deferred_open():
        loading, meta = solver.build_hif_loadout_session(master, doc, 1)
    _require(not meta['unverified'] and meta['plan_type'] == 2, 'unverified_loadout')
    cards = loading.deck.deck
    _require(len(cards) == len(declared), 'opening_order')
    for i, (source, card) in enumerate(zip(declared, cards, strict=True), 1):
        grade = source['current_upgrade_count']
        _require(_index(grade) and _same(card['number'], i) and _same(source.get('number', i), i)
                 and _same(source.get('base_upgrade_count', grade), grade)
                 and _face(uiobs.card_spec(source)) == _face(uiobs.card_spec(card)), 'opening_order')
        template = master.cards.get((source['produce_card_id'], grade))
        custom = [(c['id'], c['customize_count']) for c in source.get('customizes', ())]
        _require(template and len({k for k, _ in custom}) == len(custom)
                 and all(_index(n) and n and (k, n) in master.customizes
                         and k in template.get('produceCardCustomizeIds', ()) for k, n in custom)
                 and sum(n for _, n in custom) <= (template.get('maxCustomizeCount') or 1), 'opening_card')
    # Use 77's own two neutral controls. They establish that the representation
    # survives loading, not that a displayed order is the actual game order.
    pre, offset = solver.prepare(doc)
    _require(pre == [solver.ident(c) for c in declared], 'opening_order')
    _require(loading.deck.audition_parameter_values == meta['criteria'], 'pool')
    quota = _quota(loading)
    _require(offset == candidate['burn'], 'opening_offset')
    got = solver.opening(doc, candidate['seed'])
    _require(got['pre'] == pre and got['k'] == offset, 'opening_order')
    _require(got['mask'] == [solver.placed(c) for c in cards], 'fixed_cards')
    session = got['session']
    _require(not session.deck.select_choices and not session.state.select_index_queue, 'opening_choice')
    return session, uiobs.exam_context(session, meta, doc), got['mask'], quota


def _same(a, b):
    # UIObs status values may be 1 or 1.0. A JSON boolean is not a number.
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def _state(session, context, obs, missing):
    from uinet import uiobs

    _require(not session.finished, 'early_end')
    _require(not getattr(session.deck, 'pending_move_effects', ()), 'pending_move')
    _require(not session.state.unresolved_effects and not session.state.unresolved_statuses, 'unresolved_effects')
    view = uiobs.from_session(session, context)
    exam = obs['exam']
    for key in ('produce', 'step', 'plan', 'idol', 'turn', 'limit', 'permil'):
        _require(_same(exam[key], view['exam'][key]), key)
    schedule = context['types']
    _require(len(exam['types']) == len(schedule) and all(
        measured is None or measured == actual for measured, actual in zip(exam['types'], schedule)), 'schedule')
    for key, value in view['num'].items():
        _require(_same(obs['num'][key], value), key)
    for key in ('v', *_EFFECTS):
        if key not in obs:
            missing.add(key)
        else:
            _require(_same(obs[key], view[key]), key)
    for zone in _ZONES:
        for i, card in enumerate(obs[zone]):
            _require(_name(card['id']) and _index(card['u'])
                     and all(_name(k) and _index(n) and n > 0 for k, n in card.get('c', ()))
                     and all(_name(g) for g in card.get('g', ())), zone)
            if 'p' in card:
                _require(zone == 'hand' and _same(card['p'], view[zone][i]['p']), 'playable')
        shown = [_face(c) for c in obs[zone]]
        native = [_face(c) for c in view[zone]]
        _require(shown == native if zone == 'hand' else Counter(shown) == Counter(native), zone)
    _require(obs['drinks'] == view['drinks'], 'drinks')
    legal = obs['legal']
    _require(all(v == ['end'] or len(v) == 2 and v[0] in ('play', 'drink') and _index(v[1]) for v in legal)
             and len(legal) == len(view['legal']) and set(map(tuple, legal)) == set(map(tuple, view['legal'])), 'legal')


def _slots(slots, size, field):
    _require(isinstance(slots, list) and len(slots) == len(set(slots)) == size
             and all(_index(i) for i in slots), field)


class _Evidence:
    """Host-only instance and receipt bindings, excluded from engine input."""

    def __init__(self, req, placed):
        binding = req['binding']
        self.jobs = set(map(tuple, binding['receipts']))
        proof = binding.get('handoff', {})
        self.missing = set()
        self.frames = proof.get('frames')
        self.actions = proof.get('actions')
        self.names = {}
        self.frame_ids = set()
        instances = proof.get('instances')
        for key in ('order_verified', 'resources_verified', 'settled'):
            if proof.get(key) is not True:
                self.missing.add(key)
        # The host explicitly marks a retained production list or an exam
        # zone reconciliation as insufficient to prove the original order.
        source = proof.get('order_source')
        if not _name(source) or source in ('produce.deck', 'exam_zones'):
            self.missing.add('order_source')
        if 'rules' not in proof:
            self.missing.add('rules')
        else:
            _require(type(proof['rules']) is int and proof['rules'] == 77, 'rules')
        given = proof.get('placed')
        if given is None:
            self.missing.add('placed')
        else:
            _require(isinstance(given, list) and len(given) == len(placed)
                     and all(v is None or v is actual for v, actual in zip(given, placed)), 'fixed_cards')
            if None in given:
                self.missing.add('placed')
        if instances is None:
            self.missing.add('instances')
        else:
            _require(isinstance(instances, list) and all(map(_name, instances))
                     and len(set(instances)) == len(instances) == len(placed), 'instances')
            self.names.update(enumerate(instances, 1))
        for k in _RESOURCES:
            if not isinstance(req['loadout'].get(k), list):
                self.missing.add(k)
        if any(not isinstance(row.get('customizes'), list) for row in req['loadout']['deck_cards']):
            self.missing.add('customizes')
        if any(not _index(row.get('permil')) or row['permil'] > 1000
               for row in req['loadout'].get('support_cards') or ()):
            self.missing.add('support_permils')
        if self.frames is None:
            self.missing.add('frames')
        else:
            _require(isinstance(self.frames, list), 'frames')
            ids = [f['id'] for f in self.frames]
            _require(all(map(_name, ids)) and len(set(ids)) == len(ids) == len(self.jobs) + 1, 'frames')
            self.frame_ids.update(ids)
        if self.actions is None:
            self.missing.add('actions')
        else:
            _require(isinstance(self.actions, list) and len(self.actions) == len(self.jobs), 'actions')
            for i, (row, receipt) in enumerate(zip(self.actions, binding['receipts'], strict=True)):
                _require(_same([row['owner'], row['job_id']], receipt), 'action_receipt')
                if self.frames:
                    _require(row['frame_id'] == self.frames[i]['id'], 'action_frame')

    def _zone(self, zone, native, ids, cards, modifiers):
        from uinet import uiobs

        _require(isinstance(ids, list) and all(map(_name, ids)) and len(ids) == len(native), 'zone_instances')
        shown = dict(zip(ids, cards, strict=True))
        for pos, card in enumerate(native):
            number = card['number']
            face = _face(uiobs.card_spec(card))
            if number not in self.names:
                # Rule 77 numbers generated cards G1, G2, ... . Never bind a
                # hidden pile by order, especially two identical new cards.
                _require(isinstance(number, str) and number.startswith('G') and number[1:].isdigit(),
                         'generated_instances')
                matches = [uid for uid in ids if uid not in self.names.values()
                           and _face(shown[uid]) == face and (zone != 'hand' or uid == ids[pos])]
                _require(matches, 'zone_instances')
                if len(matches) != 1:
                    self.missing.add('generated_instances')
                    continue
                self.names[number] = matches[0]
            uid = self.names[number]
            _require(uid in shown and (zone != 'hand' or uid == ids[pos]), 'zone_instances')
            _require(_face(shown[uid]) == face, 'instance_face')
            tmp, support = card['temporary_upgrade_count'], card['support_upgrade_ids']
            if tmp or support:
                modifiers[uid] = dict(tmp=tmp, supports=support)

    def frame(self, i, session, obs):
        if self.frames is None:
            return
        frame = self.frames[i]
        observed = frame.get('observed', [])
        _require(isinstance(observed, list) and all(map(_name, observed)), 'observed')
        self.missing.update('observed.' + k for k in _OBSERVED.difference(observed))
        for key, zone in (('hand_slots', 'hand'), ('drink_slots', 'drinks')):
            if key not in frame:
                self.missing.add(key)
            else:
                _slots(frame[key], len(obs[zone]), key)
        if 'zones' not in frame or not self.names:
            self.missing.add('zones')
        else:
            modifiers = {}
            seen = set()
            for zone in _ZONES:
                ids = frame['zones'][zone]
                _require(len(set(ids)) == len(ids) and not seen.intersection(ids), 'duplicate_instance')
                seen.update(ids)
                self._zone(zone, getattr(session.deck, zone), ids, obs[zone], modifiers)
            if modifiers and 'modifiers' not in frame:
                self.missing.add('modifiers')
            elif 'generated_instances' not in self.missing:
                _require(_same(modifiers, frame.get('modifiers', {})), 'modifiers')
        triggers = [[t['enchant_id'], t['limit_count'], t['spent_total'], t['limit_count_in_turn'],
                     t['spent_in_turn'], t['phase_count']] for t in session.state.trigger_effect_states
                    if t.get('limit_count', -1) >= 0 or t.get('limit_count_in_turn', -1) >= 0]
        if triggers and 'triggers' not in frame:
            self.missing.add('triggers')
        else:
            _require(_same(triggers, frame.get('triggers', [])), 'triggers')

    def action(self, i, action, obs):
        if self.actions is None:
            return
        row = self.actions[i]
        _require(row['kind'] == action[0], 'action_kind')
        if action == ['end']:
            _require(not {'source_slot', 'instance_id', 'drink_id'}.intersection(row), 'end_target')
            return
        if self.frames is None:
            return
        frame = self.frames[i]
        slot = action[1]
        field = 'hand_slots' if action[0] == 'play' else 'drink_slots'
        if field in frame:
            _require(_index(row['source_slot']) and row['source_slot'] == frame[field][slot], 'source_slot')
        if action[0] == 'drink':
            _require(row['drink_id'] == obs['drinks'][slot], 'drink_id')
        elif 'zones' in frame:
            _require(row['instance_id'] == frame['zones']['hand'][slot], 'played_instance')


def _selection(menu, evidence, row, token, owner):
    numbers = menu['candidate_numbers']
    _require(numbers and len(numbers) == len(set(numbers)), 'selection_menu')
    _require(len(token) == 2 and token[0] == 'select', 'selection_command')
    requested = token[1]
    _slots(requested, len(requested), 'selection_indices')
    _require(all(i < len(numbers) for i in requested)
             and min(len(numbers), menu['pick_min']) <= len(requested) <= min(len(numbers), menu['pick_max']),
             'selection_size')
    for key in ('candidate_numbers', 'effect_id', 'pick_min', 'pick_max', 'produce_card_search_id'):
        if key in row:
            _require(_same(row[key], menu[key]), 'selection_menu')
    if row.get('receipt') is not None:
        receipt, engine = row['receipt'], row.get('engine_instances')
        if engine is None:
            evidence.missing.add('engine_instances')
        _job(receipt['owner'], receipt['job_id'], evidence.jobs)
        _require(receipt['owner'] == owner and _name(receipt['frame_id'])
                 and receipt['frame_id'] not in evidence.frame_ids
                 and receipt['effect'] == menu['effect_id'], 'choice_receipt')
        evidence.frame_ids.add(receipt['frame_id'])
        slots = receipt['slots']
        _slots([k for k, _ in slots], len(requested), 'choice_slots')
        _require(isinstance(engine, list) and len(engine) == len(numbers)
                 and all(n in evidence.names for n in numbers), 'selection_origin')
        candidates = [evidence.names[n] for n in numbers]
        _require(Counter(engine) == Counter(candidates) and row.get('candidate_instances', candidates) == candidates,
                 'selection_instances')
        picked = [engine[j] for j in requested]
        _require([uid for _, uid in slots] == picked, 'choice_binding')
        selected = [candidates.index(uid) for uid in picked]
        _require(_same(row.get('picked_numbers', [numbers[k] for k in selected]),
                       [numbers[k] for k in selected]), 'choice_binding')
    else:
        # Backward-compatible numerical comparison for the 275 offline fixtures.
        # Equal counts or menu offsets alone do not bind a physical selection.
        evidence.missing.add('choice_receipt')
        picks = row.get('picked_numbers')
        _require('candidate_numbers' in row and isinstance(picks, list)
                 and len(picks) == len(set(picks)) == len(requested)
                 and all(type(n) in (int, str) and n in numbers for n in picks), 'selection_binding')
        selected = [numbers.index(n) for n in picks]
    return 'select', selected


def _advance(session, action, tokens, menus, evidence, owner):
    from GakumasCLI.scenario.hif_live import apply_prefix

    if len(tokens) > len(menus):
        evidence.missing.add('selections')
    _require(len(tokens) == len(menus), 'selection_count')
    commands = []
    for row, token in zip(menus, tokens, strict=True):
        # proof77.target_search's prefix probe: discover the next menu afresh
        # on a disposable clone. Discard ALL heuristic picks and its poststate.
        probe = session.clone()
        probe.deck.select_choices = []
        apply_prefix(probe, [*commands, action])
        _require(not probe.state.select_index_queue and probe.deck.select_choices, 'selection_not_offered')
        commands.append(_selection(probe.deck.select_choices[0], evidence, row, token, owner))
    # Only the explicitly bound choices may advance the comparison session.
    apply_prefix(session, [*commands, action])
    if session.deck.select_choices:
        evidence.missing.add('choice_receipt')
    _require(not session.state.select_index_queue and not session.deck.select_choices, 'selection_not_replayed')


def _replay(request, candidate, selections):
    steps = 0
    missing = set()
    try:
        session, context, placed, pool = _opening(request['loadout'], candidate)
        if 'pool' in request:
            _require(_same(request['pool'], pool), 'pool')
        evidence = _Evidence(request, placed)
        missing = evidence.missing
        before = request['initial']
        _state(session, context, before, missing)
        evidence.frame(0, session, before)
        for i, event in enumerate(request['events']):
            action, *tokens = event['actions']
            _require(any(_same(action, a) for a in before['legal']), 'action')
            evidence.action(i, action, before)
            _advance(session, action, tokens, selections.get(str(i), []), evidence,
                     request['binding']['receipts'][i][0])
            before = event['after']
            _state(session, context, before, missing)
            evidence.frame(i + 1, session, before)
            steps += 1
        reason = 'missing_evidence' if missing else 'eligible'
        return _diagnosis(reason, steps, compared=True, missing=missing)
    except _Mismatch as exc:
        return _diagnosis('replay_mismatch', steps, compared=True, difference=str(exc), missing=missing)
    except (KeyError, ValueError, IndexError, TypeError, AttributeError, OverflowError):
        return _diagnosis('invalid_evidence', steps, compared=True, missing=missing)


def _run(payload, root):
    _require(sys.flags.isolated and sys.dont_write_bytecode and sys.flags.no_user_site and sys.flags.no_site,
             'rule77_unavailable')
    folder = root / 'build/pick-preflight-upstream'
    ref = json.loads((folder / 'runtime-77.json').read_bytes())
    _require(ref['wheel'] == '876146f8f71433af9229eb046a72f4d1160d7e99'
             and ref['mirror'] == 'bab2c70b46b4841958abce35594a2fbdef8611a9', 'rule77_unavailable')
    sys.path.insert(0, str(folder / 'runtime-77'))
    from GakumasCLI import paths
    from GakumasCLI.native import native_session

    paths.ensure_roots()
    _require(native_session._lib().exam_rules_version == 77, 'rule77_unavailable')
    if 'pool' in payload:
        return _stage_pool(payload['pool'])
    return _replay(**payload)


if __name__ == '__main__':
    try:
        response = _run(json.load(sys.stdin), Path(sys.argv[1]))
    except _Mismatch as error:
        response = dict(error=str(error))
    except Exception:
        response = dict(error='rule77_unavailable')
    print(json.dumps(response, allow_nan=False))
