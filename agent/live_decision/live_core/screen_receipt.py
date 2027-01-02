"""Persist the currently dispatched visible action without saving a screen image."""

from copy import deepcopy

from .receipts import checked_job, _require_phase
from ..high_score.contracts import ActionKind

_KINDS = {'play': ActionKind.PLAY_CARD, 'drink': ActionKind.USE_DRINK, 'skip': ActionKind.END_TURN}
_CONFIRM = {'card-confirm', 'drink-use', 'primary', 'dialog-confirm'}


def _point(value):
    x, y = value
    if type(x) is not int or type(y) is not int:
        raise ValueError('screen_exam_tap_point_missing')
    return x, y


def _signature(value, token):
    remaining, hp, genki, hand, drinks = value
    hand = tuple((name, available) for name, available in hand)
    drinks = tuple((slot, key) for slot, key in drinks)
    if (type(remaining) is not int or remaining < 0 or any(v is not None and type(v) is not int for v in (hp, genki))
            or any(type(slot) is not int or slot < 0 for slot, _ in drinks)
            or len(dict(drinks)) != len(drinks)):
        raise ValueError('screen_exam_signature_invalid')
    kind, _, number = token.partition(':')
    if token != 'skip':
        if kind not in ('play', 'drink') or not number.isdecimal():
            raise ValueError('screen_exam_token_invalid')
        slot = int(number)
        if (kind == 'play' and slot >= len(hand)) or (kind == 'drink' and slot not in dict(drinks)):
            raise ValueError('screen_exam_target_missing')
    return remaining, hp, genki, hand, drinks


def restore(data):
    """Load a detached checkpoint. An in-flight send is never a successful receipt."""
    if data is None:
        return None
    try:
        return _validated(data)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError('screen_exam_receipt_invalid') from error


def _validated(data):
    token = data['token']
    if token is None:
        # A title-bound choice can be the first event. It owns only its
        # sub-jobs, never a synthetic hand signature or primary receipt.
        if (not data.get('moves') or any(data.get(k) for k in ('sending', 'receipts', 'confirmed', 'phases', 'taps'))):
            raise ValueError('screen_exam_move_mismatch')
        receipts, sending, kind = [], None, None
    else:
        signature = _signature(data['signature'], token)
        kind = _KINDS[token.partition(':')[0]]
        receipts, sending = deepcopy(data['receipts']), deepcopy(data['sending'])
        if not receipts and sending is None:
            raise ValueError('screen_exam_receipt_missing')
    phases, jobs, taps = set(), set(), []
    confirmed = None

    def check(tap, *, purpose=token, in_flight=False):
        if tap['purpose'] != purpose or not tap['frame']:
            raise ValueError('screen_exam_receipt_mismatch')
        point = _point(tap['point'])
        if in_flight:
            if tap['job'] is not None:
                raise ValueError('screen_exam_ambiguous_dispatch')
        else:
            key = tap['run'], checked_job(tap['job'])
            if key in jobs:
                raise ValueError('screen_exam_receipt_duplicate')
            jobs.add(key)
        return point

    for receipt in receipts:
        phase = receipt['phase']
        _require_phase(kind, phase, phases)
        taps.append(check(receipt))
        phases.add(phase)
        if phase in _CONFIRM:
            confirmed = receipt
    if sending is not None:
        _require_phase(kind, sending['phase'], phases)
        check(sending, in_flight=True)
    moves = deepcopy(data.get('moves'))
    if moves is not None:
        owner = moves['token']
        source = moves.get('source')
        if owner is None:
            if (source is not None or moves['remaining'] != [] or not moves['panel']
                    or moves['panel']['move']['source'] is not None):
                raise ValueError('screen_exam_move_mismatch')
        elif owner != token:
            raise ValueError('screen_exam_move_mismatch')
        elif source is not None and kind == ActionKind.USE_DRINK:
            slot = source['slot']
            if (type(slot) is not int or token != f'drink:{slot}'
                    or not source['drink_id'] or source['drink_id'] != dict(signature[4]).get(slot)):
                raise ValueError('screen_exam_bottle_mismatch')
        for receipt in moves['receipts']:
            check(receipt, purpose=owner)
        if moves['sending'] is not None:
            if sending is not None:
                raise ValueError('screen_exam_ambiguous_dispatch')
            check(moves['sending'], purpose=owner, in_flight=True)
    if token is None:
        if not moves['receipts'] and moves['sending'] is None:
            raise ValueError('screen_exam_receipt_missing')
        return dict(token=None, moves=moves)
    point = data.get('card_point')
    if point is not None:
        point = _point(point)
        if any(r['phase'] == 'card-open' and tuple(r['point']) != point for r in receipts):
            raise ValueError('screen_exam_card_target_mismatch')
    layout = data.get('layout')
    if layout is not None:
        hud, positions = layout
        layout = tuple(hud), None if positions is None else tuple(_point(pos) for pos in positions)
    # Display coordinates and phase lists are projections. The actual job
    # rows determine both. A reference to a different confirmation is not.
    if (claimed := data.get('confirmed')) is not None:
        if (confirmed is None or checked_job(claimed['job']) != confirmed['job']
                or (claimed['run'], claimed['phase']) != (confirmed['run'], confirmed['phase'])):
            raise ValueError('screen_exam_receipt_mismatch')
    dial = data.get('turn_dial')
    if type(dial) is not int or not 0 <= dial <= signature[0]:
        dial = None
    draws = data.get('draws')
    return dict(token=token, signature=signature, turn_dial=dial, card_point=point, layout=layout, taps=taps, phases=sorted(phases),
                draws=draws if type(draws) is int and draws >= 0 else None, exchange=data.get('exchange') is True,
                receipts=receipts, sending=sending, confirmed=confirmed, moves=moves,
                unavailable=data.get('unavailable', False), reason=data.get('reason'))


def snapshot(attempt, moves=None):
    """A restored attempt needs only its signature and target, never its old pixels."""
    if attempt is None or not attempt.receipts and attempt.sending is None and not attempt.phases and not attempt.taps:
        if moves and (moves.get('receipts') or moves.get('sending')):
            if attempt is None and moves['token'] is None:
                return restore(dict(token=None, moves=moves))
            raise ValueError('screen_exam_primary_receipt_missing')
        return None
    return restore(dict(token=attempt.token, signature=attempt.frame.signature, card_point=attempt.card_point,
                        draws=attempt.draws, exchange=attempt.exchange,
                        layout=attempt.layout, turn_dial=getattr(attempt.frame, 'turn_dial', None),
                        receipts=attempt.receipts, sending=attempt.sending, unavailable=attempt.unavailable,
                        reason=attempt.reason, moves=moves))
