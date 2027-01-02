"""The current physical deck and the acquisition grade of each surviving copy."""

from collections import Counter, defaultdict

from .memory_targets import permanent_grade


def _form(row):
    return row.get('card_id'), row.get('upgrade')


def _valid(key):
    cid, grade = key
    return bool(cid) and permanent_grade(grade)


def _copy(cid, grade, source, seq):
    return dict(card_id=cid, upgrade=grade, source=source, seq=seq)


class Cards:
    """Consume only events already committed once by the normal cultivation session."""

    def __init__(self, record):
        self.data = record
        self.rows = record.setdefault('cards', [])

    def matches(self, deck):
        return (bool(deck) and self.data.get('reviewed') is True and not self.data.get('uncertain_deck')
                and all(_valid(_form(r)) for r in deck)
                and Counter(map(_form, deck)) == Counter(map(_form, self.rows)))

    def review(self, deck, seq):
        if not deck or any(not _valid(_form(r)) for r in deck):
            self.invalidate()
            return
        buckets = defaultdict(list)
        for row in self.rows:
            buckets[_form(row)].append(row)
        counts = Counter(map(_form, deck))
        # Never infer that a '+' came from acquisition just because the list currently shows it.
        for key, group in buckets.items():
            if counts[key] < len(group) and len({r['source'] for r in group}) > 1:
                for row in group:
                    row['source'] = 'unknown'
        result = []
        for key in map(_form, deck):
            cid, grade = key
            row = buckets[key].pop(0) if buckets[key] else _copy(cid, grade, 'unknown' if grade else 'ordinary', seq)
            result.append(row)
        self.rows[:] = result
        self.data.update(reviewed=True, uncertain_deck=False, review_seq=seq)

    def invalidate(self):
        self.data['uncertain_deck'] = True
        for row in self.rows:
            if row['upgrade']:
                row['source'] = 'unknown'

    def _remove(self, cid, level, index):
        choices = [i for i, row in enumerate(self.rows) if _form(row) == (cid, level)]
        if not choices:
            self.invalidate()
            return None
        if type(index) is int and index in choices:
            return self.rows.pop(index)
        if len({self.rows[i]['source'] for i in choices}) > 1:
            for i in choices:
                self.rows[i]['source'] = 'unknown'
        return self.rows.pop(choices[0])

    def apply(self, event):
        kind, args, seq = event.kind, event.args, event.seq
        if event.origin == 'inferred' or event.confirmed is False:
            return
        if kind == 'DECK_REVIEW':
            deck = args.get('deck')
            if (event.confirmed is True and not args.get('guessed') and isinstance(deck, list)
                    and type(args.get('deck_size')) is int and len(deck) == args['deck_size']):
                self.review(deck, seq)
            else:
                self.invalidate()
            return
        if kind in ('UNMODELED_CHANGE', 'CARD_AUTO_PROCESS') and 'deck' in str(args.get('field', 'deck')):
            self.invalidate()
            return
        cid, grade = _form(args)
        if kind == 'SHOP_BUY' and not cid:
            return
        if kind == 'CARD_CHANGE':
            old, level = args.get('remove_card_id'), args.get('remove_upgrade')
            if not _valid((old, level)) or grade is not None and grade != level or not cid or cid == old:
                self.invalidate()
                return
            if self._remove(old, level, args.get('deck_index')) is None:
                return
            # Exchange creates a NEW card. The removed copy's original grade must not follow it.
            self.rows.append(_copy(cid, level, 'changed' if level else 'ordinary', seq))
        elif kind in ('CARD_ACQUIRE', 'SHOP_BUY'):
            if not _valid((cid, grade)):
                self.invalidate()
                return
            source = 'enhanced' if grade else 'ordinary'
            if event.origin == 'observed' and (event.confirmed is not True or (event.confidence or 0) < .9):
                source = 'unknown'
            self.rows.append(_copy(cid, grade, source, seq))
        elif kind in ('CARD_UPGRADE', 'CARD_DELETE'):
            if not _valid((cid, grade)):
                self.invalidate()
                return
            if kind == 'CARD_UPGRADE' and event.origin == 'observed' and not args.get('source'):
                grade = max(0, grade - 1)
            if kind == 'CARD_UPGRADE' and grade != 0:
                self.invalidate()
                return
            row = self._remove(cid, grade, args.get('deck_index'))
            if row is not None and kind == 'CARD_UPGRADE':
                row['upgrade'] = 1
                self.rows.append(row)
