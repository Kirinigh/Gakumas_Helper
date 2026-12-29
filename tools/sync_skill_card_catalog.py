"""Refresh the shared training/Tower card pair from the staged arena catalogs."""

import re
import csv
import sys
import json
import hashlib
import argparse
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.idol_road_search.setup import branch_order, customization_labels


def _index(rows, field='id'):
    result = {row[field]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate {field} in skill-card catalog')
    return result


def _load(path):
    return json.loads(path.read_bytes())


def arena_rules(node):
    """Read the two members from the same verified GKArenaTool input as the release assembler."""
    manifest = _load(node / 'manifest.json')

    def member(name):
        raw = (node / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest['files'][name]:
            raise ValueError(f'Wrong staged arena input {name}')
        return json.loads(raw)

    payload = member('native-rules.json')
    if manifest['master'] != payload['master']:
        raise ValueError('Different arena card master revisions')
    return payload, _index(member('catalog/skill_cards.json'))


def _codes(row):
    value = row['availableCustomizations']
    codes = [int(n) for n in value.split(',')] if value else []
    if len(set(codes)) != len(codes):
        raise ValueError(f"Duplicate customization on card {row['id']}")
    return codes


def _levels(rows):
    prices = {}
    for row in rows:
        key = row['id']
        group = prices.setdefault(key, {})
        if row['customizeCount'] in group:
            raise ValueError(f'Duplicate customization level for {key}')
        group[row['customizeCount']] = row['producePoint']
    for key, values in prices.items():
        if set(values) != set(range(1, len(values) + 1)):
            raise ValueError(f'Incomplete customization levels for {key}')
    return prices


def _cost(row):
    if row['forceStamina']:
        return f"stamina-={row['forceStamina']}"
    if row['costValue']:
        resource = {
            'ExamLessonBuff': 'concentration', 'ExamParameterBuff': 'goodConditionTurns',
            'ExamCardPlayAggressive': 'motivation', 'ExamFullPowerPoint': 'fullPowerCharge',
            'ExamReview': 'goodImpressionTurns', 'ExamParameterBuffMultiplePerTurn': 'perfectConditionTurns',
        }[row['costType'].removeprefix('ExamCostType_')]
        return f"{resource}-={row['costValue']}"
    return f"cost-={row['stamina']}"


def _paired_cards(cards, gallery, options, rules, native, previous):
    """RIS owns local IDs and rule syntax. Bind native values by the full card and grade."""
    ids = rules['ids']
    by_form = {(r['internal_id'], int(r['upgraded'])): i for i, r in gallery.items()}
    if len(by_form) != len(gallery):
        raise ValueError('Duplicate gallery card and grade')
    master = {(row['id'], row['upgradeCount']): row for row in rules['tables']['ProduceCard']}
    if len(master) != len(rules['tables']['ProduceCard']):
        raise ValueError('Duplicate native card and grade')
    prices = _levels(rules['tables']['ProduceCardCustomize'])
    labels = customization_labels(rules['tables']['ProduceCardGrowEffect'], rules['tables']['ProduceCardCustomize'])

    def business(match):
        return str(by_form[match[1], int(match[2])])

    for (wire, grade), cid in by_form.items():
        face, card = gallery[cid], cards[cid]
        # Native IDs are not business IDs, even for some ordinary 0/+ pairs.
        try:
            entry = native[ids['cards'][wire][str(grade)]]
            official = master[wire, grade]
        except KeyError as exc:
            raise ValueError(f'Missing native form for {cid} ({wire}, {grade})') from exc
        meta = face.get('source', {})
        if (type(face['upgraded']) is not bool or card['upgraded'] is not face['upgraded']
                or entry['upgraded'] is not face['upgraded']
                or any(entry[k] != card[k] for k in ('name', 'plan', 'type'))
                or card['name'] != official['name'] or card['plan'] != face['plan']
                or face['asset_id'] != official['assetId'] or entry['cost'] != _cost(official)
                or entry['forceInitialHand'] is not official['isInitial'] or card['forceInitialHand'] is not official['isInitial']
                or any(meta.get(k, expected) != expected for k, expected in (
                    ('catalog_rarity', card['rarity']), ('card_type', card['type']),
                    ('catalog_source_type', card['sourceType']), ('catalog_p_idol_id', card['pIdolId'] or None)))):
            raise ValueError(f'Unmatched card identity {cid} ({wire}, {grade})')

        # A shared label can represent a different effect or timing. Use the
        # native card's precise branch ID and every price in the master.
        branches = official['produceCardCustomizeIds']
        codes = [ids['customizations'][key] for key in branches]
        listed = _codes(card)
        if (codes != _codes(entry) or len(codes) != len(listed)
                or sorted(options[n]['name'] for n in listed) != sorted(options[n]['name'] for n in codes)):
            raise ValueError(f'Incomplete customization branches on {cid}')
        for key, code in zip(branches, codes, strict=True):
            option = options[code]
            cost = option['price']
            values = [cost] * option['max'] if type(cost) is int else list(map(int, cost.split(',')))
            if len(values) != option['max'] or prices.get(key) != dict(enumerate(values, 1)):
                raise ValueError(f'Wrong customization levels or prices on {cid}, option {code}')

        # Preserve historical order only when the actual runtime can still
        # translate that permutation back to these exact official branches.
        old = previous.get(str(cid))
        if old and sorted(prior := _codes(old)) == sorted(codes) and prior != codes:
            resolved = branch_order([options[n]['name'] for n in prior], branches, names=labels)
            if [ids['customizations'][key] for key in resolved] == prior:
                codes = prior
        row = dict(card, availableCustomizations=','.join(map(str, codes)), cost=entry['cost'], limit=entry['limit'])
        # An empty RIS stub can have a real effect in the native catalog.
        # Keep references in the same ID domain as every other local card.
        if not any(card[k] for k in ('actions', 'conditions', 'effects')):
            for field in ('actions', 'conditions', 'effects'):
                row[field] = re.sub(r'@(p_card-[\w-]+):(\d+)', business, entry[field])
        yield cid, row


def sync(data, catalog, output, *, node=None, options_output=None):
    """Only a paired run can replace legacy rules. Single-CSV callers retain their authored rules."""
    with (data / 'skill_cards.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = [key for key in reader.fieldnames if key != 'metadataOnly']
        previous = _index(list(reader))
    cards = _index(_load(catalog / 'skill_cards.json'))
    options = _index(_load(catalog / 'customizations.json'))
    faces = _index(_load(data / 'skill_card_classification.json')['cards'], 'business_id')
    if any(bool(face['internal_id']) != bool(face['asset_id']) for face in faces.values()):
        raise ValueError('Partial skill-card gallery binding')
    gallery = {i: face for i, face in faces.items() if face['internal_id']}
    if node is None and len(catalog.resolve().parents) > 3:
        sibling = catalog.resolve().parents[3] / 'arena-gka/data/runtime/node'
        if sibling.is_dir():
            node = sibling
    if node is not None:
        if cards.keys() != faces.keys():
            raise ValueError('Different arena and gallery card inventories')
        rules, native = arena_rules(node)
        projected = dict(_paired_cards(cards, gallery, options, rules, native, previous))
    else:
        if options_output is not None:
            raise ValueError('Paired output requires the verified arena node directory')
        projected = {cid: cards[cid] for cid in gallery}
    local = _index(_load(data / 'customizations.json'))
    rows = []
    for cid in sorted(projected):
        card, face = projected[cid], gallery[cid]
        old = previous.get(str(cid))
        legacy = old is not None and old.get('metadataOnly') != 'TRUE'
        if node is None:
            codes = _codes(card)
            if any(card[key] != face[key] for key in ('name', 'plan', 'upgraded', 'rarity')):
                raise ValueError(f'Unmatched gallery identity for {cid}')
            for code in codes:
                if code not in local or local[code] != options.get(code):
                    raise ValueError(f'Different definitions for customization {code} on card {cid}')
            if legacy:
                same = sorted(_codes(old)) == sorted(codes)
                if old['upgraded'] != str(card['upgraded']).upper() or not same and old['name'] != card['name']:
                    raise ValueError(f'Unmatched local identity for {cid}')
                card = old if same else dict(old, availableCustomizations=card['availableCustomizations'])
        row = {k: str(card[k]).upper() if isinstance(card[k], bool) else str(card[k]) for k in columns}
        rows.append(dict(row, metadataOnly='FALSE' if legacy else 'TRUE'))

    if node is not None:
        if options_output is None and local != options:
            raise ValueError('Use --options-output to update both catalogs')
        if options_output is not None:
            options_output.write_bytes((json.dumps(list(options.values()), ensure_ascii=False,
                                                   separators=(',', ':')) + '\n').encode())
    with output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[*columns, 'metadataOnly'])
        writer.writeheader()
        writer.writerows(rows)
    if node is not None:
        return rules, list(gallery.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog', type=Path, help='Pinned gakumas-data/json directory')
    parser.add_argument('output', type=Path, help='CSV to review before promoting')
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] / 'assets/data')
    parser.add_argument('--node', type=Path, help='GKArenaTool data/runtime/node, defaults to the sibling bundle')
    parser.add_argument('--options-output', type=Path, help='Paired customizations.json to review')
    args = parser.parse_args()
    node = args.node or args.catalog.resolve().parents[3] / 'arena-gka/data/runtime/node'
    sync(args.data, args.catalog, args.output, node=node, options_output=args.options_output)
