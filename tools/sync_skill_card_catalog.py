"""Project bound gallery additions from the same gakumas-data used by the arena."""

import csv
import json
import argparse
from pathlib import Path


def _index(path):
    records = json.loads(path.read_bytes())
    result = {row['id']: row for row in records}
    if len(result) != len(records):
        raise ValueError(f'Duplicate IDs in {path}')
    return result


def sync(data, catalog, output):
    """Keep audited rules intact. New identities do not enroll a card in the legacy simulator."""
    with (data / 'skill_cards.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = [key for key in reader.fieldnames if key != 'metadataOnly']
        rows = list(reader)
    # Rebuild the projected part. A placeholder must not retain an old binding.
    legacy = [row for row in rows if row.get('metadataOnly') != 'TRUE']
    by_id = {int(row['id']): row for row in legacy}
    if len(legacy) != len(by_id):
        raise ValueError('Duplicate local skill-card IDs')
    for row in legacy:
        row['metadataOnly'] = 'FALSE'

    cards = _index(catalog / 'skill_cards.json')
    options = _index(catalog / 'customizations.json')
    local = _index(data / 'customizations.json')
    gallery = json.loads((data / 'skill_card_classification.json').read_bytes())['cards']
    for face in gallery:
        cid = face['business_id']
        if not face['internal_id'] or not face['asset_id']:
            continue
        if cid in by_id:
            continue
        card = cards[cid]
        if any(card[key] != face[key] for key in ('name', 'plan', 'upgraded', 'rarity')):
            raise ValueError(f'Unmatched gallery identity for {cid}')
        for key in filter(None, card['availableCustomizations'].split(',')):
            if local[int(key)] != options[int(key)]:
                raise ValueError(f'Different definitions for customization {key} on card {cid}')
        row = {key: str(card[key]).upper() if isinstance(card[key], bool) else str(card[key]) for key in columns}
        by_id[cid] = dict(row, metadataOnly='TRUE')

    with output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[*columns, 'metadataOnly'])
        writer.writeheader()
        writer.writerows(by_id[cid] for cid in sorted(by_id))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('catalog', type=Path, help='Pinned gakumas-data/json directory')
    parser.add_argument('output', type=Path, help='CSV to review before promoting')
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] / 'assets/data')
    args = parser.parse_args()
    sync(args.data, args.catalog, args.output)
