"""Audit the IDs that the cultivation readers can actually bind, without a device.

Run python -m tools.audit_cultivation_p_items from a checkout with the pinned
runtime. Set --assets to the candidate's assets (or installed package) root.
The comparison always uses the pinned master of the executing code.
"""

import csv
import json
import argparse
from pathlib import Path
from collections import defaultdict

from agent.live_decision import item_catalog, item_supplements
from agent.live_decision.item_assets import file_version, load_hud_references
from agent.live_decision.idol_road_formation import _PLANS
from agent.live_decision.high_score.contracts import PlanType


def audit(assets):
    data = assets / 'data'
    items = data / 'p_items.csv'
    icons = data / 'hif_item_icons'
    with items.open(encoding='utf-8-sig', newline='') as stream:
        metadata = list(csv.DictReader(stream))
    item_catalog.check_cultivation_gallery(icons, metadata)
    stage = {row['id']: row for row in metadata if row['mode'] == 'stage'}
    classes = item_catalog._classification(data)
    file = data / 'p_item_detail_text.json'
    text = item_catalog._indexed(file, file_version(file), 'rows', 'id')
    if not classes or not text:
        raise ValueError('Missing cultivation classification or text')
    views, mapping = load_hud_references(icons, stage.keys())
    art = {key: asset for asset, keys in mapping.items() for key in keys}
    forms = {}
    for plan in PlanType:
        _, aliases = item_catalog.cultivation_item_forms(plan, items, icons, _PLANS)
        forms[plan.value.lower()] = aliases
    version = item_catalog._master_version()
    master = item_catalog._item_rows(version)
    extras, views_for_size = item_supplements._supplements(icons, item_supplements._version(icons))
    groups = defaultdict(list)
    for key in sorted(classes.keys() | text.keys() | stage.keys(), key=int):
        entry = classes.get(key, {})
        source = entry.get('source', {})
        native = source.get('official') or {}
        wire, asset = native.get('id'), native.get('assetId')
        plan = entry.get('plan')
        if key not in stage and key not in text and source.get('catalog_mode') != 'stage':
            continue
        if key in stage and key in text:
            if not item_catalog.detail_binding(stage[key], text[key], entry, art.get(key)):
                groups['local_text_conflicts'].append(int(key))
        if key in text and (not entry or text[key].get('source_id') != wire):
            groups['text_identity_conflicts'].append(int(key))
        if key in stage and key not in text:
            groups['local_without_body'].append(int(key))
        targets = list(forms.values()) if plan == 'free' else [forms.get(plan, {})]
        if key not in text and key not in stage:
            group = 'outside_active_inputs'
        elif wire not in master:
            group = 'missing_master'
        elif key in stage:
            if all(ids.get(key) == wire for ids in targets) and art.get(key) == asset:
                group = 'local'
            else:
                group = 'unresolved'
        elif all(ids.get(wire) == wire for ids in targets) and art.get(wire) == asset:
            group = 'master_only'
        elif wire in extras and extras[wire][0] == asset:
            group = 'owned_counter_only'
        elif views_for_size and all(asset in views_for_size(n).by_asset for n in views):
            rule = item_supplements.counter_rule(entry, text[key], master[wire])
            group = rule if rule in ('no_fixed_counter', 'multiple_schedules') else 'unresolved'
        else:
            group = 'unresolved'
        groups[group].append(int(key))
    return dict(master=version[1], templates={str(n): len(bank) for n, bank in views.items()},
                per_plan={plan: len(ids) for plan, ids in forms.items()},
                owned_counters={wire: [asset, limit] for wire, (asset, limit) in sorted(extras.items())},
                counts={k: len(ids) for k, ids in groups.items()},
                review={k: ids for k, ids in groups.items() if k != 'local'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=Path('assets'))
    args = parser.parse_args()
    report = audit(args.assets.resolve())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if any(report['counts'].get(key) for key in ('unresolved', 'text_identity_conflicts')):
        raise SystemExit(1)
