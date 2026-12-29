"""P-item identity constraints independent of screen layout and matching."""

import re
import json
from collections import defaultdict

# The same teacher charm has three local plan IDs and one common master ID.
PLAN_ITEM_IDS = {"sense": 406, "logic": 407, "anomaly": 408}


def item_crosswalk(directory):
    entries = json.loads((directory / "crosswalk.json").read_bytes())
    if not isinstance(entries, list):
        raise ValueError("invalid Live item crosswalk")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("invalid Live item crosswalk entry")
        key, asset = str(entry.get("business_id")), entry.get("asset_name")
        if (not re.fullmatch(r"(?:[0-9]+|pitem_[0-9]{2}-[0-3]-[0-9]{3}-[0-9](?:-[0-9]{3})?)", key)
                or key in seen or not isinstance(asset, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", asset)):
            raise ValueError("ambiguous Live item crosswalk entry")
        seen.add(key)
    return entries


def stage_item_forms(rows):
    """Keep a missing or invalid upgrade field from becoming a normal item."""
    forms = []
    plan_keys = {str(key): plan for plan, key in PLAN_ITEM_IDS.items()}
    for row in rows:
        if row.get('upgraded') not in ('TRUE', 'FALSE'):
            raise ValueError('invalid stage item grade')
        if row['id'] in plan_keys and row['plan'] != plan_keys[row['id']]:
            raise ValueError('conflicting stage item plan')
        forms.append((row['id'], row['plan'], row['upgraded'] == 'TRUE'))
    return tuple(forms)


def local_counter_keys(aliases):
    """Use a numeric counter key only when it is unique for the official form."""
    numbers = defaultdict(list)
    for key, wire in aliases.items():
        if key.isdecimal() and wire:
            numbers[wire].append(key)
    return {wire: keys[0] for wire, keys in numbers.items() if len(keys) == 1}


def stage_item_compatible(row, plan, plan_types):
    return (not row['id'].startswith('pitem_tower_')
            and (row['planType'] == 'ProducePlanType_Common' or plan_types.get(row['planType']) == plan))


def stage_item_aliases(directory, forms, plan, official_items, plan_types):
    return bind_stage_items(item_crosswalk(directory), forms, plan, official_items, plan_types)


def bind_stage_items(entries, forms, plan, official_items, plan_types):
    """Join local IDs and master aliases by artwork, compatible plan and exact grade.

    Keep unresolved keys as negative evidence. A valid alias must never
    turn a conflicting or missing binding into a unique identity.
    """
    by_asset = defaultdict(set)
    for row in official_items:
        if stage_item_compatible(row, plan, plan_types):
            if type(row.get("isUpgraded")) is not bool:
                raise ValueError("invalid master item grade")
            by_asset[row["assetId"], row["isUpgraded"]].add(row["id"])

    metadata = {key: (kind, grade) for key, kind, grade in forms}
    if len(metadata) != len(forms):
        raise ValueError("ambiguous stage item metadata")
    groups = defaultdict(list)
    for row in entries:
        key = str(row["business_id"])
        if "plan" in row:
            form = (row["plan"], row.get("upgraded"))
            if type(form[1]) is not bool or metadata.setdefault(key, form) != form:
                raise ValueError("conflicting item crosswalk metadata")
        kind, grade = metadata.get(key, (None, None))
        if kind not in ("free", plan.value.lower()):
            continue
        groups[row["asset_name"], grade].append(key)

    aliases = {}
    for group, keys in groups.items():
        options = by_asset[group]
        wire = next(iter(options)) if len(options) == 1 else None
        if any(not key.isdecimal() and key != wire for key in keys):
            wire = None
        aliases.update(dict.fromkeys(keys, wire))
    return metadata, aliases
