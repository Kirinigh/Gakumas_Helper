"""Join cultivation item pictures, local rule keys and exact description text."""

import csv
import json
import sqlite3
from pathlib import Path
from zipfile import BadZipFile
from functools import lru_cache

if __package__.startswith('agent.'):
    from agent.p_item_recognition.identity import item_crosswalk, stage_item_forms, stage_item_aliases, stage_item_compatible
else:
    from p_item_recognition.identity import item_crosswalk, stage_item_forms, stage_item_aliases, stage_item_compatible

from .item_assets import file_version
from .status_panel import _normalize_status_text
from .live_core.master import read_master_tables


def _master_version():
    from agent.production import paths

    runtime = paths.root()
    master = runtime / 'vendor/gakumas-player/data/master'
    revision = paths.MASTER_REVISION
    data = master / revision
    return runtime, revision, file_version(master / 'current.json'), file_version(data / 'catalog.tables'), file_version(data / 'catalog.sqlite')


@lru_cache(maxsize=1)
def _item_rows(version):
    # Each full master row contains the complete description tree. Cache only
    # the identity projection, not that tree or any session's inventory.
    fields = ('id', 'name', 'assetId', 'isUpgraded', 'planType', 'isExamEffect')
    rows = read_master_tables('ProduceItem')['ProduceItem']
    if not all(isinstance(row, dict) and all(key in row for key in fields)
               and isinstance(row['id'], str) and row['id'] for row in rows):
        raise ValueError('Incomplete cultivation item master')
    projected = {row['id']: {key: row[key] for key in fields} for row in rows}
    if len(projected) != len(rows) or version != _master_version():
        raise ValueError('Ambiguous or changed cultivation item master')
    return projected


@lru_cache(maxsize=4)
def _indexed(path, version, field, key):
    if version is None:
        return {}
    doc = json.loads(path.read_bytes())
    if not isinstance(doc, dict) or doc.get('schema_version') != 1 or not isinstance(doc.get(field), list):
        raise ValueError(f'Invalid cultivation item source: {path.name}')
    rows = {}
    for row in doc[field]:
        if not isinstance(row, dict) or type(row.get(key)) is not int or row[key] < 1 or str(row[key]) in rows:
            raise ValueError(f'Ambiguous cultivation item source: {path.name}')
        rows[str(row[key])] = row
    return rows


def _classification(directory):
    file = directory / 'p_item_classification.json'
    return _indexed(file, file_version(file), 'items', 'business_id')


@lru_cache(maxsize=2)
def _mapping(icons, version):
    return {str(entry['business_id']): entry for entry in item_crosswalk(icons)}


def _artwork(icons, version):
    return {key: entry['asset_name'] for key, entry in _mapping(icons, version).items()}


def _official(classification):
    source = classification.get('source')
    record = source.get('official') if isinstance(source, dict) else None
    return record if isinstance(record, dict) else {}


def _same_form(local, classification, native):
    official = _official(classification)
    if not native or not official:
        return False
    from .high_score.gkms_master_forms import PLAN_CODES

    source = classification['source']
    code = PLAN_CODES.get(str(local.get('plan')).upper())
    compatible = official.get('planType') == 'ProducePlanType_Common' or (
        code is not None and official.get('planType') == f'ProducePlanType_Plan{code - 1}')
    return (str(classification.get('business_id')) == local.get('id')
            and local.get('mode') == source.get('catalog_mode') == 'stage'
            and compatible and (code is not None or local.get('plan') == 'free')
            and local.get('plan') == source.get('catalog_plan') == classification.get('plan')
            and local.get('sourceType') and local['sourceType'] == source.get('catalog_source_type')
            and local.get('upgraded') in ('TRUE', 'FALSE')
            and (local['upgraded'] == 'TRUE') is classification.get('upgraded') is native.get('isUpgraded')
            and official.get('isUpgraded') is native.get('isUpgraded')
            and official.get('isExamEffect') is native.get('isExamEffect') is True
            and all(official.get(key) and official[key] == native.get(key) for key in ('id', 'assetId', 'planType', 'name')))


@lru_cache(maxsize=2)
def _checked_mapping(icons, version, classification, manifest):
    mapping = _mapping(icons, version)
    expected_count = None
    if manifest is not None:
        doc = json.loads((icons / 'manifest.json').read_bytes())
        if not isinstance(doc, dict):
            raise ValueError('Invalid cultivation item manifest')
        expected_count = doc.get('stage_id_count')
        coverage = doc.get('tower_coverage', {})
        keys = coverage.get('stage_native_to_gallery_id', {}) if isinstance(coverage, dict) else None
        if (not isinstance(keys, dict) or coverage.get('visible_stage_items', len(keys)) != len(keys)
                or any(type(k) not in (str, int) for k in keys.values())
                or len(set(map(str, keys.values()))) != len(keys)):
            raise ValueError('Invalid item gallery coverage')
        if not set(map(str, keys.values())) <= mapping.keys():
            raise ValueError('Incomplete cultivation item mapping')
    if classification is not None:
        catalogue = _classification(icons.parent)
        for key, entry in catalogue.items():
            native = _official(entry)
            if not native or entry['source'].get('catalog_mode') != 'stage':
                continue
            wire = native.get('id')
            if not isinstance(wire, str):
                raise ValueError('Invalid cultivation item wire')
            if key in mapping and mapping[key]['asset_name'] != native.get('assetId'):
                raise ValueError(f'Conflicting cultivation item mapping for {key}')
            alias = mapping.get(wire)
            if alias is not None and (alias['asset_name'] != native.get('assetId')
                                      or alias.get('plan') != entry.get('plan')
                                      or alias.get('upgraded') is not native.get('isUpgraded')
                                      or alias.get('name', native.get('name')) != native.get('name')):
                raise ValueError(f'Conflicting cultivation item alias for {wire}')
    return mapping.keys(), expected_count


def check_cultivation_gallery(icons, metadata=None):
    """A partial update must not turn a shared picture into a unique grade."""
    classification = file_version(icons.parent / 'p_item_classification.json')
    manifest = file_version(icons / 'manifest.json')
    if manifest is None and classification is None:
        return
    mapped, count = _checked_mapping(icons, file_version(icons / 'crosswalk.json'), classification, manifest)
    if metadata is None:
        return
    stage = {}
    for row in metadata:
        if row['mode'] == 'stage':
            if row['id'] in stage:
                raise ValueError('Duplicate cultivation item id')
            stage[row['id']] = row
    if count is not None and count != len(stage):
        raise ValueError('Cultivation item index does not match the stage catalog')
    if not stage.keys() <= mapped:
        raise ValueError('Incomplete cultivation item mapping')
    if classification is not None:
        catalogue = _classification(icons.parent)
        for key, row in stage.items():
            entry = catalogue.get(key, {})
            if not _same_form(row, entry, _official(entry)):
                raise ValueError(f'Conflicting cultivation item mapping for {key}')


def _forms_version(items_path, icons):
    return (_master_version(), file_version(items_path), file_version(icons / 'crosswalk.json'),
            file_version(items_path.with_name('p_item_classification.json')), file_version(icons / 'manifest.json'))


@lru_cache(maxsize=6)
def _plan_forms(plan, items_path, icons, plan_types, version):
    types = dict(plan_types)
    rows = _item_rows(version[0])
    official = {key: row for key, row in rows.items() if stage_item_compatible(row, plan, types)}
    with items_path.open(encoding='utf-8-sig', newline='') as stream:
        local = [row for row in csv.DictReader(stream) if row['mode'] == 'stage']
    check_cultivation_gallery(icons, local)
    _, aliases = stage_item_aliases(icons, stage_item_forms(local), plan, official.values(), types)
    if version[3] is not None:
        catalogue = _classification(items_path.parent)
        for row in local:
            key = row['id']
            if key in aliases and not _same_form(row, catalogue.get(key, {}), official.get(aliases[key])):
                # A new master can select a unique, but different, official
                # form. Preserve the unresolved slot as a competitor.
                aliases[key] = None
    if version != _forms_version(items_path, icons):
        raise ValueError('Cultivation item inputs changed during binding')
    return official, aliases


def cultivation_item_forms(plan, items_path, icons, plan_types):
    """No per-exam keys, remaining uses or ownership survive an exam."""
    official, aliases = _plan_forms(plan, items_path, icons, tuple(plan_types.items()), _forms_version(items_path, icons))
    return {key: row.copy() for key, row in official.items()}, aliases.copy()


def detail_binding(local, reference, classification, artwork):
    """Use literal body text only when both data sources identify this same local rule."""
    active = reference.get('active')
    native = _official(classification)
    paragraphs = reference.get('paragraphs')
    if (not isinstance(active, dict) or not native
            or not isinstance(paragraphs, list) or not paragraphs
            or not all(isinstance(value, str) and value.strip() for value in paragraphs)
            or not _same_form(local, classification, native)
            or classification.get('reference_available') is not True
            or type(reference.get('id')) is not int or reference['id'] != classification.get('business_id')
            or native.get('assetId') != artwork or reference.get('source_id') != native.get('id')
            or type(active.get('id')) is not int or str(active['id']) != local['id']
            or active.get('upgraded') is not native['isUpgraded']
            or local.get('welfare') not in ('TRUE', 'FALSE') or (local['welfare'] == 'TRUE') is not active.get('welfare')
            or any(str(active.get(key)) != local.get(key) for key in ('mode', 'plan', 'sourceType', 'pIdolId', 'rarity'))
            or not isinstance(active.get('effects'), str) or not active['effects'].strip()
            or ''.join(active['effects'].split()) != ''.join(local.get('effects', '').split())):
        return None
    title = native.get('name')
    if not isinstance(title, str) or not all(value == title for value in (
            reference.get('name'), active.get('name'), classification.get('name'))):
        return None
    # Local display labels can differ only for a reviewed alias or the
    # historical duplicated label of the two grades. The observed grade
    # still comes from the literal title and all effect lines together.
    if (title != local.get('name') and classification['source'].get('official_mapping') != 'accepted_visual_alias'
            and not (native['isUpgraded'] and title == local.get('name', '') + '+')):
        return None
    return _normalize_status_text(title), _normalize_status_text(''.join(paragraphs))


@lru_cache(maxsize=1)
def _idol_tables(version):
    tables = read_master_tables('Character', 'IdolCard')
    if version != _master_version():
        raise ValueError('Cultivation master changed during idol lookup')
    return tables


def matches_idol_pair(run, directory, forms, asset, remaining):
    """Check both grades against the observed idol version without selecting a grade."""
    from .hif_profiles import supported_hif_identity
    from .item_supplements import counter_rule
    from .idol_road_formation import find_idol_card

    if (len(forms) != 2 or {form.get('upgraded') for form in forms} != {'TRUE', 'FALSE'}
            or type(remaining) is not int or remaining < 0):
        return False
    try:
        profile = supported_hif_identity(run.idol, run.plan)
        tables = _idol_tables(_master_version())
        card = find_idol_card(profile.idol, profile.song, characters=tables['Character'], idol_cards=tables['IdolCard'])
        if not card or card['beforeLevelLimitProduceItemId'] or card['afterLevelLimitProduceItemId']:
            return False
        catalogue = _classification(directory)
        text = directory / 'p_item_detail_text.json'
        bodies = _indexed(text, file_version(text), 'rows', 'id')
        ids = {form['id'] for form in forms}
        for form in forms:
            key = form['id']
            entry = catalogue[key]
            native = _official(entry)
            wire = card['afterProduceItemId' if entry['upgraded'] else 'beforeProduceItemId']
            body = bodies.get(key, {})
            if ({key, str(entry.get('paired_business_id'))} != ids or form['sourceType'] != 'pIdol'
                    or not wire or native.get('id') != wire or native.get('originIdolCardId') != card['id']
                    or native.get('planType') != card['planType'] or form['plan'] != run.plan
                    or not detail_binding(form, body, entry, asset)):
                return False
            limit = counter_rule(entry, body, native)
            if type(limit) is not int or remaining > limit:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, BadZipFile):
        return False


def resolve_detail_alias(row, candidates, compiled_catalog, plan, matched):
    """No guessing from a suffix, partial effect text or the remaining count."""
    source = getattr(compiled_catalog, 'source_path', None)
    if not source or not row.observed_body or not .95 <= row.confidence <= 1:
        return matched
    if getattr(getattr(compiled_catalog, 'plan_type', None), 'value', None) != plan.upper():
        raise ValueError('Conflicting item description plan')
    path = Path(source)
    directory = path.parent
    detail = directory / 'p_item_detail_text.json'
    version = file_version(detail)
    texts = _indexed(detail, version, 'rows', 'id')
    if not texts:
        return matched
    if len(matched) == 1:
        # A complete body from a different row contradicts even a unique
        # title. An incomplete or unreadable body adds no new evidence.
        owners = _body_owners(detail, version).get(row.observed_body, ())
        if owners and matched[0]['id'] not in owners and matched[0]['id'] in texts:
            raise ValueError('Conflicting item description title and body')
        return matched
    catalogue = _classification(directory)
    icons = directory / 'hif_item_icons'
    if not (icons / 'crosswalk.json').is_file():
        return []
    art = _artwork(icons, file_version(icons / 'crosswalk.json'))
    matched = []
    for item in candidates:
        key = item['id']
        binding = detail_binding(item, texts.get(key, {}), catalogue.get(key, {}), art.get(key))
        if binding == (row.name, row.observed_body):
            definition = compiled_catalog.items.get(key)
            if definition is None or definition.name != item['name'] or definition.item_id != key:
                raise ValueError('Conflicting compiled item description')
            matched.append(item)
    return matched


@lru_cache(maxsize=2)
def _body_owners(path, version):
    owners = {}
    for key, row in _indexed(path, version, 'rows', 'id').items():
        parts = row.get('paragraphs')
        if isinstance(parts, list) and parts and all(isinstance(part, str) and part.strip() for part in parts):
            owners.setdefault(_normalize_status_text(''.join(parts)), set()).add(key)
    return owners
