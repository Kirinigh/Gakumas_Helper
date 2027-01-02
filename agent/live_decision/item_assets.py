"""Local P-item inputs shared by formation, cultivation and their catalogue checks."""

import os
import json
from functools import lru_cache
from threading import RLock

try:
    from agent.p_item_recognition.icons import icon_templates
    from agent.p_item_recognition.identity import item_crosswalk
except ModuleNotFoundError:
    from agent.p_item_recognition.icons import icon_templates
    from agent.p_item_recognition.identity import item_crosswalk


class ItemHudCatalogCoverageError(ValueError):
    """The icon index does not cover the requested item catalog."""


def file_version(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=2)
def _archive_path(root, manifest):
    if manifest is None:
        return None
    try:
        record = json.loads((root / 'manifest.json').read_bytes())
        return root / record['reference_gallery']['path']
    except (KeyError, TypeError, ValueError):
        # Leave format errors to the existing gallery reader.
        return None


def reference_source(directory):
    root = directory.parent.parent / 'resource/base/model/embedding/p_item_reference'
    manifest = file_version(root / 'manifest.json')
    archive = _archive_path(root, manifest)
    return root, manifest, file_version(archive) if archive else None


@lru_cache(maxsize=1)
def focused_item_art(source, requested, loader):
    """Retain only the requested, non-provisional crops, never the decoded full gallery."""
    import numpy as np

    from agent.p_item_recognition import focus_p_item_art

    root, _, _ = source
    gallery = loader(root)
    wanted = dict(requested)
    images, first = {}, {}
    for key, raw in zip(gallery.p_item_ids, gallery.rendered_bgr, strict=True):
        if key not in wanted or key in gallery.provisional_p_item_ids:
            continue
        art = np.asarray(focus_p_item_art(raw[:, :, ::-1]))[:, :, ::-1].copy()
        art.flags.writeable = False
        # Keep conflicting grades separate. Only pixel-identical views may
        # share storage, and both IDs must be present in the source.
        prior = first.setdefault(wanted[key], art)
        images[key] = prior if np.array_equal(prior, art) else art
    return images


def _gallery_version(directory):
    # Loose art may change in-place without changing the directory timestamp.
    loose = directory / 'official-art'
    art = []
    try:
        with os.scandir(loose) as files:
            for entry in files:
                if entry.name.lower().endswith('.webp'):
                    info = entry.stat()
                    art.append((entry.name, info.st_mtime_ns, info.st_size))
    except FileNotFoundError:
        if loose.is_dir():
            raise
    return (tuple(sorted(art)), file_version(directory / 'crosswalk.json'), file_version(directory / 'manifest.json'),
            file_version(directory / 'hud.library'), file_version(loose))


@lru_cache(maxsize=2)
def _hud_source(directory, version):
    crosswalk = {}
    mapped_ids = set()
    for entry in item_crosswalk(directory):
        item_id, asset = str(entry["business_id"]), entry["asset_name"]
        mapped_ids.add(item_id)
        crosswalk.setdefault(asset, []).append(item_id)

    # A missing unmapped competitor also changes the margin. Do not narrow
    # the gallery silently. Older standalone inputs have no render inventory.
    required = set(crosswalk)
    if version[2] is not None:
        manifest = json.loads((directory / 'manifest.json').read_bytes())
        if not isinstance(manifest, dict) or not isinstance(manifest.get('rendered_sha256', {}), dict):
            raise ValueError('Invalid Live item render inventory')
        required.update(name.removesuffix('.webp') for name in manifest.get('rendered_sha256', {}))

    loaded = {}
    lock = RLock()

    def views(sizes):
        with lock:
            missing = tuple(dict.fromkeys(size for size in sizes if size not in loaded))
            if missing:
                refs = icon_templates(directory, missing)
                if any(not required <= templates.by_asset.keys() for templates in refs.values()):
                    raise ValueError("Live item icon source is incomplete")
                if version != _gallery_version(directory):
                    raise ValueError("Live item gallery changed during load")
                loaded.update(refs)
            # Callers may retain or annotate their copy of the candidate IDs.
            return {size: loaded[size] for size in sizes}, {k: v.copy() for k, v in crosswalk.items()}

    return mapped_ids, views


def load_hud_references(directory, required_ids, sizes=(66, 52)):
    """Cache only the supplied gallery, never the caller's required-ID decision."""
    mapped_ids, views = _hud_source(directory, _gallery_version(directory))
    if not required_ids <= mapped_ids:
        raise ItemHudCatalogCoverageError("Live item crosswalk does not cover the current stage catalog")
    return views(sizes)


load_hud_references.cache_clear = _hud_source.cache_clear
