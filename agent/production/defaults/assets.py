"""Local-only GKH assets for recognition and production decisions.

Interface and selection rules from matto49/hiro-gakumas-hero df0d2ae9
(defaults/assets.py, AGPL-3.0-or-later). Artwork has its own terms.
"""

import json
import sqlite3
from pathlib import Path
from zipfile import ZipFile
from functools import cache
from threading import RLock, local

from agent.production import preferences
from agent.production.paths import MASTER_REVISION, resource, prepare_rules

# The compact index replaces the pinned pack's 2,290 physical files. A local
# directory must have at least that many entries to win the original tie-break.
_COMPACT_CARD_COUNT = 2290


def repo_pack_dir(repo_root: Path | None = None) -> Path | None:
    path = repo_root / 'assets/pack' if repo_root is not None else resource('assets/pack')
    return path if path.is_dir() else None


def _entries(directory: Path) -> int:
    """Count logical entries, including GKH's compact support and P-item banks."""
    if not directory.is_dir():
        return 0
    count = sum(1 for _ in directory.iterdir())
    features = directory / 'support_features.npz'
    if features.is_file():
        import numpy as np

        with np.load(features, allow_pickle=False) as data:
            count += len(data['keys']) - 1
    library = directory / 'pitem.library'
    if library.is_file():
        with ZipFile(library) as archive:
            count += len(json.loads(archive.read('order.json'))) - 1
    return count


def _populated(path: Path) -> Path | None:
    return path if path.is_dir() and any(path.iterdir()) else None


class PublicAssetSource:
    """Read one resource tree, with optional explicit directories for local artwork."""

    DIGIT_FONT = 'Campus-Alphanumeric-SemiBold.ttf'

    def __init__(self, kaa_game_data=None, user_assets=None, bundled_assets=None):
        self.kaa = Path(kaa_game_data) if kaa_game_data else resource('resources/game_data')
        self.user = Path(user_assets) if user_assets else resource('resources/user_assets')
        if bundled_assets is None:
            self.bundled = repo_pack_dir()
        else:
            path = Path(bundled_assets)
            self.bundled = path if path.is_dir() else None
        self._lock = RLock()
        self._db = None
        self._rules = local()

    @property
    def _roots(self):
        return (self.user, self.bundled) if self.bundled is not None else (self.user,)

    def _gallery(self, name: str, *extra: Path) -> Path | None:
        # Highest coverage wins. Preserve the earlier source on ties.
        paths = [root / name for root in self._roots]
        chosen = max([*paths, *extra], key=_entries)
        return _populated(chosen)

    def prebuilt_card_art_root(self) -> Path | None:
        pack = resource('assets/pack')
        if self.bundled != pack or not (pack / 'card-index-v1/features.npz').is_file():
            return None
        if _populated(pack / 'cards') or _entries(self.user / 'cards') >= _COMPACT_CARD_COUNT:
            return None
        return pack.parent.parent

    def card_art_dir(self) -> Path | None:
        if self.prebuilt_card_art_root() is not None:
            return None
        raw = (self.kaa / 'skill_cards',) if self.bundled is None else ()
        return self._gallery('cards', *raw) or self.game_data_extra('skill_cards')

    def game_data(self, category: str) -> Path | None:
        return _populated(self.kaa / category) or self.game_data_extra(category)

    def game_data_extra(self, category: str) -> Path | None:
        return _populated(self.kaa.parent / 'game_data_extra' / category)

    def icon_dir(self, kind: str) -> Path | None:
        raw = (self.kaa / 'drinks',) if kind == 'drink' else ()
        return self._gallery(f'icons/{kind}', *raw)

    def sprites_dir(self) -> Path | None:
        return self._gallery('sprites')

    def support_dir(self) -> Path | None:
        return self._gallery('support')

    def font_path(self) -> Path | None:
        for root in self._roots:
            directory = root / 'font'
            if (directory / self.DIGIT_FONT).is_file():
                return directory / self.DIGIT_FONT
            fonts = [p for p in directory.glob('*') if p.is_file() and p.suffix.lower() in {'.otf', '.ttf'}]
            if len(fonts) == 1:
                return fonts[0]
        return None

    def layout(self) -> dict | None:
        for root in self._roots:
            path = root / 'layout.json'
            if path.is_file():
                return json.loads(path.read_bytes())
        return None

    def schedule(self, scenario: str) -> list[dict] | None:
        key = {'qualify': 'produce-007', 'main': 'produce-008'}.get(scenario, scenario)
        if key in ('produce-007', 'produce-008'):
            for path in (self.user / 'schedule_hif.json', resource('defaults/schedule_hif.json')):
                if path.is_file() and (stages := json.loads(path.read_bytes()).get(key)):
                    return stages
        return None

    def master_db(self) -> sqlite3.Connection:
        from agent.production.state.master_db import open_master

        with self._lock:
            if self._db is None:
                self._db = open_master()
            return self._db

    def _index(self, sql: str, *, cards: bool = False) -> dict | None:
        try:
            records = self.master_db().execute(sql)
        except sqlite3.Error:
            return None
        result = {}
        for row in records:
            item = dict(row)
            key = item['id']
            if cards:
                key = f"{key}@{item['upgrade']}"
                item['initial'] = bool(item['initial'])
            else:
                del item['id']
            result[key] = item
        return result

    def card_catalog(self) -> dict | None:
        return self._index(
            'SELECT id, upgradeCount AS upgrade, name, rarity, planType AS plan, category, costType AS cost_type, '
            'costValue AS cost, assetId AS asset, isInitial AS initial FROM ProduceCard',
            cards=True,
        )

    def drink_catalog(self) -> dict | None:
        return self._index('SELECT id, name, rarity, planType AS plan, assetId AS asset FROM ProduceDrink')

    def pitem_catalog(self) -> dict | None:
        return self._index('SELECT id, name, rarity, planType AS plan, assetId AS asset FROM ProduceItem')

    def _produce_catalog(self):
        # The retained rule library owns a thread-bound connection.
        if not hasattr(self._rules, 'catalog'):
            prepare_rules()
            from gakumas_exam.catalog import Catalog

            db = Catalog()
            if db.info['commit'] != MASTER_REVISION:
                db.db.close()
                raise ValueError('规则库与考试主表版本不一致')
            self._rules.catalog = db
        return self._rules.catalog

    def support_effects(self, support_id: str, level: int, *, limit_rank=None, plan=None) -> list[dict] | None:
        if not preferences.rules_enabled():
            return None
        try:
            db = self._produce_catalog()
            from gakumas_produce.supports import compile_card

            support = db.one('SupportCard', support_id)
        except (ImportError, OSError, sqlite3.Error, ValueError, KeyError):
            return None
        if limit_rank is None:
            limits = db.by_id('SupportCardLevelLimit', support['supportCardLevelLimitId'])
            ranks = [r['rank'] for r in sorted(limits, key=lambda x: x['levelLimit']) if level <= r['levelLimit']]
        else:
            ranks = [limit_rank]
        for rank in ranks:
            try:
                entry = compile_card(db, support_id, level, rank, plan or support['planType'])
            except (ValueError, KeyError, TypeError):
                continue
            return [
                dict(effect_type=skill['effect']['produceEffectType'], value=skill['effect']['effectValueMin'],
                     trigger_id=skill['trigger']['id'], limit=skill['limit'])
                for skill in entry['skills']
            ]
        return None

    def exam_requirements(self, scenario: str) -> dict | None:
        if scenario != 'hif' or not preferences.rules_enabled():
            return None
        try:
            self._produce_catalog()
            from gakumas_produce import multiplier
            from gakumas_produce.attributes import assessment, hif_preview
        except (ImportError, OSError, sqlite3.Error, ValueError, KeyError):
            return None

        def preview(mode, position, params, idol_card_id):
            return hif_preview(mode, position, params, idol_card_id=idol_card_id, catalog=self._produce_catalog())

        def baseline(mode, position, idol_card_id):
            return multiplier.star_baseline(mode, position, idol_card_id, self._produce_catalog())

        return dict(preview=preview, assessment=lambda value, requirement: assessment(value, requirement, 110, 110),
                    star_baseline=baseline, star_factor=multiplier.star_factor, exam_bonus=multiplier.exam_bonus)


@cache
def source() -> PublicAssetSource:
    return PublicAssetSource()
