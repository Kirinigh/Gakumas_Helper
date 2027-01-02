"""Resolve options from the active Maa task. No device, model or account access."""

import os
from dataclasses import dataclass

from agent.production.runtime import hajime, nia_sample

from .battle_policy import UINET21_PROFILE, selected_profile, cultivation_algorithm


def attached(context, node):
    return (context.get_node_data(node) or {}).get('attach') or {}


@dataclass(frozen=True, slots=True)
class CultivationRequest:
    hif: bool
    segment: str | None
    mode: str
    produce: str
    difficulty: str | None
    algorithm: str
    resume: bool
    cli: bool
    review_deck: bool
    restore_position: bool

    @classmethod
    def read(cls, context, *, campaign, segment, chain):
        produce = attached(context, 'ProduceCultivationScenarioSettings').get('produce')
        algorithm = attached(context, 'ProduceCultivationBattleSettings').get('algorithm', 'uinet-2.1')
        if not campaign:
            algorithm = cultivation_algorithm(algorithm, produce=produce)
        start = attached(context, 'ProduceHiroStartSettings')
        batch = chain.get('batch')
        # Subsequent jobs have independent openings. Only the first can continue a saved game.
        resume = start.get('mode') == 'resume' and 'step' not in chain and (not batch or batch['index'] == 1)
        cli = os.environ.get('GKH_HIF_RESUME_CLI') == '1'
        if cli and not (campaign and segment == 'main' and resume):
            raise ValueError('The fixed HIF MaaCLI entry only continues an existing finals save')
        if segment not in (None, 'qualify', 'main') or segment is not None and not campaign:
            raise ValueError('unknown standalone HIF segment')
        if campaign:
            mode, difficulty = segment or 'qualify', None
            produce = 'produce-008' if mode == 'main' else 'produce-007'
        else:
            options = (('hajime', hajime.MODES), ('nia', nia_sample.MODES))
            mode, difficulty = next((name, level) for name, modes in options
                                    for level, value in modes.items() if value == produce)
        return cls(campaign, segment, mode, produce, difficulty, algorithm, resume, cli,
                   review_deck=cli and start.get('review_deck') is True,
                   restore_position=cli and start.get('restore_position') is True)

    @property
    def full_hif(self):
        return self.hif and self.segment is None

    @property
    def includes_finals(self):
        return self.hif and self.segment != 'qualify'

    def qualifier(self, context):
        if not self.hif or self.segment == 'main':
            return 'uinet-2.1'
        choice = attached(context, 'ProduceHifQualifierBattleSettings')
        return choice.get('algorithm') or ('recommended' if self.segment == 'qualify' else 'uinet-2.1')

    def finals(self, context):
        if not self.includes_finals:
            return None, False, {}
        config = attached(context, 'ProduceHiroHifFinalsSettings')
        selected = config.get('battle_policy', 'uinet-2.1')
        inherit = selected == 'inherit'
        if inherit and (self.segment != 'main' or not self.resume):
            raise ValueError('沿用存档策略只能继续已有的本战。')
        profile = None if inherit else selected_profile(selected)
        if self.cli and profile != UINET21_PROFILE:
            raise ValueError('The fixed HIF MaaCLI entry requires UINet 2.1')
        return profile, inherit, config

    def display(self, context):
        mode = attached(context, 'ProduceHifDisplaySettings').get('mode', 'auto')
        if mode not in ('auto', 'preview', 'manual'):
            raise ValueError('HIF 选人：选人方式无效。')
        return 'auto' if self.resume and mode != 'preview' else mode

    def opening(self, context, master):
        prices = {row['id']: row['actionPointQuantity'] for row in master.rows('Produce')}
        costs = {self.mode: prices[self.produce]}
        if self.full_hif:
            costs['main'] = prices['produce-008']
        if self.segment == 'main':
            from .hif import training_main_attribute

            settings = {}
            formation = dict(main_attr=training_main_attribute(context))
        else:
            node = 'ProduceHifQualifierPreparationSettings' if self.hif else 'ProduceHiroFormationSettings'
            settings = attached(context, node)
            formation = {key: int(settings.get(key, 1)) for key in ('support_set', 'memory_set')}
            attribute = settings.get('attribute', 'Da')
            formation.update(rental_attr=attribute, main_attr=attribute)
        formation.update(note_boost=bool((context.get_node_data('ProduceUseNote') or {}).get('enabled', False)),
                         pt_boost=bool((context.get_node_data('ProduceUsePt') or {}).get('enabled', False)))
        return costs, settings, formation
