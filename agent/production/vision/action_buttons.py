"""可用行动模板匹配。顺序与组合判定参考 matto49/hiro-gakumas-hero
df0d2ae9 vision/action_buttons.py (AGPL-3.0-or-later) 和
kotones-auto-assistant 的 ActionSelectContext (GPL-3.0)。
"""

from dataclasses import dataclass

from .ocr import Box


@dataclass(frozen=True)
class ActionButton:
    option: str
    attr: str | None
    sp: bool | None
    rect: Box
    template: str

    @property
    def label(self):
        return '/'.join(part for part in (self.option, self.attr, 'SP' if self.sp else None) if part)


_ICONS = (
    ('rest', None, 'Rest'), ('outing', None, 'ButtonIconOuting'),
    ('shop', None, 'ButtonIconConsult'), ('gift', None, 'ButtonIconGift'),
    ('class', 'Vi', 'ButtonIconStudyVisualHif'), ('class', 'Vo', 'ButtonIconStudyVocalHif'), ('class', 'Da', 'ButtonIconStudyDanceHif'),
)


def available_actions(img) -> list[ActionButton]:
    """课程三格同时出现才能确定 SP 图标归属，呈给策略的顺序与画面横向顺序不同。"""
    from .ui_templates import tpl, normalize

    image = normalize(img)
    buttons = []
    for kind, attr, suffix in _ICONS:
        name = 'InProduce.' + suffix
        if (hit := tpl(name).find(image)) is not None:
            buttons.append(ActionButton(kind, attr, None, hit.rect, name))
    lessons = {}
    for attr, subject in (('Vo', 'Vocal'), ('Da', 'Dance'), ('Vi', 'Visual')):
        for suffix in ('', 'Hif'):
            name = 'InProduce.ButtonPractice' + subject + suffix
            if (hit := tpl(name).find(image)) is not None:
                lessons[attr] = (hit.rect, name)
                break
        else:
            return buttons
    marks = [hit.rect.center.x for hit in tpl('InProduce.IconSp').find_all(image)]
    previous = {'Vo': None, 'Da': 'Vo', 'Vi': 'Da'}
    for attr in ('Da', 'Vo', 'Vi'):
        rect, name = lessons[attr]
        left = lessons[previous[attr]][0].center.x if previous[attr] else float('-inf')
        special = any(left < x < rect.center.x for x in marks)
        buttons.append(ActionButton('training', attr, special, rect, name))
    return buttons
