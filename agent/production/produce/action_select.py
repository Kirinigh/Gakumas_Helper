"""培育日程操作。模板与等待时间参考 matto49/hiro-gakumas-hero df0d2ae9
produce/action_select.py (AGPL-3.0-or-later)，KAA 动作由来 GPL-3.0。
"""

from agent.production.devices.active import clock as now
from agent.production.devices.active import sleep, device
from agent.production.vision.ui_templates import tpl

from . import ops

REST_TIMEOUT = DISAPPEAR_TIMEOUT = 10.


def _await(check, timeout, interval, clock):
    return ops.observe(lambda frame: 'observed' if check(frame) else None, timeout, shoot=device.screenshot,
                       clock=clock, sleep=sleep, interval=interval)


def _rest(clock):
    # 主任务把确认交给 RouteReceipts。独立日程调用也只提交一次确认。
    confirm = tpl('InProduce.RestConfirmBtn')
    image = device.screenshot()
    button = confirm.find(image)
    if button is None:
        rest = tpl('InProduce.Rest').find(image)
        if rest is None:
            raise TimeoutError('未找到休息按钮')
        ops.dispatch(device.click, rest.center)
        seen = _await(confirm.exists, REST_TIMEOUT, .5, clock)
        button = confirm.find(seen.img) if seen.changed else None
        if button is None:
            raise TimeoutError('尚未观察到休息确认框')
    ops.dispatch(device.click, button.center)
    if not _await(lambda img: not confirm.exists(img), REST_TIMEOUT, .5, clock).changed:
        raise TimeoutError('已提交休息确认，弹窗仍显示')


def action_commit(button, *, clock=now):
    if button.option == 'rest':
        return _rest(clock)
    ops.dispatch(device.click, button.rect.center)
    # 原有三次点击间隔仍留给切页，此处不向新页面发送后两次点击。
    for _ in range(3):
        sleep(.3)
    if not button.template:
        sleep(.8)
        return
    marker = tpl(button.template)
    if not _await(lambda img: not marker.exists(img), DISAPPEAR_TIMEOUT, .2, clock).changed:
        raise TimeoutError(f'{button.label} 已派发，按钮仍显示')
