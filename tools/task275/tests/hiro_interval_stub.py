"""Offline interval frames with a mock device and a controlled clock."""

from types import SimpleNamespace as Obj
from unittest.mock import Mock

from agent.live_decision.hiro_runtime import hiro_module


def offline_runtime(frames):
    loop = hiro_module('runtime.loop')
    hit = hiro_module('vision.classify').PageHit
    play = hiro_module('runtime.play')
    now = [0.0]
    sequence = iter(frames)
    last = [None]
    classified = []

    def capture():
        last[0] = next(sequence, last[0])
        return Obj(img=last[0], t=now[0], dialog=last[0].dialog, has_dialog=bool(last[0].dialog), texts=[])

    def classify(frame):
        classified.append(frame.page)
        return hit(frame.page, 'offline', fields=frame.fields)

    raw = Obj(name='offline', tap=Mock())
    rt = loop.Runtime(raw, classify=classify, advance=play.advance, clock=lambda: now[0],
                     sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
                     interrupts=(lambda frame, _: '通信エラー' if frame.img.page == 'network' else None,),
                     idle_stop_s=play.IDLE_STOP_S)
    rt.screen = Obj(shot=capture)
    rt.device = raw
    return rt, classified


def frame(page, *, idle=False, sold=False, drink=None, dialog=None):
    fields = {'drink_id': drink, '_quick': {'page': page, 'tap': (12, 12)}} if drink else {}
    return Obj(page=page, fields=fields, idle=idle, sold=sold, dialog=dialog)
