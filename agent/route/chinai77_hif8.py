"""Host-side lifecycle of one opt-in HIF8 menu actor and its public encoder."""
from __future__ import annotations

import sys
import json
import math
import queue
import weakref
import threading
import subprocess
from pathlib import Path

from .chinai77_bundle import MODEL, public_menu, final_scores
from .chinai77_policy import PROFILE, _module, verify_solver


class _Stream:
    def __init__(self, command, root):
        from agent.live_decision.high_score.chinai77_battle import _stop, _read_replies

        self.replies = queue.SimpleQueue()
        self.process = subprocess.Popen(command, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL,
                                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.close = weakref.finalize(self, _stop, self.process)
        threading.Thread(target=_read_replies, args=(self.process.stdout, self.replies), daemon=True).start()

    def receive(self):
        try:
            line = self.replies.get(timeout=60)
        except queue.Empty as error:
            raise ValueError('HIF8 进程未及时返回') from error
        if not line:
            raise ValueError('HIF8 进程不可用，请核对本地 Python 和 PyTorch 环境')
        reply = json.loads(line)
        if not isinstance(reply, dict) or 'error' in reply:
            raise ValueError(str(reply)[:180])
        return reply

    def send(self, request):
        payload = json.dumps(request, allow_nan=False).encode('ascii') + b'\n'
        try:
            self.process.stdin.write(payload)
            self.process.stdin.flush()
        except OSError as error:
            # A flush can fail after the child consumed the message. Do not
            # submit it again or silently switch to a different menu model.
            raise ValueError('HIF8 进程通信中断，请核对本地 Python 和 PyTorch 环境') from error
        return self.receive()


class Hif8Menu:
    stream_factory = None

    def __init__(self, root, bundle, *, stream_factory=None):
        self.solver_root = verify_solver(root / 'solver77')
        self.backtracks = _module(self.solver_root / 'worker/world.py')._Backtracks
        self.bundle = bundle
        self.stream_factory = stream_factory
        # Only the process hosting the model needs torch. No interpreter path
        # is ever accepted from a save, a game task or an inference response.
        python = bundle.root.parent / '.venv/Scripts/python.exe'
        self.python = python if python.is_file() else Path(sys.executable)
        self.actor = self.encoder = None
        self.item_icons = []

    def _check_saved(self):
        data = self.data
        if data.get('model') != MODEL or type(data.get('calls')) is not int or data['calls'] < 0:
            raise ValueError('HIF8 菜单版本与存档不一致')
        stages = data.get('stages')
        if (not isinstance(stages, dict) or stages.keys() - {'selection', 'main', 'interval'}
                or any(type(v) is not int or v < 1 for v in stages.values()) or sum(stages.values()) != data['calls']):
            raise ValueError('HIF8 分段菜单记录不完整')
        if not data['calls']:
            if any(k in data for k in ('prior', 'start', 'last')):
                raise ValueError('HIF8 开局记录冲突')
            return
        last = data.get('last') or {}
        prior = data.get('prior') or {}
        ev, progress = prior.get('ev') or {}, prior.get('progress') or {}
        if (not stages.get('selection') or last.get('stage') not in stages or last.get('model') != MODEL
                or not data.get('roster') or (data.get('start') or {}).get('formation') != data['roster']
                or last.get('day') != progress.get('day') or last.get('day') != ev.get('day')
                or ev.get('stage') != last.get('stage')
                or progress.get('stage') != ('selection' if last['stage'] == 'selection' else 'main')
                or not isinstance(ev.get('events'), list) or not isinstance(progress.get('evidence'), dict)
                or not isinstance(progress.get('carried'), dict)):
            raise ValueError('HIF8 缺少同局菜单或事件回执')

    def bind(self, campaign):
        if self.encoder or self.actor:
            raise ValueError('HIF8 不可跨局复用进程')
        self.campaign = campaign
        self.data = campaign.details.setdefault('hif8', dict(model=MODEL, calls=0, stages={}))
        self._check_saved()
        self.started = False
        try:
            root = self.bundle.root
            stream = self.stream_factory or _Stream
            self.actor = stream([str(self.python), '-I', '-B', '-X', 'utf8', '-u', 'policy/predict.py', '--jsonl'], root)
            # Fail before any game operation if this optional runtime isn't available.
            example = json.loads((root / 'policy/hif8_example.json').read_bytes())
            expected = json.loads((root / 'policy/hif8_example_expected.json').read_bytes())
            result = self.bundle.menu(self.python, **example, send=self.actor.send)
            if (result['slot'] != expected['slot'] or any(not math.isclose(x, y, rel_tol=.001, abs_tol=.003)
                    for x, y in zip(result['logits'], expected['logits'], strict=True))):
                raise ValueError('HIF8 菜单模型自测失败')
            worker = Path(__file__).with_name('chinai77_hif8_worker.py')
            # The embedded host's _pth may force site even with -S. Keep the
            # encoder site-free by using the selected HIF8 environment.
            command = [str(self.python), '-I', '-B', '-S', '-X', 'utf8', '-u', str(worker), '--jsonl']
            self.encoder = stream(command, root)
            if self.encoder.receive() != dict(ready=True):
                raise ValueError('HIF8 编码器未就绪')
            if self.data['calls']:
                restored = self.encoder.send(dict(start=self.data['start'], restore=True))
                if restored != dict(ready=True, off_plan=self.data.get('off_plan_targets')):
                    raise ValueError('HIF8 不能恢复本局初始编成')
                self.started = True
        except Exception:
            self.close()
            raise

    def close(self):
        for worker in (self.encoder, self.actor):
            if worker:
                worker.close()
        self.encoder = self.actor = self.campaign = None

    def confirm_formation(self, form):
        if self.started or self.data['calls']:
            raise ValueError('HIF8 不可在同局中重建编成')
        tracker = self.campaign.tracker
        # The selection SP rates are needed on day one and are not printed
        # on the action buttons. Do not discover a missing panel after start.
        from .chinai77_state_master import PANEL

        panels = form['account'].get('growth_panel', {})
        if PANEL + '04' not in panels:
            raise ValueError('HIF8 开局缺少选拔成长面板 04 等级，未解锁请填写 0')
        tracker.panel('04', panels[PANEL + '04'])
        tracker.bind_formation(dict(supports=form['supports'], memories=form['memories']))
        facts = tracker.export_state()['facts']
        state = {k: facts[k] for k in ('memory_cards', 'memory_enchants')}
        result = self.encoder.send(dict(preflight=form, state=state))
        if result.get('verified') is not True:
            raise ValueError('HIF8 实带编成未通过核对')
        self.data.update(roster=form, off_plan_targets=result['off_plan'])

    def note_execution(self, step, segment):
        """Count the host receipt once. A proposed subchoice is not another dispatch."""
        decision, receipt = step.decision, step.execution
        if not decision or decision.plugin != PROFILE or not decision.action or decision.action.kind.value == 'Wait':
            return
        stats = self.data.setdefault('executions', {}).setdefault(segment, dict(
            last_seq=-1, receipts=0, with_taps=0, succeeded=0, page_changes=0, failed=0))
        if step.seq <= stats['last_seq']:
            return
        stats['last_seq'] = step.seq
        stats['receipts'] += 1
        if getattr(receipt, 'taps', None):
            stats['with_taps'] += 1
        if not receipt.ok:
            stats['failed'] += 1
            return
        stats['succeeded'] += 1
        page = step.observation.page.name
        if any(obs.page.name not in (None, '', page, 'TRANSITION', 'UNKNOWN')
               for obs in getattr(step, 'observations_after', ())):
            stats['page_changes'] += 1

    def _start(self, row):
        state = row['state']
        if (self.data['calls'] or row['stage'] != 'selection' or state['step'] != 1
                or state['queue'][0]['t'] != 'day'):
            raise ValueError('HIF8 缺少本局选拔首日编成与事件记录')
        saved = self.campaign.tracker.export_state()
        account, facts = saved['account'], saved['facts']
        form = self.data.get('roster')
        if not form:
            raise ValueError('HIF8 缺少实带支援、租借或回忆能力')
        if (form['idol'] != dict(id=state['idol'], level_limit_rank=account['level_limit_rank'],
                                 potential_rank=account['potential_rank'])
                or form['account'] != dict(dearness_level=account['dearness_level'], growth_panel=account.get('growth_panel', {}))):
            raise ValueError('HIF8 开局设置与实际编成不一致')
        keys = ('idol', 'produce_id', 'step', 'deck', 'growth', 'params', 'sp_rate', 'max_stamina', 'star_permil',
                'audition_bonus', 'reroll', 'exclude', 'drink_limit', 'pp', 'memory_enchants', 'supports')
        opening = {key: state[key] for key in keys}
        opening.update(shop=dict(refresh=state['shop']['refresh']), memory_cards=facts['memory_cards'])
        return dict(formation=form, state=opening)

    def choose(self, stage, game, slots):
        row = public_menu(stage, game, slots)
        state = row['state']
        # All possible lesson labels for one screen use the same icon evidence.
        counters = self.campaign.tracker.observe_item_icons(state, self.item_icons) if state['queue'][0]['t'] == 'day' else {}
        if stage != 'selection' and 'mid1' in state['auditions']:
            record = state['auditions']['mid1']
            score = final_scores('r1', record['score'])
            if score['raw_score'] is None:
                raise ValueError('HIF8 首轮排名点无法还原战斗分')
            record['score'] = score['raw_score']
        request = dict(row=row, prior=self.data.get('prior'), item_counters=counters)
        if not self.started:
            request['start'] = self.data.get('start') or self._start(row)
        encoded = self.encoder.send(request)
        if encoded['request']['slots'] != row['slots']:
            raise ValueError('HIF8 候选下标不一致')
        result = self.bundle.menu(self.python, **encoded['request'], send=self.actor.send)
        slot = result['slot']
        if not self.started:
            self.data.update(start=request['start'], off_plan_targets=encoded['off_plan'])
            self.started = True
        self.data['prior'] = encoded['prior']
        self.data['calls'] += 1
        counts = self.data['stages']
        counts[stage] = counts.get(stage, 0) + 1
        game.ranking = dict(model=MODEL, slots=row['slots'], scores=result['logits'],
                            hif8_delta=result['hif8_delta'], blocked_slots=result['blocked_slots'])
        self.data['last'] = dict(stage=stage, day=state['step'], menu=state['queue'][0]['t'],
                                 slot=slot, **game.ranking)
        return slot
