"""No controller and no plugin discovery. The child is an inline Python fixture."""

import json
import time

import pytest

from agent.production.advisor_rpc import AdvisorError, LocalAdvisorClient

SCRIPT = '''
import os, sys, json, time
from pathlib import Path
items = []
for line in sys.stdin:
    msg = json.loads(line)
    op, p = msg["method"], msg["params"]
    assert msg["jsonrpc"] == "2.0"
    with Path("events.txt").open("a", encoding="utf-8") as stream:
        print(json.dumps(msg), file=stream)
    if "id" not in msg:
        items.append([op, p])
        continue
    ident = msg["id"]
    result = p
    if op == "initialize":
        assert p["role"] == "advisor" and p["contracts"] == "1.3"
        assert os.environ.get("GKH_PLUGIN_ROLE") == p["role"]
        assert "PYTHONPATH" not in os.environ and "TEST_SECRET" not in os.environ
        result = {"ok":True, "notify":["exam.executed"]}
    if op == "shutdown":
        result = None
    if op == "list":
        result = items
    if op == "hang":
        time.sleep(60)
    if op == "die":
        break
    if op == "freeze_input":
        print(json.dumps(dict(jsonrpc="2.0", id=ident, result=True)), flush=True)
        time.sleep(60)
    if op == "wrong":
        print('debug')
        print('42')
        print('["diagnostic"]')
        for stale in (True, ident+1, str(ident), float(ident), None):
            print(json.dumps(dict(jsonrpc="2.0", id=stale, result="bad")),flush=True)
    if op == "duplicate":
        print('{"jsonrpc":"2.0","id":%d,"result":0,"result":1}'%ident, flush=True)
        continue
    reply = dict(jsonrpc="2.0",id=ident,result=result)
    if op == "failed":
        reply["error"] = {"message":"private message"}
    print(json.dumps(reply,ensure_ascii=False), flush=True)
    if op == "shutdown":
        break
'''


@pytest.fixture
def worker(tmp_path, monkeypatch):
    path = tmp_path / '中文 路径.py'
    path.write_text(SCRIPT, encoding='utf8')
    monkeypatch.setenv('TEST_SECRET', 'hidden')
    return path


def events(worker):
    return [json.loads(line) for line in (worker.parent / 'events.txt').read_text('utf8').splitlines()]


def test_local_advisor_protocol_reused_by_both_kinds_and_optional_notifications(worker):
    with LocalAdvisorClient(worker) as client:
        client.notify('exam.executed', {'pick': 9})
        assert not (worker.parent / 'events.txt').exists()
        assert client.call('wrong', {'value': '日本語'}, 2) == {'value': '日本語'}
        assert client.call('produce.decide', {'page': 'STUDY'}, 2) == {'page': 'STUDY'}
        client.notify('exam.not_executed', {'pick': 2})
        client.notify('exam.executed', {'pick': 0})
        assert client.call('list', {}, 1) == [['exam.executed', {'pick': 0}]]
        with pytest.raises(AdvisorError, match='advisor_reply_error'):
            client.call('failed', {}, 1)
        assert client.call('empty', None, 1) is None
    assert [event['method'] for event in events(worker)] == [
        'initialize', 'wrong', 'produce.decide', 'exam.executed', 'list', 'failed', 'empty', 'shutdown',
    ]
    client.close()
    with pytest.raises(AdvisorError, match='closed'):
        client.call('exam.decide', {})


@pytest.mark.parametrize('fault', ['die', 'duplicate', 'hang'])
def test_crash_duplicate_or_timeout_never_replays_a_request(worker, fault):
    with LocalAdvisorClient(worker) as client:
        with pytest.raises(TimeoutError if fault == 'hang' else AdvisorError):
            client.call(fault, {}, .15)
        client.notify('exam.executed', {'pick': 0})
        assert client.call('second', {'ok': 1}, 1) == {'ok': 1}
        with pytest.raises(AdvisorError):
            client.call('die', {}, 1)
        with pytest.raises(AdvisorError, match='restart_limit'):
            client.call('third', {}, 1)
        client.reset_budget()
        assert client.call('new', {}, 1) == {}
    assert [event['method'] for event in events(worker)] == [
        'initialize', fault, 'initialize', 'second', 'die', 'initialize', 'new', 'shutdown',
    ]


def test_timeout_includes_blocked_stdin_and_kills_only_owned_process(worker):
    with LocalAdvisorClient(worker) as client:
        assert client.call('freeze_input', {}, 1) is True
        owner = client._proc
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            client.call('never_read', {'padding': 'x' * 2000000}, .1)
        assert time.monotonic() - start < 10 and owner.poll() is not None
        assert client.call('again', {}, 1) == {}
    assert [v['method'] for v in events(worker)] == ['initialize', 'freeze_input', 'initialize', 'again', 'shutdown']


def test_failed_handshake_does_not_fall_through_to_business_messages(worker):
    worker.write_text(SCRIPT.replace('"ok":True', '"ok":False'), encoding='utf8')
    with LocalAdvisorClient(worker) as client:
        for _ in range(2):
            with pytest.raises(AdvisorError, match='not_ready'):
                client.call('exam.decide', {}, 1)
    assert [r['method'] for r in events(worker)] == ['initialize', 'initialize']


@pytest.mark.parametrize('method', ['exam.round_end', 'produce.end'])
def test_do_not_start_an_unrelated_process_for_an_interrupted_session_end(worker, method):
    with LocalAdvisorClient(worker) as client:
        with pytest.raises(AdvisorError):
            client.call('die', {}, 1)
        client.call(method, {'result': None}, 1)
    assert [m['method'] for m in events(worker)] == ['initialize', 'die']
