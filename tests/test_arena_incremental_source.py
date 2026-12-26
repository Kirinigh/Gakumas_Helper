"""Offline transport and immutable-file regression tests for the RIS updater."""

import io
import ssl
import json
import base64
import hashlib
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.arena_winrate import upstream_component as ris
from agent.arena_winrate._ris_source import SourceBlob
from agent.arena_winrate.component_builder import rewrite_module_specifiers

COMMIT = "a" * 40
TREE = "b" * 40
DATA = "packages/gakumas-data/"
ENGINE = "packages/gakumas-engine/"
STAGES = DATA + "csv/stages.csv"
ITEMS = DATA + "csv/p_items.csv"
EFFECTS = ENGINE + "engine/EffectManager.js"
INDEX = DATA + "index.js"
DESCRIPTIONS = DATA + "csv/descriptions.csv"
CHANGED = DATA + "utils/additions.js"
RAW = f"{ris.RAW_BASE}/{COMMIT}/"


def blob(data):
    return SourceBlob(hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest(), len(data))


def contents(data):
    return json.dumps({
        "sha": blob(data).oid, "size": len(data), "encoding": "base64",
        "content": base64.encodebytes(data).decode(),
    }).encode()


def response(data):
    result = io.BytesIO(data)
    result.headers = {}
    return result


def failure(url, status=503):
    return urllib.error.HTTPError(url, status, "fixture failure", {}, None)


@pytest.fixture
def pending(monkeypatch, tmp_path):
    monkeypatch.setattr(ris, "get_launch_token", lambda: "")
    monkeypatch.setattr(ris, "_GITHUB_RATE_LIMIT", ris.GitHubRateLimit(None))
    monkeypatch.setattr(ris, "_AUTHENTICATED_GITHUB_RATE_LIMIT", ris.GitHubRateLimit(None))
    monkeypatch.setattr(urllib.request, "urlopen", Mock(side_effect=AssertionError("unexpected network request")))
    budget = ris._UpdateBudget(90)
    budget.active = SimpleNamespace(path=(tmp_path / "active").resolve())
    budget.packaged = SimpleNamespace(path=(tmp_path / "packaged").resolve())
    token = ris._UPDATE_BUDGET.set(budget)
    try:
        yield budget
    finally:
        ris._UPDATE_BUDGET.reset(token)


def inputs():
    return {
        "LICENSE": b"license\n",
        ENGINE + "package.json": b'{\n  "name": "gakumas-engine"\n}\n',
        DATA + "package.json": b'{\n  "name": "gakumas-data"\n}\n',
        STAGES: b"id,season,stage\n221,58,1\n",
        ITEMS: b"id,name\n1,first\n",
        DATA + "utils/csv.js": b"export const parse = 0;\n",
        DESCRIPTIONS: b"id,description\n1,old\n",
        INDEX: b'import rows from "./csv/stages.csv";\nexport * from "./utils/csv";\n',
        EFFECTS: b'import { apply } from "./effects";\n',
        ENGINE + "engine/effects/index.js": b"export const apply = 0;\n",
        CHANGED: b"export const day = 1;",
    }


def local_copy(root, files):
    for name, data in files.items():
        relative = ("THIRD_PARTY_NOTICES/gakumas-tools-LICENSE" if name == "LICENSE"
                    else "node_modules/" + name.removeprefix("packages/"))
        output = root / relative
        output.parent.mkdir(exist_ok=True, parents=True)
        if output.name == "package.json":
            value = dict(json.loads(data), main="./index.js", exports="./index.js")
            data = (json.dumps(value, indent=2) + "\n").encode()
        output.write_bytes(data)
    derived = root / "node_modules/gakumas-data/json/stages.json"
    derived.parent.mkdir(exist_ok=True)
    derived.write_bytes(b"[]")
    for script in root.rglob("*.js"):
        rewrite_module_specifiers(script)


def directory(files, with_ids=True):
    return {"tree": [
        {"type": "blob", "path": path, "size": len(data), **({"sha": blob(data).oid} if with_ids else {})}
        for path, data in files.items()
    ]}


def prepare(source, pending, files, with_ids=True):
    source._request_json = Mock(side_effect=[{"tree": {"sha": TREE}}, directory(files, with_ids)])
    source.prepare_catalog(COMMIT, pending)
    assert pending.tree_query.result(timeout=1)


@pytest.mark.parametrize("changed", (False, True))
def test_exact_reuse_of_original_and_rewritten_files_without_catalog_probes(tmp_path, pending, monkeypatch, changed):
    files = inputs()
    local_copy(pending.packaged.path, files)
    local_copy(pending.active.path, {**files, STAGES: files[STAGES].replace(b"58", b"57")})
    if changed:
        files[CHANGED] = files[CHANGED].replace(b"1", b"2")  # same size, different Git object
    calls = []

    def request(req, timeout):
        calls.append(req.full_url)
        assert changed and req.full_url == RAW + CHANGED
        return response(files[CHANGED])

    monkeypatch.setattr(urllib.request, "urlopen", request)
    source = ris.GitHubProductionSource()
    prepare(source, pending, files)
    assert source.fetch_stage_rows(COMMIT) == [{"id": 221, "season": 58, "stage": 1}]
    assert source.fetch_p_item_rows(COMMIT) == [{"id": 1, "name": "first"}]
    output = tmp_path / "candidate"
    source.materialize_source(COMMIT, output)
    assert {f.relative_to(output).as_posix(): f.read_bytes() for f in output.rglob("*") if f.is_file()} == files
    assert calls == ([RAW + CHANGED] if changed else [])
    assert source._request_json.call_count == 2
    assert (pending.active.path / "node_modules/gakumas-data/csv/stages.csv").read_bytes() == files[STAGES].replace(b"58", b"57")


@pytest.mark.parametrize("key", (EFFECTS, INDEX, DESCRIPTIONS))
def test_old_bundle_missing_a_file_can_switch_endpoint_on_the_second_attempt(pending, monkeypatch, key):
    files = inputs()
    source = ris.GitHubProductionSource()
    prepare(source, pending, files)
    data = files[key]
    api = f"{ris.API_BASE}/git/blobs/{blob(data).oid}"
    error = urllib.error.URLError(ssl.SSLEOFError(8, "EOF")) if key == EFFECTS else failure(RAW + key, 404 if key == INDEX else 503)
    transport = Mock(side_effect=[error, response(contents(data))])
    monkeypatch.setattr(urllib.request, "urlopen", transport)
    monkeypatch.setattr(ris.time, "sleep", Mock())
    assert source._download_source_file(COMMIT, key, len(data)) == data
    assert [call.args[0].full_url for call in transport.call_args_list] == [RAW + key, api]
    ris.time.sleep.assert_called_once_with(0.25)


def test_invalid_local_data_and_missing_object_id_do_not_block_original_download(pending, monkeypatch):
    files = inputs()
    local_copy(pending.active.path, files)
    (pending.active.path / "node_modules/gakumas-data/package.json").write_bytes(b"not json")
    source = ris.GitHubProductionSource()
    transport = Mock(side_effect=[response(files[DATA + "package.json"]), response(files[ITEMS])])
    monkeypatch.setattr(urllib.request, "urlopen", transport)
    prepare(source, pending, files)
    key = DATA + "package.json"
    assert source._download_source_file(COMMIT, key, len(files[key])) == files[key]
    other = ris.GitHubProductionSource()
    prepare(other, pending, files, with_ids=False)
    assert other.fetch_p_item_rows(COMMIT)[0]["name"] == "first"
    assert [call.args[0].full_url for call in transport.call_args_list] == [RAW + key, RAW + ITEMS]


@pytest.mark.parametrize("kind", ("wrong_bytes", "bad_base64", "rate_limit", "not_found", "timeout"))
def test_failed_object_lookup_leaves_one_raw_attempt_without_passing_the_api_token(pending, monkeypatch, kind):
    data = b"new"
    url = RAW + CHANGED
    api = f"{ris.API_BASE}/git/blobs/{blob(data).oid}"
    alternate = json.loads(contents(data))
    if kind == "wrong_bytes":
        alternate["content"] = base64.b64encode(b"old").decode()
    elif kind == "bad_base64":
        alternate["content"] = "@@@"
    answer = {
        "rate_limit": urllib.error.HTTPError(api, 429, "limited", {"Retry-After": "60"}, io.BytesIO()),
        "not_found": failure(api, 404),
        "timeout": TimeoutError("blob timed out"),
    }.get(kind, response(json.dumps(alternate).encode()))
    raw = Mock(side_effect=[failure(url), response(data)])
    authenticated = Mock(side_effect=[answer])
    monkeypatch.setattr(urllib.request, "urlopen", raw)
    monkeypatch.setattr(urllib.request, "build_opener", lambda handler: SimpleNamespace(open=authenticated))
    monkeypatch.setattr(ris, "get_launch_token", lambda: "fixture")
    monkeypatch.setattr(ris.time, "sleep", Mock())
    assert ris.GitHubProductionSource._request_bytes(url, timeout=5, maximum=20, blob=blob(data)) == data
    assert raw.call_count == 2 and all(not c.args[0].has_header("Authorization") for c in raw.call_args_list)
    authenticated.assert_called_once()
    assert authenticated.call_args.args[0].full_url == api
    assert authenticated.call_args.args[0].get_header("Authorization") == "Bearer fixture"
    assert [call.args[0] for call in ris.time.sleep.call_args_list] == [0.25, 0.5]
    if kind == "rate_limit":
        with pytest.raises(ris.GitHubRateLimitError):
            ris._AUTHENTICATED_GITHUB_RATE_LIMIT.check()
        ris._GITHUB_RATE_LIMIT.check()


def test_incorrect_bytes_never_escape_or_restart_the_batch(tmp_path, pending, monkeypatch):
    files = inputs()
    local_copy(pending.packaged.path, files)
    files[CHANGED] = files[CHANGED].replace(b"1", b"2")
    data = files[CHANGED]
    wrong = data.replace(b"2", b"1")
    source = ris.GitHubProductionSource(download_workers=1)
    prepare(source, pending, files)
    transport = Mock(side_effect=[response(wrong), response(contents(wrong)), response(wrong)])
    monkeypatch.setattr(urllib.request, "urlopen", transport)
    with pytest.raises(ris.ArenaComponentError, match="3 attempt") as exc:
        source.materialize_source(COMMIT, tmp_path / "output")
    assert not ris._recoverable_component_failure(exc.value)
    assert not (tmp_path / "output").exists()
    assert transport.call_count == 3


@pytest.mark.parametrize("event", ("cancelled", "deadline"))
def test_slow_object_reply_cannot_extend_the_budget_or_start_another_request(pending, monkeypatch, event):
    data = b"ok"
    url = RAW + CHANGED
    cancelled = threading.Event()
    token = ris._DOWNLOAD_CANCELLED.set(cancelled)

    def reply(req, timeout):
        if req.full_url == url:
            raise failure(url)
        assert timeout <= pending.timeout
        if event == "cancelled":
            cancelled.set()
        else:
            pending.deadline = 0
        return response(contents(data))

    transport = Mock(side_effect=reply)
    monkeypatch.setattr(urllib.request, "urlopen", transport)
    try:
        expected = ris._UpdateTimeout if event == "deadline" else ris.ArenaComponentError
        with pytest.raises(expected, match="cancelled|deadline"):
            ris.GitHubProductionSource._request_bytes(url, timeout=100, maximum=10, blob=blob(data))
        assert transport.call_count == 2
    finally:
        ris._DOWNLOAD_CANCELLED.reset(token)


def test_metadata_failure_preserves_catalog_proof_and_original_retry_budget(tmp_path, pending, monkeypatch):
    data = inputs()[STAGES]
    source = ris.GitHubProductionSource()
    source._request_json = Mock(side_effect=[{"tree": {"sha": TREE}}, TimeoutError("tree offline"), directory(inputs())])
    source.prepare_catalog(COMMIT, pending)
    transport = Mock(side_effect=[failure(RAW + DATA + "json/stages.json", 404), response(data)])
    monkeypatch.setattr(urllib.request, "urlopen", transport)
    assert source.fetch_stage_rows(COMMIT)[0]["season"] == 58
    with pytest.raises(ris._SourceTreeRequestError) as exc:
        source.materialize_source(COMMIT, tmp_path / "output")
    assert ris._recoverable_component_failure(exc.value)
    assert not (tmp_path / "output").exists()
    assert source._request_json.call_count == 2
    assert set(source._source_file_sizes(COMMIT)) == set(inputs())
    assert source._request_json.call_count == 3
    assert transport.call_count == 2


def test_existing_api_cooldown_leaves_all_three_attempts_on_raw(pending, monkeypatch):
    data = b"payload"
    url = RAW + INDEX
    ris._GITHUB_RATE_LIMIT.record(ris.time.time() + 90)
    transport = Mock(side_effect=[failure(url), failure(url), response(data)])
    monkeypatch.setattr(urllib.request, "urlopen", transport)
    monkeypatch.setattr(ris.time, "sleep", Mock())
    assert ris.GitHubProductionSource._request_bytes(url, timeout=5, maximum=32, blob=blob(data)) == data
    assert [call.args[0].full_url for call in transport.call_args_list] == [url] * 3


def test_slow_tree_leaves_time_for_stage_proof_and_cannot_supply_a_different_file(tmp_path, pending, monkeypatch):
    files = inputs()
    source = ris.GitHubProductionSource(download_workers=1, check_timeout_seconds=0.05)
    release = threading.Event()

    def delayed(url, **kwargs):
        if "/git/commits/" in url:
            return {"tree": {"sha": TREE}}
        assert release.wait(3)
        return directory(files)

    source._request_json = Mock(side_effect=delayed)
    download = Mock(side_effect=[failure(RAW + DATA + "json/stages.json", 404),
                                 response(files[STAGES].replace(b"58", b"57"))])
    monkeypatch.setattr(urllib.request, "urlopen", download)
    local_copy(pending.packaged.path, files)
    try:
        source.prepare_catalog(COMMIT, pending)
        assert not pending.tree_query.done()
        assert source.fetch_stage_rows(COMMIT)[0]["season"] == 57
    finally:
        release.set()
    with pytest.raises(ris.ArenaComponentError, match="differs from the production tree"):
        source.materialize_source(COMMIT, tmp_path / "candidate")
    assert not (tmp_path / "candidate").exists()
    assert source._request_json.call_count == download.call_count == 2


def test_identifiers_absent_preserves_standalone_catalog_and_enforces_build_size(pending, monkeypatch):
    source = ris.GitHubProductionSource()
    files = {**inputs(), DATA + "json/stages.json": b"[]"}
    prepare(source, pending, files, with_ids=False)
    transport = Mock(return_value=response(b"[1]"))
    monkeypatch.setattr(urllib.request, "urlopen", transport)
    assert source.fetch_stage_rows(COMMIT) == [1]
    with pytest.raises(ris.ArenaComponentError, match="size changed"):
        source._download_source_file(COMMIT, DATA + "json/stages.json", 2)
    transport.assert_called_once()
