"""Synthetic local packages, no Maa device, game data, weights or package downloads."""
import sys
import json
import stat
import hashlib
from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace

import pytest

from agent.route import hif_package as packages

IDOL = "i_card-kcna-3-014"
OTHER = "i_card-hski-3-018"


@pytest.mark.parametrize("code", ["profile_missing", "formation_mismatch", "unknown", [], None])
def test_error_text_is_private_and_only_known_codes_are_explained(code):
    worker = object.__new__(packages._Worker)
    worker._replies = packages.queue.SimpleQueue()
    worker._replies.put({"error": "private-diagnostic", "code": code})
    with pytest.raises(ValueError) as caught:
        worker._receive(1)
    message = str(caught.value)
    assert "private-diagnostic" not in message
    if code == "profile_missing":
        assert "补充资料" in message
    elif code == "formation_mismatch":
        assert "实带编成" in message
    else:
        assert "有效结果" in message

ECHO = """
for line in sys.stdin.buffer:
    data = json.loads(line)
    print(json.dumps(dict(echo=data, hidden="HIF_TEST_SENTINEL" not in os.environ,
                          isolated=sys.flags.isolated, no_site=sys.flags.no_site, args=sys.argv[1:])), flush=True)
"""


def dump(path, data):
    path.write_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def install(tmp_path, monkeypatch):
    base = tmp_path / "HIF 模拟"
    monkeypatch.setattr(packages, "_ROOT", base)
    registry_path = base / "config/hif-packages.json"
    registry_path.parent.mkdir(parents=True)
    registry = {"v": 1, "packages": {}}
    python = Path(sys.executable).resolve()

    def create(package_id="demo", idol=IDOL, *, changes=None, hello=None, worker=ECHO,
               menu="example.menu.v1", exam="example.exam.v1"):
        folder = base / ".local/hif-packages" / package_id
        folder.mkdir(parents=True, exist_ok=True)
        manifest = dict(v=1, id=package_id, mode="hif-normal", idol=idol,
                        exam_rules=91, produce_rules=2, master=packages._MASTER,
                        menu=menu, exam=exam, consult_discard=True)
        for role in ("menu", "exam"):
            ready = dict(v=1, ready=True, role=role, idol=idol, model=manifest[role], rules=91)
            if role == "exam":
                ready.update(master=packages._MASTER, ps_rules=2, layout=27)
            ready.update(hello or {})
            script = f"import json, os, sys, time\nready = {ready!r}\nprint(json.dumps(ready), flush=True)\n" + worker
            (folder / (role + ".py")).write_bytes(script.encode())
        (folder / "inputs").mkdir(exist_ok=True)
        (folder / "inputs/test.txt").write_bytes(b"synthetic example")
        manifest["files"] = {p.relative_to(folder).as_posix(): sha(p) for p in folder.rglob("*")
                             if p.is_file() and p.name != "manifest.json"}
        manifest.update(changes or {})
        dump(folder / "manifest.json", manifest)
        registry["packages"][package_id] = dict(python=str(python), python_sha256=sha(python), sha256=sha(folder / "manifest.json"))
        dump(registry_path, registry)
        return folder

    return create


def test_two_idols_use_different_registered_packages(install, monkeypatch):
    monkeypatch.setenv("HIF_TEST_SENTINEL", "local")
    folder = install()
    install("other", OTHER, changes={"consult_discard": False})
    pkg = packages.load_package("demo", IDOL)
    second = packages.load_package("other", OTHER)
    assert pkg.identity == sha(folder / "manifest.json") != second.identity
    assert pkg.package_id == "demo" and pkg.idol == IDOL and pkg.allow_consult_discard
    assert second.idol == OTHER and not second.allow_consult_discard
    with pytest.raises(ValueError):
        packages.load_package("demo", OTHER)
    for stream, no_site in [(pkg.open_menu(), 0), (second.open_exam(), 1)]:
        try:
            for n in range(3):
                row = {"seq": n, "label": "あいう / 选择", "slots": [1, 3, 7]}
                assert stream.send(row) == dict(echo=row, hidden=True, isolated=1, no_site=no_site, args=["--jsonl"])
        finally:
            stream.close()
            stream.close()
        with pytest.raises(ValueError, match="已关闭"):
            stream.send({})


@pytest.mark.parametrize("slug", ["", "../demo", "demo/other", "A", "con", "com1", "c:demo", "a"*65, "a\n", None])
def test_reject_package_paths_and_invalid_ids(slug):
    with pytest.raises(ValueError, match="编号"):
        packages.load_package(slug, IDOL)


@pytest.mark.parametrize("changes", [
    {"exam_rules": 77}, {"produce_rules": 1}, {"v": True}, {"master": "a"*40}, {"mode": "tower"},
    {"consult_discard": "true"}, {"exam": "../abc"}, {"menu": ""}, {"id": "other"}, {"command": "unknown"},
    {"files": {}}, {"idol": OTHER},
])
def test_reject_mismatched_contract(install, changes):
    install(changes=changes)
    with pytest.raises(ValueError):
        packages.load_package("demo", IDOL)


def test_failed_local_registration_never_runs_a_worker(install):
    folder = install()
    registry = packages._ROOT / "config/hif-packages.json"
    initial = json.loads(registry.read_bytes())
    for key, value in (("sha256", "0"*64), ("python_sha256", "1"*64), ("python", "python"), ("cmd", "extra")):
        updated = dict(initial["packages"]["demo"])
        updated[key] = value
        dump(registry, {"v": 1, "packages": {"demo": updated}})
        with pytest.raises(ValueError) as failed:
            packages.load_package("demo", IDOL)
        assert str(folder) not in str(failed.value)
    registry.write_bytes(b'{"v":1,"v":1,"packages":{}}')
    with pytest.raises(ValueError, match="重复"):
        packages.load_package("demo", IDOL)


@pytest.mark.parametrize("replacement", ["inputs/test.txt", "menu.py", "exam.py", "manifest.json", "extra.py"])
def test_modified_files_refused_even_after_initial_validation(install, replacement):
    folder = install()
    pkg = packages.load_package("demo", IDOL)
    (folder / replacement).write_bytes(b"changed")
    with pytest.raises(ValueError):
        pkg.open_menu()


def test_manifest_cannot_authorize_cached_redirect(install):
    folder = install()
    pkg = packages.load_package("demo", IDOL)
    with pytest.raises(ValueError):
        replace(pkg, root=folder / "inputs").open_exam()


@pytest.mark.parametrize("links, attrs", [(2, 0), (1, stat.FILE_ATTRIBUTE_REPARSE_POINT)])
def test_package_rejects_alias_files(install, monkeypatch, links, attrs):
    # Creating a link is privileged on some Windows machines. Exercise the lstat evidence.
    target = install() / "menu.py"
    real = Path.lstat

    def alias(path):
        if path == target:
            return SimpleNamespace(st_nlink=links, st_mode=stat.S_IFREG, st_file_attributes=attrs)
        return real(path)

    monkeypatch.setattr(Path, "lstat", alias)
    with pytest.raises(ValueError, match="链接"):
        packages.load_package("demo", IDOL)


@pytest.mark.parametrize("wrong", [{"role": "exam"}, {"ready": 1}, {"model": "other"}, {"rules": 77}, {"idol": OTHER}])
def test_handshake_must_match_installed_contract(install, wrong):
    install(hello=wrong)
    with pytest.raises(ValueError, match="握手"):
        packages.load_package("demo", IDOL).open_menu()


def test_exam_requires_the_declared_layout(install):
    install(hello={"layout": 26})
    with pytest.raises(ValueError, match="握手"):
        packages.load_package("demo", IDOL).open_exam()


@pytest.mark.parametrize("reply", ['{"error":"private message"}', '[]', '{"n":NaN}', '{"n":1e999}',
                                   '{"n":1,"n":2}', 'invalid'])
def test_worker_bad_output_is_terminal_and_not_repeated_to_user(install, reply):
    install(worker=f"sys.stdin.readline()\nprint({reply!r}, flush=True)")
    stream = packages.load_package("demo", IDOL).open_menu()
    with pytest.raises(ValueError) as failed:
        stream.send({"choice": True})
    assert "private message" not in str(failed.value)
    assert not stream.close.alive


def test_request_cancelled_while_encoding_never_waits_for_detached_worker(install, monkeypatch):
    install()
    stream = packages.load_package("demo", IDOL).open_menu()
    original = json.dumps

    def cancel(request, **kwargs):
        stream.close()
        return original(request, **kwargs)

    monkeypatch.setattr(packages, "_REQUEST_TIMEOUT", 1)
    monkeypatch.setattr(packages.json, "dumps", cancel)
    with pytest.raises(ValueError, match="有效结果"):
        stream.send({"choice": True})


def test_invalid_or_oversized_reply_does_not_advance(install, monkeypatch):
    install(worker="sys.stdin.readline()\nprint(json.dumps({'m': 'x' * 4096}), flush=True)")
    monkeypatch.setattr(packages, "_MAX_LINE", 2048)
    stream = packages.load_package("demo", IDOL).open_menu()
    with pytest.raises(ValueError, match="有效结果"):
        stream.send({"seq": 1})
    assert not stream.close.alive


def test_timeout_covers_blocked_stdin_write_and_stops_child(install, monkeypatch):
    install(worker="time.sleep(30)")
    monkeypatch.setattr(packages, "_REQUEST_TIMEOUT", .1)
    stream = packages.load_package("demo", IDOL).open_exam()
    with pytest.raises(ValueError, match="超时"):
        stream.send({"large": "x" * 1024**2})
    assert not stream.close.alive


@pytest.mark.parametrize("bad_input", [{"v": float("inf")}, [], {"large": "a"*2048}])
def test_invalid_request_closes_worker(install, monkeypatch, bad_input):
    install()
    stream = packages.load_package("demo", IDOL).open_menu()
    monkeypatch.setattr(packages, "_MAX_LINE", 1024)
    with pytest.raises(ValueError):
        stream.send(bad_input)
    assert not stream.close.alive
