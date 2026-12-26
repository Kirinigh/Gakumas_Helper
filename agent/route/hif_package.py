"""Local, explicitly trusted H.I.F. workers. Neither game tasks nor saves specify commands."""
from __future__ import annotations

import os
import re
import json
import math
import stat
import queue
import hashlib
import weakref
import threading
import subprocess
from pathlib import Path
from dataclasses import field, dataclass

_ROOT = Path(__file__).resolve().parents[2]
_MASTER = "41a909eeb117262a7b768d7c94dadc653a22cac1"
_MAX_LINE = 8 * 1024 * 1024
_START_TIMEOUT = 90
_REQUEST_TIMEOUT = 60
_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_IDOL = re.compile(r"i_card-[a-z0-9]+-[0-9]+-[0-9]+")
_MODEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}")
_SHA = re.compile(r"[0-9a-f]{64}")
_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\..*)?", re.I)
_MANIFEST = {"v", "id", "idol", "mode", "exam_rules", "produce_rules", "master", "menu", "exam", "consult_discard", "files"}
_ERRORS = {
    "profile_missing": "缺少本机账号补充资料，请按策略包说明填写后重新登记",
    "profile_mismatch": "补充资料与当前账号读数冲突，请核实等级、成长面板和解锁项",
    "formation_mismatch": "实带编成不匹配，请核实偶像、六张支援、借位和回忆",
    "history_mismatch": "同局记录不完整，请核对选拔结算、阶段和策略包版本",
    "menu_invalid": "当前菜单资料不完整或候选槽号不一致，请核对游戏画面",
    "unsupported_card": "策略包未支持当前卡面或卡片，请核对主表和模型",
}


def _require(ok, message="HIF 策略包清单不合法"):
    if not ok:
        raise ValueError(message)


def _matches(pattern, text):
    return isinstance(text, str) and pattern.fullmatch(text) is not None


def _pairs(items):
    data = dict(items)
    _require(len(data) == len(items), "HIF JSON 有重复字段")
    return data


def _finite(value):
    number = float(value)
    _require(math.isfinite(number), "HIF JSON 数值异常")
    return number


def _object(raw):
    result = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, parse_float=_finite, parse_constant=_finite)
    _require(isinstance(result, dict), "HIF JSON 应为对象")
    return result


def _regular(path, *, directory=False, private=True):
    attrs = path.lstat()
    redirected = getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    valid = stat.S_ISDIR(attrs.st_mode) if directory else stat.S_ISREG(attrs.st_mode) and (not private or attrs.st_nlink == 1)
    _require(valid and not redirected and path.resolve(strict=True) == path, "HIF 策略包不接受链接或非普通文件")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path):
    _regular(path)
    with path.open("rb") as stream:
        data = stream.read(_MAX_LINE + 1)
    _require(len(data) <= _MAX_LINE, "HIF 配置超过大小限制")
    return data


def _check_files(root, files):
    _require(isinstance(files, dict) and {"menu.py", "exam.py"} <= files.keys() and "manifest.json" not in files)
    _require(len({key.casefold() for key in files}) == len(files))
    # Walk the actual tree. Never pass a path supplied by a manifest to open().
    found = set()
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            _require(not _DEVICE.fullmatch(path.name) and not path.name.endswith((" ", ".")) and
                     not re.search(r'[\x00-\x1f\\:*?"<>|]', path.name))
            if path.is_dir():
                _regular(path, directory=True)
                pending.append(path)
                continue
            _regular(path)
            key = path.relative_to(root).as_posix()
            if key == "manifest.json":
                continue
            _require(_matches(_SHA, files.get(key)) and _digest(path) == files[key], "HIF 策略包包含未登记或已变更的文件")
            found.add(key)
    _require(found == files.keys(), "HIF 策略包文件不完整")


@dataclass(frozen=True)
class HifPackage:
    package_id: str
    identity: str
    idol: str
    master: str
    menu_model: str
    exam: str
    allow_consult_discard: bool
    root: Path = field(repr=False)
    python: Path = field(repr=False)
    _python_sha: str = field(repr=False)

    def _open(self, role):
        # A saved identity or an instance constructed by another caller cannot authorize execution.
        checked = load_package(self.package_id, self.idol)
        _require(checked == self, "HIF 策略包或解释器已变化，请重新核对")
        return _Worker(checked, role)

    def open_menu(self):
        return self._open("menu")

    def open_exam(self):
        return self._open("exam")


def load_package(package_id: str, idol: str) -> HifPackage:
    """Resolve a local registry entry and verify its complete inventory, without executing it."""
    _require(_matches(_ID, package_id) and not _DEVICE.fullmatch(package_id), "HIF 策略包编号无效")
    _require(_matches(_IDOL, idol), "HIF 偶像卡片编号无效")
    try:
        config = _ROOT / "config"
        _regular(config, directory=True)
        registry = _object(_read(config / "hif-packages.json"))
        _require(registry.keys() == {"v", "packages"} and type(registry["v"]) is int and registry["v"] == 1
                 and isinstance(registry["packages"], dict), "HIF 本地登记格式不匹配")
        pin = registry["packages"].get(package_id)
        _require(isinstance(pin, dict) and pin.keys() == {"sha256", "python", "python_sha256"}
                 and _matches(_SHA, pin["sha256"]) and _matches(_SHA, pin["python_sha256"])
                 and isinstance(pin["python"], str), "未在本机登记该 HIF 策略包")
        python = Path(pin["python"])
        _require(python.is_absolute() and not str(python).startswith(("\\\\", "//"))
                 and re.fullmatch(r"python(?:3(?:\.\d+)?)?(?:\.exe)?", python.name, re.I), "HIF 解释器路径无效")
        _regular(python, private=False)
        _require(_digest(python) == pin["python_sha256"], "HIF 解释器与本机登记不符")
        root = _ROOT
        for part in (".local", "hif-packages", package_id):
            root /= part
            _regular(root, directory=True)
        raw = _read(root / "manifest.json")
        signature = hashlib.sha256(raw).hexdigest()
        _require(signature == pin["sha256"], "HIF 清单与本机登记不符")
        data = _object(raw)
        _require(data.keys() == _MANIFEST and data["id"] == package_id and data["idol"] == idol
                 and data["mode"] == "hif-normal", "HIF 策略包与所选偶像或模式不符")
        _require(all(type(data[k]) is int and data[k] == v for k, v in (("v", 1), ("exam_rules", 91), ("produce_rules", 2)))
                 and data["master"] == _MASTER, "HIF 接口、规则或主表版本不匹配")
        _require(_matches(_MODEL, data["menu"]) and _matches(_MODEL, data["exam"]) and type(data["consult_discard"]) is bool)
        _check_files(root, data["files"])
        return HifPackage(package_id, signature, idol, data["master"], data["menu"], data["exam"], data["consult_discard"],
                          root, python, pin["python_sha256"])
    except (OSError, TypeError, UnicodeError, RecursionError, json.JSONDecodeError, RuntimeError):
        raise ValueError("无法读取 HIF 本地登记或策略包，请检查安装目录和版本") from None


def _env(python):
    # Do not pass the launcher's credentials, Python search path or application settings.
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP", "USERPROFILE", "HOME", "LOCALAPPDATA", "APPDATA")
           if k in os.environ}
    paths = [python.parent]
    if os.name == "nt":
        paths.extend([python.parent / "Library/bin", Path(os.environ["SystemRoot"]) / "System32"])
    return dict(env, PATH=os.pathsep.join(map(str, paths)), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def _pump(process, requests, replies):
    """Read the hello, then perform exactly one write and one bounded read per request."""
    with process.stdin, process.stdout:
        try:
            while True:
                line = process.stdout.readline(_MAX_LINE + 1)
                _require(len(line) <= _MAX_LINE and line.endswith(b"\n"))
                replies.put(_object(line))
                request = requests.get()
                if request is None:
                    return
                process.stdin.write(request)
                process.stdin.flush()
        except (OSError, RecursionError, ValueError):
            replies.put(None)


def _shutdown(process, requests, replies, thread, grace):
    # Wake both ends if the host cancels between the open check and a write.
    replies.put(None)
    requests.put(None)
    try:
        if process.poll() is None:
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        if thread.ident is not None:
            thread.join(timeout=1)
        else:
            process.stdin.close()
            process.stdout.close()
    except (OSError, subprocess.TimeoutExpired):
        raise ValueError("HIF 本地推理进程未正常退出") from None


class _Worker:
    """A local JSONL channel. The deadline includes writing to a blocked child."""
    def __init__(self, package, role):
        self._lock = threading.Lock()
        self._requests, self._replies = queue.SimpleQueue(), queue.SimpleQueue()
        exam = role == "exam"
        flags = ["-I", "-B", "-X", "utf8", "-u"]
        if exam:
            flags.append("-S")
        command = [str(package.python), *flags, str(package.root / (role + ".py")), "--jsonl"]
        try:
            process = subprocess.Popen(command, cwd=package.root, env=_env(package.python),
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            raise ValueError("HIF 本地推理进程无法启动") from None
        thread = threading.Thread(target=_pump, args=(process, self._requests, self._replies), daemon=True)
        # Allow the native exam runtime to release its scratch directory on EOF.
        self.close = weakref.finalize(self, _shutdown, process, self._requests, self._replies, thread, 3 if exam else 0.5)
        try:
            thread.start()
            ready = self._receive(_START_TIMEOUT)
            expected = dict(ready=True, v=1, role=role, idol=package.idol, rules=91,
                            model=package.exam if exam else package.menu_model)
            if exam:
                expected.update(master=package.master, ps_rules=2, layout=27)
            _require(all(type(ready.get(k)) is type(v) and ready[k] == v for k, v in expected.items()),
                     "HIF 进程版本、偶像或接口握手不符")
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout):
        try:
            data = self._replies.get(timeout=timeout)
        except queue.Empty:
            raise ValueError("HIF 本地推理进程超时") from None
        if data is not None and "error" in data:
            # A package's own text can contain private input or local file names.
            code = data.get("code")
            if isinstance(code, str) and code in _ERRORS:
                raise ValueError(_ERRORS[code])
        _require(data is not None and "error" not in data, "HIF 本地推理进程未能返回有效结果")
        return data

    def send(self, request: dict) -> dict:
        with self._lock:
            _require(self.close.alive, "HIF 本地推理进程已关闭")
            try:
                _require(isinstance(request, dict), "HIF 请求应为对象")
                try:
                    raw = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
                except (TypeError, ValueError, RecursionError):
                    raise ValueError("HIF 请求无法编码") from None
                _require(len(raw) <= _MAX_LINE, "HIF 请求超过大小限制")
                self._requests.put(raw)
                return self._receive(_REQUEST_TIMEOUT)
            except BaseException:
                self.close()
                raise
