"""Startup RIS engine/data updates and offline task-time component selection."""

from __future__ import annotations

import io
import os
import re
import ssl
import gzip
import json
import math
import time
import uuid
import zlib
import shutil
import hashlib
import tempfile
import threading
import traceback
import subprocess
import http.client
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol
from pathlib import Path, PurePosixPath
from contextvars import ContextVar, copy_context
from dataclasses import replace, dataclass
from collections.abc import Mapping, Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

try:  # Repository/package imports and the installed agent/main.py entrypoint.
    from ..github_credentials import get_launch_token
except ImportError:
    from agent.github_credentials import get_launch_token

try:  # Repository imports and the installed agent entrypoint.
    from ..card_selection.model import ModelIntegrityError
    from ..card_selection.embedding import SHARED_UPGRADE_MARKER_SCHEMA, EmbeddingCardRecognizer
except ImportError:
    from agent.card_selection.model import ModelIntegrityError
    from agent.card_selection.embedding import SHARED_UPGRADE_MARKER_SCHEMA, EmbeddingCardRecognizer

from .config import PROJECT_ROOT, DEFAULT_BUNDLE_DIR
from .stages import StageCatalogError, ContestStageCatalog, ContestSeasonDefinition
from .adapter import (
    PROTOCOL_VERSION,
    OWN_SCORE_AGGREGATION,
    AdapterError,
    SubprocessArenaAdapter,
)
from .catalog import ArenaCatalogError, ArenaEntityCatalog
from .season_ui import ArenaSeasonUiSynchronizer
from ._ris_source import SourceBlob
from .badge_reference import BadgeReferenceError, BadgeReferenceGallery
from ._reader_resources import manifest_identity
from .component_builder import (
    ArenaComponentBuildError,
    parse_ris_csv_rows,
    build_runtime_component,
    missing_ris_source_paths,
)
from .github_rate_limit import GitHubRateLimit, GitHubRateLimitError
from .season_supplement import (
    STAGES_URL,
    MAX_STAGE_BYTES,
    SeasonView,
    build_view,
    _check_stages,
    save_supplement,
    released_58_rows,
    formal_58_effects,
    next_contest_rows,
)
from .p_item_text_component import (
    GitHubPItemTextSource,
    bind_reference,
    load_reference,
    choose_reference,
    read_p_item_rows,
    coverage_warnings,
    lost_reference_ids,
    bundle_reference_path,
    packaged_reference_path,
)
from .p_item_text_reference import reference_revision_number

REPOSITORY = "surisuririsu/gakumas-tools"
API_BASE = f"https://api.github.com/repos/{REPOSITORY}"
RAW_BASE = f"https://raw.githubusercontent.com/{REPOSITORY}"
DEFAULT_COMPONENT_ROOT = PROJECT_ROOT / ".local" / "runtime-data" / "arena-components"
HOST_P_ITEM_REFERENCE_RELATIVE_ROOT = (
    Path("resource")
    / "base"
    / "model"
    / "embedding"
    / "p_item_reference"
)
HOST_CARD_REFERENCE_RELATIVE_ROOT = (
    Path("resource")
    / "base"
    / "model"
    / "embedding"
    / "arena_badge_reference"
)
COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")
STATE_SCHEMA_VERSION = 1
COMPONENT_UPDATE_SCHEMA_VERSION = 1
MAX_API_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_SOURCE_FILE_BYTES = 32 * 1024 * 1024
MAX_SOURCE_TOTAL_BYTES = 64 * 1024 * 1024
MAX_SOURCE_FILES = 2000
MAX_PRODUCTION_DEPLOYMENTS = 100
PRODUCTION_DEPLOYMENT_PAGE_SIZE = 100
HTTP_ATTEMPTS = 3
FAILED_CHECK_RETRIES = 1
DEFAULT_UPDATE_TIMEOUT_SECONDS = 90.0
SEASON_FETCH_SECONDS = 5.0
DIRECTORY_MOVE_RETRY_DELAYS = (0.1, 0.3, 0.6)
SOURCE_PREFIXES = (
    "packages/gakumas-engine/",
    "packages/gakumas-data/",
)
REQUIRED_SOURCE_PATHS = {
    "LICENSE",
    "packages/gakumas-engine/package.json",
    "packages/gakumas-data/package.json",
}


class ArenaComponentError(RuntimeError):
    """Raised when no installed component can satisfy the selected arena season."""


class ArenaRecognitionPairError(ArenaComponentError):
    """The host galleries cannot be used together."""


class ArenaPItemCoverageError(ArenaComponentError):
    """Raised when engine P-item reachability and the host gallery disagree."""


class _UpdateTimeout(TimeoutError):
    _arena_component_retry_exhausted = True


class _UpdateBudget:
    def __init__(self, timeout: float):
        self.timeout = timeout
        self.deadline = time.monotonic() + timeout
        self.remote: tuple[str | None, int | None] = (None, None)
        self.active: _BundleInfo | None = None
        self.packaged: _BundleInfo | None = None
        self.p_item_coverage_update_failed = False
        self.tree_query: Future[dict[str, int]] | None = None

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def check(self) -> float:
        remaining = self.remaining()
        if not remaining:
            raise _UpdateTimeout(f"RIS update exceeded its {self.timeout:g}-second deadline")
        return remaining


class _SourceTreeRequestError(ArenaComponentError):
    """A failed metadata request before any source file downloads."""


_UPDATE_BUDGET: ContextVar[_UpdateBudget | None] = ContextVar("ris_update_budget", default=None)
_DOWNLOAD_CANCELLED: ContextVar[threading.Event | None] = ContextVar("ris_download_cancelled", default=None)


def _check_update_budget() -> None:
    budget = _UPDATE_BUDGET.get()
    if budget is not None:
        budget.check()


def _check_request() -> None:
    _check_update_budget()
    cancelled = _DOWNLOAD_CANCELLED.get()
    if cancelled is not None and cancelled.is_set():
        raise ArenaComponentError("RIS source download batch cancelled")


def _limit_update_timeout(timeout: float) -> float:
    budget = _UPDATE_BUDGET.get()
    return min(timeout, budget.check()) if budget is not None else timeout


def _log_component_failure(stage: str, error: BaseException, **details: object) -> None:
    """Keep the original chain in the existing detailed log, away from the GUI."""

    try:
        from agent.utils import logger

        context = json.dumps(details, ensure_ascii=False, default=str)
        chain = "".join(traceback.format_exception(error))
        logger.bind(ui_visible=False).error(f"RIS_COMPONENT_FAILURE stage={stage} details={context}\n{chain}")
    except Exception as logging_error:
        error.add_note(f"Component diagnostic logging failed: {logging_error!r}")


def _recoverable_component_failure(error: Exception) -> bool:
    """Retry I/O failures, never unsupported or contradictory catalog semantics."""

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(current, "_arena_component_retry_exhausted", False):
            return False
        if isinstance(current, ArenaPItemCoverageError):
            return False
        if isinstance(current, urllib.error.HTTPError):
            return current.code >= 500 or current.code in {408, 429}
        if isinstance(current, (OSError, EOFError, zlib.error, subprocess.TimeoutExpired, http.client.IncompleteRead, http.client.RemoteDisconnected)):
            return True
        current = current.__cause__
    return False


_GITHUB_RATE_LIMIT = GitHubRateLimit(
    PROJECT_ROOT / ".local/runtime-data/github-api-rate-limit.json",
    on_error=lambda error: _log_component_failure("github_cooldown_state", error),
)
# One active-profile credential per Agent launch; this budget is independent
# of the anonymous IP cooldown, like the desktop's authenticated request gate.
_AUTHENTICATED_GITHUB_RATE_LIMIT = GitHubRateLimit(None)


def _is_github_api_url(url: str) -> bool:
    target = urllib.parse.urlsplit(url)
    return (target.scheme == "https" and target.hostname == "api.github.com"
            and target.port in (None, 443) and target.username is None and target.password is None)


class _GitHubApiRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        if not _is_github_api_url(newurl):
            if fp is not None:
                fp.close()
            raise urllib.error.HTTPError(request.full_url, code, "GitHub API redirected outside its origin", headers, None)
        redirected = super().redirect_request(request, fp, code, msg, headers, newurl)
        if redirected is not None:
            redirected.add_unredirected_header("Authorization", request.get_header("Authorization"))
        return redirected


def _log_component_update_notice(message: str, *, recovered: bool = False) -> None:
    """Show a concise update outcome even when arena diagnostics are hidden."""

    from agent.utils import logger

    visible_logger = logger.bind(ui_visible=True)
    if recovered:
        visible_logger.info(message)
    else:
        visible_logger.warning(message)


def _component_failure_summary(error: BaseException, status: str) -> str:
    """Describe observed failures without guessing a proxy or server cause."""

    pending = [error]
    errors: list[BaseException] = []
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        errors.append(current)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if isinstance(current, urllib.error.URLError) and isinstance(current.reason, BaseException):
            pending.append(current.reason)

    phase = {
        "check_failed_using_active": "版本查询",
        "catalog_check_failed_using_active": "场地目录读取",
        "local_check_failed_using_active": "本地资源检查",
    }.get(status, "资源更新")
    stage = next((getattr(item, "_arena_component_stage", None) for item in errors
                  if getattr(item, "_arena_component_stage", None)), None)
    phase = {
        "materialize_source": "资源下载", "build": "组件构建",
        "validate_candidate": "组件校验", "validate_installed": "组件校验", "cached_validation": "组件校验",
        "create_temporary_directory": "本地文件准备", "promote": "本地文件更新",
        "activate": "本地组件启用", "cleanup": "临时文件清理",
    }.get(stage, phase)

    if any(isinstance(item, ssl.SSLCertVerificationError) for item in errors):
        reason = "连接证书校验失败，请检查系统时间及网络配置"
    elif any(isinstance(item, (gzip.BadGzipFile, EOFError, zlib.error, http.client.IncompleteRead)) for item in errors):
        reason = "下载内容不完整或损坏"
    elif any(isinstance(item, (ssl.SSLError, ConnectionError, http.client.RemoteDisconnected)) for item in errors):
        reason = "网络连接中断；请检查网络，使用代理时可尝试更换节点"
    elif any(isinstance(item, (TimeoutError, subprocess.TimeoutExpired)) for item in errors):
        reason = "等待超时"
    elif http_error := next((item for item in errors if isinstance(item, urllib.error.HTTPError)), None):
        reason = ("GitHub 令牌无效或已过期，请在客户端更新设置中修改后重启"
                  if http_error.code == 401 and _is_github_api_url(http_error.url)
                  else f"服务器返回错误（HTTP {http_error.code}）")
    elif any(isinstance(item, urllib.error.URLError) for item in errors):
        reason = "无法连接下载服务，请检查网络"
    elif any(isinstance(item, PermissionError) for item in errors):
        reason = "文件无法写入或替换，可能被占用或缺少权限"
    else:
        reason = "详细原因已保留在日志中"
    return f"{phase}失败：{reason}"


def _promote_component_directory(source: Path, destination: Path) -> None:
    """Retry only a failed Windows move, without rebuilding a validated bundle."""

    for attempt in range(len(DIRECTORY_MOVE_RETRY_DELAYS) + 1):
        if destination.exists():
            raise FileExistsError(f"component destination already exists: {destination}")
        _check_update_budget()
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if destination.exists():
                raise FileExistsError(f"component destination already exists: {destination}") from error
            if (
                getattr(error, "winerror", None) not in {5, 32, 33}
                or attempt == len(DIRECTORY_MOVE_RETRY_DELAYS)
            ):
                error._arena_component_retry_exhausted = True
                error.add_note(f"Directory move stopped after {attempt + 1} attempt(s); do not rebuild to renew this budget")
                raise
            delay = DIRECTORY_MOVE_RETRY_DELAYS[attempt]
            _log_component_failure(
                "promote_retry", error, source=source, destination=destination,
                failed_attempt=attempt + 1, delay_seconds=delay,
            )
            time.sleep(_limit_update_timeout(delay))


def _resolve_host_p_item_reference_root() -> Path:
    """Resolve the fixed gallery in source-tree or installed Maa layout."""

    candidates = (
        PROJECT_ROOT / "assets" / HOST_P_ITEM_REFERENCE_RELATIVE_ROOT,
        PROJECT_ROOT / HOST_P_ITEM_REFERENCE_RELATIVE_ROOT,
    )
    return next(
        (
            candidate
            for candidate in candidates
            if (candidate / "manifest.json").is_file()
        ),
        candidates[0],
    )


def _resolve_host_card_reference_root() -> Path:
    """Resolve the fixed card gallery in source-tree or installed Maa layout."""

    candidates = (
        PROJECT_ROOT / "assets" / HOST_CARD_REFERENCE_RELATIVE_ROOT,
        PROJECT_ROOT / HOST_CARD_REFERENCE_RELATIVE_ROOT,
    )
    return next(
        (
            candidate
            for candidate in candidates
            if (candidate / "manifest.json").is_file()
        ),
        candidates[0],
    )


class ArenaUpstreamSource(Protocol):
    def discover_production_commit(self) -> str: ...

    def fetch_stage_rows(self, commit: str) -> object: ...

    def materialize_source(self, commit: str, destination: Path) -> None: ...


@dataclass(frozen=True)
class ArenaComponentResolution:
    bundle_dir: Path
    season: ContestSeasonDefinition
    commit: str
    remote_commit: str | None
    remote_latest_season: int | None
    status: str
    update_activated: bool
    warnings: tuple[str, ...] = ()
    season_view: SeasonView | None = None
    season_cached: bool = False
    formal_season: int | None = None


@dataclass(frozen=True)
class _BundleInfo:
    path: Path
    commit: str
    catalog: ContestStageCatalog
    latest_season: int
    host_revision: str | None = None
    reference_warnings: tuple[str, ...] = ()
    text_revision: str | None = None
    # The active pointer must always reference the original, immutable directory.
    formal_view: SeasonView | None = None


@dataclass(frozen=True)
class _CheckOutcome:
    bundle: _BundleInfo
    remote_commit: str | None
    remote_latest_season: int | None
    status: str
    update_activated: bool
    warnings: tuple[str, ...]
    p_item_coverage_update_failed: bool = False
    failure: Exception | None = None
    view: SeasonView | None = None
    season_cached: bool = False
    formal_season: int | None = None
    pending_packaged: _BundleInfo | None = None
    packaged_fallback: _CheckOutcome | None = None


@dataclass(frozen=True)
class _SourceManifest:
    commit: str
    sizes: dict[str, int]
    blobs: dict[str, SourceBlob]


class GitHubProductionSource:
    """Read immutable RIS files selected by its latest successful deployment."""

    def __init__(
        self,
        *,
        check_timeout_seconds: float = 5.0,
        download_timeout_seconds: float = 15.0,
        download_workers: int = 8,
    ) -> None:
        if check_timeout_seconds <= 0 or download_timeout_seconds <= 0:
            raise ValueError("network timeouts must be positive")
        if not 1 <= download_workers <= 16:
            raise ValueError("download_workers must be from 1 to 16")
        self.check_timeout_seconds = check_timeout_seconds
        self.download_timeout_seconds = download_timeout_seconds
        self.download_workers = download_workers
        # Immutable query results only; no partial downloads survive a retry.
        self._tree_reference: tuple[str, str] | None = None
        self._source_manifest: _SourceManifest | None = None
        self._stage_source: tuple[str, bytes] | None = None
        self._p_item_source: tuple[str, bytes] | None = None

    @staticmethod
    def _request_once(url: str, *, timeout: float, maximum: int, optional_api: bool = False) -> bytes | None:
        is_api = _is_github_api_url(url)
        token = get_launch_token() if is_api else ""
        rate_limit = _AUTHENTICATED_GITHUB_RATE_LIMIT if token else _GITHUB_RATE_LIMIT
        if is_api:
            try:
                rate_limit.check()
            except GitHubRateLimitError:
                if optional_api:
                    return None  # no request spent, use the normal attempt
                raise
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "Gakumas-Helper-arena-component-updater",
                "X-GitHub-Api-Version": "2022-11-28",
                **({"Accept-Encoding": "gzip"} if is_api else {}),
            },
        )
        open_request = urllib.request.urlopen
        if token:
            request.add_unredirected_header("Authorization", f"Bearer {token}")
            open_request = urllib.request.build_opener(_GitHubApiRedirectHandler()).open
        try:
            with open_request(request, timeout=_limit_update_timeout(timeout)) as response:
                if isinstance(response, http.client.HTTPResponse) and (_UPDATE_BUDGET.get() is not None or _DOWNLOAD_CANCELLED.get() is not None):
                    received = bytearray()
                    while len(received) <= maximum:
                        _check_request()
                        chunk = response.read1(min(64 * 1024, maximum + 1 - len(received)))
                        if not chunk:
                            if response.length:
                                raise http.client.IncompleteRead(bytes(received), response.length)
                            break
                        received.extend(chunk)
                    data = bytes(received)
                else:
                    data = response.read(maximum + 1)
                if len(data) > maximum:
                    raise ArenaComponentError(f"RIS response exceeds the accepted size: {url}")
                if is_api and response.headers.get("Content-Encoding", "").strip().lower() == "gzip":
                    # Bound both transferred and decoded bytes.
                    with gzip.GzipFile(fileobj=io.BytesIO(data)) as decoded:
                        data = decoded.read(maximum + 1)
        except urllib.error.HTTPError as error:
            if is_api and error.code in (403, 429):
                try:
                    try:
                        data = error.read(8192)
                        if error.headers.get("Content-Encoding", "").strip().lower() == "gzip":
                            with gzip.GzipFile(fileobj=io.BytesIO(data)) as decoded:
                                data = decoded.read(8192)
                        body = data.decode("utf-8", errors="replace")
                    except (OSError, EOFError, zlib.error, http.client.HTTPException):
                        body = ""
                    _check_update_budget()
                    rate_limit.reject(error.code, error.headers, f"{error.reason} {body}")
                finally:
                    error.close()
            elif token:
                error.close()
            raise
        _check_request()
        if len(data) > maximum:
            raise ArenaComponentError(f"RIS response exceeds the accepted size: {url}")
        return data

    @staticmethod
    def _request_bytes(url: str, *, timeout: float, maximum: int, blob: SourceBlob | None = None) -> bytes:
        last_error: Exception | None = None
        cancelled = _DOWNLOAD_CANCELLED.get()
        for attempt in range(1, HTTP_ATTEMPTS + 1):
            _check_request()
            # The optional API call replaces the middle attempt. Reserve room
            # for the Base64 envelope and keep the last attempt on the raw host.
            alternate = attempt == 2 and blob is not None and blob.size <= MAX_API_RESPONSE_BYTES // 2
            try:
                if alternate:
                    payload = GitHubProductionSource._request_once(
                        f"{API_BASE}/git/blobs/{blob.oid}", timeout=timeout, maximum=MAX_API_RESPONSE_BYTES, optional_api=True,
                    )
                    if payload is not None:
                        return blob.from_api(payload)
                    alternate = False
                data = GitHubProductionSource._request_once(url, timeout=timeout, maximum=maximum)
                assert data is not None
                if blob is not None and not blob.matches(data):
                    raise ValueError("RIS source contents differ from the production tree")
                return data
            except _UpdateTimeout:
                raise
            except urllib.error.HTTPError as error:
                last_error = error
                # An unindexed 404 is the legacy JSON-to-CSV probe. A pinned
                # file may still be available through the Git object endpoint.
                missing_blob = error.code == 404 and blob is not None
                if not alternate and not missing_blob and error.code < 500 and error.code not in {408, 429}:
                    break
            except (GitHubRateLimitError, ArenaComponentError) as error:
                if not alternate:
                    raise
                last_error = error
            except (ValueError, RecursionError) as error:
                if blob is None:
                    raise
                last_error = error
            except (OSError, EOFError, zlib.error, urllib.error.URLError, http.client.IncompleteRead, http.client.RemoteDisconnected) as error:
                last_error = error
            _check_request()
            if attempt < HTTP_ATTEMPTS:
                delay = _limit_update_timeout(0.25 * attempt)
                if cancelled is None:
                    time.sleep(delay)
                else:
                    cancelled.wait(delay)
        failure = ArenaComponentError(
            f"RIS request failed after {attempt} attempt(s): {url}: {last_error}"
        )
        if blob is not None and attempt == HTTP_ATTEMPTS:
            failure._arena_component_retry_exhausted = True
        raise failure from last_error

    @classmethod
    def _request_json(cls, url: str, *, timeout: float) -> object:
        data = cls._request_bytes(url, timeout=timeout, maximum=MAX_API_RESPONSE_BYTES)
        try:
            return json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ArenaComponentError(f"RIS response is not valid JSON: {url}") from error

    def discover_production_commit(self) -> str:
        seen: set[int] = set()
        for page in range(1, MAX_PRODUCTION_DEPLOYMENTS // PRODUCTION_DEPLOYMENT_PAGE_SIZE + 1):
            deployments = self._request_json(
                f"{API_BASE}/deployments?environment=production&per_page={PRODUCTION_DEPLOYMENT_PAGE_SIZE}&page={page}",
                timeout=self.check_timeout_seconds,
            )
            commit = self._successful_deployment_on_page(deployments, seen)
            if commit is not None:
                return commit
            if len(deployments) < PRODUCTION_DEPLOYMENT_PAGE_SIZE:
                break
        raise ArenaComponentError("RIS has no successful production deployment in the checked window")

    def _successful_deployment_on_page(self, deployments: object, seen: set[int]) -> str | None:
        if not isinstance(deployments, list):
            raise ArenaComponentError("RIS production deployment response is invalid")
        production_deployments = sorted(
            (
                deployment
                for deployment in deployments
                if isinstance(deployment, Mapping)
                and deployment.get("environment") == "production"
                and isinstance(deployment.get("id"), int)
                and not isinstance(deployment.get("id"), bool)
            ),
            key=lambda deployment: int(deployment["id"]),
            reverse=True,
        )
        for deployment in production_deployments:
            deployment_id = deployment.get("id")
            commit = deployment.get("sha")
            if (
                isinstance(deployment_id, bool)
                or not isinstance(deployment_id, int)
                or not isinstance(commit, str)
                or COMMIT_PATTERN.fullmatch(commit) is None
                or deployment_id in seen
            ):
                continue
            seen.add(deployment_id)
            statuses = self._request_json(
                f"{API_BASE}/deployments/{deployment_id}/statuses?per_page=1",
                timeout=self.check_timeout_seconds,
            )
            valid_statuses = (
                [
                    status
                    for status in statuses
                    if isinstance(status, Mapping)
                    and isinstance(status.get("id"), int)
                    and not isinstance(status.get("id"), bool)
                ]
                if isinstance(statuses, list)
                else []
            )
            latest_status = max(
                valid_statuses,
                key=lambda status: int(status["id"]),
                default=None,
            )
            if isinstance(latest_status, Mapping) and latest_status.get("state") == "success":
                return commit
        return None

    def _fetch_catalog_rows(self, commit: str, name: str, cache_name: str) -> object:
        _validate_commit(commit)
        json_path = f"packages/gakumas-data/json/{name}.json"
        csv_path = f"packages/gakumas-data/csv/{name}.csv"
        cached = getattr(self, cache_name)
        path = getattr(self, cache_name + "_path", json_path)
        manifest = self._source_manifest
        sizes = manifest.sizes if manifest is not None and manifest.commit == commit else {}
        if cached is not None and cached[0] == commit:
            data = cached[1]
        elif json_path in sizes or csv_path in sizes:
            path = json_path if json_path in sizes else csv_path
            if sizes[path] > MAX_API_RESPONSE_BYTES:
                raise ArenaComponentError(f"RIS catalog exceeds the accepted size: {path}")
            data = self._source_bytes(commit, path, maximum=MAX_API_RESPONSE_BYTES)
        else:
            path = json_path
            try:
                data = self._request_bytes(
                    f"{RAW_BASE}/{commit}/{path}",
                    timeout=self.download_timeout_seconds, maximum=MAX_API_RESPONSE_BYTES,
                )
            except (ArenaComponentError, urllib.error.HTTPError) as error:
                cause: BaseException | None = error
                seen: set[int] = set()
                while cause is not None and id(cause) not in seen:
                    if isinstance(cause, urllib.error.HTTPError) and cause.code == 404:
                        break
                    seen.add(id(cause))
                    cause = cause.__cause__
                else:
                    raise
                path = csv_path
                data = self._request_bytes(
                    f"{RAW_BASE}/{commit}/{path}",
                    timeout=self.download_timeout_seconds, maximum=MAX_API_RESPONSE_BYTES,
                )
        try:
            rows = parse_ris_csv_rows(data) if path == csv_path else json.loads(data.decode("utf-8"))
            setattr(self, cache_name, (commit, data))
            setattr(self, cache_name + "_path", path)
            return rows
        except (UnicodeDecodeError, json.JSONDecodeError, ArenaComponentBuildError) as error:
            kind = "CSV" if path == csv_path else "JSON"
            raise ArenaComponentError(f"RIS response is not valid {kind}: {path}") from error

    def fetch_stage_rows(self, commit: str) -> object:
        return self._fetch_catalog_rows(commit, "stages", "_stage_source")

    def fetch_p_item_rows(self, commit: str) -> object:
        return self._fetch_catalog_rows(commit, "p_items", "_p_item_source")

    def prepare_catalog(self, commit: str, budget: _UpdateBudget) -> None:
        """Start the required cold-install lookup once, without starving the catalog."""
        if self._source_manifest is not None and self._source_manifest.commit == commit:
            return
        pending: Future[dict[str, int]] = Future()

        def lookup() -> None:
            try:
                pending.set_result(self._source_file_sizes(commit))
            except Exception as error:
                pending.set_exception(error)

        thread = threading.Thread(target=copy_context().run, args=(lookup,), name="RIS file tree", daemon=True)
        thread.start()
        budget.tree_query = pending
        # Usually the tree arrives first and both catalogs are local. For a slow or
        # failed lookup, keep the existing direct catalog path and its season proof.
        wait((pending,), timeout=min(self.check_timeout_seconds, budget.check() / 2))

    def _source_file_sizes(self, commit: str) -> dict[str, int]:
        if self._source_manifest is not None and self._source_manifest.commit == commit:
            return self._source_manifest.sizes
        if self._tree_reference is not None and self._tree_reference[0] == commit:
            tree_sha = self._tree_reference[1]
        else:
            git_commit = self._request_json(
                f"{API_BASE}/git/commits/{commit}",
                timeout=self.download_timeout_seconds,
            )
            tree = git_commit.get("tree") if isinstance(git_commit, Mapping) else None
            tree_sha = tree.get("sha") if isinstance(tree, Mapping) else None
            if not isinstance(tree_sha, str) or COMMIT_PATTERN.fullmatch(tree_sha) is None:
                raise ArenaComponentError("RIS production commit does not expose a valid source tree")
            self._tree_reference = (commit, tree_sha)
        tree_payload = self._request_json(
            f"{API_BASE}/git/trees/{tree_sha}?recursive=1",
            timeout=self.download_timeout_seconds,
        )
        if not isinstance(tree_payload, Mapping) or tree_payload.get("truncated") is True:
            raise ArenaComponentError("RIS source tree is unavailable or truncated")
        entries = tree_payload.get("tree")
        if not isinstance(entries, list):
            raise ArenaComponentError("RIS source tree entries are invalid")

        files: dict[str, int] = {}
        blobs: dict[str, SourceBlob] = {}
        for entry in entries:
            if not isinstance(entry, Mapping) or entry.get("type") != "blob":
                continue
            path = entry.get("path")
            size = entry.get("size")
            if not isinstance(path, str):
                continue
            if path != "LICENSE" and not path.startswith(SOURCE_PREFIXES):
                continue
            relative = _safe_source_relative_path(path)
            if relative.suffix.casefold() in {".md", ".markdown", ".rst"} or relative.name.casefold() == "readme":
                continue
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ArenaComponentError(f"RIS source file size is invalid: {path}")
            if size > MAX_SOURCE_FILE_BYTES:
                raise ArenaComponentError(f"RIS source file is unexpectedly large: {path}")
            key = relative.as_posix()
            files[key] = size
            oid = entry.get("sha")
            if isinstance(oid, str) and COMMIT_PATTERN.fullmatch(oid):
                blobs[key] = SourceBlob(oid, size)
        unique_paths = tuple(files)
        if len(unique_paths) > MAX_SOURCE_FILES:
            raise ArenaComponentError("RIS source tree contains too many runtime package files")
        if sum(files.values()) > MAX_SOURCE_TOTAL_BYTES:
            raise ArenaComponentError("RIS runtime package source exceeds the accepted total size")
        missing = missing_ris_source_paths(unique_paths)
        if missing:
            raise ArenaComponentError(f"RIS source tree is missing required files: {sorted(missing)}")
        self._source_manifest = _SourceManifest(commit, files, blobs)
        return files

    def materialize_source(self, commit: str, destination: Path) -> None:
        _validate_commit(commit)
        if destination.exists() and any(destination.iterdir()):
            raise ArenaComponentError(f"RIS source destination must be absent or empty: {destination}")
        budget = _UPDATE_BUDGET.get()
        try:
            if budget is not None and budget.tree_query is not None:
                query, budget.tree_query = budget.tree_query, None
                files = query.result(timeout=budget.check())
                budget.check()
            else:
                files = self._source_file_sizes(commit)
        except Exception as error:
            raise _SourceTreeRequestError(f"RIS source tree could not be read: {error}") from error
        destination.mkdir(parents=True, exist_ok=True)
        destination_root = destination.resolve()
        executor = ThreadPoolExecutor(max_workers=self.download_workers)
        cancelled = threading.Event()
        token = _DOWNLOAD_CANCELLED.set(cancelled)
        pending_paths = iter(files)
        futures = {}
        first_failure: Exception | None = None
        failure_lock = threading.Lock()

        def download(path: str) -> bytes:
            nonlocal first_failure
            if cancelled.is_set():
                raise ArenaComponentError("RIS source download batch cancelled")
            try:
                return self._download_source_file(commit, path, files[path])
            except Exception as error:
                with failure_lock:
                    if not cancelled.is_set():
                        first_failure = error
                        cancelled.set()
                raise

        def submit_next(count: int) -> None:
            for _ in range(count):
                if cancelled.is_set():
                    return
                path = next(pending_paths, None)
                if path is None:
                    return
                _check_update_budget()
                future = executor.submit(copy_context().run, download, path)
                futures[future] = path

        try:
            submit_next(self.download_workers)
            while futures:
                finished, _ = wait(futures, timeout=budget.remaining() if budget is not None else None,
                                   return_when=FIRST_COMPLETED)
                _check_update_budget()
                if first_failure is not None:
                    raise first_failure
                results = [(futures.pop(future), future.result()) for future in finished]
                for path, data in results:
                    target = destination.joinpath(*PurePosixPath(path).parts).resolve(strict=False)
                    try:
                        target.relative_to(destination_root)
                    except ValueError as error:
                        raise ArenaComponentError(
                            f"unsafe RIS source target escaped the candidate root: {path!r}"
                        ) from error
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                submit_next(len(results))
        except Exception:
            cancelled.set()
            shutil.rmtree(destination, ignore_errors=True)
            raise
        finally:
            cancelled.set()
            executor.shutdown(wait=False, cancel_futures=True)
            _DOWNLOAD_CANCELLED.reset(token)

    def _source_bytes(self, commit: str, path: str, *, maximum: int) -> bytes:
        _check_request()
        manifest = self._source_manifest
        blob = manifest.blobs.get(path) if manifest is not None and manifest.commit == commit else None
        budget = _UPDATE_BUDGET.get()
        if blob is not None and budget is not None:
            roots = dict.fromkeys(info.path for info in (budget.active, budget.packaged) if info is not None)
            local = blob.local_bytes(path, roots, limit=maximum)
            if local is not None:
                return local
        encoded_path = urllib.parse.quote(path, safe="/")
        return self._request_bytes(
            f"{RAW_BASE}/{commit}/{encoded_path}",
            timeout=self.download_timeout_seconds, maximum=maximum, blob=blob,
        )

    def _download_source_file(self, commit: str, path: str, expected_size: int) -> bytes:
        if (
            path == getattr(self, "_stage_source_path", "packages/gakumas-data/json/stages.json")
            and self._stage_source is not None
            and self._stage_source[0] == commit
        ):
            data = self._stage_source[1]
        elif (path == getattr(self, "_p_item_source_path", "packages/gakumas-data/json/p_items.json")
              and self._p_item_source is not None and self._p_item_source[0] == commit):
            data = self._p_item_source[1]
        else:
            data = self._source_bytes(commit, path, maximum=MAX_SOURCE_FILE_BYTES)
        if len(data) != expected_size:
            raise ArenaComponentError(
                f"RIS source file size changed for immutable commit {commit[:12]}: {path}"
            )
        # A slow directory lookup may have let a direct catalog fetch finish first.
        # It still has to be the requested object before it can enter the build.
        manifest = self._source_manifest
        if manifest is not None and manifest.commit == commit:
            blob = manifest.blobs.get(path)
            if blob is not None and not blob.matches(data):
                raise ArenaComponentError(f"RIS source file differs from the production tree: {path}")
        return data


class ArenaComponentManager:
    """Cache successful checks and bound automatic recovery of failed updates."""

    def __init__(
        self,
        *,
        cache_root: Path = DEFAULT_COMPONENT_ROOT,
        source: ArenaUpstreamSource | None = None,
        host_revision: str | None = None,
        builder: Callable[..., None] = build_runtime_component,
        validator: Callable[[Path, str], _BundleInfo] | None = None,
        text_source: Any | None = None,
        text_reference_path: Path | None = None,
        update_timeout_seconds: float = DEFAULT_UPDATE_TIMEOUT_SECONDS,
        season_fetch: Callable[[], bytes] | None = None,
        include_packaged_seasons: bool = False,
    ) -> None:
        if not math.isfinite(update_timeout_seconds) or update_timeout_seconds <= 0:
            raise ValueError("update timeout must be finite and positive")
        self.update_timeout_seconds = update_timeout_seconds
        self.cache_root = cache_root.resolve()
        self.source = source or GitHubProductionSource()
        self.season_fetch = season_fetch
        self.include_packaged_seasons = include_packaged_seasons
        self.host_revision = host_revision or _detect_host_revision()
        self.builder = builder
        self._uses_default_validator = validator is None
        self.validator = validator or _validate_component_bundle
        self._manages_text = validator is None or text_source is not None or text_reference_path is not None
        self.text_source = text_source or GitHubPItemTextSource(
            GitHubProductionSource, cache_path=self.cache_root / "p-item-text-source.json",
            on_cache_error=lambda error: _log_component_failure("p_item_text_cache", error),
            check_deadline=_check_update_budget,
        )
        self.text_reference_path = text_reference_path or packaged_reference_path(PROJECT_ROOT)
        self._text_inputs: tuple[dict | None, dict | None, tuple[str, ...]] | None = None
        self._lock = threading.Lock()
        self._checks: dict[Path, _CheckOutcome] = {}
        self._task_lock = threading.Lock()
        self._task_local: tuple[Path, _CheckOutcome] | None = None
        self._refresh: threading.Thread | None = None
        self._validated_embedding_pair: tuple[Any, ...] | None = None

    def _validate_shared_card_embeddings(self) -> None:
        """Keep split host assets coherent before activation or local reuse."""
        roots = []
        manifests = []
        try:
            for folder in ("classify/card_embedding", "embedding/arena_card"):
                relative = Path("resource/base/model") / folder
                source, installed = PROJECT_ROOT / "assets" / relative, PROJECT_ROOT / relative
                root = source if source.exists() else installed
                roots.append(root)
                manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
                schema = manifest.get("schema_version") if isinstance(manifest, Mapping) else None
                if type(schema) is not int or schema not in {1, 2, SHARED_UPGRADE_MARKER_SCHEMA}:
                    raise ModelIntegrityError(f"embedding manifest schema is invalid in {folder}")
                manifests.append(manifest)
            split = [manifest for manifest in manifests if manifest["schema_version"] == SHARED_UPGRADE_MARKER_SCHEMA]
            hashes = {manifest["gallery"]["upgrade_marker_table_sha256"].upper() for manifest in split}
            if len(hashes) > 1:
                raise ModelIntegrityError("embedding manifests disagree on the shared upgrade-marker table")
            identity = tuple(manifest_identity(root, verify_pins=True) for root in roots)
            if any(value is None for value in identity):
                raise ModelIntegrityError("embedding gallery or shared upgrade-marker table disagrees with its manifest")
            if identity == self._validated_embedding_pair:
                return
            for root in roots:
                EmbeddingCardRecognizer.load(root)
            if identity != tuple(manifest_identity(root, verify_pins=True) for root in roots):
                raise ModelIntegrityError("embedding gallery pair changed during validation")
        except (OSError, AttributeError, KeyError, TypeError, ValueError, ModelIntegrityError) as error:
            self._validated_embedding_pair = None
            raise ArenaRecognitionPairError("host recognition gallery pairing is unavailable or invalid") from error
        self._validated_embedding_pair = identity

    def _prepare_text_inputs(self) -> tuple[dict | None, dict | None, tuple[str, ...]]:
        if self._text_inputs is None:
            warnings = []
            packaged = published = None
            for stage in ("packaged", "published"):
                try:
                    if stage == "packaged":
                        packaged = load_reference(self.text_reference_path)
                    else:
                        published = self.text_source.fetch_latest_reference()
                except Exception as error:
                    _check_update_budget()
                    _log_component_failure(f"p_item_text_{stage}", error)
                    warnings.append(
                        "P道具正文更新检查未完成，保留已有正文；不影响已支持的道具。"
                        if stage == "published" else "本地P道具正文资源无效，将尝试已有配套正文。"
                    )
            _check_update_budget()
            self._text_inputs = (packaged, published, tuple(warnings))
        return self._text_inputs

    def _select_text(self, rows: Sequence[Mapping], active: _BundleInfo) -> tuple[dict | None, tuple[str, ...]]:
        packaged, published, warnings = self._prepare_text_inputs()
        active_path = bundle_reference_path(active.path)
        active_reference = load_reference(active_path) if active_path is not None else None
        selected = active_reference
        for candidate, is_published in ((packaged, False), (published, True)):
            try:
                selected = choose_reference(
                    rows, active=selected,
                    packaged=None if is_published else candidate,
                    published=candidate if is_published else None,
                )
            except ValueError as error:
                _log_component_failure("p_item_text_revision", error)
                warnings += ("P道具正文更新的版本标记冲突，保留已验证正文。",)
        return selected, warnings

    def _refresh_text(
        self, active: _BundleInfo, *, packaged_reference: dict | None = None,
    ) -> tuple[_BundleInfo, tuple[str, ...], bool]:
        if not self._manages_text:
            return active, (), False
        rows = read_p_item_rows(active.path)
        if packaged_reference is None:
            reference, warnings = self._select_text(rows, active)
        else:
            active_path = bundle_reference_path(active.path)
            reference = choose_reference(
                rows, active=load_reference(active_path) if active_path is not None else None,
                packaged=packaged_reference, published=None,
            )
            warnings = ()
        _check_update_budget()
        if reference is None or reference["revision"] == active.text_revision:
            return active, warnings, False
        version_key = _component_version_key(active.commit, self.host_revision, reference["revision"])
        destination = self.cache_root / "versions" / version_key
        self.cache_root.mkdir(parents=True, exist_ok=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            with tempfile.TemporaryDirectory(prefix=".text-candidate-", dir=self.cache_root) as temporary:
                output = Path(temporary) / "bundle"

                def copy_file(source, target):
                    if Path(source).name in {"manifest.json", "p_item_detail_text.json"}:
                        return shutil.copy2(source, target)
                    try:
                        os.link(source, target)
                    except OSError:
                        shutil.copy2(source, target)
                    return target

                shutil.copytree(active.path, output, copy_function=copy_file)
                bind_reference(output, reference, host_revision=self.host_revision)
                self._validate_text_pair(output, active.commit)
                _check_update_budget()
                try:
                    _promote_component_directory(output, destination)
                except FileExistsError:
                    pass
        installed = self._validate_text_pair(destination, active.commit)
        if (installed.commit != active.commit or installed.host_revision != self.host_revision
                or installed.latest_season != active.latest_season
                or installed.text_revision != reference["revision"]
                or load_reference(destination / "p_item_detail_text.json") != reference):
            raise ArenaComponentError("cached P-item text pair revision mismatch")
        installed = replace(installed, reference_warnings=tuple(dict.fromkeys(
            installed.reference_warnings + coverage_warnings(destination, self.text_reference_path)
        )))
        return installed, warnings, True

    def _validate_text_pair(self, bundle: Path, commit: str) -> _BundleInfo:
        # A body-only refresh reuses an already selected engine; do not renew
        # the old engine's reverse-gallery update gate.
        if self._uses_default_validator:
            return _validate_component_bundle(bundle, commit, enforce_p_item_reverse_compatibility=False)
        return self.validator(bundle, commit)

    def _start_season_check(self, budget: _UpdateBudget) -> Future[bytes] | None:
        if self.season_fetch is None:
            return None
        result: Future[bytes] = Future()

        def fetch():
            try:
                # Separate from RIS discovery/retries. A late result can never publish a view.
                token = _UPDATE_BUDGET.set(_UpdateBudget(min(SEASON_FETCH_SECONDS, budget.check())))
                try:
                    result.set_result(self.season_fetch())
                finally:
                    _UPDATE_BUDGET.reset(token)
            except Exception as error:
                result.set_exception(error)

        threading.Thread(target=fetch, name="Arena season table", daemon=True).start()
        return result

    def _checked_outcome(self, baseline: Path, selection: str | int) -> _CheckOutcome:
        """Under the manager lock, check the fallback at most once and only for the missing season."""
        outcome = self._checks[baseline]
        packaged = outcome.pending_packaged
        if packaged is None or selection not in ("latest", packaged.latest_season):
            return outcome

        target = packaged.latest_season
        outcome = replace(outcome, pending_packaged=None)
        try:
            if packaged.host_revision not in (None, self.host_revision):
                raise ArenaComponentError("packaged RIS host revision is incompatible")
            warnings = self._packaged_reference_warnings(packaged, outcome.bundle)
            # Keep the failed update and its remote identity. Use the entire inspected
            # bundle and ordinary formal-season checks, without extending the older engine.
            fallback = self._with_packaged_season(replace(
                outcome, bundle=packaged, status="update_failed_using_packaged", update_activated=False,
                warnings=warnings + (
                    f"RIS 更新未成功，第 {target} 期使用随包组件 {packaged.commit[:12]}，保留原独立组件。",
                ),
            ))
            season = fallback.bundle.catalog.resolve(target)
            if fallback.formal_season != target or season.preview or formal_58_effects(season):
                raise ArenaComponentError(f"no validated formal rules for packaged season {target}")
            if fallback.view is None:
                # A packaged view already loaded its engine. Native rows need the same check.
                _check_stages(packaged.path, season, timeout=4.0)
        except Exception as error:
            # Failure of the optional bundle must leave previously supported requests usable.
            _log_component_failure("packaged_fallback", error, commit=packaged.commit)
        else:
            outcome = replace(outcome, packaged_fallback=fallback)
        self._checks[baseline] = outcome
        return outcome

    def _packaged_reference_warnings(self, packaged: _BundleInfo, active: _BundleInfo) -> tuple[str, ...]:
        """Check the shipped host pairing read-only, without publishing or refreshing anything."""
        warnings = (
            _validate_component_reference_coverage(packaged.path)
            if self._uses_default_validator else packaged.reference_warnings
        )
        if not self._manages_text:
            return warnings
        bound = bundle_reference_path(active.path)
        if bound is not None:
            reference = load_reference(bundle_reference_path(packaged.path) or self.text_reference_path)
            rows = read_p_item_rows(packaged.path)
            selected = choose_reference(rows, active=load_reference(bound), packaged=reference, published=None)
            if selected != reference:
                raise ArenaPItemCoverageError("packaged RIS would discard active P-item text bindings")
            self._retain_text_coverage(active, rows, reference)
        return warnings + coverage_warnings(packaged.path, self.text_reference_path)

    def _local_bundle(
        self, baseline: Path, active: _BundleInfo | None, packaged: _BundleInfo | None = None,
        *, validate_references: bool = True,
    ) -> _BundleInfo:
        # An independently updated S58 preview can survive a host update. Prefer
        # the complete shipped release without changing the active pointer.
        if (active is not None and self.include_packaged_seasons and active.latest_season == 58
                and all(s.preview for s in active.catalog.resolve(58).stages)):
            try:
                shipped = packaged or _inspect_bundle(baseline)
                current = shipped.catalog.resolve(58)
                if (shipped.host_revision in (None, self.host_revision) and not current.preview
                        and current.stage_ids == active.catalog.resolve(58).stage_ids):
                    warnings = self._packaged_reference_warnings(shipped, active)
                    return self._verify_formal_pair(replace(shipped, reference_warnings=warnings))
            except (ArenaComponentError, OSError, ValueError) as error:
                _log_component_failure("local_formal_pair", error, active_commit=active.commit)
        chosen = active or packaged or _inspect_bundle(baseline)
        if validate_references and self._uses_default_validator:
            warnings = _validate_component_reference_coverage(
                chosen.path, enforce_p_item_reverse_compatibility=False,
            )
            return replace(chosen, reference_warnings=warnings)
        return chosen

    def _retain_text_coverage(self, active: _BundleInfo, rows: Sequence[Mapping], reference: Mapping) -> None:
        lost = lost_reference_ids(active.path, self.text_reference_path, rows, reference)
        if lost:
            # Reject just this candidate. The current catalog with its own text
            # is still usable, unlike a proven incompatible image gallery.
            raise ArenaComponentError(f"RIS update would lose verified P-item text for {lost}")

    def _verify_formal_pair(self, candidate: _BundleInfo) -> _BundleInfo:
        """Probe a known translation before displacing a working engine and text pair."""
        if (self.include_packaged_seasons and 58 in candidate.catalog.seasons
                and formal_58_effects(candidate.catalog.resolve(58))):
            try:
                view = build_view(
                    candidate.path, self.cache_root, released_58_rows(), 58, timeout=4.0, packaged=True,
                )
            except Exception as error:
                raise ArenaComponentError("RIS cannot apply the verified season 58 rules") from error
            return replace(candidate, formal_view=view)
        return candidate

    def _with_packaged_season(self, outcome: _CheckOutcome) -> _CheckOutcome:
        """Select live game rules without changing any RIS identity or remote observation."""
        base = outcome.bundle
        if not self.include_packaged_seasons or base.latest_season < 57:
            return outcome
        season = base.catalog.resolve(58) if 58 in base.catalog.seasons else None
        needs_translation = season is not None and bool(formal_58_effects(season))
        if not needs_translation and (
            outcome.p_item_coverage_update_failed or (outcome.remote_latest_season or 0) > base.latest_season
        ):
            return outcome
        # A later preview may be selected explicitly but must not displace a formal season.
        formal = max((n for n in base.catalog.seasons if n >= 58 and not base.catalog.resolve(n).preview),
                     default=58)
        outcome = replace(outcome, formal_season=formal)
        if not needs_translation:
            if season is not None and not all(stage.preview for stage in season.stages):
                return outcome
            if 57 not in base.catalog.seasons or base.catalog.resolve(57).preview:
                return outcome
        try:
            view = base.formal_view or build_view(
                base.path, self.cache_root, released_58_rows(), 58, timeout=4.0, packaged=True,
            )
        except Exception as error:
            _log_component_failure("packaged_season", error, season=58)
            # Keep explicit historical replay available but never run "latest" on 57.
            return outcome
        return replace(outcome, bundle=replace(base, catalog=view.catalog, path=view.path), view=view)

    def _with_season_supplement(
        self, outcome: _CheckOutcome, pending: Future[bytes] | None, budget: _UpdateBudget, selection: str | int,
        *, cached_only: bool = False,
    ) -> _CheckOutcome:
        base = outcome.bundle
        if ((pending is None and not cached_only) or outcome.p_item_coverage_update_failed
                or (outcome.remote_latest_season or 0) > base.latest_season
                or base.catalog.resolve().preview or not budget.remaining()):
            return outcome
        number = base.catalog.resolve().season + 1
        if outcome.formal_season is not None and number <= outcome.formal_season:
            return outcome
        cache = self.cache_root / "unoeins-contest.csv"
        cached = cached_only
        try:
            if pending is not None and not cached_only:
                try:
                    # The backup HTTP deadline starts with the original update, not
                    # after it. Never hold up a newly published original season.
                    available = budget.remaining()
                    left = max(0.0, SEASON_FETCH_SECONDS - (budget.timeout - available))
                    if outcome.view is not None or (type(selection) is int and selection < base.latest_season):
                        left = 0.0
                    data = pending.result(timeout=min(available, left))
                except Exception as error:
                    _log_component_failure("season_source", error)
                    cached = True
            if cached:
                if not cache.is_file():
                    return outcome
                data = cache.read_bytes()
            rows = next_contest_rows(data, number)
            if not rows:
                return outcome
            # Stage parser work also counts towards the existing update deadline.
            prepared: Future[SeasonView] = Future()

            def prepare():
                try:
                    prepared.set_result(build_view(
                        base.path, self.cache_root, rows, number, timeout=min(4.0, budget.check()),
                    ))
                except Exception as error:
                    prepared.set_exception(error)

            threading.Thread(target=prepare, name="Arena contest stages", daemon=True).start()
            view = prepared.result(timeout=min(budget.remaining(), 5.0))
            budget.check()
            if not cached:
                try:
                    save_supplement(cache, rows)
                except OSError as error:
                    _log_component_failure("season_cache", error)
            # The production version, active pointer and remote season retain their RIS identities.
            return replace(
                outcome, bundle=replace(base, catalog=view.catalog, path=view.path), view=view,
                season_cached=cached,
                formal_season=(
                    number if outcome.formal_season and not cached and not view.season.preview
                    else outcome.formal_season
                ),
            )
        except Exception as error:
            _log_component_failure("season_supplement", error, season=number)
            return outcome

    def begin_task(self) -> None:
        """While borrowing a season, give RIS one chance to reclaim it at the next task."""
        with self._task_lock:
            if self._refresh is not None:
                # Never join an updater here. Keep the verified view while it is
                # running and consume the completed check on the next task.
                if not self._refresh.is_alive():
                    self._task_local = self._refresh = None
                return
            self._task_local = None
            with self._lock:
                self._checks = {
                    path: check for path, check in self._checks.items()
                    if check.view is None or not check.view.season.supplemental or check.failure is not None
                }

    def resolve_task(
        self, baseline_bundle: Path, selection: str | int, *, on_checked: Callable[[_BundleInfo], None] | None = None,
    ) -> ArenaComponentResolution:
        """Pin a local catalog for the entire task. Publish RIS updates to subsequent tasks."""
        baseline = baseline_bundle.resolve()
        with self._task_lock:
            if self._task_local is not None and self._task_local[0] == baseline:
                try:
                    return _resolve_selection(self._task_local[1], selection)
                except ArenaComponentError:
                    # A different, genuinely missing selection needs the completed update.
                    return self.resolve(baseline, selection)
            if baseline in self._checks:
                return self.resolve_local(baseline, selection)
            try:
                with self._lock:
                    self._validate_shared_card_embeddings()
                    packaged = self._prepare_packaged_refresh()
                    if packaged is not None:
                        self._bounded_check(baseline, _UpdateBudget(self.update_timeout_seconds), packaged=packaged)
                    active = self._local_bundle(baseline, self._load_active())
                    local = self._with_packaged_season(_CheckOutcome(
                        bundle=active, remote_commit=None, remote_latest_season=None,
                        status="local_pinned", update_activated=False, warnings=active.reference_warnings,
                    ))
                    if (self.season_fetch is not None and type(selection) is int
                            and selection == local.bundle.catalog.resolve().season + 1):
                        # Only an explicitly selected, locally missing season can
                        # borrow these rows. A cached preview must not advance daily.
                        local = self._with_season_supplement(
                            local, None, _UpdateBudget(self.update_timeout_seconds), selection, cached_only=True,
                        )
                    result = _resolve_selection(local, selection)
            except ArenaRecognitionPairError:
                raise
            except ArenaComponentError:
                # No valid local data for this request. Keep the ordinary
                # deadline, complete-bundle fallback and missing-season checks.
                return self.resolve(baseline, selection, announce_check=True)

            def refresh():
                try:
                    self.resolve(baseline, selection)
                    outcome = self._checks.get(baseline)
                    if on_checked is not None and outcome is not None and outcome.pending_packaged is None:
                        on_checked((outcome.packaged_fallback or outcome).bundle)
                except Exception as error:
                    _log_component_failure("background_refresh", error, component=baseline)

            self._task_local = (baseline, local)
            self._refresh = threading.Thread(target=refresh, name="Arena RIS refresh", daemon=True)
            try:
                self._refresh.start()
            except RuntimeError as error:
                self._refresh = None
                _log_component_failure("background_start", error, component=baseline)
            return result

    def reset_failed_checks(self) -> None:
        """Explicit maintenance reset; ordinary arena tasks never call this."""

        with self._lock:
            self._checks = {path: outcome for path, outcome in self._checks.items() if outcome.failure is None}

    def resolve_local(self, baseline_bundle: Path, selection: str | int) -> ArenaComponentResolution:
        """Reuse this process's outcome, including failures, without network I/O."""

        baseline = baseline_bundle.resolve()
        with self._lock:
            self._validate_shared_card_embeddings()
            if baseline in self._checks:
                outcome = self._checked_outcome(baseline, selection)
            else:
                info = self._local_bundle(baseline, self._load_active(), validate_references=False)
                outcome = _CheckOutcome(
                    bundle=info,
                    remote_commit=None,
                    remote_latest_season=None,
                    status="local_unchecked",
                    update_activated=False,
                    warnings=("RIS 尚未检查更新，使用本地资源；请核对期数。",),
                )
                outcome = self._with_packaged_season(outcome)
        return _resolve_selection(outcome, selection)

    def resolve(
        self,
        baseline_bundle: Path,
        selection: str | int,
        *,
        check_updates: bool = True,
        announce_check: bool = False,
    ) -> ArenaComponentResolution:
        baseline = baseline_bundle.resolve()
        if not check_updates:
            with self._lock:
                self._validate_shared_card_embeddings()
            info = _inspect_bundle(baseline)
            return _resolve_selection(
                _CheckOutcome(
                    bundle=info,
                    remote_commit=None,
                    remote_latest_season=None,
                    status="custom_bundle",
                    update_activated=False,
                    warnings=(),
                ),
                selection,
            )
        with self._lock:
            if baseline in self._checks:
                self._validate_shared_card_embeddings()
                outcome = self._checked_outcome(baseline, selection)
            else:
                started = time.monotonic()
                budget = _UpdateBudget(self.update_timeout_seconds)
                season_check = self._start_season_check(budget)
                if announce_check:
                    _log_component_update_notice("正在检查 RIS 竞技场资源；版本未变化时复用本地组件。", recovered=True)
                packaged = self._prepare_packaged_refresh()
                local_text = None
                if packaged is not None:
                    local_text = self._bounded_check(baseline, budget, packaged=packaged)
                outcome = self._bounded_check(baseline, budget)
                retried = False
                for attempt in range(FAILED_CHECK_RETRIES):
                    if outcome.failure is None or not _recoverable_component_failure(outcome.failure):
                        break
                    _log_component_update_notice(
                        f"RIS {_component_failure_summary(outcome.failure, outcome.status)}。\n"
                        f"正在重试（{attempt + 1}/{FAILED_CHECK_RETRIES}）；已用时 {time.monotonic() - started:.1f} 秒。"
                    )
                    retried = True
                    outcome = self._bounded_check(baseline, budget, previous=outcome)
                if local_text is not None:
                    outcome = replace(
                        outcome, update_activated=outcome.update_activated or local_text.update_activated,
                        warnings=tuple(dict.fromkeys(local_text.warnings + outcome.warnings)),
                    )
                outcome = self._with_packaged_season(outcome)
                outcome = self._with_season_supplement(outcome, season_check, budget, selection)
                packaged = budget.packaged
                if (self.include_packaged_seasons and outcome.failure is not None
                        and not outcome.p_item_coverage_update_failed and packaged is not None
                        and outcome.bundle.latest_season < packaged.latest_season == outcome.remote_latest_season):
                    outcome = replace(outcome, pending_packaged=packaged)
                self._checks[baseline] = outcome
                if outcome.failure is not None:
                    outcome = self._checked_outcome(baseline, selection)
                    limited = outcome.failure
                    seen_errors: set[int] = set()
                    while limited is not None and not isinstance(limited, GitHubRateLimitError):
                        if id(limited) in seen_errors:
                            limited = None
                            break
                        seen_errors.add(id(limited))
                        limited = limited.__cause__
                    prefix = "重试后仍未成功" if retried else "未成功"
                    selected_commit = outcome.bundle.commit
                    try:
                        selected_commit = _resolve_selection(outcome, selection).commit
                    except ArenaComponentError:
                        message = (
                            f"RIS 资源更新{prefix}，本地组件无法满足所选期数。"
                            "可选择已有期数；稍后重启客户端可重新检查。"
                        )
                    else:
                        message = (
                            f"RIS 资源更新{prefix}，本次继续使用本地组件 {selected_commit[:12]}。"
                            "资源可能不是最新，请核对使用期数；稍后重启客户端可再次检查更新。"
                        )
                    if limited is not None:
                        message = (
                            f"RIS 更新暂缓：{limited} 本地组件 {selected_commit[:12]} 保留，"
                            "请核对使用期数；到期后重启客户端可再次检查。"
                        )
                    else:
                        message += f"\n{_component_failure_summary(outcome.failure, outcome.status)}。"
                    message += f" 本次检查用时 {time.monotonic() - started:.1f} 秒。"
                    _log_component_update_notice(message)
                elif retried:
                    _log_component_update_notice(
                        f"RIS 资源重试成功，当前使用组件 {outcome.bundle.commit[:12]}。",
                        recovered=True,
                    )
                if announce_check and outcome.failure is None:
                    latest = outcome.bundle.catalog.resolve(outcome.bundle.latest_season)
                    action = "已更新" if outcome.update_activated else "已是当前生产版本"
                    _log_component_update_notice(
                        f"RIS 竞技场资源{action}，最新第 {latest.season} 期"
                        f"（{'预览' if latest.preview or latest.packaged else '正式'}）；检查用时 {time.monotonic() - started:.1f} 秒。"
                        + (_supplement_notice(outcome) if outcome.view else ""),
                        recovered=True,
                    )
        return _resolve_selection(outcome, selection)

    def _prepare_packaged_refresh(self) -> tuple[_BundleInfo, dict] | None:
        if not self._manages_text:
            return None
        active = self._load_active()
        if active is None:
            return None
        try:
            packaged = load_reference(self.text_reference_path)
        except (OSError, ValueError):
            return None  # The ordinary check already reports invalid bundled text.
        if active.text_revision is not None and (
            reference_revision_number(packaged["revision"]) <= reference_revision_number(active.text_revision)
        ):
            return None
        return active, packaged

    def _check_packaged_text(
        self, active: _BundleInfo, reference: dict, budget: _UpdateBudget,
    ) -> _CheckOutcome:
        # Activate the validated local text while the shared deadline still allows it.
        # A blocked production request cannot strand the previous text revision.
        self._verify_update_gallery(budget)
        budget.active = active
        try:
            refreshed, warnings, changed = self._refresh_text(active, packaged_reference=reference)
        except _UpdateTimeout:
            raise
        except Exception as error:
            _log_component_failure("p_item_text_refresh", error)
            return _CheckOutcome(
                bundle=active, remote_commit=None, remote_latest_season=None,
                status="local_unchecked", update_activated=False,
                warnings=("P道具正文更新未成功，继续使用已有配套正文。",),
            )
        return _CheckOutcome(
            bundle=refreshed, remote_commit=None, remote_latest_season=None,
            status="text_updated" if changed else "local_unchecked",
            update_activated=changed, warnings=warnings,
        )

    def _bounded_check(
        self, baseline: Path, budget: _UpdateBudget, *, previous: _CheckOutcome | None = None,
        packaged: tuple[_BundleInfo, dict] | None = None,
    ) -> _CheckOutcome:
        prepared: Future[_CheckOutcome] = Future()

        def prepare() -> None:
            try:
                budget.check()
                if packaged is None:
                    outcome = self._check_once(baseline, budget, previous=previous)
                else:
                    outcome = self._check_packaged_text(*packaged, budget)
                if outcome.update_activated:
                    self._verify_update_gallery(budget)
                prepared.set_result(outcome)
            except BaseException as error:
                prepared.set_exception(error)

        token = _UPDATE_BUDGET.set(budget)
        try:
            if budget.remaining():
                threading.Thread(target=copy_context().run, args=(prepare,),
                                 name="RIS component preparation", daemon=True).start()
                finished, _ = wait((prepared,), timeout=budget.remaining())
                if not finished:
                    raise _UpdateTimeout(f"RIS update exceeded its {budget.timeout:g}-second deadline")
            budget.check()
            outcome = prepared.result()
            if outcome.update_activated:
                # Only the waiting caller may publish a fully validated candidate.
                try:
                    self._activate(outcome.bundle, validate_gallery=False)
                except _UpdateTimeout:
                    raise
                except Exception as error:
                    _log_component_failure("activate", error, commit=outcome.bundle.commit)
                    error._arena_component_stage = "activate"
                    active = budget.active
                    assert active is not None
                    if outcome.status == "text_updated":
                        return replace(
                            outcome, bundle=active, status="current", update_activated=False,
                            warnings=outcome.warnings + ("P道具正文更新未成功，继续使用已有配套正文。",),
                        )
                    return replace(
                        outcome, bundle=active, status="update_failed_using_active", update_activated=False,
                        warnings=(f"RIS 竞技场组件启用失败，继续使用 {active.commit[:12]}：{error}",),
                        failure=error,
                    )
                budget.active = outcome.bundle
            return outcome
        except _UpdateTimeout as error:
            active = budget.active
            remote_commit, remote_latest_season = budget.remote
            _log_component_failure("update_deadline", error, active_commit=active.commit if active else None,
                                   remote_commit=remote_commit)
            if active is None:
                raise ArenaComponentError("RIS update timed out before a usable local component was verified") from error
            return _CheckOutcome(
                bundle=active, remote_commit=remote_commit, remote_latest_season=remote_latest_season,
                status="update_failed_using_active", update_activated=False,
                warnings=active.reference_warnings + (
                    f"RIS 更新超过 {budget.timeout:g} 秒，继续使用本地组件 {active.commit[:12]}。",
                ),
                p_item_coverage_update_failed=budget.p_item_coverage_update_failed,
                failure=error,
            )
        finally:
            _UPDATE_BUDGET.reset(token)

    def _verify_update_gallery(self, budget: _UpdateBudget) -> None:
        budget.check()
        try:
            self._validate_shared_card_embeddings()
        except ArenaRecognitionPairError:
            budget.active = None
            raise
        budget.check()

    def _check_once(
        self, baseline_bundle: Path, budget: _UpdateBudget, *, previous: _CheckOutcome | None = None,
    ) -> _CheckOutcome:
        active = self._load_active()
        try:
            baseline = _inspect_bundle(baseline_bundle)
            budget.packaged = baseline
        except ArenaComponentError as error:
            if active is None:
                raise
            _log_component_failure("inspect_baseline", error, component=baseline_bundle)
            self._verify_update_gallery(budget)
            budget.active = active
            return _CheckOutcome(
                bundle=active, remote_commit=None, remote_latest_season=None,
                status="local_check_failed_using_active", update_activated=False,
                warnings=("RIS 随包资源不可用，继续使用已启用的本地组件。",), failure=error,
            )
        active = self._local_bundle(baseline_bundle, active, baseline)
        self._verify_update_gallery(budget)
        budget.active = active
        warnings = list(active.reference_warnings)
        try:
            budget.check()
            remote_commit = (
                previous.remote_commit if previous is not None and previous.remote_commit is not None
                else self.source.discover_production_commit()
            )
            _check_update_budget()
            if budget.remote[0] != remote_commit:
                budget.remote = (remote_commit, active.latest_season if remote_commit == active.commit else None)
        except Exception as error:
            _log_component_failure("discover_production", error, active_commit=active.commit)
            warnings.append(f"RIS 生产版本检查失败，继续使用 {active.commit[:12]}：{error}")
            return _CheckOutcome(
                bundle=active,
                remote_commit=None,
                remote_latest_season=None,
                status="check_failed_using_active",
                update_activated=False,
                warnings=tuple(warnings),
                failure=error,
            )

        if remote_commit == active.commit:
            text_updated = False
            if self._manages_text:
                try:
                    active, text_warnings, text_updated = self._refresh_text(active)
                    warnings.extend(text_warnings)
                    warnings.extend(coverage_warnings(active.path, self.text_reference_path))
                except Exception as error:
                    _log_component_failure("p_item_text_refresh", error)
                    warnings.append("P道具正文更新未成功，继续使用已有配套正文。")
                for message in dict.fromkeys(warnings):
                    if message.startswith(("P道具正文", "本地P道具正文")):
                        _log_component_update_notice(message)
            return _CheckOutcome(
                bundle=active,
                remote_commit=remote_commit,
                remote_latest_season=active.latest_season,
                status="text_updated" if text_updated else "current",
                update_activated=text_updated,
                warnings=tuple(warnings),
            )

        try:
            if (
                previous is not None
                and previous.remote_commit == remote_commit
                and previous.remote_latest_season is not None
            ):
                remote_latest = previous.remote_latest_season
            else:
                if isinstance(self.source, GitHubProductionSource) and previous is None:
                    # A locally installed version must still work without any tree request.
                    prefix = _component_version_key(remote_commit, self.host_revision)
                    if not any((self.cache_root / "versions").glob(prefix + "*")):
                        self.source.prepare_catalog(remote_commit, budget)
                remote_catalog = ContestStageCatalog.from_rows(self.source.fetch_stage_rows(remote_commit))
                remote_latest = remote_catalog.resolve("latest").season
            _check_update_budget()
            budget.remote = (remote_commit, remote_latest)
        except Exception as error:
            _log_component_failure("fetch_stage_catalog", error, commit=remote_commit)
            warnings.append(
                f"RIS 生产版本 {remote_commit[:12]} 的场地目录读取失败，继续使用 {active.commit[:12]}：{error}"
            )
            return _CheckOutcome(
                bundle=active,
                remote_commit=remote_commit,
                remote_latest_season=None,
                status="catalog_check_failed_using_active",
                update_activated=False,
                warnings=tuple(warnings),
                failure=error,
            )

        try:
            text_reference = None
            text_warnings: tuple[str, ...] = ()
            if self._manages_text:
                rows = self.source.fetch_p_item_rows(remote_commit)
                budget.check()
                text_reference, text_warnings = self._select_text(rows, active)
                if text_reference is not None:
                    self._retain_text_coverage(active, rows, text_reference)
            installed = self._install(
                remote_commit, baseline_bundle, expected_latest_season=remote_latest,
                text_reference=text_reference, activate=False,
            )
            if text_reference is not None:
                actual = read_p_item_rows(installed.path)
                if actual != rows:
                    self._retain_text_coverage(active, actual, text_reference)
            installed = self._verify_formal_pair(installed)
            if self._manages_text:
                text_warnings += tuple(message for message in installed.reference_warnings
                                       if message.startswith("P道具正文"))
                for message in dict.fromkeys(text_warnings):
                    _log_component_update_notice(message)
        except Exception as error:
            p_item_coverage_update_failed = isinstance(
                error,
                ArenaPItemCoverageError,
            )
            budget.p_item_coverage_update_failed |= p_item_coverage_update_failed
            warnings.append(
                f"RIS 竞技场组件更新到 {remote_commit[:12]} 失败，继续使用 {active.commit[:12]}：{error}"
            )
            return _CheckOutcome(
                bundle=active,
                remote_commit=remote_commit,
                remote_latest_season=remote_latest,
                status="update_failed_using_active",
                update_activated=False,
                warnings=tuple(warnings),
                p_item_coverage_update_failed=p_item_coverage_update_failed,
                failure=error,
            )

        return _CheckOutcome(
            bundle=installed,
            remote_commit=remote_commit,
            remote_latest_season=remote_latest,
            status="updated",
            update_activated=True,
            warnings=tuple(dict.fromkeys(installed.reference_warnings + text_warnings)),
        )

    def _load_active(self) -> _BundleInfo | None:
        state_path = self.cache_root / "active.json"
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        commit = state.get("commit") if isinstance(state, Mapping) else None
        version_key = state.get("version_key") if isinstance(state, Mapping) else None
        text_revision = state.get("text_revision") if isinstance(state, Mapping) else None
        if (
            not isinstance(state, Mapping)
            or state.get("schema_version") != STATE_SCHEMA_VERSION
            or state.get("host_revision") != self.host_revision
            or not isinstance(commit, str)
            or COMMIT_PATTERN.fullmatch(commit) is None
            or not isinstance(version_key, str)
            or (text_revision is not None and not isinstance(text_revision, str))
        ):
            return None
        try:
            if version_key != _component_version_key(commit, self.host_revision, text_revision):
                return None
        except (ArenaComponentError, ValueError):
            return None
        candidate = self.cache_root / "versions" / version_key
        try:
            info = _inspect_bundle(candidate)
        except ArenaComponentError:
            return None
        if (info.commit != commit or info.host_revision != self.host_revision
                or info.text_revision != text_revision):
            return None
        return info

    def _install(
        self, commit: str, baseline_bundle: Path, *, expected_latest_season: int | None = None,
        text_reference: Mapping | None = None, activate: bool = True,
    ) -> _BundleInfo:
        versions = self.cache_root / "versions"
        text_revision = text_reference["revision"] if text_reference is not None else None
        version_key = _component_version_key(commit, self.host_revision, text_revision)
        destination = versions / version_key
        stage = "cached_validation"

        def validate_identity(info: _BundleInfo) -> None:
            if info.host_revision != self.host_revision:
                raise ArenaComponentError("component host revision is incompatible")
            if info.text_revision != text_revision:
                raise ArenaComponentError("component P-item text revision is incompatible")
            if text_reference is not None and load_reference(info.path / "p_item_detail_text.json") != text_reference:
                raise ArenaComponentError("component reused a P-item text revision with different content")
            if expected_latest_season is not None and info.latest_season != expected_latest_season:
                raise ArenaComponentError("component stage catalog differs from the immutable production catalog")

        try:
            _check_update_budget()
            if destination.exists():
                try:
                    installed = self.validator(destination, commit)
                except ArenaPItemCoverageError:
                    raise
                except Exception as error:
                    raise ArenaComponentError(
                        "cached component directory is invalid; the immutable version was not overwritten"
                    ) from error
                validate_identity(installed)
            else:
                stage = "create_temporary_directory"
                self.cache_root.mkdir(parents=True, exist_ok=True)
                versions.mkdir(parents=True, exist_ok=True)
                temporary = tempfile.TemporaryDirectory(prefix=".candidate-", dir=self.cache_root)
                primary_error: BaseException | None = None
                try:
                    source_root = Path(temporary.name) / "source"
                    output = Path(temporary.name) / "bundle"
                    stage = "materialize_source"
                    self.source.materialize_source(commit, source_root)
                    _check_update_budget()
                    stage = "build"
                    self.builder(
                        source_root, output, baseline_bundle,
                        upstream_commit=commit, host_revision=self.host_revision,
                    )
                    _check_update_budget()
                    if text_reference is not None:
                        bind_reference(output, text_reference, host_revision=self.host_revision)
                    stage = "validate_candidate"
                    candidate = self.validator(output, commit)
                    validate_identity(candidate)
                    if self._manages_text:
                        coverage_warnings(output, self.text_reference_path)
                    _check_update_budget()
                    stage = "promote"
                    try:
                        _promote_component_directory(output, destination)
                    except FileExistsError:
                        # A concurrent immutable version is validated below, never overwritten.
                        pass
                    stage = "validate_installed"
                    _check_update_budget()
                    installed = self.validator(destination, commit)
                    validate_identity(installed)
                except BaseException as error:
                    primary_error = error
                    budget = _UPDATE_BUDGET.get()
                    if budget is not None and isinstance(error, ArenaPItemCoverageError):
                        budget.p_item_coverage_update_failed = True
                    raise
                finally:
                    try:
                        temporary.cleanup()
                    except Exception as cleanup_error:
                        if primary_error is None:
                            stage = "cleanup"
                            raise
                        primary_error.add_note(f"Temporary cleanup also failed: {cleanup_error!r}")
                        _log_component_failure(
                            "cleanup_secondary", cleanup_error, commit=commit,
                            primary_stage=stage, temporary=temporary.name,
                        )
            if self._manages_text:
                installed = replace(installed, reference_warnings=tuple(dict.fromkeys(
                    installed.reference_warnings + coverage_warnings(destination, self.text_reference_path)
                )))
            _check_update_budget()
            if activate:
                stage = "activate"
                self._activate(installed)
            return installed
        except Exception as error:
            if stage == "materialize_source" and not isinstance(error, _SourceTreeRequestError):
                error._arena_component_retry_exhausted = True
            error._arena_component_stage = stage
            error.add_note(f"RIS component install stage={stage} commit={commit}")
            _log_component_failure(stage, error, commit=commit, destination=destination)
            raise

    def _activate(self, bundle: _BundleInfo, *, validate_gallery: bool = True) -> None:
        if validate_gallery:
            self._validate_shared_card_embeddings()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        state = {
            "schema_version": STATE_SCHEMA_VERSION,
            "commit": bundle.commit,
            "host_revision": self.host_revision,
            "version_key": _component_version_key(bundle.commit, self.host_revision, bundle.text_revision),
        }
        if bundle.text_revision is not None:
            state["text_revision"] = bundle.text_revision
        temporary = self.cache_root / f"active.{uuid.uuid4().hex}.tmp"
        primary_error: BaseException | None = None
        try:
            temporary.write_text(
                json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _check_update_budget()
            os.replace(temporary, self.cache_root / "active.json")
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                if primary_error is None:
                    raise
                primary_error.add_note(f"Activation temporary cleanup also failed: {cleanup_error!r}")
                _log_component_failure("activate_cleanup_secondary", cleanup_error, temporary=temporary)


def _validate_commit(commit: str) -> None:
    if COMMIT_PATTERN.fullmatch(commit) is None:
        raise ArenaComponentError("RIS commit must be a lowercase 40-character SHA")


def _safe_source_relative_path(value: str) -> PurePosixPath:
    if "\\" in value or ":" in value or "\x00" in value:
        raise ArenaComponentError(f"unsafe RIS source path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ArenaComponentError(f"unsafe RIS source path: {value!r}")
    return path


def _component_version_key(commit: str, host_revision: str, text_revision: str | None = None) -> str:
    """Namespace immutable bundles by both RIS and GKH runtime identity."""

    _validate_commit(commit)
    host_key = hashlib.sha256(host_revision.encode("utf-8")).hexdigest()[:16]
    key = f"{commit}-{host_key}"
    if text_revision is not None:
        from .p_item_text_reference import reference_revision_number

        key += f"-text-v{reference_revision_number(text_revision)}"
    return key


def _read_manifest(bundle: Path) -> Mapping[str, Any]:
    path = bundle / "manifest.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArenaComponentError(f"arena component manifest is unavailable or invalid: {path}") from error
    if not isinstance(value, Mapping):
        raise ArenaComponentError("arena component manifest root must be an object")
    return value


def _inspect_bundle(bundle: Path) -> _BundleInfo:
    manifest = _read_manifest(bundle)
    commit = manifest.get("commit")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("project") != "gakumas-tools"
        or manifest.get("adapter_protocol_version") != PROTOCOL_VERSION
        or not isinstance(commit, str)
        or COMMIT_PATTERN.fullmatch(commit) is None
    ):
        raise ArenaComponentError("arena component manifest identity or protocol is invalid")
    for name in ("node.exe", "runner.mjs", "scoring.mjs"):
        if not (bundle / name).is_file():
            raise ArenaComponentError(f"arena component runtime file is missing: {name}")
    try:
        runner_source = (bundle / "runner.mjs").read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ArenaComponentError("arena component runner is unreadable") from error
    if './calibration-cache.mjs' in runner_source and not (bundle / "calibration-cache.mjs").is_file():
        raise ArenaComponentError("arena component runtime file is missing: calibration-cache.mjs")
    try:
        catalog = ContestStageCatalog.from_bundle(bundle)
        latest = catalog.resolve("latest").season
    except StageCatalogError as error:
        raise ArenaComponentError(f"arena component stage catalog is invalid: {error}") from error
    component_update = manifest.get("component_update")
    host_revision = (
        component_update.get("host_revision")
        if isinstance(component_update, Mapping)
        and component_update.get("schema_version") == COMPONENT_UPDATE_SCHEMA_VERSION
        else None
    )
    if host_revision is not None and not isinstance(host_revision, str):
        raise ArenaComponentError("arena component host revision is invalid")
    try:
        reference_path = bundle_reference_path(bundle)
        text_revision = load_reference(reference_path)["revision"] if reference_path is not None else None
    except (OSError, ValueError) as error:
        raise ArenaComponentError("arena component P-item text reference is invalid") from error
    return _BundleInfo(bundle.resolve(), commit, catalog, latest, host_revision, text_revision=text_revision)


def _validate_component_bundle(
    bundle: Path, expected_commit: str, *, enforce_p_item_reverse_compatibility: bool = True,
) -> _BundleInfo:
    info = _inspect_bundle(bundle)
    if info.commit != expected_commit:
        raise ArenaComponentError("arena component commit does not match the requested production deployment")
    reference_warnings = _validate_component_reference_coverage(
        bundle, enforce_p_item_reverse_compatibility=enforce_p_item_reverse_compatibility,
    )
    reference_warnings += coverage_warnings(bundle, packaged_reference_path(PROJECT_ROOT))

    stage_ids = [
        stage.stage_id
        for season in info.catalog.seasons
        for stage in info.catalog.resolve(season).stages
    ]
    smoke_path = bundle / f".component-smoke-{uuid.uuid4().hex}.mjs"
    smoke_path.write_text(
        "\n".join(
            (
                'import { StageConfig } from "gakumas-engine";',
                'import { Stages } from "gakumas-data";',
                'import { compareStageScores, countOutcomes } from "./scoring.mjs";',
                f"const ids = {json.dumps(stage_ids)};",
                "for (const id of ids) {",
                "  const stage = Stages.getById(id);",
                '  if (!stage || stage.type !== "contest") throw new Error(`missing contest stage ${id}`);',
                "  new StageConfig(stage);",
                "}",
                'if (typeof compareStageScores !== "function" || typeof countOutcomes !== "function") throw new Error("scoring exports missing");',
                'process.stdout.write("ok");',
            )
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    primary_error: BaseException | None = None
    try:
        try:
            completed = subprocess.run(
                (bundle / "node.exe", smoke_path),
                cwd=bundle,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=_limit_update_timeout(30),
                check=False,
                creationflags=creation_flags,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ArenaComponentError(f"arena component import smoke could not complete: {error}") from error
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            smoke_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as cleanup_error:
            if primary_error is None:
                raise
            primary_error.add_note(f"Import smoke cleanup also failed: {cleanup_error!r}")
            _log_component_failure("smoke_cleanup_secondary", cleanup_error, temporary=smoke_path)
    if completed.returncode != 0 or completed.stdout != "ok":
        detail = (completed.stderr or completed.stdout).strip()[-1000:]
        raise ArenaComponentError(f"arena component import smoke failed: {detail}")
    _validate_runner_protocol(bundle, info)
    return _BundleInfo(
        info.path,
        info.commit,
        info.catalog,
        info.latest_season,
        info.host_revision,
        reference_warnings,
        info.text_revision,
    )


def _validate_component_reference_coverage(
    bundle: Path,
    *,
    enforce_p_item_reverse_compatibility: bool = True,
) -> tuple[str, ...]:
    """Validate host galleries and warn when RIS has newer recognition IDs."""

    try:
        entity_catalog = ArenaEntityCatalog.from_bundle(bundle)
    except (ArenaCatalogError, OSError, ValueError) as error:
        raise ArenaComponentError(f"arena component entity catalog is invalid: {error}") from error
    try:
        from agent.p_item_recognition import PItemReferenceError, PItemRenderedReferenceGallery
    except ImportError as error:
        raise ArenaComponentError(
            "host P-item reference runtime is unavailable"
        ) from error
    try:
        reference_gallery = PItemRenderedReferenceGallery.load(
            _resolve_host_p_item_reference_root()
        )
    except (OSError, KeyError, TypeError, ValueError, PItemReferenceError) as error:
        raise ArenaComponentError(
            "host P-item reference gallery is unavailable or invalid"
        ) from error
    represented_p_item_ids = frozenset(
        int(value) for value in reference_gallery.p_item_ids
    )
    required_p_item_ids = frozenset(
        entity_catalog.arena_p_item_reference_required_ids()
    )
    missing_p_item_ids = tuple(
        sorted(required_p_item_ids - represented_p_item_ids)
    )
    if enforce_p_item_reverse_compatibility:
        _validate_component_p_item_coverage(
            entity_catalog,
            reference_gallery.p_item_ids,
            provisional_gallery_ids=reference_gallery.provisional_p_item_ids,
        )
    try:
        card_gallery = BadgeReferenceGallery.load(
            _resolve_host_card_reference_root()
        )
    except (OSError, KeyError, TypeError, ValueError, BadgeReferenceError) as error:
        raise ArenaComponentError(
            "host skill-card reference gallery is unavailable or invalid"
        ) from error
    missing_skill_card_ids = _validate_component_skill_card_coverage(
        entity_catalog,
        card_gallery.business_ids,
    )
    fixed_slot_skill_card_ids: list[int] = []
    ordinary_slot_skill_card_ids: list[int] = []
    gallery_update_required_skill_card_ids: list[int] = []
    for card_id in missing_skill_card_ids:
        try:
            source_type = entity_catalog.skill_card_source_type(card_id)
        except ArenaCatalogError:
            gallery_update_required_skill_card_ids.append(card_id)
            continue
        if source_type in {"pIdol", "support"}:
            fixed_slot_skill_card_ids.append(card_id)
        elif source_type == "produce":
            ordinary_slot_skill_card_ids.append(card_id)
        else:
            gallery_update_required_skill_card_ids.append(card_id)
    warnings: list[str] = []
    if missing_p_item_ids:
        warnings.append(
            "RIS_RECOGNITION_REFERENCE_LAG "
            f"kind=p_item ids={missing_p_item_ids!r} mode=global_detail"
        )
    if fixed_slot_skill_card_ids:
        warnings.append(
            "RIS_RECOGNITION_REFERENCE_LAG "
            f"kind=skill_card ids={tuple(fixed_slot_skill_card_ids)!r} "
            "mode=fixed_slot_exact_title_detail"
        )
    if ordinary_slot_skill_card_ids:
        warnings.append(
            "RIS_RECOGNITION_REFERENCE_LAG "
            f"kind=skill_card ids={tuple(ordinary_slot_skill_card_ids)!r} "
            "mode=bounded_ordinary_slot_exact_title_detail"
        )
    if gallery_update_required_skill_card_ids:
        warnings.append(
            "RIS_RECOGNITION_REFERENCE_LAG "
            "kind=skill_card "
            f"ids={tuple(gallery_update_required_skill_card_ids)!r} "
            "mode=gallery_update_required"
        )
    return tuple(warnings)


def _validate_component_p_item_coverage(
    catalog: ArenaEntityCatalog,
    gallery_ids: Sequence[int],
    *,
    provisional_gallery_ids: Sequence[int] = (),
) -> tuple[int, ...]:
    """Return forward drift while rejecting reverse P-item incompatibility."""

    represented = frozenset(int(value) for value in gallery_ids)
    required = frozenset(catalog.arena_p_item_reference_required_ids())
    missing = tuple(sorted(required - represented))
    provisional = frozenset(int(value) for value in provisional_gallery_ids)
    stale_provisional = tuple(sorted(provisional - required))
    if stale_provisional:
        raise ArenaPItemCoverageError(
            "host provisional P-item IDs are absent from the candidate arena-stage "
            f"catalog: {stale_provisional!r}"
        )
    catalog_ids = frozenset(catalog.p_item_business_ids())
    unknown_gallery_ids = tuple(sorted(represented - catalog_ids))
    if unknown_gallery_ids:
        raise ArenaPItemCoverageError(
            "host P-item reference gallery contains IDs absent from the candidate "
            f"P-item catalog: {unknown_gallery_ids!r}"
        )
    return missing


def _validate_component_skill_card_coverage(
    catalog: ArenaEntityCatalog,
    gallery_ids: Sequence[int],
) -> tuple[int, ...]:
    """Return arena-relevant RIS skill-card IDs absent from the host gallery."""

    represented = frozenset(int(value) for value in gallery_ids)
    catalog_ids = frozenset(catalog.arena_skill_card_reference_required_ids())
    return tuple(sorted(catalog_ids - represented))


def _validate_runner_protocol(bundle: Path, info: _BundleInfo) -> None:
    """Execute the real adapter path with a cheap, deterministic empty loadout."""

    latest = info.catalog.resolve("latest")
    stage_ids = list(latest.stage_ids)
    loadout = {
        "params": [1, 1, 1, 1],
        "pItemIds": [0, 0, 0, 0],
        "skillCardIdGroups": [[0] * 6, [0] * 6],
        "customizationGroups": [[{} for _ in range(6)], [{} for _ in range(6)]],
    }
    request = {
        "schema_version": PROTOCOL_VERSION,
        "request_id": "arena-component-smoke",
        "operation": "arena_own_score",
        "simulations": 1000,
        "seed": 400,
        "season": latest.season,
        "stageIds": stage_ids,
        "score_aggregation": OWN_SCORE_AGGREGATION,
        "parallelism": {"mode": "fixed", "workers": 1},
        "own_team": {
            "team_id": "arena-component-smoke-own",
            "supportBonus": 0.0,
            "stages": [
                {
                    "stage_number": index,
                    "stageId": stage_id,
                    "members": [{"slot": 1, "loadout": loadout}],
                }
                for index, stage_id in enumerate(stage_ids, start=1)
            ],
        },
    }
    try:
        batch = SubprocessArenaAdapter.from_bundle(bundle, timeout_seconds=_limit_update_timeout(30)).simulate_own(request)
    except (AdapterError, OSError, ValueError) as error:
        raise ArenaComponentError(f"arena component runner protocol smoke failed: {error}") from error
    if (
        batch.upstream_commit != info.commit
        or len(batch.stage_distributions) != 3
        or any(
            stage.get("stage_id") != expected
            for stage, expected in zip(batch.stage_distributions, stage_ids, strict=True)
        )
    ):
        raise ArenaComponentError("arena component runner protocol smoke returned inconsistent identity")


def _detect_host_revision() -> str:
    build_manifest = PROJECT_ROOT / "GAKUMAS_HELPER_BUILD.json"
    try:
        build = json.loads(build_manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        build = None
    if isinstance(build, Mapping):
        source = build.get("source")
        revision = (source.get("arena_revision") or source.get("revision")) if isinstance(source, Mapping) else None
        if isinstance(revision, str) and revision.strip():
            return f"source:{revision.strip()}"
        version = build.get("derived_version")
        if isinstance(version, str) and version.strip():
            return f"version:{version.strip()}"
    for interface_path in (PROJECT_ROOT / "interface.json", PROJECT_ROOT / "assets" / "interface.json"):
        try:
            interface = json.loads(interface_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        version = interface.get("version") if isinstance(interface, Mapping) else None
        if isinstance(version, str) and version.strip():
            return f"version:{version.strip()}"
    return "development"


def _resolve_selection(outcome: _CheckOutcome, selection: str | int) -> ArenaComponentResolution:
    if outcome.packaged_fallback is not None and selection in ("latest", outcome.remote_latest_season):
        outcome = outcome.packaged_fallback
    try:
        requested = outcome.formal_season if selection == "latest" and outcome.formal_season else selection
        season = outcome.bundle.catalog.resolve(requested)
        if (outcome.formal_season is not None and season.season == 58
                and (season.preview or formal_58_effects(season))):
            raise StageCatalogError("no validated formal rules for the selected season")
    except StageCatalogError as error:
        raise ArenaComponentError(f"active arena component cannot resolve the selected season: {error}") from error
    if (
        outcome.p_item_coverage_update_failed
        and outcome.remote_latest_season is not None
        and season.season >= outcome.remote_latest_season
    ):
        raise ArenaComponentError(
            "RIS production P-item coverage changed, but its complete engine/data "
            "component could not be activated; the current/latest season will not use "
            "the older P-item catalog"
        ) from outcome.failure
    if (
        selection == "latest"
        and outcome.remote_latest_season is not None
        and outcome.remote_latest_season > outcome.bundle.latest_season
    ):
        raise ArenaComponentError(
            "RIS production has a newer arena season, but its complete engine/data component could not be activated; "
            "latest will not fall back to the older season"
        ) from outcome.failure
    return ArenaComponentResolution(
        bundle_dir=outcome.bundle.path,
        season=season,
        commit=outcome.bundle.commit,
        remote_commit=outcome.remote_commit,
        remote_latest_season=outcome.remote_latest_season,
        status=outcome.status,
        update_activated=outcome.update_activated,
        warnings=outcome.warnings + (
            (_supplement_notice(outcome, season),) if outcome.view and season.supplemental else ()
        ),
        season_view=outcome.view,
        season_cached=outcome.season_cached,
        formal_season=outcome.formal_season,
    )


def _supplement_notice(outcome: _CheckOutcome, season: ContestSeasonDefinition | None = None) -> str:
    assert outcome.view is not None
    season = season or outcome.view.season
    if season.packaged:
        return f" 第 {season.season} 期已开赛，使用随包的正式期舞台和 RIS 引擎。"
    status = "预览，回合分配待核实" if season.preview else "非预览"
    source = "unoeins 本地缓存" if outcome.season_cached else "unoeins"
    detail = " 已按第 2 次进入全力触发校正计数。" if outcome.view.count_adjusted else ""
    return f" 第 {season.season} 期仅补用 {source} 舞台（{status}），计算仍使用 RIS。{detail}"


def _fetch_unoeins_stages() -> bytes:
    return GitHubProductionSource._request_bytes(STAGES_URL, timeout=3.0, maximum=MAX_STAGE_BYTES)


_DEFAULT_MANAGER = ArenaComponentManager(season_fetch=_fetch_unoeins_stages, include_packaged_seasons=True)
_DEFAULT_SEASON_UI = ArenaSeasonUiSynchronizer(PROJECT_ROOT / "interface.json")


def _sync_default_season_ui(info: _BundleInfo) -> None:
    try:
        _DEFAULT_SEASON_UI.sync(
            info.catalog,
            (str(info.path), info.commit, _DEFAULT_MANAGER.host_revision),
            on_error=lambda error: _log_component_failure("season_ui_sync", error, component=info.path),
        )
    except Exception as error:
        _log_component_failure("season_ui_sync", error, component=info.path)


def reset_failed_arena_component_checks() -> None:
    """Keep normal RIS checks cached. Revisit temporary seasons at the next arena use."""

    _DEFAULT_MANAGER.begin_task()

    _DEFAULT_SEASON_UI.reset_failed()


def resolve_arena_component(
    bundle_dir: Path,
    selection: str | int,
) -> ArenaComponentResolution:
    """Check default resources on first use; explicit bundles stay offline."""

    baseline = bundle_dir.resolve()
    is_default = baseline == DEFAULT_BUNDLE_DIR.resolve()
    if is_default:
        result = _DEFAULT_MANAGER.resolve(baseline, selection, announce_check=True)
    else:
        result = _DEFAULT_MANAGER.resolve(baseline, selection, check_updates=False)
    if is_default:
        outcome = _DEFAULT_MANAGER._checks.get(baseline)
        if outcome is not None and outcome.pending_packaged is None:
            _sync_default_season_ui((outcome.packaged_fallback or outcome).bundle)
    return result


def resolve_task_component(bundle_dir: Path, selection: str | int) -> ArenaComponentResolution:
    """Normal scoring uses the installed catalog without a foreground network check."""
    baseline = bundle_dir.resolve()
    if baseline != DEFAULT_BUNDLE_DIR.resolve():
        return resolve_arena_component(bundle_dir, selection)
    result = _DEFAULT_MANAGER.resolve_task(baseline, selection, on_checked=_sync_default_season_ui)
    if result.status != "local_pinned":
        outcome = _DEFAULT_MANAGER._checks.get(baseline)
        if outcome is not None and outcome.pending_packaged is None:
            _sync_default_season_ui((outcome.packaged_fallback or outcome).bundle)
    return result
