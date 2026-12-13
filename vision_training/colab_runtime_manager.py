#!/usr/bin/env python3
"""Standalone CLI tool and persistent singleton daemon for managing Google Colab compute runtimes.

Supports:
- Persistent singleton background daemon (1 per --state-dir) with authenticated loopback HTTP IPC.
- Acquiring persistent GPU/TPU/CPU runtimes with automatic retry on capacity/timeout errors.
- Official-mechanism normal keep-alive (proactive proxy token refresh via GET /v1beta/runtimes/{id}
  before expireTime + lightweight pure-Python Jupyter kernel heartbeat on _colab_rm_keepalive.ipynb,
  never importing torch/GPU/TPU libraries).
- Long-term periodic detector training keep-alive (long-keepalive / cancel-long-keepalive) using
  an independent Git-tracked dataset (vision_training/keepalive_data_set/) with zero Google Drive
  dependency, pre-arming support before an accelerator runtime is acquired (auto-activates upon
  successful acquisition), and immediate kernel/session/subprocess-group cancellation.
- Listing and inspecting active runtimes enriched with per-runtime training & keep-alive status.
- Explicitly releasing runtimes (release) and cleanly shutting down the daemon & releasing all
  daemon-managed runtimes (exit).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, TextIO, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
import uuid
import zipfile

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision_training.start_training import (  # noqa: E402
    COLAB_API_BASE,
    COLAB_CLIENT_AGENT,
    DEFAULT_ACCELERATOR_WAIT_INTERVAL,
    DEFAULT_ACCELERATOR_WAIT_RETRIES,
    IMAGE_EXTENSIONS,
    TOKEN_REFRESH_MARGIN_SECONDS,
    ColabApiError,
    ColabJupyterClient,
    ColabRestClient,
    ExecutionCancelledError,
    _create_rest_client,
    _extract_runtime_accelerator,
    _extract_runtime_variant,
    _join_remote_path,
    _parse_rfc3339,
    collect_dataset_files,
    is_retryable_provisioning_error,
    patch_colab_notebook,
    print_runtime_specs,
    provision_runtime_with_wait,
    resolve_bundle_config_arcname,
    resolve_input_dir,
    resolve_input_file,
    validate_training_config,
)

DEFAULT_STATE_DIR = _REPO_ROOT / "vision_training" / "outputs" / "runtime_manager"
DEFAULT_STOP_TIMEOUT = 5.0
DAEMON_STATE_FILENAME = "daemon.json"
DAEMON_LOCK_FILENAME = "daemon.lock"
DEFAULT_KEEPALIVE_INTERVAL = 300.0
DEFAULT_LONG_KEEPALIVE_INTERVAL = 1800.0
DEFAULT_KEEPALIVE_DATA_DIR = _REPO_ROOT / "vision_training" / "keepalive_data_set"
DEFAULT_KEEPALIVE_CONFIG = _REPO_ROOT / "vision_training" / "configs" / "keepalive_detector_5epochs.json"
KEEPALIVE_HEARTBEAT_SESSION_NAME = "_colab_rm_keepalive.ipynb"
KEEPALIVE_TRAIN_SESSION_NAME = "_colab_rm_keepalive_train.ipynb"
KEEPALIVE_PACKAGE_FILENAME = "keepalive_training_package.zip"
KEEPALIVE_REMOTE_WORK_DIR = "keepalive_work"

_ENV_DAEMON_ACCESS_TOKEN = "_COLAB_RM_ACCESS_TOKEN"
_ENV_KEEPALIVE_INTERVAL = "_COLAB_RM_KEEPALIVE_INTERVAL"
_DAEMON_IPC_TIMEOUT = 15.0
_DAEMON_STARTUP_TIMEOUT = 10.0

# Lightweight pure-Python heartbeat code: strictly stdlib only (NEVER imports torch/torch_xla/torch_tpu)
# so it keeps Colab's kernel last_activity fresh without allocating GPU VRAM or locking TPU /dev/accel0.
_KEEPALIVE_HEARTBEAT_CODE = "import time\n_colab_rm_keepalive_ts = int(time.time())\n"


class _AcquireStoppedError(BaseException):
    """Raised when a background acquisition job receives a stop request."""


class _DaemonIpcError(RuntimeError):
    """Raised when communicating with the local singleton daemon HTTP IPC fails."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _utc_now() -> datetime:
    """Return the current UTC datetime."""
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return _utc_now().isoformat(timespec="seconds")


def _resolve_state_dir(raw: Optional[str]) -> Path:
    """Resolve the daemon state/log directory path."""
    if raw and str(raw).strip():
        return Path(raw).expanduser().resolve()
    return DEFAULT_STATE_DIR


def _jobs_dir(state_dir: Path) -> Path:
    return state_dir / "jobs"


def _logs_dir(state_dir: Path) -> Path:
    return state_dir / "logs"


def _tmp_dir(state_dir: Path) -> Path:
    return state_dir / "tmp"


def _daemon_state_path(state_dir: Path) -> Path:
    return state_dir / DAEMON_STATE_FILENAME


def _daemon_lock_path(state_dir: Path) -> Path:
    return state_dir / DAEMON_LOCK_FILENAME


def _daemon_log_path(state_dir: Path) -> Path:
    return _logs_dir(state_dir) / "daemon.log"


def _long_keepalive_log_path(state_dir: Path) -> Path:
    return _logs_dir(state_dir) / "long_keepalive.log"


def _job_file_path(state_dir: Path, job_id: str) -> Path:
    return _jobs_dir(state_dir) / f"{job_id}.json"


def _get_effective_keepalive_interval(override: Optional[float] = None) -> float:
    """Resolve normal keep-alive interval from explicit override, env var, or default."""
    if override is not None and math.isfinite(override) and override > 0:
        return float(override)
    raw_env = str(os.environ.get(_ENV_KEEPALIVE_INTERVAL, "")).strip()
    if raw_env:
        try:
            parsed = float(raw_env)
            if math.isfinite(parsed) and parsed > 0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_KEEPALIVE_INTERVAL


def _generate_job_id(accelerator: str) -> str:
    """Generate a unique filesystem-safe job ID for an acquire job."""
    sanitized = re.sub(r"[^a-z0-9]+", "", str(accelerator or "unknown").lower()) or "unknown"
    stamp = _utc_now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"acquire_{sanitized}_{stamp}_{suffix}"


_JSON_IO_LOCK = threading.RLock()


def _write_json_atomic(path: Path, payload: Any, *, mode: Optional[int] = None) -> Path:
    """Atomically write JSON payload to disk, creating parent directories and applying POSIX mode if requested."""
    resolved = Path(path).expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resolved.parent / f".{resolved.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    content = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with _JSON_IO_LOCK:
        try:
            if mode is not None and os.name != "nt":
                fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(content)
                except BaseException:
                    raise
                try:
                    os.chmod(tmp_path, mode)
                except OSError:
                    pass
            else:
                tmp_path.write_text(content, encoding="utf-8")
            for _attempt in range(50):
                try:
                    os.replace(tmp_path, resolved)
                    break
                except PermissionError:
                    if os.name != "nt" or _attempt == 49:
                        raise
                    time.sleep(0.01 * min(5, _attempt + 1))
            if mode is not None and os.name != "nt":
                try:
                    os.chmod(resolved, mode)
                except OSError:
                    pass
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    return resolved


def _read_json_dict(path: Path) -> Optional[Dict[str, Any]]:
    """Safely read and parse a JSON object file, returning None if unavailable or invalid."""
    for _attempt in range(30):
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except PermissionError:
            if os.name != "nt" or _attempt == 29:
                return None
            time.sleep(0.01)
        except (OSError, json.JSONDecodeError):
            return None
    return None


def _read_job_record(job_file: Path) -> Optional[Dict[str, Any]]:
    """Safely read and parse a daemon job JSON file, returning None if unavailable or invalid."""
    return _read_json_dict(job_file)


def _reap_child_nonblocking(pid: int) -> None:
    """Reap a zombie child process if this process is its parent (safe no-op otherwise)."""
    if os.name == "nt" or not isinstance(pid, int) or pid <= 0:
        return
    try:
        os.waitpid(pid, os.WNOHANG)
    except OSError:
        pass


def _is_pid_alive(pid: Any) -> bool:
    """Return True if pid corresponds to a live, non-zombie process."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False

    if os.name == "nt":
        try:
            import ctypes

            process_query_limited_information = 0x1000
            still_active = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return False
                return exit_code.value == still_active
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False

    _reap_child_nonblocking(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            stat_text = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = stat_text.rfind(") ")
            if rparen != -1:
                after = stat_text[rparen + 2 :].lstrip()
                if after and after[0] == "Z":
                    return False
        except OSError:
            pass

    return True


@contextlib.contextmanager
def _daemon_startup_lock(state_dir: Path):
    """Cross-platform exclusive file lock on <state_dir>/daemon.lock for singleton daemon startup."""
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = _daemon_lock_path(state_dir)
    with lock_path.open("a+b") as lock_fh:
        if os.name == "nt":
            import msvcrt

            lock_fh.seek(0, os.SEEK_END)
            if lock_fh.tell() == 0:
                lock_fh.write(b"\0")
                lock_fh.flush()
            locked = False
            deadline = time.monotonic() + _DAEMON_STARTUP_TIMEOUT + 5.0
            while not locked:
                try:
                    lock_fh.seek(0)
                    msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out acquiring daemon lock: {lock_path}")
                    time.sleep(0.05)
            try:
                yield
            finally:
                try:
                    lock_fh.seek(0)
                    msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        else:
            import fcntl

            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


# Loopback-only URL opener that bypasses HTTP_PROXY / ALL_PROXY environment variables.
_LOOPBACK_OPENER = build_opener(ProxyHandler({}))


def _daemon_ipc_request(
    daemon_info: Dict[str, Any],
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
    *,
    timeout: float = _DAEMON_IPC_TIMEOUT,
) -> Tuple[int, Dict[str, Any]]:
    """Send an authenticated HTTP JSON request to the local singleton daemon over 127.0.0.1."""
    host = str(daemon_info.get("host") or "127.0.0.1").strip() or "127.0.0.1"
    port = daemon_info.get("port")
    ipc_token = str(daemon_info.get("ipc_token") or "").strip()
    if isinstance(port, bool) or not isinstance(port, int) or port <= 0:
        raise _DaemonIpcError("Invalid daemon port in daemon.json.")
    if not ipc_token:
        raise _DaemonIpcError("Missing IPC token in daemon.json.")

    url = f"http://{host}:{port}/{path.lstrip('/')}"
    raw_body = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "X-Daemon-Token": ipc_token,
        "Accept": "application/json",
    }
    if raw_body is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"

    req = Request(url, data=raw_body, method=method.upper(), headers=headers)
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout) as resp:
            status_code = int(getattr(resp, "status", 200) or 200)
            raw_resp = resp.read().decode("utf-8", errors="replace").strip()
            parsed = json.loads(raw_resp) if raw_resp else {}
            return status_code, (parsed if isinstance(parsed, dict) else {"data": parsed})
    except HTTPError as exc:
        status_code = int(getattr(exc, "code", 0) or 0)
        raw_err = ""
        try:
            raw_err = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            raw_err = str(exc)
        try:
            parsed_err = json.loads(raw_err) if raw_err else {}
            if not isinstance(parsed_err, dict):
                parsed_err = {"error": raw_err or str(exc)}
        except json.JSONDecodeError:
            parsed_err = {"error": raw_err or str(exc)}
        return status_code, parsed_err
    except (URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
        raise _DaemonIpcError(f"Failed to contact singleton daemon at {host}:{port}: {exc}") from exc


def _read_live_daemon_info(state_dir: Path) -> Optional[Dict[str, Any]]:
    """Read daemon.json if it exists and references a currently live daemon PID."""
    data = _read_json_dict(_daemon_state_path(state_dir))
    if not data:
        return None
    pid = data.get("pid")
    if not _is_pid_alive(pid):
        return None
    return data


def _get_live_daemon_status(
    state_dir: Path,
    *,
    query_http: bool = True,
    timeout: float = 2.0,
) -> Optional[Dict[str, Any]]:
    """Return live singleton daemon status (preferring GET /health, falling back to live daemon.json).

    Never returns the local IPC token.
    """
    info = _read_live_daemon_info(state_dir)
    if info is None:
        return None
    if query_http:
        try:
            code, payload = _daemon_ipc_request(info, "GET", "/health", timeout=timeout)
            if code == 200 and isinstance(payload, dict):
                sanitized = dict(payload)
                sanitized.pop("ipc_token", None)
                sanitized["daemon_alive"] = True
                return sanitized
        except _DaemonIpcError:
            pass
    # Fallback to daemon.json snapshot if PID is still alive.
    if not _is_pid_alive(info.get("pid")):
        return None
    sanitized = dict(info)
    sanitized.pop("ipc_token", None)
    sanitized["daemon_alive"] = True
    return sanitized


def _probe_live_daemon_info(state_dir: Path, *, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    """Return full daemon.json info (including ipc_token) ONLY if PID is alive and GET /health returns 200."""
    info = _read_live_daemon_info(state_dir)
    if info is None:
        return None
    try:
        code, payload = _daemon_ipc_request(info, "GET", "/health", timeout=timeout)
        if code == 200 and payload.get("pid") == info.get("pid") and not payload.get("shutting_down"):
            return info
    except _DaemonIpcError:
        pass
    return None


def _ensure_singleton_daemon(state_dir: Path) -> Dict[str, Any]:
    """Ensure exactly ONE persistent singleton daemon is running for state_dir and return its IPC info."""
    # Fast path without lock if daemon is already healthy.
    existing = _probe_live_daemon_info(state_dir)
    if existing is not None:
        return existing

    with _daemon_startup_lock(state_dir):
        # Double-check inside exclusive lock to prevent concurrent spawn races.
        existing = _probe_live_daemon_info(state_dir)
        if existing is not None:
            return existing

        # Clean up stale daemon.json before spawning so we never mistake a previous instance for the new daemon.
        stale = _read_json_dict(_daemon_state_path(state_dir))
        prev_ipc_token = stale.get("ipc_token") if isinstance(stale, dict) else None
        if stale is not None:
            try:
                _daemon_state_path(state_dir).unlink(missing_ok=True)
            except OSError:
                pass

        daemon_log = _daemon_log_path(state_dir)
        daemon_log.parent.mkdir(parents=True, exist_ok=True)
        _jobs_dir(state_dir).mkdir(parents=True, exist_ok=True)

        cmd: List[str] = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--_sd",
            "--state",
            str(state_dir),
        ]

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        # SECURITY: never leak OAuth access tokens via child environment variables.
        env.pop(_ENV_DAEMON_ACCESS_TOKEN, None)

        popen_kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stderr": subprocess.STDOUT,
            "close_fds": True,
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True

        try:
            with daemon_log.open("a", encoding="utf-8") as log_fh:
                popen_kwargs["stdout"] = log_fh
                proc = subprocess.Popen(cmd, **popen_kwargs)
        except OSError as exc:
            raise RuntimeError(f"Failed to spawn singleton daemon: {exc}") from exc

        deadline = time.monotonic() + _DAEMON_STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            info = _read_json_dict(_daemon_state_path(state_dir))
            daemon_pid = info.get("pid") if isinstance(info, dict) else None
            if (
                isinstance(info, dict)
                and not isinstance(daemon_pid, bool)
                and isinstance(daemon_pid, int)
                and daemon_pid > 0
                and (prev_ipc_token is None or info.get("ipc_token") != prev_ipc_token)
            ):
                try:
                    code, payload = _daemon_ipc_request(info, "GET", "/health", timeout=1.5)
                    if (
                        code == 200
                        and payload.get("pid") == daemon_pid
                        and not payload.get("shutting_down")
                    ):
                        return info
                except _DaemonIpcError:
                    pass
            if proc.poll() is not None:
                # On Windows uv virtualenvs, the shim launcher may exit or keep a different child PID;
                # give a brief chance for daemon.json to appear if non-zero exit didn't happen.
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Singleton daemon exited prematurely with exit code {proc.returncode} "
                        f"(see log: {daemon_log})."
                    )
                info_after = _read_json_dict(_daemon_state_path(state_dir))
                after_pid = info_after.get("pid") if isinstance(info_after, dict) else None
                if (
                    isinstance(info_after, dict)
                    and not isinstance(after_pid, bool)
                    and isinstance(after_pid, int)
                    and after_pid > 0
                    and (prev_ipc_token is None or info_after.get("ipc_token") != prev_ipc_token)
                ):
                    try:
                        code, payload = _daemon_ipc_request(info_after, "GET", "/health", timeout=1.5)
                        if (
                            code == 200
                            and payload.get("pid") == after_pid
                            and not payload.get("shutting_down")
                        ):
                            return info_after
                    except _DaemonIpcError:
                        pass
                raise RuntimeError(
                    f"Singleton daemon exited prematurely with exit code {proc.returncode} "
                    f"(see log: {daemon_log})."
                )
            time.sleep(0.03)

        # Timed out waiting for daemon startup: terminate spawned process (and any child daemon PID) cleanly.
        timeout_info = _read_json_dict(_daemon_state_path(state_dir))
        timeout_pid = timeout_info.get("pid") if isinstance(timeout_info, dict) else None
        if (
            not isinstance(timeout_pid, bool)
            and isinstance(timeout_pid, int)
            and timeout_pid > 0
            and timeout_pid != proc.pid
            and _is_pid_alive(timeout_pid)
        ):
            try:
                os.kill(timeout_pid, signal.SIGTERM)
            except OSError:
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        raise RuntimeError(f"Timed out waiting for singleton daemon startup (see log: {daemon_log}).")


def _resolve_attempt_counts(record: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """Return (current_attempt, total_attempts) from a job record, falling back to wait_retries."""
    raw_total = record.get("total_attempts")
    total_attempts: Optional[int] = None
    if not isinstance(raw_total, bool) and isinstance(raw_total, int) and raw_total > 0:
        total_attempts = raw_total
    else:
        raw_retries = record.get("wait_retries")
        if not isinstance(raw_retries, bool) and isinstance(raw_retries, int) and raw_retries >= 0:
            total_attempts = raw_retries + 1

    if total_attempts is None:
        return None, None

    raw_current = record.get("current_attempt")
    if not isinstance(raw_current, bool) and isinstance(raw_current, int) and raw_current >= 0:
        current_attempt = raw_current
    else:
        current_attempt = 0

    return current_attempt, total_attempts


def _format_job_status_display(record: Dict[str, Any]) -> str:
    """Format acquire job status with attempt progress (e.g. 'running (2/100)') when available."""
    base = str(record.get("effective_status") or record.get("status") or "-").strip() or "-"
    current_attempt, total_attempts = _resolve_attempt_counts(record)
    if total_attempts is not None and current_attempt is not None:
        return f"{base} ({current_attempt}/{total_attempts})"
    return base


def _refresh_job_record(
    job_file: Path,
    *,
    daemon_status: Optional[Dict[str, Any]] = None,
    _daemon_status_loaded: bool = False,
) -> Optional[Dict[str, Any]]:
    """Load a job record and enrich it with live job & singleton daemon state."""
    record = _read_job_record(job_file)
    if record is None:
        return None

    if not _daemon_status_loaded and daemon_status is None:
        inferred_state_dir = job_file.parent.parent
        if _daemon_state_path(inferred_state_dir).is_file():
            daemon_status = _get_live_daemon_status(inferred_state_dir, query_http=True, timeout=1.5)

    live_daemon_pid = daemon_status.get("pid") if isinstance(daemon_status, dict) else None
    live_daemon_alive = bool(daemon_status and daemon_status.get("daemon_alive"))
    active_job_ids = (
        set(str(jid) for jid in (daemon_status.get("active_acquire_jobs") or []))
        if isinstance(daemon_status, dict)
        else set()
    )

    status = str(record.get("status") or "").strip() or "unknown"
    job_id = str(record.get("job_id") or "").strip()
    pid = record.get("pid")
    rec_daemon_pid = record.get("daemon_pid") if record.get("daemon_managed") else None

    if status in ("starting", "running"):
        if record.get("daemon_managed"):
            target_dpid = rec_daemon_pid or pid
            if live_daemon_alive and live_daemon_pid == target_dpid:
                if job_id in active_job_ids:
                    alive = True
                    effective_status = status
                else:
                    # Re-read once to catch a final status update written right before job completion.
                    latest = _read_job_record(job_file)
                    if latest is not None:
                        record = latest
                        status = str(record.get("status") or "").strip() or "unknown"
                    alive = False
                    effective_status = "exited" if status in ("starting", "running") else status
            else:
                latest = _read_job_record(job_file)
                if latest is not None:
                    record = latest
                    status = str(record.get("status") or "").strip() or "unknown"
                alive = False
                effective_status = "exited" if status in ("starting", "running") else status
        else:
            # Legacy per-job worker process fallback.
            alive = _is_pid_alive(pid)
            if not alive:
                latest = _read_job_record(job_file)
                if latest is not None:
                    record = latest
                    status = str(record.get("status") or "").strip() or "unknown"
                effective_status = "exited" if status in ("starting", "running") else status
            else:
                effective_status = status
    else:
        alive = False
        effective_status = status

    enriched = dict(record)
    enriched["alive"] = alive
    enriched["effective_status"] = effective_status
    enriched["state_file"] = str(job_file)
    if live_daemon_alive and live_daemon_pid is not None:
        enriched["daemon_pid"] = live_daemon_pid
        enriched["daemon_alive"] = True
    else:
        enriched["daemon_pid"] = rec_daemon_pid
        enriched["daemon_alive"] = bool(rec_daemon_pid is not None and _is_pid_alive(rec_daemon_pid))
    current_attempt, total_attempts = _resolve_attempt_counts(enriched)
    if total_attempts is not None:
        enriched["total_attempts"] = total_attempts
        enriched["current_attempt"] = current_attempt if current_attempt is not None else 0
    enriched["status_display"] = _format_job_status_display(enriched)
    return enriched


def _list_job_records(
    state_dir: Path,
    *,
    accelerator: Optional[str] = None,
    running_only: bool = False,
    daemon_status: Optional[Dict[str, Any]] = None,
    _daemon_status_loaded: bool = False,
) -> List[Dict[str, Any]]:
    """List and refresh acquire job records stored under state_dir."""
    jobs_dir = _jobs_dir(state_dir)
    if not jobs_dir.is_dir():
        return []

    if not _daemon_status_loaded and daemon_status is None:
        daemon_status = _get_live_daemon_status(state_dir, query_http=True, timeout=1.5)

    accel_filter = str(accelerator).strip().upper() if accelerator and str(accelerator).strip() else None
    records: List[Dict[str, Any]] = []
    for job_file in jobs_dir.glob("*.json"):
        refreshed = _refresh_job_record(
            job_file,
            daemon_status=daemon_status,
            _daemon_status_loaded=True,
        )
        if refreshed is None:
            continue
        if accel_filter is not None:
            rec_accel = str(refreshed.get("accelerator") or "").strip().upper()
            if rec_accel != accel_filter:
                continue
        if running_only and not (
            bool(refreshed.get("alive"))
            and str(refreshed.get("effective_status") or "") in ("starting", "running")
        ):
            continue
        records.append(refreshed)

    records.sort(
        key=lambda r: (str(r.get("created_at") or ""), str(r.get("job_id") or "")),
        reverse=True,
    )
    return records


def _strip_variant_prefix(raw: Any) -> str:
    """Normalize a Colab runtime variant string, stripping any VARIANT_ prefix."""
    text = str(raw or "").strip().upper()
    if text.startswith("VARIANT_"):
        text = text[len("VARIANT_") :]
    if text in ("", "UNSPECIFIED"):
        return ""
    return text


def _infer_variant_from_accelerator(accelerator: str) -> str:
    """Infer GPU/TPU/CPU variant from a normalized accelerator name when variant is absent."""
    acc = str(accelerator or "").strip().upper()
    if not acc:
        return ""
    if acc == "NONE":
        return "CPU"
    if acc.startswith("TPU") or (acc.startswith("V") and acc != "V100"):
        return "TPU"
    return "GPU"


def _iter_spec_sources(
    runtime: Dict[str, Any],
    fallback_spec: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Return candidate dictionaries that may contain variant/accelerator/shape fields in priority order."""
    sources: List[Dict[str, Any]] = []
    for container_key in ("runtimeSpec", "spec", "runtime_spec", "key"):
        container = runtime.get(container_key)
        if isinstance(container, dict):
            nested_key = container.get("key")
            if isinstance(nested_key, dict):
                sources.append(nested_key)
            sources.append(container)
    sources.append(runtime)
    if isinstance(fallback_spec, dict):
        nested_fallback = fallback_spec.get("key")
        if isinstance(nested_fallback, dict):
            sources.append(nested_fallback)
        sources.append(fallback_spec)
    return sources


def _first_non_empty(sources: List[Dict[str, Any]], keys: Tuple[str, ...]) -> str:
    """Return the first non-empty string value found across candidate dicts and keys."""
    for src in sources:
        for key in keys:
            val = src.get(key)
            if val is not None:
                text = str(val).strip()
                if text:
                    return text
    return ""


def normalize_runtime_record(
    runtime: Dict[str, Any],
    *,
    fallback_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Normalize a Colab REST API runtime payload into a consistent metadata dictionary.

    Handles payload variations across ``runtimeSpec``, ``spec``, nested ``key``,
    and top-level fields; strips the ``VARIANT_`` prefix; infers ``TPU`` for
    accelerators starting with ``V`` (e.g. ``V5E1``/``V6E1``) or ``TPU`` and
    ``CPU`` for ``NONE`` when ``variant`` is absent. Never includes raw proxy
    tokens in the normalized output.
    """
    if not isinstance(runtime, dict):
        raise ValueError(f"Expected runtime payload dict, got: {type(runtime).__name__}")

    raw_name = str(runtime.get("name") or "").strip()
    raw_id = str(runtime.get("runtime_id") or runtime.get("runtimeId") or "").strip()
    if raw_name:
        cleaned = raw_name.lstrip("/")
        if cleaned.startswith("runtimes/"):
            name = cleaned
            runtime_id = cleaned[len("runtimes/") :]
        else:
            name = f"runtimes/{cleaned}"
            runtime_id = cleaned
    elif raw_id:
        cleaned = raw_id.lstrip("/")
        if cleaned.startswith("runtimes/"):
            name = cleaned
            runtime_id = cleaned[len("runtimes/") :]
        else:
            name = f"runtimes/{cleaned}"
            runtime_id = cleaned
    else:
        name = ""
        runtime_id = ""

    sources = _iter_spec_sources(runtime, fallback_spec=fallback_spec)
    accelerator = _first_non_empty(sources, ("accelerator", "acceleratorType", "accelerator_type")).upper()
    shape = _first_non_empty(sources, ("shape",)).upper()

    variant = ""
    for src in sources:
        candidate = _strip_variant_prefix(src.get("variant"))
        if candidate:
            variant = candidate
            break
    if not variant:
        variant = _infer_variant_from_accelerator(accelerator)

    state = str(runtime.get("state") or "").strip()
    create_time = str(runtime.get("createTime") or runtime.get("create_time") or "").strip()

    conn = runtime.get("connectionInfo")
    if not isinstance(conn, dict):
        conn = runtime.get("connection_info")

    expire_time = str(
        runtime.get("expireTime")
        or runtime.get("expire_time")
        or (conn.get("expireTime") if isinstance(conn, dict) else None)
        or (conn.get("expire_time") if isinstance(conn, dict) else None)
        or ""
    ).strip()

    if isinstance(conn, dict):
        has_connection_info = any(
            bool(v.strip()) if isinstance(v, str) else bool(v)
            for v in conn.values()
        )
    elif "has_connection_info" in runtime:
        has_connection_info = bool(runtime["has_connection_info"])
    else:
        has_connection_info = False

    return {
        "name": name,
        "runtime_id": runtime_id,
        "variant": variant,
        "accelerator": accelerator,
        "shape": shape,
        "state": state,
        "create_time": create_time,
        "expire_time": expire_time,
        "has_connection_info": has_connection_info,
    }


def _probe_remote_runtime_sessions(
    raw_runtime: Optional[Dict[str, Any]],
    rest_client: Optional[ColabRestClient],
    timeout: float,
) -> List[Dict[str, Any]]:
    """Best-effort GET /api/sessions probe on a single Colab runtime proxy (catches all errors)."""
    if not isinstance(raw_runtime, dict):
        return []
    conn = raw_runtime.get("connectionInfo")
    if not isinstance(conn, dict):
        conn = raw_runtime.get("connection_info")
    if not isinstance(conn, dict):
        return []
    url = str(conn.get("url") or conn.get("proxyUrl") or "").strip().rstrip("/")
    token = str(conn.get("token") or "").strip()
    if not url or not token:
        return []

    try:
        if rest_client is not None:
            client = ColabJupyterClient(
                rest_client=rest_client,
                runtime=raw_runtime,
                timeout=timeout,
            )
            return client.list_sessions()
        req = Request(
            f"{url}/api/sessions",
            method="GET",
            headers={
                "X-Colab-Runtime-Proxy-Token": token,
                "X-Colab-Client-Agent": COLAB_CLIENT_AGENT,
            },
        )
        with _LOOPBACK_OPENER.open(req, timeout=timeout) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace").strip()
            parsed = json.loads(raw_text) if raw_text else []
            return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []
    except Exception:
        return []


def enrich_runtime_records_with_status(
    records: List[Dict[str, Any]],
    raw_runtimes: List[Dict[str, Any]],
    *,
    state_dir: Optional[Path] = None,
    rest_client: Optional[ColabRestClient] = None,
    probe_remote: bool = True,
    probe_timeout: float = 3.0,
) -> List[Dict[str, Any]]:
    """Enrich normalized runtime records with local daemon keep-alive state and remote training status.

    Combines live singleton daemon status (GET /health or live daemon.json) with best-effort
    parallel remote Jupyter ``GET /api/sessions`` probes. Ignores ``_colab_rm_keepalive.ipynb``.
    All network/HTTP errors on remote proxies (e.g. unreachable URLs) are caught gracefully.
    """
    if not records:
        return []

    resolved_state_dir = _resolve_state_dir(str(state_dir)) if state_dir is not None else DEFAULT_STATE_DIR
    daemon_status = _get_live_daemon_status(resolved_state_dir, query_http=True, timeout=1.5)
    managed_runtimes = (
        daemon_status.get("managed_runtimes")
        if isinstance(daemon_status, dict) and isinstance(daemon_status.get("managed_runtimes"), dict)
        else {}
    )
    long_ka = (
        daemon_status.get("long_keepalive")
        if isinstance(daemon_status, dict) and isinstance(daemon_status.get("long_keepalive"), dict)
        else {}
    )
    long_ka_enabled = bool(long_ka.get("enabled"))
    long_ka_armed = bool(long_ka.get("armed"))
    long_ka_runtime = str(long_ka.get("runtime_name") or "").strip()
    long_ka_training_active = bool(long_ka.get("training_active"))

    raw_by_name: Dict[str, Dict[str, Any]] = {}
    for raw in raw_runtimes or []:
        if isinstance(raw, dict):
            try:
                norm_name = normalize_runtime_record(raw).get("name") or ""
            except ValueError:
                norm_name = ""
            if norm_name:
                raw_by_name[norm_name] = raw

    sessions_by_name: Dict[str, List[Dict[str, Any]]] = {}
    if probe_remote:
        probe_targets: List[Tuple[str, Dict[str, Any]]] = []
        for rec in records:
            rt_name = str(rec.get("name") or "").strip()
            raw_rt = raw_by_name.get(rt_name)
            if rt_name and isinstance(raw_rt, dict):
                conn = raw_rt.get("connectionInfo") or raw_rt.get("connection_info")
                if isinstance(conn, dict):
                    url = str(conn.get("url") or conn.get("proxyUrl") or "").strip()
                    tok = str(conn.get("token") or "").strip()
                    if url and tok:
                        probe_targets.append((rt_name, raw_rt))

        if len(probe_targets) == 1:
            rt_name, raw_rt = probe_targets[0]
            sessions_by_name[rt_name] = _probe_remote_runtime_sessions(raw_rt, rest_client, probe_timeout)
        elif len(probe_targets) > 1:
            max_workers = min(8, len(probe_targets))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    rt_name: pool.submit(_probe_remote_runtime_sessions, raw_rt, rest_client, probe_timeout)
                    for rt_name, raw_rt in probe_targets
                }
                for rt_name, fut in futures.items():
                    try:
                        sessions_by_name[rt_name] = fut.result()
                    except Exception:
                        sessions_by_name[rt_name] = []

    enriched_list: List[Dict[str, Any]] = []
    for rec in records:
        rt_name = str(rec.get("name") or "").strip()
        keepalive_managed = rt_name in managed_runtimes
        rt_long_enabled = bool(long_ka_enabled and not long_ka_armed and long_ka_runtime == rt_name)
        is_keepalive_training = bool(long_ka_training_active and long_ka_runtime == rt_name)
        is_external_training = False

        for sess in sessions_by_name.get(rt_name, []):
            if not isinstance(sess, dict):
                continue
            sess_name = str(sess.get("name") or sess.get("path") or "").strip()
            sess_basename = PurePosixPath(sess_name).name if sess_name else ""
            if sess_basename == KEEPALIVE_HEARTBEAT_SESSION_NAME or sess_name == KEEPALIVE_HEARTBEAT_SESSION_NAME:
                continue
            kernel = sess.get("kernel") if isinstance(sess.get("kernel"), dict) else {}
            exec_state = str(kernel.get("execution_state") or "").strip().lower()
            if exec_state not in ("busy", "starting"):
                continue
            if sess_basename == KEEPALIVE_TRAIN_SESSION_NAME or sess_name == KEEPALIVE_TRAIN_SESSION_NAME:
                is_keepalive_training = True
            else:
                is_external_training = True

        if is_keepalive_training:
            is_training = True
            training_source: Optional[str] = "keepalive"
            training_display = "yes (keepalive)"
        elif is_external_training:
            is_training = True
            training_source = "external"
            training_display = "yes (external)"
        else:
            is_training = False
            training_source = None
            training_display = "no"

        enriched = dict(rec)
        enriched["is_training"] = is_training
        enriched["training_source"] = training_source
        enriched["training_display"] = training_display
        enriched["keepalive_managed"] = keepalive_managed
        enriched["long_keepalive_enabled"] = rt_long_enabled
        enriched_list.append(enriched)

    return enriched_list


def filter_runtime_records(
    records: List[Dict[str, Any]],
    *,
    accelerator: Optional[str] = None,
    variant: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Filter normalized runtime records by optional case-insensitive accelerator and/or variant."""
    accel_filter = str(accelerator).strip().upper() if accelerator and str(accelerator).strip() else None
    variant_filter = _strip_variant_prefix(variant) if variant and str(variant).strip() else None

    filtered: List[Dict[str, Any]] = []
    for rec in records:
        if accel_filter is not None:
            rec_accel = str(rec.get("accelerator") or "").strip().upper()
            if rec_accel != accel_filter:
                continue
        if variant_filter is not None:
            rec_variant = _strip_variant_prefix(rec.get("variant"))
            if rec_variant != variant_filter:
                continue
        filtered.append(rec)
    return filtered


def _normalize_canonical_runtime_name(raw: str) -> str:
    """Convert a runtime resource name or bare runtime ID into canonical 'runtimes/<id>'."""
    cleaned = str(raw or "").strip()
    if not cleaned:
        raise ValueError("Runtime name/ID must not be empty.")
    norm = ColabRestClient._normalize_runtime_name(cleaned)
    runtime_id = norm[len("runtimes/") :].strip()
    if not runtime_id:
        raise ValueError(f"Invalid runtime name/ID: {raw!r}")
    return f"runtimes/{runtime_id}"


def _extract_name_from_json_item(item: Any, source_label: str) -> str:
    """Extract a canonical 'runtimes/<id>' from a runtime JSON object or string entry."""
    if isinstance(item, str):
        return _normalize_canonical_runtime_name(item)
    if isinstance(item, dict):
        for key in ("name", "runtime_id", "runtimeId"):
            val = item.get(key)
            if val is not None and str(val).strip():
                return _normalize_canonical_runtime_name(str(val))
        raise ValueError(
            f"Runtime JSON record in '{source_label}' is missing a non-empty 'name' (or 'runtime_id') field."
        )
    raise ValueError(
        f"Unsupported runtime entry in '{source_label}': expected object or string, got {type(item).__name__}."
    )


def _load_runtime_names_from_json_file(path: Path) -> List[str]:
    """Read one or more canonical runtime resource names from a JSON file produced by acquire/list."""
    if not path.is_file():
        raise ValueError(f"Runtime JSON file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in runtime file '{path}': {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Failed to read runtime JSON file '{path}': {exc}") from exc

    if isinstance(data, dict):
        if "runtimes" in data and isinstance(data["runtimes"], list):
            items = data["runtimes"]
            if not items:
                raise ValueError(f"Runtime JSON file '{path}' contains no runtime records.")
            return [_extract_name_from_json_item(item, str(path)) for item in items]
        return [_extract_name_from_json_item(data, str(path))]

    if isinstance(data, list):
        if not data:
            raise ValueError(f"Runtime JSON file '{path}' contains no runtime records.")
        return [_extract_name_from_json_item(item, str(path)) for item in data]

    raise ValueError(
        f"Unsupported JSON structure in '{path}': expected an object or list of runtime objects."
    )


def _resolve_target_entry(raw_target: str) -> List[str]:
    """Resolve one CLI runtime target (resource name, bare ID, or JSON file path) into canonical names."""
    cleaned = str(raw_target or "").strip()
    if not cleaned:
        raise ValueError("Runtime target must not be empty.")
    candidate = Path(cleaned).expanduser()
    if candidate.is_file() or cleaned.lower().endswith(".json"):
        return _load_runtime_names_from_json_file(candidate)
    return [_normalize_canonical_runtime_name(cleaned)]


def resolve_runtime_targets(raw_targets: List[str]) -> List[str]:
    """Resolve a list of runtime targets and deduplicate canonical names while preserving order."""
    seen: set[str] = set()
    resolved: List[str] = []
    for raw in raw_targets:
        for name in _resolve_target_entry(raw):
            if name not in seen:
                seen.add(name)
                resolved.append(name)
    return resolved


def resolve_single_runtime_target(raw_target: str) -> str:
    """Resolve a single runtime target for 'get' / 'long-keepalive', rejecting multi-entry JSON lists."""
    names = _resolve_target_entry(raw_target)
    if len(names) != 1:
        raise ValueError(
            f"Target '{raw_target}' contains {len(names)} runtimes ({', '.join(names)}); "
            "specify a single runtime name."
        )
    return names[0]


def write_json_file(path: Path, payload: Any) -> Path:
    """Write JSON payload atomically to disk, creating parent directories if needed."""
    return _write_json_atomic(path, payload)


def format_runtime_detail(
    record: Dict[str, Any],
    *,
    heading: str = "Colab Runtime:",
    include_hints: bool = True,
    out_file: Optional[Path] = None,
) -> str:
    """Format a normalized runtime record for human-readable terminal display."""
    name = record.get("name") or "?"
    lines = [
        heading,
        f"  name:                   {name}",
        f"  runtime_id:             {record.get('runtime_id') or '?'}",
        f"  variant:                {record.get('variant') or '?'}",
        f"  accelerator:            {record.get('accelerator') or '?'}",
        f"  shape:                  {record.get('shape') or '?'}",
        f"  state:                  {record.get('state') or '?'}",
        f"  create_time:            {record.get('create_time') or '-'}",
        f"  expire_time:            {record.get('expire_time') or '-'}",
        f"  has_connection_info:    {record.get('has_connection_info')}",
    ]
    if any(
        k in record
        for k in ("is_training", "training_source", "keepalive_managed", "long_keepalive_enabled")
    ):
        lines.extend(
            [
                f"  is_training:            {bool(record.get('is_training'))}",
                f"  training_source:        {record.get('training_source') or '-'}",
                f"  keepalive_managed:      {bool(record.get('keepalive_managed'))}",
                f"  long_keepalive_enabled: {bool(record.get('long_keepalive_enabled'))}",
            ]
        )
    if out_file is not None:
        lines.append(f"Saved runtime info -> {out_file}")
    if include_hints and record.get("name"):
        lines.extend(
            [
                "",
                "Usage hints:",
                "  Train on this runtime:",
                f"    .venv/bin/python vision_training/start_training.py --config <config.json> --existing-runtime {name}",
                "  Release when finished:",
                f"    .venv/bin/python vision_training/colab_runtime_manager.py release {name}",
            ]
        )
        if record.get("long_keepalive_enabled") or record.get("training_source") == "keepalive":
            lines.extend(
                [
                    "  Stop long-term keep-alive training before starting your own training:",
                    "    .venv/bin/python vision_training/colab_runtime_manager.py cancel-long-keepalive",
                ]
            )
    return "\n".join(lines)


def format_runtime_table(
    records: List[Dict[str, Any]],
    *,
    long_keepalive_armed: Optional[Dict[str, Any]] = None,
) -> str:
    """Format a list of normalized runtime records as an aligned table with usage hints."""
    if not records:
        lines = ["No active Colab runtimes found."]
        if isinstance(long_keepalive_armed, dict) and long_keepalive_armed.get("enabled") and long_keepalive_armed.get("armed"):
            interval_val = long_keepalive_armed.get("interval")
            interval_txt = f"interval={interval_val:g}s" if isinstance(interval_val, (int, float)) else ""
            imm_txt = ", immediate" if long_keepalive_armed.get("immediate") else ""
            detail_txt = f"; {interval_txt}{imm_txt}" if interval_txt else ("; immediate" if imm_txt else "")
            lines.append(
                f"Long-term keep-alive: armed (waiting for an acquired runtime{detail_txt})."
            )
        lines.extend(
            [
                "Hint: allocate one with:",
                "  .venv/bin/python vision_training/colab_runtime_manager.py acquire --accel <TYPE>",
            ]
        )
        if isinstance(long_keepalive_armed, dict) and long_keepalive_armed.get("enabled") and long_keepalive_armed.get("armed"):
            lines.extend(
                [
                    "Cancel armed long-term keep-alive:",
                    "  .venv/bin/python vision_training/colab_runtime_manager.py cancel-long-keepalive",
                ]
            )
        return "\n".join(lines)

    headers = (
        "NAME",
        "VARIANT",
        "ACCELERATOR",
        "SHAPE",
        "STATE",
        "EXPIRE_TIME",
        "CONN",
        "TRAINING",
        "KEEPALIVE",
    )
    rows: List[Tuple[str, ...]] = []
    any_long_keepalive = False
    for rec in records:
        training_disp = str(
            rec.get("training_display")
            or ("yes" if rec.get("is_training") else "no")
        )
        if rec.get("long_keepalive_enabled"):
            keepalive_disp = "long"
            any_long_keepalive = True
        elif rec.get("keepalive_managed"):
            keepalive_disp = "basic"
        else:
            keepalive_disp = "-"
        if rec.get("training_source") == "keepalive":
            any_long_keepalive = True

        rows.append(
            (
                rec.get("name") or "-",
                rec.get("variant") or "-",
                rec.get("accelerator") or "-",
                rec.get("shape") or "-",
                rec.get("state") or "-",
                rec.get("expire_time") or "-",
                "yes" if rec.get("has_connection_info") else "no",
                training_disp,
                keepalive_disp,
            )
        )

    widths = [
        max(len(headers[col]), max(len(row[col]) for row in rows))
        for col in range(len(headers))
    ]
    header_line = "  ".join(headers[col].ljust(widths[col]) for col in range(len(headers)))
    sep_line = "  ".join("-" * widths[col] for col in range(len(headers)))
    body_lines = [
        "  ".join(row[col].ljust(widths[col]) for col in range(len(headers)))
        for row in rows
    ]

    sample_name = records[0].get("name") or "<runtimes/id>"
    lines = [
        f"Active Colab Runtimes ({len(records)}):",
        header_line,
        sep_line,
        *body_lines,
        "",
        "Usage hints:",
        f"  Train:   .venv/bin/python vision_training/start_training.py --config <config.json> --existing-runtime {sample_name}",
        f"  Release: .venv/bin/python vision_training/colab_runtime_manager.py release {sample_name}",
    ]
    if any_long_keepalive:
        lines.append(
            "  Cancel keep-alive training: .venv/bin/python vision_training/colab_runtime_manager.py cancel-long-keepalive"
        )
    return "\n".join(lines)


def _build_client_from_args(
    args: argparse.Namespace,
    *,
    access_token_override: Optional[str] = None,
) -> ColabRestClient:
    """Construct an authenticated ColabRestClient from parsed CLI arguments."""
    raw_token_file = getattr(args, "token_file", None)
    token_file = Path(raw_token_file).expanduser() if raw_token_file else None
    raw_access_token = getattr(args, "access_token", None)
    access_token = access_token_override if access_token_override is not None else raw_access_token
    return _create_rest_client(
        access_token=access_token,
        token_file=token_file,
        quota_project=getattr(args, "quota_project", None),
        api_base_url=getattr(args, "api_base_url", None) or COLAB_API_BASE,
    )


def _reject_auth_flags_if_present(args: argparse.Namespace, context_label: str) -> Optional[str]:
    """Return an error string if shared auth/API flags were explicitly supplied in a local-only context."""
    vars_args = vars(args)
    flag_map = (
        ("access_token", "--acc-tok"),
        ("token_file", "--tok"),
        ("quota_project", "--quota"),
        ("api_base_url", "--api"),
    )
    if "_explicit_flags" in vars_args:
        explicit_flags = vars_args["_explicit_flags"]
        used = [flag for attr, flag in flag_map if attr in explicit_flags]
    else:
        used = [flag for attr, flag in flag_map if attr in vars_args and vars_args[attr] is not None]
    if used:
        return f"{', '.join(used)} cannot be used with {context_label}."
    return None


def _validate_positive_finite(value: float, flag_name: str) -> Optional[str]:
    if not math.isfinite(value) or value <= 0:
        return f"{flag_name} must be a finite number > 0, got: {value}"
    return None


def _validate_non_negative_finite(value: float, flag_name: str) -> Optional[str]:
    if not math.isfinite(value) or value < 0:
        return f"{flag_name} must be a finite number >= 0, got: {value}"
    return None


class _TeeStream:
    """Mirror writes to a primary stream and a secondary log file."""

    def __init__(self, primary: TextIO, secondary: TextIO) -> None:
        self._primary = primary
        self._secondary = secondary

    def write(self, data: str) -> int:
        written = self._primary.write(data)
        self._secondary.write(data)
        return written

    def flush(self) -> None:
        self._primary.flush()
        self._secondary.flush()

    def isatty(self) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._primary, name)


class _ThreadLocalStreamRouter:
    """Thread-safe stream wrapper routing writes to a per-thread stream or default stream."""

    def __init__(self, default_stream: TextIO) -> None:
        self._default = default_stream
        self._local = threading.local()

    def _target(self) -> TextIO:
        target = getattr(self._local, "target", None)
        return target if target is not None else self._default

    @contextlib.contextmanager
    def route_to(self, stream: TextIO):
        prev = getattr(self._local, "target", None)
        self._local.target = stream
        try:
            yield
        finally:
            self._local.target = prev

    def write(self, data: str) -> int:
        return self._target().write(data)

    def flush(self) -> None:
        self._target().flush()

    def isatty(self) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._default, name)


# ---------------------------------------------------------------------------
# Long-term keep-alive packaging & isolated remote detector training script
# ---------------------------------------------------------------------------


def _collect_and_validate_keepalive_dataset(
    data_dir: Path,
) -> Tuple[List[Tuple[Path, str]], Dict[str, int]]:
    """Collect all keep-alive dataset files (``tile/`` + ``table/``) and validate ``table/`` for detector training."""
    resolved_dir = Path(data_dir).expanduser().resolve()
    dataset_files = collect_dataset_files(resolved_dir)
    if not dataset_files:
        raise ValueError(f"Keep-alive dataset directory contains no dataset files: {resolved_dir}")

    tile_classes: set[str] = set()
    tile_image_count = 0
    table_file_count = 0
    table_image_count = 0
    table_annotation_count = 0
    total_image_count = 0
    table_images_by_parent: Dict[PurePosixPath, Dict[str, str]] = {}
    table_box_files: List[Tuple[PurePosixPath, str]] = []

    for file_path, rel_arc in dataset_files:
        norm_rel = rel_arc.replace("\\", "/").lstrip("/")
        rel_posix = PurePosixPath(norm_rel)
        parts = rel_posix.parts
        is_image = file_path.suffix.lower() in IMAGE_EXTENSIONS
        if is_image:
            total_image_count += 1

        if len(parts) >= 3 and parts[0] == "tile" and is_image:
            tile_classes.add(parts[1])
            tile_image_count += 1
        elif len(parts) >= 2 and parts[0] == "table":
            table_file_count += 1
            if is_image:
                table_image_count += 1
                stem = rel_posix.stem
                base_stem = stem[:-4] if stem.endswith("_raw") else stem
                parent_map = table_images_by_parent.setdefault(rel_posix.parent, {})
                if base_stem not in parent_map or stem.endswith("_raw"):
                    parent_map[base_stem] = norm_rel
            elif rel_posix.name.endswith("_boxes.txt"):
                table_annotation_count += 1
                base_stem = rel_posix.name[: -len("_boxes.txt")]
                table_box_files.append((rel_posix.parent, base_stem))

    table_dir = resolved_dir / "table"
    if not table_dir.is_dir():
        raise ValueError(
            f"Keep-alive dataset is missing required 'table/' subdirectory for detector training: {resolved_dir}"
        )

    paired_table_samples = sum(
        1
        for parent, base_stem in table_box_files
        if base_stem in table_images_by_parent.get(parent, {})
    )
    if table_image_count == 0 or table_annotation_count == 0 or paired_table_samples == 0:
        raise ValueError(
            f"Keep-alive dataset 'table/' directory must contain paired table images and '*_boxes.txt' "
            f"annotations for detector training: {table_dir} "
            f"(found images={table_image_count}, boxes={table_annotation_count}, paired={paired_table_samples})."
        )

    dataset_stats = {
        "dataset_files": len(dataset_files),
        "dataset_images": total_image_count,
        "dataset_classes": len(tile_classes),
        "tile_images": tile_image_count,
        "tile_classes": len(tile_classes),
        "table_files": table_file_count,
        "table_images": table_image_count,
        "table_annotations": table_annotation_count,
        "table_samples": paired_table_samples,
    }
    return dataset_files, dataset_stats


def build_keepalive_training_package(
    repo_root: Path,
    staging_dir: Path,
    *,
    data_dir: Optional[Path] = None,
    config_path: Optional[Path] = None,
    accelerator: Optional[str] = None,
) -> Tuple[Path, Dict[str, int]]:
    """Package training code, validated config, independent keep-alive dataset (tile/ + table/), and patched notebook.

    Writes ``<staging_dir>/keepalive_training_package.zip`` and NEVER touches
    ``vision_training/build/`` or ``vision_training/outputs/``.
    """
    resolved_repo = Path(repo_root).resolve()
    resolved_staging = Path(staging_dir).expanduser().resolve()
    resolved_staging.mkdir(parents=True, exist_ok=True)

    vision_dir = resolved_repo / "vision_training"
    cnn_dir = vision_dir / "cnn"
    if not cnn_dir.is_dir():
        raise FileNotFoundError(f"Missing CNN package directory: {cnn_dir}")
    train_script = vision_dir / "train_cnn.py"
    if not train_script.is_file():
        raise FileNotFoundError(f"Missing required training script: {train_script}")
    nb_template = vision_dir / "colab_train_cnn.ipynb"
    if not nb_template.is_file():
        raise FileNotFoundError(f"Missing Colab notebook template: {nb_template}")

    resolved_data_dir = (
        Path(data_dir).expanduser().resolve()
        if data_dir is not None
        else (resolved_repo / "vision_training" / "keepalive_data_set").resolve()
    )
    resolved_config_path = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else (resolved_repo / "vision_training" / "configs" / "keepalive_detector_5epochs.json").resolve()
    )

    validate_training_config(resolved_config_path, stage="detector")
    dataset_files, dataset_stats = _collect_and_validate_keepalive_dataset(resolved_data_dir)

    config_arcname = resolve_bundle_config_arcname(resolved_config_path, resolved_repo)
    staged_nb_path = resolved_staging / "colab_train_cnn.ipynb"
    patch_colab_notebook(
        template_path=nb_template,
        dest_path=staged_nb_path,
        config_path=config_arcname,
        stage="detector",
        drive_mount_method="none",
        accelerator=accelerator,
    )

    package_path = resolved_staging / KEEPALIVE_PACKAGE_FILENAME
    code_count = 0
    total_files = 0

    try:
        with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            # 1) Training code: vision_training/cnn/*.py + vision_training/train_cnn.py
            for py_file in sorted(cnn_dir.glob("*.py")):
                zf.write(py_file, arcname=f"vision_training/cnn/{py_file.name}")
                code_count += 1
                total_files += 1
            zf.write(train_script, arcname="vision_training/train_cnn.py")
            code_count += 1
            total_files += 1

            # 2) Validated training config JSON
            zf.write(resolved_config_path, arcname=config_arcname)
            total_files += 1

            # 3) Patched colab_train_cnn.ipynb (stage="detector", drive_mount_method="none")
            zf.write(staged_nb_path, arcname="vision_training/colab_train_cnn.ipynb")
            total_files += 1

            # 4) Independent keep-alive dataset (full tile/ + table/ including *_boxes.txt; NO Google Drive dependency)
            for file_path, rel_arc in dataset_files:
                norm_rel = rel_arc.replace("\\", "/").lstrip("/")
                zf.write(file_path, arcname=f"vision_training/keepalive_data_set/{norm_rel}")
                total_files += 1
    finally:
        try:
            staged_nb_path.unlink(missing_ok=True)
        except OSError:
            pass

    stats = {
        "code_files": code_count,
        **dataset_stats,
        "total_files": total_files,
    }
    return package_path, stats


def build_keepalive_training_script(
    config_arcname: str,
    *,
    runtime_variant: str = "GPU",
) -> str:
    """Generate an isolated Colab remote Python script for periodic keep-alive detector training.

    Extracts ``keepalive_training_package.zip`` into ``/content/keepalive_work/`` (never touching
    ``/content/mahjong_cnn_work/`` or Google Drive), auto-detects GPU/TPU, runs ``train_cnn.py``
    in its own process group with Linux ``PR_SET_PDEATHSIG(SIGKILL)`` + signal forwarding so
    kernel interrupt/deletion immediately terminates ``train_cnn.py`` and frees GPU/TPU, collects
    NO outputs back, and removes ``/content/keepalive_work/`` in ``finally``.
    """
    norm_config = str(config_arcname or "").strip()
    if not norm_config:
        raise ValueError("config_arcname must not be empty.")
    norm_variant = _strip_variant_prefix(runtime_variant) or "GPU"

    return f'''
import ctypes
import importlib
import os
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import traceback
import zipfile
from pathlib import Path, PurePosixPath

TRAIN_CONFIG = {norm_config!r}
RUNTIME_VARIANT = {norm_variant!r}
ROOT_DIR = Path("/content") if Path("/content").is_dir() else Path.cwd()
PACKAGE_CANDIDATES = []
for _cand in (
    ROOT_DIR / {KEEPALIVE_PACKAGE_FILENAME!r},
    Path("/content") / {KEEPALIVE_PACKAGE_FILENAME!r},
    Path.cwd() / {KEEPALIVE_PACKAGE_FILENAME!r},
):
    if _cand not in PACKAGE_CANDIDATES:
        PACKAGE_CANDIDATES.append(_cand)

WORK_DIR = ROOT_DIR / {KEEPALIVE_REMOTE_WORK_DIR!r}
OUTPUT_DIR = WORK_DIR / "outputs"
_active_proc = None
_prev_sigint = None
_prev_sigterm = None


def _kill_proc_group(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=3.0)
        return
    except Exception:
        pass
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


def _set_pdeathsig() -> None:
    # Ensure child dies immediately with SIGKILL if the Jupyter kernel process is killed/deleted.
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


def _handle_cancel_signal(signum, _frame) -> None:
    _kill_proc_group(_active_proc)
    raise KeyboardInterrupt(f"Keep-alive training interrupted by signal {{signum}}")


def _safe_extract_package(zip_path: Path, dest_dir: Path) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = dest_dir.resolve()
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            raw_name = info.filename.replace("\\\\", "/")
            if not raw_name or raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                raise ValueError(f"Unsafe archive member path: {{info.filename}}")
            parts = [p for p in PurePosixPath(raw_name).parts if p not in ("", ".")]
            if any(p == ".." for p in parts):
                raise ValueError(f"Unsafe parent traversal in archive member: {{info.filename}}")
            if info.is_dir() or not parts:
                continue
            dest_path = (resolved_root / Path(*parts)).resolve()
            try:
                dest_path.relative_to(resolved_root)
            except ValueError as exc:
                raise ValueError(f"Archive member escapes keepalive work directory: {{info.filename}}") from exc
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fh, dest_path.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)
            extracted += 1
    return extracted


def _detect_tpu_hardware() -> bool:
    if str(os.environ.get("PJRT_DEVICE", "")).strip().upper() == "TPU":
        return True
    for _k in ("COLAB_TPU_ADDR", "TPU_NAME", "XRT_TPU_CONFIG", "TPU_ACCELERATOR_TYPE"):
        if str(os.environ.get(_k, "")).strip():
            return True
    if Path("/dev/accel0").exists():
        return True
    _pci_dir = Path("/sys/bus/pci/devices")
    if _pci_dir.is_dir():
        for _vf in _pci_dir.glob("*/vendor"):
            try:
                if _vf.read_text(encoding="utf-8", errors="ignore").strip().lower() == "0x1ae0":
                    return True
            except OSError:
                continue
    return False


def _probe_tpu_backend():
    _probe_code = textwrap.dedent("""
        import importlib
        import os
        import torch

        os.environ.setdefault("PJRT_DEVICE", "TPU")
        imported_torch_tpu = False
        try:
            importlib.import_module("torch_tpu")
            imported_torch_tpu = True
        except ImportError:
            pass

        accel_is_tpu = False
        accel_mod = getattr(torch, "accelerator", None)
        if accel_mod is not None:
            try:
                is_avail = getattr(accel_mod, "is_available", None)
                curr_acc = getattr(accel_mod, "current_accelerator", None)
                if callable(is_avail) and is_avail() and callable(curr_acc):
                    acc = curr_acc()
                    if getattr(acc, "type", "") == "tpu":
                        accel_is_tpu = True
            except Exception:
                pass

        if imported_torch_tpu or accel_is_tpu or (getattr(torch, "tpu", None) is not None):
            try:
                dev = torch.device("tpu")
                torch.zeros(1, device=dev)
                print("TPU_PROBE_RESULT:torch_tpu:" + str(dev))
                raise SystemExit(0)
            except Exception:
                pass

        try:
            import torch_xla
            dev = torch_xla.device() if hasattr(torch_xla, "device") else None
            if dev is None:
                import torch_xla.core.xla_model as xm
                dev = xm.xla_device()
            hw_type = ""
            try:
                import torch_xla.runtime as xr
                hw_type = str(xr.device_type() or "")
            except Exception:
                pass
            if (not hw_type) or ("TPU" in hw_type.upper()):
                print("TPU_PROBE_RESULT:torch_xla:" + str(dev))
                raise SystemExit(0)
        except Exception:
            pass
    """)
    proc = subprocess.run(
        [sys.executable, "-c", _probe_code],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("TPU_PROBE_RESULT:"):
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[1]:
                return parts[1], parts[2]
    return None, None


def _run_subprocess_isolated(cmd, *, cwd=None) -> int:
    global _active_proc
    env = {{**os.environ, "PYTHONUNBUFFERED": "1"}}
    popen_kwargs = {{
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "bufsize": 1,
        "env": env,
    }}
    if cwd is not None:
        popen_kwargs["cwd"] = str(cwd)
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
        popen_kwargs["preexec_fn"] = _set_pdeathsig
    proc = subprocess.Popen(cmd, **popen_kwargs)
    _active_proc = proc
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        return int(proc.wait())
    except BaseException:
        _kill_proc_group(proc)
        raise
    finally:
        _kill_proc_group(proc)
        _active_proc = None


try:
    for _sig_name in ("SIGINT", "SIGTERM"):
        _sig = getattr(signal, _sig_name, None)
        if _sig is not None:
            try:
                _prev = signal.signal(_sig, _handle_cancel_signal)
                if _sig_name == "SIGINT":
                    _prev_sigint = _prev
                else:
                    _prev_sigterm = _prev
            except (OSError, ValueError):
                pass

    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR, ignore_errors=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pkg_path = next((p for p in PACKAGE_CANDIDATES if p.is_file()), None)
    if pkg_path is None:
        raise FileNotFoundError("keepalive_training_package.zip not found in /content or CWD.")

    print(f"[keepalive-train] Extracting {{pkg_path}} -> {{WORK_DIR}}", flush=True)
    _safe_extract_package(pkg_path, WORK_DIR)

    has_gpu = bool(shutil.which("nvidia-smi"))
    has_tpu_hw = _detect_tpu_hardware()
    is_tpu_runtime = (RUNTIME_VARIANT == "TPU") or (has_tpu_hw and not has_gpu)
    if is_tpu_runtime:
        os.environ.setdefault("PJRT_DEVICE", "TPU")
        print(f"[keepalive-train] TPU runtime detected (variant={{RUNTIME_VARIANT}}).", flush=True)
        _tpu_backend, _tpu_dev = _probe_tpu_backend()
        if _tpu_backend is None:
            print("[keepalive-train] Installing torch_tpu...", flush=True)
            if _run_subprocess_isolated([sys.executable, "-m", "pip", "install", "-q", "torch_tpu"]) == 0:
                _tpu_backend, _tpu_dev = _probe_tpu_backend()
        if _tpu_backend is None:
            print("[keepalive-train] Installing torch_xla[tpu]...", flush=True)
            if _run_subprocess_isolated([sys.executable, "-m", "pip", "install", "-q", "torch_xla[tpu]"]) == 0:
                _tpu_backend, _tpu_dev = _probe_tpu_backend()
        if _tpu_backend is None:
            raise RuntimeError("TPU runtime detected, but neither torch_tpu nor torch_xla initialized a TPU device.")
        print(f"[keepalive-train] TPU backend ready: {{_tpu_backend}} ({{_tpu_dev}})", flush=True)
    elif has_gpu:
        print("[keepalive-train] GPU runtime detected.", flush=True)
    else:
        print("[keepalive-train] CPU runtime detected.", flush=True)

    _missing_pkgs = []
    for _mod_name, _pip_name in (
        ("numpy", "numpy"),
        ("cv2", "opencv-python-headless"),
        ("matplotlib", "matplotlib"),
    ):
        try:
            importlib.import_module(_mod_name)
        except Exception:
            _missing_pkgs.append(_pip_name)
    if _missing_pkgs:
        print("[keepalive-train] Installing missing packages: " + ", ".join(_missing_pkgs), flush=True)
        _rc_pip = _run_subprocess_isolated([sys.executable, "-m", "pip", "install", "-q", *_missing_pkgs])
        if _rc_pip != 0:
            raise RuntimeError(f"pip install failed with exit code {{_rc_pip}}")

    cmd = [
        sys.executable,
        "-u",
        "vision_training/train_cnn.py",
        "--config",
        TRAIN_CONFIG,
        "--stage",
        "detector",
        "--data-dir",
        "vision_training/keepalive_data_set",
        "--output-dir",
        str(OUTPUT_DIR),
    ]
    if is_tpu_runtime:
        cmd.extend(["--device", "tpu"])

    print("[keepalive-train] Running: " + " ".join(cmd), flush=True)
    rc_train = _run_subprocess_isolated(cmd, cwd=WORK_DIR)
    if rc_train != 0:
        raise RuntimeError(f"Keep-alive train_cnn.py failed with exit code {{rc_train}}")
    print("[keepalive-train] Detector keep-alive cycle completed successfully (no outputs collected).", flush=True)
except KeyboardInterrupt:
    print("[keepalive-train] Cancelled via interrupt.", flush=True)
    raise
except Exception:
    traceback.print_exc()
    raise
finally:
    _kill_proc_group(_active_proc)
    if _prev_sigint is not None:
        try:
            signal.signal(signal.SIGINT, _prev_sigint)
        except (OSError, ValueError):
            pass
    if _prev_sigterm is not None:
        try:
            signal.signal(signal.SIGTERM, _prev_sigterm)
        except (OSError, ValueError):
            pass
    shutil.rmtree(WORK_DIR, ignore_errors=True)
'''.strip()


# ---------------------------------------------------------------------------
# Acquire Core (shared by foreground mode and daemon worker threads)
# ---------------------------------------------------------------------------


def _run_acquire_core_with_raw(
    args: argparse.Namespace,
    *,
    stop_event: Optional[threading.Event] = None,
    redirect_stdout_to_stderr: bool = False,
    on_attempt: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Dict[str, Any], Optional[Path], Dict[str, Any], ColabRestClient]:
    """Run spec selection, wait/retry provisioning, normalization, and optional --out-file write."""
    if stop_event is not None and stop_event.is_set():
        raise _AcquireStoppedError("Acquisition stopped before provisioning started.")

    env_token = os.environ.pop(_ENV_DAEMON_ACCESS_TOKEN, None)
    raw_access_token = getattr(args, "access_token", None)
    effective_token = (
        raw_access_token
        if (raw_access_token and str(raw_access_token).strip())
        else env_token
    )
    accelerator = str(args.accelerator or "").strip()
    runtime_id = args.runtime_id.strip() if args.runtime_id and args.runtime_id.strip() else None

    sleep_fn = None
    if stop_event is not None:

        def _interruptible_sleep(secs: float) -> None:
            if stop_event.is_set():
                raise _AcquireStoppedError("Acquisition stopped by user request.")
            deadline = time.monotonic() + max(0.0, secs)
            while True:
                if stop_event.is_set():
                    raise _AcquireStoppedError("Acquisition stopped by user request.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                if stop_event.wait(timeout=min(0.2, remaining)):
                    raise _AcquireStoppedError("Acquisition stopped by user request.")

        sleep_fn = _interruptible_sleep

    rest_client = _build_client_from_args(args, access_token_override=effective_token)
    ctx = contextlib.redirect_stdout(sys.stderr) if redirect_stdout_to_stderr else contextlib.nullcontext()
    with ctx:
        spec_key = rest_client.select_runtime_spec(
            accelerator=accelerator,
            high_mem=args.high_mem,
        )
        if stop_event is not None and stop_event.is_set():
            raise _AcquireStoppedError("Acquisition stopped before provisioning request.")
        runtime = provision_runtime_with_wait(
            rest_client,
            spec_key,
            runtime_id=runtime_id,
            wait_timeout=args.wait_timeout,
            wait_interval=args.wait_interval,
            wait_retries=args.wait_retries,
            sleep_fn=sleep_fn,
            on_attempt=on_attempt,
        )

    record = normalize_runtime_record(runtime, fallback_spec=spec_key)
    saved_path: Optional[Path] = None
    if args.out_file:
        saved_path = write_json_file(Path(args.out_file), record)
    return record, saved_path, runtime, rest_client


def _run_acquire_core(
    args: argparse.Namespace,
    *,
    stop_event: Optional[threading.Event] = None,
    redirect_stdout_to_stderr: bool = False,
    on_attempt: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Dict[str, Any], Optional[Path]]:
    """Run spec selection, wait/retry provisioning, normalization, and optional --out-file write."""
    record, saved_path, _, _ = _run_acquire_core_with_raw(
        args,
        stop_event=stop_event,
        redirect_stdout_to_stderr=redirect_stdout_to_stderr,
        on_attempt=on_attempt,
    )
    return record, saved_path


def _notify_live_daemon_register_runtime(
    state_dir: Path,
    raw_runtime: Dict[str, Any],
    args: argparse.Namespace,
) -> bool:
    """Best-effort register a foreground-acquired runtime when a live daemon has armed long-keepalive.

    Never spawns a new daemon. Returns True if an armed long-keepalive auto-activated.
    """
    daemon_info = _probe_live_daemon_info(state_dir, timeout=1.5)
    if daemon_info is None:
        return False
    try:
        h_code, health = _daemon_ipc_request(daemon_info, "GET", "/health", timeout=1.5)
        long_ka = health.get("long_keepalive") if (h_code == 200 and isinstance(health, dict)) else None
        if not (isinstance(long_ka, dict) and long_ka.get("enabled") and long_ka.get("armed")):
            return False
    except _DaemonIpcError:
        return False
    token_file = (
        str(Path(args.token_file).expanduser().resolve())
        if getattr(args, "token_file", None) and str(args.token_file).strip()
        else None
    )
    access_token = (
        args.access_token
        if (getattr(args, "access_token", None) and str(args.access_token).strip())
        else None
    )
    quota_project = (
        str(args.quota_project).strip()
        if getattr(args, "quota_project", None) and str(args.quota_project).strip()
        else None
    )
    api_base_url = str(getattr(args, "api_base_url", None) or COLAB_API_BASE)
    try:
        code, payload = _daemon_ipc_request(
            daemon_info,
            "POST",
            "/register-runtime",
            body={
                "runtime": raw_runtime,
                "access_token": access_token,
                "token_file": token_file,
                "quota_project": quota_project,
                "api_base_url": api_base_url,
            },
            timeout=10.0,
        )
        if code == 200 and isinstance(payload, dict):
            return bool(payload.get("long_keepalive_auto_started"))
    except _DaemonIpcError:
        pass
    return False


def _run_acquire_foreground(args: argparse.Namespace) -> int:
    """Synchronously acquire a persistent Colab runtime in the foreground."""
    log_fh: Optional[TextIO] = None
    state_dir = _resolve_state_dir(getattr(args, "state_dir", None))
    try:
        if args.log_file:
            log_path = Path(args.log_file).expanduser().resolve()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = log_path.open("a", encoding="utf-8")

        if log_fh is not None:
            tee_err = _TeeStream(sys.stderr, log_fh)
            tee_out: TextIO = sys.stdout if args.json else _TeeStream(sys.stdout, log_fh)
            with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
                record, saved_path, raw_runtime, _ = _run_acquire_core_with_raw(
                    args, redirect_stdout_to_stderr=bool(args.json)
                )
                lk_auto_started = _notify_live_daemon_register_runtime(state_dir, raw_runtime, args)
                if args.json:
                    formatted = json.dumps(record, indent=2, ensure_ascii=False)
                    log_fh.write(formatted + "\n")
                    log_fh.flush()
                    print(formatted)
                else:
                    print(
                        format_runtime_detail(
                            record,
                            heading="Acquired Colab runtime (kept alive until explicitly released):",
                            include_hints=True,
                            out_file=saved_path,
                        )
                    )
                    if lk_auto_started:
                        print(
                            f"Auto-started armed long-term keep-alive on {record.get('name') or '?'} "
                            "via singleton daemon."
                        )
        else:
            record, saved_path, raw_runtime, _ = _run_acquire_core_with_raw(
                args, redirect_stdout_to_stderr=bool(args.json)
            )
            lk_auto_started = _notify_live_daemon_register_runtime(state_dir, raw_runtime, args)
            if args.json:
                print(json.dumps(record, indent=2, ensure_ascii=False))
            else:
                print(
                    format_runtime_detail(
                        record,
                        heading="Acquired Colab runtime (kept alive until explicitly released):",
                        include_hints=True,
                        out_file=saved_path,
                    )
                )
                if lk_auto_started:
                    print(
                        f"Auto-started armed long-term keep-alive on {record.get('name') or '?'} "
                        "via singleton daemon."
                    )
        return 0
    except (ColabApiError, ValueError, OSError) as exc:
        err_line = f"ERROR: {exc}"
        print(err_line, file=sys.stderr)
        if log_fh is not None:
            try:
                log_fh.write(err_line + "\n")
                log_fh.flush()
            except OSError:
                pass
        return 1
    finally:
        if log_fh is not None:
            log_fh.close()


# ---------------------------------------------------------------------------
# Persistent Singleton Background Daemon
# ---------------------------------------------------------------------------


@dataclass
class _AuthConfig:
    """In-memory-only Colab auth configuration (NEVER serialized to disk or logs)."""

    access_token: Optional[str] = None
    token_file: Optional[str] = None
    quota_project: Optional[str] = None
    api_base_url: str = COLAB_API_BASE

    def build_rest_client(self) -> ColabRestClient:
        token_path = Path(self.token_file).expanduser() if self.token_file else None
        return _create_rest_client(
            access_token=self.access_token if (self.access_token and self.access_token.strip()) else None,
            token_file=token_path,
            quota_project=self.quota_project,
            api_base_url=self.api_base_url or COLAB_API_BASE,
        )


@dataclass
class _AcquireJobEntry:
    """In-memory handle for an in-flight acquire job thread managed by the singleton daemon."""

    job_id: str
    accelerator: str
    job_file: Path
    log_file: Path
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: Optional[threading.Thread] = None


@dataclass
class _ManagedRuntimeEntry:
    """In-memory tracking entry for a Colab runtime kept alive by the singleton daemon."""

    name: str
    record: Dict[str, Any]
    auth: _AuthConfig
    rest_client: ColabRestClient
    jupyter: Optional[ColabJupyterClient] = None
    expire_time: Optional[datetime] = None
    keepalive_session_id: Optional[str] = None
    keepalive_kernel_id: Optional[str] = None
    registered_at: str = field(default_factory=_utc_now_iso)
    last_keepalive_at: Optional[str] = None
    last_keepalive_status: Optional[str] = None
    last_keepalive_error: Optional[str] = None
    token_refresh_count: int = 0
    heartbeat_count: int = 0
    next_heartbeat_mono: float = 0.0
    next_refresh_cooldown_mono: float = 0.0

    def to_sanitized_dict(self) -> Dict[str, Any]:
        """Serialize strictly sanitized metadata (NEVER contains access_token or proxy_token)."""
        return {
            "name": self.name,
            "runtime_id": self.record.get("runtime_id") or "",
            "variant": self.record.get("variant") or "",
            "accelerator": self.record.get("accelerator") or "",
            "shape": self.record.get("shape") or "",
            "state": self.record.get("state") or "",
            "expire_time": self.record.get("expire_time") or "",
            "has_connection_info": bool(self.record.get("has_connection_info")),
            "registered_at": self.registered_at,
            "last_keepalive_at": self.last_keepalive_at,
            "last_keepalive_status": self.last_keepalive_status,
            "last_keepalive_error": self.last_keepalive_error,
            "keepalive_session_id": self.keepalive_session_id,
            "keepalive_kernel_id": self.keepalive_kernel_id,
            "token_refresh_count": self.token_refresh_count,
            "heartbeat_count": self.heartbeat_count,
        }


# 目前只支持保活一个实例（单实例长期训练保活状态）。
# TODO(multi-instance-long-keepalive): 如需同时对多个 Colab 实例启用长期定期训练保活，
# 将 SingletonRuntimeDaemon._long_keepalive 重构为 Dict[str, _LongKeepAliveState]
# （按 canonical runtime name 索引），每个实例各自持有独立的 cancel_event、worker_thread、
# _active_jupyter 与独立日志文件（logs/long_keepalive_<runtime_id>.log），并让
# cancel-long-keepalive / POST /long-keepalive/cancel 支持按 runtime_name 或 --all 取消。
@dataclass
class _LongKeepAliveState:
    """Single-instance long-term periodic detector training keep-alive state."""

    enabled: bool = False
    armed: bool = False
    runtime_name: Optional[str] = None
    interval: float = DEFAULT_LONG_KEEPALIVE_INTERVAL
    immediate: bool = False
    data_dir: Optional[str] = None
    config_path: Optional[str] = None
    armed_at: Optional[str] = None
    started_at: Optional[str] = None
    next_run_at: Optional[str] = None
    last_run_started_at: Optional[str] = None
    last_run_finished_at: Optional[str] = None
    last_run_status: Optional[str] = None
    last_error: Optional[str] = None
    cycles_completed: int = 0
    training_active: bool = False
    training_session_id: Optional[str] = None
    training_kernel_id: Optional[str] = None
    log_file: Optional[str] = None
    # Non-serialized runtime handles kept strictly in RAM:
    cancel_event: Optional[threading.Event] = None
    worker_thread: Optional[threading.Thread] = None
    active_jupyter: Optional[ColabJupyterClient] = None

    def to_sanitized_dict(self) -> Dict[str, Any]:
        """Serialize strictly sanitized long-keepalive state (no tokens or thread handles)."""
        return {
            "enabled": bool(self.enabled),
            "armed": bool(self.armed),
            "runtime_name": self.runtime_name,
            "interval": float(self.interval),
            "immediate": bool(self.immediate),
            "data_dir": self.data_dir,
            "config_path": self.config_path,
            "armed_at": self.armed_at,
            "started_at": self.started_at,
            "next_run_at": self.next_run_at,
            "last_run_started_at": self.last_run_started_at,
            "last_run_finished_at": self.last_run_finished_at,
            "last_run_status": self.last_run_status,
            "last_error": self.last_error,
            "cycles_completed": int(self.cycles_completed),
            "training_active": bool(self.training_active),
            "training_session_id": self.training_session_id,
            "training_kernel_id": self.training_kernel_id,
            "log_file": self.log_file,
        }


def _parse_runtime_expire_time(raw_runtime: Dict[str, Any], record: Dict[str, Any]) -> Optional[datetime]:
    """Parse expireTime from a raw runtime payload or normalized record."""
    conn = raw_runtime.get("connectionInfo") if isinstance(raw_runtime, dict) else None
    if not isinstance(conn, dict) and isinstance(raw_runtime, dict):
        conn = raw_runtime.get("connection_info")
    raw_exp = ""
    if isinstance(conn, dict):
        raw_exp = str(conn.get("expireTime") or conn.get("expire_time") or "").strip()
    if not raw_exp and isinstance(raw_runtime, dict):
        raw_exp = str(raw_runtime.get("expireTime") or raw_runtime.get("expire_time") or "").strip()
    if not raw_exp:
        raw_exp = str(record.get("expire_time") or "").strip()
    if not raw_exp:
        return None
    try:
        return _parse_rfc3339(raw_exp)
    except ValueError:
        return None


def _try_build_jupyter_client(
    rest_client: ColabRestClient,
    raw_runtime: Dict[str, Any],
    *,
    timeout: float = 60.0,
) -> Optional[ColabJupyterClient]:
    """Construct a ColabJupyterClient if raw_runtime has complete connectionInfo, else return None."""
    if not isinstance(raw_runtime, dict):
        return None
    conn = raw_runtime.get("connectionInfo")
    if not isinstance(conn, dict):
        return None
    url = str(conn.get("url") or conn.get("proxyUrl") or "").strip()
    token = str(conn.get("token") or "").strip()
    if not url or not token:
        return None
    try:
        return ColabJupyterClient(rest_client=rest_client, runtime=raw_runtime, timeout=timeout)
    except ColabApiError:
        return None


class _DaemonThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _SingletonRuntimeDaemon:
    """Persistent singleton background daemon managing acquire jobs, normal keep-alive, and long keep-alive."""

    def __init__(
        self,
        state_dir: Path,
        *,
        keepalive_interval: float,
        stdout_router: _ThreadLocalStreamRouter,
        stderr_router: _ThreadLocalStreamRouter,
        default_log_stream: TextIO,
    ) -> None:
        self.state_dir = state_dir.resolve()
        self.keepalive_interval = float(keepalive_interval)
        self.stdout_router = stdout_router
        self.stderr_router = stderr_router
        self._default_log_stream = default_log_stream

        self.pid = os.getpid()
        self.pgid: Optional[int] = None
        if hasattr(os, "getpgid"):
            try:
                self.pgid = os.getpgid(0)
            except OSError:
                self.pgid = None

        self.host = "127.0.0.1"
        self.port = 0
        self.ipc_token = secrets.token_hex(32)
        self.started_at = _utc_now_iso()
        self.log_file = _daemon_log_path(self.state_dir)

        self._lock = threading.RLock()
        self._shutdown_event = threading.Event()
        self._keepalive_wake_event = threading.Event()
        self._shutting_down = False

        self._acquire_jobs: Dict[str, _AcquireJobEntry] = {}
        self._managed_runtimes: Dict[str, _ManagedRuntimeEntry] = {}

        # 目前只支持保活一个实例：单个 _LongKeepAliveState 跟踪唯一启用的长期训练保活目标。
        # TODO(multi-instance-long-keepalive): 扩展为 Dict[str, _LongKeepAliveState] 以支持多实例并发长期保活。
        self._long_keepalive = _LongKeepAliveState()

        self._keepalive_thread: Optional[threading.Thread] = None
        self._httpd: Optional[_DaemonThreadingHTTPServer] = None

    def _log(self, msg: str) -> None:
        line = f"[{_utc_now_iso()}] [daemon pid={self.pid}] {msg}\n"
        try:
            self._default_log_stream.write(line)
            self._default_log_stream.flush()
        except OSError:
            pass

    def _build_state_payload(self, *, include_ipc_token: bool) -> Dict[str, Any]:
        with self._lock:
            payload: Dict[str, Any] = {
                "pid": self.pid,
                "pgid": self.pgid,
                "host": self.host,
                "port": self.port,
                "state_dir": str(self.state_dir),
                "log_file": str(self.log_file),
                "started_at": self.started_at,
                "updated_at": _utc_now_iso(),
                "keepalive_interval": self.keepalive_interval,
                "shutting_down": self._shutting_down,
                "active_acquire_jobs": sorted(self._acquire_jobs.keys()),
                "managed_runtimes": {
                    name: entry.to_sanitized_dict()
                    for name, entry in sorted(self._managed_runtimes.items())
                },
                "long_keepalive": self._long_keepalive.to_sanitized_dict(),
            }
            if include_ipc_token:
                payload["ipc_token"] = self.ipc_token
            return payload

    def persist_state(self) -> None:
        """Atomically persist sanitized daemon state to <state_dir>/daemon.json with mode 0600."""
        payload = self._build_state_payload(include_ipc_token=True)
        _write_json_atomic(_daemon_state_path(self.state_dir), payload, mode=0o600)

    def get_health_payload(self) -> Dict[str, Any]:
        """Return sanitized daemon health/status snapshot (never exposes ipc_token or auth tokens)."""
        return self._build_state_payload(include_ipc_token=False)

    # ------------------------------------------------------------------
    # Managed Runtime Registry & Official-Mechanism Normal Keep-Alive
    # ------------------------------------------------------------------

    def _register_runtime_internal(
        self,
        raw_runtime: Dict[str, Any],
        *,
        auth: _AuthConfig,
        rest_client: Optional[ColabRestClient] = None,
        fallback_spec: Optional[Dict[str, Any]] = None,
        trigger_armed_long_keepalive: bool = True,
    ) -> Tuple[Dict[str, Any], bool]:
        """Register or update a Colab runtime for normal keep-alive (auth kept in RAM only).

        Returns ``(sanitized_entry, long_keepalive_auto_started)``. If long-term keep-alive
        was pre-armed and this registers a new runtime, atomically transitions it to active
        on this runtime and starts its scheduler thread.
        """
        record = normalize_runtime_record(raw_runtime, fallback_spec=fallback_spec)
        rt_name = str(record.get("name") or "").strip()
        if not rt_name:
            raise ValueError("Cannot register runtime without a canonical name.")

        client = rest_client if rest_client is not None else auth.build_rest_client()
        expire_dt = _parse_runtime_expire_time(raw_runtime, record)
        now_mono = time.monotonic()

        worker_to_start: Optional[threading.Thread] = None
        activated_log_path: Optional[Path] = None
        activated_interval = 0.0
        activated_immediate = False

        with self._lock:
            existing = self._managed_runtimes.get(rt_name)
            is_new_runtime = existing is None
            if existing is not None:
                # Preserve non-empty spec fields if incoming payload omits them.
                merged_rec = dict(existing.record)
                for key, val in record.items():
                    if key == "has_connection_info":
                        if val:
                            merged_rec[key] = True
                    elif val:
                        merged_rec[key] = val
                existing.record = merged_rec
                existing.auth = auth
                existing.rest_client = client
                if expire_dt is not None:
                    existing.expire_time = expire_dt
                jup = _try_build_jupyter_client(client, raw_runtime)
                if jup is not None:
                    existing.jupyter = jup
                entry = existing
            else:
                jup = _try_build_jupyter_client(client, raw_runtime)
                entry = _ManagedRuntimeEntry(
                    name=rt_name,
                    record=record,
                    auth=auth,
                    rest_client=client,
                    jupyter=jup,
                    expire_time=expire_dt,
                    next_heartbeat_mono=now_mono + self.keepalive_interval,
                )
                self._managed_runtimes[rt_name] = entry

            # If long-term keep-alive was pre-armed, atomically bind & activate on this newly acquired runtime.
            lk = self._long_keepalive
            if (
                trigger_armed_long_keepalive
                and is_new_runtime
                and not self._shutting_down
                and lk.enabled
                and lk.armed
                and not lk.runtime_name
            ):
                worker_to_start, activated_log_path = self._activate_armed_long_keepalive_locked(rt_name)
                activated_interval = float(lk.interval)
                activated_immediate = bool(lk.immediate)

            self.persist_state()
            self._keepalive_wake_event.set()
            sanitized_entry = entry.to_sanitized_dict()
            self._log(
                f"Registered runtime {rt_name} ({entry.record.get('variant')}/{entry.record.get('accelerator')}) "
                f"for normal keep-alive (interval={self.keepalive_interval:g}s)."
            )

        auto_started = worker_to_start is not None
        if worker_to_start is not None:
            if activated_log_path is not None:
                self._append_long_keepalive_log(
                    activated_log_path,
                    f"Auto-activated pre-armed long-term keep-alive on newly acquired runtime {rt_name} "
                    f"(interval={activated_interval:g}s, immediate={activated_immediate}).",
                )
            worker_to_start.start()
            self._log(
                f"Auto-activated pre-armed long-term keep-alive on newly acquired runtime {rt_name} "
                f"(interval={activated_interval:g}s, immediate={activated_immediate})."
            )

        return sanitized_entry, auto_started

    def register_runtime(
        self,
        raw_runtime: Dict[str, Any],
        *,
        auth: _AuthConfig,
        rest_client: Optional[ColabRestClient] = None,
        fallback_spec: Optional[Dict[str, Any]] = None,
        trigger_armed_long_keepalive: bool = True,
    ) -> Dict[str, Any]:
        """Register or update a Colab runtime for normal keep-alive (auth kept in RAM only)."""
        sanitized, _ = self._register_runtime_internal(
            raw_runtime,
            auth=auth,
            rest_client=rest_client,
            fallback_spec=fallback_spec,
            trigger_armed_long_keepalive=trigger_armed_long_keepalive,
        )
        return sanitized

    def unregister_runtimes(self, runtime_names: List[str], *, close_sessions: bool = True) -> List[str]:
        """Untrack one or more runtimes (stopping long-keepalive & closing heartbeat sessions if needed)."""
        removed: List[str] = []
        to_close: List[Tuple[Optional[ColabJupyterClient], Optional[str]]] = []
        need_cancel_long = False

        canonical_names: List[str] = []
        for raw in runtime_names:
            try:
                canonical_names.append(_normalize_canonical_runtime_name(raw))
            except ValueError:
                continue

        with self._lock:
            for rt_name in canonical_names:
                if self._long_keepalive.enabled and self._long_keepalive.runtime_name == rt_name:
                    need_cancel_long = True
                entry = self._managed_runtimes.pop(rt_name, None)
                if entry is not None:
                    removed.append(rt_name)
                    if close_sessions and entry.jupyter is not None and entry.keepalive_session_id:
                        to_close.append((entry.jupyter, entry.keepalive_session_id))
            if removed:
                self.persist_state()

        if need_cancel_long:
            self.cancel_long_keepalive(wait_timeout=10.0)

        for jupyter, sess_id in to_close:
            if jupyter is not None and sess_id:
                try:
                    jupyter.delete_session(sess_id)
                except Exception:
                    pass

        if removed:
            self._log(f"Unregistered runtime(s): {', '.join(removed)}")
        return removed

    def _compute_keepalive_sleep_seconds(self) -> float:
        """Return seconds to sleep before the next keep-alive heartbeat or proactive token refresh."""
        now_mono = time.monotonic()
        now_utc = _utc_now()
        min_wait = self.keepalive_interval
        with self._lock:
            if not self._managed_runtimes:
                return min(self.keepalive_interval, 5.0)
            for entry in self._managed_runtimes.values():
                hb_wait = max(0.0, entry.next_heartbeat_mono - now_mono)
                min_wait = min(min_wait, hb_wait)
                if entry.expire_time is not None:
                    secs_to_exp = (entry.expire_time - now_utc).total_seconds()
                    refresh_wait = max(0.0, secs_to_exp - TOKEN_REFRESH_MARGIN_SECONDS)
                    if refresh_wait <= 0.0 and entry.next_refresh_cooldown_mono > now_mono:
                        refresh_wait = entry.next_refresh_cooldown_mono - now_mono
                    min_wait = min(min_wait, refresh_wait)
        return max(0.05, min_wait)

    def _refresh_managed_runtime_connection(self, entry: _ManagedRuntimeEntry) -> bool:
        """Refresh connectionInfo via GET /v1beta/runtimes/{id}. Returns False if runtime vanished (404)."""
        try:
            updated = entry.rest_client.get_runtime(entry.name)
        except ColabApiError as exc:
            if exc.status_code == 404:
                self._log(f"[keepalive] Runtime {entry.name} returned HTTP 404; untracking automatically.")
                self.unregister_runtimes([entry.name], close_sessions=False)
                return False
            with self._lock:
                entry.last_keepalive_status = "error"
                entry.last_keepalive_error = str(exc)
                entry.next_refresh_cooldown_mono = time.monotonic() + min(self.keepalive_interval, 5.0)
                self.persist_state()
            self._log(f"[keepalive] Failed to refresh runtime {entry.name}: {exc}")
            return False

        if not isinstance(updated, dict):
            return False
        if not updated.get("name"):
            updated = {**updated, "name": entry.name}

        new_rec = normalize_runtime_record(updated, fallback_spec=entry.record)
        new_exp = _parse_runtime_expire_time(updated, new_rec)
        with self._lock:
            merged_rec = dict(entry.record)
            for key, val in new_rec.items():
                if key == "has_connection_info":
                    merged_rec[key] = bool(val)
                elif val:
                    merged_rec[key] = val
            entry.record = merged_rec
            entry.expire_time = new_exp
            entry.token_refresh_count += 1
            if entry.jupyter is not None:
                try:
                    entry.jupyter._apply_runtime(updated)
                except ColabApiError:
                    entry.jupyter = _try_build_jupyter_client(entry.rest_client, updated)
            else:
                entry.jupyter = _try_build_jupyter_client(entry.rest_client, updated)
            # Prevent tight spin if a server returns a static near-expiry timestamp.
            if new_exp is not None and (new_exp - _utc_now()).total_seconds() <= TOKEN_REFRESH_MARGIN_SECONDS:
                entry.next_refresh_cooldown_mono = time.monotonic() + min(self.keepalive_interval, 5.0)
            else:
                entry.next_refresh_cooldown_mono = 0.0
            self.persist_state()
        return True

    def _ensure_keepalive_session(self, entry: _ManagedRuntimeEntry) -> Tuple[str, str]:
        """Ensure dedicated _colab_rm_keepalive.ipynb session exists on the runtime."""
        assert entry.jupyter is not None
        if entry.keepalive_session_id and entry.keepalive_kernel_id:
            return entry.keepalive_session_id, entry.keepalive_kernel_id

        # Try reusing an existing heartbeat session if present.
        try:
            sessions = entry.jupyter.list_sessions()
            for sess in sessions:
                s_name = str(sess.get("name") or sess.get("path") or "").strip()
                s_base = PurePosixPath(s_name).name if s_name else ""
                if s_base == KEEPALIVE_HEARTBEAT_SESSION_NAME or s_name == KEEPALIVE_HEARTBEAT_SESSION_NAME:
                    sid = str(sess.get("id") or "").strip()
                    kid = str((sess.get("kernel") or {}).get("id") or "").strip()
                    if sid and kid:
                        with self._lock:
                            entry.keepalive_session_id = sid
                            entry.keepalive_kernel_id = kid
                            self.persist_state()
                        return sid, kid
        except Exception:
            pass

        sid, kid = entry.jupyter.create_session(name=KEEPALIVE_HEARTBEAT_SESSION_NAME)
        with self._lock:
            entry.keepalive_session_id = sid
            entry.keepalive_kernel_id = kid
            self.persist_state()
        return sid, kid

    def _keepalive_tick_runtime(self, entry: _ManagedRuntimeEntry) -> None:
        """Run one official-mechanism keep-alive check (token refresh + pure-Python kernel heartbeat)."""
        now_mono = time.monotonic()
        now_utc = _utc_now()
        needs_refresh = entry.jupyter is None
        if not needs_refresh and entry.expire_time is not None:
            secs_left = (entry.expire_time - now_utc).total_seconds()
            if secs_left <= TOKEN_REFRESH_MARGIN_SECONDS and now_mono >= entry.next_refresh_cooldown_mono:
                needs_refresh = True

        needs_heartbeat = now_mono >= entry.next_heartbeat_mono

        if not needs_refresh and not needs_heartbeat:
            return

        if needs_refresh:
            if not self._refresh_managed_runtime_connection(entry):
                return
            if not needs_heartbeat:
                return

        if entry.jupyter is None:
            with self._lock:
                entry.last_keepalive_status = "no_connection"
                entry.next_heartbeat_mono = time.monotonic() + self.keepalive_interval
                self.persist_state()
            return

        # Execute pure-Python heartbeat on _colab_rm_keepalive.ipynb (with 1 auto-recreate retry on 401/403/404/WS drop).
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            if self._shutdown_event.is_set():
                return
            try:
                sid, kid = self._ensure_keepalive_session(entry)
                entry.jupyter.execute_code(
                    kid,
                    sid,
                    _KEEPALIVE_HEARTBEAT_CODE,
                    timeout=30.0,
                    cancel_event=self._shutdown_event,
                    quiet=True,
                )
                with self._lock:
                    entry.last_keepalive_at = _utc_now_iso()
                    entry.last_keepalive_status = "ok"
                    entry.last_keepalive_error = None
                    entry.heartbeat_count += 1
                    entry.next_heartbeat_mono = time.monotonic() + self.keepalive_interval
                    self.persist_state()
                return
            except ExecutionCancelledError:
                return
            except Exception as exc:
                last_exc = exc
                # Reset cached session and refresh connectionInfo on proxy 401/403/404 or vanished session.
                with self._lock:
                    entry.keepalive_session_id = None
                    entry.keepalive_kernel_id = None
                if attempt == 0:
                    if not self._refresh_managed_runtime_connection(entry):
                        return
                    if entry.jupyter is None:
                        break
                    continue

        with self._lock:
            entry.last_keepalive_status = "error"
            entry.last_keepalive_error = str(last_exc) if last_exc is not None else "heartbeat failed"
            entry.next_heartbeat_mono = time.monotonic() + self.keepalive_interval
            self.persist_state()
        self._log(f"[keepalive] Heartbeat failed for {entry.name}: {last_exc}")

    def _keepalive_loop(self) -> None:
        """Background normal keep-alive loop thread for all managed runtimes."""
        self._log(f"Normal keep-alive loop started (interval={self.keepalive_interval:g}s).")
        while not self._shutdown_event.is_set():
            with self._lock:
                entries = list(self._managed_runtimes.values())
            for entry in entries:
                if self._shutdown_event.is_set():
                    break
                # Skip if removed while iterating.
                with self._lock:
                    if entry.name not in self._managed_runtimes:
                        continue
                try:
                    self._keepalive_tick_runtime(entry)
                except Exception as exc:
                    self._log(f"[keepalive] Unexpected error for {entry.name}: {exc}")

            wait_secs = self._compute_keepalive_sleep_seconds()
            self._keepalive_wake_event.wait(timeout=wait_secs)
            self._keepalive_wake_event.clear()
        self._log("Normal keep-alive loop stopped.")

    # ------------------------------------------------------------------
    # Acquire Job Management (worker threads inside singleton daemon)
    # ------------------------------------------------------------------

    def submit_acquire_job(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Start a new background acquire worker thread inside the singleton daemon."""
        with self._lock:
            if self._shutting_down:
                raise RuntimeError("Singleton daemon is shutting down.")

        accelerator = str(req.get("accelerator") or "").strip()
        if not accelerator:
            raise ValueError("accelerator is required.")

        wait_timeout = float(req.get("wait_timeout", 300.0))
        wait_interval = float(req.get("wait_interval", DEFAULT_ACCELERATOR_WAIT_INTERVAL))
        wait_retries = int(req.get("wait_retries", DEFAULT_ACCELERATOR_WAIT_RETRIES))
        high_mem = bool(req.get("high_mem", False))
        runtime_id = str(req.get("runtime_id")).strip() if req.get("runtime_id") else None

        job_id = _generate_job_id(accelerator)
        job_file = _job_file_path(self.state_dir, job_id)
        raw_log_file = req.get("log_file")
        log_file = (
            Path(str(raw_log_file)).expanduser().resolve()
            if raw_log_file and str(raw_log_file).strip()
            else (_logs_dir(self.state_dir) / f"{job_id}.log").resolve()
        )
        raw_out_file = req.get("out_file")
        out_file = (
            Path(str(raw_out_file)).expanduser().resolve()
            if raw_out_file and str(raw_out_file).strip()
            else None
        )

        auth = _AuthConfig(
            access_token=str(req.get("access_token")).strip() if req.get("access_token") else None,
            token_file=str(req.get("token_file")).strip() if req.get("token_file") else None,
            quota_project=str(req.get("quota_project")).strip() if req.get("quota_project") else None,
            api_base_url=str(req.get("api_base_url") or COLAB_API_BASE).strip() or COLAB_API_BASE,
        )

        _jobs_dir(self.state_dir).mkdir(parents=True, exist_ok=True)
        log_file.parent.mkdir(parents=True, exist_ok=True)

        now = _utc_now_iso()
        initial_record: Dict[str, Any] = {
            "job_id": job_id,
            "pid": self.pid,
            "pgid": self.pgid,
            "daemon_pid": self.pid,
            "daemon_managed": True,
            "status": "running",
            "current_attempt": 0,
            "total_attempts": wait_retries + 1,
            "accelerator": accelerator,
            "high_mem": high_mem,
            "runtime_id": runtime_id,
            "wait_timeout": wait_timeout,
            "wait_interval": wait_interval,
            "wait_retries": wait_retries,
            "log_file": str(log_file),
            "out_file": str(out_file) if out_file is not None else None,
            "created_at": now,
            "updated_at": now,
            "finished_at": None,
            "runtime": None,
            "error": None,
        }
        _write_json_atomic(job_file, initial_record)

        job_entry = _AcquireJobEntry(
            job_id=job_id,
            accelerator=accelerator,
            job_file=job_file,
            log_file=log_file,
        )
        worker_args = argparse.Namespace(
            accelerator=accelerator,
            high_mem=high_mem,
            runtime_id=runtime_id,
            wait_timeout=wait_timeout,
            wait_interval=wait_interval,
            wait_retries=wait_retries,
            out_file=str(out_file) if out_file is not None else None,
            log_file=str(log_file),
            access_token=auth.access_token,
            token_file=auth.token_file,
            quota_project=auth.quota_project,
            api_base_url=auth.api_base_url,
        )

        worker = threading.Thread(
            target=self._run_acquire_job_thread,
            args=(job_entry, worker_args, auth, initial_record),
            name=f"acquire-{job_id}",
            daemon=True,
        )
        job_entry.thread = worker

        with self._lock:
            self._acquire_jobs[job_id] = job_entry
            self.persist_state()

        worker.start()
        self._log(f"Submitted acquire job {job_id} (accelerator={accelerator}, retries={wait_retries}).")

        snapshot = dict(initial_record)
        snapshot["alive"] = True
        snapshot["daemon_alive"] = True
        snapshot["effective_status"] = "running"
        snapshot["state_file"] = str(job_file)
        snapshot["status_display"] = _format_job_status_display(snapshot)
        return snapshot

    def _run_acquire_job_thread(
        self,
        job_entry: _AcquireJobEntry,
        worker_args: argparse.Namespace,
        auth: _AuthConfig,
        running_record: Dict[str, Any],
    ) -> None:
        """Execute one acquire job inside a worker thread with thread-local log routing."""
        job_id = job_entry.job_id
        job_file = job_entry.job_file
        stop_event = job_entry.stop_event

        def _on_attempt(attempt: int, total_attempts: int) -> None:
            if stop_event.is_set():
                raise _AcquireStoppedError("Acquisition stopped before attempt.")
            running_record["current_attempt"] = int(attempt)
            running_record["total_attempts"] = int(total_attempts)
            running_record["updated_at"] = _utc_now_iso()
            _write_json_atomic(job_file, running_record)

        try:
            with job_entry.log_file.open("a", encoding="utf-8") as log_fh:
                with self.stdout_router.route_to(log_fh), self.stderr_router.route_to(log_fh):
                    start_now = running_record.get("created_at") or _utc_now_iso()
                    print(
                        f"[START {start_now}] Acquire daemon started: job_id={job_id} pid={self.pid} "
                        f"accelerator={running_record['accelerator']} wait_interval={worker_args.wait_interval:g}s "
                        f"wait_retries={worker_args.wait_retries} total_attempts={running_record['total_attempts']}",
                        flush=True,
                    )
                    try:
                        record, saved_path, raw_runtime, rest_client = _run_acquire_core_with_raw(
                            worker_args,
                            stop_event=stop_event,
                            redirect_stdout_to_stderr=False,
                            on_attempt=_on_attempt,
                        )
                        done_now = _utc_now_iso()
                        print(f"[SUCCEEDED {done_now}] Acquired runtime {record.get('name') or '?'}", flush=True)
                        print(
                            format_runtime_detail(
                                record,
                                heading="Acquired Colab runtime (kept alive until explicitly released):",
                                include_hints=True,
                                out_file=saved_path,
                            ),
                            flush=True,
                        )
                        # Register acquired runtime into daemon keep-alive registry (daemon stays running!).
                        try:
                            _, lk_auto_started = self._register_runtime_internal(
                                raw_runtime,
                                auth=auth,
                                rest_client=rest_client,
                                fallback_spec=record,
                                trigger_armed_long_keepalive=True,
                            )
                            if lk_auto_started:
                                print(
                                    f"[LONG-KEEPALIVE {_utc_now_iso()}] Auto-started pre-armed long-term "
                                    f"keep-alive on {record.get('name') or '?'}",
                                    flush=True,
                                )
                        except Exception as reg_exc:
                            self._log(f"Warning: failed to register acquired runtime {record.get('name')}: {reg_exc}")

                        _write_json_atomic(
                            job_file,
                            {
                                **running_record,
                                "status": "succeeded",
                                "updated_at": done_now,
                                "finished_at": done_now,
                                "runtime": record,
                                "error": None,
                            },
                        )
                    except (_AcquireStoppedError, KeyboardInterrupt):
                        stop_now = _utc_now_iso()
                        print(f"[STOPPED {stop_now}] Acquisition cancelled by stop signal.", flush=True)
                        _write_json_atomic(
                            job_file,
                            {
                                **running_record,
                                "status": "stopped",
                                "updated_at": stop_now,
                                "finished_at": stop_now,
                                "error": "Stopped by user request",
                            },
                        )
                    except Exception as exc:
                        err_now = _utc_now_iso()
                        print(f"[ERROR {err_now}] {exc}", file=sys.stderr, flush=True)
                        _write_json_atomic(
                            job_file,
                            {
                                **running_record,
                                "status": "failed",
                                "updated_at": err_now,
                                "finished_at": err_now,
                                "error": str(exc),
                            },
                        )
        except OSError as exc:
            err_now = _utc_now_iso()
            self._log(f"Failed to open log file for acquire job {job_id}: {exc}")
            try:
                _write_json_atomic(
                    job_file,
                    {
                        **running_record,
                        "status": "failed",
                        "updated_at": err_now,
                        "finished_at": err_now,
                        "error": str(exc),
                    },
                )
            except OSError:
                pass
        finally:
            with self._lock:
                self._acquire_jobs.pop(job_id, None)
                self.persist_state()

    def stop_acquire_jobs(
        self,
        *,
        job_ids: Optional[List[str]] = None,
        accelerator: Optional[str] = None,
        stop_all: bool = False,
        stop_timeout: float = DEFAULT_STOP_TIMEOUT,
    ) -> Dict[str, Any]:
        """Cancel matching in-flight acquire job thread(s) WITHOUT exiting the daemon."""
        accel_filter = str(accelerator).strip().upper() if accelerator and str(accelerator).strip() else None
        requested_ids = [str(j).strip() for j in (job_ids or []) if str(j).strip()]

        targets: List[_AcquireJobEntry] = []
        not_active: List[str] = []

        with self._lock:
            if requested_ids:
                for jid in requested_ids:
                    entry = self._acquire_jobs.get(jid)
                    if entry is not None:
                        targets.append(entry)
                    else:
                        not_active.append(jid)
            else:
                candidates = list(self._acquire_jobs.values())
                if accel_filter is not None:
                    candidates = [e for e in candidates if e.accelerator.strip().upper() == accel_filter]
                if len(candidates) > 1 and not stop_all:
                    details = ", ".join(
                        f"{e.job_id} (pid={self.pid}, accelerator={e.accelerator}, log={e.log_file})"
                        for e in candidates
                    )
                    raise ValueError(
                        f"Multiple running acquire daemon jobs found ({len(candidates)}): {details}. "
                        "Specify --job <id> or pass -a."
                    )
                targets = candidates

            for entry in targets:
                entry.stop_event.set()

        stopped: List[Dict[str, Any]] = []
        failed: List[Dict[str, Any]] = []
        deadline = time.monotonic() + max(0.1, float(stop_timeout))

        for entry in targets:
            remaining = max(0.05, deadline - time.monotonic())
            if entry.thread is not None and entry.thread.is_alive():
                entry.thread.join(timeout=remaining)

            if entry.thread is None or not entry.thread.is_alive():
                latest = _read_job_record(entry.job_file) or {}
                if str(latest.get("status") or "") in ("starting", "running"):
                    now = _utc_now_iso()
                    _write_json_atomic(
                        entry.job_file,
                        {
                            **latest,
                            "status": "stopped",
                            "updated_at": now,
                            "finished_at": now,
                            "error": "Stopped by user request",
                        },
                    )
                stopped.append(
                    {
                        "job_id": entry.job_id,
                        "pid": self.pid,
                        "accelerator": entry.accelerator,
                        "log_file": str(entry.log_file),
                        "status": "stopped",
                    }
                )
            else:
                failed.append(
                    {
                        "job_id": entry.job_id,
                        "pid": self.pid,
                        "accelerator": entry.accelerator,
                        "log_file": str(entry.log_file),
                        "error": f"Acquire job {entry.job_id} did not stop within {stop_timeout:g}s",
                    }
                )

        with self._lock:
            self.persist_state()

        return {
            "stopped": stopped,
            "not_active": not_active,
            "failed": failed,
            "daemon_pid": self.pid,
            "daemon_alive": True,
        }

    # ------------------------------------------------------------------
    # Long-Term Periodic Detector Training Keep-Alive (Single-Instance)
    # ------------------------------------------------------------------

    def _activate_armed_long_keepalive_locked(self, runtime_name: str) -> Tuple[threading.Thread, Path]:
        """Transition pre-armed ``self._long_keepalive`` to active on ``runtime_name``. Caller holds ``self._lock``."""
        state = self._long_keepalive
        cancel_event = threading.Event()
        now_utc = _utc_now()
        now_iso = now_utc.isoformat(timespec="seconds")
        next_run_iso = (
            now_iso
            if state.immediate
            else (now_utc + timedelta(seconds=state.interval)).isoformat(timespec="seconds")
        )
        lk_log_path = Path(str(state.log_file or _long_keepalive_log_path(self.state_dir)))
        lk_log_path.parent.mkdir(parents=True, exist_ok=True)

        state.enabled = True
        state.armed = False
        state.runtime_name = runtime_name
        state.started_at = now_iso
        state.next_run_at = next_run_iso
        state.last_run_status = "starting" if state.immediate else "scheduled"
        state.last_error = None
        state.training_active = False
        state.training_session_id = None
        state.training_kernel_id = None
        state.log_file = str(lk_log_path)
        state.cancel_event = cancel_event

        worker = threading.Thread(
            target=self._long_keepalive_worker,
            args=(state, cancel_event),
            name=f"long-keepalive-{runtime_name}",
            daemon=True,
        )
        state.worker_thread = worker
        return worker, lk_log_path

    def start_long_keepalive(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Enable or pre-arm long-term periodic training keep-alive for a single Colab runtime.

        When ``runtime_name`` is omitted (or ``arm=True``), puts long-term keep-alive into
        pre-armed (standby) mode so it automatically activates once an accelerator runtime
        is acquired and registered into the singleton daemon.

        目前只支持保活一个实例：若已有其他实例（或当前实例/预位状态）启用了长期保活，将直接报错拒绝。
        TODO(multi-instance-long-keepalive): 扩展为多实例后，按 runtime_name 在
        Dict[str, _LongKeepAliveState] 中独立创建并启动各自的调度线程，解除单实例限制。
        """
        raw_runtime = req.get("runtime")
        raw_name = str(req.get("runtime_name") or "").strip()
        if not raw_name and isinstance(raw_runtime, dict):
            raw_name = str(raw_runtime.get("name") or "").strip()
        arm_requested = bool(req.get("arm", False))
        auto_bind_existing = bool(req.get("auto_bind_existing", False))
        if raw_name and arm_requested:
            raise ValueError("Cannot specify both runtime_name and arm=True.")
        runtime_name = _normalize_canonical_runtime_name(raw_name) if raw_name else None

        interval = float(req.get("interval", DEFAULT_LONG_KEEPALIVE_INTERVAL))
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError(f"interval must be finite > 0, got: {interval}")
        immediate = bool(req.get("immediate", False))
        data_dir = str(
            Path(str(req.get("data_dir") or DEFAULT_KEEPALIVE_DATA_DIR)).expanduser().resolve()
        )
        config_path = str(
            Path(str(req.get("config_path") or DEFAULT_KEEPALIVE_CONFIG)).expanduser().resolve()
        )

        # Validate dataset & config up front before mutating daemon state.
        validate_training_config(Path(config_path), stage="detector")
        _collect_and_validate_keepalive_dataset(Path(data_dir))

        auth = _AuthConfig(
            access_token=str(req.get("access_token")).strip() if req.get("access_token") else None,
            token_file=str(req.get("token_file")).strip() if req.get("token_file") else None,
            quota_project=str(req.get("quota_project")).strip() if req.get("quota_project") else None,
            api_base_url=str(req.get("api_base_url") or COLAB_API_BASE).strip() or COLAB_API_BASE,
        )

        worker: Optional[threading.Thread] = None
        lk_log_path = _long_keepalive_log_path(self.state_dir)
        lk_log_path.parent.mkdir(parents=True, exist_ok=True)
        bound_runtime_name: Optional[str] = None
        snapshot: Dict[str, Any] = {}

        with self._lock:
            if self._shutting_down:
                raise RuntimeError("Singleton daemon is shutting down.")

            # 目前只支持保活一个实例：强制单实例限制（含已预位状态）。
            if self._long_keepalive.enabled:
                if self._long_keepalive.armed and not self._long_keepalive.runtime_name:
                    raise _DaemonIpcError(
                        "Long-term keep-alive is already armed and waiting for an acquired runtime "
                        "(目前只支持保活一个实例 / only 1 runtime is currently supported). "
                        "Run 'cancel-long-keepalive' first before re-enabling it.",
                        status_code=409,
                    )
                current_rt = self._long_keepalive.runtime_name or "<unknown>"
                target_desc = runtime_name or "an upcoming runtime"
                raise _DaemonIpcError(
                    f"Long-term keep-alive is already enabled for {current_rt} "
                    f"(目前只支持保活一个实例 / only 1 runtime is currently supported). "
                    f"Run 'cancel-long-keepalive' first before enabling it on {target_desc}.",
                    status_code=409,
                )

            if runtime_name is None and auto_bind_existing:
                # Race guard: an acquire job may have finished right after CLI's list_runtimes() returned [].
                managed_names = sorted(self._managed_runtimes.keys())
                if len(managed_names) == 1:
                    runtime_name = managed_names[0]
                elif len(managed_names) > 1:
                    raise _DaemonIpcError(
                        f"Multiple managed Colab runtimes already exist ({len(managed_names)}): "
                        f"{', '.join(managed_names)}. Specify a single runtime target explicitly "
                        "or pass --ar to wait for the next newly acquired runtime "
                        "(目前只支持保活一个实例).",
                        status_code=409,
                    )

            now_utc = _utc_now()
            now_iso = now_utc.isoformat(timespec="seconds")

            if runtime_name is None:
                # Pre-arm (standby) mode: wait until a new runtime is acquired and registered.
                self._long_keepalive = _LongKeepAliveState(
                    enabled=True,
                    armed=True,
                    runtime_name=None,
                    interval=interval,
                    immediate=immediate,
                    data_dir=data_dir,
                    config_path=config_path,
                    armed_at=now_iso,
                    started_at=None,
                    next_run_at=None,
                    last_run_started_at=None,
                    last_run_finished_at=None,
                    last_run_status="armed",
                    last_error=None,
                    cycles_completed=0,
                    training_active=False,
                    training_session_id=None,
                    training_kernel_id=None,
                    log_file=str(lk_log_path),
                    cancel_event=None,
                    worker_thread=None,
                )
                self.persist_state()
                snapshot = self._long_keepalive.to_sanitized_dict()
            else:
                # Register/update target runtime in managed_runtimes for normal keep-alive too
                # (unless already bound from an in-daemon managed entry during race recovery).
                if isinstance(raw_runtime, dict) or runtime_name not in self._managed_runtimes:
                    runtime_payload = (
                        dict(raw_runtime) if isinstance(raw_runtime, dict) else {"name": runtime_name}
                    )
                    if not runtime_payload.get("name"):
                        runtime_payload["name"] = runtime_name
                    self.register_runtime(
                        runtime_payload,
                        auth=auth,
                        trigger_armed_long_keepalive=False,
                    )

                cancel_event = threading.Event()
                next_run_iso = (
                    now_iso
                    if immediate
                    else (now_utc + timedelta(seconds=interval)).isoformat(timespec="seconds")
                )

                self._long_keepalive = _LongKeepAliveState(
                    enabled=True,
                    armed=False,
                    runtime_name=runtime_name,
                    interval=interval,
                    immediate=immediate,
                    data_dir=data_dir,
                    config_path=config_path,
                    armed_at=None,
                    started_at=now_iso,
                    next_run_at=next_run_iso,
                    last_run_started_at=None,
                    last_run_finished_at=None,
                    last_run_status="scheduled" if not immediate else "starting",
                    last_error=None,
                    cycles_completed=0,
                    training_active=False,
                    training_session_id=None,
                    training_kernel_id=None,
                    log_file=str(lk_log_path),
                    cancel_event=cancel_event,
                )
                worker = threading.Thread(
                    target=self._long_keepalive_worker,
                    args=(self._long_keepalive, cancel_event),
                    name=f"long-keepalive-{runtime_name}",
                    daemon=True,
                )
                self._long_keepalive.worker_thread = worker
                self.persist_state()
                bound_runtime_name = runtime_name
                snapshot = self._long_keepalive.to_sanitized_dict()

        if worker is not None and bound_runtime_name is not None:
            worker.start()
            self._log(
                f"Enabled long-term keep-alive on {bound_runtime_name} "
                f"(interval={interval:g}s, immediate={immediate}, config={config_path})."
            )
        else:
            self._append_long_keepalive_log(
                lk_log_path,
                f"Long-term keep-alive armed and waiting for an acquired runtime "
                f"(interval={interval:g}s, immediate={immediate}, "
                f"config={config_path}, data_dir={data_dir}).",
            )
            self._log(
                f"Armed long-term keep-alive waiting for an acquired runtime "
                f"(interval={interval:g}s, immediate={immediate}, config={config_path})."
            )

        return {
            **snapshot,
            "daemon_pid": self.pid,
            "daemon_alive": True,
        }

    def _append_long_keepalive_log(self, log_path: Path, message: str) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{_utc_now_iso()}] {message}\n")
        except OSError:
            pass

    def _long_keepalive_worker(
        self,
        state: _LongKeepAliveState,
        cancel_event: threading.Event,
    ) -> None:
        """Scheduler loop for single-instance periodic detector training keep-alive."""
        if cancel_event.is_set() or self._shutdown_event.is_set():
            return
        runtime_name = str(state.runtime_name or "")
        log_path = Path(str(state.log_file or _long_keepalive_log_path(self.state_dir)))
        self._append_long_keepalive_log(
            log_path,
            f"Long-term keep-alive started for {runtime_name} "
            f"(interval={state.interval:g}s, immediate={state.immediate}, "
            f"config={state.config_path}, data_dir={state.data_dir}).",
        )

        # By default (--immediate False), wait --interval BEFORE Cycle #1.
        if not state.immediate:
            self._append_long_keepalive_log(
                log_path,
                f"Waiting {state.interval:g}s before Cycle #1 on {runtime_name}...",
            )
            if cancel_event.wait(timeout=state.interval) or self._shutdown_event.is_set():
                self._append_long_keepalive_log(log_path, "Cancelled before Cycle #1.")
                with self._lock:
                    if self._long_keepalive is state:
                        state.enabled = False
                        state.next_run_at = None
                        state.last_run_status = "cancelled"
                        self.persist_state()
                return

        cycle_num = 0
        while not cancel_event.is_set() and not self._shutdown_event.is_set():
            cycle_num += 1
            self._append_long_keepalive_log(
                log_path,
                f"Starting keep-alive training Cycle #{cycle_num} on {runtime_name}...",
            )

            with self._lock:
                entry = self._managed_runtimes.get(runtime_name)
                if entry is None:
                    state.enabled = False
                    state.training_active = False
                    state.next_run_at = None
                    state.last_run_status = "untracked"
                    self.persist_state()
                    self._append_long_keepalive_log(
                        log_path,
                        f"Runtime {runtime_name} is no longer tracked; stopping long-keepalive.",
                    )
                    return
                rest_client = entry.rest_client
                fallback_record = dict(entry.record)
                state.training_active = True
                state.last_run_started_at = _utc_now_iso()
                state.next_run_at = None
                state.last_run_status = "running"
                state.last_error = None
                self.persist_state()

            jupyter: Optional[ColabJupyterClient] = None
            session_id = ""
            session_recorded = False
            runtime_gone = False
            cancelled_here = False

            try:
                if cancel_event.is_set() or self._shutdown_event.is_set():
                    raise ExecutionCancelledError("Cancelled before refreshing runtime.")

                # 1) Refresh runtime connectionInfo
                try:
                    refreshed_rt = rest_client.get_runtime(runtime_name)
                except ColabApiError as exc:
                    if exc.status_code == 404:
                        runtime_gone = True
                        self._append_long_keepalive_log(
                            log_path,
                            f"Runtime {runtime_name} returned HTTP 404; stopping long-keepalive & untracking.",
                        )
                        break
                    raise

                if isinstance(refreshed_rt, dict) and not refreshed_rt.get("name"):
                    refreshed_rt = {**refreshed_rt, "name": runtime_name}
                merged_for_spec = dict(refreshed_rt)
                variant = _extract_runtime_variant(merged_for_spec) or str(fallback_record.get("variant") or "GPU")
                accel = _extract_runtime_accelerator(merged_for_spec) or str(fallback_record.get("accelerator") or "")

                # Keep managed runtime record/expireTime in sync.
                with self._lock:
                    managed = self._managed_runtimes.get(runtime_name)
                    if managed is not None:
                        new_rec = normalize_runtime_record(refreshed_rt, fallback_spec=managed.record)
                        managed.record = {**managed.record, **{k: v for k, v in new_rec.items() if v or k == "has_connection_info"}}
                        new_exp = _parse_runtime_expire_time(refreshed_rt, managed.record)
                        if new_exp is not None:
                            managed.expire_time = new_exp
                        if managed.jupyter is not None:
                            try:
                                managed.jupyter._apply_runtime(refreshed_rt)
                            except ColabApiError:
                                pass

                if cancel_event.is_set() or self._shutdown_event.is_set():
                    raise ExecutionCancelledError("Cancelled before packaging.")

                # 2) Build combined keep-alive training package in <state_dir>/tmp/keepalive_pkg/
                pkg_staging = _tmp_dir(self.state_dir) / "keepalive_pkg"
                data_path = Path(str(state.data_dir or DEFAULT_KEEPALIVE_DATA_DIR))
                cfg_path = Path(str(state.config_path or DEFAULT_KEEPALIVE_CONFIG))
                pkg_path, pkg_stats = build_keepalive_training_package(
                    _REPO_ROOT,
                    pkg_staging,
                    data_dir=data_path,
                    config_path=cfg_path,
                    accelerator=accel or None,
                )
                config_arcname = resolve_bundle_config_arcname(cfg_path, _REPO_ROOT)
                self._append_long_keepalive_log(
                    log_path,
                    f"Built {pkg_path.name} (code={pkg_stats['code_files']}, "
                    f"files={pkg_stats['dataset_files']}, "
                    f"table_samples={pkg_stats['table_samples']}, "
                    f"tile_images={pkg_stats['tile_images']}, "
                    f"tile_classes={pkg_stats['tile_classes']}).",
                )

                if cancel_event.is_set() or self._shutdown_event.is_set():
                    raise ExecutionCancelledError("Cancelled before upload.")

                # 3) Upload package to isolated Colab content path
                jupyter = ColabJupyterClient(rest_client=rest_client, runtime=refreshed_rt, timeout=120.0)
                with self._lock:
                    state.active_jupyter = jupyter

                prefix = jupyter.detect_content_prefix()
                remote_pkg_path = _join_remote_path(prefix, KEEPALIVE_PACKAGE_FILENAME)
                self._append_long_keepalive_log(log_path, f"Uploading package -> {remote_pkg_path}...")
                jupyter.upload_file(pkg_path, remote_pkg_path)

                if cancel_event.is_set() or self._shutdown_event.is_set():
                    raise ExecutionCancelledError("Cancelled before session creation.")

                # 4) Create dedicated _colab_rm_keepalive_train.ipynb session
                session_id, kernel_id = jupyter.create_session(name=KEEPALIVE_TRAIN_SESSION_NAME)
                with self._lock:
                    if cancel_event.is_set() or self._shutdown_event.is_set():
                        # Race guard: cancel arrived during create_session; session_recorded stays False
                        # so finally: deletes session_id cleanly.
                        raise ExecutionCancelledError("Cancelled right after session creation.")
                    state.training_session_id = session_id
                    state.training_kernel_id = kernel_id
                    session_recorded = True
                    self.persist_state()

                self._append_long_keepalive_log(
                    log_path,
                    f"Created session={session_id} kernel={kernel_id} ({KEEPALIVE_TRAIN_SESSION_NAME}); "
                    f"executing 5-epoch detector keep-alive training ({variant}/{accel or '?'})...",
                )

                # 5) Execute isolated remote training script (zero output collection back)
                remote_script = build_keepalive_training_script(
                    config_arcname,
                    runtime_variant=variant,
                )

                with log_path.open("a", encoding="utf-8") as remote_log_fh:

                    def _on_remote_output(stream_name: str, text: str) -> None:
                        try:
                            remote_log_fh.write(text)
                            remote_log_fh.flush()
                        except OSError:
                            pass

                    jupyter.execute_code(
                        kernel_id,
                        session_id,
                        remote_script,
                        timeout=7200.0,
                        cancel_event=cancel_event,
                        output_callback=_on_remote_output,
                        quiet=True,
                    )

                with self._lock:
                    state.cycles_completed += 1
                    state.last_run_status = "ok"
                    state.last_error = None
                self._append_long_keepalive_log(
                    log_path,
                    f"Cycle #{cycle_num} completed successfully on {runtime_name} "
                    f"(total cycles={state.cycles_completed}).",
                )
            except ExecutionCancelledError:
                cancelled_here = True
                with self._lock:
                    state.last_run_status = "cancelled"
                self._append_long_keepalive_log(
                    log_path,
                    f"Cycle #{cycle_num} cancelled on {runtime_name}.",
                )
            except Exception as exc:
                if cancel_event.is_set() or self._shutdown_event.is_set():
                    cancelled_here = True
                    with self._lock:
                        state.last_run_status = "cancelled"
                    self._append_long_keepalive_log(
                        log_path,
                        f"Cycle #{cycle_num} aborted during cancellation ({exc}).",
                    )
                else:
                    with self._lock:
                        state.last_run_status = "error"
                        state.last_error = str(exc)
                    self._append_long_keepalive_log(
                        log_path,
                        f"Cycle #{cycle_num} failed on {runtime_name}: {exc}",
                    )
            finally:
                # Delete training session unless cancel_long_keepalive already claimed & deleted it.
                sid_to_delete = ""
                with self._lock:
                    if session_id:
                        if (not session_recorded) or (state.training_session_id == session_id):
                            sid_to_delete = session_id
                    state.training_active = False
                    state.training_session_id = None
                    state.training_kernel_id = None
                    state.active_jupyter = None
                    state.last_run_finished_at = _utc_now_iso()
                    self.persist_state()

                if jupyter is not None and sid_to_delete:
                    try:
                        jupyter.delete_session(sid_to_delete)
                    except Exception:
                        pass

            if runtime_gone:
                with self._lock:
                    if self._long_keepalive is state:
                        state.enabled = False
                        state.next_run_at = None
                        state.last_run_status = "runtime_gone"
                        self.persist_state()
                self.unregister_runtimes([runtime_name], close_sessions=False)
                return

            if cancelled_here or cancel_event.is_set() or self._shutdown_event.is_set():
                return

            # Schedule next cycle after state.interval
            next_iso = (_utc_now() + timedelta(seconds=state.interval)).isoformat(timespec="seconds")
            with self._lock:
                if not state.enabled:
                    return
                state.next_run_at = next_iso
                self.persist_state()

            self._append_long_keepalive_log(
                log_path,
                f"Sleeping {state.interval:g}s until Cycle #{cycle_num + 1} (next_run_at={next_iso}).",
            )
            if cancel_event.wait(timeout=state.interval) or self._shutdown_event.is_set():
                self._append_long_keepalive_log(log_path, "Cancelled while waiting for next cycle.")
                return

    def cancel_long_keepalive(self, *, wait_timeout: float = 15.0) -> Dict[str, Any]:
        """Cancel active or pre-armed long-term keep-alive and IMMEDIATELY abort any active remote training.

        目前只支持保活一个实例，因此无需指定 runtime 即可取消唯一的长期保活任务（含预位状态）。
        TODO(multi-instance-long-keepalive): 多实例改造后，增加 runtime_name / cancel_all 参数，
        按目标实例查找并独立中断对应的 kernel 与 session。
        """
        with self._lock:
            state = self._long_keepalive
            worker = state.worker_thread
            was_enabled = bool(state.enabled or (worker is not None and worker.is_alive()))
            if not was_enabled:
                return {
                    "cancelled": False,
                    "was_enabled": False,
                    "was_armed": False,
                    "runtime_name": None,
                    "training_aborted": False,
                    "interrupted_kernel_id": None,
                    "deleted_session_id": None,
                    "worker_stopped": True,
                    "daemon_alive": True,
                    "daemon_pid": self.pid,
                }

            was_armed = bool(state.armed and not state.runtime_name)
            target_runtime = state.runtime_name
            log_path = Path(str(state.log_file or _long_keepalive_log_path(self.state_dir)))
            was_training = bool(
                state.training_active or state.training_kernel_id or state.training_session_id
            )
            jupyter = state.active_jupyter
            kernel_id = state.training_kernel_id
            session_id = state.training_session_id
            cancel_ev = state.cancel_event

            state.enabled = False
            state.armed = False
            state.next_run_at = None
            # Claim ownership of deleting training_session_id so worker's finally skips redundant DELETE.
            state.training_session_id = None
            if cancel_ev is not None:
                cancel_ev.set()
            self.persist_state()

        # Perform remote interrupt + session deletion outside daemon lock so IPC never blocks.
        interrupted_kid: Optional[str] = None
        deleted_sid: Optional[str] = None
        if jupyter is not None:
            if kernel_id:
                try:
                    jupyter.interrupt_kernel(kernel_id)
                    interrupted_kid = kernel_id
                except Exception as exc:
                    self._log(f"[cancel-long-keepalive] interrupt_kernel({kernel_id}) failed: {exc}")
            if session_id:
                try:
                    jupyter.delete_session(session_id)
                    deleted_sid = session_id
                except Exception as exc:
                    self._log(f"[cancel-long-keepalive] delete_session({session_id}) failed: {exc}")

        worker_stopped = True
        if worker is not None and worker.is_alive():
            worker.join(timeout=max(0.1, float(wait_timeout)))
            worker_stopped = not worker.is_alive()

        with self._lock:
            state.enabled = False
            state.armed = False
            state.training_active = False
            state.training_session_id = None
            state.training_kernel_id = None
            state.active_jupyter = None
            state.next_run_at = None
            state.last_run_status = "cancelled"
            if worker_stopped:
                state.runtime_name = None
                state.worker_thread = None
                state.cancel_event = None
            self.persist_state()

        if was_armed:
            self._append_long_keepalive_log(
                log_path,
                "Cancelled pre-armed long-term keep-alive before any runtime was acquired.",
            )
            self._log("Cancelled pre-armed long-term keep-alive (was waiting for an acquired runtime).")
        else:
            self._log(
                f"Cancelled long-term keep-alive for {target_runtime} "
                f"(training_aborted={was_training}, interrupted_kernel={interrupted_kid}, "
                f"deleted_session={deleted_sid}, worker_stopped={worker_stopped})."
            )
        return {
            "cancelled": True,
            "was_enabled": True,
            "was_armed": was_armed,
            "runtime_name": target_runtime,
            "training_aborted": was_training,
            "interrupted_kernel_id": interrupted_kid,
            "deleted_session_id": deleted_sid,
            "worker_stopped": worker_stopped,
            "daemon_alive": True,
            "daemon_pid": self.pid,
        }

    # ------------------------------------------------------------------
    # Orderly Shutdown (exit subcommand)
    # ------------------------------------------------------------------

    def perform_shutdown(
        self,
        *,
        keep_runtimes: bool = False,
        wait_timeout: float = 120.0,
        stop_timeout: float = DEFAULT_STOP_TIMEOUT,
    ) -> Dict[str, Any]:
        """Cancel active jobs & long-keepalive, close sessions, optionally release runtimes, and clean tmp."""
        with self._lock:
            self._shutting_down = True

        # 1) Cancel long-term keep-alive training if active
        lk_res = self.cancel_long_keepalive(wait_timeout=max(5.0, float(stop_timeout)))
        cancelled_long_keepalive = bool(lk_res.get("cancelled"))
        training_aborted = bool(lk_res.get("training_aborted"))

        # 2) Stop all in-flight acquire jobs
        stop_res = self.stop_acquire_jobs(stop_all=True, stop_timeout=stop_timeout)
        stopped_jobs = [item["job_id"] for item in stop_res.get("stopped") or []]

        # 3) Stop normal keep-alive loop thread
        self._shutdown_event.set()
        self._keepalive_wake_event.set()
        if self._keepalive_thread is not None and self._keepalive_thread.is_alive():
            self._keepalive_thread.join(timeout=max(1.0, float(stop_timeout)))

        # 4) Snapshot managed runtimes & close daemon Jupyter sessions
        with self._lock:
            managed_entries = list(self._managed_runtimes.values())
            self._managed_runtimes.clear()

        closed_sessions: List[str] = []
        for entry in managed_entries:
            if entry.jupyter is not None and entry.keepalive_session_id:
                try:
                    entry.jupyter.delete_session(entry.keepalive_session_id)
                    closed_sessions.append(entry.keepalive_session_id)
                except Exception:
                    pass
                entry.keepalive_session_id = None
                entry.keepalive_kernel_id = None

        # 5) Release all daemon-managed remote Colab runtimes unless --keep-runtimes
        released_runtimes: List[str] = []
        failed_releases: List[Dict[str, str]] = []
        if not keep_runtimes:
            for entry in managed_entries:
                try:
                    entry.rest_client.delete_runtime(entry.name, wait_timeout=wait_timeout)
                    released_runtimes.append(entry.name)
                except ColabApiError as exc:
                    if exc.status_code == 404:
                        # Treat already-deleted runtime (HTTP 404) as cleanly released.
                        released_runtimes.append(entry.name)
                    else:
                        failed_releases.append({"name": entry.name, "error": str(exc)})
                except Exception as exc:
                    failed_releases.append({"name": entry.name, "error": str(exc)})

        # 6) Clean local temporary directory & daemon.json (CLI cleans daemon.lock after process exits)
        cleaned_paths: List[str] = []
        tmp_path = _tmp_dir(self.state_dir)
        if tmp_path.exists():
            try:
                shutil.rmtree(tmp_path)
                cleaned_paths.append(str(tmp_path))
            except OSError:
                pass

        state_file = _daemon_state_path(self.state_dir)
        if state_file.exists():
            try:
                state_file.unlink()
                cleaned_paths.append(str(state_file))
            except OSError:
                pass

        self._log(
            f"Shutdown complete: stopped_jobs={len(stopped_jobs)}, "
            f"cancelled_long_keepalive={cancelled_long_keepalive}, "
            f"closed_sessions={len(closed_sessions)}, "
            f"released_runtimes={len(released_runtimes)}, "
            f"failed_releases={len(failed_releases)}."
        )
        return {
            "daemon_exited": True,
            "daemon_pid": self.pid,
            "stopped_jobs": stopped_jobs,
            "cancelled_long_keepalive": cancelled_long_keepalive,
            "training_aborted": training_aborted,
            "closed_sessions": closed_sessions,
            "released_runtimes": released_runtimes,
            "failed_releases": failed_releases,
            "cleaned_paths": cleaned_paths,
        }

    def trigger_async_server_stop(self) -> None:
        """Stop HTTP server asynchronously so an in-flight /shutdown HTTP response finishes cleanly."""
        httpd = self._httpd
        if httpd is not None:
            threading.Thread(target=httpd.shutdown, name="daemon-httpd-shutdown", daemon=True).start()

    # ------------------------------------------------------------------
    # HTTP IPC Server Setup & Main Loop
    # ------------------------------------------------------------------

    def _make_handler_class(self):
        daemon = self

        class _DaemonHttpHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                # Silence default HTTP logging so sensitive headers/paths are never logged.
                return

            def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_auth(self) -> bool:
                provided = str(self.headers.get("X-Daemon-Token") or "").strip()
                if not provided or not secrets.compare_digest(provided, daemon.ipc_token):
                    self._send_json(401, {"error": "Unauthorized daemon IPC request."})
                    return False
                return True

            def _read_json_body(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(length).decode("utf-8", errors="replace").strip()
                if not raw:
                    return {}
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("Expected JSON object body.")
                return parsed

            def do_GET(self) -> None:  # noqa: N802
                if not self._check_auth():
                    return
                if self.path == "/health":
                    self._send_json(200, daemon.get_health_payload())
                    return
                self._send_json(404, {"error": f"Unknown endpoint: GET {self.path}"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_auth():
                    return
                try:
                    body = self._read_json_body()
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON request body: {exc}"})
                    return

                try:
                    if self.path == "/acquire":
                        snapshot = daemon.submit_acquire_job(body)
                        self._send_json(200, snapshot)
                        return

                    if self.path == "/stop-jobs":
                        res = daemon.stop_acquire_jobs(
                            job_ids=body.get("job_ids"),
                            accelerator=body.get("accelerator"),
                            stop_all=bool(body.get("stop_all", False)),
                            stop_timeout=float(body.get("stop_timeout", DEFAULT_STOP_TIMEOUT)),
                        )
                        self._send_json(200, res)
                        return

                    if self.path == "/register-runtime":
                        raw_rt = body.get("runtime")
                        if not isinstance(raw_rt, dict):
                            raw_rt = {"name": str(body.get("runtime_name") or "").strip()}
                        auth = _AuthConfig(
                            access_token=str(body.get("access_token")).strip() if body.get("access_token") else None,
                            token_file=str(body.get("token_file")).strip() if body.get("token_file") else None,
                            quota_project=str(body.get("quota_project")).strip() if body.get("quota_project") else None,
                            api_base_url=str(body.get("api_base_url") or COLAB_API_BASE).strip() or COLAB_API_BASE,
                        )
                        reg, lk_auto_started = daemon._register_runtime_internal(
                            raw_rt,
                            auth=auth,
                            trigger_armed_long_keepalive=True,
                        )
                        self._send_json(
                            200,
                            {
                                "registered": reg,
                                "long_keepalive_auto_started": lk_auto_started,
                            },
                        )
                        return

                    if self.path == "/unregister-runtime":
                        names = body.get("runtime_names") or []
                        if isinstance(names, str):
                            names = [names]
                        removed = daemon.unregister_runtimes(
                            [str(x) for x in names],
                            close_sessions=bool(body.get("close_sessions", True)),
                        )
                        self._send_json(200, {"unregistered": removed})
                        return

                    if self.path == "/long-keepalive/start":
                        res = daemon.start_long_keepalive(body)
                        self._send_json(200, res)
                        return

                    if self.path == "/long-keepalive/cancel":
                        res = daemon.cancel_long_keepalive(
                            wait_timeout=float(body.get("wait_timeout", 15.0)),
                        )
                        self._send_json(200, res)
                        return

                    if self.path == "/shutdown":
                        res = daemon.perform_shutdown(
                            keep_runtimes=bool(body.get("keep_runtimes", False)),
                            wait_timeout=float(body.get("wait_timeout", 120.0)),
                            stop_timeout=float(body.get("stop_timeout", DEFAULT_STOP_TIMEOUT)),
                        )
                        self._send_json(200, res)
                        daemon.trigger_async_server_stop()
                        return

                    self._send_json(404, {"error": f"Unknown endpoint: POST {self.path}"})
                except _DaemonIpcError as exc:
                    self._send_json(exc.status_code or 400, {"error": str(exc)})
                except (ValueError, FileNotFoundError) as exc:
                    self._send_json(400, {"error": str(exc)})
                except RuntimeError as exc:
                    code = 503 if "shutting down" in str(exc).lower() else 500
                    self._send_json(code, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})

        return _DaemonHttpHandler

    def serve_forever(self) -> int:
        """Start loopback HTTP server and keep-alive thread until shutdown."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        _jobs_dir(self.state_dir).mkdir(parents=True, exist_ok=True)
        _logs_dir(self.state_dir).mkdir(parents=True, exist_ok=True)

        self._httpd = _DaemonThreadingHTTPServer((self.host, 0), self._make_handler_class())
        self.port = int(self._httpd.server_port)

        def _handle_signal(signum: int, _frame: Any) -> None:
            # On external SIGTERM/SIGINT, cancel local threads & exit cleanly WITHOUT deleting remote runtimes.
            self._log(f"Received signal {signum}; initiating local daemon exit.")
            self._shutting_down = True
            self._shutdown_event.set()
            self._keepalive_wake_event.set()
            with self._lock:
                for job in self._acquire_jobs.values():
                    job.stop_event.set()
                if self._long_keepalive.cancel_event is not None:
                    self._long_keepalive.cancel_event.set()
            self.trigger_async_server_stop()

        for sig_name in ("SIGTERM", "SIGINT"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, _handle_signal)
                except (OSError, ValueError):
                    pass

        self._keepalive_thread = threading.Thread(
            target=self._keepalive_loop,
            name="daemon-keepalive-loop",
            daemon=True,
        )
        self._keepalive_thread.start()
        self.persist_state()
        self._log(
            f"Singleton daemon listening on http://{self.host}:{self.port} "
            f"(state_dir={self.state_dir}, keepalive_interval={self.keepalive_interval:g}s)."
        )

        try:
            self._httpd.serve_forever(poll_interval=0.1)
        finally:
            self._shutdown_event.set()
            self._keepalive_wake_event.set()
            try:
                self._httpd.server_close()
            except Exception:
                pass
            if self._keepalive_thread is not None and self._keepalive_thread.is_alive():
                self._keepalive_thread.join(timeout=2.0)
            # Clean daemon.json if it still points to this daemon instance.
            state_path = _daemon_state_path(self.state_dir)
            cur = _read_json_dict(state_path)
            if isinstance(cur, dict) and cur.get("pid") == self.pid:
                try:
                    state_path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._log("Singleton daemon exited.")
        return 0


def _run_singleton_daemon(args: argparse.Namespace) -> int:
    """Internal entry point executed by the detached singleton daemon process."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(line_buffering=True)
            except Exception:
                pass

    default_stdout = sys.stdout
    default_stderr = sys.stderr
    stdout_router = _ThreadLocalStreamRouter(default_stdout)
    stderr_router = _ThreadLocalStreamRouter(default_stderr)
    sys.stdout = stdout_router  # type: ignore[assignment]
    sys.stderr = stderr_router  # type: ignore[assignment]

    state_dir = _resolve_state_dir(getattr(args, "state_dir", None))
    keepalive_interval = _get_effective_keepalive_interval(
        getattr(args, "keepalive_interval", None)
    )
    daemon = _SingletonRuntimeDaemon(
        state_dir,
        keepalive_interval=keepalive_interval,
        stdout_router=stdout_router,
        stderr_router=stderr_router,
        default_log_stream=default_stdout,
    )
    return daemon.serve_forever()


# ---------------------------------------------------------------------------
# CLI Helpers & Subcommand Handlers
# ---------------------------------------------------------------------------


def _format_daemon_launch_summary(record: Dict[str, Any]) -> str:
    """Format human-readable output after submitting a background acquire job to the singleton daemon."""
    job_id = record.get("job_id") or "?"
    log_file = record.get("log_file") or "?"
    state_file = record.get("state_file") or "?"
    daemon_pid = record.get("daemon_pid") or record.get("pid") or "?"
    lines = [
        "Started background Colab runtime acquisition daemon:",
        f"  job_id:        {job_id}",
        f"  pid:           {record.get('pid') or '?'}",
        f"  daemon_pid:    {daemon_pid}",
        f"  status:        {_format_job_status_display(record)}",
        f"  accelerator:   {record.get('accelerator') or '?'}",
        f"  wait_interval: {record.get('wait_interval')}s",
        f"  wait_retries:  {record.get('wait_retries')}",
        f"  log_file:      {log_file}",
        f"  state_file:    {state_file}",
    ]
    if record.get("out_file"):
        lines.append(f"  out_file:      {record['out_file']}")
    lines.extend(
        [
            "",
            "Usage hints:",
            "  Tail acquisition log:",
            f"    tail -f {log_file}",
            "  Check acquisition status:",
            f"    .venv/bin/python vision_training/colab_runtime_manager.py status {job_id}",
            "  Stop acquisition (keeps daemon & acquired runtimes alive):",
            f"    .venv/bin/python vision_training/colab_runtime_manager.py stop {job_id}",
            "  Shut down daemon and release all managed runtimes:",
            "    .venv/bin/python vision_training/colab_runtime_manager.py exit",
        ]
    )
    return "\n".join(lines)


def _submit_acquire_to_singleton_daemon(args: argparse.Namespace) -> int:
    """Ensure singleton daemon is running and submit a background acquire job via HTTP IPC."""
    state_dir = _resolve_state_dir(args.state_dir)
    accelerator = str(args.accelerator or "").strip()
    log_file = (
        str(Path(args.log_file).expanduser().resolve())
        if args.log_file and str(args.log_file).strip()
        else None
    )
    out_file = (
        str(Path(args.out_file).expanduser().resolve())
        if args.out_file and str(args.out_file).strip()
        else None
    )
    raw_token_file = getattr(args, "token_file", None)
    token_file = (
        str(Path(raw_token_file).expanduser().resolve())
        if raw_token_file and str(raw_token_file).strip()
        else None
    )
    raw_access_token = getattr(args, "access_token", None)
    raw_quota_project = getattr(args, "quota_project", None)
    raw_api_base_url = getattr(args, "api_base_url", None)
    runtime_id = args.runtime_id.strip() if args.runtime_id and args.runtime_id.strip() else None

    try:
        daemon_info = _ensure_singleton_daemon(state_dir)
        req_body: Dict[str, Any] = {
            "accelerator": accelerator,
            "high_mem": bool(args.high_mem),
            "runtime_id": runtime_id,
            "wait_timeout": float(args.wait_timeout),
            "wait_interval": float(args.wait_interval),
            "wait_retries": int(args.wait_retries),
            "log_file": log_file,
            "out_file": out_file,
            "access_token": raw_access_token if (raw_access_token and str(raw_access_token).strip()) else None,
            "token_file": token_file,
            "quota_project": str(raw_quota_project).strip() if raw_quota_project else None,
            "api_base_url": str(raw_api_base_url or COLAB_API_BASE),
        }
        code, payload = _daemon_ipc_request(daemon_info, "POST", "/acquire", body=req_body)
        if code != 200:
            err_msg = payload.get("error") or f"Daemon rejected acquire request (HTTP {code})"
            print(f"ERROR: {err_msg}", file=sys.stderr)
            return 1
    except (RuntimeError, _DaemonIpcError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(_format_daemon_launch_summary(payload))
    return 0


def _terminate_pid(pid: int, *, stop_timeout: float) -> Tuple[bool, Optional[str]]:
    """Send SIGTERM, wait up to stop_timeout, escalate to SIGKILL if needed, and reap."""
    if not _is_pid_alive(pid):
        return True, None

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        _reap_child_nonblocking(pid)
        return True, None
    except OSError as exc:
        return False, f"Failed to send SIGTERM to pid {pid}: {exc}"

    deadline = time.monotonic() + stop_timeout
    while time.monotonic() < deadline:
        _reap_child_nonblocking(pid)
        if not _is_pid_alive(pid):
            return True, None
        time.sleep(0.05)

    sigkill = getattr(signal, "SIGKILL", None)
    if sigkill is not None:
        try:
            os.kill(pid, sigkill)
        except ProcessLookupError:
            _reap_child_nonblocking(pid)
            return True, None
        except OSError as exc:
            return False, f"Failed to send SIGKILL to pid {pid}: {exc}"

        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            _reap_child_nonblocking(pid)
            if not _is_pid_alive(pid):
                return True, None
            time.sleep(0.05)

    return (not _is_pid_alive(pid)), (f"Process {pid} did not terminate" if _is_pid_alive(pid) else None)


def stop_acquire_jobs(
    *,
    state_dir: Path,
    job_ids: List[str],
    accelerator: Optional[str],
    stop_all: bool,
    stop_timeout: float,
    json_output: bool,
) -> int:
    """Stop one or more running background acquire jobs WITHOUT exiting the singleton daemon."""
    deduped_ids: List[str] = []
    seen_ids: set[str] = set()
    for raw_id in job_ids:
        cleaned = str(raw_id or "").strip()
        if cleaned and cleaned not in seen_ids:
            seen_ids.add(cleaned)
            deduped_ids.append(cleaned)

    daemon_info = _probe_live_daemon_info(state_dir)
    daemon_status = _get_live_daemon_status(state_dir, query_http=True, timeout=1.5)
    live_daemon_pid = daemon_info.get("pid") if isinstance(daemon_info, dict) else None

    target_records: List[Dict[str, Any]] = []
    if deduped_ids:
        for job_id in deduped_ids:
            job_file = _job_file_path(state_dir, job_id)
            rec = _refresh_job_record(
                job_file,
                daemon_status=daemon_status,
                _daemon_status_loaded=True,
            )
            if rec is None:
                print(f"ERROR: Acquire job not found: {job_id} (in {state_dir})", file=sys.stderr)
                return 1
            target_records.append(rec)
    else:
        running = _list_job_records(
            state_dir,
            accelerator=accelerator,
            running_only=True,
            daemon_status=daemon_status,
            _daemon_status_loaded=True,
        )
        if not running:
            if json_output:
                print(
                    json.dumps(
                        {"stopped": [], "already_stopped": [], "failed": []},
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                print("No running acquire daemon jobs found.")
            return 0
        if len(running) > 1 and not stop_all:
            details = ", ".join(
                f"{r.get('job_id')} (pid={r.get('pid')}, accelerator={r.get('accelerator')}, log={r.get('log_file')})"
                for r in running
            )
            print(
                f"ERROR: Multiple running acquire daemon jobs found ({len(running)}): {details}. "
                "Specify --job <id> or pass -a.",
                file=sys.stderr,
            )
            return 1
        target_records = running

    stopped: List[Dict[str, Any]] = []
    already_stopped: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []

    daemon_target_ids: List[str] = []
    legacy_targets: List[Dict[str, Any]] = []

    for rec in target_records:
        job_id = str(rec.get("job_id") or "")
        pid = rec.get("pid")
        log_file = rec.get("log_file")
        accel = rec.get("accelerator")
        eff_status = str(rec.get("effective_status") or rec.get("status") or "")

        if not rec.get("alive") or eff_status not in ("starting", "running"):
            already_stopped.append(
                {
                    "job_id": job_id,
                    "pid": pid,
                    "accelerator": accel,
                    "log_file": log_file,
                    "status": eff_status,
                }
            )
            continue

        if (
            daemon_info is not None
            and rec.get("daemon_managed")
            and (rec.get("daemon_pid") == live_daemon_pid or pid == live_daemon_pid)
        ):
            daemon_target_ids.append(job_id)
        else:
            legacy_targets.append(rec)

    # Stop singleton-daemon-managed acquire jobs via POST /stop-jobs (keeps daemon alive!).
    if daemon_target_ids and daemon_info is not None:
        try:
            code, resp = _daemon_ipc_request(
                daemon_info,
                "POST",
                "/stop-jobs",
                body={
                    "job_ids": daemon_target_ids,
                    "stop_all": False,
                    "stop_timeout": float(stop_timeout),
                },
                timeout=max(_DAEMON_IPC_TIMEOUT, float(stop_timeout) + 5.0),
            )
            if code == 200:
                stopped.extend(resp.get("stopped") or [])
                failed.extend(resp.get("failed") or [])
                for na_id in resp.get("not_active") or []:
                    latest = _refresh_job_record(_job_file_path(state_dir, na_id)) or {}
                    already_stopped.append(
                        {
                            "job_id": na_id,
                            "pid": latest.get("pid"),
                            "accelerator": latest.get("accelerator"),
                            "log_file": latest.get("log_file"),
                            "status": latest.get("effective_status") or latest.get("status") or "stopped",
                        }
                    )
            else:
                err_msg = str(resp.get("error") or f"Daemon returned HTTP {code}")
                for jid in daemon_target_ids:
                    failed.append({"job_id": jid, "pid": live_daemon_pid, "error": err_msg})
        except _DaemonIpcError as exc:
            for jid in daemon_target_ids:
                failed.append({"job_id": jid, "pid": live_daemon_pid, "error": str(exc)})

    # Fallback ONLY for legacy/non-daemon standalone worker PIDs (never terminate live singleton daemon!).
    for rec in legacy_targets:
        job_id = str(rec.get("job_id") or "")
        pid = rec.get("pid")
        log_file = rec.get("log_file")
        accel = rec.get("accelerator")
        job_file = Path(str(rec.get("state_file") or _job_file_path(state_dir, job_id)))

        if live_daemon_pid is not None and pid == live_daemon_pid:
            failed.append(
                {
                    "job_id": job_id,
                    "pid": pid,
                    "accelerator": accel,
                    "log_file": log_file,
                    "error": "Refusing to terminate singleton daemon PID from 'stop'; use 'exit' to stop daemon.",
                }
            )
            continue

        ok, err_msg = _terminate_pid(int(pid), stop_timeout=stop_timeout)
        if ok:
            latest = _read_job_record(job_file) or rec
            if str(latest.get("status") or "") in ("starting", "running"):
                now = _utc_now_iso()
                _write_json_atomic(
                    job_file,
                    {
                        **latest,
                        "status": "stopped",
                        "updated_at": now,
                        "finished_at": now,
                        "error": "Stopped by user request",
                    },
                )
            stopped.append(
                {
                    "job_id": job_id,
                    "pid": pid,
                    "accelerator": accel,
                    "log_file": log_file,
                    "status": "stopped",
                }
            )
        else:
            failed.append(
                {
                    "job_id": job_id,
                    "pid": pid,
                    "accelerator": accel,
                    "log_file": log_file,
                    "error": err_msg or "Failed to stop worker process",
                }
            )

    if json_output:
        print(
            json.dumps(
                {
                    "stopped": stopped,
                    "already_stopped": already_stopped,
                    "failed": failed,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        for item in stopped:
            print(
                f"Stopped acquire job {item['job_id']} (pid={item['pid']}, "
                f"accelerator={item['accelerator']}, log={item['log_file']})"
            )
        for item in already_stopped:
            print(
                f"Acquire job {item['job_id']} is already {item['status']} "
                f"(log={item['log_file']})"
            )
        for item in failed:
            print(
                f"ERROR: Failed to stop acquire job {item['job_id']} (pid={item['pid']}): {item['error']}",
                file=sys.stderr,
            )

    return 1 if failed else 0


def cmd_acquire(args: argparse.Namespace) -> int:
    """Acquire a persistent Colab runtime (via singleton daemon by default) or stop running acquisitions."""
    explicit_flags = getattr(args, "_explicit_flags", set())
    if args.stop:
        if (
            args.foreground
            or args.high_mem
            or args.runtime_id
            or args.out_file
            or args.log_file
            or "wait_timeout" in explicit_flags
            or "wait_interval" in explicit_flags
            or "wait_retries" in explicit_flags
        ):
            print(
                "ERROR: -s cannot be combined with --fore, --high, --rt, --out, --log, "
                "--wait-t, --wait-i, or --wait-r.",
                file=sys.stderr,
            )
            return 1
        auth_err = _reject_auth_flags_if_present(args, "acquire -s")
        if auth_err:
            print(f"ERROR: {auth_err}", file=sys.stderr)
            return 1
        if args.all and args.job_id:
            print(
                "ERROR: Cannot combine --job with -a when stopping acquire jobs.",
                file=sys.stderr,
            )
            return 1
        if args.job_id and args.accelerator:
            print(
                "ERROR: Cannot combine --job with --accel filter when stopping acquire jobs.",
                file=sys.stderr,
            )
            return 1
        stop_timeout = float(getattr(args, "stop_timeout", DEFAULT_STOP_TIMEOUT))
        err = _validate_positive_finite(stop_timeout, "--stop-t")
        if err:
            print(f"ERROR: {err}", file=sys.stderr)
            return 1

        job_ids = [args.job_id] if args.job_id else []
        return stop_acquire_jobs(
            state_dir=_resolve_state_dir(args.state_dir),
            job_ids=job_ids,
            accelerator=args.accelerator,
            stop_all=bool(args.all),
            stop_timeout=stop_timeout,
            json_output=bool(args.json),
        )

    if args.all or args.job_id or "stop_timeout" in explicit_flags:
        print(
            "ERROR: -a, --job, and --stop-t can only be used together with -s.",
            file=sys.stderr,
        )
        return 1

    accelerator = str(args.accelerator or "").strip()
    if not accelerator:
        print(
            "ERROR: --accel is required unless -s is specified.",
            file=sys.stderr,
        )
        return 1
    if accelerator.upper() == "ANY":
        print(
            "ERROR: --accel ANY is not supported; use --accel AUTO or an explicit accelerator name "
            "(T4, L4, G4, A100, H100, V5E1, V6E1, NONE).",
            file=sys.stderr,
        )
        return 1

    args.wait_timeout = float(getattr(args, "wait_timeout", 300.0))
    args.wait_interval = float(getattr(args, "wait_interval", DEFAULT_ACCELERATOR_WAIT_INTERVAL))
    args.wait_retries = int(getattr(args, "wait_retries", DEFAULT_ACCELERATOR_WAIT_RETRIES))

    err = _validate_positive_finite(args.wait_timeout, "--wait-t")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    err = _validate_non_negative_finite(args.wait_interval, "--wait-i")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if args.wait_retries < 0:
        print(f"ERROR: --wait-r must be >= 0, got: {args.wait_retries}", file=sys.stderr)
        return 1

    if args.foreground:
        return _run_acquire_foreground(args)

    return _submit_acquire_to_singleton_daemon(args)


def cmd_stop_acquire(args: argparse.Namespace) -> int:
    """Stop one or more running background Colab runtime acquisition jobs (daemon stays running)."""
    auth_err = _reject_auth_flags_if_present(args, "'stop'")
    if auth_err:
        print(f"ERROR: {auth_err}", file=sys.stderr)
        return 1

    err = _validate_positive_finite(args.stop_timeout, "--stop-t")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    job_ids: List[str] = list(args.job_ids or [])
    if args.job_id and str(args.job_id).strip():
        job_ids.append(str(args.job_id).strip())

    if args.all and job_ids:
        print(
            "ERROR: Cannot combine explicit job ID(s) with -a.",
            file=sys.stderr,
        )
        return 1
    if job_ids and args.accelerator:
        print(
            "ERROR: Cannot combine explicit job ID(s) with --accel filter.",
            file=sys.stderr,
        )
        return 1

    return stop_acquire_jobs(
        state_dir=_resolve_state_dir(args.state_dir),
        job_ids=job_ids,
        accelerator=args.accelerator,
        stop_all=bool(args.all),
        stop_timeout=float(args.stop_timeout),
        json_output=bool(args.json),
    )


def _format_daemon_status_header(daemon_status: Optional[Dict[str, Any]]) -> str:
    """Format a compact singleton daemon summary header for human-readable 'status' output."""
    if not daemon_status or not daemon_status.get("daemon_alive"):
        return "Singleton Daemon: not running"
    pid = daemon_status.get("pid")
    managed = daemon_status.get("managed_runtimes") or {}
    active_jobs = daemon_status.get("active_acquire_jobs") or []
    long_ka = daemon_status.get("long_keepalive") or {}
    if long_ka.get("enabled"):
        if long_ka.get("armed") and not long_ka.get("runtime_name"):
            lk_interval = long_ka.get("interval")
            interval_part = f", interval={lk_interval:g}s" if isinstance(lk_interval, (int, float)) else ""
            imm_part = ", immediate" if long_ka.get("immediate") else ""
            lk_desc = f"armed (waiting for runtime{interval_part}{imm_part})"
        else:
            lk_rt = long_ka.get("runtime_name") or "?"
            lk_state = "training" if long_ka.get("training_active") else "scheduled"
            lk_desc = f"enabled ({lk_rt}, {lk_state}, cycles={long_ka.get('cycles_completed', 0)})"
    else:
        lk_desc = "off"
    return (
        f"Singleton Daemon: running (pid={pid}, managed_runtimes={len(managed)}, "
        f"active_acquire_jobs={len(active_jobs)}, long_keepalive={lk_desc})"
    )


def _format_job_detail(record: Dict[str, Any]) -> str:
    """Format a single acquire job record for human-readable display."""
    runtime = record.get("runtime") if isinstance(record.get("runtime"), dict) else {}
    runtime_name = str(runtime.get("name") or "-")
    lines = [
        "Acquire Daemon Job:",
        f"  job_id:       {record.get('job_id') or '?'}",
        f"  pid:          {record.get('pid') or '-'}",
        f"  daemon_pid:   {record.get('daemon_pid') or '-'}",
        f"  daemon_alive: {bool(record.get('daemon_alive'))}",
        f"  status:       {_format_job_status_display(record)}",
        f"  alive:        {bool(record.get('alive'))}",
        f"  accelerator:  {record.get('accelerator') or '?'}",
        f"  runtime:      {runtime_name}",
        f"  created_at:   {record.get('created_at') or '-'}",
        f"  finished_at:  {record.get('finished_at') or '-'}",
        f"  log_file:     {record.get('log_file') or '-'}",
        f"  state_file:   {record.get('state_file') or '-'}",
    ]
    if record.get("out_file"):
        lines.append(f"  out_file:     {record['out_file']}")
    if record.get("error"):
        lines.append(f"  error:        {record['error']}")
    return "\n".join(lines)


def _format_jobs_table(records: List[Dict[str, Any]]) -> str:
    """Format acquire daemon job records as an aligned table."""
    if not records:
        return "No acquire daemon jobs found."

    headers = ("JOB_ID", "PID", "STATUS", "ACCELERATOR", "RUNTIME", "LOG_FILE")
    rows: List[Tuple[str, ...]] = []
    for rec in records:
        rt = rec.get("runtime") if isinstance(rec.get("runtime"), dict) else {}
        rows.append(
            (
                str(rec.get("job_id") or "-"),
                str(rec.get("pid") or "-"),
                _format_job_status_display(rec),
                str(rec.get("accelerator") or "-"),
                str(rt.get("name") or "-"),
                str(rec.get("log_file") or "-"),
            )
        )

    widths = [
        max(len(headers[col]), max(len(row[col]) for row in rows))
        for col in range(len(headers))
    ]
    header_line = "  ".join(headers[col].ljust(widths[col]) for col in range(len(headers)))
    sep_line = "  ".join("-" * widths[col] for col in range(len(headers)))
    body_lines = [
        "  ".join(row[col].ljust(widths[col]) for col in range(len(headers)))
        for row in rows
    ]
    return "\n".join([f"Acquire Daemon Jobs ({len(records)}):", header_line, sep_line, *body_lines])


def cmd_acquire_status(args: argparse.Namespace) -> int:
    """Inspect status of background Colab runtime acquisition jobs and singleton daemon."""
    auth_err = _reject_auth_flags_if_present(args, "'status'")
    if auth_err:
        print(f"ERROR: {auth_err}", file=sys.stderr)
        return 1

    state_dir = _resolve_state_dir(args.state_dir)
    daemon_status = _get_live_daemon_status(state_dir, query_http=True, timeout=1.5)

    if args.job_id and str(args.job_id).strip():
        if args.accelerator is not None or args.running_only:
            print(
                "ERROR: --accel and --run cannot be combined with a positional job_id.",
                file=sys.stderr,
            )
            return 1
        job_id = str(args.job_id).strip()
        rec = _refresh_job_record(
            _job_file_path(state_dir, job_id),
            daemon_status=daemon_status,
            _daemon_status_loaded=True,
        )
        if rec is None:
            print(f"ERROR: Acquire job not found: {job_id} (in {state_dir})", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(rec, indent=2, ensure_ascii=False))
        else:
            print(_format_daemon_status_header(daemon_status))
            print(_format_job_detail(rec))
        return 0

    records = _list_job_records(
        state_dir,
        accelerator=args.accelerator,
        running_only=bool(args.running_only),
        daemon_status=daemon_status,
        _daemon_status_loaded=True,
    )
    if args.json:
        print(json.dumps(records, indent=2, ensure_ascii=False))
    else:
        print(_format_daemon_status_header(daemon_status))
        print(_format_jobs_table(records))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    """List currently active Colab runtimes with training & keep-alive status enrichment."""
    if args.names_only and args.out_file:
        print("ERROR: --names cannot be combined with --out.", file=sys.stderr)
        return 1
    try:
        state_dir = _resolve_state_dir(getattr(args, "state_dir", None))
        rest_client = _build_client_from_args(args)
        raw_runtimes = rest_client.list_runtimes()
        records = [normalize_runtime_record(rt) for rt in raw_runtimes]
        records = filter_runtime_records(
            records,
            accelerator=args.accelerator,
            variant=args.variant,
        )

        if not args.names_only:
            records = enrich_runtime_records_with_status(
                records,
                raw_runtimes,
                state_dir=state_dir,
                rest_client=rest_client,
                probe_remote=True,
                probe_timeout=3.0,
            )

        saved_path: Optional[Path] = None
        if args.out_file:
            saved_path = write_json_file(Path(args.out_file), records)

        if args.json:
            print(json.dumps(records, indent=2, ensure_ascii=False))
        elif args.names_only:
            for rec in records:
                if rec.get("name"):
                    print(rec["name"])
        else:
            armed_lk: Optional[Dict[str, Any]] = None
            if not records:
                daemon_status = _get_live_daemon_status(state_dir, query_http=True, timeout=1.5)
                if isinstance(daemon_status, dict) and isinstance(daemon_status.get("long_keepalive"), dict):
                    lk_info = daemon_status["long_keepalive"]
                    if lk_info.get("enabled") and lk_info.get("armed"):
                        armed_lk = lk_info
            print(format_runtime_table(records, long_keepalive_armed=armed_lk))
            if saved_path is not None:
                print(f"Saved {len(records)} runtime record(s) -> {saved_path}")
        return 0
    except (ColabApiError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def cmd_get(args: argparse.Namespace) -> int:
    """Fetch and print normalized metadata (enriched with training & keep-alive status) for a runtime."""
    try:
        state_dir = _resolve_state_dir(getattr(args, "state_dir", None))
        target_name = resolve_single_runtime_target(args.runtime)
        rest_client = _build_client_from_args(args)
        raw_runtime = rest_client.get_runtime(target_name)
        if isinstance(raw_runtime, dict) and not raw_runtime.get("name"):
            raw_runtime = {**raw_runtime, "name": target_name}
        record = normalize_runtime_record(raw_runtime)
        enriched = enrich_runtime_records_with_status(
            [record],
            [raw_runtime] if isinstance(raw_runtime, dict) else [],
            state_dir=state_dir,
            rest_client=rest_client,
            probe_remote=True,
            probe_timeout=3.0,
        )[0]

        if args.json:
            print(json.dumps(enriched, indent=2, ensure_ascii=False))
        else:
            print(format_runtime_detail(enriched, heading="Colab Runtime:", include_hints=True))
        return 0
    except (ColabApiError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def _notify_daemon_unregister(state_dir: Path, runtime_names: List[str]) -> None:
    """Best-effort notify a running singleton daemon that runtime(s) have been released."""
    if not runtime_names:
        return
    daemon_info = _probe_live_daemon_info(state_dir, timeout=1.5)
    if daemon_info is None:
        return
    try:
        _daemon_ipc_request(
            daemon_info,
            "POST",
            "/unregister-runtime",
            body={"runtime_names": list(runtime_names), "close_sessions": False},
            timeout=10.0,
        )
    except _DaemonIpcError:
        pass


def cmd_release(args: argparse.Namespace) -> int:
    """Release (delete) one or more Colab runtimes by name, ID, JSON file, or -a."""
    err = _validate_positive_finite(args.wait_timeout, "--wait-t")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    has_targets = bool(args.runtimes)
    if args.all and has_targets:
        print(
            "ERROR: Cannot combine positional runtime targets with -a. "
            "Pass either explicit runtime target(s) or -a.",
            file=sys.stderr,
        )
        return 1
    if not args.all and not has_targets:
        print(
            "ERROR: Specify one or more runtime targets (name, bare ID, or JSON file) or pass -a.",
            file=sys.stderr,
        )
        return 1
    if not args.all and (args.accelerator is not None or args.variant is not None):
        print(
            "ERROR: --accel and --var filters can only be used together with -a.",
            file=sys.stderr,
        )
        return 1

    try:
        state_dir = _resolve_state_dir(getattr(args, "state_dir", None))
        explicit_targets: List[str] = []
        if not args.all:
            explicit_targets = resolve_runtime_targets(list(args.runtimes))
            if not explicit_targets:
                print("ERROR: No runtime targets resolved.", file=sys.stderr)
                return 1

        rest_client = _build_client_from_args(args)

        if args.all:
            raw_runtimes = rest_client.list_runtimes()
            records = [normalize_runtime_record(rt) for rt in raw_runtimes]
            matched = filter_runtime_records(
                records,
                accelerator=args.accelerator,
                variant=args.variant,
            )
            seen: set[str] = set()
            targets: List[str] = []
            for rec in matched:
                rt_name = str(rec.get("name") or "").strip()
                if rt_name and rt_name not in seen:
                    seen.add(rt_name)
                    targets.append(rt_name)
            if not targets:
                if args.json:
                    print(json.dumps({"released": [], "failed": []}, indent=2, ensure_ascii=False))
                else:
                    print("No matching active Colab runtimes to release.")
                return 0
        else:
            targets = explicit_targets

        released: List[str] = []
        failed: List[Dict[str, str]] = []
        for rt_name in targets:
            if not args.json:
                print(f"Releasing Colab runtime: {rt_name}...", flush=True)
            try:
                rest_client.delete_runtime(rt_name, wait_timeout=args.wait_timeout)
                released.append(rt_name)
            except ColabApiError as exc:
                failed.append({"name": rt_name, "error": str(exc)})

        if released:
            _notify_daemon_unregister(state_dir, released)

        if args.json:
            print(
                json.dumps(
                    {"released": released, "failed": failed},
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            for rt_name in released:
                print(f"Released Colab runtime: {rt_name}")
            for item in failed:
                print(f"ERROR: Failed to release {item['name']}: {item['error']}", file=sys.stderr)
            if len(targets) > 1 or failed:
                print(
                    f"Release summary: {len(released)} released, {len(failed)} failed.",
                    file=sys.stderr if failed and not released else sys.stdout,
                )

        return 1 if failed else 0
    except (ColabApiError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def cmd_specs(args: argparse.Namespace) -> int:
    """List available Google Colab runtime specifications."""
    try:
        rest_client = _build_client_from_args(args)
        specs = rest_client.list_runtime_specs()
        if args.json:
            print(json.dumps(specs, indent=2, ensure_ascii=False))
        else:
            print_runtime_specs(specs)
        return 0
    except (ColabApiError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def cmd_long_keepalive(args: argparse.Namespace) -> int:
    """Enable or pre-arm long-term periodic 5-epoch detector training keep-alive for a single runtime."""
    err = _validate_positive_finite(args.interval, "--int")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    explicit_runtime = str(args.runtime).strip() if args.runtime and str(args.runtime).strip() else None
    arm_flag = bool(getattr(args, "arm", False))
    if arm_flag and explicit_runtime:
        print(
            "ERROR: Cannot combine an explicit runtime target with --ar.",
            file=sys.stderr,
        )
        return 1

    try:
        state_dir = _resolve_state_dir(args.state_dir)
        data_dir = (
            resolve_input_dir(args.data_dir, _REPO_ROOT)
            if args.data_dir and str(args.data_dir).strip()
            else DEFAULT_KEEPALIVE_DATA_DIR.resolve()
        )
        config_path = (
            resolve_input_file(args.config, _REPO_ROOT)
            if args.config and str(args.config).strip()
            else DEFAULT_KEEPALIVE_CONFIG.resolve()
        )

        # Validate config and dataset locally before any network or daemon calls.
        validate_training_config(config_path, stage="detector")
        _collect_and_validate_keepalive_dataset(data_dir)

        target_name: Optional[str] = None
        raw_runtime: Optional[Dict[str, Any]] = None
        arm_mode = False
        auto_bind_existing = False

        if arm_flag:
            arm_mode = True
            auto_bind_existing = False
        else:
            rest_client = _build_client_from_args(args)
            if explicit_runtime:
                target_name = resolve_single_runtime_target(explicit_runtime)
                raw_runtime = rest_client.get_runtime(target_name)
                if isinstance(raw_runtime, dict) and not raw_runtime.get("name"):
                    raw_runtime = {**raw_runtime, "name": target_name}
            else:
                listed = [rt for rt in rest_client.list_runtimes() if isinstance(rt, dict)]
                if len(listed) == 0:
                    # Pre-arm (standby): no active runtime yet; automatically activate once acquired.
                    arm_mode = True
                    auto_bind_existing = True
                elif len(listed) > 1:
                    candidates = ", ".join(
                        f"{rec['name']} ({rec['variant'] or '?'}/{rec['accelerator'] or '?'})"
                        for rec in (normalize_runtime_record(rt) for rt in listed)
                    )
                    print(
                        f"ERROR: Multiple active Colab runtimes found ({len(listed)}): {candidates}. "
                        "Specify a single runtime target explicitly, or pass --ar to pre-arm for the "
                        "next newly acquired runtime (目前只支持保活一个实例).",
                        file=sys.stderr,
                    )
                    return 1
                else:
                    selected_norm = normalize_runtime_record(listed[0])
                    target_name = selected_norm["name"]
                    raw_runtime = rest_client.get_runtime(target_name)
                    if isinstance(raw_runtime, dict):
                        if not raw_runtime.get("name"):
                            raw_runtime = {**raw_runtime, "name": target_name}
                        for spec_k in ("runtimeSpec", "spec", "key", "variant", "accelerator", "acceleratorType", "shape"):
                            if not raw_runtime.get(spec_k) and listed[0].get(spec_k):
                                raw_runtime = {**raw_runtime, spec_k: listed[0][spec_k]}

        raw_token_file = getattr(args, "token_file", None)
        token_file = (
            str(Path(raw_token_file).expanduser().resolve())
            if raw_token_file and str(raw_token_file).strip()
            else None
        )
        raw_access_token = getattr(args, "access_token", None)
        raw_quota_project = getattr(args, "quota_project", None)
        raw_api_base_url = getattr(args, "api_base_url", None)
        daemon_info = _ensure_singleton_daemon(state_dir)
        code, payload = _daemon_ipc_request(
            daemon_info,
            "POST",
            "/long-keepalive/start",
            body={
                "runtime_name": target_name,
                "runtime": raw_runtime,
                "arm": arm_mode,
                "auto_bind_existing": auto_bind_existing,
                "interval": float(args.interval),
                "immediate": bool(args.immediate),
                "data_dir": str(data_dir),
                "config_path": str(config_path),
                "access_token": raw_access_token if (raw_access_token and str(raw_access_token).strip()) else None,
                "token_file": token_file,
                "quota_project": str(raw_quota_project).strip() if raw_quota_project else None,
                "api_base_url": str(raw_api_base_url or COLAB_API_BASE),
            },
        )
        if code != 200:
            print(f"ERROR: {payload.get('error') or f'HTTP {code}'}", file=sys.stderr)
            return 1

        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        elif payload.get("armed") and not payload.get("runtime_name"):
            print("Armed long-term periodic training keep-alive (waiting for an acquired runtime):")
            print("  status:       armed (will auto-start once a runtime is acquired)")
            print(f"  daemon_pid:   {payload.get('daemon_pid')}")
            print(f"  interval:     {payload.get('interval'):g}s")
            print(f"  immediate:    {bool(payload.get('immediate'))}")
            print(f"  config_path:  {payload.get('config_path')}")
            print(f"  data_dir:     {payload.get('data_dir')}")
            print(f"  log_file:     {payload.get('log_file')}")
            print("")
            print("Usage hints:")
            print("  Acquire a runtime (long-term keep-alive will start automatically upon success):")
            print("    .venv/bin/python vision_training/colab_runtime_manager.py acquire --accel <TYPE>")
            print("  Check daemon & acquisition status:")
            print("    .venv/bin/python vision_training/colab_runtime_manager.py status")
            print("  Cancel armed long-term keep-alive:")
            print("    .venv/bin/python vision_training/colab_runtime_manager.py cancel-long-keepalive")
        else:
            print("Enabled long-term periodic training keep-alive (single-instance):")
            print(f"  runtime:      {payload.get('runtime_name')}")
            print(f"  daemon_pid:   {payload.get('daemon_pid')}")
            print(f"  interval:     {payload.get('interval'):g}s")
            print(f"  immediate:    {bool(payload.get('immediate'))}")
            print(f"  next_run_at:  {payload.get('next_run_at') or '-'}")
            print(f"  config_path:  {payload.get('config_path')}")
            print(f"  data_dir:     {payload.get('data_dir')}")
            print(f"  log_file:     {payload.get('log_file')}")
            print("")
            print("Usage hints:")
            print("  Check runtime training status:")
            print("    .venv/bin/python vision_training/colab_runtime_manager.py list")
            print("  Cancel long-term keep-alive (immediately aborts active training):")
            print("    .venv/bin/python vision_training/colab_runtime_manager.py cancel-long-keepalive")
        return 0
    except (ColabApiError, ValueError, FileNotFoundError, RuntimeError, _DaemonIpcError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def cmd_cancel_long_keepalive(args: argparse.Namespace) -> int:
    """Cancel long-term keep-alive and immediately abort any running keep-alive training."""
    auth_err = _reject_auth_flags_if_present(args, "'cancel-long-keepalive'")
    if auth_err:
        print(f"ERROR: {auth_err}", file=sys.stderr)
        return 1

    err = _validate_positive_finite(args.wait_timeout, "--wait-t")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    state_dir = _resolve_state_dir(args.state_dir)
    daemon_info = _probe_live_daemon_info(state_dir, timeout=2.0)
    if daemon_info is None:
        summary = {
            "cancelled": False,
            "was_enabled": False,
            "was_armed": False,
            "runtime_name": None,
            "training_aborted": False,
            "interrupted_kernel_id": None,
            "deleted_session_id": None,
            "worker_stopped": True,
            "daemon_alive": False,
            "daemon_pid": None,
        }
        if args.json:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        else:
            print("Long-term keep-alive is not active (no singleton daemon running).")
        return 0

    try:
        code, payload = _daemon_ipc_request(
            daemon_info,
            "POST",
            "/long-keepalive/cancel",
            body={"wait_timeout": float(args.wait_timeout)},
            timeout=max(_DAEMON_IPC_TIMEOUT, float(args.wait_timeout) + 10.0),
        )
        if code != 200:
            print(f"ERROR: {payload.get('error') or f'HTTP {code}'}", file=sys.stderr)
            return 1
    except _DaemonIpcError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if not payload.get("was_enabled"):
            print(
                f"Long-term keep-alive is not active "
                f"(singleton daemon pid={payload.get('daemon_pid')} remains running for normal keep-alive)."
            )
        elif payload.get("was_armed") and not payload.get("runtime_name"):
            print(
                f"Cancelled armed long-term keep-alive "
                f"(was waiting for an acquired runtime; "
                f"daemon_pid={payload.get('daemon_pid')} remains running for normal keep-alive)."
            )
        else:
            print(
                f"Cancelled long-term keep-alive for {payload.get('runtime_name')} "
                f"(training_aborted={bool(payload.get('training_aborted'))}, "
                f"daemon_pid={payload.get('daemon_pid')} remains running for normal keep-alive)."
            )
    return 0


def _clean_local_daemon_artifacts(state_dir: Path, existing_cleaned: Optional[List[str]] = None) -> List[str]:
    """Ensure <state_dir>/tmp/, daemon.json, and daemon.lock are removed, returning deduplicated paths."""
    cleaned: List[str] = list(existing_cleaned or [])
    seen = set(cleaned)

    def _record(p: Path) -> None:
        s = str(p)
        if s not in seen:
            seen.add(s)
            cleaned.append(s)

    tmp_path = _tmp_dir(state_dir)
    if tmp_path.exists():
        try:
            shutil.rmtree(tmp_path)
            _record(tmp_path)
        except OSError:
            pass

    for fpath in (_daemon_state_path(state_dir), _daemon_lock_path(state_dir)):
        if fpath.exists():
            try:
                fpath.unlink()
                _record(fpath)
            except OSError:
                pass
    return cleaned


def cmd_exit(args: argparse.Namespace) -> int:
    """Shut down the singleton daemon, clean up local state, and release daemon-managed runtimes by default."""
    explicit_flags = getattr(args, "_explicit_flags", set())
    if args.keep_runtimes and "wait_timeout" in explicit_flags:
        print("ERROR: --wait-t cannot be combined with --keep.", file=sys.stderr)
        return 1

    wait_timeout = float(getattr(args, "wait_timeout", 120.0))
    err = _validate_positive_finite(wait_timeout, "--wait-t")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    err = _validate_positive_finite(args.stop_timeout, "--stop-t")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    state_dir = _resolve_state_dir(args.state_dir)
    keep_runtimes = bool(args.keep_runtimes)
    daemon_info = _read_live_daemon_info(state_dir)

    if daemon_info is None:
        cleaned = _clean_local_daemon_artifacts(state_dir)
        summary = {
            "daemon_exited": False,
            "daemon_pid": None,
            "stopped_jobs": [],
            "cancelled_long_keepalive": False,
            "training_aborted": False,
            "closed_sessions": [],
            "released_runtimes": [],
            "failed_releases": [],
            "cleaned_paths": cleaned,
        }
        if args.json:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        else:
            print("No running singleton daemon found (cleaned any stale daemon files).")
        return 0

    daemon_pid = int(daemon_info["pid"])
    managed_names_fallback = list((daemon_info.get("managed_runtimes") or {}).keys())
    summary: Optional[Dict[str, Any]] = None

    try:
        ipc_timeout = max(
            _DAEMON_IPC_TIMEOUT,
            float(args.stop_timeout) + (0.0 if keep_runtimes else wait_timeout * max(1, len(managed_names_fallback))) + 15.0,
        )
        code, resp = _daemon_ipc_request(
            daemon_info,
            "POST",
            "/shutdown",
            body={
                "keep_runtimes": keep_runtimes,
                "wait_timeout": wait_timeout,
                "stop_timeout": float(args.stop_timeout),
            },
            timeout=ipc_timeout,
        )
        if code == 200 and isinstance(resp, dict):
            summary = dict(resp)
    except _DaemonIpcError:
        summary = None

    # Wait for daemon process to terminate cleanly; escalate if still alive.
    exit_deadline = time.monotonic() + float(args.stop_timeout)
    while time.monotonic() < exit_deadline:
        _reap_child_nonblocking(daemon_pid)
        if not _is_pid_alive(daemon_pid):
            break
        time.sleep(0.05)

    if _is_pid_alive(daemon_pid):
        _terminate_pid(daemon_pid, stop_timeout=float(args.stop_timeout))

    daemon_exited = not _is_pid_alive(daemon_pid)

    if summary is None:
        # Fallback if daemon IPC was unreachable while PID was alive.
        released_fallback: List[str] = []
        failed_fallback: List[Dict[str, str]] = []
        if not keep_runtimes and managed_names_fallback:
            try:
                client = _build_client_from_args(args)
                for rt_name in managed_names_fallback:
                    try:
                        client.delete_runtime(rt_name, wait_timeout=wait_timeout)
                        released_fallback.append(rt_name)
                    except ColabApiError as exc:
                        if exc.status_code == 404:
                            released_fallback.append(rt_name)
                        else:
                            failed_fallback.append({"name": rt_name, "error": str(exc)})
            except Exception as exc:
                for rt_name in managed_names_fallback:
                    failed_fallback.append({"name": rt_name, "error": str(exc)})

        summary = {
            "daemon_exited": daemon_exited,
            "daemon_pid": daemon_pid,
            "stopped_jobs": [],
            "cancelled_long_keepalive": False,
            "training_aborted": False,
            "closed_sessions": [],
            "released_runtimes": released_fallback,
            "failed_releases": failed_fallback,
            "cleaned_paths": [],
        }
    else:
        summary["daemon_exited"] = daemon_exited
        summary["daemon_pid"] = daemon_pid

    summary["cleaned_paths"] = _clean_local_daemon_artifacts(
        state_dir,
        existing_cleaned=summary.get("cleaned_paths"),
    )

    failed_releases = summary.get("failed_releases") or []
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(f"Singleton daemon exited: {summary['daemon_exited']} (pid={summary['daemon_pid']})")
        print(f"  stopped_jobs:             {len(summary.get('stopped_jobs') or [])}")
        print(f"  cancelled_long_keepalive: {bool(summary.get('cancelled_long_keepalive'))}")
        print(f"  training_aborted:         {bool(summary.get('training_aborted'))}")
        print(f"  closed_sessions:          {len(summary.get('closed_sessions') or [])}")
        print(f"  released_runtimes:        {len(summary.get('released_runtimes') or [])}")
        for rt_name in summary.get("released_runtimes") or []:
            print(f"    - {rt_name}")
        for item in failed_releases:
            print(f"ERROR: Failed to release {item.get('name')}: {item.get('error')}", file=sys.stderr)

    return 1 if (failed_releases or not daemon_exited) else 0


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------


class _TrackStoreAction(argparse.Action):
    """Store option value while recording ``dest`` in ``namespace._explicit_flags``."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: Optional[str] = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        explicit = getattr(namespace, "_explicit_flags", None)
        if not isinstance(explicit, set):
            explicit = set()
            setattr(namespace, "_explicit_flags", explicit)
        explicit.add(self.dest)


def _make_shared_auth_parser(*, suppress_defaults: bool = False) -> argparse.ArgumentParser:
    """Create a parent parser providing shared Colab auth and API base URL flags."""
    parent = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    default_none: Any = argparse.SUPPRESS if suppress_defaults else None
    default_base: Any = argparse.SUPPRESS if suppress_defaults else COLAB_API_BASE
    parent.add_argument(
        "--acc-tok",
        dest="access_token",
        metavar="ACCESS_TOKEN",
        action=_TrackStoreAction,
        default=default_none,
        help="Explicit OAuth2 access token with the colaboratory scope.",
    )
    parent.add_argument(
        "--tok",
        dest="token_file",
        metavar="TOKEN_FILE",
        action=_TrackStoreAction,
        default=default_none,
        help="Path to OAuth2 token or ADC credentials JSON file.",
    )
    parent.add_argument(
        "--quota",
        dest="quota_project",
        metavar="QUOTA_PROJECT",
        action=_TrackStoreAction,
        default=default_none,
        help="Optional GCP project ID sent via X-Goog-User-Project header.",
    )
    parent.add_argument(
        "--api",
        dest="api_base_url",
        metavar="API_BASE_URL",
        action=_TrackStoreAction,
        default=default_base,
        help=f"Colab REST API base URL (default: {COLAB_API_BASE}).",
    )
    return parent


def _build_singleton_daemon_parser() -> argparse.ArgumentParser:
    """Internal argument parser for detached --_sd invocation."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--_sd", dest="_singleton_daemon", action="store_true", required=True)
    parser.add_argument("--state", dest="state_dir", default=None)
    parser.add_argument("--ka-int", dest="keepalive_interval", type=float, default=None)
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Google Colab compute runtime management."""
    root_auth_parent = _make_shared_auth_parser(suppress_defaults=False)
    sub_auth_parent = _make_shared_auth_parser(suppress_defaults=True)

    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description=(
            "Manage persistent Google Colab compute runtimes "
            "(acquire, stop, status, list, get, release, specs, "
            "long-keepalive, cancel-long-keepalive, exit). "
            "All flags use prefix abbreviations only (no full long flag names or extra truncations). "
            "Shared auth/API flags (--acc-tok, --tok, --quota, --api) apply only to API-communicating "
            "subcommands (not stop, status, cancel-long-keepalive, or acquire -s)."
        ),
        parents=[root_auth_parent],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # acquire
    p_acquire = subparsers.add_parser(
        "acquire",
        allow_abbrev=False,
        parents=[sub_auth_parent],
        description=(
            "Acquire a persistent Colab runtime via the singleton background daemon (default) "
            "or synchronously with --fore, or stop running acquisitions with -s. "
            "In acquire mode (without -s), -a, --job, and --stop-t are rejected. "
            "In stop mode (-s), --fore, --high, --rt, --out, --log, --wait-t, --wait-i, --wait-r, "
            "and auth/API flags (--acc-tok, --tok, --quota, --api) are rejected."
        ),
        help=(
            "Acquire a persistent Colab runtime via the singleton background daemon (default) "
            "or stop running acquisitions with -s."
        ),
    )
    p_acquire.add_argument(
        "--accel",
        dest="accelerator",
        metavar="ACCELERATOR",
        required=False,
        default=None,
        help=(
            "Exact Colab accelerator name matching 'specs': "
            "T4, L4, G4, A100, H100 (GPU), V5E1, V6E1 (TPU), NONE (CPU), or AUTO. "
            "Required unless -s is passed (in -s mode, optional filter; cannot be combined with --job)."
        ),
    )
    p_acquire.add_argument(
        "--high",
        dest="high_mem",
        action="store_true",
        help="Prefer SHAPE_HIGHMEM when selecting a Colab runtime specification (acquire mode only).",
    )
    p_acquire.add_argument(
        "--rt",
        dest="runtime_id",
        metavar="RUNTIME_ID",
        default=None,
        help="Optional RFC-1034 runtimeId when creating a new Colab runtime (acquire mode only).",
    )
    p_acquire.add_argument(
        "--wait-t",
        dest="wait_timeout",
        metavar="WAIT_TIMEOUT",
        action=_TrackStoreAction,
        type=float,
        default=300.0,
        help="Per-attempt provisioning operation timeout in seconds (must be finite > 0; acquire mode only; default: 300).",
    )
    p_acquire.add_argument(
        "--wait-i",
        dest="wait_interval",
        metavar="WAIT_INTERVAL",
        action=_TrackStoreAction,
        type=float,
        default=DEFAULT_ACCELERATOR_WAIT_INTERVAL,
        help=(
            "Seconds to wait before retrying accelerator allocation when Colab reports no "
            f"available instance or timeout (acquire mode only; default: {int(DEFAULT_ACCELERATOR_WAIT_INTERVAL)})."
        ),
    )
    p_acquire.add_argument(
        "--wait-r",
        dest="wait_retries",
        metavar="WAIT_RETRIES",
        action=_TrackStoreAction,
        type=int,
        default=DEFAULT_ACCELERATOR_WAIT_RETRIES,
        help=(
            "Maximum retries waiting for Colab accelerator allocation "
            f"(0 disables retries; acquire mode only; default: {DEFAULT_ACCELERATOR_WAIT_RETRIES}, "
            f"i.e. {DEFAULT_ACCELERATOR_WAIT_RETRIES + 1} total attempts)."
        ),
    )
    p_acquire.add_argument(
        "--out",
        dest="out_file",
        metavar="OUT_FILE",
        default=None,
        help="Write normalized runtime JSON metadata to this file (acquire mode only; creates parent dirs).",
    )
    p_acquire.add_argument(
        "--fore",
        dest="foreground",
        action="store_true",
        help="Run acquisition synchronously in the foreground instead of submitting to the singleton daemon (acquire mode only).",
    )
    p_acquire.add_argument(
        "--log",
        dest="log_file",
        metavar="LOG_FILE",
        default=None,
        help=(
            "Path to acquisition log file "
            "(acquire mode only; default in background mode: <state-dir>/logs/<job_id>.log)."
        ),
    )
    p_acquire.add_argument(
        "--state",
        dest="state_dir",
        metavar="STATE_DIR",
        default=None,
        help=f"Directory for singleton daemon state, job records, and logs (default: {DEFAULT_STATE_DIR}).",
    )
    p_acquire.add_argument(
        "-s",
        dest="stop",
        action="store_true",
        help=(
            "Stop running background acquisition job(s) without exiting the singleton daemon "
            "(cannot be combined with --fore, --high, --rt, --out, --log, --wait-t, --wait-i, --wait-r, or auth/API flags)."
        ),
    )
    p_acquire.add_argument(
        "--job",
        dest="job_id",
        metavar="JOB_ID",
        default=None,
        help="Target background acquisition job ID (valid only with -s; cannot be combined with -a or --accel).",
    )
    p_acquire.add_argument(
        "-a",
        dest="all",
        action="store_true",
        help="Stop all running background acquisition jobs (valid only with -s; cannot be combined with --job).",
    )
    p_acquire.add_argument(
        "--stop-t",
        dest="stop_timeout",
        metavar="STOP_TIMEOUT",
        action=_TrackStoreAction,
        type=float,
        default=DEFAULT_STOP_TIMEOUT,
        help=(
            "Seconds to wait for graceful stop before force termination "
            f"(valid only with -s; default: {DEFAULT_STOP_TIMEOUT:g})."
        ),
    )
    p_acquire.add_argument(
        "-j",
        dest="json",
        action="store_true",
        help=(
            "Print pure JSON to stdout (daemon job metadata in background mode, normalized runtime dict "
            "with --fore, or stop summary with -s)."
        ),
    )
    p_acquire.set_defaults(handler=cmd_acquire)

    # stop
    p_stop = subparsers.add_parser(
        "stop",
        allow_abbrev=False,
        description=(
            "Stop one or more running background acquisition jobs (keeps singleton daemon & runtimes alive). "
            "Positional job_ids and --job may be combined; explicit job IDs cannot be combined with -a or --accel."
        ),
        help="Stop one or more running background acquisition jobs (keeps singleton daemon & runtimes alive).",
    )
    p_stop.add_argument(
        "job_ids",
        nargs="*",
        help="Optional acquire job ID(s) to stop (may be combined with --job; cannot be combined with -a or --accel).",
    )
    p_stop.add_argument(
        "--job",
        dest="job_id",
        metavar="JOB_ID",
        default=None,
        help="Optional acquire job ID to stop (may be combined with job_ids; cannot be combined with -a or --accel).",
    )
    p_stop.add_argument(
        "--accel",
        dest="accelerator",
        metavar="ACCELERATOR",
        default=None,
        help="Filter running acquire jobs by accelerator when stopping without explicit job IDs (optionally with -a).",
    )
    p_stop.add_argument(
        "-a",
        dest="all",
        action="store_true",
        help="Stop all running background acquisition jobs (optionally filtered by --accel; cannot be combined with explicit job IDs).",
    )
    p_stop.add_argument(
        "--stop-t",
        dest="stop_timeout",
        metavar="STOP_TIMEOUT",
        type=float,
        default=DEFAULT_STOP_TIMEOUT,
        help=f"Seconds to wait for graceful stop (default: {DEFAULT_STOP_TIMEOUT:g}).",
    )
    p_stop.add_argument(
        "--state",
        dest="state_dir",
        metavar="STATE_DIR",
        default=None,
        help=f"Directory for singleton daemon state and logs (default: {DEFAULT_STATE_DIR}).",
    )
    p_stop.add_argument(
        "-j",
        dest="json",
        action="store_true",
        help="Print pure JSON stop summary.",
    )
    p_stop.set_defaults(handler=cmd_stop_acquire)

    # status
    p_job_status = subparsers.add_parser(
        "status",
        allow_abbrev=False,
        description=(
            "Inspect status and log paths of background acquisition jobs and the singleton daemon. "
            "--accel and --run are only valid when positional job_id is omitted."
        ),
        help="Inspect status and log paths of background acquisition jobs and the singleton daemon.",
    )
    p_job_status.add_argument(
        "job_id",
        nargs="?",
        default=None,
        help="Optional job ID to inspect in detail (cannot be combined with --accel or --run).",
    )
    p_job_status.add_argument(
        "--accel",
        dest="accelerator",
        metavar="ACCELERATOR",
        default=None,
        help="Filter jobs by accelerator (case-insensitive; valid only when job_id is omitted).",
    )
    p_job_status.add_argument(
        "--run",
        dest="running_only",
        action="store_true",
        help="Only show currently running background acquisition jobs (valid only when job_id is omitted).",
    )
    p_job_status.add_argument(
        "--state",
        dest="state_dir",
        metavar="STATE_DIR",
        default=None,
        help=f"Directory for singleton daemon state and logs (default: {DEFAULT_STATE_DIR}).",
    )
    p_job_status.add_argument(
        "-j",
        dest="json",
        action="store_true",
        help="Print pure JSON job object or array.",
    )
    p_job_status.set_defaults(handler=cmd_acquire_status)

    # list
    p_list = subparsers.add_parser(
        "list",
        allow_abbrev=False,
        parents=[sub_auth_parent],
        help="List currently active Colab runtimes with training and keep-alive status.",
    )
    p_list.add_argument(
        "--accel",
        dest="accelerator",
        metavar="ACCELERATOR",
        default=None,
        help="Optional case-insensitive accelerator filter (e.g. T4, L4, A100, V5E1, V6E1, NONE).",
    )
    p_list.add_argument(
        "--var",
        dest="variant",
        metavar="VARIANT",
        default=None,
        help="Optional case-insensitive variant filter (e.g. GPU, TPU, CPU, VARIANT_GPU).",
    )
    list_mode = p_list.add_mutually_exclusive_group()
    list_mode.add_argument(
        "-j",
        dest="json",
        action="store_true",
        help="Print a pure JSON array of normalized runtime records ([] when empty).",
    )
    list_mode.add_argument(
        "--names",
        dest="names_only",
        action="store_true",
        help=(
            "Print one canonical 'runtimes/<id>' resource name per line "
            "(skips daemon/remote status probing; cannot be combined with -j or --out)."
        ),
    )
    p_list.add_argument(
        "--out",
        dest="out_file",
        metavar="OUT_FILE",
        default=None,
        help="Write the JSON array of matching normalized runtime records to this file (cannot be combined with --names).",
    )
    p_list.add_argument(
        "--state",
        dest="state_dir",
        metavar="STATE_DIR",
        default=None,
        help=f"Directory for singleton daemon state (unused with --names; default: {DEFAULT_STATE_DIR}).",
    )
    p_list.set_defaults(handler=cmd_list)

    # get
    p_get = subparsers.add_parser(
        "get",
        allow_abbrev=False,
        parents=[sub_auth_parent],
        help="Inspect a single Colab runtime by resource name, bare ID, or JSON file.",
    )
    p_get.add_argument(
        "runtime",
        help="Runtime resource name ('runtimes/<id>'), bare '<id>', or path to a runtime JSON file.",
    )
    p_get.add_argument(
        "--state",
        dest="state_dir",
        metavar="STATE_DIR",
        default=None,
        help=f"Directory for singleton daemon state (default: {DEFAULT_STATE_DIR}).",
    )
    p_get.add_argument(
        "-j",
        dest="json",
        action="store_true",
        help="Print pure JSON of the normalized runtime dict.",
    )
    p_get.set_defaults(handler=cmd_get)

    # release
    p_release = subparsers.add_parser(
        "release",
        allow_abbrev=False,
        parents=[sub_auth_parent],
        description=(
            "Release (delete) one or more Colab runtimes and notify the singleton daemon. "
            "Either positional runtime target(s) or -a is required (mutually exclusive)."
        ),
        help="Release (delete) one or more Colab runtimes and notify the singleton daemon.",
    )
    p_release.add_argument(
        "runtimes",
        nargs="*",
        help="One or more runtime names ('runtimes/<id>'), bare IDs, or JSON files saved by acquire/list (mutually exclusive with -a).",
    )
    p_release.add_argument(
        "-a",
        dest="all",
        action="store_true",
        help="Release all currently listed runtimes (cannot be combined with positional runtime targets; optionally filtered by --accel and/or --var).",
    )
    p_release.add_argument(
        "--accel",
        dest="accelerator",
        metavar="ACCELERATOR",
        default=None,
        help="Optional case-insensitive accelerator filter (valid only with -a).",
    )
    p_release.add_argument(
        "--var",
        dest="variant",
        metavar="VARIANT",
        default=None,
        help="Optional case-insensitive variant filter (valid only with -a).",
    )
    p_release.add_argument(
        "--wait-t",
        dest="wait_timeout",
        metavar="WAIT_TIMEOUT",
        type=float,
        default=120.0,
        help="Timeout in seconds when waiting on delete LROs (must be finite > 0; default: 120).",
    )
    p_release.add_argument(
        "--state",
        dest="state_dir",
        metavar="STATE_DIR",
        default=None,
        help=f"Directory for singleton daemon state (default: {DEFAULT_STATE_DIR}).",
    )
    p_release.add_argument(
        "-j",
        dest="json",
        action="store_true",
        help='Print pure JSON summary: {"released": [...], "failed": [{"name": ..., "error": ...}]}.',
    )
    p_release.set_defaults(handler=cmd_release)

    # specs
    p_specs = subparsers.add_parser(
        "specs",
        allow_abbrev=False,
        parents=[sub_auth_parent],
        help="Query available Google Colab runtime specifications.",
    )
    p_specs.add_argument(
        "-j",
        dest="json",
        action="store_true",
        help="Print pure JSON array of runtime specifications.",
    )
    p_specs.set_defaults(handler=cmd_specs)

    # long-keepalive
    p_long_ka = subparsers.add_parser(
        "long-keepalive",
        allow_abbrev=False,
        parents=[sub_auth_parent],
        help=(
            "Enable or pre-arm long-term periodic 5-epoch detector training keep-alive for a single runtime "
            "(auto-arms when 0 active runtimes exist; waits --int before Cycle #1 by default)."
        ),
    )
    p_long_ka.add_argument(
        "runtime",
        nargs="?",
        default=None,
        help=(
            "Optional runtime target ('runtimes/<id>', bare '<id>', or JSON file). "
            "When omitted, auto-selects if exactly 1 active runtime exists, or pre-arms and waits "
            "for the next acquired runtime if 0 active runtimes exist (cannot be combined with --ar)."
        ),
    )
    p_long_ka.add_argument(
        "--ar",
        dest="arm",
        action="store_true",
        help=(
            "Explicitly pre-arm long-term keep-alive for the next newly acquired runtime "
            "(cannot be combined with an explicit runtime target)."
        ),
    )
    p_long_ka.add_argument(
        "--int",
        dest="interval",
        metavar="INTERVAL",
        type=float,
        default=DEFAULT_LONG_KEEPALIVE_INTERVAL,
        help=(
            "Seconds between periodic keep-alive training cycles "
            f"(default: {int(DEFAULT_LONG_KEEPALIVE_INTERVAL)} = 30 min)."
        ),
    )
    p_long_ka.add_argument(
        "--data",
        dest="data_dir",
        metavar="DATA_DIR",
        default=None,
        help=f"Path to keep-alive dataset directory (default: {DEFAULT_KEEPALIVE_DATA_DIR}).",
    )
    p_long_ka.add_argument(
        "--conf",
        dest="config",
        metavar="CONFIG",
        default=None,
        help=f"Path to keep-alive training config JSON (default: {DEFAULT_KEEPALIVE_CONFIG}).",
    )
    p_long_ka.add_argument(
        "--imm",
        dest="immediate",
        action="store_true",
        help="Start Cycle #1 immediately instead of waiting --int first.",
    )
    p_long_ka.add_argument(
        "--state",
        dest="state_dir",
        metavar="STATE_DIR",
        default=None,
        help=f"Directory for singleton daemon state and logs (default: {DEFAULT_STATE_DIR}).",
    )
    p_long_ka.add_argument(
        "-j",
        dest="json",
        action="store_true",
        help="Print pure JSON long-keepalive status object.",
    )
    p_long_ka.set_defaults(handler=cmd_long_keepalive)

    # cancel-long-keepalive
    p_cancel_ka = subparsers.add_parser(
        "cancel-long-keepalive",
        allow_abbrev=False,
        help=(
            "Cancel long-term periodic training keep-alive and immediately abort any active "
            "keep-alive training (daemon stays running for normal keep-alive)."
        ),
    )
    p_cancel_ka.add_argument(
        "--wait-t",
        dest="wait_timeout",
        metavar="WAIT_TIMEOUT",
        type=float,
        default=15.0,
        help="Seconds to wait for remote training cleanup after interrupting kernel (default: 15).",
    )
    p_cancel_ka.add_argument(
        "--state",
        dest="state_dir",
        metavar="STATE_DIR",
        default=None,
        help=f"Directory for singleton daemon state and logs (default: {DEFAULT_STATE_DIR}).",
    )
    p_cancel_ka.add_argument(
        "-j",
        dest="json",
        action="store_true",
        help="Print pure JSON cancellation summary.",
    )
    p_cancel_ka.set_defaults(handler=cmd_cancel_long_keepalive)

    # exit
    p_exit = subparsers.add_parser(
        "exit",
        allow_abbrev=False,
        parents=[sub_auth_parent],
        description=(
            "Shut down the singleton daemon, abort active jobs/keep-alive training, clean temp files, "
            "and release all daemon-managed remote Colab runtimes by default. "
            "Auth/API flags (--acc-tok, --tok, --quota, --api) are used only as a fallback if daemon IPC "
            "is unreachable while releasing runtimes."
        ),
        help=(
            "Shut down the singleton daemon, abort active jobs/keep-alive training, clean temp files, "
            "and release all daemon-managed remote Colab runtimes by default."
        ),
    )
    p_exit.add_argument(
        "--keep",
        dest="keep_runtimes",
        action="store_true",
        help="Keep daemon-managed remote Colab runtimes alive instead of releasing them on exit (cannot be combined with --wait-t).",
    )
    p_exit.add_argument(
        "--wait-t",
        dest="wait_timeout",
        metavar="WAIT_TIMEOUT",
        action=_TrackStoreAction,
        type=float,
        default=120.0,
        help="Timeout in seconds when waiting on remote runtime delete LROs (must be finite > 0; cannot be combined with --keep; default: 120).",
    )
    p_exit.add_argument(
        "--stop-t",
        dest="stop_timeout",
        metavar="STOP_TIMEOUT",
        type=float,
        default=DEFAULT_STOP_TIMEOUT,
        help=f"Seconds to wait for graceful daemon/job stop before force killing (default: {DEFAULT_STOP_TIMEOUT:g}).",
    )
    p_exit.add_argument(
        "--state",
        dest="state_dir",
        metavar="STATE_DIR",
        default=None,
        help=f"Directory for singleton daemon state and logs (default: {DEFAULT_STATE_DIR}).",
    )
    p_exit.add_argument(
        "-j",
        dest="json",
        action="store_true",
        help="Print pure JSON exit/cleanup summary.",
    )
    p_exit.set_defaults(handler=cmd_exit)

    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the Colab runtime manager."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--_sd" in raw_argv:
        ns = _build_singleton_daemon_parser().parse_args(raw_argv)
        ns.command = "_singleton_daemon"
        ns.handler = _run_singleton_daemon
    else:
        ns = build_parser().parse_args(raw_argv)
    if not hasattr(ns, "_explicit_flags"):
        ns._explicit_flags = set()
    return ns


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for managing Google Colab compute runtimes."""
    args = parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
