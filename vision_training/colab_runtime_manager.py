#!/usr/bin/env python3
"""Standalone CLI tool for managing Google Colab compute runtimes.

Supports acquiring persistent GPU/TPU/CPU runtimes with automatic retry on
capacity/timeout errors, listing and inspecting active runtimes, querying
available runtime specifications, and explicitly releasing runtimes when done.
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, TextIO, Tuple
import uuid

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision_training.start_training import (  # noqa: E402
    COLAB_API_BASE,
    DEFAULT_ACCELERATOR_WAIT_INTERVAL,
    DEFAULT_ACCELERATOR_WAIT_RETRIES,
    ColabApiError,
    ColabRestClient,
    _create_rest_client,
    is_retryable_provisioning_error,
    print_runtime_specs,
    provision_runtime_with_wait,
)

DEFAULT_STATE_DIR = _REPO_ROOT / "vision_training" / "outputs" / "runtime_manager"
DEFAULT_STOP_TIMEOUT = 5.0
_ENV_DAEMON_ACCESS_TOKEN = "_COLAB_RM_ACCESS_TOKEN"


class _AcquireStoppedError(BaseException):
    """Raised when a background acquisition daemon receives a stop signal."""


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resolve_state_dir(raw: Optional[str]) -> Path:
    """Resolve the daemon state/log directory path."""
    if raw and str(raw).strip():
        return Path(raw).expanduser().resolve()
    return DEFAULT_STATE_DIR


def _jobs_dir(state_dir: Path) -> Path:
    return state_dir / "jobs"


def _logs_dir(state_dir: Path) -> Path:
    return state_dir / "logs"


def _job_file_path(state_dir: Path, job_id: str) -> Path:
    return _jobs_dir(state_dir) / f"{job_id}.json"


def _generate_job_id(accelerator: str) -> str:
    """Generate a unique filesystem-safe job ID for an acquire daemon."""
    sanitized = re.sub(r"[^a-z0-9]+", "", str(accelerator or "unknown").lower()) or "unknown"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"acquire_{sanitized}_{stamp}_{suffix}"


def _write_json_atomic(path: Path, payload: Any) -> Path:
    """Atomically write JSON payload to disk, creating parent directories if needed."""
    resolved = Path(path).expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resolved.parent / f".{resolved.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    content = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, resolved)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return resolved


def _read_job_record(job_file: Path) -> Optional[Dict[str, Any]]:
    """Safely read and parse a daemon job JSON file, returning None if unavailable or invalid."""
    try:
        raw = job_file.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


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
    """Format daemon status with attempt progress (e.g. 'running (2/51)') when available."""
    base = str(record.get("effective_status") or record.get("status") or "-").strip() or "-"
    current_attempt, total_attempts = _resolve_attempt_counts(record)
    if total_attempts is not None and current_attempt is not None:
        return f"{base} ({current_attempt}/{total_attempts})"
    return base


def _refresh_job_record(job_file: Path) -> Optional[Dict[str, Any]]:
    """Load a job record and enrich it with live process state (`alive`, `effective_status`, `status_display`)."""
    record = _read_job_record(job_file)
    if record is None:
        return None

    status = str(record.get("status") or "").strip() or "unknown"
    pid = record.get("pid")
    if status in ("starting", "running"):
        alive = _is_pid_alive(pid)
        if not alive:
            # Re-read once to catch a final status update written right before process exit.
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
) -> List[Dict[str, Any]]:
    """List and refresh acquire daemon job records stored under state_dir."""
    jobs_dir = _jobs_dir(state_dir)
    if not jobs_dir.is_dir():
        return []

    accel_filter = str(accelerator).strip().upper() if accelerator and str(accelerator).strip() else None
    records: List[Dict[str, Any]] = []
    for job_file in jobs_dir.glob("*.json"):
        refreshed = _refresh_job_record(job_file)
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
    """Resolve a single runtime target for 'get', rejecting multi-entry JSON lists."""
    names = _resolve_target_entry(raw_target)
    if len(names) != 1:
        raise ValueError(
            f"Target '{raw_target}' contains {len(names)} runtimes ({', '.join(names)}); "
            "specify a single runtime name for 'get'."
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
        f"  name:                {name}",
        f"  runtime_id:          {record.get('runtime_id') or '?'}",
        f"  variant:             {record.get('variant') or '?'}",
        f"  accelerator:         {record.get('accelerator') or '?'}",
        f"  shape:               {record.get('shape') or '?'}",
        f"  state:               {record.get('state') or '?'}",
        f"  create_time:         {record.get('create_time') or '-'}",
        f"  expire_time:         {record.get('expire_time') or '-'}",
        f"  has_connection_info: {record.get('has_connection_info')}",
    ]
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
    return "\n".join(lines)


def format_runtime_table(records: List[Dict[str, Any]]) -> str:
    """Format a list of normalized runtime records as an aligned table with usage hints."""
    if not records:
        return (
            "No active Colab runtimes found.\n"
            "Hint: allocate one with:\n"
            "  .venv/bin/python vision_training/colab_runtime_manager.py acquire --accelerator <TYPE>"
        )

    headers = ("NAME", "VARIANT", "ACCELERATOR", "SHAPE", "STATE", "EXPIRE_TIME", "CONN")
    rows: List[Tuple[str, ...]] = []
    for rec in records:
        rows.append(
            (
                rec.get("name") or "-",
                rec.get("variant") or "-",
                rec.get("accelerator") or "-",
                rec.get("shape") or "-",
                rec.get("state") or "-",
                rec.get("expire_time") or "-",
                "yes" if rec.get("has_connection_info") else "no",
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
    return "\n".join(lines)


def _build_client_from_args(
    args: argparse.Namespace,
    *,
    access_token_override: Optional[str] = None,
) -> ColabRestClient:
    """Construct an authenticated ColabRestClient from parsed CLI arguments."""
    token_file = Path(args.token_file).expanduser() if args.token_file else None
    access_token = access_token_override if access_token_override is not None else args.access_token
    return _create_rest_client(
        access_token=access_token,
        token_file=token_file,
        quota_project=args.quota_project,
        api_base_url=args.api_base_url,
    )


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


def _run_acquire_core(
    args: argparse.Namespace,
    *,
    stop_event: Optional[threading.Event] = None,
    redirect_stdout_to_stderr: bool = False,
    on_attempt: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Dict[str, Any], Optional[Path]]:
    """Run spec selection, wait/retry provisioning, normalization, and optional --out-file write."""
    if stop_event is not None and stop_event.is_set():
        raise _AcquireStoppedError("Acquisition stopped before provisioning started.")

    env_token = os.environ.pop(_ENV_DAEMON_ACCESS_TOKEN, None)
    effective_token = args.access_token if (args.access_token and args.access_token.strip()) else env_token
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
    return record, saved_path


def _run_acquire_foreground(args: argparse.Namespace) -> int:
    """Synchronously acquire a persistent Colab runtime in the foreground."""
    log_fh: Optional[TextIO] = None
    try:
        if args.log_file:
            log_path = Path(args.log_file).expanduser().resolve()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = log_path.open("a", encoding="utf-8")

        if log_fh is not None:
            tee_err = _TeeStream(sys.stderr, log_fh)
            tee_out: TextIO = sys.stdout if args.json else _TeeStream(sys.stdout, log_fh)
            with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
                record, saved_path = _run_acquire_core(args, redirect_stdout_to_stderr=bool(args.json))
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
        else:
            record, saved_path = _run_acquire_core(args, redirect_stdout_to_stderr=bool(args.json))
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


def _run_acquire_daemon_worker(args: argparse.Namespace) -> int:
    """Entry point executed inside the detached background acquire daemon process."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(line_buffering=True)
            except Exception:
                pass

    state_dir = _resolve_state_dir(args.state_dir)
    job_id = str(args.job_id or "").strip()
    if not job_id:
        print("ERROR: --job-id is required in daemon worker mode.", file=sys.stderr)
        return 1

    job_file = _job_file_path(state_dir, job_id)
    stop_event = threading.Event()

    def _handle_stop_signal(signum: int, _frame: Any) -> None:
        stop_event.set()
        raise _AcquireStoppedError(f"Received signal {signum}")

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_stop_signal)
            except (OSError, ValueError):
                pass

    pgid: Optional[int] = None
    if hasattr(os, "getpgid"):
        try:
            pgid = os.getpgid(0)
        except OSError:
            pgid = None

    existing = _read_job_record(job_file) or {}
    now = _utc_now_iso()
    existing_attempt = existing.get("current_attempt")
    initial_attempt = (
        existing_attempt
        if (not isinstance(existing_attempt, bool) and isinstance(existing_attempt, int) and existing_attempt >= 0)
        else 0
    )
    running_record = {
        **existing,
        "job_id": job_id,
        "pid": os.getpid(),
        "pgid": pgid,
        "status": "running",
        "current_attempt": initial_attempt,
        "total_attempts": int(args.wait_retries) + 1,
        "accelerator": str(args.accelerator or existing.get("accelerator") or "").strip(),
        "high_mem": bool(args.high_mem),
        "runtime_id": args.runtime_id.strip() if args.runtime_id and args.runtime_id.strip() else None,
        "wait_timeout": float(args.wait_timeout),
        "wait_interval": float(args.wait_interval),
        "wait_retries": int(args.wait_retries),
        "log_file": str(Path(args.log_file).expanduser().resolve()) if args.log_file else existing.get("log_file"),
        "out_file": str(Path(args.out_file).expanduser().resolve()) if args.out_file else existing.get("out_file"),
        "created_at": existing.get("created_at") or now,
        "updated_at": now,
        "finished_at": None,
        "runtime": None,
        "error": None,
    }
    _write_json_atomic(job_file, running_record)

    def _on_attempt(attempt: int, total_attempts: int) -> None:
        if stop_event.is_set():
            raise _AcquireStoppedError("Acquisition stopped before attempt.")
        running_record["current_attempt"] = int(attempt)
        running_record["total_attempts"] = int(total_attempts)
        running_record["updated_at"] = _utc_now_iso()
        _write_json_atomic(job_file, running_record)

    print(
        f"[START {now}] Acquire daemon started: job_id={job_id} pid={os.getpid()} "
        f"accelerator={running_record['accelerator']} wait_interval={args.wait_interval:g}s "
        f"wait_retries={args.wait_retries} total_attempts={running_record['total_attempts']}",
        flush=True,
    )

    try:
        record, saved_path = _run_acquire_core(
            args,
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
        return 0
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
        return 0
    except (ColabApiError, ValueError, OSError, Exception) as exc:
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
        return 1


def _format_daemon_launch_summary(record: Dict[str, Any]) -> str:
    """Format human-readable output after spawning a background acquire daemon."""
    job_id = record.get("job_id") or "?"
    log_file = record.get("log_file") or "?"
    state_file = record.get("state_file") or "?"
    lines = [
        "Started background Colab runtime acquisition daemon:",
        f"  job_id:        {job_id}",
        f"  pid:           {record.get('pid') or '?'}",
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
            "  Stop acquisition:",
            f"    .venv/bin/python vision_training/colab_runtime_manager.py stop {job_id}",
        ]
    )
    return "\n".join(lines)


def _spawn_acquire_daemon(args: argparse.Namespace) -> int:
    """Spawn a detached background acquire daemon with log redirection and race-free startup check."""
    accelerator = str(args.accelerator or "").strip()
    state_dir = _resolve_state_dir(args.state_dir)
    job_id = _generate_job_id(accelerator)
    job_file = _job_file_path(state_dir, job_id)
    log_file = (
        Path(args.log_file).expanduser().resolve()
        if args.log_file and str(args.log_file).strip()
        else (_logs_dir(state_dir) / f"{job_id}.log").resolve()
    )
    out_file = (
        Path(args.out_file).expanduser().resolve()
        if args.out_file and str(args.out_file).strip()
        else None
    )
    token_file = (
        Path(args.token_file).expanduser().resolve()
        if args.token_file and str(args.token_file).strip()
        else None
    )
    runtime_id = args.runtime_id.strip() if args.runtime_id and args.runtime_id.strip() else None

    _jobs_dir(state_dir).mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    now = _utc_now_iso()
    initial_record: Dict[str, Any] = {
        "job_id": job_id,
        "pid": None,
        "pgid": None,
        "status": "starting",
        "current_attempt": 0,
        "total_attempts": int(args.wait_retries) + 1,
        "accelerator": accelerator,
        "high_mem": bool(args.high_mem),
        "runtime_id": runtime_id,
        "wait_timeout": float(args.wait_timeout),
        "wait_interval": float(args.wait_interval),
        "wait_retries": int(args.wait_retries),
        "log_file": str(log_file),
        "out_file": str(out_file) if out_file is not None else None,
        "created_at": now,
        "updated_at": now,
        "finished_at": None,
        "runtime": None,
        "error": None,
    }
    _write_json_atomic(job_file, initial_record)

    cmd: List[str] = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "acquire",
        "--_daemon-worker",
        "--job-id",
        job_id,
        "--accelerator",
        accelerator,
        "--wait-timeout",
        str(args.wait_timeout),
        "--wait-interval",
        str(args.wait_interval),
        "--wait-retries",
        str(args.wait_retries),
        "--state-dir",
        str(state_dir),
        "--log-file",
        str(log_file),
        "--api-base-url",
        str(args.api_base_url),
    ]
    if args.high_mem:
        cmd.append("--high-mem")
    if runtime_id is not None:
        cmd.extend(["--runtime-id", runtime_id])
    if out_file is not None:
        cmd.extend(["--out-file", str(out_file)])
    if token_file is not None:
        cmd.extend(["--token-file", str(token_file)])
    if args.quota_project and str(args.quota_project).strip():
        cmd.extend(["--quota-project", str(args.quota_project).strip()])

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if args.access_token and args.access_token.strip():
        env[_ENV_DAEMON_ACCESS_TOKEN] = args.access_token
    else:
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

    proc: Optional[subprocess.Popen] = None
    try:
        with log_file.open("a", encoding="utf-8") as log_fh:
            popen_kwargs["stdout"] = log_fh
            proc = subprocess.Popen(cmd, **popen_kwargs)
    except OSError as exc:
        err_now = _utc_now_iso()
        _write_json_atomic(
            job_file,
            {
                **initial_record,
                "status": "failed",
                "updated_at": err_now,
                "finished_at": err_now,
                "error": f"Failed to spawn acquire daemon: {exc}",
            },
        )
        print(f"ERROR: Failed to spawn acquire daemon: {exc}", file=sys.stderr)
        return 1

    deadline = time.monotonic() + 5.0
    registered = False
    while time.monotonic() < deadline:
        rec = _read_job_record(job_file)
        if isinstance(rec, dict) and rec.get("pid") == proc.pid:
            registered = True
            break
        if proc.poll() is not None:
            rec = _read_job_record(job_file)
            if isinstance(rec, dict) and rec.get("pid") == proc.pid:
                registered = True
            break
        time.sleep(0.025)

    if not registered:
        exit_rc = proc.poll()
        if exit_rc is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            msg = f"Timed out waiting for acquire daemon startup (see log: {log_file})."
        else:
            msg = f"Acquire daemon exited prematurely with exit code {exit_rc} (see log: {log_file})."
        latest = _read_job_record(job_file) or initial_record
        if latest.get("status") in (None, "starting"):
            err_now = _utc_now_iso()
            _write_json_atomic(
                job_file,
                {
                    **latest,
                    "status": "failed",
                    "updated_at": err_now,
                    "finished_at": err_now,
                    "error": msg,
                },
            )
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1

    snapshot = _refresh_job_record(job_file)
    if snapshot is None:
        snapshot = {**initial_record, "pid": proc.pid, "state_file": str(job_file)}

    if args.json:
        print(json.dumps(snapshot, indent=2, ensure_ascii=False))
    else:
        print(_format_daemon_launch_summary(snapshot))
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
    """Stop one or more running background acquire daemon processes."""
    deduped_ids: List[str] = []
    seen_ids: set[str] = set()
    for raw_id in job_ids:
        cleaned = str(raw_id or "").strip()
        if cleaned and cleaned not in seen_ids:
            seen_ids.add(cleaned)
            deduped_ids.append(cleaned)

    target_records: List[Dict[str, Any]] = []
    if deduped_ids:
        for job_id in deduped_ids:
            job_file = _job_file_path(state_dir, job_id)
            rec = _refresh_job_record(job_file)
            if rec is None:
                print(f"ERROR: Acquire job not found: {job_id} (in {state_dir})", file=sys.stderr)
                return 1
            target_records.append(rec)
    else:
        running = _list_job_records(state_dir, accelerator=accelerator, running_only=True)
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
                "Specify --job-id <id> or pass --all.",
                file=sys.stderr,
            )
            return 1
        target_records = running

    stopped: List[Dict[str, Any]] = []
    already_stopped: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []

    for rec in target_records:
        job_id = str(rec.get("job_id") or "")
        pid = rec.get("pid")
        log_file = rec.get("log_file")
        accel = rec.get("accelerator")
        eff_status = str(rec.get("effective_status") or rec.get("status") or "")
        job_file = Path(str(rec.get("state_file") or _job_file_path(state_dir, job_id)))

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
                    "error": err_msg or "Failed to stop daemon process",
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
    """Acquire a persistent Colab runtime (background daemon by default) or stop running acquisitions."""
    if getattr(args, "_daemon_worker", False):
        return _run_acquire_daemon_worker(args)

    if args.stop:
        if (
            args.foreground
            or args.high_mem
            or args.runtime_id
            or args.out_file
            or args.log_file
        ):
            print(
                "ERROR: --stop cannot be combined with --foreground, --high-mem, --runtime-id, "
                "--out-file, or --log-file.",
                file=sys.stderr,
            )
            return 1
        if args.all and args.job_id:
            print(
                "ERROR: Cannot combine --job-id with --all when stopping acquire jobs.",
                file=sys.stderr,
            )
            return 1
        if args.job_id and args.accelerator:
            print(
                "ERROR: Cannot combine --job-id with --accelerator filter when stopping acquire jobs.",
                file=sys.stderr,
            )
            return 1
        err = _validate_positive_finite(args.stop_timeout, "--stop-timeout")
        if err:
            print(f"ERROR: {err}", file=sys.stderr)
            return 1

        job_ids = [args.job_id] if args.job_id else []
        return stop_acquire_jobs(
            state_dir=_resolve_state_dir(args.state_dir),
            job_ids=job_ids,
            accelerator=args.accelerator,
            stop_all=bool(args.all),
            stop_timeout=float(args.stop_timeout),
            json_output=bool(args.json),
        )

    if args.all or args.job_id:
        print(
            "ERROR: --job-id and --all can only be used together with --stop.",
            file=sys.stderr,
        )
        return 1

    accelerator = str(args.accelerator or "").strip()
    if not accelerator:
        print(
            "ERROR: --accelerator is required unless --stop is specified.",
            file=sys.stderr,
        )
        return 1

    err = _validate_positive_finite(args.wait_timeout, "--wait-timeout")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    err = _validate_non_negative_finite(args.wait_interval, "--wait-interval")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if args.wait_retries < 0:
        print(f"ERROR: --wait-retries must be >= 0, got: {args.wait_retries}", file=sys.stderr)
        return 1

    if args.foreground:
        return _run_acquire_foreground(args)

    return _spawn_acquire_daemon(args)


def cmd_stop_acquire(args: argparse.Namespace) -> int:
    """Stop one or more running background Colab runtime acquisition daemon jobs."""
    err = _validate_positive_finite(args.stop_timeout, "--stop-timeout")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    job_ids: List[str] = list(args.job_ids or [])
    if args.job_id and str(args.job_id).strip():
        job_ids.append(str(args.job_id).strip())

    if args.all and job_ids:
        print(
            "ERROR: Cannot combine explicit job ID(s) with --all.",
            file=sys.stderr,
        )
        return 1
    if job_ids and args.accelerator:
        print(
            "ERROR: Cannot combine explicit job ID(s) with --accelerator filter.",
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


def _format_job_detail(record: Dict[str, Any]) -> str:
    """Format a single acquire daemon job record for human-readable display."""
    runtime = record.get("runtime") if isinstance(record.get("runtime"), dict) else {}
    runtime_name = str(runtime.get("name") or "-")
    lines = [
        "Acquire Daemon Job:",
        f"  job_id:      {record.get('job_id') or '?'}",
        f"  pid:         {record.get('pid') or '-'}",
        f"  status:      {_format_job_status_display(record)}",
        f"  alive:       {bool(record.get('alive'))}",
        f"  accelerator: {record.get('accelerator') or '?'}",
        f"  runtime:     {runtime_name}",
        f"  created_at:  {record.get('created_at') or '-'}",
        f"  finished_at: {record.get('finished_at') or '-'}",
        f"  log_file:    {record.get('log_file') or '-'}",
        f"  state_file:  {record.get('state_file') or '-'}",
    ]
    if record.get("out_file"):
        lines.append(f"  out_file:    {record['out_file']}")
    if record.get("error"):
        lines.append(f"  error:       {record['error']}")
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
    """Inspect status of background Colab runtime acquisition daemon jobs."""
    state_dir = _resolve_state_dir(args.state_dir)
    if args.job_id and str(args.job_id).strip():
        job_id = str(args.job_id).strip()
        rec = _refresh_job_record(_job_file_path(state_dir, job_id))
        if rec is None:
            print(f"ERROR: Acquire job not found: {job_id} (in {state_dir})", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(rec, indent=2, ensure_ascii=False))
        else:
            print(_format_job_detail(rec))
        return 0

    records = _list_job_records(
        state_dir,
        accelerator=args.accelerator,
        running_only=bool(args.running_only),
    )
    if args.json:
        print(json.dumps(records, indent=2, ensure_ascii=False))
    else:
        print(_format_jobs_table(records))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    """List currently active Colab runtimes with optional accelerator/variant filtering."""
    try:
        rest_client = _build_client_from_args(args)
        raw_runtimes = rest_client.list_runtimes()
        records = [normalize_runtime_record(rt) for rt in raw_runtimes]
        records = filter_runtime_records(
            records,
            accelerator=args.accelerator,
            variant=args.variant,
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
            print(format_runtime_table(records))
            if saved_path is not None:
                print(f"Saved {len(records)} runtime record(s) -> {saved_path}")
        return 0
    except (ColabApiError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def cmd_get(args: argparse.Namespace) -> int:
    """Fetch and print normalized metadata for a single Colab runtime."""
    try:
        target_name = resolve_single_runtime_target(args.runtime)
        rest_client = _build_client_from_args(args)
        raw_runtime = rest_client.get_runtime(target_name)
        if isinstance(raw_runtime, dict) and not raw_runtime.get("name"):
            raw_runtime = {**raw_runtime, "name": target_name}
        record = normalize_runtime_record(raw_runtime)

        if args.json:
            print(json.dumps(record, indent=2, ensure_ascii=False))
        else:
            print(format_runtime_detail(record, heading="Colab Runtime:", include_hints=True))
        return 0
    except (ColabApiError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def cmd_release(args: argparse.Namespace) -> int:
    """Release (delete) one or more Colab runtimes by name, ID, JSON file, or --all."""
    err = _validate_positive_finite(args.wait_timeout, "--wait-timeout")
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1

    has_targets = bool(args.runtimes)
    if args.all and has_targets:
        print(
            "ERROR: Cannot combine positional runtime targets with --all. "
            "Pass either explicit runtime target(s) or --all.",
            file=sys.stderr,
        )
        return 1
    if not args.all and not has_targets:
        print(
            "ERROR: Specify one or more runtime targets (name, bare ID, or JSON file) or pass --all.",
            file=sys.stderr,
        )
        return 1
    if not args.all and (args.accelerator is not None or args.variant is not None):
        print(
            "ERROR: --accelerator and --variant filters can only be used together with --all.",
            file=sys.stderr,
        )
        return 1

    try:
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


def _make_shared_auth_parser(*, suppress_defaults: bool = False) -> argparse.ArgumentParser:
    """Create a parent parser providing shared Colab auth and API base URL flags."""
    parent = argparse.ArgumentParser(add_help=False)
    default_none: Any = argparse.SUPPRESS if suppress_defaults else None
    default_base: Any = argparse.SUPPRESS if suppress_defaults else COLAB_API_BASE
    parent.add_argument(
        "--access-token",
        default=default_none,
        help="Explicit OAuth2 access token with the colaboratory scope.",
    )
    parent.add_argument(
        "--token-file",
        default=default_none,
        help="Path to OAuth2 token or ADC credentials JSON file.",
    )
    parent.add_argument(
        "--quota-project",
        default=default_none,
        help="Optional GCP project ID sent via X-Goog-User-Project header.",
    )
    parent.add_argument(
        "--api-base-url",
        default=default_base,
        help=f"Colab REST API base URL (default: {COLAB_API_BASE}).",
    )
    return parent


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Google Colab compute runtime management."""
    root_auth_parent = _make_shared_auth_parser(suppress_defaults=False)
    sub_auth_parent = _make_shared_auth_parser(suppress_defaults=True)

    parser = argparse.ArgumentParser(
        description=(
            "Manage persistent Google Colab compute runtimes "
            "(acquire, stop, status, list, get, release, specs)."
        ),
        parents=[root_auth_parent],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # acquire
    p_acquire = subparsers.add_parser(
        "acquire",
        parents=[sub_auth_parent],
        help=(
            "Acquire a persistent Colab runtime (spawns a background daemon with file logging by default) "
            "or stop running acquisitions with --stop."
        ),
    )
    p_acquire.add_argument(
        "--accelerator",
        required=False,
        default=None,
        help=(
            "Exact Colab accelerator name matching 'specs': "
            "T4, L4, G4, A100, H100 (GPU), V5E1, V6E1 (TPU), NONE (CPU), or AUTO. "
            "Required unless --stop is passed (or optional filter with --stop)."
        ),
    )
    p_acquire.add_argument(
        "--high-mem",
        action="store_true",
        help="Prefer SHAPE_HIGHMEM when selecting a Colab runtime specification.",
    )
    p_acquire.add_argument(
        "--runtime-id",
        default=None,
        help="Optional RFC-1034 runtimeId when creating a new Colab runtime.",
    )
    p_acquire.add_argument(
        "--wait-timeout",
        type=float,
        default=300.0,
        help="Per-attempt provisioning operation timeout in seconds (must be finite > 0; default: 300).",
    )
    p_acquire.add_argument(
        "--wait-interval",
        type=float,
        default=DEFAULT_ACCELERATOR_WAIT_INTERVAL,
        help=(
            "Seconds to wait before retrying accelerator allocation when Colab reports no "
            f"available instance or timeout (default: {int(DEFAULT_ACCELERATOR_WAIT_INTERVAL)})."
        ),
    )
    p_acquire.add_argument(
        "--wait-retries",
        type=int,
        default=DEFAULT_ACCELERATOR_WAIT_RETRIES,
        help=(
            "Maximum retries waiting for Colab accelerator allocation "
            f"(0 disables retries; default: {DEFAULT_ACCELERATOR_WAIT_RETRIES}, "
            f"i.e. {DEFAULT_ACCELERATOR_WAIT_RETRIES + 1} total attempts)."
        ),
    )
    p_acquire.add_argument(
        "--out-file",
        default=None,
        help="Write normalized runtime JSON metadata to this file (creating parent directories if needed).",
    )
    p_acquire.add_argument(
        "--foreground",
        action="store_true",
        help="Run acquisition synchronously in the foreground instead of spawning a background daemon.",
    )
    p_acquire.add_argument(
        "--log-file",
        default=None,
        help=(
            "Path to acquisition log file "
            "(default in background mode: <state-dir>/logs/<job_id>.log)."
        ),
    )
    p_acquire.add_argument(
        "--state-dir",
        default=None,
        help=f"Directory for daemon job state and default logs (default: {DEFAULT_STATE_DIR}).",
    )
    p_acquire.add_argument(
        "--stop",
        action="store_true",
        help="Stop running background acquisition daemon(s) instead of starting a new acquisition.",
    )
    p_acquire.add_argument(
        "--job-id",
        default=None,
        help="Target background acquisition job ID (used with --stop).",
    )
    p_acquire.add_argument(
        "--all",
        action="store_true",
        help="Stop all running background acquisition daemons (valid only with --stop).",
    )
    p_acquire.add_argument(
        "--stop-timeout",
        type=float,
        default=DEFAULT_STOP_TIMEOUT,
        help=(
            "Seconds to wait for graceful stop (SIGTERM) before force killing "
            f"(used with --stop; default: {DEFAULT_STOP_TIMEOUT:g})."
        ),
    )
    p_acquire.add_argument(
        "--json",
        action="store_true",
        help=(
            "Print pure JSON to stdout (daemon job metadata in background mode, normalized runtime dict "
            "with --foreground, or stop summary with --stop)."
        ),
    )
    p_acquire.add_argument(
        "--_daemon-worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    p_acquire.set_defaults(handler=cmd_acquire)

    # stop
    p_stop = subparsers.add_parser(
        "stop",
        parents=[sub_auth_parent],
        help="Stop one or more running background Colab runtime acquisition daemons.",
    )
    p_stop.add_argument(
        "job_ids",
        nargs="*",
        help="Optional acquire daemon job ID(s) to stop.",
    )
    p_stop.add_argument(
        "--job-id",
        default=None,
        help="Optional acquire daemon job ID to stop.",
    )
    p_stop.add_argument(
        "--accelerator",
        default=None,
        help="Filter running acquire daemons by accelerator when stopping without explicit job IDs.",
    )
    p_stop.add_argument(
        "--all",
        action="store_true",
        help="Stop all running background acquisition daemons.",
    )
    p_stop.add_argument(
        "--stop-timeout",
        type=float,
        default=DEFAULT_STOP_TIMEOUT,
        help=f"Seconds to wait after SIGTERM before SIGKILL (default: {DEFAULT_STOP_TIMEOUT:g}).",
    )
    p_stop.add_argument(
        "--state-dir",
        default=None,
        help=f"Directory for daemon job state and default logs (default: {DEFAULT_STATE_DIR}).",
    )
    p_stop.add_argument(
        "--json",
        action="store_true",
        help="Print pure JSON stop summary.",
    )
    p_stop.set_defaults(handler=cmd_stop_acquire)

    # status
    p_job_status = subparsers.add_parser(
        "status",
        parents=[sub_auth_parent],
        help="Inspect status and log paths of background Colab runtime acquisition jobs.",
    )
    p_job_status.add_argument(
        "job_id",
        nargs="?",
        default=None,
        help="Optional job ID to inspect in detail.",
    )
    p_job_status.add_argument(
        "--accelerator",
        default=None,
        help="Filter jobs by accelerator (case-insensitive).",
    )
    p_job_status.add_argument(
        "--running-only",
        action="store_true",
        help="Only show currently running background acquisition jobs.",
    )
    p_job_status.add_argument(
        "--state-dir",
        default=None,
        help=f"Directory for daemon job state and default logs (default: {DEFAULT_STATE_DIR}).",
    )
    p_job_status.add_argument(
        "--json",
        action="store_true",
        help="Print pure JSON job object or array.",
    )
    p_job_status.set_defaults(handler=cmd_acquire_status)

    # list
    p_list = subparsers.add_parser(
        "list",
        parents=[sub_auth_parent],
        help="List currently active Colab runtimes.",
    )
    p_list.add_argument(
        "--accelerator",
        default=None,
        help="Optional case-insensitive accelerator filter (e.g. T4, L4, A100, V5E1, V6E1, NONE).",
    )
    p_list.add_argument(
        "--variant",
        default=None,
        help="Optional case-insensitive variant filter (e.g. GPU, TPU, CPU, VARIANT_GPU).",
    )
    list_mode = p_list.add_mutually_exclusive_group()
    list_mode.add_argument(
        "--json",
        action="store_true",
        help="Print a pure JSON array of normalized runtime records ([] when empty).",
    )
    list_mode.add_argument(
        "--names-only",
        action="store_true",
        help="Print one canonical 'runtimes/<id>' resource name per line.",
    )
    p_list.add_argument(
        "--out-file",
        default=None,
        help="Write the JSON array of matching normalized runtime records to this file.",
    )
    p_list.set_defaults(handler=cmd_list)

    # get
    p_get = subparsers.add_parser(
        "get",
        parents=[sub_auth_parent],
        help="Inspect a single Colab runtime by resource name, bare ID, or JSON file.",
    )
    p_get.add_argument(
        "runtime",
        help="Runtime resource name ('runtimes/<id>'), bare '<id>', or path to a runtime JSON file.",
    )
    p_get.add_argument(
        "--json",
        action="store_true",
        help="Print pure JSON of the normalized runtime dict.",
    )
    p_get.set_defaults(handler=cmd_get)

    # release
    p_release = subparsers.add_parser(
        "release",
        parents=[sub_auth_parent],
        help="Release (delete) one or more Colab runtimes.",
    )
    p_release.add_argument(
        "runtimes",
        nargs="*",
        help="One or more runtime names ('runtimes/<id>'), bare IDs, or JSON files saved by acquire/list.",
    )
    p_release.add_argument(
        "--all",
        action="store_true",
        help="Release all currently listed runtimes (optionally filtered by --accelerator and/or --variant).",
    )
    p_release.add_argument(
        "--accelerator",
        default=None,
        help="Optional case-insensitive accelerator filter (valid only with --all).",
    )
    p_release.add_argument(
        "--variant",
        default=None,
        help="Optional case-insensitive variant filter (valid only with --all).",
    )
    p_release.add_argument(
        "--wait-timeout",
        type=float,
        default=120.0,
        help="Timeout in seconds when waiting on delete LROs (must be finite > 0; default: 120).",
    )
    p_release.add_argument(
        "--json",
        action="store_true",
        help="Print pure JSON summary: {\"released\": [...], \"failed\": [{\"name\": ..., \"error\": ...}]}.",
    )
    p_release.set_defaults(handler=cmd_release)

    # specs
    p_specs = subparsers.add_parser(
        "specs",
        parents=[sub_auth_parent],
        help="Query available Google Colab runtime specifications.",
    )
    p_specs.add_argument(
        "--json",
        action="store_true",
        help="Print pure JSON array of runtime specifications.",
    )
    p_specs.set_defaults(handler=cmd_specs)

    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the Colab runtime manager."""
    return build_parser().parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for managing Google Colab compute runtimes."""
    args = parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
