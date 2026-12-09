#!/usr/bin/env python3
"""Standalone CLI tool for managing Google Colab compute runtimes.

Supports acquiring persistent GPU/TPU/CPU runtimes with automatic retry on
capacity/timeout errors, listing and inspecting active runtimes, querying
available runtime specifications, and explicitly releasing runtimes when done.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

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
    """Write JSON payload to disk, creating parent directories if needed."""
    resolved = Path(path).expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return resolved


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


def _build_client_from_args(args: argparse.Namespace) -> ColabRestClient:
    """Construct an authenticated ColabRestClient from parsed CLI arguments."""
    token_file = Path(args.token_file).expanduser() if args.token_file else None
    return _create_rest_client(
        access_token=args.access_token,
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


def cmd_acquire(args: argparse.Namespace) -> int:
    """Acquire a persistent Colab runtime using spec selection and wait/retry provisioning."""
    accelerator = str(args.accelerator or "").strip()
    if not accelerator:
        print("ERROR: --accelerator must be a non-empty accelerator name.", file=sys.stderr)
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

    runtime_id = args.runtime_id.strip() if args.runtime_id and args.runtime_id.strip() else None

    try:
        rest_client = _build_client_from_args(args)
        if args.json:
            with contextlib.redirect_stdout(sys.stderr):
                spec_key = rest_client.select_runtime_spec(
                    accelerator=accelerator,
                    high_mem=args.high_mem,
                )
                runtime = provision_runtime_with_wait(
                    rest_client,
                    spec_key,
                    runtime_id=runtime_id,
                    wait_timeout=args.wait_timeout,
                    wait_interval=args.wait_interval,
                    wait_retries=args.wait_retries,
                )
        else:
            spec_key = rest_client.select_runtime_spec(
                accelerator=accelerator,
                high_mem=args.high_mem,
            )
            runtime = provision_runtime_with_wait(
                rest_client,
                spec_key,
                runtime_id=runtime_id,
                wait_timeout=args.wait_timeout,
                wait_interval=args.wait_interval,
                wait_retries=args.wait_retries,
            )

        record = normalize_runtime_record(runtime, fallback_spec=spec_key)

        saved_path: Optional[Path] = None
        if args.out_file:
            saved_path = write_json_file(Path(args.out_file), record)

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
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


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
        description="Manage persistent Google Colab compute runtimes (acquire, list, get, release, specs).",
        parents=[root_auth_parent],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # acquire (alias: create)
    p_acquire = subparsers.add_parser(
        "acquire",
        aliases=["create"],
        parents=[sub_auth_parent],
        help="Acquire a persistent Colab runtime and keep it alive until explicitly released.",
    )
    p_acquire.add_argument(
        "--accelerator",
        required=True,
        help=(
            "Exact Colab accelerator name matching 'specs': "
            "T4, L4, G4, A100, H100 (GPU), V5E1, V6E1 (TPU), NONE (CPU), or AUTO."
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
            f"(0 disables retries; default: {DEFAULT_ACCELERATOR_WAIT_RETRIES})."
        ),
    )
    p_acquire.add_argument(
        "--out-file",
        default=None,
        help="Write normalized runtime JSON metadata to this file (creating parent directories if needed).",
    )
    p_acquire.add_argument(
        "--json",
        action="store_true",
        help="Print pure JSON of the normalized runtime dict to stdout (progress logs go to stderr).",
    )
    p_acquire.set_defaults(handler=cmd_acquire)

    # list (alias: ls)
    p_list = subparsers.add_parser(
        "list",
        aliases=["ls"],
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

    # get (alias: inspect)
    p_get = subparsers.add_parser(
        "get",
        aliases=["inspect"],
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

    # release (alias: delete)
    p_release = subparsers.add_parser(
        "release",
        aliases=["delete"],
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

    # specs (alias: list-specs)
    p_specs = subparsers.add_parser(
        "specs",
        aliases=["list-specs"],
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
