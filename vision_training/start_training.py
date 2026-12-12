#!/usr/bin/env python3
"""One-click packager and Colab REST API / local training launcher for Mahjong Soul CNNs."""

from __future__ import annotations

import argparse
import base64
import configparser
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlencode, urlparse
from urllib.request import Request, getproxies, proxy_bypass, urlopen
import uuid
import zipfile


def _load_shared_training_constants():
    """Load pure-Python stage/config validators from vision_training/cnn/constants.py without third-party deps."""
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from vision_training.cnn import constants as _consts

        return _consts
    except ModuleNotFoundError:
        consts_path = Path(__file__).resolve().parent / "cnn" / "constants.py"
        spec = importlib.util.spec_from_file_location("_vision_training_cnn_constants", consts_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load shared training constants from {consts_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


_CONSTANTS = _load_shared_training_constants()
VALID_TRAINING_STAGES = _CONSTANTS.VALID_TRAINING_STAGES
parse_training_stages = _CONSTANTS.parse_training_stages
format_training_stages = _CONSTANTS.format_training_stages
required_training_params_for_stage = _CONSTANTS.required_training_params_for_stage
_validate_training_config_dict = _CONSTANTS.validate_training_config
_COMMON_TRAINING_PARAMS = _CONSTANTS.COMMON_TRAINING_PARAMS
_TILE_TRAINING_PARAMS = _CONSTANTS.TILE_TRAINING_PARAMS
_DETECTOR_TRAINING_PARAMS = _CONSTANTS.DETECTOR_TRAINING_PARAMS
_LOCATOR_TRAINING_PARAMS = _CONSTANTS.LOCATOR_TRAINING_PARAMS
_ALL_TRAINING_PARAMS = _CONSTANTS.ALLOWED_CONFIG_KEYS
_POSITIVE_INT_TRAINING_PARAMS = _CONSTANTS.POSITIVE_INT_CONFIG_KEYS

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
DATASET_EXCLUDED_DIR_NAMES = frozenset({"__MACOSX", "__pycache__", ".git"})
DATASET_EXCLUDED_FILE_NAMES = frozenset({".gitkeep", ".DS_Store", "Thumbs.db", "desktop.ini"})

COLAB_API_BASE = "https://colaboratory.googleapis.com"
COLAB_OAUTH_SCOPE = "https://www.googleapis.com/auth/colaboratory"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
COLAB_CLIENT_AGENT = "mahjongsoul-vision-training/1.0"
DEFAULT_UPLOAD_CHUNK_BYTES = 4 * 1024 * 1024
TOKEN_REFRESH_MARGIN_SECONDS = 300
DEFAULT_RCLONE_REMOTE = "gdrive"
DEFAULT_DRIVE_DATA_DIR = "/content/drive/MyDrive/AI/data_set"
DEFAULT_DRIVE_PROJECT_DIR = "/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play"
DEFAULT_ACCELERATOR_WAIT_INTERVAL = 3.0
DEFAULT_ACCELERATOR_WAIT_RETRIES = 99  # 1 initial attempt + 99 retries = 100 total attempts
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

_AUTO_ACCELERATOR_PRIORITY = ("L4", "T4", "G4", "A100", "H100", "V5E1", "V6E1")
_KNOWN_TPU_ACCELERATORS = ("V5E1", "V6E1")

# Google RPC codes (3=INVALID_ARGUMENT, 5=NOT_FOUND, 6=ALREADY_EXISTS, 7=PERMISSION_DENIED,
# 12=UNIMPLEMENTED, 16=UNAUTHENTICATED) and HTTP auth/request errors should fail fast.
_NON_RETRYABLE_PROVISION_STATUS_CODES = frozenset({3, 5, 6, 7, 12, 16, 401, 403, 404, 405, 409})
# Google RPC codes (4=DEADLINE_EXCEEDED, 8=RESOURCE_EXHAUSTED, 14=UNAVAILABLE) and HTTP transient/capacity codes.
_RETRYABLE_PROVISION_STATUS_CODES = frozenset({4, 8, 14, 408, 429, 503, 504})
_RETRYABLE_PROVISION_MESSAGE_KEYWORDS = (
    "deadline exceeded",
    "timed out",
    "timeout",
    "resource_exhausted",
    "resource exhausted",
    "unavailable",
    "no available",
    "not available",
    "no instance",
    "no instances",
    "no backend",
    "no backends",
    "cannot assign",
    "unable to assign",
    "could not assign",
    "assignment failed",
    "no assignment",
    "insufficient capacity",
    "out of capacity",
    "capacity exhausted",
    "at capacity",
    "out of stock",
    "no gpu",
    "no tpu",
    "no accelerator",
    "overloaded",
)


class ColabApiError(RuntimeError):
    """Raised when a Google Colaboratory REST or runtime proxy operation fails."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        detail: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail


class _WebSocketDisconnectedError(ColabApiError):
    """Raised when the kernel WebSocket drops before execution finishes."""


class ExecutionCancelledError(ColabApiError):
    """Raised when remote kernel execution is cancelled by a local cancel_event."""


def is_retryable_provisioning_error(exc: ColabApiError) -> bool:
    """Return True if a Colab provisioning error indicates no available instance or timeout."""
    if exc.status_code in _NON_RETRYABLE_PROVISION_STATUS_CODES:
        return False
    if exc.status_code in _RETRYABLE_PROVISION_STATUS_CODES:
        return True
    combined = f"{exc} {exc.detail or ''}".lower()
    return any(keyword in combined for keyword in _RETRYABLE_PROVISION_MESSAGE_KEYWORDS)


def get_repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent


def resolve_input_dir(raw_path: str, repo_root: Path) -> Path:
    """Resolve an input directory relative to CWD first, then repo root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    cwd_candidate = (Path.cwd() / candidate).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    return (repo_root / candidate).resolve()


def resolve_output_dir(raw_path: str, repo_root: Path) -> Path:
    """Resolve an output directory, anchoring default paths under repo root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    normalized = raw_path.replace("\\", "/").rstrip("/")
    if normalized in ("vision_training/build", "vision_training/outputs"):
        return (repo_root / normalized).resolve()
    return (Path.cwd() / candidate).resolve()


def collect_dataset_files(data_dir: Path) -> List[Tuple[Path, str]]:
    """Collect all dataset files under data_dir (`tile/`, `table/`, annotations, etc.) as relative POSIX paths."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    collected: List[Tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(data_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in DATASET_EXCLUDED_DIR_NAMES)
        cur = Path(dirpath)
        for fname in sorted(filenames):
            if fname in DATASET_EXCLUDED_FILE_NAMES or fname.startswith("._"):
                continue
            file_path = cur / fname
            if file_path.is_file():
                rel = file_path.relative_to(data_dir).as_posix()
                collected.append((file_path, rel))
    collected.sort(key=lambda item: item[1])
    return collected


def collect_dataset_images(data_dir: Path) -> List[Tuple[Path, str]]:
    """Collect tile-class dataset images (`tile/<class>/<img.png>` or `<class>/<img.png>`)."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    tile_subdir = data_dir / "tile"
    scan_root = tile_subdir if tile_subdir.is_dir() else data_dir
    collected: List[Tuple[Path, str]] = []
    for class_dir in sorted(p for p in scan_root.iterdir() if p.is_dir()):
        if class_dir.name == "table":
            continue
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                rel = img_path.relative_to(data_dir).as_posix()
                collected.append((img_path, rel))
    return collected


EXTERNAL_BUNDLE_CONFIG_ARCNAME = "vision_training/configs/_selected_config.json"


def resolve_input_file(raw_path: str, repo_root: Path) -> Path:
    """Resolve an input file path relative to CWD first, then repo root."""
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate
    cwd_candidate = (Path.cwd() / candidate).resolve()
    if cwd_candidate.is_file():
        return cwd_candidate
    repo_candidate = (repo_root / candidate).resolve()
    if repo_candidate.is_file():
        return repo_candidate
    return cwd_candidate


def validate_training_config(config_path: Path, stage: str = "all") -> Dict[str, Any]:
    """Validate a training parameter JSON config file locally before launching."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Training config file not found: {config_path}")
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in training config '{config_path}': {exc}") from exc
    return _validate_training_config_dict(
        data,
        stage=stage,
        check_required=True,
        source_label=str(config_path),
    )


def resolve_bundle_config_arcname(config_path: Path, repo_root: Path) -> str:
    """Return the archive path inside mahjong_cnn_bundle.zip for a resolved config file."""
    configs_dir = (repo_root / "vision_training" / "configs").resolve()
    resolved = config_path.resolve()
    try:
        rel = resolved.relative_to(configs_dir)
        if len(rel.parts) == 1 and resolved.suffix.lower() == ".json":
            return f"vision_training/configs/{rel.as_posix()}"
    except ValueError:
        pass
    return EXTERNAL_BUNDLE_CONFIG_ARCNAME


def build_training_bundle(
    repo_root: Path,
    build_dir: Path,
    config_path: Optional[Path] = None,
) -> Tuple[Path, int]:
    """Package ONLY training code and configs into mahjong_cnn_bundle.zip."""
    build_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = build_dir / "mahjong_cnn_bundle.zip"

    vision_dir = repo_root / "vision_training"
    cnn_dir = vision_dir / "cnn"
    if not cnn_dir.is_dir():
        raise FileNotFoundError(f"Missing CNN package directory: {cnn_dir}")

    code_files: List[Tuple[Path, str]] = []
    seen_arcnames = set()
    for py_file in sorted(cnn_dir.glob("*.py")):
        arcname = f"vision_training/cnn/{py_file.name}"
        code_files.append((py_file, arcname))
        seen_arcnames.add(arcname)

    for rel_name in ("train_cnn.py", "test/test_cnn_pipeline.py"):
        src_path = vision_dir / Path(rel_name)
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing required training pipeline file: {src_path}")
        arcname = f"vision_training/{rel_name}"
        code_files.append((src_path, arcname))
        seen_arcnames.add(arcname)

    test_init = vision_dir / "test" / "__init__.py"
    if test_init.is_file():
        code_files.append((test_init, "vision_training/test/__init__.py"))
        seen_arcnames.add("vision_training/test/__init__.py")

    configs_dir = vision_dir / "configs"
    if configs_dir.is_dir():
        for cfg_file in sorted(configs_dir.glob("*.json")):
            if cfg_file.is_file():
                arcname = f"vision_training/configs/{cfg_file.name}"
                code_files.append((cfg_file, arcname))
                seen_arcnames.add(arcname)

    if config_path is not None:
        cfg_arcname = resolve_bundle_config_arcname(config_path, repo_root)
        if cfg_arcname not in seen_arcnames:
            code_files.append((config_path, cfg_arcname))
            seen_arcnames.add(cfg_arcname)

    total_files = 0
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_path, arcname in code_files:
            zf.write(src_path, arcname=arcname)
            total_files += 1

    return bundle_path, total_files


def build_dataset_zip(
    data_dir: Path,
    build_dir: Path,
    dataset_files: Optional[List[Tuple[Path, str]]] = None,
    *,
    dataset_images: Optional[List[Tuple[Path, str]]] = None,
) -> Tuple[Path, int, int]:
    """Package all dataset files from data_dir (`tile/`, `table/`, annotations, etc.) into data_set.zip.

    Always creates a valid zip archive (empty if 0 dataset files exist) so build_dir consistently
    emits all 3 artifacts: colab_train_cnn.ipynb, mahjong_cnn_bundle.zip, and data_set.zip.
    """
    build_dir.mkdir(parents=True, exist_ok=True)
    dataset_zip_path = build_dir / "data_set.zip"
    if dataset_files is not None:
        resolved_files = dataset_files
    elif dataset_images is not None:
        resolved_files = dataset_images
    else:
        resolved_files = collect_dataset_files(data_dir)
    classes = set()

    with zipfile.ZipFile(dataset_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path, arcname in resolved_files:
            norm_arc = arcname.replace("\\", "/").lstrip("/")
            zf.write(file_path, arcname=norm_arc)
            posix_arc = PurePosixPath(norm_arc)
            if posix_arc.suffix.lower() in IMAGE_EXTENSIONS:
                parts = posix_arc.parts
                if len(parts) >= 3 and parts[0] == "tile":
                    classes.add(parts[1])
                elif len(parts) >= 2 and parts[0] != "table":
                    classes.add(parts[0])

    return dataset_zip_path, len(resolved_files), len(classes)


def _zip_has_files(zip_path: Path) -> bool:
    """Return True if zip_path is a zip archive containing at least one non-directory file."""
    if not zip_path.is_file():
        return False
    with zipfile.ZipFile(zip_path, "r") as zf:
        return any(not info.is_dir() for info in zf.infolist())


def extract_dataset_zip(zip_path: Path, data_dir: Path) -> List[Path]:
    """Safely extract data_set.zip (all subdirectories/files such as tile/ and table/) with Zip Slip protection.

    Supports entries laid out as:
      - tile/<class>/<img.png>, table/<file>
      - data_set/tile/<class>/<img.png>, data_set/table/<file>
      - vision_training/data_set/tile/<class>/<img.png>, vision_training/data_set/table/<file>
      - <class>/<img.png>
      - data_set/<class>/<img.png>
      - vision_training/data_set/<class>/<img.png>
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = data_dir.resolve()
    extracted: List[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            raw_name = info.filename.replace("\\", "/")
            if not raw_name or raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                raise ValueError(f"Unsafe archive member path: {info.filename}")

            parts = [p for p in PurePosixPath(raw_name).parts if p not in ("", ".")]
            if any(p == ".." for p in parts):
                raise ValueError(f"Unsafe parent traversal in archive member: {info.filename}")

            if info.is_dir() or not parts:
                continue

            if parts[0] == "__MACOSX":
                continue

            if len(parts) >= 2 and parts[0] == "vision_training" and parts[1] == "data_set":
                rel_parts = parts[2:]
            elif len(parts) >= 1 and parts[0] == "data_set":
                rel_parts = parts[1:]
            else:
                rel_parts = parts

            if not rel_parts:
                continue

            dest_path = (resolved_root / Path(*rel_parts)).resolve()
            try:
                dest_path.relative_to(resolved_root)
            except ValueError as exc:
                raise ValueError(f"Archive member escapes dataset directory: {info.filename}") from exc

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fh, dest_path.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)
            extracted.append(dest_path)

    return extracted


def normalize_drive_mount_method(raw: Optional[str]) -> str:
    """Normalize Google Drive mount method ('none', 'drive_mount', or 'rclone')."""
    val = str(raw if raw is not None else "none").strip().lower()
    if val in ("none", "off", ""):
        return "none"
    if val in ("drive_mount", "drive.mount", "drive.mount()", "colab"):
        return "drive_mount"
    if val == "rclone":
        return "rclone"
    raise ValueError(
        f"Unsupported --drive-mount-method: {raw!r} (expected 'none', 'drive_mount', or 'rclone')."
    )


def normalize_rclone_remote(raw: str) -> str:
    """Validate and normalize an rclone remote name (strip trailing ':')."""
    cleaned = str(raw or "").strip().rstrip(":")
    if not cleaned or any(ch.isspace() or ch in ":/\\" for ch in cleaned):
        raise ValueError(f"Invalid rclone remote name: {raw!r}")
    return cleaned


def _candidate_rclone_configs() -> List[Path]:
    """Return candidate local rclone.conf locations in lookup order."""
    candidates: List[Path] = []
    env_cfg = os.environ.get("RCLONE_CONFIG", "").strip()
    if env_cfg:
        candidates.append(Path(env_cfg).expanduser())
    home = Path.home()
    candidates.append(home / ".config" / "rclone" / "rclone.conf")
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        candidates.append(Path(appdata) / "rclone" / "rclone.conf")
    candidates.append(home / ".rclone.conf")
    return candidates


def resolve_rclone_config_path(rclone_config: Optional[Path] = None) -> Path:
    """Locate an existing rclone.conf file from explicit path, env, or standard locations."""
    if rclone_config is not None:
        explicit = Path(rclone_config).expanduser()
        if not explicit.is_file():
            raise ColabApiError(f"rclone config file not found: {explicit}")
        return explicit

    for cand in _candidate_rclone_configs():
        if cand.is_file():
            return cand

    raise ColabApiError(
        "No rclone.conf found for --drive-mount-method rclone.\n"
        "Configure a Google Drive remote locally first with 'rclone config', "
        "or pass --rclone-config <path> / set RCLONE_CONFIG."
    )


def validate_rclone_config(config_path: Path, remote_name: str) -> None:
    """Verify that rclone.conf is readable INI and defines the requested remote section."""
    parser = configparser.RawConfigParser()
    try:
        loaded = parser.read(config_path, encoding="utf-8")
    except Exception as exc:
        raise ColabApiError(f"Failed to parse rclone config '{config_path}': {exc}") from exc
    if not loaded:
        raise ColabApiError(f"Failed to read rclone config '{config_path}'.")
    if not parser.has_section(remote_name):
        available = ", ".join(parser.sections()) if parser.sections() else "none"
        raise ColabApiError(
            f"rclone remote '[{remote_name}]' not found in '{config_path}'. "
            f"Available remotes: {available}. "
            "Pass --rclone-remote <name> or configure a Google Drive remote via 'rclone config'."
        )


def patch_colab_notebook(
    template_path: Path,
    dest_path: Path,
    config_path: Optional[str],
    stage: str,
    drive_mount_method: Optional[str] = None,
    rclone_remote: Optional[str] = None,
    drive_data_dir: Optional[str] = None,
    drive_project_dir: Optional[str] = None,
    accelerator: Optional[str] = None,
) -> Path:
    """Write a copy of colab_train_cnn.ipynb with configuration variables patched."""
    if not template_path.is_file():
        raise FileNotFoundError(f"Notebook template not found: {template_path}")

    nb = json.loads(template_path.read_text(encoding="utf-8"))
    if accelerator is not None:
        acc_up = str(accelerator).strip().upper()
        if acc_up:
            metadata = nb.setdefault("metadata", {})
            colab_meta = metadata.get("colab")
            if not isinstance(colab_meta, dict):
                colab_meta = {}
                metadata["colab"] = colab_meta
            if acc_up in _KNOWN_TPU_ACCELERATORS:
                metadata["accelerator"] = "TPU"
                colab_meta.pop("gpuType", None)
            elif acc_up == "NONE":
                metadata.pop("accelerator", None)
                colab_meta.pop("gpuType", None)
            elif acc_up in ("AUTO", "ANY"):
                metadata["accelerator"] = "GPU"
                colab_meta.pop("gpuType", None)
            else:
                metadata["accelerator"] = "GPU"
                colab_meta["gpuType"] = acc_up
    normalized_stage = format_training_stages(stage)
    replacements: List[Tuple[re.Pattern[str], str]] = [
        (re.compile(r'^(STAGE\s*=\s*)"[^"]*"(.*)$'), normalized_stage),
    ]
    if config_path is not None:
        replacements.append(
            (re.compile(r'^(TRAIN_CONFIG\s*=\s*)"[^"]*"(.*)$'), str(config_path).strip())
        )
    if drive_mount_method is not None:
        replacements.append(
            (
                re.compile(r'^(DRIVE_MOUNT_METHOD\s*=\s*)"[^"]*"(.*)$'),
                normalize_drive_mount_method(drive_mount_method),
            )
        )
    if rclone_remote is not None:
        replacements.append(
            (
                re.compile(r'^(RCLONE_REMOTE\s*=\s*)"[^"]*"(.*)$'),
                normalize_rclone_remote(rclone_remote),
            )
        )
    if drive_data_dir is not None:
        replacements.append(
            (re.compile(r'^(DRIVE_DATA_DIR\s*=\s*)"[^"]*"(.*)$'), str(drive_data_dir).strip())
        )
    if drive_project_dir is not None:
        replacements.append(
            (
                re.compile(r'^(DRIVE_PROJECT_DIR\s*=\s*)"[^"]*"(.*)$'),
                str(drive_project_dir).strip(),
            )
        )

    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        lines = source.splitlines(keepends=True) if isinstance(source, str) else list(source)
        patched_lines = []
        for line in lines:
            for pattern, value in replacements:
                line = pattern.sub(lambda m, v=value: f"{m.group(1)}{json.dumps(v)}{m.group(2)}", line)
            patched_lines.append(line)
        cell["source"] = patched_lines

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest_path


def extract_outputs_zip(zip_path: Path, output_dir: Path) -> List[Path]:
    """Safely extract mahjong_cnn_outputs.zip into output_dir with Zip Slip protection."""
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = output_dir.resolve()
    extracted: List[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            raw_name = info.filename.replace("\\", "/")
            if not raw_name or raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                raise ValueError(f"Unsafe archive member path: {info.filename}")

            parts = [p for p in PurePosixPath(raw_name).parts if p not in ("", ".")]
            if any(p == ".." for p in parts):
                raise ValueError(f"Unsafe parent traversal in archive member: {info.filename}")

            if info.is_dir():
                continue

            if len(parts) >= 2 and parts[0] == "vision_training" and parts[1] == "outputs":
                rel_parts = parts[2:]
            elif len(parts) >= 1 and parts[0] == "outputs":
                rel_parts = parts[1:]
            else:
                rel_parts = parts

            if not rel_parts:
                continue

            dest_path = (resolved_root / Path(*rel_parts)).resolve()
            try:
                dest_path.relative_to(resolved_root)
            except ValueError as exc:
                raise ValueError(f"Archive member escapes output directory: {info.filename}") from exc

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fh, dest_path.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)
            extracted.append(dest_path)

    return extracted


def _parse_rfc3339(timestamp: str) -> datetime:
    """Parse an RFC 3339 timestamp string safely on Python >= 3.10."""
    normalized = timestamp.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _parse_http_error(exc: HTTPError) -> Tuple[int, str]:
    """Extract HTTP status code and readable error text from urllib HTTPError."""
    status = int(getattr(exc, "code", 0) or 0)
    raw = ""
    try:
        raw = exc.read().decode("utf-8", errors="replace")
    except Exception:
        raw = str(exc)

    detail = raw.strip()
    if detail:
        try:
            payload = json.loads(detail)
            if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
                err = payload["error"]
                msg = err.get("message") or detail
                err_status = err.get("status")
                detail = f"{err_status}: {msg}" if err_status else str(msg)
        except Exception:
            pass
    return status, detail or str(exc)


def refresh_oauth_token(
    client_id: str,
    client_secret: str,
    refresh_token: str,
    token_url: str = OAUTH_TOKEN_URL,
    timeout: float = 30.0,
) -> str:
    """Exchange an OAuth2 refresh_token for a fresh access_token."""
    body = urlencode(
        {
            "grant_type": "refresh_token",
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
        }
    ).encode("utf-8")
    req = Request(
        token_url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        status, detail = _parse_http_error(exc)
        raise ColabApiError(
            f"Failed to refresh OAuth2 token (HTTP {status}): {detail}",
            status_code=status,
            detail=detail,
        ) from exc
    except URLError as exc:
        raise ColabApiError(f"Network error while refreshing OAuth2 token: {exc}") from exc

    token = str(payload.get("access_token") or "").strip()
    if not token:
        raise ColabApiError("OAuth2 token refresh response did not contain 'access_token'.")
    return token


def _token_from_credential_file(path: Path, timeout: float = 30.0) -> Optional[str]:
    """Read or refresh an access token from an ADC or OAuth token JSON file."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ColabApiError(f"Failed to parse credential file '{path}': {exc}") from exc

    if not isinstance(data, dict):
        return None

    direct_token = str(data.get("access_token") or data.get("token") or "").strip()
    if direct_token:
        expiry_raw = data.get("expiry") or data.get("expires_at") or data.get("expireTime")
        expired = False
        if isinstance(expiry_raw, (int, float)):
            expired = time.time() >= float(expiry_raw) - 60.0
        elif isinstance(expiry_raw, str) and expiry_raw.strip():
            try:
                expired = datetime.now(timezone.utc).timestamp() >= _parse_rfc3339(expiry_raw).timestamp() - 60.0
            except ValueError:
                expired = False
        if not expired:
            return direct_token

    refresh_tok = str(data.get("refresh_token") or "").strip()
    client_id = str(data.get("client_id") or "").strip()
    client_secret = str(data.get("client_secret") or "").strip()
    token_uri = str(data.get("token_uri") or OAUTH_TOKEN_URL).strip() or OAUTH_TOKEN_URL
    if refresh_tok and client_id and client_secret:
        return refresh_oauth_token(
            client_id=client_id,
            client_secret=client_secret,
            refresh_token=refresh_tok,
            token_url=token_uri,
            timeout=timeout,
        )

    return direct_token or None


def _candidate_adc_files() -> List[Path]:
    """Return candidate Google ADC and Colab CLI credential files in lookup order."""
    candidates: List[Path] = []
    gac = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if gac:
        candidates.append(Path(gac).expanduser())
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        candidates.append(Path(appdata) / "gcloud" / "application_default_credentials.json")
    home = Path.home()
    candidates.extend(
        [
            home / ".config" / "gcloud" / "application_default_credentials.json",
            home / ".config" / "colab-cli" / "token.json",
        ]
    )
    return candidates


def _candidate_mcp_config_files() -> List[Path]:
    """Return candidate Antigravity / Gemini MCP configuration files in lookup order."""
    candidates: List[Path] = []
    explicit = os.environ.get("COLAB_MCP_CONFIG", "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())
    home = Path.home()
    candidates.extend(
        [
            home / ".gemini" / "config" / "mcp_config.json",
            home / ".gemini" / "antigravity-cli" / "mcp_config.json",
            home / ".gemini" / "settings.json",
            home / ".config" / "antigravity" / "mcp_config.json",
        ]
    )
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        candidates.extend(
            [
                Path(appdata) / "antigravity" / "mcp_config.json",
                Path(appdata) / "gemini" / "mcp_config.json",
            ]
        )
    return candidates


def _find_colab_mcp_headers(path: Path) -> Dict[str, str]:
    """Extract lowercase HTTP headers configured for the Colab MCP server, if present."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}

    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        return {}

    entries: List[Dict[str, Any]] = []
    colab_entry = servers.get("colab")
    if isinstance(colab_entry, dict):
        entries.append(colab_entry)
    for name, entry in servers.items():
        if name == "colab" or not isinstance(entry, dict):
            continue
        url = str(entry.get("serverUrl") or entry.get("url") or entry.get("httpUrl") or "")
        if "colaboratory.googleapis.com" in url:
            entries.append(entry)

    for entry in entries:
        if entry.get("disabled") is True:
            continue
        raw_headers = entry.get("headers")
        if not isinstance(raw_headers, dict):
            continue
        return {
            str(k).strip().lower(): str(v).strip()
            for k, v in raw_headers.items()
            if str(k).strip() and str(v).strip()
        }
    return {}


def _quota_project_from_json_file(path: Path) -> Optional[str]:
    """Read quota_project_id / quota_project from an ADC or token JSON file."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    for key in ("quota_project_id", "quota_project", "x-goog-user-project"):
        val = str(data.get(key) or "").strip()
        if val:
            return val
    return None


def resolve_colab_quota_project(
    quota_project: Optional[str] = None,
    token_file: Optional[Path] = None,
) -> Optional[str]:
    """Resolve X-Goog-User-Project from CLI, env, ADC credential files, or Colab MCP config."""
    if quota_project and quota_project.strip():
        return quota_project.strip()

    for env_name in ("COLAB_QUOTA_PROJECT", "GOOGLE_CLOUD_QUOTA_PROJECT", "GOOGLE_CLOUD_PROJECT"):
        env_val = os.environ.get(env_name, "").strip()
        if env_val:
            return env_val

    if token_file is not None:
        from_token = _quota_project_from_json_file(token_file)
        if from_token:
            return from_token

    for cand in _candidate_adc_files():
        from_adc = _quota_project_from_json_file(cand)
        if from_adc:
            return from_adc

    for mcp_path in _candidate_mcp_config_files():
        headers = _find_colab_mcp_headers(mcp_path)
        proj = headers.get("x-goog-user-project", "").strip()
        if proj:
            return proj

    return None


def resolve_colab_access_token(
    access_token: Optional[str] = None,
    token_file: Optional[Path] = None,
    timeout: float = 30.0,
) -> str:
    """Resolve an OAuth2 access token with the colaboratory scope from CLI, env, gcloud ADC, token files, or MCP config."""
    if access_token and access_token.strip():
        return access_token.strip()

    for env_name in ("COLAB_ACCESS_TOKEN", "GOOGLE_OAUTH_ACCESS_TOKEN"):
        env_val = os.environ.get(env_name, "").strip()
        if env_val:
            return env_val

    if token_file is not None:
        if not token_file.is_file():
            raise ColabApiError(f"Token file not found: {token_file}")
        resolved = _token_from_credential_file(token_file, timeout=timeout)
        if not resolved:
            raise ColabApiError(f"Token file '{token_file}' did not contain usable OAuth credentials.")
        return resolved

    gcloud_bin = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if gcloud_bin:
        try:
            proc = subprocess.run(
                [gcloud_bin, "auth", "application-default", "print-access-token"],
                capture_output=True,
                text=True,
                timeout=min(15.0, timeout),
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            pass

    for cand in _candidate_adc_files():
        resolved = _token_from_credential_file(cand, timeout=timeout)
        if resolved:
            return resolved

    for mcp_path in _candidate_mcp_config_files():
        headers = _find_colab_mcp_headers(mcp_path)
        auth_header = headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            bearer_tok = auth_header[7:].strip()
            if bearer_tok and not bearer_tok.startswith("${"):
                return bearer_tok

    raise ColabApiError(
        "No Google Colab OAuth2 access token found.\n"
        "Configure Application Default Credentials with the colaboratory scope (also used by Colab MCP):\n"
        "  gcloud services enable colaboratory.googleapis.com\n"
        "  gcloud auth application-default login \\\n"
        "    --scopes=openid,https://www.googleapis.com/auth/cloud-platform,"
        "https://www.googleapis.com/auth/userinfo.email,"
        f"{COLAB_OAUTH_SCOPE}\n"
        "Or supply --access-token / --token-file / COLAB_ACCESS_TOKEN."
    )


class ColabRestClient:
    """Pure-stdlib client for Google Colaboratory REST API (colaboratory.googleapis.com/v1beta)."""

    def __init__(
        self,
        access_token: str,
        base_url: str = COLAB_API_BASE,
        quota_project: Optional[str] = None,
        timeout: float = 60.0,
        token_refresher: Optional[Callable[[], str]] = None,
    ) -> None:
        self.access_token = access_token.strip()
        self.base_url = base_url.rstrip("/")
        self.quota_project = quota_project.strip() if quota_project and quota_project.strip() else None
        self.timeout = float(timeout)
        self._token_refresher = token_refresher

    def _request_json(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        for attempt in range(2):
            url = f"{self.base_url}/{path.lstrip('/')}"
            if params:
                filtered = [(k, str(v)) for k, v in params.items() if v is not None and v != ""]
                if filtered:
                    url = f"{url}?{urlencode(filtered)}"

            headers: Dict[str, str] = {
                "Authorization": f"Bearer {self.access_token}",
                "Accept": "application/json",
                "X-Colab-Client-Agent": COLAB_CLIENT_AGENT,
            }
            if self.quota_project:
                headers["X-Goog-User-Project"] = self.quota_project

            data_bytes: Optional[bytes] = None
            if body is not None:
                data_bytes = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json; charset=utf-8"

            req = Request(url, data=data_bytes, method=method.upper(), headers=headers)
            try:
                with urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace").strip()
                    return json.loads(raw) if raw else {}
            except HTTPError as exc:
                status, detail = _parse_http_error(exc)
                if attempt == 0 and status == 401 and self._token_refresher is not None:
                    try:
                        new_token = self._token_refresher().strip()
                    except Exception:
                        new_token = ""
                    if new_token and new_token != self.access_token:
                        self.access_token = new_token
                        continue
                hint = ""
                if status in (401, 403):
                    hint = (
                        " (verify colaboratory.googleapis.com is enabled and your token includes "
                        f"'{COLAB_OAUTH_SCOPE}')"
                    )
                raise ColabApiError(
                    f"Colab REST API {method.upper()} {path} failed (HTTP {status}): {detail}{hint}",
                    status_code=status,
                    detail=detail,
                ) from exc
            except TimeoutError as exc:
                raise ColabApiError(
                    f"Timed out calling Colab REST API {method.upper()} {path}: {exc}",
                    detail=str(exc),
                ) from exc
            except URLError as exc:
                raise ColabApiError(f"Network error calling Colab REST API {method.upper()} {path}: {exc}") from exc
        raise ColabApiError(f"Colab REST API {method.upper()} {path} failed after token refresh.")

    def get_subscription(self) -> Dict[str, Any]:
        """GET /v1beta/subscription."""
        return self._request_json("GET", "/v1beta/subscription")

    def list_runtime_specs(self) -> List[Dict[str, Any]]:
        """GET /v1beta/runtimespecs with pagination support."""
        specs: List[Dict[str, Any]] = []
        page_token: Optional[str] = None
        while True:
            params = {"pageToken": page_token} if page_token else None
            payload = self._request_json("GET", "/v1beta/runtimespecs", params=params)
            batch = payload.get("runtimeSpecs") or payload.get("runtimespecs") or []
            if isinstance(batch, list):
                specs.extend(batch)
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        return specs

    def select_runtime_spec(
        self,
        accelerator: str = "T4",
        high_mem: bool = False,
    ) -> Dict[str, str]:
        """Select an eligible RuntimeSpec.Key matching the exact Colab accelerator name and memory shape."""
        accel_target = accelerator.strip().upper()

        specs = self.list_runtime_specs()
        eligible = [s for s in specs if s.get("eligible", True) and isinstance(s.get("key"), dict)]

        if accel_target in ("AUTO", "ANY"):
            candidates: List[Dict[str, Any]] = []
            for preferred in _AUTO_ACCELERATOR_PRIORITY:
                matched = [
                    s
                    for s in eligible
                    if str(s["key"].get("accelerator", "")).upper() == preferred
                ]
                if matched:
                    candidates = matched
                    break
            if not candidates:
                non_cpu = [
                    s for s in eligible if str(s["key"].get("variant", "")).upper() != "VARIANT_CPU"
                ]
                candidates = non_cpu if non_cpu else eligible
        else:
            candidates = [
                s for s in eligible if str(s["key"].get("accelerator", "")).upper() == accel_target
            ]

        if not candidates:
            available = [
                f"{s.get('key', {}).get('variant')}/{s.get('key', {}).get('accelerator')}/"
                f"{s.get('key', {}).get('shape')} (eligible={s.get('eligible')})"
                for s in specs
            ]
            raise ColabApiError(
                f"No eligible Colab runtime spec found for accelerator={accel_target}. "
                f"Available specs: {', '.join(available) if available else 'none'}"
            )

        preferred_shapes = (
            ("SHAPE_HIGHMEM", "SHAPE_STANDARD", "SHAPE_UNSPECIFIED")
            if high_mem
            else ("SHAPE_STANDARD", "SHAPE_UNSPECIFIED", "SHAPE_HIGHMEM")
        )
        for shape in preferred_shapes:
            for spec in candidates:
                if str(spec["key"].get("shape", "")).upper() == shape:
                    return dict(spec["key"])
        return dict(candidates[0]["key"])

    def list_runtimes(self) -> List[Dict[str, Any]]:
        """GET /v1beta/runtimes with pagination support."""
        runtimes: List[Dict[str, Any]] = []
        page_token: Optional[str] = None
        while True:
            params = {"pageToken": page_token} if page_token else None
            payload = self._request_json("GET", "/v1beta/runtimes", params=params)
            batch = payload.get("runtimes") or []
            if isinstance(batch, list):
                runtimes.extend(batch)
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        return runtimes

    @staticmethod
    def _normalize_runtime_name(runtime_name: str) -> str:
        cleaned = runtime_name.strip().lstrip("/")
        if not cleaned.startswith("runtimes/"):
            cleaned = f"runtimes/{cleaned}"
        return cleaned

    def get_runtime(self, runtime_name: str) -> Dict[str, Any]:
        """GET /v1beta/{name=runtimes/*}."""
        norm = self._normalize_runtime_name(runtime_name)
        return self._request_json("GET", f"/v1beta/{norm}")

    def wait_operation(
        self,
        operation_name: str,
        poll_interval: float = 2.0,
        timeout: float = 300.0,
    ) -> Dict[str, Any]:
        """Poll a Google Long-Running Operation until completion."""
        op_path = operation_name.strip().lstrip("/")
        deadline = time.monotonic() + timeout
        use_wait = True
        version_prefix = "/v1"

        while True:
            if time.monotonic() > deadline:
                raise ColabApiError(f"Timed out waiting for operation '{op_path}' after {timeout:.0f}s.")

            remaining = max(1.0, deadline - time.monotonic())
            try:
                if use_wait:
                    wait_secs = min(30, int(remaining))
                    op = self._request_json(
                        "GET",
                        f"{version_prefix}/{op_path}:wait",
                        params={"timeout": f"{wait_secs}s"},
                    )
                else:
                    op = self._request_json("GET", f"{version_prefix}/{op_path}")
            except ColabApiError as exc:
                if use_wait and exc.status_code in (404, 405, 501):
                    use_wait = False
                    continue
                if version_prefix == "/v1" and exc.status_code == 404:
                    version_prefix = "/v1beta"
                    continue
                raise

            if op.get("done"):
                if "error" in op and op["error"]:
                    err = op["error"]
                    msg = err.get("message") if isinstance(err, dict) else str(err)
                    code = err.get("code") if isinstance(err, dict) else None
                    detail = json.dumps(err, ensure_ascii=False) if isinstance(err, dict) else str(err)
                    raise ColabApiError(
                        f"Operation '{op_path}' failed: {msg}",
                        status_code=code if isinstance(code, int) else None,
                        detail=detail,
                    )
                resp = op.get("response")
                return resp if isinstance(resp, dict) else op

            time.sleep(min(poll_interval, max(0.1, deadline - time.monotonic())))

    def create_runtime(
        self,
        runtime_spec_key: Dict[str, str],
        runtime_id: Optional[str] = None,
        wait_timeout: float = 300.0,
    ) -> Dict[str, Any]:
        """POST /v1beta/runtimes and await provisioning if an LRO Operation is returned."""
        params: Dict[str, Any] = {"requestId": str(uuid.uuid4())}
        if runtime_id and runtime_id.strip():
            params["runtimeId"] = runtime_id.strip()

        payload = self._request_json(
            "POST",
            "/v1beta/runtimes",
            body={"runtimeSpec": runtime_spec_key},
            params=params,
        )
        if "connectionInfo" in payload:
            return payload

        if "done" in payload or str(payload.get("name", "")).startswith("operations/"):
            if payload.get("done"):
                if "error" in payload and payload["error"]:
                    err = payload["error"]
                    msg = err.get("message") if isinstance(err, dict) else str(err)
                    code = err.get("code") if isinstance(err, dict) else None
                    detail = json.dumps(err, ensure_ascii=False) if isinstance(err, dict) else str(err)
                    raise ColabApiError(
                        f"Runtime creation failed: {msg}",
                        status_code=code if isinstance(code, int) else None,
                        detail=detail,
                    )
                runtime = payload.get("response") or {}
            else:
                runtime = self.wait_operation(str(payload["name"]), timeout=wait_timeout)
        else:
            runtime = payload

        if isinstance(runtime, dict) and runtime.get("name") and "connectionInfo" not in runtime:
            runtime = self.get_runtime(str(runtime["name"]))
        return runtime

    def delete_runtime(self, runtime_name: str, wait_timeout: float = 120.0) -> None:
        """DELETE /v1beta/{name=runtimes/*}."""
        norm = self._normalize_runtime_name(runtime_name)
        payload = self._request_json("DELETE", f"/v1beta/{norm}")
        if (
            isinstance(payload, dict)
            and ("done" in payload or str(payload.get("name", "")).startswith("operations/"))
            and not payload.get("done")
        ):
            self.wait_operation(str(payload["name"]), timeout=wait_timeout)


class _SimpleWebSocket:
    """Minimal pure-stdlib RFC 6455 WebSocket client supporting ws://, wss://, and HTTP CONNECT proxies."""

    def __init__(
        self,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
    ) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in ("ws", "wss"):
            raise ValueError(f"Unsupported WebSocket scheme: {parsed.scheme}")
        if not parsed.hostname:
            raise ValueError(f"Invalid WebSocket URL: {url}")

        use_tls = parsed.scheme == "wss"
        host = parsed.hostname
        port = parsed.port or (443 if use_tls else 80)
        path_and_query = parsed.path or "/"
        if parsed.query:
            path_and_query = f"{path_and_query}?{parsed.query}"

        raw_sock = self._connect_socket(host, port, use_tls, timeout)
        if use_tls:
            ctx = ssl.create_default_context()
            self._sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            self._sock = raw_sock
        self._sock.settimeout(timeout)
        self._buf = bytearray()
        self._closed = False

        try:
            self._perform_handshake(host, port, use_tls, path_and_query, headers or {})
        except Exception:
            self.close()
            raise

    @staticmethod
    def _select_proxy(host: str, use_tls: bool) -> Optional[str]:
        if proxy_bypass(host):
            return None
        proxies = getproxies()
        scheme_key = "https" if use_tls else "http"
        return proxies.get(scheme_key) or proxies.get("all")

    def _connect_socket(self, host: str, port: int, use_tls: bool, timeout: float) -> socket.socket:
        proxy_url = self._select_proxy(host, use_tls)
        if not proxy_url:
            return socket.create_connection((host, port), timeout=timeout)

        p = urlparse(proxy_url)
        if not p.hostname:
            return socket.create_connection((host, port), timeout=timeout)
        proxy_port = p.port or 8080
        sock = socket.create_connection((p.hostname, proxy_port), timeout=timeout)
        try:
            connect_lines = [
                f"CONNECT {host}:{port} HTTP/1.1",
                f"Host: {host}:{port}",
            ]
            if p.username is not None:
                creds = f"{unquote(p.username)}:{unquote(p.password or '')}".encode("utf-8")
                auth_b64 = base64.b64encode(creds).decode("ascii")
                connect_lines.append(f"Proxy-Authorization: Basic {auth_b64}")
            connect_lines.extend(["", ""])
            sock.sendall("\r\n".join(connect_lines).encode("ascii"))

            resp_buf = bytearray()
            while b"\r\n\r\n" not in resp_buf:
                chunk = sock.recv(4096)
                if not chunk:
                    raise ColabApiError("Proxy closed connection during HTTP CONNECT.")
                resp_buf.extend(chunk)
            status_line = bytes(resp_buf).split(b"\r\n", 1)[0].decode("ascii", errors="replace")
            parts = status_line.split()
            if len(parts) < 2 or not parts[1].startswith("200"):
                raise ColabApiError(f"HTTP CONNECT proxy rejected tunnel: {status_line}")
            return sock
        except Exception:
            sock.close()
            raise

    def _perform_handshake(
        self,
        host: str,
        port: int,
        use_tls: bool,
        path_and_query: str,
        extra_headers: Dict[str, str],
    ) -> None:
        ws_key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        default_port = 443 if use_tls else 80
        host_header = host if port == default_port else f"{host}:{port}"
        origin_scheme = "https" if use_tls else "http"

        req_headers = {
            "Host": host_header,
            "Upgrade": "websocket",
            "Connection": "Upgrade",
            "Sec-WebSocket-Key": ws_key,
            "Sec-WebSocket-Version": "13",
            "Origin": f"{origin_scheme}://{host_header}",
        }
        req_headers.update(extra_headers)

        lines = [f"GET {path_and_query} HTTP/1.1"]
        for k, v in req_headers.items():
            lines.append(f"{k}: {v}")
        lines.extend(["", ""])
        self._sock.sendall("\r\n".join(lines).encode("utf-8"))

        while b"\r\n\r\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ColabApiError("WebSocket handshake failed: unexpected EOF from server.")
            self._buf.extend(chunk)

        sep_idx = self._buf.index(b"\r\n\r\n")
        header_bytes = bytes(self._buf[:sep_idx])
        del self._buf[: sep_idx + 4]

        header_lines = header_bytes.decode("iso-8859-1").split("\r\n")
        status_line = header_lines[0]
        parts = status_line.split()
        if len(parts) < 2 or parts[1] != "101":
            raise ColabApiError(f"WebSocket upgrade failed: {status_line}")

        resp_headers: Dict[str, str] = {}
        for line in header_lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        expected_accept = base64.b64encode(
            hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        actual_accept = resp_headers.get("sec-websocket-accept", "")
        if actual_accept != expected_accept:
            raise ColabApiError(
                f"Invalid Sec-WebSocket-Accept header: expected {expected_accept}, got {actual_accept}"
            )

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise EOFError("WebSocket connection closed by peer.")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._closed:
            return
        fin_opcode = 0x80 | (opcode & 0x0F)
        length = len(payload)
        mask_bit = 0x80
        header = bytearray([fin_opcode])
        if length < 126:
            header.append(mask_bit | length)
        elif length < 65536:
            header.append(mask_bit | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(mask_bit | 127)
            header.extend(struct.pack("!Q", length))

        mask_key = secrets.token_bytes(4)
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        """Send a masked RFC 6455 text frame."""
        self._send_frame(0x1, text.encode("utf-8"))

    def send_pong(self, payload: bytes = b"") -> None:
        """Send a masked RFC 6455 pong control frame."""
        self._send_frame(0xA, payload[:125])

    def recv_text(self, timeout: Optional[float] = None) -> Optional[str]:
        """Receive the next complete text message, returning None on clean close."""
        if self._closed:
            return None
        if timeout is not None:
            self._sock.settimeout(timeout)

        fragments: List[bytes] = []
        message_opcode: Optional[int] = None

        while True:
            try:
                b1, b2 = self._read_exact(2)
            except EOFError:
                self._closed = True
                return None

            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F

            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]

            mask_key = self._read_exact(4) if masked else None
            payload = self._read_exact(length) if length else b""
            if mask_key is not None:
                payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))

            if opcode == 0x8:  # CLOSE
                try:
                    self._send_frame(0x8, payload[:2])
                except Exception:
                    pass
                self._closed = True
                return None
            if opcode == 0x9:  # PING
                self.send_pong(payload)
                continue
            if opcode == 0xA:  # PONG
                continue

            if opcode in (0x1, 0x2):
                message_opcode = opcode
                fragments = [payload]
            elif opcode == 0x0:
                if message_opcode is None:
                    continue
                fragments.append(payload)
            else:
                continue

            if fin:
                full_payload = b"".join(fragments)
                return full_payload.decode("utf-8", errors="replace")

    def close(self) -> None:
        """Close the WebSocket cleanly."""
        if not self._closed:
            try:
                self._send_frame(0x8, struct.pack("!H", 1000))
            except Exception:
                pass
            self._closed = True
        try:
            self._sock.close()
        except Exception:
            pass


class ColabJupyterClient:
    """Client for a Colab runtime's authenticated Jupyter HTTP & WebSocket proxy."""

    def __init__(
        self,
        rest_client: ColabRestClient,
        runtime: Dict[str, Any],
        timeout: float = 120.0,
    ) -> None:
        self.rest_client = rest_client
        self.runtime_name = str(runtime.get("name") or "")
        self.timeout = float(timeout)
        self.proxy_url = ""
        self.proxy_token = ""
        self.expire_time: Optional[datetime] = None
        self._apply_runtime(runtime)

    def _apply_runtime(self, runtime: Dict[str, Any]) -> None:
        if runtime.get("name"):
            self.runtime_name = str(runtime["name"])
        conn = runtime.get("connectionInfo") or {}
        url = str(conn.get("url") or conn.get("proxyUrl") or "").strip().rstrip("/")
        token = str(conn.get("token") or "").strip()
        if not url or not token:
            raise ColabApiError(f"Runtime '{self.runtime_name}' missing connectionInfo.url/token.")
        self.proxy_url = url
        self.proxy_token = token
        expire_raw = conn.get("expireTime")
        if isinstance(expire_raw, str) and expire_raw.strip():
            try:
                self.expire_time = _parse_rfc3339(expire_raw)
            except ValueError:
                self.expire_time = None
        else:
            self.expire_time = None

    def ensure_fresh_connection(self, force: bool = False) -> None:
        """Refresh connectionInfo from Colab REST API if forced or nearing expiry."""
        if not self.runtime_name:
            return
        should_refresh = force
        if not should_refresh and self.expire_time is not None:
            remaining = (self.expire_time - datetime.now(timezone.utc)).total_seconds()
            should_refresh = remaining <= TOKEN_REFRESH_MARGIN_SECONDS
        if should_refresh:
            updated = self.rest_client.get_runtime(self.runtime_name)
            self._apply_runtime(updated)

    def _proxy_headers(self, content_type: Optional[str] = None) -> Dict[str, str]:
        headers = {
            "X-Colab-Runtime-Proxy-Token": self.proxy_token,
            "X-Colab-Client-Agent": COLAB_CLIENT_AGENT,
        }
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def _request_bytes(
        self,
        method: str,
        path: str,
        body: Optional[bytes] = None,
        params: Optional[Dict[str, Any]] = None,
        content_type: Optional[str] = None,
    ) -> bytes:
        self.ensure_fresh_connection(force=False)
        for attempt in range(2):
            url = f"{self.proxy_url}/{path.lstrip('/')}"
            if params:
                filtered = [(k, str(v)) for k, v in params.items() if v is not None and v != ""]
                if filtered:
                    url = f"{url}?{urlencode(filtered)}"
            req = Request(
                url,
                data=body,
                method=method.upper(),
                headers=self._proxy_headers(content_type=content_type),
            )
            try:
                with urlopen(req, timeout=self.timeout) as resp:
                    return resp.read()
            except HTTPError as exc:
                status, detail = _parse_http_error(exc)
                if attempt == 0 and status in (401, 403) and self.runtime_name:
                    self.ensure_fresh_connection(force=True)
                    continue
                raise ColabApiError(
                    f"Jupyter proxy {method.upper()} {path} failed (HTTP {status}): {detail}",
                    status_code=status,
                    detail=detail,
                ) from exc
            except URLError as exc:
                raise ColabApiError(f"Network error calling Jupyter proxy {method.upper()} {path}: {exc}") from exc
        raise ColabApiError(f"Jupyter proxy {method.upper()} {path} failed after token refresh.")

    def _request_json(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        raw_body = json.dumps(body).encode("utf-8") if body is not None else None
        raw = self._request_bytes(
            method,
            path,
            body=raw_body,
            params=params,
            content_type="application/json; charset=utf-8" if body is not None else None,
        ).decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {}

    @staticmethod
    def _quote_path(remote_path: str) -> str:
        return quote(remote_path.lstrip("/"), safe="/")

    def detect_content_prefix(self) -> str:
        """Detect whether the Jupyter Contents root exposes 'content/' as a subdirectory."""
        try:
            listing = self._request_json("GET", "/api/contents", params={"content": "1"})
        except ColabApiError:
            return "content"
        items = listing.get("content")
        if isinstance(items, list):
            for entry in items:
                if (
                    isinstance(entry, dict)
                    and entry.get("type") == "directory"
                    and entry.get("name") == "content"
                ):
                    return "content"
            return ""
        return "content"

    def upload_file(
        self,
        local_path: Path,
        remote_path: str,
        chunk_bytes: int = DEFAULT_UPLOAD_CHUNK_BYTES,
    ) -> None:
        """Upload a local file to the Colab runtime via Jupyter Contents API (chunked when large)."""
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file not found for upload: {local_path}")

        norm_remote = remote_path.lstrip("/")
        quoted = self._quote_path(norm_remote)
        file_name = PurePosixPath(norm_remote).name
        file_size = local_path.stat().st_size

        if file_size <= chunk_bytes:
            encoded = base64.b64encode(local_path.read_bytes()).decode("ascii")
            self._request_json(
                "PUT",
                f"/api/contents/{quoted}",
                body={
                    "name": file_name,
                    "path": norm_remote,
                    "type": "file",
                    "format": "base64",
                    "content": encoded,
                },
            )
            return

        total_chunks = (file_size + chunk_bytes - 1) // chunk_bytes
        with local_path.open("rb") as fh:
            for idx in range(total_chunks):
                raw_chunk = fh.read(chunk_bytes)
                chunk_num = -1 if idx == total_chunks - 1 else idx + 1
                encoded = base64.b64encode(raw_chunk).decode("ascii")
                self._request_json(
                    "PUT",
                    f"/api/contents/{quoted}",
                    body={
                        "name": file_name,
                        "path": norm_remote,
                        "type": "file",
                        "format": "base64",
                        "content": encoded,
                        "chunk": chunk_num,
                    },
                )

    def download_file(self, remote_path: str, local_path: Path) -> Path:
        """Download a remote file via /files/{path}, falling back to /api/contents base64."""
        norm_remote = remote_path.lstrip("/")
        quoted = self._quote_path(norm_remote)
        local_path.parent.mkdir(parents=True, exist_ok=True)

        self.ensure_fresh_connection(force=False)
        for attempt in range(2):
            url = f"{self.proxy_url}/files/{quoted}"
            req = Request(url, method="GET", headers=self._proxy_headers())
            try:
                with urlopen(req, timeout=self.timeout) as resp, local_path.open("wb") as out_fh:
                    shutil.copyfileobj(resp, out_fh)
                return local_path
            except HTTPError as exc:
                status, _ = _parse_http_error(exc)
                if attempt == 0 and status in (401, 403, 404) and self.runtime_name:
                    self.ensure_fresh_connection(force=True)
                    continue
                if status in (403, 404, 405):
                    break
                raise ColabApiError(f"Failed to download '{norm_remote}' (HTTP {status}).", status_code=status) from exc
            except URLError as exc:
                raise ColabApiError(f"Network error downloading '{norm_remote}': {exc}") from exc

        payload = self._request_json(
            "GET",
            f"/api/contents/{quoted}",
            params={"content": "1", "format": "base64"},
        )
        content = payload.get("content")
        if not isinstance(content, str):
            raise ColabApiError(f"Remote file '{norm_remote}' did not return base64 content.")
        local_path.write_bytes(base64.b64decode(content))
        return local_path

    def read_text_file(self, remote_path: str) -> Optional[str]:
        """Read a UTF-8 text file via /api/contents, returning None if not found."""
        quoted = self._quote_path(remote_path)
        try:
            payload = self._request_json(
                "GET",
                f"/api/contents/{quoted}",
                params={"content": "1", "format": "text"},
            )
        except ColabApiError as exc:
            if exc.status_code == 404:
                return None
            raise
        content = payload.get("content")
        if isinstance(content, str):
            if payload.get("format") == "base64":
                return base64.b64decode(content).decode("utf-8", errors="replace")
            return content
        return None

    def read_json_file(self, remote_path: str) -> Optional[Dict[str, Any]]:
        """Read and parse a remote JSON file, returning None if absent or incomplete."""
        text = self.read_text_file(remote_path)
        if text is None or not text.strip():
            return None
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None

    def list_sessions(self) -> List[Dict[str, Any]]:
        """List active Jupyter sessions via GET /api/sessions."""
        raw = self._request_bytes("GET", "/api/sessions").decode("utf-8", errors="replace").strip()
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if not isinstance(parsed, list):
            return []
        return [item for item in parsed if isinstance(item, dict)]

    def list_kernels(self) -> List[Dict[str, Any]]:
        """List active Jupyter kernels via GET /api/kernels."""
        raw = self._request_bytes("GET", "/api/kernels").decode("utf-8", errors="replace").strip()
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if not isinstance(parsed, list):
            return []
        return [item for item in parsed if isinstance(item, dict)]

    def interrupt_kernel(self, kernel_id: str) -> bool:
        """Best-effort interruption of a running Jupyter kernel."""
        cleaned = str(kernel_id or "").strip()
        if not cleaned:
            return False
        try:
            self._request_bytes("POST", f"/api/kernels/{quote(cleaned)}/interrupt")
            return True
        except ColabApiError:
            return False

    def create_session(
        self,
        name: str = "mahjong_cnn_training.ipynb",
        kernel_name: str = "python3",
    ) -> Tuple[str, str]:
        """Create a Jupyter notebook session and return (session_id, kernel_id)."""
        payload = self._request_json(
            "POST",
            "/api/sessions",
            body={
                "name": name,
                "path": name,
                "type": "notebook",
                "kernel": {"name": kernel_name},
            },
        )
        session_id = str(payload.get("id") or "")
        kernel_id = str((payload.get("kernel") or {}).get("id") or "")
        if not session_id or not kernel_id:
            raise ColabApiError(f"Failed to create Jupyter session: unexpected response {payload}")
        return session_id, kernel_id

    def delete_session(self, session_id: str) -> None:
        """Best-effort deletion of a Jupyter session."""
        if not session_id:
            return
        try:
            self._request_bytes("DELETE", f"/api/sessions/{quote(session_id)}")
        except ColabApiError:
            pass

    def _ws_channels_url(self, kernel_id: str, session_id: str) -> str:
        parsed = urlparse(self.proxy_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        base_path = parsed.path.rstrip("/")
        query = urlencode({"session_id": session_id})
        return f"{ws_scheme}://{parsed.netloc}{base_path}/api/kernels/{quote(kernel_id)}/channels?{query}"

    def execute_code(
        self,
        kernel_id: str,
        session_id: str,
        code: str,
        timeout: float = 7200.0,
        *,
        cancel_event: Optional[threading.Event] = None,
        output_callback: Optional[Callable[[str, str], None]] = None,
        quiet: bool = False,
    ) -> None:
        """Execute Python code on a remote Colab kernel via Jupyter WebSocket channels."""
        if cancel_event is not None and cancel_event.is_set():
            raise ExecutionCancelledError("Remote execution cancelled by local request.")

        self.ensure_fresh_connection(force=False)
        ws_url = self._ws_channels_url(kernel_id, session_id)
        ws = _SimpleWebSocket(
            ws_url,
            headers={
                "X-Colab-Runtime-Proxy-Token": self.proxy_token,
                "X-Colab-Client-Agent": COLAB_CLIENT_AGENT,
            },
            timeout=30.0,
        )
        msg_id = str(uuid.uuid4())
        request_msg = {
            "header": {
                "msg_id": msg_id,
                "username": "colab",
                "session": session_id,
                "date": datetime.now(timezone.utc).isoformat(),
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": False,
                "stop_on_error": True,
            },
            "channel": "shell",
        }

        got_reply = False
        got_idle = False
        deadline = time.monotonic() + timeout

        try:
            if cancel_event is not None and cancel_event.is_set():
                raise ExecutionCancelledError("Remote execution cancelled by local request.")
            ws.send_text(json.dumps(request_msg))
            while not (got_reply and got_idle):
                if cancel_event is not None and cancel_event.is_set():
                    raise ExecutionCancelledError("Remote execution cancelled by local request.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ColabApiError(f"Remote execution timed out after {timeout:.0f}s.")
                recv_timeout = min(0.5, remaining) if cancel_event is not None else min(30.0, remaining)
                try:
                    raw_msg = ws.recv_text(timeout=recv_timeout)
                except (socket.timeout, TimeoutError):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ExecutionCancelledError("Remote execution cancelled by local request.")
                    continue
                except (ConnectionError, ssl.SSLError, OSError) as exc:
                    if cancel_event is not None and cancel_event.is_set():
                        raise ExecutionCancelledError("Remote execution cancelled by local request.") from exc
                    raise _WebSocketDisconnectedError(
                        f"Kernel WebSocket connection dropped before execution completed: {exc}"
                    ) from exc

                if raw_msg is None:
                    if cancel_event is not None and cancel_event.is_set():
                        raise ExecutionCancelledError("Remote execution cancelled by local request.")
                    raise _WebSocketDisconnectedError(
                        "Kernel WebSocket disconnected before execution completed."
                    )

                if cancel_event is not None and cancel_event.is_set():
                    raise ExecutionCancelledError("Remote execution cancelled by local request.")

                try:
                    msg = json.loads(raw_msg)
                except json.JSONDecodeError:
                    continue

                if (msg.get("parent_header") or {}).get("msg_id") != msg_id:
                    continue

                msg_type = msg.get("msg_type") or (msg.get("header") or {}).get("msg_type")
                content = msg.get("content") or {}

                if msg_type == "stream":
                    text = str(content.get("text") or "")
                    stream_name = str(content.get("name") or "stdout")
                    if output_callback is not None:
                        output_callback(stream_name, text)
                    elif not quiet:
                        target = sys.stderr if stream_name == "stderr" else sys.stdout
                        target.write(text)
                        target.flush()
                elif msg_type == "error":
                    tb_lines = content.get("traceback") or []
                    if tb_lines:
                        tb_text = "\n".join(str(line) for line in tb_lines) + "\n"
                        if output_callback is not None:
                            output_callback("stderr", tb_text)
                        elif not quiet:
                            sys.stderr.write(tb_text)
                            sys.stderr.flush()
                    ename = content.get("ename", "ExecutionError")
                    evalue = content.get("evalue", "Remote kernel error")
                    raise ColabApiError(f"Remote kernel error ({ename}): {evalue}")
                elif msg_type == "execute_reply":
                    got_reply = True
                    if content.get("status") == "error":
                        ename = content.get("ename", "ExecutionError")
                        evalue = content.get("evalue", "Remote execution failed")
                        raise ColabApiError(f"Remote execution failed ({ename}): {evalue}")
                elif msg_type == "status":
                    if content.get("execution_state") == "idle":
                        got_idle = True
        finally:
            ws.close()


def build_remote_training_script(
    config_path: Optional[str],
    stage: str,
    run_remote_tests: bool = False,
    drive_mount_method: str = "none",
    rclone_remote: str = DEFAULT_RCLONE_REMOTE,
    drive_data_dir: str = DEFAULT_DRIVE_DATA_DIR,
    drive_project_dir: str = DEFAULT_DRIVE_PROJECT_DIR,
    runtime_variant: str = "GPU",
) -> str:
    """Generate the self-contained Python script executed inside the Colab kernel."""
    if not run_remote_tests and not (config_path and str(config_path).strip()):
        raise ValueError("config_path is required when run_remote_tests is False.")
    normalized_stage = format_training_stages(stage)
    norm_mount = normalize_drive_mount_method(drive_mount_method)
    norm_remote = normalize_rclone_remote(rclone_remote) if norm_mount == "rclone" else str(rclone_remote).strip().rstrip(":")
    norm_config = str(config_path).strip() if config_path else ""
    norm_variant = str(runtime_variant or "GPU").strip().upper()
    if norm_variant.startswith("VARIANT_"):
        norm_variant = norm_variant[len("VARIANT_") :]
    return f'''
import configparser
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path, PurePosixPath

TRAIN_CONFIG = {norm_config!r}
STAGE = {normalized_stage!r}
RUNTIME_VARIANT = {norm_variant!r}
RUN_REMOTE_TESTS = {bool(run_remote_tests)!r}
DRIVE_MOUNT_METHOD = {norm_mount!r}
RCLONE_REMOTE = {norm_remote!r}
DRIVE_DATA_DIR = {str(drive_data_dir).strip()!r}
DRIVE_PROJECT_DIR = {str(drive_project_dir).strip()!r}
IMAGE_EXTENSIONS = {{".png", ".jpg", ".jpeg", ".bmp", ".webp"}}

ROOT_DIR = Path("/content") if Path("/content").is_dir() else Path.cwd()
BUNDLE_CANDIDATES = []
for _cand in (
    ROOT_DIR / "mahjong_cnn_bundle.zip",
    Path("/content/mahjong_cnn_bundle.zip"),
    Path.cwd() / "mahjong_cnn_bundle.zip",
):
    if _cand not in BUNDLE_CANDIDATES:
        BUNDLE_CANDIDATES.append(_cand)

LOCAL_DATASET_ZIP_CANDIDATES = []
for _cand in (
    ROOT_DIR / "data_set.zip",
    Path("/content/data_set.zip"),
    Path.cwd() / "data_set.zip",
):
    if _cand not in LOCAL_DATASET_ZIP_CANDIDATES:
        LOCAL_DATASET_ZIP_CANDIDATES.append(_cand)

STAGED_DATASET_ZIP = ROOT_DIR / "data_set.zip"
RCLONE_CONF_CANDIDATES = [
    ROOT_DIR / "rclone.conf",
    Path("/content/rclone.conf"),
    Path.home() / ".config" / "rclone" / "rclone.conf",
]
WORK_DIR = ROOT_DIR / "mahjong_cnn_work"
OUTPUT_ZIP = ROOT_DIR / "mahjong_cnn_outputs.zip"
LOG_PATH = WORK_DIR / "train.log"
STATUS_PATH = WORK_DIR / "train_status.json"
DRIVE_MOUNT_ROOT = Path("/content/drive")
MYDRIVE_ROOT = DRIVE_MOUNT_ROOT / "MyDrive"
_mounted_rclone_here = False
_rclone_mount_proc = None
_staged_rclone_conf = None
_pulled_drive_dataset_zip = None


def _write_status(done: bool, returncode: int, message: str = "") -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(
        json.dumps(
            {{"done": done, "returncode": returncode, "message": message}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _run_and_log(cmd, log_fh) -> int:
    env = {{**os.environ, "PYTHONUNBUFFERED": "1"}}
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        log_fh.write(line)
        log_fh.flush()
    return int(proc.wait())


def _count_dataset_files(root: Path) -> int:
    if not root.is_dir():
        return 0
    excluded_dirs = {{"__MACOSX", "__pycache__", ".git"}}
    excluded_files = {{".gitkeep", ".DS_Store", "Thumbs.db", "desktop.ini"}}
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in excluded_dirs]
        cur = Path(dirpath)
        for fname in filenames:
            if fname in excluded_files or fname.startswith("._"):
                continue
            if (cur / fname).is_file():
                total += 1
    return total


def _count_dataset_stats(root: Path):
    if not root.is_dir():
        return 0, 0
    scan_root = root / "tile" if (root / "tile").is_dir() else root
    img_count = 0
    classes = set()
    for p in scan_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            rel_parts = p.relative_to(scan_root).parts
            if len(rel_parts) >= 2 and rel_parts[0] != "table":
                img_count += 1
                classes.add(rel_parts[0])
    return img_count, len(classes)


def _count_dataset_images(root: Path) -> int:
    return _count_dataset_stats(root)[0]


def _resolve_drive_path(raw_path: str) -> Path:
    cleaned = str(raw_path).strip()
    if cleaned.startswith("/"):
        return Path(cleaned)
    return MYDRIVE_ROOT / cleaned.lstrip("/")


def _safe_extract_bundle_zip(zip_path: Path, dest_dir: Path) -> int:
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
                raise ValueError(f"Archive member escapes work directory: {{info.filename}}") from exc
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fh, dest_path.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)
            extracted += 1
    return extracted


def _extract_dataset_zip(zip_path: Path, dest_dir: Path) -> int:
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
            if parts[0] == "__MACOSX":
                continue
            if len(parts) >= 2 and parts[0] == "vision_training" and parts[1] == "data_set":
                rel_parts = parts[2:]
            elif len(parts) >= 1 and parts[0] == "data_set":
                rel_parts = parts[1:]
            else:
                rel_parts = parts
            if not rel_parts:
                continue
            dest_path = (resolved_root / Path(*rel_parts)).resolve()
            try:
                dest_path.relative_to(resolved_root)
            except ValueError as exc:
                raise ValueError(f"Archive member escapes dataset directory: {{info.filename}}") from exc
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fh, dest_path.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)
            extracted += 1
    return extracted


def _build_drive_dataset_zip_candidates(drive_project_path: Path, drive_data_path: Path):
    candidates = [drive_project_path / "data_set.zip"]
    is_zip_path = drive_data_path.suffix.lower() == ".zip"
    if is_zip_path:
        candidates.append(drive_data_path)
    else:
        if drive_data_path.name:
            candidates.append(drive_data_path.with_name(drive_data_path.name + ".zip"))
        candidates.append(drive_data_path / "data_set.zip")
    deduped = []
    for cand in candidates:
        if cand not in deduped:
            deduped.append(cand)
    return deduped


def _build_drive_dataset_dir_candidates(drive_project_path: Path, drive_data_path: Path):
    candidates = []
    if drive_data_path.suffix.lower() != ".zip":
        candidates.append(drive_data_path)
    candidates.append(drive_project_path / "data_set")
    deduped = []
    for cand in candidates:
        if cand not in deduped:
            deduped.append(cand)
    return deduped


def _mount_google_drive(_log, log_fh):
    global _mounted_rclone_here, _rclone_mount_proc, _staged_rclone_conf
    if DRIVE_MOUNT_METHOD == "none":
        return None
    if DRIVE_MOUNT_METHOD == "drive_mount":
        if not MYDRIVE_ROOT.exists():
            from google.colab import drive

            _log("[drive.mount] Mounting Google Drive at /content/drive...")
            drive.mount(str(DRIVE_MOUNT_ROOT))
        return None

    # rclone mount mode
    if not shutil.which("rclone"):
        _log("[rclone] Installing rclone...")
        rc_apt = _run_and_log(
            ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rclone"],
            log_fh,
        )
        if rc_apt != 0 or not shutil.which("rclone"):
            rc_sh = _run_and_log(["bash", "-lc", "curl -fsSL https://rclone.org/install.sh | bash"], log_fh)
            if rc_sh != 0 or not shutil.which("rclone"):
                raise RuntimeError("Failed to install rclone in Colab runtime.")

    src_cfg = next((p for p in RCLONE_CONF_CANDIDATES if p.is_file()), None)
    if src_cfg is None:
        raise FileNotFoundError("rclone.conf not found in Colab runtime.")

    dest_cfg = Path.home() / ".config" / "rclone" / "rclone.conf"
    dest_cfg.parent.mkdir(parents=True, exist_ok=True)
    if src_cfg.resolve() != dest_cfg.resolve():
        shutil.copy2(src_cfg, dest_cfg)
        _staged_rclone_conf = dest_cfg
    os.chmod(dest_cfg, 0o600)

    parser = configparser.RawConfigParser()
    parser.read(dest_cfg, encoding="utf-8")
    if not parser.has_section(RCLONE_REMOTE):
        raise KeyError(f"rclone remote [{{RCLONE_REMOTE}}] missing from {{dest_cfg}}")

    if MYDRIVE_ROOT.exists() and os.path.ismount(str(MYDRIVE_ROOT)):
        _log(f"[rclone] Reusing existing mount at {{MYDRIVE_ROOT}}")
        return dest_cfg

    if os.path.ismount(str(MYDRIVE_ROOT)):
        subprocess.run(["fusermount", "-uz", str(MYDRIVE_ROOT)], check=False)
    MYDRIVE_ROOT.mkdir(parents=True, exist_ok=True)

    rclone_log = WORK_DIR / "rclone_mount.log"
    mount_cmd = [
        "rclone",
        "mount",
        f"{{RCLONE_REMOTE}}:",
        str(MYDRIVE_ROOT),
        "--config",
        str(dest_cfg),
        "--vfs-cache-mode",
        "writes",
        "--vfs-read-chunk-size",
        "64M",
        "--dir-cache-time",
        "30s",
        "--log-file",
        str(rclone_log),
        "--log-level",
        "INFO",
    ]
    _log(f"[rclone] Mounting {{RCLONE_REMOTE}}: -> {{MYDRIVE_ROOT}}...")
    mount_proc = subprocess.Popen(
        mount_cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    for _ in range(40):
        if mount_proc.poll() is not None:
            tail = rclone_log.read_text(encoding="utf-8", errors="replace")[-1500:] if rclone_log.is_file() else ""
            raise RuntimeError(f"rclone mount failed (rc={{mount_proc.returncode}}):\\n{{tail}}")
        if os.path.ismount(str(MYDRIVE_ROOT)):
            try:
                os.listdir(MYDRIVE_ROOT)
                _mounted_rclone_here = True
                _rclone_mount_proc = mount_proc
                _log(f"[rclone] Mounted {{RCLONE_REMOTE}}: at {{MYDRIVE_ROOT}}")
                return dest_cfg
            except OSError:
                pass
        time.sleep(0.5)
    if mount_proc.poll() is None:
        mount_proc.terminate()
    tail = rclone_log.read_text(encoding="utf-8", errors="replace")[-1500:] if rclone_log.is_file() else ""
    raise RuntimeError(f"Timed out waiting for rclone mount at {{MYDRIVE_ROOT}}.\\n{{tail}}")


def _prepare_dataset(rclone_cfg, _log, log_fh) -> None:
    global _pulled_drive_dataset_zip
    local_data_dir = WORK_DIR / "vision_training" / "data_set"

    # 1) Already populated inside WORK_DIR/vision_training/data_set
    total_files = _count_dataset_files(local_data_dir)
    img_count, cls_count = _count_dataset_stats(local_data_dir)
    if total_files > 0:
        _log(
            f"Using existing dataset in {{local_data_dir}}: "
            f"{{total_files}} files ({{img_count}} dataset images across {{cls_count}} classes)."
        )
        return

    # 2) Local uploaded /content/data_set.zip (e.g. --drive-mount-method none)
    for local_zip in LOCAL_DATASET_ZIP_CANDIDATES:
        if local_zip.is_file():
            _log(f"Found local dataset zip: {{local_zip}}; extracting -> {{local_data_dir}}")
            _extract_dataset_zip(local_zip, local_data_dir)
            total_files = _count_dataset_files(local_data_dir)
            img_count, cls_count = _count_dataset_stats(local_data_dir)
            _log(
                f"Extracted {{total_files}} dataset files ({{img_count}} dataset images across {{cls_count}} classes) "
                f"from {{local_zip}} -> {{local_data_dir}}"
            )
            if total_files > 0:
                return
            _log(f"Warning: {{local_zip}} contained 0 dataset files; continuing search.")

    drive_zip_candidates = []
    drive_dir_candidates = []
    if DRIVE_MOUNT_METHOD != "none":
        drive_project_path = _resolve_drive_path(DRIVE_PROJECT_DIR)
        drive_data_path = _resolve_drive_path(DRIVE_DATA_DIR)
        drive_zip_candidates = _build_drive_dataset_zip_candidates(drive_project_path, drive_data_path)
        drive_dir_candidates = _build_drive_dataset_dir_candidates(drive_project_path, drive_data_path)

        # 3) Mounted Drive data_set.zip candidates BEFORE unpacked Drive directories
        for drive_zip in drive_zip_candidates:
            if not drive_zip.is_file():
                continue
            _log(f"Found Google Drive dataset zip: {{drive_zip}}")
            extract_src = drive_zip
            pulled_fast = False
            if DRIVE_MOUNT_METHOD == "rclone" and rclone_cfg is not None:
                try:
                    rel_drive = drive_zip.relative_to(MYDRIVE_ROOT).as_posix()
                    _log(
                        f"Pulling dataset zip via rclone copyto: "
                        f"{{RCLONE_REMOTE}}:{{rel_drive}} -> {{STAGED_DATASET_ZIP}}"
                    )
                    rc_pull = _run_and_log(
                        [
                            "rclone",
                            "copyto",
                            f"{{RCLONE_REMOTE}}:{{rel_drive}}",
                            str(STAGED_DATASET_ZIP),
                            "--config",
                            str(rclone_cfg),
                            "--stats",
                            "5s",
                            "--stats-one-line",
                        ],
                        log_fh,
                    )
                    if rc_pull == 0 and STAGED_DATASET_ZIP.is_file():
                        pulled_fast = True
                        extract_src = STAGED_DATASET_ZIP
                        _pulled_drive_dataset_zip = STAGED_DATASET_ZIP
                    else:
                        _log(f"[rclone] copyto returned rc={{rc_pull}}; falling back to direct copy/read.")
                except ValueError:
                    pulled_fast = False
            if not pulled_fast:
                try:
                    _log(f"Copying Google Drive dataset zip: {{drive_zip}} -> {{STAGED_DATASET_ZIP}}")
                    shutil.copy2(drive_zip, STAGED_DATASET_ZIP)
                    extract_src = STAGED_DATASET_ZIP
                    _pulled_drive_dataset_zip = STAGED_DATASET_ZIP
                except OSError as exc:
                    _log(f"Local copy of {{drive_zip}} skipped ({{exc}}); reading zip directly.")
                    extract_src = drive_zip

            _extract_dataset_zip(extract_src, local_data_dir)
            total_files = _count_dataset_files(local_data_dir)
            img_count, cls_count = _count_dataset_stats(local_data_dir)
            _log(
                f"Extracted {{total_files}} dataset files ({{img_count}} dataset images across {{cls_count}} classes) "
                f"from {{drive_zip}} -> {{local_data_dir}}"
            )
            if total_files > 0:
                return
            _log(f"Warning: {{drive_zip}} contained 0 dataset files; checking remaining candidates.")

        # 4) Fallback to unpacked Drive directory candidates
        src_dir = next((p for p in drive_dir_candidates if _count_dataset_files(p) > 0), None)
        if src_dir is not None:
            _log(f"Syncing unpacked dataset from Google Drive: {{src_dir}} -> {{local_data_dir}}")
            local_data_dir.mkdir(parents=True, exist_ok=True)
            copied_fast = False
            if DRIVE_MOUNT_METHOD == "rclone" and rclone_cfg is not None:
                try:
                    rel_drive = src_dir.relative_to(MYDRIVE_ROOT).as_posix()
                    rc_copy = _run_and_log(
                        [
                            "rclone",
                            "copy",
                            f"{{RCLONE_REMOTE}}:{{rel_drive}}",
                            str(local_data_dir),
                            "--config",
                            str(rclone_cfg),
                            "--transfers",
                            "16",
                            "--checkers",
                            "16",
                            "--stats",
                            "5s",
                            "--stats-one-line",
                        ],
                        log_fh,
                    )
                    copied_fast = (rc_copy == 0)
                except ValueError:
                    copied_fast = False
            if not copied_fast:
                shutil.copytree(src_dir, local_data_dir, dirs_exist_ok=True)
            total_files = _count_dataset_files(local_data_dir)
            img_count, cls_count = _count_dataset_stats(local_data_dir)
            _log(
                f"Synced {{total_files}} dataset files ({{img_count}} dataset images across {{cls_count}} classes) "
                f"from {{src_dir}} -> {{local_data_dir}}"
            )
            if total_files > 0:
                return

    raise FileNotFoundError(
        "No dataset files found. Checked:\\n"
        f"  - extracted dataset dir: {{local_data_dir}}\\n"
        f"  - local dataset zips: {{', '.join(str(p) for p in LOCAL_DATASET_ZIP_CANDIDATES)}}\\n"
        f"  - Drive dataset zips: {{', '.join(str(p) for p in drive_zip_candidates) if drive_zip_candidates else '(Drive mount disabled)'}}\\n"
        f"  - Drive dataset dirs: {{', '.join(str(p) for p in drive_dir_candidates) if drive_dir_candidates else '(Drive mount disabled)'}}"
    )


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


try:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    _write_status(False, 0, "initializing")

    with LOG_PATH.open("w", encoding="utf-8") as log_fh:
        def _log(msg: str) -> None:
            print(msg, flush=True)
            log_fh.write(msg + "\\n")
            log_fh.flush()

        def _probe_tpu_backend(_log_fn=None):
            import textwrap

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
            if _log_fn is not None and proc.stderr.strip():
                _log_fn("TPU probe stderr: " + proc.stderr.strip()[-500:])
            return None, None

        _log(f"Configuration: TRAIN_CONFIG={{TRAIN_CONFIG}}, STAGE={{STAGE}}, RUNTIME_VARIANT={{RUNTIME_VARIANT}}, DRIVE_MOUNT_METHOD={{DRIVE_MOUNT_METHOD}}, RUN_REMOTE_TESTS={{RUN_REMOTE_TESTS}}")
        has_gpu = bool(shutil.which("nvidia-smi"))
        has_tpu_hw = _detect_tpu_hardware()
        is_tpu_runtime = (RUNTIME_VARIANT == "TPU") or (has_tpu_hw and not has_gpu)
        if has_gpu:
            smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
            if smi.stdout:
                _log(smi.stdout.rstrip())
        elif is_tpu_runtime:
            os.environ.setdefault("PJRT_DEVICE", "TPU")
            _log(f"TPU runtime detected (RUNTIME_VARIANT={{RUNTIME_VARIANT}}, PJRT_DEVICE={{os.environ.get('PJRT_DEVICE')}}).")
        else:
            _log("No GPU or TPU detected (CPU runtime).")

        import torch
        _log(f"PyTorch: {{torch.__version__}}, CUDA available: {{torch.cuda.is_available()}}")
        if torch.cuda.is_available():
            _log(f"Device: {{torch.cuda.get_device_name(0)}}")
        elif is_tpu_runtime:
            _tpu_backend, _tpu_dev = _probe_tpu_backend(_log)
            if _tpu_backend is None:
                _log("No PyTorch TPU backend preinstalled; attempting 'pip install -q torch_tpu'...")
                rc_tpu = _run_and_log(
                    [sys.executable, "-m", "pip", "install", "-q", "torch_tpu"],
                    log_fh,
                )
                if rc_tpu == 0:
                    _tpu_backend, _tpu_dev = _probe_tpu_backend(_log)
            if _tpu_backend is None:
                _log("torch_tpu unavailable; attempting 'pip install -q torch_xla[tpu]'...")
                rc_xla = _run_and_log(
                    [sys.executable, "-m", "pip", "install", "-q", "torch_xla[tpu]"],
                    log_fh,
                )
                if rc_xla == 0:
                    _tpu_backend, _tpu_dev = _probe_tpu_backend(_log)
            if _tpu_backend is None:
                raise RuntimeError(
                    "TPU runtime provisioned, but neither 'torch_tpu' nor 'torch_xla' could initialize a TPU device. "
                    "Aborting instead of silently training on CPU."
                )
            _log(f"TPU backend ready: {{_tpu_backend}} (device={{_tpu_dev}})")

        _required_pkgs = (
            ("numpy", "numpy"),
            ("cv2", "opencv-python-headless"),
            ("matplotlib", "matplotlib"),
            ("onnx", "onnx"),
        )
        _missing_pip_pkgs = []
        for _mod_name, _pip_name in _required_pkgs:
            try:
                importlib.import_module(_mod_name)
            except Exception:
                _missing_pip_pkgs.append(_pip_name)
        if _missing_pip_pkgs:
            _log("Installing missing Python packages: " + ", ".join(_missing_pip_pkgs))
            rc_deps = _run_and_log(
                [sys.executable, "-m", "pip", "install", "-q", *_missing_pip_pkgs],
                log_fh,
            )
            if rc_deps != 0:
                raise RuntimeError(
                    f"pip install {{' '.join(_missing_pip_pkgs)}} failed with exit code {{rc_deps}}"
                )

        bundle_path = next((p for p in BUNDLE_CANDIDATES if p.is_file()), None)
        if bundle_path is None:
            raise FileNotFoundError("mahjong_cnn_bundle.zip not found in /content or CWD.")

        _log(f"Extracting {{bundle_path}} -> {{WORK_DIR}}")
        _safe_extract_bundle_zip(bundle_path, WORK_DIR)

        rclone_cfg = _mount_google_drive(_log, log_fh)
        _prepare_dataset(rclone_cfg, _log, log_fh)

        os.chdir(WORK_DIR)
        if str(WORK_DIR) not in sys.path:
            sys.path.insert(0, str(WORK_DIR))

        if RUN_REMOTE_TESTS:
            _log("Running vision_training/test/test_cnn_pipeline.py...")
            rc_test = _run_and_log(
                [sys.executable, "-u", "-m", "unittest", "-v", "vision_training/test/test_cnn_pipeline.py"],
                log_fh,
            )
            if rc_test != 0:
                raise RuntimeError(f"vision_training/test/test_cnn_pipeline.py failed with exit code {{rc_test}}")
            _log("Remote tests passed; exiting without starting training.")
            _write_status(True, 0, "tests_ok")
        else:
            cmd = [
                sys.executable,
                "-u",
                "vision_training/train_cnn.py",
                "--config",
                TRAIN_CONFIG,
                "--stage",
                STAGE,
                "--data-dir",
                "vision_training/data_set",
                "--output-dir",
                "vision_training/outputs",
            ]
            if is_tpu_runtime:
                cmd.extend(["--device", "tpu"])

            _log("Running: " + " ".join(cmd))
            rc_train = _run_and_log(cmd, log_fh)
            if rc_train != 0:
                raise RuntimeError(f"train_cnn.py failed with exit code {{rc_train}}")

            output_dir = WORK_DIR / "vision_training" / "outputs"
            if OUTPUT_ZIP.exists():
                OUTPUT_ZIP.unlink()
            with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                if output_dir.exists():
                    for file_path in sorted(output_dir.rglob("*")):
                        if file_path.is_file():
                            arcname = file_path.relative_to(output_dir.parent).as_posix()
                            zf.write(file_path, arcname=arcname)
            _log(f"Packaged outputs -> {{OUTPUT_ZIP}}")
            _write_status(True, 0, "ok")
except Exception as exc:
    tb = traceback.format_exc()
    print(tb, file=sys.stderr, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as log_fh:
        log_fh.write(tb + "\\n")
    _write_status(True, 1, str(exc))
    raise
finally:
    if _mounted_rclone_here and os.path.ismount(str(MYDRIVE_ROOT)):
        subprocess.run(["fusermount", "-uz", str(MYDRIVE_ROOT)], check=False)
    if _rclone_mount_proc is not None and _rclone_mount_proc.poll() is None:
        _rclone_mount_proc.terminate()
        try:
            _rclone_mount_proc.wait(timeout=5)
        except Exception:
            _rclone_mount_proc.kill()
    if _pulled_drive_dataset_zip is not None and _pulled_drive_dataset_zip.is_file():
        try:
            _pulled_drive_dataset_zip.unlink()
        except OSError:
            pass
    for _cfg_p in (ROOT_DIR / "rclone.conf", Path("/content/rclone.conf"), _staged_rclone_conf):
        if _cfg_p is not None and _cfg_p.is_file():
            try:
                _cfg_p.unlink()
            except OSError:
                pass
'''.strip()


def _join_remote_path(prefix: str, rel_path: str) -> str:
    clean_rel = rel_path.lstrip("/")
    clean_prefix = prefix.strip("/")
    return f"{clean_prefix}/{clean_rel}" if clean_prefix else clean_rel


def _poll_remote_training_completion(
    jupyter: ColabJupyterClient,
    status_remote_path: str,
    log_remote_path: str,
    timeout: float,
    poll_interval: float = 5.0,
) -> None:
    """Fallback polling loop over Jupyter Contents API if WebSocket drops mid-training."""
    deadline = time.monotonic() + timeout
    printed_len = 0

    while True:
        log_text = jupyter.read_text_file(log_remote_path)
        if log_text and len(log_text) > printed_len:
            sys.stdout.write(log_text[printed_len:])
            sys.stdout.flush()
            printed_len = len(log_text)

        status_data = jupyter.read_json_file(status_remote_path)
        if status_data and status_data.get("done"):
            rc = int(status_data.get("returncode", 1))
            if rc != 0:
                msg = status_data.get("message") or f"exit code {rc}"
                raise ColabApiError(f"Remote training failed: {msg}")
            return

        if time.monotonic() > deadline:
            raise ColabApiError(f"Timed out waiting for remote training completion after {timeout:.0f}s.")

        time.sleep(min(poll_interval, max(0.5, deadline - time.monotonic())))


def print_runtime_specs(specs: List[Dict[str, Any]]) -> None:
    """Print available Colab runtime specifications returned by /v1beta/runtimespecs."""
    if not specs:
        print("No Colab runtime specifications returned.")
        return
    print("Available Google Colab Runtime Specs:")
    for spec in specs:
        key = spec.get("key") or {}
        eligible = bool(spec.get("eligible", False))
        print(
            f"  - variant={key.get('variant', '?'):<12} "
            f"accelerator={key.get('accelerator', '?'):<8} "
            f"shape={key.get('shape', '?'):<18} "
            f"eligible={eligible}"
        )


def _create_rest_client(
    *,
    access_token: Optional[str] = None,
    token_file: Optional[Path] = None,
    quota_project: Optional[str] = None,
    api_base_url: str = COLAB_API_BASE,
) -> ColabRestClient:
    """Create an authenticated ColabRestClient resolving credentials and quota project."""
    token = resolve_colab_access_token(access_token=access_token, token_file=token_file)
    resolved_quota_project = resolve_colab_quota_project(
        quota_project=quota_project,
        token_file=token_file,
    )
    refresher: Optional[Callable[[], str]] = None
    if not (access_token and access_token.strip()):
        refresher = lambda: resolve_colab_access_token(access_token=None, token_file=token_file)
    return ColabRestClient(
        access_token=token,
        base_url=api_base_url,
        quota_project=resolved_quota_project,
        token_refresher=refresher,
    )


def provision_runtime_with_wait(
    rest_client: ColabRestClient,
    spec_key: Dict[str, str],
    *,
    runtime_id: Optional[str] = None,
    wait_timeout: float = 300.0,
    wait_interval: float = DEFAULT_ACCELERATOR_WAIT_INTERVAL,
    wait_retries: int = DEFAULT_ACCELERATOR_WAIT_RETRIES,
    sleep_fn: Optional[Callable[[float], None]] = None,
    on_attempt: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """Provision a Colab runtime, waiting and retrying if the requested accelerator is unavailable or times out."""
    if isinstance(wait_retries, bool) or not isinstance(wait_retries, int) or wait_retries < 0:
        raise ValueError(f"wait_retries must be a non-negative integer, got: {wait_retries!r}")
    if isinstance(wait_interval, bool) or not math.isfinite(wait_interval) or wait_interval < 0:
        raise ValueError(f"wait_interval must be a finite non-negative number, got: {wait_interval!r}")

    sleep = time.sleep if sleep_fn is None else sleep_fn
    variant = spec_key.get("variant")
    accel = spec_key.get("accelerator")
    shape = spec_key.get("shape")
    interval_display = f"{wait_interval:g}"
    total_attempts = wait_retries + 1

    for retry_idx in range(total_attempts):
        attempt = retry_idx + 1
        if on_attempt is not None:
            on_attempt(attempt, total_attempts)
        if retry_idx == 0:
            print(
                f"Provisioning Colab runtime ({variant} / {accel} / {shape})...",
                flush=True,
            )
        else:
            print(
                f"[Retry {retry_idx}/{wait_retries}] Provisioning Colab runtime ({variant} / {accel} / {shape})...",
                flush=True,
            )
        try:
            return rest_client.create_runtime(
                spec_key,
                runtime_id=runtime_id,
                wait_timeout=wait_timeout,
            )
        except ColabApiError as exc:
            if not is_retryable_provisioning_error(exc) or retry_idx >= wait_retries:
                raise
            print(
                f"[Wait {retry_idx + 1}/{wait_retries}] Accelerator {accel} unavailable or timed out "
                f"({exc}). Waiting {interval_display}s before retrying...",
                flush=True,
            )
            if wait_interval > 0:
                sleep(wait_interval)

    raise AssertionError("Unreachable: provision_runtime_with_wait loop exited without return or raise")


def _iter_runtime_spec_dicts(runtime: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return candidate dicts that may hold runtime spec metadata in priority order."""
    if not isinstance(runtime, dict):
        return []
    candidates: List[Dict[str, Any]] = []
    for container_key in ("runtimeSpec", "spec", "key"):
        sub = runtime.get(container_key)
        if isinstance(sub, dict):
            nested_key = sub.get("key")
            if isinstance(nested_key, dict):
                candidates.append(nested_key)
            candidates.append(sub)
    candidates.append(runtime)
    return candidates


def _extract_runtime_accelerator(runtime: Dict[str, Any]) -> str:
    """Extract normalized uppercase accelerator name (e.g. 'T4', 'V5E1', 'NONE') from a runtime dict."""
    for spec in _iter_runtime_spec_dicts(runtime):
        for field in ("accelerator", "acceleratorType"):
            val = str(spec.get(field) or "").strip().upper()
            if val and val != "ACCELERATOR_UNSPECIFIED":
                return val
    return ""


def _extract_runtime_variant(runtime: Dict[str, Any]) -> str:
    """Extract normalized runtime variant ('GPU', 'TPU', 'CPU') from a Colab runtime payload."""
    for spec in _iter_runtime_spec_dicts(runtime):
        raw_var = str(spec.get("variant") or "").strip().upper()
        if raw_var.startswith("VARIANT_"):
            raw_var = raw_var[len("VARIANT_") :]
        if raw_var and raw_var != "UNSPECIFIED":
            return raw_var

    accel = _extract_runtime_accelerator(runtime)
    if accel:
        if accel == "NONE":
            return "CPU"
        if (
            accel in _KNOWN_TPU_ACCELERATORS
            or accel.startswith("TPU")
            or bool(re.match(r"^V\d+[A-Z_-]", accel))
        ):
            return "TPU"
        return "GPU"
    return "GPU"


def _has_runtime_spec_metadata(runtime: Dict[str, Any]) -> bool:
    """Return True if runtime contains explicit accelerator or non-unspecified variant metadata."""
    if _extract_runtime_accelerator(runtime):
        return True
    for spec in _iter_runtime_spec_dicts(runtime):
        raw_var = str(spec.get("variant") or "").strip().upper()
        if raw_var and raw_var not in ("UNSPECIFIED", "VARIANT_UNSPECIFIED"):
            return True
    return False


def _merge_runtime_metadata(
    primary: Dict[str, Any],
    fallback: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Preserve fallback spec metadata only when the primary runtime payload omits it."""
    merged = dict(primary)
    if isinstance(fallback, dict) and not _has_runtime_spec_metadata(merged):
        for key in ("runtimeSpec", "spec", "key", "variant", "accelerator", "acceleratorType", "shape"):
            if not merged.get(key) and fallback.get(key):
                merged[key] = fallback[key]
    return merged


def _format_runtime_candidate(runtime: Dict[str, Any]) -> str:
    """Format a runtime dict concisely as '<name> (accelerator=<X>, variant=<Y>)' for error messages."""
    name = str(runtime.get("name") or "").strip()
    if not name:
        raw_id = str(runtime.get("runtime_id") or runtime.get("runtimeId") or "").strip()
        name = ColabRestClient._normalize_runtime_name(raw_id) if raw_id else "<unnamed>"
    accel = _extract_runtime_accelerator(runtime) or "UNKNOWN"
    variant = _extract_runtime_variant(runtime)
    return f"{name} (accelerator={accel}, variant={variant})"


def _validate_resolved_runtime(runtime: Any, requested_ref: str) -> Dict[str, Any]:
    """Validate that a resolved runtime payload contains non-empty name and connectionInfo."""
    if not isinstance(runtime, dict):
        raise ColabApiError(
            f"Colab API returned unexpected runtime payload for '{requested_ref}': {runtime!r}"
        )
    name = str(runtime.get("name") or "").strip()
    if not name:
        raise ColabApiError(
            f"Resolved Colab runtime for '{requested_ref}' is missing required 'name' field."
        )
    conn = runtime.get("connectionInfo")
    if not isinstance(conn, dict):
        raise ColabApiError(
            f"Resolved Colab runtime '{name}' is missing required 'connectionInfo' field."
        )
    url = str(conn.get("url") or conn.get("proxyUrl") or "").strip()
    token = str(conn.get("token") or "").strip()
    if not url or not token:
        raise ColabApiError(
            f"Resolved Colab runtime '{name}' has incomplete connectionInfo (missing url or token)."
        )
    return runtime


def _extract_runtime_name_from_entry(entry: Dict[str, Any], source_label: str) -> str:
    """Extract and normalize a Colab runtime resource name from a JSON runtime dict."""
    raw_name = str(entry.get("name") or "").strip()
    if raw_name:
        return ColabRestClient._normalize_runtime_name(raw_name)
    raw_id = str(entry.get("runtime_id") or entry.get("runtimeId") or "").strip()
    if raw_id:
        return ColabRestClient._normalize_runtime_name(raw_id)
    raise ColabApiError(
        f"Runtime info file '{source_label}' does not contain a 'name' or 'runtime_id' field."
    )


def _load_runtime_entry_from_json_file(json_path: Path) -> Dict[str, Any]:
    """Load a single runtime record from a JSON file created by colab_runtime_manager.py."""
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ColabApiError(f"Failed to parse runtime info file '{json_path}': {exc}") from exc

    entries: Optional[List[Any]] = None
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        if "runtimes" in payload and not (
            payload.get("name") or payload.get("runtime_id") or payload.get("runtimeId")
        ):
            raw_runtimes = payload.get("runtimes")
            if not isinstance(raw_runtimes, list):
                raise ColabApiError(
                    f"Runtime info file '{json_path}' has invalid 'runtimes' field (expected a list)."
                )
            entries = raw_runtimes
        else:
            return payload
    else:
        raise ColabApiError(
            f"Unsupported runtime info JSON format in '{json_path}': expected a runtime object or list."
        )

    if len(entries) == 0:
        raise ColabApiError(
            f"Runtime info file '{json_path}' contains 0 runtimes. "
            "Allocate one with 'vision_training/colab_runtime_manager.py acquire --accelerator <TYPE>' "
            "or pass an explicit --existing-runtime <name>."
        )

    dict_entries: List[Dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            raise ColabApiError(
                f"Runtime info file '{json_path}' contains a non-object runtime entry: {item!r}"
            )
        dict_entries.append(item)

    if len(dict_entries) > 1:
        candidates = ", ".join(_format_runtime_candidate(rt) for rt in dict_entries)
        raise ColabApiError(
            f"Runtime info file '{json_path}' contains {len(dict_entries)} runtimes: {candidates}. "
            "Specify an explicit runtime name via --existing-runtime <name>."
        )
    return dict_entries[0]


def resolve_existing_runtime(
    rest_client: ColabRestClient,
    existing_runtime: str,
    *,
    accelerator_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve an existing Colab runtime by name/ID, JSON file, or 'auto' without provisioning."""
    raw_spec = str(existing_runtime or "").strip()
    if not raw_spec:
        raise ColabApiError("Existing runtime identifier must not be empty.")

    if raw_spec.lower() == "auto":
        norm_filter: Optional[str] = None
        if accelerator_filter is not None:
            cleaned_filter = str(accelerator_filter).strip().upper()
            if cleaned_filter and cleaned_filter not in ("AUTO", "ANY"):
                norm_filter = cleaned_filter

        listed = [rt for rt in rest_client.list_runtimes() if isinstance(rt, dict)]
        if norm_filter:
            matched = [rt for rt in listed if _extract_runtime_accelerator(rt) == norm_filter]
        else:
            matched = listed

        if len(matched) == 0:
            if norm_filter:
                existing_desc = (
                    f" Available runtimes: {', '.join(_format_runtime_candidate(rt) for rt in listed)}."
                    if listed
                    else " No active Colab runtimes are currently running."
                )
                raise ColabApiError(
                    f"No existing Colab runtime found matching accelerator={norm_filter}.{existing_desc} "
                    f"Allocate one with: vision_training/colab_runtime_manager.py acquire --accelerator {norm_filter}"
                )
            raise ColabApiError(
                "No existing Colab runtime found. "
                "Allocate one with: vision_training/colab_runtime_manager.py acquire --accelerator <TYPE>"
            )

        if len(matched) > 1:
            candidates = ", ".join(_format_runtime_candidate(rt) for rt in matched)
            filter_note = f" matching accelerator={norm_filter}" if norm_filter else ""
            raise ColabApiError(
                f"Multiple existing Colab runtimes found{filter_note} ({len(matched)}): {candidates}. "
                "Specify an explicit runtime via --existing-runtime <name>."
            )

        selected = matched[0]
        selected_name = _extract_runtime_name_from_entry(selected, "list_runtimes()")
        fetched = rest_client.get_runtime(selected_name)
        merged = _merge_runtime_metadata(fetched if isinstance(fetched, dict) else {}, selected)
        return _validate_resolved_runtime(merged, selected_name)

    candidate_path = Path(raw_spec).expanduser()
    is_json_suffix = raw_spec.lower().endswith(".json")
    resolved_file: Optional[Path] = None
    if candidate_path.is_file():
        resolved_file = candidate_path
    elif is_json_suffix and not candidate_path.is_absolute():
        repo_candidate = (get_repo_root() / candidate_path).resolve()
        if repo_candidate.is_file():
            resolved_file = repo_candidate

    if resolved_file is not None:
        entry = _load_runtime_entry_from_json_file(resolved_file)
        target_name = _extract_runtime_name_from_entry(entry, str(resolved_file))
        fetched = rest_client.get_runtime(target_name)
        merged = _merge_runtime_metadata(fetched if isinstance(fetched, dict) else {}, entry)
        return _validate_resolved_runtime(merged, target_name)

    if is_json_suffix:
        raise ColabApiError(f"Runtime info file not found: {candidate_path}")

    norm_name = rest_client._normalize_runtime_name(raw_spec)
    fetched = rest_client.get_runtime(norm_name)
    return _validate_resolved_runtime(fetched, norm_name)


def run_colab_rest_training(
    *,
    bundle_path: Path,
    build_dir: Path,
    output_dir: Path,
    dataset_zip_path: Optional[Path] = None,
    config_path: Optional[str] = None,
    stage: str,
    accelerator: str = "T4",
    high_mem: bool = False,
    access_token: Optional[str] = None,
    token_file: Optional[Path] = None,
    quota_project: Optional[str] = None,
    api_base_url: str = COLAB_API_BASE,
    runtime_name: Optional[str] = None,
    existing_runtime: Optional[str] = None,
    existing_runtime_accelerator_filter: Optional[str] = None,
    runtime_id: Optional[str] = None,
    keep_runtime: bool = False,
    run_remote_tests: bool = False,
    timeout: float = 7200.0,
    wait_interval: float = DEFAULT_ACCELERATOR_WAIT_INTERVAL,
    wait_retries: int = DEFAULT_ACCELERATOR_WAIT_RETRIES,
    drive_mount_method: str = "none",
    rclone_remote: str = DEFAULT_RCLONE_REMOTE,
    rclone_config: Optional[Path] = None,
    drive_data_dir: str = DEFAULT_DRIVE_DATA_DIR,
    drive_project_dir: str = DEFAULT_DRIVE_PROJECT_DIR,
) -> int:
    """Provision/connect to a Colab runtime via REST API, train remotely, and download outputs."""
    if not run_remote_tests and not (config_path and str(config_path).strip()):
        raise ValueError("config_path is required when run_remote_tests is False.")
    existing_spec = existing_runtime.strip() if isinstance(existing_runtime, str) else ""
    legacy_runtime_name = runtime_name.strip() if isinstance(runtime_name, str) else ""
    if existing_runtime is not None and not existing_spec:
        raise ValueError("existing_runtime must not be empty.")
    if existing_spec and legacy_runtime_name:
        raise ValueError("Cannot specify both existing_runtime and runtime_name.")
    target_existing_runtime = existing_spec or legacy_runtime_name or None

    stage = format_training_stages(stage)
    norm_mount = normalize_drive_mount_method(drive_mount_method)
    norm_remote = normalize_rclone_remote(rclone_remote) if norm_mount == "rclone" else str(rclone_remote).strip().rstrip(":")
    rclone_config_path: Optional[Path] = None
    if norm_mount == "rclone":
        rclone_config_path = resolve_rclone_config_path(rclone_config)
        validate_rclone_config(rclone_config_path, norm_remote)
    elif norm_mount == "drive_mount":
        print(
            "WARNING: --drive-mount-method drive_mount calls google.colab.drive.mount(), "
            "which requires an interactive Colab browser UI and usually fails in headless REST API runtimes "
            "(prefer --drive-mount-method rclone for headless runs).",
            file=sys.stderr,
        )

    rest_client = _create_rest_client(
        access_token=access_token,
        token_file=token_file,
        quota_project=quota_project,
        api_base_url=api_base_url,
    )

    created_by_us = False
    active_runtime_name = ""
    session_id = ""
    jupyter: Optional[ColabJupyterClient] = None

    effective_variant = "GPU"
    if target_existing_runtime is not None:
        print(f"Connecting to existing Colab runtime: {target_existing_runtime}")
        runtime = resolve_existing_runtime(
            rest_client,
            target_existing_runtime,
            accelerator_filter=existing_runtime_accelerator_filter,
        )
        effective_variant = _extract_runtime_variant(runtime)
    else:
        spec_key = rest_client.select_runtime_spec(
            accelerator=accelerator,
            high_mem=high_mem,
        )
        effective_variant = _extract_runtime_variant({"runtimeSpec": spec_key})
        runtime = provision_runtime_with_wait(
            rest_client,
            spec_key,
            runtime_id=runtime_id,
            wait_interval=wait_interval,
            wait_retries=wait_retries,
        )
        created_by_us = True

    active_runtime_name = str(runtime.get("name") or "")
    active_accel = _extract_runtime_accelerator(runtime)
    if active_accel:
        print(f"Active Colab runtime: {active_runtime_name} ({effective_variant} / {active_accel})")
    else:
        print(f"Active Colab runtime: {active_runtime_name}")

    try:
        jupyter = ColabJupyterClient(rest_client=rest_client, runtime=runtime)
        prefix = jupyter.detect_content_prefix()

        remote_bundle_path = _join_remote_path(prefix, "mahjong_cnn_bundle.zip")
        remote_dataset_path = _join_remote_path(prefix, "data_set.zip")
        remote_rclone_path = _join_remote_path(prefix, "rclone.conf")
        remote_outputs_zip = _join_remote_path(prefix, "mahjong_cnn_outputs.zip")
        remote_status_path = _join_remote_path(prefix, "mahjong_cnn_work/train_status.json")
        remote_log_path = _join_remote_path(prefix, "mahjong_cnn_work/train.log")

        size_mb = bundle_path.stat().st_size / (1024 * 1024)
        print(f"Uploading {bundle_path.name} ({size_mb:.2f} MB) -> {remote_bundle_path}...")
        jupyter.upload_file(bundle_path, remote_bundle_path)
        if norm_mount == "none":
            if dataset_zip_path is not None and _zip_has_files(dataset_zip_path):
                ds_size_mb = dataset_zip_path.stat().st_size / (1024 * 1024)
                print(f"Uploading {dataset_zip_path.name} ({ds_size_mb:.2f} MB) -> {remote_dataset_path}...")
                jupyter.upload_file(dataset_zip_path, remote_dataset_path)
        elif dataset_zip_path is not None:
            print(
                f"Skipping local {dataset_zip_path.name} upload "
                f"(dataset will be loaded from mounted Google Drive via '{norm_mount}')."
            )
        if rclone_config_path is not None:
            print(f"Uploading rclone config ({rclone_config_path}) -> {remote_rclone_path}...")
            jupyter.upload_file(rclone_config_path, remote_rclone_path)

        session_id, kernel_id = jupyter.create_session()
        print(f"Started remote Jupyter session={session_id}, kernel={kernel_id}")

        remote_script = build_remote_training_script(
            config_path=config_path,
            stage=stage,
            run_remote_tests=run_remote_tests,
            drive_mount_method=norm_mount,
            rclone_remote=norm_remote,
            drive_data_dir=drive_data_dir,
            drive_project_dir=drive_project_dir,
            runtime_variant=effective_variant,
        )
        try:
            jupyter.execute_code(kernel_id, session_id, remote_script, timeout=timeout)
        except _WebSocketDisconnectedError as exc:
            print(
                f"\n[Notice] {exc} Refreshing runtime connection and polling remote status...",
                file=sys.stderr,
                flush=True,
            )
            jupyter.ensure_fresh_connection(force=True)
            _poll_remote_training_completion(
                jupyter=jupyter,
                status_remote_path=remote_status_path,
                log_remote_path=remote_log_path,
                timeout=timeout,
            )

        if run_remote_tests:
            print("Remote tests passed; skipping training and output download.")
            return 0

        local_outputs_zip = build_dir / "mahjong_cnn_outputs.zip"
        print(f"Downloading {remote_outputs_zip} -> {local_outputs_zip}...")
        jupyter.download_file(remote_outputs_zip, local_outputs_zip)

        extracted = extract_outputs_zip(local_outputs_zip, output_dir)
        print(f"Extracted {len(extracted)} output files into {output_dir}")
        return 0
    finally:
        if jupyter is not None and session_id:
            jupyter.delete_session(session_id)
        if created_by_us and active_runtime_name and not keep_runtime:
            print(f"Releasing Colab runtime: {active_runtime_name}")
            try:
                rest_client.delete_runtime(active_runtime_name)
            except Exception as exc:
                print(
                    f"WARNING: Failed to delete Colab runtime '{active_runtime_name}': {exc}",
                    file=sys.stderr,
                )
        elif not created_by_us and active_runtime_name:
            print(
                f"Keeping externally managed Colab runtime alive: {active_runtime_name} "
                f"(release via vision_training/colab_runtime_manager.py release {active_runtime_name})"
            )


def run_local_training(
    repo_root: Path,
    data_dir: Path,
    config_path: Path,
    stage: str,
    output_dir: Optional[Path] = None,
) -> int:
    """Verify local PyTorch availability and execute train_cnn.py."""
    if importlib.util.find_spec("torch") is None:
        print(
            "ERROR: PyTorch ('torch') is not installed in the current Python environment.\n"
            "Local CNN training requires PyTorch (with CUDA recommended).\n"
            "Options:\n"
            "  - Use Colab REST API GPU training (recommended): python vision_training/start_training.py --target colab --config vision_training/configs/gpu_100epochs.json\n"
            "  - Or install PyTorch locally in this environment and re-run with --target local.",
            file=sys.stderr,
        )
        return 1

    resolved_output_dir = output_dir or (repo_root / "vision_training" / "outputs")
    normalized_stage = format_training_stages(stage)
    cmd = [
        sys.executable,
        str(repo_root / "vision_training" / "train_cnn.py"),
        "--config",
        str(config_path),
        "--stage",
        normalized_stage,
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(resolved_output_dir),
    ]

    print("Running local training:", " ".join(cmd))
    completed = subprocess.run(cmd, cwd=str(repo_root), check=False)
    return int(completed.returncode)


class _TrackExplicitAction(argparse.Action):
    """Argparse action that stores the option value and records explicit CLI usage."""

    def __init__(
        self,
        option_strings: List[str],
        dest: str,
        explicit_dest: str,
        **kwargs: Any,
    ) -> None:
        self.explicit_dest = explicit_dest
        super().__init__(option_strings, dest, **kwargs)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: Optional[str] = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        setattr(namespace, self.explicit_dest, True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the training packager and launcher."""
    parser = argparse.ArgumentParser(
        description="Package Mahjong Soul CNN training bundle and launch Colab REST API or local training."
    )
    parser.add_argument(
        "--target",
        choices=("colab", "local"),
        default="colab",
        help="Training target: 'colab' (default, via Colab REST API) or 'local'.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Path to JSON training parameter config file passed through to train_cnn.py "
            "(e.g. vision_training/configs/gpu_100epochs.json or vision_training/configs/tpu_100epochs.json; "
            "no default, required unless --list-specs or --run-remote-tests is used)."
        ),
    )
    parser.add_argument(
        "--stage",
        default="all",
        help=(
            "Training stage(s): 'all' (default: tile,detector,locator), 'tile', 'detector', "
            "'locator', or a comma-separated subset like 'tile,locator'."
        ),
    )
    parser.add_argument(
        "--data-dir",
        default="vision_training/data_set",
        help="Path to dataset root directory packaged and uploaded as a whole (including tile/, table/, and annotations; default: vision_training/data_set).",
    )
    parser.add_argument(
        "--build-dir",
        default="vision_training/build",
        help="Output build directory for code bundle, dataset zip, and notebook (default: vision_training/build).",
    )
    parser.add_argument(
        "--output-dir",
        default="vision_training/outputs",
        help="Destination directory for trained ONNX models and curves (default: vision_training/outputs).",
    )
    parser.add_argument(
        "--package-only",
        action="store_true",
        help=(
            "Only build mahjong_cnn_bundle.zip (code/configs), data_set.zip (dataset images), "
            "and patched colab_train_cnn.ipynb without launching."
        ),
    )
    parser.add_argument(
        "--accelerator",
        action=_TrackExplicitAction,
        explicit_dest="accelerator_explicit",
        default="T4",
        help=(
            "Colab accelerator name matching --list-specs: "
            "T4, L4, G4, A100, H100 (GPU), V5E1, V6E1 (TPU), NONE (CPU), or AUTO (default: T4)."
        ),
    )
    parser.set_defaults(accelerator_explicit=False)
    parser.add_argument(
        "--high-mem",
        action="store_true",
        help="Prefer SHAPE_HIGHMEM when selecting a Colab runtime specification.",
    )
    parser.add_argument(
        "--access-token",
        default=None,
        help="Explicit OAuth2 access token with the colaboratory scope.",
    )
    parser.add_argument(
        "--token-file",
        default=None,
        help="Path to OAuth2 token or ADC credentials JSON file.",
    )
    parser.add_argument(
        "--quota-project",
        default=None,
        help="Optional GCP project ID sent via X-Goog-User-Project header.",
    )
    parser.add_argument(
        "--api-base-url",
        default=COLAB_API_BASE,
        help=f"Colab REST API base URL (default: {COLAB_API_BASE}).",
    )
    parser.add_argument(
        "--existing-runtime",
        default=None,
        help=(
            "Reuse an existing pre-allocated Colab runtime without provisioning or auto-releasing it. "
            "Accepts a resource name (runtimes/<id>), bare runtime ID (<id>), path to a JSON file "
            "saved by vision_training/colab_runtime_manager.py (acquire/list --out-file), or 'auto' "
            "to select the unique active runtime (filtered by --accelerator only when explicitly passed)."
        ),
    )
    parser.add_argument(
        "--runtime-name",
        default=None,
        help="Reuse an existing Colab runtime resource name (e.g. runtimes/<id>) instead of creating one.",
    )
    parser.add_argument(
        "--runtime-id",
        default=None,
        help="Optional RFC-1034 runtimeId when creating a new Colab runtime.",
    )
    parser.add_argument(
        "--keep-runtime",
        action="store_true",
        help="Keep newly provisioned Colab runtime alive after training completes or fails.",
    )
    parser.add_argument(
        "--list-specs",
        action="store_true",
        help="Query /v1beta/runtimespecs, print available runtime specs, and exit.",
    )
    parser.add_argument(
        "--run-remote-tests",
        action="store_true",
        help="Run vision_training/test/test_cnn_pipeline.py inside the remote Colab runtime and exit without starting training.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=7200.0,
        help="Remote execution timeout in seconds (default: 7200).",
    )
    parser.add_argument(
        "--wait-interval",
        type=float,
        default=DEFAULT_ACCELERATOR_WAIT_INTERVAL,
        help=(
            "Seconds to wait before retrying accelerator allocation when Colab reports no "
            f"available instance or timeout (default: {int(DEFAULT_ACCELERATOR_WAIT_INTERVAL)})."
        ),
    )
    parser.add_argument(
        "--wait-retries",
        type=int,
        default=DEFAULT_ACCELERATOR_WAIT_RETRIES,
        help=(
            "Maximum retries waiting for Colab accelerator allocation "
            f"(0 disables retries; default: {DEFAULT_ACCELERATOR_WAIT_RETRIES}, "
            f"i.e. {DEFAULT_ACCELERATOR_WAIT_RETRIES + 1} total attempts)."
        ),
    )
    parser.add_argument(
        "--drive-mount-method",
        choices=("none", "drive_mount", "rclone"),
        default=None,
        help=(
            "Google Drive mount method inside Colab: 'none' (default for REST launcher), "
            "'drive_mount' (google.colab.drive.mount() for browser notebooks), or "
            "'rclone' (headless rclone mount using rclone.conf)."
        ),
    )
    parser.add_argument(
        "--rclone-remote",
        default=DEFAULT_RCLONE_REMOTE,
        help=f"rclone Google Drive remote name when using --drive-mount-method rclone (default: {DEFAULT_RCLONE_REMOTE}).",
    )
    parser.add_argument(
        "--rclone-config",
        default=None,
        help="Path to local rclone.conf file (default: $RCLONE_CONFIG or ~/.config/rclone/rclone.conf).",
    )
    parser.add_argument(
        "--drive-data-dir",
        default=DEFAULT_DRIVE_DATA_DIR,
        help=(
            f"Dataset directory or .zip path on mounted Google Drive "
            f"(default: {DEFAULT_DRIVE_DATA_DIR}; Drive data_set.zip candidates are checked before unpacked directories)."
        ),
    )
    parser.add_argument(
        "--drive-project-dir",
        default=DEFAULT_DRIVE_PROJECT_DIR,
        help=f"Project directory on mounted Google Drive (default: {DEFAULT_DRIVE_PROJECT_DIR}).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for packaging and launching Mahjong Soul CNN training."""
    args = parse_args(argv)
    if args.wait_retries < 0:
        print(
            f"ERROR: --wait-retries must be >= 0, got: {args.wait_retries}",
            file=sys.stderr,
        )
        return 1
    if not math.isfinite(args.wait_interval) or args.wait_interval < 0:
        print(
            f"ERROR: --wait-interval must be a finite number >= 0, got: {args.wait_interval}",
            file=sys.stderr,
        )
        return 1
    token_file = Path(args.token_file).expanduser() if args.token_file else None

    if args.list_specs:
        try:
            client = _create_rest_client(
                access_token=args.access_token,
                token_file=token_file,
                quota_project=args.quota_project,
                api_base_url=args.api_base_url,
            )
            print_runtime_specs(client.list_runtime_specs())
            return 0
        except ColabApiError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    if args.existing_runtime is not None and not args.existing_runtime.strip():
        print("ERROR: --existing-runtime must not be empty.", file=sys.stderr)
        return 1
    if args.runtime_name is not None and not args.runtime_name.strip():
        print("ERROR: --runtime-name must not be empty.", file=sys.stderr)
        return 1
    if args.existing_runtime and args.runtime_name:
        print(
            "ERROR: Cannot specify both --existing-runtime and --runtime-name. "
            "Pass only one of them.",
            file=sys.stderr,
        )
        return 1
    if (args.existing_runtime or args.runtime_name) and not args.package_only and args.target != "colab":
        print(
            "ERROR: --existing-runtime and --runtime-name require --target colab.",
            file=sys.stderr,
        )
        return 1

    if args.run_remote_tests and not args.package_only and args.target != "colab":
        print(
            "ERROR: --run-remote-tests requires --target colab.",
            file=sys.stderr,
        )
        return 1

    try:
        normalized_stage = format_training_stages(args.stage)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    repo_root = get_repo_root()
    resolved_config_path: Optional[Path] = None
    remote_config_arcname: Optional[str] = None
    if args.config:
        resolved_config_path = resolve_input_file(args.config, repo_root)
        try:
            validate_training_config(resolved_config_path, stage=normalized_stage)
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        remote_config_arcname = resolve_bundle_config_arcname(resolved_config_path, repo_root)
    elif not args.run_remote_tests:
        print(
            "ERROR: Missing required --config argument.\n"
            "Pass a training parameter config JSON file, e.g.:\n"
            "  --config vision_training/configs/gpu_100epochs.json\n"
            "  --config vision_training/configs/tpu_100epochs.json",
            file=sys.stderr,
        )
        return 1

    data_dir = resolve_input_dir(args.data_dir, repo_root)
    build_dir = resolve_output_dir(args.build_dir, repo_root)
    output_dir = resolve_output_dir(args.output_dir, repo_root)
    effective_mount_method = normalize_drive_mount_method(args.drive_mount_method or "none")
    rclone_config = Path(args.rclone_config).expanduser() if args.rclone_config else None

    try:
        dataset_files = collect_dataset_files(data_dir)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not args.package_only and len(dataset_files) == 0:
        if args.target == "local" or effective_mount_method == "none":
            print(
                f"ERROR: No dataset files found in '{data_dir}'.\n"
                "Training requires dataset files under '<data_dir>/tile/<mpsz_class>/*.png', "
                "'<data_dir>/table/*', or flat '<data_dir>/<mpsz_class>/*.png'.\n"
                "Populate vision_training/data_set/ (or pass --data-dir <path>, "
                "or mount Google Drive with --drive-mount-method rclone).",
                file=sys.stderr,
            )
            return 1

    try:
        norm_remote = (
            normalize_rclone_remote(args.rclone_remote)
            if effective_mount_method == "rclone"
            else str(args.rclone_remote).strip().rstrip(":")
        )
        if not args.package_only and args.target == "colab" and effective_mount_method == "rclone":
            cfg_path = resolve_rclone_config_path(rclone_config)
            validate_rclone_config(cfg_path, norm_remote)
    except (ColabApiError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    bundle_path, code_file_count = build_training_bundle(
        repo_root=repo_root,
        build_dir=build_dir,
        config_path=resolved_config_path,
    )
    dataset_zip_path, dataset_file_count, class_count = build_dataset_zip(
        data_dir=data_dir,
        build_dir=build_dir,
        dataset_files=dataset_files,
    )
    notebook_path = patch_colab_notebook(
        template_path=repo_root / "vision_training" / "colab_train_cnn.ipynb",
        dest_path=build_dir / "colab_train_cnn.ipynb",
        config_path=remote_config_arcname,
        stage=normalized_stage,
        drive_mount_method=args.drive_mount_method,
        rclone_remote=args.rclone_remote,
        drive_data_dir=args.drive_data_dir,
        drive_project_dir=args.drive_project_dir,
        accelerator=args.accelerator,
    )

    bundle_size_mb = bundle_path.stat().st_size / (1024 * 1024)
    dataset_size_mb = dataset_zip_path.stat().st_size / (1024 * 1024)
    print(
        f"Packaged {code_file_count} code/config files (0 dataset images) -> "
        f"{bundle_path} ({bundle_size_mb:.2f} MB)"
    )
    if dataset_file_count == 0:
        print(
            f"Note: '{data_dir}' contains 0 dataset files; created empty archive -> "
            f"{dataset_zip_path} ({dataset_size_mb:.2f} MB)"
        )
    else:
        print(
            f"Packaged {dataset_file_count} dataset files ({class_count} tile classes) -> "
            f"{dataset_zip_path} ({dataset_size_mb:.2f} MB)"
        )
    print(f"Configured notebook -> {notebook_path}")

    if args.package_only:
        return 0

    if args.target == "colab":
        existing_runtime_accel_filter: Optional[str] = None
        if getattr(args, "accelerator_explicit", False):
            accel_up = str(args.accelerator or "").strip().upper()
            if accel_up and accel_up not in ("AUTO", "ANY"):
                existing_runtime_accel_filter = accel_up
        try:
            return run_colab_rest_training(
                bundle_path=bundle_path,
                build_dir=build_dir,
                output_dir=output_dir,
                dataset_zip_path=dataset_zip_path,
                config_path=remote_config_arcname,
                stage=normalized_stage,
                accelerator=args.accelerator,
                high_mem=args.high_mem,
                access_token=args.access_token,
                token_file=token_file,
                quota_project=args.quota_project,
                api_base_url=args.api_base_url,
                runtime_name=args.runtime_name,
                existing_runtime=args.existing_runtime,
                existing_runtime_accelerator_filter=existing_runtime_accel_filter,
                runtime_id=args.runtime_id,
                keep_runtime=args.keep_runtime,
                run_remote_tests=args.run_remote_tests,
                timeout=args.timeout,
                wait_interval=args.wait_interval,
                wait_retries=args.wait_retries,
                drive_mount_method=effective_mount_method,
                rclone_remote=args.rclone_remote,
                rclone_config=rclone_config,
                drive_data_dir=args.drive_data_dir,
                drive_project_dir=args.drive_project_dir,
            )
        except (ColabApiError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    assert resolved_config_path is not None
    return run_local_training(
        repo_root=repo_root,
        data_dir=data_dir,
        config_path=resolved_config_path,
        stage=normalized_stage,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
