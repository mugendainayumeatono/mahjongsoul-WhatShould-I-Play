"""Constants and pure-Python stage/config validators for Mahjong Soul from-scratch CNNs."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

TILE_CLASSES: Tuple[str, ...] = (
    "0m", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
    "0p", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
    "0s", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
    "1z", "2z", "3z", "4z", "5z", "6z", "7z",
)

BAD_CLASS: str = "bad"

TILE_DATASET_SUBDIR: str = "tile"
TABLE_DATASET_SUBDIR: str = "table"

CLASSIFIER_CLASSES: Tuple[str, ...] = TILE_CLASSES + (BAD_CLASS,)

CLASS_TO_IDX: Dict[str, int] = {
    label: idx for idx, label in enumerate(CLASSIFIER_CLASSES)
}
IDX_TO_CLASS: Dict[int, str] = {
    idx: label for idx, label in enumerate(CLASSIFIER_CLASSES)
}

TILE_TO_IDX: Dict[str, int] = {
    label: idx for idx, label in enumerate(TILE_CLASSES)
}
IDX_TO_TILE: Dict[int, str] = {
    idx: label for idx, label in enumerate(TILE_CLASSES)
}

TILE_INPUT_SIZE: int = 64
DETECTOR_INPUT_SIZE: int = 640
DETECTOR_STRIDE: int = 4

LOCATOR_INPUT_SIZE: int = DETECTOR_INPUT_SIZE
LOCATOR_STRIDE: int = DETECTOR_STRIDE
LOCATOR_BASE_CHANNELS: int = 32
LOCATOR_FPN_CHANNELS: int = 96
LOCATOR_OUTPUT_NAMES: Tuple[str, ...] = ("hm_logits", "box_pred")

NORM_MEAN: float = 0.5
NORM_STD: float = 0.5

DEFAULT_PAD_COLOR: Tuple[int, int, int] = (28, 38, 48)

# Shared pure-Python training stage & config schema (zero torch/cv2/numpy deps)
VALID_TRAINING_STAGES: Tuple[str, ...] = ("tile", "detector", "locator")
VALID_TRAINING_PRECISIONS: Tuple[str, ...] = ("auto", "bf16", "fp16", "fp32")
VALID_TILE_BLOCK_TYPES: Tuple[str, ...] = ("dwsep", "standard")
DEFAULT_TILE_BLOCK_TYPE: str = "dwsep"
DEFAULT_TILE_WIDTH_MULT: float = 0.375
DEFAULT_TILE_DROPOUT_STANDARD: float = 0.3
DEFAULT_TILE_DROPOUT_LIGHTWEIGHT: float = 0.1
LEGACY_TILE_BLOCK_TYPE: str = "standard"
LEGACY_TILE_WIDTH_MULT: float = 1.0

COMMON_TRAINING_PARAMS: Tuple[str, ...] = (
    "lr",
    "seed",
    "device",
    "precision",
    "num_workers",
    "export_onnx",
)
TILE_TRAINING_PARAMS: Tuple[str, ...] = (
    "epochs_tile",
    "batch_size",
)
DETECTOR_TRAINING_PARAMS: Tuple[str, ...] = (
    "epochs_detector",
    "detector_batch_size",
)
LOCATOR_TRAINING_PARAMS: Tuple[str, ...] = (
    "epochs_locator",
    "locator_batch_size",
)
ALLOWED_CONFIG_KEYS: Tuple[str, ...] = (
    "epochs_tile",
    "epochs_detector",
    "epochs_locator",
    "batch_size",
    "detector_batch_size",
    "locator_batch_size",
    "lr",
    "seed",
    "device",
    "precision",
    "num_workers",
    "export_onnx",
    "tile_width_mult",
    "tile_block_type",
)
POSITIVE_INT_CONFIG_KEYS = frozenset(
    {
        "epochs_tile",
        "epochs_detector",
        "epochs_locator",
        "batch_size",
        "detector_batch_size",
        "locator_batch_size",
    }
)


def parse_training_stages(stage_spec: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    """Parse a stage spec ('all', single stage, or comma-separated subset) into canonical order.

    Canonical order is always ('tile', 'detector', 'locator') with duplicates removed.
    """
    if isinstance(stage_spec, str):
        raw = stage_spec.strip()
        if not raw:
            raise ValueError(
                "Training stage must not be empty "
                f"(expected 'all', one of {', '.join(VALID_TRAINING_STAGES)}, "
                "or a comma-separated subset like 'tile,locator')."
            )
        raw_tokens = [tok.strip().lower() for tok in raw.split(",")]
        if any(not tok for tok in raw_tokens):
            raise ValueError(
                f"Invalid empty stage entry in {stage_spec!r} "
                f"(expected 'all', one of {', '.join(VALID_TRAINING_STAGES)}, "
                "or a comma-separated subset like 'tile,locator')."
            )
    elif isinstance(stage_spec, (list, tuple, set)):
        if not stage_spec:
            raise ValueError("Training stage sequence must not be empty.")
        raw_tokens = []
        for item in stage_spec:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Invalid stage entry: {item!r}")
            raw_tokens.append(item.strip().lower())
    else:
        raise ValueError(f"Unsupported stage specification type: {type(stage_spec).__name__}")

    selected = set()
    for token in raw_tokens:
        if token == "all":
            selected.update(VALID_TRAINING_STAGES)
        elif token in VALID_TRAINING_STAGES:
            selected.add(token)
        else:
            raise ValueError(
                f"Unsupported stage {token!r} in {stage_spec!r} "
                f"(expected 'all', one of {', '.join(VALID_TRAINING_STAGES)}, "
                "or a comma-separated subset like 'tile,locator')."
            )

    return tuple(stage for stage in VALID_TRAINING_STAGES if stage in selected)


def format_training_stages(stage_spec: Union[str, Sequence[str]]) -> str:
    """Return canonical stage CLI string ('all' when all 3 stages are selected, else comma-joined)."""
    stages = parse_training_stages(stage_spec)
    if stages == VALID_TRAINING_STAGES:
        return "all"
    return ",".join(stages)


def required_training_params_for_stage(stage: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    """Return the deduplicated required training parameter keys for the given stage spec."""
    stages = parse_training_stages(stage)
    required: List[str] = []
    seen = set()

    def _extend_unique(keys: Tuple[str, ...]) -> None:
        for key in keys:
            if key not in seen:
                required.append(key)
                seen.add(key)

    if "tile" in stages:
        _extend_unique(TILE_TRAINING_PARAMS)
    if "detector" in stages:
        _extend_unique(DETECTOR_TRAINING_PARAMS)
    if "locator" in stages:
        _extend_unique(LOCATOR_TRAINING_PARAMS)
    _extend_unique(COMMON_TRAINING_PARAMS)
    return tuple(required)


def validate_training_config(
    cfg: Dict[str, Any],
    stage: Union[str, Sequence[str]] = "all",
    *,
    check_required: bool = True,
    source_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate training parameter dict keys, types, ranges, and stage-required completeness."""
    stages = parse_training_stages(stage)
    stage_display = format_training_stages(stages)
    src_suffix = f" in '{source_label}'" if source_label else ""

    if not isinstance(cfg, dict):
        raise ValueError(
            f"Training config{src_suffix} must be a JSON object mapping parameter names to values."
        )

    unknown = sorted(set(cfg.keys()) - set(ALLOWED_CONFIG_KEYS))
    if unknown:
        raise ValueError(
            f"Unknown training parameter(s){src_suffix}: {', '.join(unknown)}. "
            f"Allowed keys: {', '.join(ALLOWED_CONFIG_KEYS)}."
        )

    if check_required:
        required_keys = required_training_params_for_stage(stages)
        missing = [k for k in required_keys if cfg.get(k) is None]
        if missing:
            raise ValueError(
                f"Missing required training parameter(s){src_suffix} for stage '{stage_display}': "
                f"{', '.join(missing)}. Provide them via --config <json> and/or CLI arguments."
            )

    normalized: Dict[str, Any] = {}
    for key, val in cfg.items():
        if val is None:
            continue
        if key in POSITIVE_INT_CONFIG_KEYS:
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(
                    f"Training parameter '{key}' must be an integer >= 1 (got {val!r})."
                )
            normalized[key] = int(val)
        elif key == "seed":
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(
                    f"Training parameter 'seed' must be an integer (got {val!r})."
                )
            normalized[key] = int(val)
        elif key == "num_workers":
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(
                    f"Training parameter 'num_workers' must be an integer >= 0 (got {val!r})."
                )
            normalized[key] = int(val)
        elif key == "lr":
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                raise ValueError(
                    f"Training parameter 'lr' must be a finite number > 0 (got {val!r})."
                )
            normalized[key] = float(val)
        elif key == "device":
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"Training parameter 'device' must be a non-empty string (got {val!r})."
                )
            normalized[key] = val.strip()
        elif key == "precision":
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    "Training parameter 'precision' must be one of "
                    f"{', '.join(VALID_TRAINING_PRECISIONS)} (got {val!r})."
                )
            norm_prec = val.strip().lower()
            if norm_prec not in VALID_TRAINING_PRECISIONS:
                raise ValueError(
                    "Training parameter 'precision' must be one of "
                    f"{', '.join(VALID_TRAINING_PRECISIONS)} (got {val!r})."
                )
            normalized[key] = norm_prec
        elif key == "export_onnx":
            if not isinstance(val, bool):
                raise ValueError(
                    f"Training parameter 'export_onnx' must be a boolean (got {val!r})."
                )
            normalized[key] = bool(val)
        elif key == "tile_width_mult":
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                raise ValueError(
                    f"Training parameter 'tile_width_mult' must be a finite number > 0 (got {val!r})."
                )
            normalized[key] = float(val)
        elif key == "tile_block_type":
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    "Training parameter 'tile_block_type' must be one of "
                    f"{', '.join(VALID_TILE_BLOCK_TYPES)} (got {val!r})."
                )
            norm_block = val.strip().lower()
            if norm_block not in VALID_TILE_BLOCK_TYPES:
                raise ValueError(
                    "Training parameter 'tile_block_type' must be one of "
                    f"{', '.join(VALID_TILE_BLOCK_TYPES)} (got {val!r})."
                )
            normalized[key] = norm_block

    return normalized
