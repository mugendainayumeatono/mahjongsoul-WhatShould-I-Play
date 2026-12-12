"""Dataset scanning, splitting, preprocessing, augmentation, and CenterNet encoding for Mahjong CNNs."""

from __future__ import annotations

import re
import struct
import weakref
from collections import defaultdict
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .constants import (
    CLASS_TO_IDX,
    CLASSIFIER_CLASSES,
    DEFAULT_PAD_COLOR,
    DETECTOR_INPUT_SIZE,
    DETECTOR_STRIDE,
    NORM_MEAN,
    NORM_STD,
    TABLE_DATASET_SUBDIR,
    TILE_CLASSES,
    TILE_DATASET_SUBDIR,
    TILE_INPUT_SIZE,
    TILE_TO_IDX,
)

_IMAGE_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
_IMAGE_EXTENSION_SET = frozenset(_IMAGE_EXTENSIONS)
_BOX_HEADER_RE = re.compile(r"^(\d+)\s*[xX]\s*(\d+)$")


@dataclass
class TileSample:
    """Metadata record for a single tile crop in the training dataset."""

    path: Path
    label: str
    class_idx: int


@dataclass
class TableBox:
    """Single axis-aligned tile bounding box in original image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    class_idx: int


@dataclass
class TableSample:
    """Metadata record for a full-table screenshot and its `*_boxes.txt` annotations."""

    image_path: Path
    annotation_path: Path
    width: int
    height: int
    boxes: List[TableBox]


def read_image_bgr(path: Path) -> np.ndarray:
    """Read an image file safely (supporting Chinese/Unicode paths) as 3-channel BGR uint8."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    raw = np.fromfile(str(file_path), dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"Empty image file: {file_path}")
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise ValueError(f"Failed to decode image: {file_path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    raise ValueError(f"Unsupported image shape {img.shape} for {file_path}")


def write_image_png(path: Path, img_bgr: np.ndarray) -> None:
    """Write a BGR image to PNG safely (supporting Chinese/Unicode paths)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG image for {out_path}")
    out_path.write_bytes(buf.tobytes())


def resolve_tile_dataset_dir(data_dir: Path) -> Path:
    """Strictly resolve `<data_dir>/tile` from the dataset root directory.

    Does NOT fall back to a flat layout when passed `data_set/tile` directly.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}. "
            f"--data-dir must point to the dataset root containing '{TILE_DATASET_SUBDIR}/' "
            f"and '{TABLE_DATASET_SUBDIR}/'."
        )
    tile_dir = root / TILE_DATASET_SUBDIR
    if not tile_dir.is_dir():
        raise FileNotFoundError(
            f"Tile dataset subdirectory not found: {tile_dir}. "
            f"--data-dir must point to the dataset root containing '{TILE_DATASET_SUBDIR}/' "
            f"and '{TABLE_DATASET_SUBDIR}/' (do not pass '{TILE_DATASET_SUBDIR}/' directly)."
        )
    return tile_dir


def resolve_table_dataset_dir(data_dir: Path) -> Path:
    """Strictly resolve `<data_dir>/table` from the dataset root directory.

    Does NOT fall back when passed `data_set/table` or `data_set/tile` directly.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}. "
            f"--data-dir must point to the dataset root containing '{TILE_DATASET_SUBDIR}/' "
            f"and '{TABLE_DATASET_SUBDIR}/'."
        )
    table_dir = root / TABLE_DATASET_SUBDIR
    if not table_dir.is_dir():
        raise FileNotFoundError(
            f"Table dataset subdirectory not found: {table_dir}. "
            f"--data-dir must point to the dataset root containing '{TILE_DATASET_SUBDIR}/' "
            f"and '{TABLE_DATASET_SUBDIR}/' (do not pass '{TABLE_DATASET_SUBDIR}/' directly)."
        )
    return table_dir


def scan_tile_dataset(data_dir: Path) -> List[TileSample]:
    """Scan `<tile_dir>/<label>/*` across all 38 classifier classes (37 tiles + `bad`).

    Accepts either the dataset root containing `tile/` or an already-decomposed `tile` directory.
    """
    root = Path(data_dir)
    if (root / TILE_DATASET_SUBDIR).is_dir():
        tile_root = root / TILE_DATASET_SUBDIR
    elif root.is_dir() and root.name == TILE_DATASET_SUBDIR:
        tile_root = root
    else:
        tile_root = resolve_tile_dataset_dir(root)

    samples: List[TileSample] = []
    for label in CLASSIFIER_CLASSES:
        class_dir = tile_root / label
        if not class_dir.is_dir():
            continue
        class_idx = CLASS_TO_IDX[label]
        files = sorted(
            (
                p
                for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSION_SET
            ),
            key=lambda p: p.name,
        )
        for img_path in files:
            samples.append(
                TileSample(
                    path=img_path,
                    label=label,
                    class_idx=class_idx,
                )
            )
    return samples


def summarize_dataset(samples: Sequence[TileSample], low_count_threshold: int = 20) -> dict:
    """Compute per-class sample counts and scarce classes for tile classification."""
    counts: Dict[str, int] = {label: 0 for label in CLASSIFIER_CLASSES}
    for sample in samples:
        counts[sample.label] = counts.get(sample.label, 0) + 1

    scarce_classes = [
        label
        for label in CLASSIFIER_CLASSES
        if counts.get(label, 0) < low_count_threshold
    ]

    return {
        "total_samples": len(samples),
        "num_classes_present": sum(1 for c in counts.values() if c > 0),
        "counts_per_class": counts,
        "scarce_classes": scarce_classes,
    }


def stratified_tile_split(
    samples: Sequence[TileSample],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[TileSample], List[TileSample]]:
    """Stratified per-class split into train and validation sets.

    For each class with >= 2 samples, assigns `round(n * val_ratio)` samples
    (clamped to `[1, n - 1]`) to validation and the rest to train.
    Classes with only 1 sample are placed in train.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    by_class: Dict[str, List[TileSample]] = defaultdict(list)
    for sample in samples:
        by_class[sample.label].append(sample)

    rng = np.random.default_rng(seed)
    train_samples: List[TileSample] = []
    val_samples: List[TileSample] = []

    for label in sorted(by_class.keys()):
        cls_samples = sorted(by_class[label], key=lambda s: str(s.path))
        n = len(cls_samples)
        if n == 0:
            continue
        if n == 1:
            train_samples.append(cls_samples[0])
            continue

        perm = rng.permutation(n)
        n_val = max(1, int(round(n * val_ratio)))
        n_val = min(n_val, n - 1)

        val_idx_set = {int(i) for i in perm[:n_val]}
        for idx, sample in enumerate(cls_samples):
            if idx in val_idx_set:
                val_samples.append(sample)
            else:
                train_samples.append(sample)

    return train_samples, val_samples


def parse_table_boxes_file(
    annotation_path: Path,
    actual_width: int,
    actual_height: int,
) -> List[TableBox]:
    """Parse a `<stem>_boxes.txt` file into axis-aligned `TableBox` records.

    Format:
    - First non-empty line: `<W>x<H>` (coordinates are rescaled proportionally if
      actual image dimensions differ from the header).
    - Remaining non-empty lines: `<label> x1,y1 x2,y2 x3,y3 x4,y4` (4 quad corners).
    - Files with only the `<W>x<H>` header produce an empty list (0-box negative frame).
    """
    ann_path = Path(annotation_path)
    if actual_width <= 0 or actual_height <= 0:
        raise ValueError(f"Invalid image dimensions {actual_width}x{actual_height} for {ann_path}")

    text = ann_path.read_text(encoding="utf-8-sig")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty table annotation file: {ann_path}")

    header_match = _BOX_HEADER_RE.match(lines[0])
    if header_match is None:
        raise ValueError(
            f"Invalid dimension header in {ann_path}: expected '<W>x<H>', got {lines[0]!r}"
        )
    hdr_w = int(header_match.group(1))
    hdr_h = int(header_match.group(2))
    if hdr_w <= 0 or hdr_h <= 0:
        raise ValueError(f"Non-positive header dimensions {hdr_w}x{hdr_h} in {ann_path}")

    sx = float(actual_width) / float(hdr_w)
    sy = float(actual_height) / float(hdr_h)

    boxes: List[TableBox] = []
    for line_idx, line in enumerate(lines[1:], start=2):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"Invalid box entry in {ann_path}:{line_idx}: expected '<label> x1,y1 x2,y2 x3,y3 x4,y4', got {line!r}"
            )
        label = parts[0]
        xs: List[float] = []
        ys: List[float] = []
        for corner in parts[1:]:
            xy = corner.split(",")
            if len(xy) != 2:
                raise ValueError(
                    f"Invalid corner coordinate {corner!r} in {ann_path}:{line_idx}"
                )
            try:
                px = float(xy[0]) * sx
                py = float(xy[1]) * sy
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric corner coordinate {corner!r} in {ann_path}:{line_idx}"
                ) from exc
            xs.append(px)
            ys.append(py)

        x1 = max(0.0, min(float(actual_width), min(xs)))
        y1 = max(0.0, min(float(actual_height), min(ys)))
        x2 = max(0.0, min(float(actual_width), max(xs)))
        y2 = max(0.0, min(float(actual_height), max(ys)))
        if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
            continue

        class_idx = TILE_TO_IDX.get(label, -1)
        boxes.append(
            TableBox(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                label=label,
                class_idx=class_idx,
            )
        )
    return boxes


def scan_table_dataset(data_dir: Path) -> List[TableSample]:
    """Scan `<table_dir>` for paired `<stem>_boxes.txt` and `<stem>_raw.<ext>` (or `<stem>.<ext>`).

    Accepts either the dataset root containing `table/` or an already-decomposed `table` directory.
    Empty 0-box frames (header-only `*_boxes.txt`) are kept as valid negative samples.
    """
    root = Path(data_dir)
    if (root / TABLE_DATASET_SUBDIR).is_dir():
        table_root = root / TABLE_DATASET_SUBDIR
    elif root.is_dir() and root.name == TABLE_DATASET_SUBDIR:
        table_root = root
    else:
        table_root = resolve_table_dataset_dir(root)

    ext_priority = {ext: rank for rank, ext in enumerate(_IMAGE_EXTENSIONS)}
    images_by_stem: Dict[str, Tuple[int, Path]] = {}
    ann_paths: List[Path] = []

    for entry in sorted(table_root.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        name_lower = entry.name.lower()
        if name_lower.endswith("_boxes.txt"):
            ann_paths.append(entry)
            continue
        ext_lower = entry.suffix.lower()
        if ext_lower in ext_priority:
            stem_key = entry.stem.lower()
            rank = ext_priority[ext_lower]
            prev = images_by_stem.get(stem_key)
            if prev is None or rank < prev[0]:
                images_by_stem[stem_key] = (rank, entry)

    samples: List[TableSample] = []
    for ann_path in ann_paths:
        stem = ann_path.name[: -len("_boxes.txt")]
        raw_match = images_by_stem.get(f"{stem}_raw".lower())
        fallback_match = images_by_stem.get(stem.lower())
        chosen = raw_match if raw_match is not None else fallback_match
        if chosen is None:
            raise FileNotFoundError(
                f"Missing paired image for table annotation {ann_path} "
                f"(expected '{stem}_raw.<ext>' or '{stem}.<ext>' in {table_root})."
            )
        img_path = chosen[1]
        img = read_image_bgr(img_path)
        actual_h, actual_w = int(img.shape[0]), int(img.shape[1])
        boxes = parse_table_boxes_file(ann_path, actual_w, actual_h)
        samples.append(
            TableSample(
                image_path=img_path,
                annotation_path=ann_path,
                width=actual_w,
                height=actual_h,
                boxes=boxes,
            )
        )
    return samples


def summarize_table_dataset(samples: Sequence[TableSample]) -> dict:
    """Compute summary statistics for full-table screenshots and tile box annotations."""
    counts_per_class: Dict[str, int] = {label: 0 for label in TILE_CLASSES}
    unknown_label_boxes = 0
    total_boxes = 0
    empty_images = 0
    non_empty_images = 0

    for sample in samples:
        if sample.boxes:
            non_empty_images += 1
        else:
            empty_images += 1
        for box in sample.boxes:
            total_boxes += 1
            if 0 <= box.class_idx < len(TILE_CLASSES):
                counts_per_class[TILE_CLASSES[box.class_idx]] += 1
            else:
                unknown_label_boxes += 1

    return {
        "total_images": len(samples),
        "non_empty_images": non_empty_images,
        "empty_images": empty_images,
        "total_boxes": total_boxes,
        "valid_tile_boxes": total_boxes - unknown_label_boxes,
        "unknown_label_boxes": unknown_label_boxes,
        "avg_boxes_per_image": round(total_boxes / len(samples), 2) if samples else 0.0,
        "num_classes_present": sum(1 for c in counts_per_class.values() if c > 0),
        "counts_per_class": counts_per_class,
    }


def _iterative_multilabel_split(
    samples: Sequence[TableSample],
    n_val: int,
    rng: np.random.Generator,
) -> Tuple[List[TableSample], List[TableSample]]:
    """Sechidis et al. iterative multi-label stratification over tile classes per image."""
    n = len(samples)
    if n == 0:
        return [], []
    if n_val <= 0:
        return list(samples), []
    if n_val >= n:
        return [], list(samples)

    n_train = n - n_val
    desired_size = [n_train, n_val]
    ratios = [float(n_train) / float(n), float(n_val) / float(n)]

    sample_labels: List[set] = []
    rem_by_lbl: Dict[int, set] = defaultdict(set)
    for idx, sample in enumerate(samples):
        lbls = {
            int(box.class_idx)
            for box in sample.boxes
            if 0 <= int(box.class_idx) < len(TILE_CLASSES)
        }
        if not lbls:
            lbls = {-1}
        sample_labels.append(lbls)
        for lbl in lbls:
            rem_by_lbl[lbl].add(idx)

    desired_lbl: Dict[int, List[float]] = {
        lbl: [len(idxs) * ratios[0], len(idxs) * ratios[1]]
        for lbl, idxs in rem_by_lbl.items()
    }

    unassigned = set(range(n))
    subsets: Tuple[List[int], List[int]] = ([], [])

    while unassigned:
        active_labels = [lbl for lbl, idxs in rem_by_lbl.items() if idxs]
        if not active_labels:
            for idx in sorted(unassigned):
                target = 0 if desired_size[0] >= desired_size[1] else 1
                if desired_size[target] <= 0:
                    target = 1 - target
                subsets[target].append(idx)
                desired_size[target] -= 1
            break

        min_count = min(len(rem_by_lbl[lbl]) for lbl in active_labels)
        rarest_candidates = sorted(
            lbl for lbl in active_labels if len(rem_by_lbl[lbl]) == min_count
        )
        chosen_lbl = rarest_candidates[int(rng.integers(0, len(rarest_candidates)))]

        cand_indices = sorted(rem_by_lbl[chosen_lbl])
        perm = rng.permutation(len(cand_indices))
        for p_idx in perm:
            idx = cand_indices[int(p_idx)]
            if idx not in unassigned:
                continue

            avail = [s for s in (0, 1) if desired_size[s] > 0]
            if len(avail) == 1:
                target = avail[0]
            else:
                d0, d1 = desired_lbl[chosen_lbl][0], desired_lbl[chosen_lbl][1]
                if abs(d0 - d1) > 1e-9:
                    target = 0 if d0 > d1 else 1
                elif desired_size[0] != desired_size[1]:
                    target = 0 if desired_size[0] > desired_size[1] else 1
                else:
                    target = int(rng.integers(0, 2))

            subsets[target].append(idx)
            desired_size[target] -= 1
            unassigned.remove(idx)
            for lbl in sample_labels[idx]:
                rem_by_lbl[lbl].discard(idx)
                desired_lbl[lbl][target] -= 1.0

    train_out = [samples[i] for i in sorted(subsets[0])]
    val_out = [samples[i] for i in sorted(subsets[1])]
    return train_out, val_out


def stratified_table_split(
    samples: Sequence[TableSample],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[TableSample], List[TableSample]]:
    """Stratified train/val split for full-table screenshots.

    Stratifies across:
    1. Empty (0-box negative) frames vs non-empty frames, AND
    2. Iterative multi-label stratification over the tile classes present in each non-empty frame.

    Guarantees >= 1 train and >= 1 val sample whenever `len(samples) >= 2`.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    ordered = sorted(samples, key=lambda s: str(s.image_path))
    total_n = len(ordered)
    if total_n == 0:
        return [], []
    if total_n == 1:
        return [ordered[0]], []

    rng = np.random.default_rng(seed)
    empty_samples = [s for s in ordered if not s.boxes]
    non_empty_samples = [s for s in ordered if s.boxes]

    n_empty = len(empty_samples)
    n_non_empty = len(non_empty_samples)

    if n_empty >= 2:
        n_val_empty = max(1, min(n_empty - 1, int(round(n_empty * val_ratio))))
    else:
        n_val_empty = 0

    if n_non_empty >= 2:
        n_val_ne = max(1, min(n_non_empty - 1, int(round(n_non_empty * val_ratio))))
    else:
        n_val_ne = 0

    # Handle exact edge case: 1 empty + 1 non-empty (total_n == 2)
    if (n_val_empty + n_val_ne) == 0:
        if n_empty == 1 and n_non_empty == 1:
            # Keep the non-empty frame in train and put the empty frame in val
            n_val_empty = 1
        elif n_non_empty >= 2:
            n_val_ne = 1
        else:
            n_val_empty = 1

    train_empty: List[TableSample] = []
    val_empty: List[TableSample] = []
    if n_empty > 0:
        perm = rng.permutation(n_empty)
        val_idx_set = {int(i) for i in perm[:n_val_empty]}
        for idx, sample in enumerate(empty_samples):
            if idx in val_idx_set:
                val_empty.append(sample)
            else:
                train_empty.append(sample)

    train_ne, val_ne = _iterative_multilabel_split(non_empty_samples, n_val_ne, rng)

    train_samples = sorted(train_ne + train_empty, key=lambda s: str(s.image_path))
    val_samples = sorted(val_ne + val_empty, key=lambda s: str(s.image_path))
    return train_samples, val_samples


def letterbox_square_rgb(
    bgr: np.ndarray,
    size: int = TILE_INPUT_SIZE,
    pad_color: Tuple[int, int, int] = DEFAULT_PAD_COLOR,
) -> np.ndarray:
    """Resize BGR crop or full table preserving aspect ratio onto a square RGB canvas."""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.ndim == 3 and bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

    src_h, src_w = bgr.shape[:2]
    if src_h <= 0 or src_w <= 0:
        raise ValueError(f"Invalid crop dimensions: {bgr.shape}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    scale = min(float(size) / float(src_h), float(size) / float(src_w))
    new_w = max(1, min(size, int(round(src_w * scale))))
    new_h = max(1, min(size, int(round(src_h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)

    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:, :, 0] = pad_color[0]
    canvas[:, :, 1] = pad_color[1]
    canvas[:, :, 2] = pad_color[2]

    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def normalize_rgb_chw(rgb_u8: np.ndarray) -> np.ndarray:
    """Normalize uint8 RGB image (H, W, 3) to float32 CHW tensor in [-1, 1]."""
    arr = (rgb_u8.astype(np.float32) / 255.0 - NORM_MEAN) / NORM_STD
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw, dtype=np.float32)


def _apply_affine_and_perspective(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    if h < 4 or w < 4:
        return img

    angle = float(rng.uniform(-8.0, 8.0))
    scale = float(rng.uniform(0.88, 1.12))
    shift_x = float(rng.uniform(-0.06, 0.06)) * w
    shift_y = float(rng.uniform(-0.06, 0.06)) * h

    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
    mat[0, 2] += shift_x
    mat[1, 2] += shift_y
    out = cv2.warpAffine(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if rng.random() < 0.4:
        jx = 0.04 * w
        jy = 0.04 * h
        src_pts = np.array(
            [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
            dtype=np.float32,
        )
        jitter = rng.uniform(-1.0, 1.0, size=(4, 2)).astype(np.float32)
        jitter[:, 0] *= jx
        jitter[:, 1] *= jy
        dst_pts = src_pts + jitter
        p_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        out = cv2.warpPerspective(
            out,
            p_mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return out


def _apply_photometric_effects(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.astype(np.float32)

    # Brightness and contrast variation
    alpha = float(rng.uniform(0.82, 1.18))
    beta = float(rng.uniform(-16.0, 16.0))
    out = np.clip(out * alpha + beta, 0.0, 255.0)

    # Warm gold or pink dora shimmer tint
    if rng.random() < 0.25:
        if rng.random() < 0.5:
            tint_bgr = np.array([35.0, 150.0, 235.0], dtype=np.float32)
        else:
            tint_bgr = np.array([185.0, 110.0, 240.0], dtype=np.float32)
        strength = float(rng.uniform(0.10, 0.28))
        out = out * (1.0 - strength) + tint_bgr.reshape(1, 1, 3) * strength

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    # Riichi / tsumogiri dimming in HSV value channel
    if rng.random() < 0.25:
        hsv = cv2.cvtColor(out_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(rng.uniform(0.65, 0.85)), 0.0, 255.0)
        out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Mild blur or low-resolution simulation
    if rng.random() < 0.30:
        h, w = out_u8.shape[:2]
        if rng.random() < 0.5 or min(h, w) < 12:
            k = 3 if rng.random() < 0.7 else 5
            out_u8 = cv2.GaussianBlur(out_u8, (k, k), sigmaX=0.0)
        else:
            down_scale = float(rng.uniform(0.50, 0.78))
            dw = max(4, int(round(w * down_scale)))
            dh = max(4, int(round(h * down_scale)))
            small = cv2.resize(out_u8, (dw, dh), interpolation=cv2.INTER_AREA)
            out_u8 = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Small random cutout (p=0.2, area 2-6%)
    if rng.random() < 0.20:
        h, w = out_u8.shape[:2]
        if h >= 8 and w >= 8:
            area_frac = float(rng.uniform(0.02, 0.06))
            target_area = max(4.0, h * w * area_frac)
            aspect = float(rng.uniform(0.5, 2.0))
            cut_h = max(2, min(h - 1, int(round(np.sqrt(target_area / aspect)))))
            cut_w = max(2, min(w - 1, int(round(np.sqrt(target_area * aspect)))))
            y0 = int(rng.integers(0, max(1, h - cut_h + 1)))
            x0 = int(rng.integers(0, max(1, w - cut_w + 1)))
            fill_val = rng.integers(20, 70, size=3, dtype=np.uint8)
            out_u8[y0 : y0 + cut_h, x0 : x0 + cut_w] = fill_val

    return out_u8


def augment_tile_bgr(bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply Mahjong-specific geometric and photometric augmentations to a BGR tile crop."""
    img = bgr.copy()
    rot_k = int(rng.integers(0, 4))
    if rot_k > 0:
        img = np.ascontiguousarray(np.rot90(img, rot_k))

    img = _apply_affine_and_perspective(img, rng)
    img = _apply_photometric_effects(img, rng)
    return img


def _apply_table_photometric_rgb(rgb_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply safe photometric jitter to a full-table RGB canvas without altering geometry."""
    out = rgb_u8.astype(np.float32)

    alpha = float(rng.uniform(0.86, 1.14))
    beta = float(rng.uniform(-14.0, 14.0))
    out = np.clip(out * alpha + beta, 0.0, 255.0)

    if rng.random() < 0.35:
        gains = rng.uniform(0.93, 1.07, size=(1, 1, 3)).astype(np.float32)
        out = np.clip(out * gains, 0.0, 255.0)

    out_u8 = out.astype(np.uint8)

    if rng.random() < 0.50:
        hsv = cv2.cvtColor(out_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.85, 1.15)), 0.0, 255.0)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(rng.uniform(0.85, 1.15)), 0.0, 255.0)
        out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if rng.random() < 0.20:
        out_u8 = cv2.GaussianBlur(out_u8, (3, 3), sigmaX=0.5)

    return out_u8


def letterbox_table_image_and_boxes(
    bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    class_ids: Optional[np.ndarray] = None,
    *,
    size: int = DETECTOR_INPUT_SIZE,
    pad_color: Tuple[int, int, int] = DEFAULT_PAD_COLOR,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Deterministic inference-parity letterbox of a full-table BGR image and its xyxy boxes."""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.ndim == 3 and bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

    src_h, src_w = bgr.shape[:2]
    if src_h <= 0 or src_w <= 0:
        raise ValueError(f"Invalid table image dimensions: {bgr.shape}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    scale = min(float(size) / float(src_h), float(size) / float(src_w))
    new_w = max(1, min(size, int(round(src_w * scale))))
    new_h = max(1, min(size, int(round(src_h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)

    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:, :, 0] = pad_color[0]
    canvas[:, :, 1] = pad_color[1]
    canvas[:, :, 2] = pad_color[2]

    pad_y = (size - new_h) // 2
    pad_x = (size - new_w) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        empty_boxes = np.zeros((0, 4), dtype=np.float32)
        empty_cls = np.zeros((0,), dtype=np.int64) if class_ids is not None else None
        return canvas, empty_boxes, empty_cls

    sx = float(new_w) / float(src_w)
    sy = float(new_h) / float(src_h)
    boxes_in = np.asarray(boxes_xyxy, dtype=np.float32)
    cls_in = np.asarray(class_ids, dtype=np.int64) if class_ids is not None else None

    out_boxes: List[List[float]] = []
    out_cls: List[int] = []
    for i, box in enumerate(boxes_in):
        x1 = max(0.0, min(float(size), float(box[0]) * sx + float(pad_x)))
        y1 = max(0.0, min(float(size), float(box[1]) * sy + float(pad_y)))
        x2 = max(0.0, min(float(size), float(box[2]) * sx + float(pad_x)))
        y2 = max(0.0, min(float(size), float(box[3]) * sy + float(pad_y)))
        if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
            continue
        out_boxes.append([x1, y1, x2, y2])
        if cls_in is not None:
            out_cls.append(int(cls_in[i]))

    boxes_arr = np.asarray(out_boxes, dtype=np.float32) if out_boxes else np.zeros((0, 4), dtype=np.float32)
    cls_arr = (
        (np.asarray(out_cls, dtype=np.int64) if out_cls else np.zeros((0,), dtype=np.int64))
        if cls_in is not None
        else None
    )
    return canvas, boxes_arr, cls_arr


def augment_table_image_and_boxes(
    bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    class_ids: Optional[np.ndarray],
    rng: np.random.Generator,
    *,
    size: int = DETECTOR_INPUT_SIZE,
    pad_color: Tuple[int, int, int] = DEFAULT_PAD_COLOR,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Apply safe scale/translate letterbox jitter and photometric jitter to a full-table image.

    Avoids horizontal/vertical flips that would mirror Mahjong tile glyphs.
    """
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.ndim == 3 and bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

    src_h, src_w = bgr.shape[:2]
    if src_h <= 0 or src_w <= 0:
        raise ValueError(f"Invalid table image dimensions: {bgr.shape}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    base_scale = min(float(size) / float(src_h), float(size) / float(src_w))
    jitter_scale = float(rng.uniform(0.82, 1.15))
    eff_scale = base_scale * jitter_scale
    scaled_w = max(1, int(round(src_w * eff_scale)))
    scaled_h = max(1, int(round(src_h * eff_scale)))
    interp = cv2.INTER_AREA if eff_scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (scaled_w, scaled_h), interpolation=interp)

    eff_pad = pad_color
    if rng.random() < 0.30:
        jitter_pad = rng.integers(-15, 16, size=3)
        eff_pad = (
            int(np.clip(pad_color[0] + int(jitter_pad[0]), 0, 255)),
            int(np.clip(pad_color[1] + int(jitter_pad[1]), 0, 255)),
            int(np.clip(pad_color[2] + int(jitter_pad[2]), 0, 255)),
        )

    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:, :, 0] = eff_pad[0]
    canvas[:, :, 1] = eff_pad[1]
    canvas[:, :, 2] = eff_pad[2]

    dx = float(rng.uniform(-0.08, 0.08)) * float(size)
    dy = float(rng.uniform(-0.08, 0.08)) * float(size)
    off_x = int(round((float(size) - float(scaled_w)) * 0.5 + dx))
    off_y = int(round((float(size) - float(scaled_h)) * 0.5 + dy))

    dst_x1 = max(0, off_x)
    dst_y1 = max(0, off_y)
    dst_x2 = min(size, off_x + scaled_w)
    dst_y2 = min(size, off_y + scaled_h)
    if dst_x2 > dst_x1 and dst_y2 > dst_y1:
        src_x1 = dst_x1 - off_x
        src_y1 = dst_y1 - off_y
        src_x2 = src_x1 + (dst_x2 - dst_x1)
        src_y2 = src_y1 + (dst_y2 - dst_y1)
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = resized[src_y1:src_y2, src_x1:src_x2]

    canvas = _apply_table_photometric_rgb(canvas, rng)

    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        empty_boxes = np.zeros((0, 4), dtype=np.float32)
        empty_cls = np.zeros((0,), dtype=np.int64) if class_ids is not None else None
        return canvas, empty_boxes, empty_cls

    sx = float(scaled_w) / float(src_w)
    sy = float(scaled_h) / float(src_h)
    boxes_in = np.asarray(boxes_xyxy, dtype=np.float32)
    cls_in = np.asarray(class_ids, dtype=np.int64) if class_ids is not None else None

    out_boxes: List[List[float]] = []
    out_cls: List[int] = []
    for i, box in enumerate(boxes_in):
        nx1 = float(box[0]) * sx + float(off_x)
        ny1 = float(box[1]) * sy + float(off_y)
        nx2 = float(box[2]) * sx + float(off_x)
        ny2 = float(box[3]) * sy + float(off_y)
        orig_area = max(1e-6, max(0.0, nx2 - nx1) * max(0.0, ny2 - ny1))

        cx1 = max(0.0, min(float(size), nx1))
        cy1 = max(0.0, min(float(size), ny1))
        cx2 = max(0.0, min(float(size), nx2))
        cy2 = max(0.0, min(float(size), ny2))
        cw = cx2 - cx1
        ch = cy2 - cy1
        if cw < 4.0 or ch < 4.0 or ((cw * ch) / orig_area) < 0.35:
            continue

        out_boxes.append([cx1, cy1, cx2, cy2])
        if cls_in is not None:
            out_cls.append(int(cls_in[i]))

    boxes_arr = np.asarray(out_boxes, dtype=np.float32) if out_boxes else np.zeros((0, 4), dtype=np.float32)
    cls_arr = (
        (np.asarray(out_cls, dtype=np.int64) if out_cls else np.zeros((0,), dtype=np.int64))
        if cls_in is not None
        else None
    )
    return canvas, boxes_arr, cls_arr


def _gaussian_radius(det_h: float, det_w: float, min_overlap: float = 0.7) -> int:
    a1 = 1.0
    b1 = det_h + det_w
    c1 = det_w * det_h * (1.0 - min_overlap) / (1.0 + min_overlap)
    sq1 = float(np.sqrt(max(0.0, b1 * b1 - 4.0 * a1 * c1)))
    r1 = (b1 + sq1) / 2.0

    a2 = 4.0
    b2 = 2.0 * (det_h + det_w)
    c2 = (1.0 - min_overlap) * det_w * det_h
    sq2 = float(np.sqrt(max(0.0, b2 * b2 - 4.0 * a2 * c2)))
    r2 = (b2 + sq2) / 2.0

    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (det_h + det_w)
    c3 = (min_overlap - 1.0) * det_w * det_h
    sq3 = float(np.sqrt(max(0.0, b3 * b3 - 4.0 * a3 * c3)))
    r3 = (b3 + sq3) / 2.0

    return max(1, int(min(r1, r2, r3)))


def _draw_gaussian_2d(heatmap: np.ndarray, center_x: int, center_y: int, radius: int) -> None:
    fm_h, fm_w = heatmap.shape
    diameter = 2 * radius + 1
    sigma = max(0.8, diameter / 6.0)
    ys = np.arange(-radius, radius + 1, dtype=np.float32)[:, None]
    xs = np.arange(-radius, radius + 1, dtype=np.float32)[None, :]
    gaussian = np.exp(-(xs * xs + ys * ys) / (2.0 * sigma * sigma)).astype(np.float32)

    left = min(center_x, radius)
    right = min(fm_w - center_x, radius + 1)
    top = min(center_y, radius)
    bottom = min(fm_h - center_y, radius + 1)

    if left + right <= 0 or top + bottom <= 0:
        return

    masked_hm = heatmap[
        center_y - top : center_y + bottom,
        center_x - left : center_x + right,
    ]
    masked_g = gaussian[
        radius - top : radius + bottom,
        radius - left : radius + right,
    ]
    np.maximum(masked_hm, masked_g, out=masked_hm)


def encode_centernet_targets(
    boxes_xyxy: np.ndarray,
    class_ids: Optional[np.ndarray] = None,
    img_size: int = DETECTOR_INPUT_SIZE,
    stride: int = DETECTOR_STRIDE,
    num_classes: int = len(TILE_CLASSES),
    *,
    class_agnostic: bool = False,
) -> Dict[str, np.ndarray]:
    """Encode xyxy boxes (and optional 0..36 class IDs) into CenterNet dense feature-map targets.

    - When `class_agnostic=True` (locator): ignores `class_ids` completely, encodes every valid box
      into `heatmap`, `box_reg`, and `pos_mask`, and omits `cls_target`.
    - When `class_agnostic=False` (detector): encodes boxes whose `class_id` lies in `[0, num_classes)`
      into `heatmap`, `box_reg`, `cls_target`, and `pos_mask`.
    """
    fm_size = img_size // stride
    heatmap = np.zeros((1, fm_size, fm_size), dtype=np.float32)
    box_reg = np.zeros((4, fm_size, fm_size), dtype=np.float32)
    pos_mask = np.zeros((1, fm_size, fm_size), dtype=np.float32)
    cls_target = None if class_agnostic else np.full((fm_size, fm_size), -100, dtype=np.int64)

    def _pack() -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {
            "heatmap": heatmap,
            "box_reg": box_reg,
            "pos_mask": pos_mask,
        }
        if cls_target is not None:
            out["cls_target"] = cls_target
        return out

    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return _pack()

    boxes = np.asarray(boxes_xyxy, dtype=np.float32)
    if class_agnostic:
        for box in boxes:
            x1, y1, x2, y2 = [float(v) for v in box]
            if x2 <= x1 or y2 <= y1:
                continue
            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)
            cx_fm = ((x1 + x2) * 0.5) / float(stride)
            cy_fm = ((y1 + y2) * 0.5) / float(stride)
            ix = max(0, min(fm_size - 1, int(cx_fm)))
            iy = max(0, min(fm_size - 1, int(cy_fm)))

            radius = _gaussian_radius(h / float(stride), w / float(stride), min_overlap=0.7)
            _draw_gaussian_2d(heatmap[0], ix, iy, radius)
            heatmap[0, iy, ix] = 1.0

            box_reg[0, iy, ix] = cx_fm - float(ix)
            box_reg[1, iy, ix] = cy_fm - float(iy)
            box_reg[2, iy, ix] = float(np.log(max(w / float(stride), 1e-4)))
            box_reg[3, iy, ix] = float(np.log(max(h / float(stride), 1e-4)))
            pos_mask[0, iy, ix] = 1.0
        return _pack()

    if class_ids is None:
        raise ValueError("class_ids is required when class_agnostic=False")
    classes = np.asarray(class_ids, dtype=np.int64)

    for box, cls_id in zip(boxes, classes):
        if not (0 <= int(cls_id) < num_classes):
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        if x2 <= x1 or y2 <= y1:
            continue
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        cx_fm = ((x1 + x2) * 0.5) / float(stride)
        cy_fm = ((y1 + y2) * 0.5) / float(stride)
        ix = max(0, min(fm_size - 1, int(cx_fm)))
        iy = max(0, min(fm_size - 1, int(cy_fm)))

        radius = _gaussian_radius(h / float(stride), w / float(stride), min_overlap=0.7)
        _draw_gaussian_2d(heatmap[0], ix, iy, radius)
        heatmap[0, iy, ix] = 1.0

        box_reg[0, iy, ix] = cx_fm - float(ix)
        box_reg[1, iy, ix] = cy_fm - float(iy)
        box_reg[2, iy, ix] = float(np.log(max(w / float(stride), 1e-4)))
        box_reg[3, iy, ix] = float(np.log(max(h / float(stride), 1e-4)))

        assert cls_target is not None
        cls_target[iy, ix] = int(cls_id)
        pos_mask[0, iy, ix] = 1.0

    return _pack()


def compute_class_weights(
    samples: Sequence[TileSample],
    num_classes: int = len(CLASSIFIER_CLASSES),
) -> np.ndarray:
    """Compute inverse-sqrt frequency class weights normalized to mean 1.0."""
    counts = np.zeros(num_classes, dtype=np.float64)
    for sample in samples:
        if 0 <= sample.class_idx < num_classes:
            counts[sample.class_idx] += 1.0

    safe_counts = np.maximum(counts, 1.0)
    weights = 1.0 / np.sqrt(safe_counts)
    mean_w = float(weights.mean())
    if mean_w > 0.0:
        weights = weights / mean_w
    return weights.astype(np.float32)


def _cleanup_shared_memory(shm: SharedMemory, unlink: bool) -> None:
    try:
        shm.close()
    except Exception:
        pass
    if unlink:
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass


class SharedEpochCounter:
    """Cross-process int64 epoch counter safe for `spawn` + `persistent_workers=True` DataLoaders."""

    def __init__(self, initial: int = 0, shm_name: Optional[str] = None) -> None:
        self._value: int = int(initial)
        self._shm_name: Optional[str] = shm_name
        self._shm: Optional[SharedMemory] = None
        self._owner: bool = False
        self._finalizer = None

        if shm_name is None:
            try:
                shm = SharedMemory(create=True, size=8)
                struct.pack_into("<q", shm.buf, 0, self._value)
                self._shm = shm
                self._shm_name = shm.name
                self._owner = True
                self._finalizer = weakref.finalize(self, _cleanup_shared_memory, shm, True)
            except Exception:
                self._shm = None
                self._shm_name = None
                self._owner = False

    def _ensure_attached(self) -> Optional[SharedMemory]:
        if self._shm is not None:
            return self._shm
        if self._shm_name is None:
            return None
        try:
            shm = SharedMemory(name=self._shm_name, create=False)
            self._shm = shm
            self._owner = False
            self._finalizer = weakref.finalize(self, _cleanup_shared_memory, shm, False)
            return shm
        except Exception:
            return None

    @property
    def shm_name(self) -> Optional[str]:
        return self._shm_name

    def get(self) -> int:
        shm = self._ensure_attached()
        if shm is not None:
            try:
                return int(struct.unpack_from("<q", shm.buf, 0)[0])
            except Exception:
                return self._value
        return self._value

    def set(self, value: int) -> None:
        val = int(value)
        self._value = val
        shm = self._ensure_attached()
        if shm is not None:
            try:
                struct.pack_into("<q", shm.buf, 0, val)
            except Exception:
                pass

    def close(self) -> None:
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        self._shm = None


class TileClassificationDataset:
    """Lazy-PyTorch map-style dataset for 64x64 Mahjong tile classification."""

    def __init__(
        self,
        samples: Sequence[TileSample],
        augment: bool = False,
        size: int = TILE_INPUT_SIZE,
        seed: int = 42,
        cache_images: bool = True,
        precompute_tensors: bool = False,
        _epoch_shm_name: Optional[str] = None,
        _initial_epoch: int = 0,
    ) -> None:
        import torch  # noqa: F401 - fail-fast check without storing unpicklable module ref

        self.samples: List[TileSample] = list(samples)
        self.augment = bool(augment)
        self.size = int(size)
        self.seed = int(seed)
        self.cache_images = bool(cache_images)
        self.precompute_tensors = bool(precompute_tensors) and (not self.augment)
        self._epoch_counter = SharedEpochCounter(
            initial=_initial_epoch,
            shm_name=_epoch_shm_name,
        )
        # Process-local lazy RAM cache (populated once per worker, zero pickle bloat on spawn)
        self._bgr_cache: Dict[Path, np.ndarray] = {}
        self._tensor_cache: Optional[List[np.ndarray]] = None

        if self.precompute_tensors:
            self._tensor_cache = [
                normalize_rgb_chw(letterbox_square_rgb(read_image_bgr(s.path), size=self.size))
                for s in self.samples
            ]

    @property
    def _epoch(self) -> int:
        return self._epoch_counter.get()

    @_epoch.setter
    def _epoch(self, value: int) -> None:
        self._epoch_counter.set(int(value))

    def set_epoch(self, epoch: int) -> None:
        """Update epoch offset across main and persistent DataLoader worker processes."""
        self._epoch_counter.set(int(epoch))

    def close(self) -> None:
        """Release shared-memory epoch resources held by this dataset."""
        self._epoch_counter.close()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        import torch

        sample = self.samples[idx]
        if self._tensor_cache is not None:
            return torch.from_numpy(self._tensor_cache[idx]), int(sample.class_idx)

        if self.cache_images:
            bgr = self._bgr_cache.get(sample.path)
            if bgr is None:
                bgr = read_image_bgr(sample.path)
                self._bgr_cache[sample.path] = bgr
        else:
            bgr = read_image_bgr(sample.path)

        if self.augment:
            rng = np.random.default_rng()
            bgr = augment_tile_bgr(bgr, rng)
        rgb_sq = letterbox_square_rgb(bgr, size=self.size)
        chw = normalize_rgb_chw(rgb_sq)
        return torch.from_numpy(chw), int(sample.class_idx)


def _rebuild_tile_torch_dataset(
    samples: Sequence[TileSample],
    augment: bool,
    size: int,
    seed: int,
    epoch: int,
    cache_images: bool = True,
    precompute_tensors: bool = False,
    epoch_shm_name: Optional[str] = None,
):
    return build_tile_torch_dataset(
        samples=samples,
        augment=augment,
        size=size,
        seed=seed,
        cache_images=cache_images,
        precompute_tensors=precompute_tensors,
        _epoch_shm_name=epoch_shm_name,
        _initial_epoch=epoch,
    )


def build_tile_torch_dataset(
    samples: Sequence[TileSample],
    augment: bool = False,
    size: int = TILE_INPUT_SIZE,
    seed: int = 42,
    cache_images: bool = True,
    precompute_tensors: bool = False,
    _epoch_shm_name: Optional[str] = None,
    _initial_epoch: int = 0,
):
    """Create a `torch.utils.data.Dataset` wrapping `TileClassificationDataset`."""
    from torch.utils.data import Dataset

    class _TorchTileDataset(TileClassificationDataset, Dataset):
        def __reduce__(self):
            return (
                _rebuild_tile_torch_dataset,
                (
                    self.samples,
                    self.augment,
                    self.size,
                    self.seed,
                    self._epoch,
                    self.cache_images,
                    self.precompute_tensors,
                    self._epoch_counter.shm_name,
                ),
            )

    return _TorchTileDataset(
        samples=samples,
        augment=augment,
        size=size,
        seed=seed,
        cache_images=cache_images,
        precompute_tensors=precompute_tensors,
        _epoch_shm_name=_epoch_shm_name,
        _initial_epoch=_initial_epoch,
    )


class TableBoardDataset:
    """Lazy-PyTorch map-style dataset for 640x640 real Mahjong table screenshots.

    - Detector mode (`class_agnostic=False`): encodes valid 37-class MPSZ tile labels and boxes
      into (`heatmap`, `box_reg`, `cls_target`, `pos_mask`).
    - Locator mode (`class_agnostic=True`): ignores tile face labels completely and encodes all
      valid boxes into (`heatmap`, `box_reg`, `pos_mask`).
    """

    def __init__(
        self,
        samples: Sequence[TableSample],
        *,
        class_agnostic: bool = False,
        augment: bool = False,
        img_size: int = DETECTOR_INPUT_SIZE,
        stride: int = DETECTOR_STRIDE,
        seed: int = 42,
        cache_images: bool = True,
        precompute_tensors: bool = False,
        _epoch_shm_name: Optional[str] = None,
        _initial_epoch: int = 0,
    ) -> None:
        import torch  # noqa: F401 - fail-fast check without storing unpicklable module ref

        self.samples: List[TableSample] = list(samples)
        self.class_agnostic = bool(class_agnostic)
        self.augment = bool(augment)
        self.img_size = int(img_size)
        self.stride = int(stride)
        self.seed = int(seed)
        self.cache_images = bool(cache_images)
        self.precompute_tensors = bool(precompute_tensors) and (not self.augment)
        self._epoch_counter = SharedEpochCounter(
            initial=_initial_epoch,
            shm_name=_epoch_shm_name,
        )
        self._bgr_cache: Dict[Path, np.ndarray] = {}
        self._precomputed: Optional[List[Tuple[np.ndarray, Dict[str, np.ndarray]]]] = None

        if self.precompute_tensors:
            self._precomputed = [self._prepare_numpy_item(idx) for idx in range(len(self.samples))]

    @property
    def _epoch(self) -> int:
        return self._epoch_counter.get()

    @_epoch.setter
    def _epoch(self, value: int) -> None:
        self._epoch_counter.set(int(value))

    def set_epoch(self, epoch: int) -> None:
        """Update epoch seed offset across main and persistent DataLoader worker processes."""
        self._epoch_counter.set(int(epoch))

    def close(self) -> None:
        """Release shared-memory epoch resources held by this dataset."""
        self._epoch_counter.close()

    def __len__(self) -> int:
        return len(self.samples)

    def _extract_raw_boxes_and_classes(
        self, sample: TableSample
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if not sample.boxes:
            empty_boxes = np.zeros((0, 4), dtype=np.float32)
            empty_cls = None if self.class_agnostic else np.zeros((0,), dtype=np.int64)
            return empty_boxes, empty_cls

        if self.class_agnostic:
            coords = [[b.x1, b.y1, b.x2, b.y2] for b in sample.boxes]
            return np.asarray(coords, dtype=np.float32), None

        coords = []
        cls_ids = []
        num_tile_classes = len(TILE_CLASSES)
        for box in sample.boxes:
            if 0 <= int(box.class_idx) < num_tile_classes:
                coords.append([box.x1, box.y1, box.x2, box.y2])
                cls_ids.append(int(box.class_idx))
        if not coords:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        return np.asarray(coords, dtype=np.float32), np.asarray(cls_ids, dtype=np.int64)

    def _prepare_numpy_item(self, idx: int) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        sample = self.samples[idx]
        if self.cache_images:
            bgr = self._bgr_cache.get(sample.image_path)
            if bgr is None:
                bgr = read_image_bgr(sample.image_path)
                self._bgr_cache[sample.image_path] = bgr
        else:
            bgr = read_image_bgr(sample.image_path)

        raw_boxes, raw_cls = self._extract_raw_boxes_and_classes(sample)
        if self.augment:
            rng = np.random.default_rng(self.seed + self._epoch * 100003 + idx)
            rgb_u8, boxes_out, cls_out = augment_table_image_and_boxes(
                bgr,
                raw_boxes,
                raw_cls,
                rng=rng,
                size=self.img_size,
                pad_color=DEFAULT_PAD_COLOR,
            )
        else:
            rgb_u8, boxes_out, cls_out = letterbox_table_image_and_boxes(
                bgr,
                raw_boxes,
                raw_cls,
                size=self.img_size,
                pad_color=DEFAULT_PAD_COLOR,
            )

        img_chw = normalize_rgb_chw(rgb_u8)
        targets_np = encode_centernet_targets(
            boxes_out,
            cls_out,
            img_size=self.img_size,
            stride=self.stride,
            num_classes=len(TILE_CLASSES),
            class_agnostic=self.class_agnostic,
        )
        return img_chw, targets_np

    def __getitem__(self, idx: int):
        import torch

        if self._precomputed is not None:
            img_chw, targets_np = self._precomputed[idx]
        else:
            img_chw, targets_np = self._prepare_numpy_item(idx)

        targets_torch = {key: torch.from_numpy(val) for key, val in targets_np.items()}
        return torch.from_numpy(img_chw), targets_torch


def _rebuild_table_board_torch_dataset(
    samples: Sequence[TableSample],
    class_agnostic: bool,
    augment: bool,
    img_size: int,
    stride: int,
    seed: int,
    epoch: int,
    cache_images: bool = True,
    precompute_tensors: bool = False,
    epoch_shm_name: Optional[str] = None,
):
    return build_table_board_torch_dataset(
        samples=samples,
        class_agnostic=class_agnostic,
        augment=augment,
        img_size=img_size,
        stride=stride,
        seed=seed,
        cache_images=cache_images,
        precompute_tensors=precompute_tensors,
        _epoch_shm_name=epoch_shm_name,
        _initial_epoch=epoch,
    )


def build_table_board_torch_dataset(
    samples: Sequence[TableSample],
    *,
    class_agnostic: bool = False,
    augment: bool = False,
    img_size: int = DETECTOR_INPUT_SIZE,
    stride: int = DETECTOR_STRIDE,
    seed: int = 42,
    cache_images: bool = True,
    precompute_tensors: bool = False,
    _epoch_shm_name: Optional[str] = None,
    _initial_epoch: int = 0,
):
    """Create a `torch.utils.data.Dataset` wrapping `TableBoardDataset`."""
    from torch.utils.data import Dataset

    class _TorchTableBoardDataset(TableBoardDataset, Dataset):
        def __reduce__(self):
            return (
                _rebuild_table_board_torch_dataset,
                (
                    self.samples,
                    self.class_agnostic,
                    self.augment,
                    self.img_size,
                    self.stride,
                    self.seed,
                    self._epoch,
                    self.cache_images,
                    self.precompute_tensors,
                    self._epoch_counter.shm_name,
                ),
            )

    return _TorchTableBoardDataset(
        samples=samples,
        class_agnostic=class_agnostic,
        augment=augment,
        img_size=img_size,
        stride=stride,
        seed=seed,
        cache_images=cache_images,
        precompute_tensors=precompute_tensors,
        _epoch_shm_name=_epoch_shm_name,
        _initial_epoch=_initial_epoch,
    )
