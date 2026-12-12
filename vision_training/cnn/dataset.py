"""Dataset scanning, splitting, preprocessing, and augmentation for Mahjong tile CNNs."""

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
    NORM_MEAN,
    NORM_STD,
    TABLE_DATASET_SUBDIR,
    TILE_DATASET_SUBDIR,
    TILE_INPUT_SIZE,
)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
_ROT90L_SUFFIX_RE = re.compile(r"_rot90l(?:_\d+)?$")


@dataclass
class TileSample:
    """Metadata record for a single tile crop in the training dataset."""

    path: Path
    label: str
    class_idx: int
    base_group: str
    is_rot90l: bool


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


def extract_base_stem(filename: str) -> str:
    """Strip `_rot90l` (and optional `_<digits>`) suffix from stem for leak-free splitting."""
    stem = Path(filename).stem
    return _ROT90L_SUFFIX_RE.sub("", stem)


def is_rot90l_filename(filename: str) -> bool:
    """Return True if filename stem carries a `_rot90l` suffix."""
    stem = Path(filename).stem
    return bool(_ROT90L_SUFFIX_RE.search(stem))


def resolve_tile_dataset_dir(data_dir: Path) -> Path:
    """Resolve the directory holding the 38 `<label>/` tile class folders.

    Supports both `<data_dir>/tile/<label>/` (canonical layout alongside `table/`)
    and `<data_dir>/<label>/` (direct tile root or legacy flat layout).
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    tile_dir = root / TILE_DATASET_SUBDIR
    if tile_dir.is_dir():
        return tile_dir
    return root


def resolve_table_dataset_dir(data_dir: Path) -> Optional[Path]:
    """Resolve the directory holding full-table images and box annotations (`table/`).

    Returns `<data_dir>/table` if present, `<data_dir>` if it is itself named `table`,
    or `None` if no `table/` directory exists under `<data_dir>`.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    table_dir = root / TABLE_DATASET_SUBDIR
    if table_dir.is_dir():
        return table_dir
    if root.name == TABLE_DATASET_SUBDIR:
        return root
    return None


def scan_tile_dataset(data_dir: Path) -> List[TileSample]:
    """Scan `<tile_root>/<label>/*.png` across all 38 classifier classes."""
    tile_root = resolve_tile_dataset_dir(data_dir)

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
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
            ),
            key=lambda p: p.name,
        )
        for img_path in files:
            samples.append(
                TileSample(
                    path=img_path,
                    label=label,
                    class_idx=class_idx,
                    base_group=extract_base_stem(img_path.name),
                    is_rot90l=is_rot90l_filename(img_path.name),
                )
            )
    return samples


def summarize_dataset(samples: Sequence[TileSample], low_group_threshold: int = 20) -> dict:
    """Compute per-class sample counts, unique base groups, and scarce classes."""
    counts: Dict[str, int] = {label: 0 for label in CLASSIFIER_CLASSES}
    groups_by_class: Dict[str, set] = {label: set() for label in CLASSIFIER_CLASSES}
    rot90l_count = 0

    for sample in samples:
        if sample.label not in counts:
            counts[sample.label] = 0
            groups_by_class[sample.label] = set()
        counts[sample.label] += 1
        groups_by_class[sample.label].add(sample.base_group)
        if sample.is_rot90l:
            rot90l_count += 1

    unique_groups: Dict[str, int] = {
        label: len(groups_by_class[label]) for label in counts
    }
    scarce_classes = [
        label
        for label in CLASSIFIER_CLASSES
        if unique_groups.get(label, 0) < low_group_threshold
    ]

    return {
        "total_samples": len(samples),
        "rot90l_samples": rot90l_count,
        "num_classes_present": sum(1 for c in counts.values() if c > 0),
        "counts_per_class": counts,
        "unique_groups_per_class": unique_groups,
        "scarce_classes": scarce_classes,
    }


def stratified_group_split(
    samples: Sequence[TileSample],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[TileSample], List[TileSample]]:
    """Split samples per class by `base_group` with zero group leakage between train and val."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    by_class_group: Dict[str, Dict[str, List[TileSample]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for sample in samples:
        by_class_group[sample.label][sample.base_group].append(sample)

    rng = np.random.default_rng(seed)
    train_samples: List[TileSample] = []
    val_samples: List[TileSample] = []

    for label in sorted(by_class_group.keys()):
        group_map = by_class_group[label]
        group_names = sorted(group_map.keys())
        n_groups = len(group_names)
        if n_groups == 0:
            continue
        if n_groups == 1:
            train_samples.extend(group_map[group_names[0]])
            continue

        perm = rng.permutation(n_groups)
        shuffled_groups = [group_names[int(i)] for i in perm]
        n_val = max(1, int(round(n_groups * val_ratio)))
        n_val = min(n_val, n_groups - 1)

        val_group_set = set(shuffled_groups[:n_val])
        for grp in group_names:
            target = val_samples if grp in val_group_set else train_samples
            target.extend(group_map[grp])

    return train_samples, val_samples


def letterbox_square_rgb(
    bgr: np.ndarray,
    size: int = TILE_INPUT_SIZE,
    pad_color: Tuple[int, int, int] = DEFAULT_PAD_COLOR,
) -> np.ndarray:
    """Resize BGR crop preserving aspect ratio onto a square RGB canvas."""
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
