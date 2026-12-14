#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit, audit, packaging, and PyTorch/ONNX parity tests for the CNN pipeline.

Pure-Python/OpenCV tests run cleanly in `.venv` without PyTorch or ONNX.
PyTorch + ONNX + `cv2.dnn` parity tests are gated on `HAS_TORCH` / `HAS_ONNX`
so they execute automatically in Colab (or local GPU environments with torch+onnx).
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import os
import pickle
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np

TEST_DIR = Path(__file__).resolve().parent
VISION_DIR = TEST_DIR.parent
REPO_ROOT = VISION_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HAS_TORCH: bool = importlib.util.find_spec("torch") is not None
HAS_ONNX: bool = importlib.util.find_spec("onnx") is not None

from vision_training.cnn.constants import (  # noqa: E402
    ALLOWED_CONFIG_KEYS,
    BAD_CLASS,
    CLASSIFIER_CLASSES,
    DEFAULT_PAD_COLOR,
    DEFAULT_TILE_BLOCK_TYPE,
    DEFAULT_TILE_DROPOUT_LIGHTWEIGHT,
    DEFAULT_TILE_DROPOUT_STANDARD,
    DEFAULT_TILE_WIDTH_MULT,
    DETECTOR_INPUT_SIZE,
    DETECTOR_STRIDE,
    DETECTOR_TRAINING_PARAMS,
    LEGACY_TILE_BLOCK_TYPE,
    LEGACY_TILE_WIDTH_MULT,
    LOCATOR_BASE_CHANNELS,
    LOCATOR_FPN_CHANNELS,
    LOCATOR_INPUT_SIZE,
    LOCATOR_OUTPUT_NAMES,
    LOCATOR_STRIDE,
    LOCATOR_TRAINING_PARAMS,
    POSITIVE_INT_CONFIG_KEYS,
    TABLE_DATASET_SUBDIR,
    TILE_CLASSES,
    TILE_DATASET_SUBDIR,
    TILE_INPUT_SIZE,
    TILE_TRAINING_PARAMS,
    VALID_TILE_BLOCK_TYPES,
    VALID_TRAINING_PRECISIONS,
    VALID_TRAINING_STAGES,
    format_training_stages,
    parse_training_stages,
    required_training_params_for_stage,
    validate_training_config,
)
from vision_training.cnn.models import (  # noqa: E402
    describe_tile_cnn_architecture,
    resolve_tile_dropout,
)
from vision_training.cnn.dataset import (  # noqa: E402
    TableBoardDataset,
    TableBox,
    TableSample,
    TileSample,
    augment_table_image_and_boxes,
    compute_class_weights,
    encode_centernet_targets,
    letterbox_square_rgb,
    letterbox_table_image_and_boxes,
    normalize_rgb_chw,
    parse_table_boxes_file,
    read_image_bgr,
    resolve_table_dataset_dir,
    resolve_tile_dataset_dir,
    scan_table_dataset,
    scan_tile_dataset,
    stratified_table_split,
    stratified_tile_split,
    summarize_dataset,
    summarize_table_dataset,
    write_image_png,
)
try:
    from vision_training.infer_screenshot import (  # noqa: E402
        BoardDetectorBackend,
        TileCnnBackend,
        TileDetection,
        annotate_detections_on_image,
        decode_detector_outputs,
    )
    _HAS_INFER_SCREENSHOT = True
except ImportError:
    BoardDetectorBackend = None  # type: ignore[assignment]
    TileCnnBackend = None  # type: ignore[assignment]
    TileDetection = None  # type: ignore[assignment]
    annotate_detections_on_image = None  # type: ignore[assignment]
    decode_detector_outputs = None  # type: ignore[assignment]
    _HAS_INFER_SCREENSHOT = False


def _make_synthetic_tile_bgr(
    height: int = 60,
    width: int = 39,
    color_bgr: Tuple[int, int, int] = (40, 120, 220),
    seed: int = 7,
) -> np.ndarray:
    """Create a deterministic BGR crop with distinct interior color."""
    rng = np.random.default_rng(seed)
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :] = color_bgr
    cv2.rectangle(img, (2, 2), (width - 3, height - 3), (235, 240, 242), 2)
    cv2.circle(img, (width // 2, height // 2), max(3, min(height, width) // 5), (30, 50, 200), -1)
    noise = rng.integers(-4, 5, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _strip_ipython_magics(source: str) -> str:
    """Replace leading IPython `!` / `%` magic lines with `pass` for `ast.parse`."""
    cleaned_lines: List[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            indent = line[: len(line) - len(stripped)]
            cleaned_lines.append(f"{indent}pass")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _audit_no_pretrained_ast(py_path: Path) -> List[str]:
    """Return list of policy violations if file imports pretrained zoos or uses pretrained/weights args."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    violations: List[str] = []
    banned_roots = ("torchvision.models", "timm", "ultralytics")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if any(name == b or name.startswith(b + ".") for b in banned_roots):
                    violations.append(f"{py_path.name}:{node.lineno}: banned import '{name}'")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod == b or mod.startswith(b + ".") for b in banned_roots):
                violations.append(f"{py_path.name}:{node.lineno}: banned from-import '{mod}'")
            elif mod == "torchvision" and any(a.name == "models" for a in node.names):
                violations.append(f"{py_path.name}:{node.lineno}: banned 'from torchvision import models'")
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "pretrained":
                    if isinstance(kw.value, ast.Constant) and bool(kw.value.value) is False:
                        continue
                    violations.append(f"{py_path.name}:{node.lineno}: non-False pretrained= argument")
                elif kw.arg == "weights":
                    violations.append(f"{py_path.name}:{node.lineno}: weights= keyword argument forbidden")
    return violations


class TestDatasetAndSplit(unittest.TestCase):
    def test_removed_synthetic_board_and_rot90l_symbols(self) -> None:
        import vision_training.cnn as cnn_pkg
        from vision_training.cnn import dataset as ds_mod

        self.assertFalse((VISION_DIR / "cnn" / "synthetic_board.py").exists())
        for removed_name in (
            "build_synthetic_board_torch_dataset",
            "SyntheticBoardDataset",
            "generate_synthetic_board",
            "group_samples_by_class",
            "extract_base_stem",
            "is_rot90l_filename",
            "stratified_group_split",
        ):
            self.assertFalse(hasattr(cnn_pkg, removed_name), f"Unexpected stale export: {removed_name}")
            self.assertFalse(hasattr(ds_mod, removed_name), f"Unexpected stale dataset symbol: {removed_name}")
        self.assertFalse(hasattr(ds_mod, "_ROT90L_SUFFIX_RE"))

        sample_fields = set(TileSample.__dataclass_fields__.keys())
        self.assertEqual(sample_fields, {"path", "label", "class_idx"})

    def test_scan_and_summarize_real_dataset(self) -> None:
        data_dir = VISION_DIR / "data_set"
        self.assertTrue(data_dir.is_dir(), f"Missing dataset directory: {data_dir}")

        samples = scan_tile_dataset(data_dir)
        self.assertGreater(len(samples), 0)

        summary = summarize_dataset(samples, low_count_threshold=20)
        self.assertEqual(summary["total_samples"], len(samples))
        self.assertEqual(summary["num_classes_present"], len(CLASSIFIER_CLASSES))
        self.assertEqual(len(CLASSIFIER_CLASSES), 38)
        self.assertEqual(len(TILE_CLASSES), 37)
        self.assertEqual(BAD_CLASS, "bad")
        self.assertNotIn("rot90l_samples", summary)
        self.assertNotIn("unique_groups_per_class", summary)

        counts = summary["counts_per_class"]
        for cls_name in CLASSIFIER_CLASSES:
            self.assertGreater(counts[cls_name], 0, f"Empty class folder: {cls_name}")

        scarce = summary["scarce_classes"]
        self.assertIsInstance(scarce, list)
        for cls_name in scarce:
            self.assertLess(counts[cls_name], 20)

    def test_strict_dataset_dir_resolution_and_stage_scanning(self) -> None:
        ds_parent = VISION_DIR / "data_set"
        ds_tile = ds_parent / TILE_DATASET_SUBDIR
        ds_table = ds_parent / TABLE_DATASET_SUBDIR
        self.assertTrue(ds_tile.is_dir(), f"Missing tile directory: {ds_tile}")
        self.assertTrue(ds_table.is_dir(), f"Missing table directory: {ds_table}")

        # Strict resolvers require dataset root containing tile/ and table/
        self.assertEqual(resolve_tile_dataset_dir(ds_parent), ds_tile)
        self.assertEqual(resolve_table_dataset_dir(ds_parent), ds_table)

        with self.assertRaises(FileNotFoundError) as tile_sub_ctx:
            resolve_tile_dataset_dir(ds_tile)
        self.assertIn("--data-dir", str(tile_sub_ctx.exception))

        with self.assertRaises(FileNotFoundError) as table_sub_ctx:
            resolve_table_dataset_dir(ds_table)
        self.assertIn("--data-dir", str(table_sub_ctx.exception))

        with self.assertRaises(FileNotFoundError):
            resolve_table_dataset_dir(ds_tile)
        with self.assertRaises(FileNotFoundError):
            resolve_tile_dataset_dir(ds_table)

        # Scanning accepts either root or explicitly decomposed stage subdir
        from_parent = scan_tile_dataset(ds_parent)
        from_tile = scan_tile_dataset(ds_tile)
        self.assertEqual([s.path for s in from_parent], [s.path for s in from_tile])
        self.assertEqual([s.label for s in from_parent], [s.label for s in from_tile])

        table_from_parent = scan_table_dataset(ds_parent)
        table_from_subdir = scan_table_dataset(ds_table)
        self.assertEqual([s.image_path for s in table_from_parent], [s.image_path for s in table_from_subdir])

        # Flat directory without tile/ subdir must NOT silently fall back
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            flat_dir = tmp / "legacy_flat"
            (flat_dir / "1m").mkdir(parents=True)
            write_image_png(flat_dir / "1m" / "a.png", _make_synthetic_tile_bgr())
            with self.assertRaises(FileNotFoundError):
                resolve_tile_dataset_dir(flat_dir)
            with self.assertRaises(FileNotFoundError):
                scan_tile_dataset(flat_dir)

            root_dir = tmp / "dataset_root"
            (root_dir / "tile" / "1m").mkdir(parents=True)
            (root_dir / "tile" / "bad").mkdir(parents=True)
            (root_dir / "table").mkdir(parents=True)
            write_image_png(root_dir / "tile" / "1m" / "a.png", _make_synthetic_tile_bgr())
            write_image_png(root_dir / "tile" / "bad" / "b.png", _make_synthetic_tile_bgr())
            write_image_png(root_dir / "table" / "board_raw.png", _make_synthetic_tile_bgr(120, 160))

            self.assertEqual(resolve_table_dataset_dir(root_dir), root_dir / "table")
            with self.assertRaises(FileNotFoundError):
                resolve_table_dataset_dir(root_dir / "tile")
            syn_samples = scan_tile_dataset(root_dir)
            self.assertEqual(len(syn_samples), 2)
            self.assertEqual({s.label for s in syn_samples}, {"1m", "bad"})
            self.assertFalse(any("table" in s.path.parts for s in syn_samples))

    def test_stratified_tile_split(self) -> None:
        # Synthetic dataset checking per-class 15% split and single-sample class handling
        synthetic_samples: List[TileSample] = []
        for cls_idx, label in enumerate(("1m", "2p", "5z")):
            for i in range(10):
                synthetic_samples.append(
                    TileSample(
                        path=Path(f"{label}_{i:02d}.png"),
                        label=label,
                        class_idx=cls_idx,
                    )
                )
        # Single-sample class goes strictly to train
        synthetic_samples.append(TileSample(path=Path("7z_only.png"), label="7z", class_idx=36))

        train_s, val_s = stratified_tile_split(synthetic_samples, val_ratio=0.15, seed=42)
        self.assertEqual(len(train_s) + len(val_s), len(synthetic_samples))
        self.assertEqual({s.path for s in train_s} & {s.path for s in val_s}, set())

        for label in ("1m", "2p", "5z"):
            n_tr = sum(1 for s in train_s if s.label == label)
            n_va = sum(1 for s in val_s if s.label == label)
            self.assertGreaterEqual(n_tr, 1)
            self.assertGreaterEqual(n_va, 1)
            self.assertEqual(n_va, 2)  # round(10 * 0.15) == 2
        self.assertTrue(any(s.label == "7z" for s in train_s))
        self.assertFalse(any(s.label == "7z" for s in val_s))

        # Verify on real dataset too
        real_samples = scan_tile_dataset(VISION_DIR / "data_set")
        r_train, r_val = stratified_tile_split(real_samples, val_ratio=0.15, seed=42)
        self.assertEqual(len(r_train) + len(r_val), len(real_samples))
        self.assertEqual({s.path for s in r_train} & {s.path for s in r_val}, set())

        counts_per_label: Dict[str, int] = {}
        for s in real_samples:
            counts_per_label[s.label] = counts_per_label.get(s.label, 0) + 1
        train_labels = {s.label for s in r_train}
        val_labels = {s.label for s in r_val}
        for label, cnt in counts_per_label.items():
            if cnt >= 2:
                self.assertIn(label, train_labels)
                self.assertIn(label, val_labels)

        weights = compute_class_weights(r_train, num_classes=len(CLASSIFIER_CLASSES))
        self.assertEqual(weights.shape, (38,))
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=4)

    def test_scan_summarize_and_stratified_split_real_table_dataset(self) -> None:
        data_dir = VISION_DIR / "data_set"
        table_samples = scan_table_dataset(data_dir)
        self.assertGreaterEqual(len(table_samples), 2)

        summary = summarize_table_dataset(table_samples)
        self.assertEqual(summary["total_images"], len(table_samples))
        self.assertGreater(summary["non_empty_images"], 0)
        self.assertGreater(summary["empty_images"], 0)
        self.assertEqual(summary["non_empty_images"] + summary["empty_images"], len(table_samples))
        self.assertGreater(summary["total_boxes"], 0)
        self.assertEqual(summary["valid_tile_boxes"], summary["total_boxes"] - summary["unknown_label_boxes"])
        self.assertGreater(summary["num_classes_present"], 0)

        train_t, val_t = stratified_table_split(table_samples, val_ratio=0.15, seed=42)
        self.assertEqual(len(train_t) + len(val_t), len(table_samples))
        self.assertGreaterEqual(len(train_t), 1)
        self.assertGreaterEqual(len(val_t), 1)
        self.assertEqual({s.image_path for s in train_t} & {s.image_path for s in val_t}, set())

        # Both empty and non-empty strata have >= 2 frames in real dataset -> represented in both splits
        self.assertTrue(any(len(s.boxes) == 0 for s in train_t))
        self.assertTrue(any(len(s.boxes) == 0 for s in val_t))
        self.assertTrue(any(len(s.boxes) > 0 for s in train_t))
        self.assertTrue(any(len(s.boxes) > 0 for s in val_t))

        # Split is deterministic and independent of input ordering
        train_t2, val_t2 = stratified_table_split(list(reversed(table_samples)), val_ratio=0.15, seed=42)
        self.assertEqual([s.image_path for s in train_t], [s.image_path for s in train_t2])
        self.assertEqual([s.image_path for s in val_t], [s.image_path for s in val_t2])

        # Edge cases: 0, 1, 2 samples (1 empty + 1 non-empty, 2 empty, 2 non-empty)
        self.assertEqual(stratified_table_split([], val_ratio=0.15, seed=42), ([], []))
        s_one = [table_samples[0]]
        tr1, va1 = stratified_table_split(s_one, val_ratio=0.15, seed=42)
        self.assertEqual(len(tr1), 1)
        self.assertEqual(len(va1), 0)

        first_empty = next(s for s in table_samples if len(s.boxes) == 0)
        first_non_empty = next(s for s in table_samples if len(s.boxes) > 0)
        tr2, va2 = stratified_table_split([first_empty, first_non_empty], val_ratio=0.15, seed=42)
        self.assertEqual(len(tr2), 1)
        self.assertEqual(len(va2), 1)
        self.assertGreater(len(tr2[0].boxes), 0)
        self.assertEqual(len(va2[0].boxes), 0)

        two_empty = [s for s in table_samples if len(s.boxes) == 0][:2]
        tr2e, va2e = stratified_table_split(two_empty, val_ratio=0.15, seed=42)
        self.assertEqual((len(tr2e), len(va2e)), (1, 1))

        two_ne = [s for s in table_samples if len(s.boxes) > 0][:2]
        tr2n, va2n = stratified_table_split(two_ne, val_ratio=0.15, seed=42)
        self.assertEqual((len(tr2n), len(va2n)), (1, 1))

    def test_table_annotation_parsing_rescaling_fallback_chinese_path_and_zero_box(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "中文数据根目录"
            table_dir = root / "table"
            table_dir.mkdir(parents=True)

            # 1) Rescaled coords (header 800x600 vs actual 400x300), rotated quad, unknown label, degenerate box
            img1 = np.full((300, 400, 3), (40, 80, 50), dtype=np.uint8)
            img1_path = table_dir / "中文桌台_01_raw.png"
            write_image_png(img1_path, img1)
            (table_dir / "中文桌台_01_boxes.txt").write_text(
                "\n".join(
                    [
                        "800x600",
                        "1m 100,200 180,204 176,320 96,316",
                        "unknown_face 400,100 480,100 480,200 400,200",
                        "2p 50,50 50,50 50,50 50,50",  # degenerate -> skipped
                        "3s -20,580 40,580 40,640 -20,640",  # clamped to image bounds
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # 2) Fallback <stem>.jpg (no _raw) + empty 0-box negative frame
            img2 = np.full((300, 400, 3), (20, 30, 40), dtype=np.uint8)
            ok, jpg_buf = cv2.imencode(".jpg", img2)
            self.assertTrue(ok)
            (table_dir / "empty_frame.jpg").write_bytes(jpg_buf.tobytes())
            (table_dir / "empty_frame_boxes.txt").write_text("400x300\n", encoding="utf-8")

            samples = scan_table_dataset(root)
            self.assertEqual(len(samples), 2)
            by_name = {s.annotation_path.name: s for s in samples}

            s1 = by_name["中文桌台_01_boxes.txt"]
            self.assertEqual((s1.width, s1.height), (400, 300))
            self.assertEqual(len(s1.boxes), 3)
            # 1m quad min_x=96*0.5=48, min_y=200*0.5=100, max_x=180*0.5=90, max_y=320*0.5=160
            b0 = s1.boxes[0]
            self.assertEqual(b0.label, "1m")
            self.assertEqual(b0.class_idx, 1)
            self.assertAlmostEqual(b0.x1, 48.0, places=4)
            self.assertAlmostEqual(b0.y1, 100.0, places=4)
            self.assertAlmostEqual(b0.x2, 90.0, places=4)
            self.assertAlmostEqual(b0.y2, 160.0, places=4)

            # Unknown label preserved with class_idx == -1 for class-agnostic locator
            b1 = s1.boxes[1]
            self.assertEqual(b1.label, "unknown_face")
            self.assertEqual(b1.class_idx, -1)

            # Clamped box
            b2 = s1.boxes[2]
            self.assertEqual(b2.x1, 0.0)
            self.assertEqual(b2.y2, 300.0)

            # Empty 0-box negative sample
            s2 = by_name["empty_frame_boxes.txt"]
            self.assertEqual(s2.image_path.name, "empty_frame.jpg")
            self.assertEqual(s2.boxes, [])

            # Orphan *_boxes.txt without paired image fails clearly
            (table_dir / "orphan_boxes.txt").write_text("400x300\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                scan_table_dataset(root)

    def test_letterbox_square_rgb_vertical_and_horizontal(self) -> None:
        # Vertical 39x60 (width=39, height=60) in BGR: (B=10, G=120, R=240)
        vert_bgr = np.full((60, 39, 3), (10, 120, 240), dtype=np.uint8)
        vert_rgb = letterbox_square_rgb(vert_bgr, size=TILE_INPUT_SIZE, pad_color=DEFAULT_PAD_COLOR)
        self.assertEqual(vert_rgb.shape, (64, 64, 3))
        self.assertEqual(vert_rgb.dtype, np.uint8)
        # Aspect ratio 39/60 * 64 = 41.6 -> 42 wide, 64 tall; left/right columns padded
        self.assertEqual(tuple(vert_rgb[32, 0]), DEFAULT_PAD_COLOR)
        self.assertEqual(tuple(vert_rgb[32, 63]), DEFAULT_PAD_COLOR)
        # Center pixel must be converted BGR -> RGB: (240, 120, 10)
        self.assertEqual(tuple(vert_rgb[32, 32]), (240, 120, 10))
        self.assertEqual(tuple(vert_rgb[0, 32]), (240, 120, 10))

        # Horizontal 60x39 (width=60, height=39) in BGR
        horiz_bgr = np.full((39, 60, 3), (30, 200, 90), dtype=np.uint8)
        horiz_rgb = letterbox_square_rgb(horiz_bgr, size=TILE_INPUT_SIZE, pad_color=DEFAULT_PAD_COLOR)
        self.assertEqual(horiz_rgb.shape, (64, 64, 3))
        self.assertEqual(horiz_rgb.dtype, np.uint8)
        # Top/bottom rows padded; left/right interior non-padded
        self.assertEqual(tuple(horiz_rgb[0, 32]), DEFAULT_PAD_COLOR)
        self.assertEqual(tuple(horiz_rgb[63, 32]), DEFAULT_PAD_COLOR)
        self.assertEqual(tuple(horiz_rgb[32, 32]), (90, 200, 30))
        self.assertEqual(tuple(horiz_rgb[32, 0]), (90, 200, 30))

        chw = normalize_rgb_chw(vert_rgb)
        self.assertEqual(chw.shape, (3, 64, 64))
        self.assertEqual(chw.dtype, np.float32)
        self.assertGreaterEqual(float(chw.min()), -1.0)
        self.assertLessEqual(float(chw.max()), 1.0)


class TestTableBoardAndCenterNetEncoding(unittest.TestCase):
    def test_table_letterbox_matches_inference_and_augment_preserves_bounds(self) -> None:
        table_samples = scan_table_dataset(VISION_DIR / "data_set")
        sample = next(s for s in table_samples if len(s.boxes) > 10)
        bgr = read_image_bgr(sample.image_path)
        boxes_in = np.asarray([[b.x1, b.y1, b.x2, b.y2] for b in sample.boxes], dtype=np.float32)
        cls_in = np.asarray([b.class_idx for b in sample.boxes], dtype=np.int64)

        rgb_lb, boxes_lb, cls_lb = letterbox_table_image_and_boxes(
            bgr, boxes_in, cls_in, size=DETECTOR_INPUT_SIZE, pad_color=DEFAULT_PAD_COLOR
        )
        expected_rgb = letterbox_square_rgb(bgr, size=DETECTOR_INPUT_SIZE, pad_color=DEFAULT_PAD_COLOR)
        self.assertTrue(np.array_equal(rgb_lb, expected_rgb))
        self.assertEqual(boxes_lb.shape, (len(sample.boxes), 4))
        self.assertIsNotNone(cls_lb)
        self.assertEqual(len(cls_lb), len(sample.boxes))
        self.assertTrue(np.all(boxes_lb[:, 0] >= 0.0))
        self.assertTrue(np.all(boxes_lb[:, 1] >= 0.0))
        self.assertTrue(np.all(boxes_lb[:, 2] <= float(DETECTOR_INPUT_SIZE)))
        self.assertTrue(np.all(boxes_lb[:, 3] <= float(DETECTOR_INPUT_SIZE)))
        self.assertTrue(np.all(boxes_lb[:, 2] > boxes_lb[:, 0]))
        self.assertTrue(np.all(boxes_lb[:, 3] > boxes_lb[:, 1]))

        # Safe augmentation preserves canvas shape and box validity
        rng = np.random.default_rng(123)
        rgb_aug, boxes_aug, cls_aug = augment_table_image_and_boxes(
            bgr, boxes_in, cls_in, rng=rng, size=DETECTOR_INPUT_SIZE, pad_color=DEFAULT_PAD_COLOR
        )
        self.assertEqual(rgb_aug.shape, (DETECTOR_INPUT_SIZE, DETECTOR_INPUT_SIZE, 3))
        self.assertEqual(rgb_aug.dtype, np.uint8)
        self.assertGreater(len(boxes_aug), 0)
        self.assertIsNotNone(cls_aug)
        self.assertEqual(len(boxes_aug), len(cls_aug))
        self.assertTrue(np.all(boxes_aug[:, 0] >= 0.0))
        self.assertTrue(np.all(boxes_aug[:, 1] >= 0.0))
        self.assertTrue(np.all(boxes_aug[:, 2] <= float(DETECTOR_INPUT_SIZE)))
        self.assertTrue(np.all(boxes_aug[:, 3] <= float(DETECTOR_INPUT_SIZE)))
        self.assertTrue(np.all(boxes_aug[:, 2] > boxes_aug[:, 0]))
        self.assertTrue(np.all(boxes_aug[:, 3] > boxes_aug[:, 1]))

        # Empty 0-box frame passes cleanly through both letterbox and augmentation
        empty_boxes = np.zeros((0, 4), dtype=np.float32)
        empty_cls = np.zeros((0,), dtype=np.int64)
        _, lb_empty, lb_cls_empty = letterbox_table_image_and_boxes(bgr, empty_boxes, empty_cls)
        self.assertEqual(lb_empty.shape, (0, 4))
        self.assertEqual(lb_cls_empty.shape, (0,))
        _, aug_empty, aug_cls_empty = augment_table_image_and_boxes(bgr, empty_boxes, empty_cls, rng=rng)
        self.assertEqual(aug_empty.shape, (0, 4))
        self.assertEqual(aug_cls_empty.shape, (0,))

    def test_encode_centernet_targets_detector_vs_locator_class_agnostic(self) -> None:
        boxes = np.array(
            [
                [40.0, 60.0, 80.0, 120.0],
                [200.0, 220.0, 236.0, 272.0],
                [400.0, 300.0, 440.0, 360.0],
            ],
            dtype=np.float32,
        )
        # Third box has unknown class_idx == -1
        cls_ids = np.array([1, 34, -1], dtype=np.int64)

        # 1) Detector mode: includes cls_target and encodes only valid 0..36 classes (2 boxes)
        det_targets = encode_centernet_targets(
            boxes,
            cls_ids,
            img_size=DETECTOR_INPUT_SIZE,
            stride=DETECTOR_STRIDE,
            num_classes=len(TILE_CLASSES),
            class_agnostic=False,
        )
        fm = DETECTOR_INPUT_SIZE // DETECTOR_STRIDE
        self.assertEqual(fm, 160)
        self.assertEqual(set(det_targets.keys()), {"heatmap", "box_reg", "cls_target", "pos_mask"})
        self.assertEqual(det_targets["heatmap"].shape, (1, fm, fm))
        self.assertEqual(det_targets["box_reg"].shape, (4, fm, fm))
        self.assertEqual(det_targets["cls_target"].shape, (fm, fm))
        self.assertEqual(det_targets["pos_mask"].shape, (1, fm, fm))
        self.assertEqual(int(det_targets["pos_mask"].sum()), 2)
        self.assertEqual(int(np.sum(det_targets["cls_target"] != -100)), 2)
        self.assertAlmostEqual(float(det_targets["heatmap"].max()), 1.0, places=6)

        # 2) Locator mode: omits cls_target, ignores labels completely, encodes ALL 3 valid boxes
        loc_targets_none = encode_centernet_targets(
            boxes,
            None,
            img_size=LOCATOR_INPUT_SIZE,
            stride=LOCATOR_STRIDE,
            class_agnostic=True,
        )
        loc_targets_arbitrary = encode_centernet_targets(
            boxes,
            np.array([-1, -1, 999], dtype=np.int64),
            img_size=LOCATOR_INPUT_SIZE,
            stride=LOCATOR_STRIDE,
            class_agnostic=True,
        )
        self.assertEqual(set(loc_targets_none.keys()), {"heatmap", "box_reg", "pos_mask"})
        self.assertNotIn("cls_target", loc_targets_none)
        self.assertEqual(int(loc_targets_none["pos_mask"].sum()), 3)
        for key in ("heatmap", "box_reg", "pos_mask"):
            self.assertTrue(np.array_equal(loc_targets_none[key], loc_targets_arbitrary[key]))

        # 3) Zero-box negative frame
        empty_det = encode_centernet_targets(
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            class_agnostic=False,
        )
        self.assertEqual(float(empty_det["pos_mask"].sum()), 0.0)
        self.assertEqual(float(empty_det["heatmap"].max()), 0.0)
        self.assertTrue(np.all(empty_det["cls_target"] == -100))

        empty_loc = encode_centernet_targets(
            np.zeros((0, 4), dtype=np.float32),
            None,
            class_agnostic=True,
        )
        self.assertEqual(set(empty_loc.keys()), {"heatmap", "box_reg", "pos_mask"})
        self.assertEqual(float(empty_loc["pos_mask"].sum()), 0.0)
        self.assertEqual(float(empty_loc["heatmap"].max()), 0.0)

    def test_table_board_dataset_detector_vs_locator_and_pickle_without_torch(self) -> None:
        from vision_training import train_cnn
        from vision_training.cnn.dataset import build_table_board_torch_dataset

        # Verify stage training helpers no longer accept boards_per_epoch / val_boards
        for fn in (train_cnn._train_detector_stage, train_cnn.train_tile_locator):
            sig_params = inspect.signature(fn).parameters
            self.assertNotIn("boards_per_epoch", sig_params)
            self.assertNotIn("val_boards", sig_params)

        fake_torch = types.ModuleType("torch")
        fake_torch.from_numpy = lambda arr: arr.copy()
        fake_utils = types.ModuleType("torch.utils")
        fake_utils_data = types.ModuleType("torch.utils.data")

        class _FakeDataset:
            pass

        fake_utils_data.Dataset = _FakeDataset
        fake_utils.data = fake_utils_data
        fake_torch.utils = fake_utils

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "torch.utils": fake_utils,
                "torch.utils.data": fake_utils_data,
            },
        ):
            tmp = Path(tmpdir)
            img_pos = tmp / "frame_pos_raw.png"
            img_neg = tmp / "frame_neg_raw.png"
            write_image_png(img_pos, _make_synthetic_tile_bgr(300, 400, (55, 95, 50), seed=11))
            write_image_png(img_neg, _make_synthetic_tile_bgr(300, 400, (30, 40, 50), seed=12))

            sample_a = TableSample(
                image_path=img_pos,
                annotation_path=tmp / "frame_pos_boxes.txt",
                width=400,
                height=300,
                boxes=[
                    TableBox(40.0, 60.0, 80.0, 120.0, "1m", 1),
                    TableBox(200.0, 100.0, 240.0, 160.0, "unknown_tile", -1),
                ],
            )
            sample_a_relabeled = TableSample(
                image_path=img_pos,
                annotation_path=tmp / "frame_pos_boxes.txt",
                width=400,
                height=300,
                boxes=[
                    TableBox(40.0, 60.0, 80.0, 120.0, "7z", 36),
                    TableBox(200.0, 100.0, 240.0, 160.0, "9s", 29),
                ],
            )
            sample_neg = TableSample(
                image_path=img_neg,
                annotation_path=tmp / "frame_neg_boxes.txt",
                width=400,
                height=300,
                boxes=[],
            )

            # 1) Locator ignores face labels completely & includes unknown_tile box
            loc_ds_1 = build_table_board_torch_dataset(
                [sample_a, sample_neg],
                class_agnostic=True,
                augment=False,
                precompute_tensors=True,
                seed=42,
            )
            loc_ds_2 = build_table_board_torch_dataset(
                [sample_a_relabeled, sample_neg],
                class_agnostic=True,
                augment=False,
                precompute_tensors=True,
                seed=42,
            )
            try:
                x1, t1 = loc_ds_1[0]
                x2, t2 = loc_ds_2[0]
                self.assertEqual(x1.shape, (3, LOCATOR_INPUT_SIZE, LOCATOR_INPUT_SIZE))
                self.assertTrue(np.array_equal(x1, x2))
                self.assertEqual(set(t1.keys()), {"heatmap", "box_reg", "pos_mask"})
                self.assertNotIn("cls_target", t1)
                self.assertEqual(int(t1["pos_mask"].sum()), 2)
                for key in ("heatmap", "box_reg", "pos_mask"):
                    self.assertTrue(np.array_equal(t1[key], t2[key]))
                _, t_neg = loc_ds_1[1]
                self.assertEqual(int(t_neg["pos_mask"].sum()), 0)
                self.assertEqual(float(t_neg["heatmap"].max()), 0.0)
            finally:
                loc_ds_1.close()
                loc_ds_2.close()

            # 2) Detector uses face labels (skips unknown_tile, changes cls_target when relabeled)
            det_ds_1 = build_table_board_torch_dataset(
                [sample_a, sample_neg],
                class_agnostic=False,
                augment=False,
                seed=42,
            )
            det_ds_2 = build_table_board_torch_dataset(
                [sample_a_relabeled, sample_neg],
                class_agnostic=False,
                augment=False,
                seed=42,
            )
            try:
                _, dt1 = det_ds_1[0]
                _, dt2 = det_ds_2[0]
                self.assertEqual(set(dt1.keys()), {"heatmap", "box_reg", "cls_target", "pos_mask"})
                self.assertEqual(int(dt1["pos_mask"].sum()), 1)
                self.assertEqual(int(dt2["pos_mask"].sum()), 2)
                self.assertFalse(np.array_equal(dt1["cls_target"], dt2["cls_target"]))
                _, dt_neg = det_ds_1[1]
                self.assertEqual(int(dt_neg["pos_mask"].sum()), 0)
                self.assertTrue(np.all(dt_neg["cls_target"] == -100))
            finally:
                det_ds_1.close()
                det_ds_2.close()

            # 3) Augmented dataset varies across set_epoch() and roundtrips via pickle
            aug_ds = build_table_board_torch_dataset(
                [sample_a], class_agnostic=True, augment=True, seed=7
            )
            try:
                aug_ds.set_epoch(1)
                x_e1, _ = aug_ds[0]
                aug_ds.set_epoch(2)
                x_e2, _ = aug_ds[0]
                self.assertFalse(np.array_equal(x_e1, x_e2))
                restored = pickle.loads(pickle.dumps(aug_ds))
                try:
                    self.assertEqual(restored._epoch, 2)
                    x_e2_restored, _ = restored[0]
                    self.assertTrue(np.array_equal(x_e2, x_e2_restored))
                finally:
                    restored.close()
            finally:
                aug_ds.close()


class TestStaticAuditsAndInferenceUtils(unittest.TestCase):
    def test_no_pretrained_ast_audit(self) -> None:
        targets = [
            VISION_DIR / "cnn" / "models.py",
            VISION_DIR / "train_cnn.py",
        ]
        all_violations: List[str] = []
        for path in targets:
            self.assertTrue(path.is_file(), f"Missing file for AST audit: {path}")
            all_violations.extend(_audit_no_pretrained_ast(path))
        self.assertEqual(all_violations, [], f"Pretrained audit failed: {all_violations}")

    @unittest.skipUnless(_HAS_INFER_SCREENSHOT, "infer_screenshot / mahjongsoul_advisor not present in Colab training bundle")
    def test_decode_detector_outputs_nms_and_coord_unletterbox(self) -> None:
        # Simulate a 720x1280 screenshot letterboxed to 640x640 (scale=0.5, pad_x=0, pad_y=140)
        orig_h, orig_w = 720, 1280
        fm = DETECTOR_INPUT_SIZE // DETECTOR_STRIDE  # 160
        hm_logits = np.full((1, 1, fm, fm), -8.0, dtype=np.float32)
        box_pred = np.zeros((1, 4, fm, fm), dtype=np.float32)
        cls_logits = np.zeros((1, len(TILE_CLASSES), fm, fm), dtype=np.float32)

        # Peak 1 at fm (x=40, y=60) -> input cx=160, cy=240 -> orig x=320, y=200; size 40x60 in input -> 80x120 in orig
        hm_logits[0, 0, 60, 40] = 4.0  # sigmoid ~ 0.982
        box_pred[0, :, 60, 40] = [0.0, 0.0, float(np.log(40.0 / 4.0)), float(np.log(60.0 / 4.0))]
        cls_logits[0, 1, 60, 40] = 8.0  # class 1 -> "1m"

        # Duplicate overlapping neighbor 2 grid cells away (x=42, y=60) so it survives 3x3 dilate
        # and tests greedy NMS collapse with Peak 1 (lower score, high IoU > 0.45)
        hm_logits[0, 0, 60, 42] = 2.0  # sigmoid ~ 0.881
        box_pred[0, :, 60, 42] = [0.0, 0.0, float(np.log(40.0 / 4.0)), float(np.log(60.0 / 4.0))]
        cls_logits[0, 2, 60, 42] = 8.0  # different class to ensure NMS is class-agnostic

        # Peak 2 well-separated at fm (x=120, y=100) -> input cx=480, cy=400 -> orig x=960, y=520; size 24x36 in input -> 48x72 in orig
        hm_logits[0, 0, 100, 120] = 3.0  # sigmoid ~ 0.953
        box_pred[0, :, 100, 120] = [0.0, 0.0, float(np.log(24.0 / 4.0)), float(np.log(36.0 / 4.0))]
        cls_logits[0, 35, 100, 120] = 8.0  # class 35 -> "6z"

        detections = decode_detector_outputs(
            hm_logits=hm_logits,
            box_pred=box_pred,
            cls_logits=cls_logits,
            orig_hw=(orig_h, orig_w),
            input_size=DETECTOR_INPUT_SIZE,
            stride=DETECTOR_STRIDE,
            score_thresh=0.35,
            nms_iou=0.45,
        )
        self.assertEqual(len(detections), 2)

        by_code = {d.code: d for d in detections}
        self.assertIn("1m", by_code)
        self.assertIn("6z", by_code)

        d1 = by_code["1m"]
        self.assertAlmostEqual(d1.bbox_xyxy[0], 280.0, places=2)
        self.assertAlmostEqual(d1.bbox_xyxy[1], 140.0, places=2)
        self.assertAlmostEqual(d1.bbox_xyxy[2], 360.0, places=2)
        self.assertAlmostEqual(d1.bbox_xyxy[3], 260.0, places=2)

        d2 = by_code["6z"]
        self.assertAlmostEqual(d2.bbox_xyxy[0], 936.0, places=2)
        self.assertAlmostEqual(d2.bbox_xyxy[1], 484.0, places=2)
        self.assertAlmostEqual(d2.bbox_xyxy[2], 984.0, places=2)
        self.assertAlmostEqual(d2.bbox_xyxy[3], 556.0, places=2)

    @unittest.skipUnless(_HAS_INFER_SCREENSHOT, "infer_screenshot / mahjongsoul_advisor not present in Colab training bundle")
    def test_annotate_and_chinese_path_write_read_roundtrip(self) -> None:
        base_img = np.full((240, 360, 3), (42, 74, 48), dtype=np.uint8)
        dets = [
            TileDetection(bbox_xyxy=(20.0, 50.0, 64.0, 114.0), code="1m", confidence=0.95, detector_score=0.98),
            TileDetection(bbox_xyxy=(90.0, 50.0, 134.0, 114.0), code="7z", confidence=0.91, detector_score=0.94),
        ]
        vis = annotate_detections_on_image(base_img, dets)
        self.assertEqual(vis.shape, base_img.shape)
        self.assertFalse(np.array_equal(vis, base_img))

        with tempfile.TemporaryDirectory() as tmpdir:
            cn_path = Path(tmpdir) / "中文目录" / "识别结果_测试.png"
            write_image_png(cn_path, vis)
            self.assertTrue(cn_path.is_file())
            loaded = read_image_bgr(cn_path)
            self.assertTrue(np.array_equal(loaded, vis))


class TestPackagingAndNotebook(unittest.TestCase):
    @unittest.skipUnless(
        (VISION_DIR / "colab_train_cnn.ipynb").is_file(),
        "colab_train_cnn.ipynb not present in Colab runtime bundle",
    )
    def test_colab_notebook_json_and_ast_syntax(self) -> None:
        nb_path = VISION_DIR / "colab_train_cnn.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 6)

        code_cells = 0
        for idx, cell in enumerate(cells):
            src = cell.get("source", [])
            text = src if isinstance(src, str) else "".join(src)
            self.assertTrue(text.strip(), f"Cell {idx} is empty")
            if cell.get("cell_type") == "code":
                code_cells += 1
                ast.parse(_strip_ipython_magics(text), filename=f"colab_cell_{idx}")
        self.assertGreaterEqual(code_cells, 5)

    @unittest.skipUnless(
        (VISION_DIR / "start_training.py").is_file()
        and (VISION_DIR / "colab_train_cnn.ipynb").is_file(),
        "start_training.py not present in Colab runtime bundle",
    )
    def test_start_training_package_only_bundle(self) -> None:
        from vision_training import start_training

        with tempfile.TemporaryDirectory() as tmpdir:
            build_dir = Path(tmpdir) / "build_out"
            rc = start_training.main(
                [
                    "--package-only",
                    "--config",
                    "vision_training/configs/gpu_100epochs.json",
                    "--stage",
                    "tile",
                    "--build-dir",
                    str(build_dir),
                ]
            )
            self.assertEqual(rc, 0)

            bundle_path = build_dir / "mahjong_cnn_bundle.zip"
            dataset_zip_path = build_dir / "data_set.zip"
            nb_out = build_dir / "colab_train_cnn.ipynb"
            self.assertEqual(
                sorted(p.name for p in build_dir.iterdir()),
                ["colab_train_cnn.ipynb", "data_set.zip", "mahjong_cnn_bundle.zip"],
            )
            self.assertTrue(bundle_path.is_file())
            self.assertTrue(dataset_zip_path.is_file())
            self.assertTrue(nb_out.is_file())

            with zipfile.ZipFile(bundle_path, "r") as zf:
                names = set(zf.namelist())

            self.assertNotIn("mahjongsoul_advisor.py", names)
            self.assertNotIn("vision_training/infer_screenshot.py", names)
            self.assertNotIn("sample_screenshots/sample_game.png", names)
            self.assertIn("vision_training/train_cnn.py", names)
            self.assertIn("vision_training/test/test_cnn_pipeline.py", names)
            self.assertIn("vision_training/configs/gpu_100epochs.json", names)
            self.assertIn("vision_training/configs/tpu_100epochs.json", names)
            self.assertTrue(any(n.startswith("vision_training/cnn/") and n.endswith(".py") for n in names))
            self.assertIn("vision_training/cnn/models.py", names)
            self.assertNotIn("vision_training/cnn/synthetic_board.py", names)
            self.assertFalse(any(n.startswith("vision_training/data_set/") for n in names))

            with zipfile.ZipFile(dataset_zip_path, "r") as dzf:
                ds_names = set(dzf.namelist())
            expected_files = start_training.collect_dataset_files(VISION_DIR / "data_set")
            self.assertEqual(ds_names, {arc for _, arc in expected_files})
            self.assertGreater(len(ds_names), 0)
            self.assertFalse(any(Path(n).name == ".gitkeep" for n in ds_names))
            self.assertTrue(any(n.startswith("tile/") for n in ds_names))
            table_dir = VISION_DIR / "data_set" / "table"
            if table_dir.is_dir() and any(p.is_file() and p.name != ".gitkeep" for p in table_dir.rglob("*")):
                self.assertTrue(any(n.startswith("table/") for n in ds_names))
            self.assertTrue(all(len(Path(n).parts) >= 2 for n in ds_names))

            patched_nb = json.loads(nb_out.read_text(encoding="utf-8"))
            self.assertEqual(patched_nb.get("nbformat"), 4)
            code_blob = "\n".join(
                "".join(c.get("source", []))
                for c in patched_nb.get("cells", [])
                if c.get("cell_type") == "code"
            )
            self.assertIn('TRAIN_CONFIG = "vision_training/configs/gpu_100epochs.json"', code_blob)
            self.assertIn('STAGE = "tile"', code_blob)
            self.assertIn("training_curves.png", code_blob)
            self.assertNotIn("sample_annotated_locator.png", code_blob)
            self.assertNotIn("--sample-screenshot", code_blob)

    def test_stage_parsing_and_shared_config_validation(self) -> None:
        self.assertEqual(VALID_TRAINING_STAGES, ("tile", "detector", "locator"))
        self.assertEqual(parse_training_stages("all"), ("tile", "detector", "locator"))
        self.assertEqual(parse_training_stages("tile"), ("tile",))
        self.assertEqual(parse_training_stages("detector"), ("detector",))
        self.assertEqual(parse_training_stages("locator"), ("locator",))
        self.assertEqual(parse_training_stages("locator,tile"), ("tile", "locator"))
        self.assertEqual(parse_training_stages(" locator , tile , locator "), ("tile", "locator"))
        self.assertEqual(parse_training_stages("locator,detector,tile"), ("tile", "detector", "locator"))
        self.assertEqual(parse_training_stages("all,tile"), ("tile", "detector", "locator"))

        self.assertEqual(format_training_stages("locator,tile"), "tile,locator")
        self.assertEqual(format_training_stages("locator,detector,tile"), "all")
        self.assertEqual(format_training_stages("locator"), "locator")

        for bad_stage in ("", "   ", "tile,", ",locator", "tile,,locator", "unknown", "tile,bogus"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for stage={bad_stage!r}"):
                parse_training_stages(bad_stage)

        # Synthetic-board params removed from constants schema
        self.assertEqual(DETECTOR_TRAINING_PARAMS, ("epochs_detector", "detector_batch_size"))
        self.assertEqual(LOCATOR_TRAINING_PARAMS, ("epochs_locator", "locator_batch_size"))
        for removed_key in ("boards_per_epoch", "val_boards"):
            self.assertNotIn(removed_key, ALLOWED_CONFIG_KEYS)
            self.assertNotIn(removed_key, POSITIVE_INT_CONFIG_KEYS)

        det_loc_req = required_training_params_for_stage("detector,locator")
        self.assertEqual(len(det_loc_req), len(set(det_loc_req)))
        self.assertIn("epochs_detector", det_loc_req)
        self.assertIn("detector_batch_size", det_loc_req)
        self.assertIn("epochs_locator", det_loc_req)
        self.assertIn("locator_batch_size", det_loc_req)
        self.assertNotIn("boards_per_epoch", det_loc_req)
        self.assertNotIn("val_boards", det_loc_req)
        self.assertNotIn("epochs_tile", det_loc_req)
        self.assertNotIn("batch_size", det_loc_req)

        # Locator-only config validates cleanly without tile/detector keys
        locator_only_cfg = {
            "epochs_locator": 10,
            "locator_batch_size": 8,
            "lr": 0.001,
            "seed": 42,
            "device": "auto",
            "precision": "BF16",
            "num_workers": 0,
            "export_onnx": True,
        }
        validated = validate_training_config(locator_only_cfg, stage="locator")
        self.assertEqual(validated["epochs_locator"], 10)
        self.assertEqual(validated["locator_batch_size"], 8)
        self.assertEqual(validated["precision"], "bf16")
        with self.assertRaises(ValueError):
            validate_training_config({**locator_only_cfg, "boards_per_epoch": 100}, stage="locator")
        with self.assertRaises(ValueError):
            validate_training_config({**locator_only_cfg, "val_boards": 20}, stage="locator")
        for valid_prec in VALID_TRAINING_PRECISIONS:
            v_prec = validate_training_config({**locator_only_cfg, "precision": valid_prec}, stage="locator")
            self.assertEqual(v_prec["precision"], valid_prec)
        with self.assertRaises(ValueError):
            validate_training_config(locator_only_cfg, stage="all")
        with self.assertRaises(ValueError):
            validate_training_config({**locator_only_cfg, "lr": float("nan")}, stage="locator")
        with self.assertRaises(ValueError):
            validate_training_config({**locator_only_cfg, "epochs_locator": True}, stage="locator")
        for bad_prec in ("bfp", "fp8", "", "  ", 16, True):
            with self.assertRaises(ValueError):
                validate_training_config({**locator_only_cfg, "precision": bad_prec}, stage="locator")
        no_prec_cfg = dict(locator_only_cfg)
        del no_prec_cfg["precision"]
        with self.assertRaises(ValueError) as no_prec_ctx:
            validate_training_config(no_prec_cfg, stage="locator")
        self.assertIn("precision", str(no_prec_ctx.exception))

        # P0 TileCNN schema: 14 allowed keys, defaults preserved when omitted, strict validation when present
        self.assertEqual(len(ALLOWED_CONFIG_KEYS), 14)
        self.assertIn("tile_width_mult", ALLOWED_CONFIG_KEYS)
        self.assertIn("tile_block_type", ALLOWED_CONFIG_KEYS)
        self.assertEqual(TILE_TRAINING_PARAMS, ("epochs_tile", "batch_size"))
        self.assertEqual(VALID_TILE_BLOCK_TYPES, ("dwsep", "standard"))
        self.assertEqual(DEFAULT_TILE_BLOCK_TYPE, "dwsep")
        self.assertEqual(DEFAULT_TILE_WIDTH_MULT, 0.375)
        self.assertEqual(DEFAULT_TILE_DROPOUT_STANDARD, 0.3)
        self.assertEqual(DEFAULT_TILE_DROPOUT_LIGHTWEIGHT, 0.1)
        self.assertEqual(LEGACY_TILE_BLOCK_TYPE, "standard")
        self.assertEqual(LEGACY_TILE_WIDTH_MULT, 1.0)
        self.assertAlmostEqual(resolve_tile_dropout(0.375, "dwsep"), 0.1)
        self.assertAlmostEqual(resolve_tile_dropout(1.0, "dwsep"), 0.1)
        self.assertAlmostEqual(resolve_tile_dropout(0.5, "standard"), 0.1)
        self.assertAlmostEqual(resolve_tile_dropout(1.0, "standard"), 0.3)
        self.assertAlmostEqual(resolve_tile_dropout(0.375, "dwsep", dropout=0.25), 0.25)
        self.assertAlmostEqual(resolve_tile_dropout(0.375, "dwsep", dropout=0.0), 0.0)
        self.assertNotIn("tile_width_mult", validated)
        self.assertNotIn("tile_block_type", validated)

        v_tile_arch = validate_training_config(
            {
                **locator_only_cfg,
                "epochs_tile": 10,
                "batch_size": 32,
                "tile_width_mult": 1,
                "tile_block_type": "  DwSep  ",
            },
            stage="tile",
        )
        self.assertIs(type(v_tile_arch["tile_width_mult"]), float)
        self.assertEqual(v_tile_arch["tile_width_mult"], 1.0)
        self.assertEqual(v_tile_arch["tile_block_type"], "dwsep")

        v_tile_std = validate_training_config(
            {
                **locator_only_cfg,
                "epochs_tile": 10,
                "batch_size": 32,
                "tile_width_mult": 0.25,
                "tile_block_type": "STANDARD",
            },
            stage="tile",
        )
        self.assertEqual(v_tile_std["tile_width_mult"], 0.25)
        self.assertEqual(v_tile_std["tile_block_type"], "standard")

        for bad_wm in (True, False, "0.5", 0, 0.0, -0.5, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for tile_width_mult={bad_wm!r}"):
                validate_training_config(
                    {**locator_only_cfg, "tile_width_mult": bad_wm},
                    stage="locator",
                )
        for bad_bt in (123, True, "", "   ", "resnet", "mobilenet"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for tile_block_type={bad_bt!r}"):
                validate_training_config(
                    {**locator_only_cfg, "tile_block_type": bad_bt},
                    stage="locator",
                )

    def test_describe_tile_cnn_architecture_metrics(self) -> None:
        arch_std_1 = describe_tile_cnn_architecture(
            num_classes=len(CLASSIFIER_CLASSES),
            width_mult=1.0,
            block_type="standard",
            input_size=TILE_INPUT_SIZE,
        )
        self.assertEqual(arch_std_1["channels"], (32, 48, 64, 128, 256, 384))
        self.assertEqual(arch_std_1["params"], 7764902)
        self.assertEqual(arch_std_1["conv_layers"], 22)
        self.assertEqual(arch_std_1["total_macs"], 510277888)
        self.assertEqual(arch_std_1["total_flops"], 2 * arch_std_1["total_macs"])
        self.assertGreater(arch_std_1["approx_onnx_fp32_mb"], 29.0)

        arch_std_025 = describe_tile_cnn_architecture(
            num_classes=len(CLASSIFIER_CLASSES),
            width_mult=0.25,
            block_type="standard",
            input_size=TILE_INPUT_SIZE,
        )
        self.assertEqual(arch_std_025["channels"], (8, 16, 16, 32, 64, 96))
        self.assertEqual(arch_std_025["params"], 490478)
        self.assertEqual(arch_std_025["conv_layers"], 21)
        self.assertEqual(arch_std_025["total_flops"], 2 * arch_std_025["total_macs"])

        arch_dw = describe_tile_cnn_architecture()
        self.assertEqual(arch_dw["width_mult"], 0.375)
        self.assertEqual(arch_dw["block_type"], "dwsep")
        self.assertEqual(arch_dw["channels"], (16, 24, 48, 96, 144))
        self.assertEqual(arch_dw["params"], 223142)
        self.assertLess(arch_dw["params"], 300_000)
        self.assertEqual(arch_dw["conv_layers"], 23)
        self.assertEqual(arch_dw["total_macs"], 12450656)
        self.assertEqual(arch_dw["total_flops"], 2 * arch_dw["total_macs"])
        self.assertGreaterEqual(arch_dw["total_flops"], 15_000_000)
        self.assertLessEqual(arch_dw["total_flops"], 25_000_000)
        self.assertLess(arch_dw["approx_onnx_fp32_mb"], 1.0)

        for bad_wm in (True, "0.5", 0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                describe_tile_cnn_architecture(width_mult=bad_wm)  # type: ignore[arg-type]
        for bad_bt in ("", "unknown", 123):
            with self.assertRaises(ValueError):
                describe_tile_cnn_architecture(block_type=bad_bt)  # type: ignore[arg-type]

    def test_train_cnn_config_loading_cli_override_and_missing_param_errors(self) -> None:
        from vision_training import train_cnn

        parser = train_cnn._build_arg_parser()

        # --data-dir defaults to "data_set" and removed synthetic-board CLI flags are absent
        args_empty = parser.parse_args([])
        self.assertEqual(args_empty.data_dir, "data_set")
        self.assertNotIn("--boards-per-epoch", parser._option_string_actions)
        self.assertNotIn("--val-boards", parser._option_string_actions)

        # Missing required training parameters without config must error
        with self.assertRaises(ValueError) as missing_ctx:
            train_cnn.resolve_training_params(args_empty)
        self.assertIn("Missing required training parameter", str(missing_ctx.exception))
        self.assertEqual(train_cnn.main([]), 1)
        self.assertEqual(train_cnn.main(["--stage", "invalid_stage"]), 1)

        # All built-in preset configs must resolve cleanly for all stages and subsets
        preset_names = (
            "gpu_100epochs.json",
            "tpu_100epochs.json",
            "keepalive_detector_5epochs.json",
        )
        for cfg_name in preset_names:
            cfg_path = VISION_DIR / "configs" / cfg_name
            for stage in ("all", "tile", "detector", "locator", "tile,locator", "locator,tile"):
                args_cfg = parser.parse_args(["--config", str(cfg_path), "--stage", stage])
                params, resolved_path = train_cnn.resolve_training_params(args_cfg)
                self.assertEqual(resolved_path, cfg_path.resolve())
                for key in ALLOWED_CONFIG_KEYS:
                    self.assertIn(key, params)

        # CLI arguments override values loaded from config file (including locator params)
        gpu_cfg = VISION_DIR / "configs" / "gpu_100epochs.json"
        args_override = parser.parse_args(
            [
                "--config",
                str(gpu_cfg),
                "--stage",
                "locator,tile",
                "--epochs-tile",
                "12",
                "--epochs-locator",
                "9",
                "--locator-batch-size",
                "16",
                "--lr",
                "0.0005",
                "--precision",
                "bf16",
                "--num-workers",
                "4",
                "--no-onnx",
            ]
        )
        overridden, _ = train_cnn.resolve_training_params(args_override)
        self.assertEqual(overridden["epochs_tile"], 12)
        self.assertEqual(overridden["epochs_locator"], 9)
        self.assertEqual(overridden["locator_batch_size"], 16)
        self.assertAlmostEqual(overridden["lr"], 0.0005)
        self.assertEqual(overridden["precision"], "bf16")
        self.assertEqual(overridden["num_workers"], 4)
        self.assertFalse(overridden["export_onnx"])
        self.assertEqual(overridden["epochs_detector"], 100)

        # CLI overrides for --tile-width-mult / --width-mult and --tile-block-type
        args_wm_alias = parser.parse_args(
            [
                "--config",
                str(gpu_cfg),
                "--stage",
                "tile",
                "--width-mult",
                "0.25",
                "--tile-block-type",
                "standard",
            ]
        )
        overridden_wm, _ = train_cnn.resolve_training_params(args_wm_alias)
        self.assertEqual(overridden_wm["tile_width_mult"], 0.25)
        self.assertEqual(overridden_wm["tile_block_type"], "standard")

        args_wm_primary = parser.parse_args(
            [
                "--config",
                str(gpu_cfg),
                "--stage",
                "tile",
                "--tile-width-mult",
                "1.0",
            ]
        )
        overridden_wm2, _ = train_cnn.resolve_training_params(args_wm_primary)
        self.assertEqual(overridden_wm2["tile_width_mult"], 1.0)
        self.assertEqual(overridden_wm2["tile_block_type"], "dwsep")

        # Partial config missing a parameter fails unless supplied via CLI
        with tempfile.TemporaryDirectory() as tmpdir:
            partial_cfg = Path(tmpdir) / "partial.json"
            partial_data = json.loads(gpu_cfg.read_text(encoding="utf-8"))
            del partial_data["lr"]
            partial_cfg.write_text(json.dumps(partial_data), encoding="utf-8")

            with self.assertRaises(ValueError) as partial_ctx:
                train_cnn.resolve_training_params(parser.parse_args(["--config", str(partial_cfg)]))
            self.assertIn("lr", str(partial_ctx.exception))

            fixed, _ = train_cnn.resolve_training_params(
                parser.parse_args(["--config", str(partial_cfg), "--lr", "0.002"])
            )
            self.assertAlmostEqual(fixed["lr"], 0.002)

            # Missing locator keys fails for --stage locator unless provided via CLI
            no_loc_cfg = Path(tmpdir) / "no_loc.json"
            no_loc_data = json.loads(gpu_cfg.read_text(encoding="utf-8"))
            del no_loc_data["epochs_locator"]
            del no_loc_data["locator_batch_size"]
            no_loc_cfg.write_text(json.dumps(no_loc_data), encoding="utf-8")

            # Still valid for --stage tile,detector
            train_cnn.resolve_training_params(
                parser.parse_args(["--config", str(no_loc_cfg), "--stage", "tile,detector"])
            )
            with self.assertRaises(ValueError) as loc_ctx:
                train_cnn.resolve_training_params(
                    parser.parse_args(["--config", str(no_loc_cfg), "--stage", "locator"])
                )
            self.assertIn("epochs_locator", str(loc_ctx.exception))
            self.assertIn("locator_batch_size", str(loc_ctx.exception))

            fixed_loc, _ = train_cnn.resolve_training_params(
                parser.parse_args(
                    [
                        "--config",
                        str(no_loc_cfg),
                        "--stage",
                        "locator",
                        "--epochs-locator",
                        "5",
                        "--locator-batch-size",
                        "4",
                    ]
                )
            )
            self.assertEqual(fixed_loc["epochs_locator"], 5)
            self.assertEqual(fixed_loc["locator_batch_size"], 4)

            bad_key_cfg = Path(tmpdir) / "bad_key.json"
            bad_key_cfg.write_text(json.dumps({"unknown_opt": 1}), encoding="utf-8")
            with self.assertRaises(ValueError) as bad_ctx:
                train_cnn.resolve_training_params(parser.parse_args(["--config", str(bad_key_cfg)]))
            self.assertIn("Unknown training parameter", str(bad_ctx.exception))

    def test_labels_json_and_sample_locator_inference_fallback(self) -> None:
        from vision_training import train_cnn

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            labels_path = train_cnn._save_labels_json(tmp)
            payload = json.loads(labels_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["locator_input_size"], LOCATOR_INPUT_SIZE)
            self.assertEqual(payload["locator_stride"], LOCATOR_STRIDE)
            self.assertEqual(payload["locator_outputs"], list(LOCATOR_OUTPUT_NAMES))

            # Simulating absent infer_screenshot / mahjongsoul_advisor must not crash training
            sample_img = tmp / "测试样本.png"
            write_image_png(sample_img, np.full((120, 160, 3), (40, 80, 40), dtype=np.uint8))
            (tmp / "tile_locator.onnx").write_bytes(b"placeholder")
            with mock.patch.dict(sys.modules, {"vision_training.infer_screenshot": None}):
                missing_outputs = train_cnn._run_sample_screenshot_inference(sample_img, tmp)
            self.assertEqual(
                missing_outputs,
                {
                    "sample_annotated_detector": None,
                    "sample_annotated_locator": None,
                    "sample_annotated_hybrid": None,
                },
            )

            if _HAS_INFER_SCREENSHOT:
                # Sample screenshot inference must not crash even when TileLocatorBackend is not yet present
                outputs = train_cnn._run_sample_screenshot_inference(sample_img, tmp)
                self.assertIn("sample_annotated_locator", outputs)

                # With mocked TileLocatorBackend (box-only and locator+tile), sample_annotated_locator.png is written
                fake_box = types.SimpleNamespace(x1=10.0, y1=12.0, x2=42.0, y2=60.0, score=0.91)
                fake_det = TileDetection(
                    bbox_xyxy=(10.0, 12.0, 42.0, 60.0),
                    code="5z",
                    confidence=0.93,
                    detector_score=0.91,
                )

                class _FakeLocatorBackend:
                    def __init__(self, locator_model_path, tile_model_path=None, **_kwargs):
                        self.locator_model_path = locator_model_path
                        self.tile_model_path = tile_model_path

                    def locate(self, _img):
                        return [fake_box]

                    def detect(self, _img):
                        return [fake_det]

                from vision_training import infer_screenshot as _inf_mod

                cn_out = tmp / "中文输出"
                cn_out.mkdir(parents=True)
                (cn_out / "tile_locator.onnx").write_bytes(b"placeholder")
                with mock.patch.object(_inf_mod, "TileLocatorBackend", _FakeLocatorBackend, create=True):
                    out_boxes = train_cnn._run_sample_screenshot_inference(sample_img, cn_out)
                    self.assertEqual(out_boxes["sample_annotated_locator"], str(cn_out / "sample_annotated_locator.png"))
                    self.assertTrue((cn_out / "sample_annotated_locator.png").is_file())

                    (cn_out / "tile_cnn.onnx").write_bytes(b"placeholder")
                    out_dets = train_cnn._run_sample_screenshot_inference(sample_img, cn_out)
                    self.assertEqual(out_dets["sample_annotated_locator"], str(cn_out / "sample_annotated_locator.png"))
                    self.assertTrue((cn_out / "sample_annotated_locator.png").is_file())

    def test_train_cnn_stage_dispatch_and_summary_schema(self) -> None:
        from vision_training import train_cnn

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            smoke_cfg = VISION_DIR / "configs" / "gpu_100epochs.json"

            # Build real dataset root with both tile/ and table/ subdirs
            data_root = tmp / "data_set"
            (data_root / "tile" / "1m").mkdir(parents=True)
            (data_root / "table").mkdir(parents=True)
            for i in range(6):
                write_image_png(data_root / "tile" / "1m" / f"s_{i}.png", _make_synthetic_tile_bgr())
            for i in range(4):
                write_image_png(
                    data_root / "table" / f"t_{i}_raw.png",
                    _make_synthetic_tile_bgr(120, 160, seed=i + 1),
                )
                lines = ["160x120"]
                if i < 3:
                    lines.append("1m 10,20 40,20 40,60 10,60")
                (data_root / "table" / f"t_{i}_boxes.txt").write_text(
                    "\n".join(lines) + "\n", encoding="utf-8"
                )

            # Separate tile-only root (no table/) and table-only root (no tile/) to prove stage-scoped scanning
            tile_only_root = tmp / "tile_only_root"
            (tile_only_root / "tile" / "1m").mkdir(parents=True)
            for i in range(4):
                write_image_png(tile_only_root / "tile" / "1m" / f"s_{i}.png", _make_synthetic_tile_bgr())

            table_only_root = tmp / "table_only_root"
            (table_only_root / "table").mkdir(parents=True)
            for i in range(3):
                write_image_png(
                    table_only_root / "table" / f"f_{i}_raw.png",
                    _make_synthetic_tile_bgr(120, 160, seed=i + 10),
                )
                (table_only_root / "table" / f"f_{i}_boxes.txt").write_text(
                    "160x120\n2p 12,18 42,18 42,60 12,60\n", encoding="utf-8"
                )

            call_order: List[str] = []
            received_types: Dict[str, type] = {}
            received_tile_kwargs: Dict[str, object] = {}

            def _fake_tile(tr, _va, *_args, **kwargs):
                call_order.append("tile")
                received_types["tile"] = type(tr[0])
                received_tile_kwargs.clear()
                received_tile_kwargs["width_mult"] = kwargs.get("width_mult")
                received_tile_kwargs["block_type"] = kwargs.get("block_type")
                return {
                    "best_epoch": 1,
                    "best_val_acc": 0.9,
                    "best_val_loss": 0.2,
                    "width_mult": kwargs.get("width_mult", DEFAULT_TILE_WIDTH_MULT),
                    "block_type": kwargs.get("block_type", DEFAULT_TILE_BLOCK_TYPE),
                    "checkpoint": "tile_cnn_best.pt",
                    "onnx": "tile_cnn.onnx",
                    "onnx_max_abs_diff": 1e-6,
                    "history": [{"epoch": 1.0, "train_loss": 0.3, "train_acc": 0.8, "val_loss": 0.2, "val_acc": 0.9, "lr": 1e-3}],
                }

            def _fake_det(tr, _va, *_args, **_kwargs):
                call_order.append("detector")
                received_types["detector"] = type(tr[0])
                return {
                    "best_epoch": 1,
                    "best_val_loss": 1.1,
                    "checkpoint": "board_detector_best.pt",
                    "onnx": "board_detector.onnx",
                    "onnx_max_abs_diff": {"hm_logits": 1e-6, "box_pred": 1e-6, "cls_logits": 1e-6},
                    "history": [{"epoch": 1.0, "train_loss": 1.4, "val_loss": 1.1, "lr": 1e-3}],
                }

            def _fake_loc(tr, _va, *_args, **_kwargs):
                call_order.append("locator")
                received_types["locator"] = type(tr[0])
                return {
                    "best_epoch": 1,
                    "best_val_loss": 0.8,
                    "checkpoint": "tile_locator_best.pt",
                    "onnx": "tile_locator.onnx",
                    "onnx_max_abs_diff": {"hm_logits": 1e-6, "box_pred": 1e-6},
                    "history": [{"epoch": 1.0, "train_loss": 1.0, "val_loss": 0.8, "lr": 1e-3}],
                }

            for stage_arg, ds_root, expected_order, expected_stage_str in (
                ("all", data_root, ["tile", "detector", "locator"], "all"),
                ("locator,tile", data_root, ["tile", "locator"], "tile,locator"),
                ("tile", tile_only_root, ["tile"], "tile"),
                ("detector", table_only_root, ["detector"], "detector"),
                ("locator", table_only_root, ["locator"], "locator"),
            ):
                call_order.clear()
                received_types.clear()
                out_dir = tmp / f"out_{stage_arg.replace(',', '_')}"
                with mock.patch.object(train_cnn, "_resolve_device_with_backend", return_value=(types.SimpleNamespace(type="cpu"), "cpu")), mock.patch.object(
                    train_cnn, "_seed_everything"
                ), mock.patch.object(
                    train_cnn, "_train_tile_stage", side_effect=_fake_tile
                ), mock.patch.object(
                    train_cnn, "_train_detector_stage", side_effect=_fake_det
                ), mock.patch.object(
                    train_cnn, "train_tile_locator", side_effect=_fake_loc
                ):
                    rc = train_cnn.main(
                        [
                            "--config",
                            str(smoke_cfg),
                            "--stage",
                            stage_arg,
                            "--data-dir",
                            str(ds_root),
                            "--output-dir",
                            str(out_dir),
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(call_order, expected_order)
                if "tile" in expected_order:
                    self.assertIs(received_types["tile"], TileSample)
                if "detector" in expected_order:
                    self.assertIs(received_types["detector"], TableSample)
                if "locator" in expected_order:
                    self.assertIs(received_types["locator"], TableSample)

                summary = json.loads((out_dir / "training_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["stage"], expected_stage_str)
                self.assertEqual(summary["stages"], expected_order)
                self.assertEqual(summary["precision"], "fp32")
                self.assertEqual(summary["precision_requested"], "auto")
                self.assertEqual(summary["precision_info"]["effective"], "fp32")
                self.assertFalse(summary["precision_info"]["use_amp"])
                self.assertFalse(summary["precision_info"]["use_scaler"])
                self.assertIn("tpu_optimization", summary)
                self.assertEqual(summary["tpu_optimization"]["tpu_compile_mode"], "auto")
                self.assertIn("resource_stats", summary)
                self.assertIsNotNone(summary["resource_stats"]["host_vm_hwm_mib"])
                self.assertEqual(summary["tile_classifier"] is not None, "tile" in expected_order)
                self.assertEqual(summary["board_detector"] is not None, "detector" in expected_order)
                self.assertEqual(summary["tile_locator"] is not None, "locator" in expected_order)
                self.assertEqual(summary["tile_data_dir"] is not None, "tile" in expected_order)
                self.assertEqual(
                    summary["table_data_dir"] is not None,
                    ("detector" in expected_order or "locator" in expected_order),
                )

            # Passing data_set/tile directly as --data-dir MUST fail strictly (no flat fallback)
            with mock.patch.object(train_cnn, "_resolve_device_with_backend", return_value=(types.SimpleNamespace(type="cpu"), "cpu")), mock.patch.object(
                train_cnn, "_seed_everything"
            ):
                rc_bad = train_cnn.main(
                    [
                        "--config",
                        str(smoke_cfg),
                        "--stage",
                        "tile",
                        "--data-dir",
                        str(data_root / "tile"),
                        "--output-dir",
                        str(tmp / "out_bad_tile_dir"),
                    ]
                )
            self.assertEqual(rc_bad, 1)

            # Config omitting tile_width_mult/tile_block_type falls back to defaults (0.375, "dwsep")
            legacy_style_cfg = tmp / "legacy_style.json"
            legacy_payload = json.loads(smoke_cfg.read_text(encoding="utf-8"))
            legacy_payload.pop("tile_width_mult", None)
            legacy_payload.pop("tile_block_type", None)
            legacy_style_cfg.write_text(json.dumps(legacy_payload), encoding="utf-8")
            with mock.patch.object(train_cnn, "_resolve_device_with_backend", return_value=(types.SimpleNamespace(type="cpu"), "cpu")), mock.patch.object(
                train_cnn, "_seed_everything"
            ), mock.patch.object(train_cnn, "_train_tile_stage", side_effect=_fake_tile):
                rc_def = train_cnn.main(
                    [
                        "--config",
                        str(legacy_style_cfg),
                        "--stage",
                        "tile",
                        "--data-dir",
                        str(tile_only_root),
                        "--output-dir",
                        str(tmp / "out_default_tile_arch"),
                    ]
                )
                self.assertEqual(rc_def, 0)
                self.assertEqual(received_tile_kwargs["width_mult"], 0.375)
                self.assertEqual(received_tile_kwargs["block_type"], "dwsep")

                rc_cli = train_cnn.main(
                    [
                        "--config",
                        str(legacy_style_cfg),
                        "--stage",
                        "tile",
                        "--tile-width-mult",
                        "0.25",
                        "--tile-block-type",
                        "standard",
                        "--data-dir",
                        str(tile_only_root),
                        "--output-dir",
                        str(tmp / "out_cli_tile_arch"),
                    ]
                )
                self.assertEqual(rc_cli, 0)
                self.assertEqual(received_tile_kwargs["width_mult"], 0.25)
                self.assertEqual(received_tile_kwargs["block_type"], "standard")

    def test_plot_training_curves_supports_1_to_3_stages(self) -> None:
        from vision_training import train_cnn

        created_ncols: List[int] = []

        class _FakeAxis:
            def plot(self, *_a, **_kw):
                pass

            def set_title(self, *_a, **_kw):
                pass

            def set_xlabel(self, *_a, **_kw):
                pass

            def set_ylim(self, *_a, **_kw):
                pass

            def legend(self, *_a, **_kw):
                pass

            def grid(self, *_a, **_kw):
                pass

        class _FakeFig:
            def tight_layout(self):
                pass

            def savefig(self, out_path, **_kw):
                Path(out_path).write_bytes(b"png")

        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = lambda *_a, **_kw: None
        fake_plt = types.ModuleType("matplotlib.pyplot")

        def _subplots(_nrows, ncols, **_kw):
            created_ncols.append(ncols)
            axes = _FakeAxis() if ncols == 1 else [_FakeAxis() for _ in range(ncols)]
            return _FakeFig(), axes

        fake_plt.subplots = _subplots
        fake_plt.close = lambda *_a, **_kw: None

        tile_res = {"history": [{"epoch": 1.0, "train_loss": 0.3, "val_loss": 0.2, "train_acc": 0.8, "val_acc": 0.9}]}
        det_res = {"history": [{"epoch": 1.0, "train_loss": 1.2, "val_loss": 1.0}]}
        loc_res = {"history": [{"epoch": 1.0, "train_loss": 0.9, "val_loss": 0.7}]}

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict(
            sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}
        ):
            tmp = Path(tmpdir)
            self.assertIsNotNone(train_cnn._plot_training_curves(tmp, None, None, loc_res))
            self.assertIsNotNone(train_cnn._plot_training_curves(tmp, tile_res, None, loc_res))
            self.assertIsNotNone(train_cnn._plot_training_curves(tmp, tile_res, det_res, loc_res))
        self.assertEqual(created_ncols, [1, 3, 4])

    def test_constants_module_is_pure_python_zero_heavy_deps(self) -> None:
        tree = ast.parse((VISION_DIR / "cnn" / "constants.py").read_text(encoding="utf-8"))
        imported_roots: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])
        for forbidden in ("torch", "cv2", "numpy", "onnx", "matplotlib"):
            self.assertNotIn(forbidden, imported_roots)


class TestTpuBackendResolution(unittest.TestCase):
    @staticmethod
    def _make_fake_torch(cuda_available: bool = False):
        class _FakeDevice:
            def __init__(self, spec: str) -> None:
                self.spec = str(spec)
                self.type = self.spec.split(":", 1)[0]

            def __str__(self) -> str:
                return self.spec

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: cuda_available,
            manual_seed_all=lambda _s: None,
        )
        fake_torch.device = lambda spec: _FakeDevice(spec)
        fake_torch.zeros = lambda *args, **kwargs: types.SimpleNamespace(
            device=kwargs.get("device"),
            detach=lambda: None,
        )
        fake_torch.manual_seed = lambda _s: None
        return fake_torch

    def test_resolve_device_with_backend_precedence_and_explicit_errors(self) -> None:
        from vision_training import train_cnn

        # 1) auto prefers CUDA over TPU/CPU
        fake_torch_cuda = self._make_fake_torch(cuda_available=True)
        with mock.patch.dict(sys.modules, {"torch": fake_torch_cuda}):
            dev, backend = train_cnn._resolve_device_with_backend("auto")
            self.assertEqual(dev.type, "cuda")
            self.assertEqual(backend, "cuda")

        # 2) auto picks torch_tpu when CUDA unavailable and torch_tpu works
        #    (must NOT call torch.tpu.is_available, which raises RuntimeError in TorchTPU)
        def _forbid_tpu_is_available():
            raise RuntimeError("is_available is internal to TorchTPU")

        fake_torch = self._make_fake_torch(cuda_available=False)
        fake_torch.accelerator = types.SimpleNamespace(
            is_available=lambda: True,
            current_accelerator=lambda: types.SimpleNamespace(type="tpu"),
        )
        fake_torch.tpu = types.SimpleNamespace(is_available=_forbid_tpu_is_available)
        fake_torch_tpu = types.ModuleType("torch_tpu")
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch_tpu": fake_torch_tpu}):
            dev, backend = train_cnn._resolve_device_with_backend("auto")
            self.assertEqual(dev.type, "tpu")
            self.assertEqual(backend, "torch_tpu")
            self.assertTrue(train_cnn._is_tpu_device(dev))
            self.assertFalse(train_cnn._is_xla_device(dev))

        # 3) auto falls back to torch_xla only when XLA hardware type is TPU
        fake_torch_no_tpu = self._make_fake_torch(cuda_available=False)
        fake_xla_dev = types.SimpleNamespace(type="xla")
        fake_xla = types.ModuleType("torch_xla")
        fake_xla.device = lambda *args: fake_xla_dev
        fake_xla_rt = types.ModuleType("torch_xla.runtime")
        fake_xla_rt.device_type = lambda: "TPU"
        with mock.patch.dict(
            sys.modules,
            {
                "torch": fake_torch_no_tpu,
                "torch_tpu": None,
                "torch_xla": fake_xla,
                "torch_xla.runtime": fake_xla_rt,
            },
        ), mock.patch.object(train_cnn, "_has_tpu_hardware_env", return_value=True):
            dev, backend = train_cnn._resolve_device_with_backend("auto")
            self.assertEqual(dev.type, "xla")
            self.assertEqual(backend, "torch_xla")
            self.assertTrue(train_cnn._is_tpu_device(dev))
            self.assertTrue(train_cnn._is_xla_device(dev))

        # 4) auto does NOT pick XLA-CPU when torch_xla reports CPU
        fake_xla_rt.device_type = lambda: "CPU"
        with mock.patch.dict(
            sys.modules,
            {
                "torch": fake_torch_no_tpu,
                "torch_tpu": None,
                "torch_xla": fake_xla,
                "torch_xla.runtime": fake_xla_rt,
            },
        ), mock.patch.object(train_cnn, "_has_tpu_hardware_env", return_value=False):
            dev, backend = train_cnn._resolve_device_with_backend("auto")
            self.assertEqual(dev.type, "cpu")
            self.assertEqual(backend, "cpu")

        # 5) Explicit "tpu" and "xla" fail clearly when backends are unavailable
        with mock.patch.dict(
            sys.modules,
            {
                "torch": fake_torch_no_tpu,
                "torch_tpu": None,
                "torch_xla": None,
            },
        ):
            with self.assertRaises(RuntimeError) as tpu_err:
                train_cnn._resolve_device_with_backend("tpu")
            self.assertIn("torch_tpu", str(tpu_err.exception))
            with self.assertRaises(RuntimeError) as xla_err:
                train_cnn._resolve_device_with_backend("xla")
            self.assertIn("torch_xla", str(xla_err.exception))

        # 6) Explicit "xla:0" succeeds when torch_xla is available
        with mock.patch.dict(
            sys.modules,
            {"torch": fake_torch_no_tpu, "torch_xla": fake_xla, "torch_xla.runtime": fake_xla_rt},
        ):
            dev, backend = train_cnn._resolve_device_with_backend("xla:0")
            self.assertEqual(dev.type, "xla")
            self.assertEqual(backend, "torch_xla")

    def test_grad_scaler_and_cpu_state_dict_helpers(self) -> None:
        from vision_training import train_cnn

        self.assertIsNone(train_cnn._make_grad_scaler(False))

        class _FakeTensor:
            def __init__(self, dev_type: str) -> None:
                self.device = types.SimpleNamespace(type=dev_type)
                self.moved_to_cpu = False

            def detach(self):
                return self

            def cpu(self):
                self.moved_to_cpu = True
                return self

            def clone(self):
                return self

        t = _FakeTensor("xla")
        fake_model = types.SimpleNamespace(state_dict=lambda: {"w": t})
        with mock.patch.object(train_cnn, "_xla_sync") as mock_sync:
            sd = train_cnn._cpu_state_dict(fake_model)
        mock_sync.assert_called_once()
        self.assertTrue(sd["w"].moved_to_cpu)

    def test_strict_precision_resolution_and_no_silent_fallback(self) -> None:
        import contextlib
        import io
        from vision_training import train_cnn

        def _make_fake_torch(
            *,
            native_bf16: bool = True,
            emulated_bf16: bool = True,
            device_name: str = "NVIDIA L4",
            autocast_available: Optional[Dict[str, bool]] = None,
            conv_output_dtype_override: Any = None,
            raise_on_autocast: Optional[Exception] = None,
            finite_output: bool = True,
        ):
            avail_map = autocast_available if autocast_available is not None else {
                "cuda": True,
                "tpu": True,
                "xla": True,
                "cpu": True,
            }
            active_dtype_stack: List[Any] = []

            class _FakeTensor:
                def __init__(self, dtype, device) -> None:
                    self.dtype = dtype
                    self.device = device

                def all(self):
                    return self

                def item(self) -> bool:
                    return finite_output

            @contextlib.contextmanager
            def _fake_autocast(device_type: str, dtype=None, enabled: bool = True):
                if raise_on_autocast is not None and enabled:
                    raise raise_on_autocast
                if enabled:
                    active_dtype_stack.append(dtype)
                try:
                    yield
                finally:
                    if enabled:
                        active_dtype_stack.pop()

            def _is_bf16_supported(including_emulation: bool = True) -> bool:
                return emulated_bf16 if including_emulation else native_bf16

            def _fake_conv2d(x, _w):
                if conv_output_dtype_override is not None:
                    out_dt = conv_output_dtype_override
                elif active_dtype_stack:
                    out_dt = active_dtype_stack[-1]
                else:
                    out_dt = x.dtype
                return _FakeTensor(out_dt, x.device)

            fake_torch = types.ModuleType("torch")
            fake_torch.float32 = "torch.float32"
            fake_torch.float16 = "torch.float16"
            fake_torch.bfloat16 = "torch.bfloat16"
            fake_torch.no_grad = contextlib.nullcontext
            fake_torch.ones = lambda _shape, device=None, dtype=None: _FakeTensor(dtype, device)
            fake_torch.isfinite = lambda t: t
            fake_torch.nn = types.SimpleNamespace(functional=types.SimpleNamespace(conv2d=_fake_conv2d))
            fake_torch.cuda = types.SimpleNamespace(
                is_bf16_supported=_is_bf16_supported,
                get_device_name=lambda _idx=0: device_name,
            )
            fake_torch.amp = types.SimpleNamespace(
                autocast=_fake_autocast,
                autocast_mode=types.SimpleNamespace(
                    is_autocast_available=lambda dev_type: bool(avail_map.get(dev_type, False))
                ),
            )
            return fake_torch

        cuda_dev = types.SimpleNamespace(type="cuda")
        tpu_dev = types.SimpleNamespace(type="tpu")
        xla_dev = types.SimpleNamespace(type="xla")
        cpu_dev = types.SimpleNamespace(type="cpu")

        # 1) CUDA with native BF16 (e.g. L4/A100/H100)
        fake_l4 = _make_fake_torch(native_bf16=True, emulated_bf16=True, device_name="NVIDIA L4")
        with mock.patch.dict(sys.modules, {"torch": fake_l4}):
            p_auto = train_cnn._resolve_training_precision(cuda_dev, "auto", "cuda")
            self.assertEqual(p_auto["effective"], "bf16")
            self.assertTrue(p_auto["use_amp"])
            self.assertEqual(p_auto["amp_dtype"], fake_l4.bfloat16)
            self.assertFalse(p_auto["use_scaler"])

            p_bf16 = train_cnn._resolve_training_precision(cuda_dev, "bf16", "cuda")
            self.assertEqual(p_bf16["effective"], "bf16")
            self.assertFalse(p_bf16["use_scaler"])

            p_fp16 = train_cnn._resolve_training_precision(cuda_dev, "fp16", "cuda")
            self.assertEqual(p_fp16["effective"], "fp16")
            self.assertTrue(p_fp16["use_scaler"])
            self.assertEqual(p_fp16["amp_dtype"], fake_l4.float16)

            p_fp32 = train_cnn._resolve_training_precision(cuda_dev, "fp32", "cuda")
            self.assertEqual(p_fp32["effective"], "fp32")
            self.assertFalse(p_fp32["use_amp"])
            self.assertFalse(p_fp32["use_scaler"])

        # 2) CUDA without native BF16 (e.g. T4 SM 7.5 where emulated=True, native=False)
        fake_t4 = _make_fake_torch(native_bf16=False, emulated_bf16=True, device_name="Tesla T4")
        with mock.patch.dict(sys.modules, {"torch": fake_t4}):
            p_t4_auto = train_cnn._resolve_training_precision(cuda_dev, "auto", "cuda")
            self.assertEqual(p_t4_auto["effective"], "fp16")
            self.assertTrue(p_t4_auto["use_amp"])
            self.assertTrue(p_t4_auto["use_scaler"])

            with self.assertRaises(RuntimeError) as t4_bf16_err:
                train_cnn._resolve_training_precision(cuda_dev, "bf16", "cuda")
            self.assertIn("Tesla T4", str(t4_bf16_err.exception))
            self.assertIn("Refusing silent fallback", str(t4_bf16_err.exception))

        # 3) Silent no-op autocast (conv2d stays float32) MUST be rejected
        fake_noop = _make_fake_torch(
            native_bf16=True,
            conv_output_dtype_override="torch.float32",
        )
        with mock.patch.dict(sys.modules, {"torch": fake_noop}):
            for dev, backend, prec in (
                (cuda_dev, "cuda", "bf16"),
                (cuda_dev, "cuda", "fp16"),
                (cuda_dev, "cuda", "auto"),
                (tpu_dev, "torch_tpu", "bf16"),
                (tpu_dev, "torch_tpu", "auto"),
                (cpu_dev, "cpu", "bf16"),
            ):
                with self.assertRaises(RuntimeError) as noop_err:
                    train_cnn._resolve_training_precision(dev, prec, backend)
                self.assertIn("did not lower conv2d dtype", str(noop_err.exception))

        # 4) TPU / XLA verified BF16 works; fp16 rejected; unavailable autocast rejected (no silent fp32 fallback)
        fake_tpu_ok = _make_fake_torch()
        with mock.patch.dict(sys.modules, {"torch": fake_tpu_ok}), mock.patch.object(train_cnn, "_xla_sync"):
            for dev, backend in ((tpu_dev, "torch_tpu"), (xla_dev, "torch_xla")):
                for prec in ("auto", "bf16"):
                    p_tpu = train_cnn._resolve_training_precision(dev, prec, backend)
                    self.assertEqual(p_tpu["effective"], "bf16")
                    self.assertTrue(p_tpu["use_amp"])
                    self.assertFalse(p_tpu["use_scaler"])
                with self.assertRaises(RuntimeError) as tpu_fp16_err:
                    train_cnn._resolve_training_precision(dev, "fp16", backend)
                self.assertIn("not supported on TPU/XLA", str(tpu_fp16_err.exception))
                p_tpu_fp32 = train_cnn._resolve_training_precision(dev, "fp32", backend)
                self.assertEqual(p_tpu_fp32["effective"], "fp32")
                self.assertFalse(p_tpu_fp32["use_amp"])

        fake_tpu_no_amp = _make_fake_torch(autocast_available={"cuda": True, "tpu": False, "xla": False, "cpu": True})
        with mock.patch.dict(sys.modules, {"torch": fake_tpu_no_amp}):
            for dev, backend in ((tpu_dev, "torch_tpu"), (xla_dev, "torch_xla")):
                for prec in ("bf16", "auto"):
                    with self.assertRaises(RuntimeError) as no_amp_err:
                        train_cnn._resolve_training_precision(dev, prec, backend)
                    self.assertIn("Refusing silent fallback", str(no_amp_err.exception))

        # 5) CPU: auto->fp32, fp32->fp32, fp16->error, bf16->verified or error
        with mock.patch.dict(sys.modules, {"torch": fake_tpu_ok}):
            self.assertEqual(train_cnn._resolve_training_precision(cpu_dev, "auto", "cpu")["effective"], "fp32")
            p_cpu_bf16 = train_cnn._resolve_training_precision(cpu_dev, "bf16", "cpu")
            self.assertEqual(p_cpu_bf16["effective"], "bf16")
            self.assertTrue(p_cpu_bf16["use_amp"])
            self.assertFalse(p_cpu_bf16["use_scaler"])
            with self.assertRaises(RuntimeError):
                train_cnn._resolve_training_precision(cpu_dev, "fp16", "cpu")

        # 6) _autocast_ctx propagates errors (never silently degrades to nullcontext)
        fake_broken = _make_fake_torch(raise_on_autocast=RuntimeError("boom autocast"))
        with mock.patch.dict(sys.modules, {"torch": fake_broken}):
            with self.assertRaises(RuntimeError) as ctx_err:
                with train_cnn._autocast_ctx(tpu_dev, True, fake_broken.bfloat16):
                    pass
            self.assertIn("boom autocast", str(ctx_err.exception))

        # 7) train_cnn.main() exits with code 1 and clear stderr when precision is unsupported on resolved device
        smoke_cfg = VISION_DIR / "configs" / "gpu_100epochs.json"
        err_buf = io.StringIO()
        with mock.patch.dict(sys.modules, {"torch": fake_t4}), mock.patch.object(
            train_cnn, "_resolve_device_with_backend", return_value=(cuda_dev, "cuda")
        ), mock.patch.object(sys, "stderr", err_buf):
            rc = train_cnn.main(["--config", str(smoke_cfg), "--precision", "bf16"])
        self.assertEqual(rc, 1)
        self.assertIn("Refusing silent fallback", err_buf.getvalue())

    def test_tpu_safe_batchnorm2d_casts_bf16_to_fp32_and_restores_dtype(self) -> None:
        import contextlib
        from vision_training.cnn import models as cnn_models

        super_calls: List[Dict[str, Any]] = []
        autocast_disabled_calls: List[Tuple[str, bool]] = []
        float_cast_count = 0

        class _FakeTensor:
            def __init__(self, arr: np.ndarray, dtype: str, dev_type: str) -> None:
                self.arr = np.asarray(arr, dtype=np.float32)
                self.dtype = dtype
                self.device = types.SimpleNamespace(type=dev_type)
                self.shape = self.arr.shape

            def detach(self):
                return self

            def float(self):
                nonlocal float_cast_count
                float_cast_count += 1
                return _FakeTensor(self.arr.copy(), "torch.float32", self.device.type)

            def to(self, dtype=None):
                return _FakeTensor(self.arr.copy(), dtype or self.dtype, self.device.type)

            def view(self, *shape):
                return _FakeTensor(self.arr.reshape(*shape), self.dtype, self.device.type)

            def mean(self, dim=None):
                return _FakeTensor(self.arr.mean(axis=dim), self.dtype, self.device.type)

            def __sub__(self, other):
                rhs = other.arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self.arr - rhs, self.dtype, self.device.type)

            def __add__(self, other):
                rhs = other.arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self.arr + rhs, self.dtype, self.device.type)

            def __mul__(self, other):
                rhs = other.arr if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self.arr * rhs, self.dtype, self.device.type)

            def mul_(self, factor: float):
                self.arr = self.arr * float(factor)
                return self

            def add_(self, other, alpha: float = 1.0):
                rhs = other.arr if isinstance(other, _FakeTensor) else float(other)
                self.arr = self.arr + rhs * float(alpha)
                return self

        class _FakeBaseBN2d:
            def __init__(self, num_features: int) -> None:
                self.num_features = num_features
                self.training = True
                self.track_running_stats = True
                self.momentum = 0.1
                self.eps = 1e-5
                self.running_mean = _FakeTensor(np.zeros(num_features, dtype=np.float32), "torch.float32", "tpu")
                self.running_var = _FakeTensor(np.ones(num_features, dtype=np.float32), "torch.float32", "tpu")
                self.weight = _FakeTensor(np.full(num_features, 1.5, dtype=np.float32), "torch.float32", "tpu")
                self.bias = _FakeTensor(np.full(num_features, -0.25, dtype=np.float32), "torch.float32", "tpu")
                self.num_batches_tracked = _FakeTensor(np.array(0.0, dtype=np.float32), "torch.int64", "tpu")

            def _check_input_dim(self, _x) -> None:
                pass

            def forward(self, x):
                super_calls.append({"input_dtype": x.dtype, "dev": x.device.type})
                return x

        @contextlib.contextmanager
        def _fake_autocast(device_type: str, enabled: bool = True):
            autocast_disabled_calls.append((device_type, enabled))
            yield

        fake_nn = types.ModuleType("torch.nn")
        fake_nn.BatchNorm2d = _FakeBaseBN2d

        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "torch.bfloat16"
        fake_torch.float16 = "torch.float16"
        fake_torch.float32 = "torch.float32"
        fake_torch.Tensor = _FakeTensor
        fake_torch.no_grad = contextlib.nullcontext
        fake_torch.rsqrt = lambda t: _FakeTensor(1.0 / np.sqrt(t.arr), t.dtype, t.device.type)
        fake_torch.nn = fake_nn
        fake_torch.amp = types.SimpleNamespace(
            autocast=_fake_autocast,
            autocast_mode=types.SimpleNamespace(is_autocast_available=lambda dev: dev == "tpu"),
        )

        rng = np.random.default_rng(7)
        x_np = rng.normal(loc=2.0, scale=1.5, size=(2, 4, 3, 3)).astype(np.float32)

        with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.nn": fake_nn}):
            bn = cnn_models._make_batchnorm2d(4)
            # 1) Single-pass training mode on TPU with bf16 input: casts input ONCE to fp32, updates EMA, restores bf16
            float_cast_count = 0
            out_tr = bn.forward(_FakeTensor(x_np, "torch.bfloat16", "tpu"))
            self.assertEqual(out_tr.dtype, "torch.bfloat16")
            self.assertEqual(float_cast_count, 1)  # Single FP32 cast (no duplicate input.float / weight.float)
            self.assertEqual(autocast_disabled_calls[-1], ("tpu", False))
            # Check exact mathematical match against reference BatchNorm2d
            exp_mean = x_np.mean(axis=(0, 2, 3))
            exp_var_biased = x_np.var(axis=(0, 2, 3), ddof=0)
            exp_var_unbiased = x_np.var(axis=(0, 2, 3), ddof=1)
            exp_out = (x_np - exp_mean[None, :, None, None]) / np.sqrt(exp_var_biased[None, :, None, None] + 1e-5) * 1.5 - 0.25
            self.assertLess(float(np.max(np.abs(out_tr.arr - exp_out))), 1e-5)
            self.assertLess(float(np.max(np.abs(bn.running_mean.arr - 0.1 * exp_mean))), 1e-5)
            self.assertLess(float(np.max(np.abs(bn.running_var.arr - (0.9 * 1.0 + 0.1 * exp_var_unbiased)))), 1e-5)

            # 2) Single-pass eval mode on TPU with bf16 input
            bn.training = False
            float_cast_count = 0
            out_ev = bn.forward(_FakeTensor(x_np, "torch.bfloat16", "tpu"))
            self.assertEqual(out_ev.dtype, "torch.bfloat16")
            self.assertEqual(float_cast_count, 1)
            exp_ev = (x_np - bn.running_mean.arr[None, :, None, None]) / np.sqrt(bn.running_var.arr[None, :, None, None] + 1e-5) * 1.5 - 0.25
            self.assertLess(float(np.max(np.abs(out_ev.arr - exp_ev))), 1e-5)

            # 3) Non-TPU device delegates directly to super().forward
            out_cpu = bn.forward(_FakeTensor(x_np, "torch.float32", "cpu"))
            self.assertEqual(out_cpu.dtype, "torch.float32")
            self.assertEqual(len(super_calls), 1)

    def test_tpu_utilization_helpers_prefetch_static_pad_compile_and_shared_epoch(self) -> None:
        from vision_training import train_cnn
        from vision_training.cnn.dataset import SharedEpochCounter

        # 1) SharedEpochCounter propagates updates across attached instances (persistent_workers safe)
        c_owner = SharedEpochCounter(initial=1)
        try:
            self.assertEqual(c_owner.get(), 1)
            if c_owner.shm_name is not None:
                c_worker = SharedEpochCounter(initial=1, shm_name=c_owner.shm_name)
                try:
                    self.assertEqual(c_worker.get(), 1)
                    c_owner.set(42)
                    self.assertEqual(c_worker.get(), 42)
                finally:
                    c_worker.close()
        finally:
            c_owner.close()

        # 2) _dataloader_kwargs_for_device enables persistent_workers, prefetch_factor, worker_init_fn, and TPU spawn
        tpu_dev = types.SimpleNamespace(type="tpu")
        cuda_dev = types.SimpleNamespace(type="cuda")
        self.assertEqual(train_cnn._dataloader_kwargs_for_device(tpu_dev, 0), {})
        tpu_kw = train_cnn._dataloader_kwargs_for_device(tpu_dev, 4)
        self.assertEqual(tpu_kw["multiprocessing_context"], "spawn")
        self.assertTrue(tpu_kw["persistent_workers"])
        self.assertEqual(tpu_kw["prefetch_factor"], 4)
        self.assertIs(tpu_kw["worker_init_fn"], train_cnn._dataloader_worker_init)
        cuda_kw = train_cnn._dataloader_kwargs_for_device(cuda_dev, 2)
        self.assertNotIn("multiprocessing_context", cuda_kw)
        self.assertTrue(cuda_kw["persistent_workers"])

        # 3) _unwrap_compiled_model strips _orig_mod wrappers cleanly
        raw = types.SimpleNamespace(state_dict=lambda: {"conv.weight": 1})
        wrapped = types.SimpleNamespace(_orig_mod=raw)
        self.assertIs(train_cnn._unwrap_compiled_model(wrapped), raw)
        self.assertEqual(train_cnn._cpu_state_dict(wrapped), {"conv.weight": 1})

        # 4) _DevicePrefetchLoader preserves batch order and propagates producer errors on TPU
        class _DummyTensor:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.moved_to = None

            def to(self, dev, non_blocking: bool = False):
                self.moved_to = dev
                return self

        batches = [(_DummyTensor(i), {"k": _DummyTensor(i + 100)}) for i in range(6)]
        prefetched = list(train_cnn._DevicePrefetchLoader(batches, tpu_dev, max_prefetch=2))
        self.assertEqual([b[0].idx for b in prefetched], [0, 1, 2, 3, 4, 5])
        self.assertTrue(all(b[0].moved_to is tpu_dev and b[1]["k"].moved_to is tpu_dev for b in prefetched))

        def _failing_loader():
            yield _DummyTensor(0)
            raise ValueError("simulated worker boom")

        with self.assertRaises(ValueError) as pf_err:
            list(train_cnn._DevicePrefetchLoader(_failing_loader(), tpu_dev, max_prefetch=2))
        self.assertIn("simulated worker boom", str(pf_err.exception))

        # 5) _slice_preds handles arrays/tensors, tuples, and lists
        sliced_arr = train_cnn._slice_preds(np.arange(6), 2)
        self.assertEqual(sliced_arr.tolist(), [0, 1])
        sliced_list = train_cnn._slice_preds([np.arange(4), np.arange(4) + 5], 2)
        self.assertEqual([x.tolist() for x in sliced_list], [[0, 1], [5, 6]])
        sliced_tup = train_cnn._slice_preds((np.arange(8), np.arange(8) + 10), 3)
        self.assertEqual(len(sliced_tup), 2)
        self.assertEqual(sliced_tup[0].tolist(), [0, 1, 2])
        self.assertEqual(sliced_tup[1].tolist(), [10, 11, 12])

        # 6) _maybe_compile_model_for_tpu: off returns raw; on fails fast when unavailable; auto logs & records reason
        dummy_model = object()
        m_off, info_off = train_cnn._maybe_compile_model_for_tpu(
            dummy_model, tpu_dev, use_amp=True, amp_dtype="bf16", compile_mode="off", device_backend="torch_tpu"
        )
        self.assertIs(m_off, dummy_model)
        self.assertFalse(info_off["enabled"])

        fake_torch_no_compile = types.ModuleType("torch")
        fake_torch_no_compile.compile = None
        fake_nn = types.ModuleType("torch.nn")
        with mock.patch.dict(sys.modules, {"torch": fake_torch_no_compile, "torch.nn": fake_nn}):
            with self.assertRaises(RuntimeError) as comp_err:
                train_cnn._maybe_compile_model_for_tpu(
                    dummy_model, tpu_dev, use_amp=True, amp_dtype="bf16", compile_mode="on", device_backend="torch_tpu"
                )
            self.assertIn("Refusing silent fallback", str(comp_err.exception))

            m_auto, info_auto = train_cnn._maybe_compile_model_for_tpu(
                dummy_model, tpu_dev, use_amp=True, amp_dtype="bf16", compile_mode="auto", device_backend="torch_tpu"
            )
            self.assertIs(m_auto, dummy_model)
            self.assertFalse(info_auto["enabled"])
            self.assertIn("unavailable", info_auto["reason"])


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestPyTorchAndOnnxPipeline(unittest.TestCase):
    def test_mahjong_tile_cnn_forward_backward_and_pooling(self) -> None:
        import torch
        import torch.nn as nn
        from vision_training.cnn.models import MahjongTileCNN

        for block_type, width_mult, expected_dropout in (
            ("dwsep", 0.375, 0.1),
            ("standard", 0.25, 0.1),
            ("standard", 1.0, 0.3),
        ):
            model = MahjongTileCNN(
                num_classes=len(CLASSIFIER_CLASSES),
                width_mult=width_mult,
                block_type=block_type,
            )
            modules = list(model.modules())
            self.assertTrue(any(isinstance(m, nn.AvgPool2d) for m in modules))
            self.assertFalse(any(isinstance(m, nn.AdaptiveAvgPool2d) for m in modules))
            self.assertEqual(model.width_mult, width_mult)
            self.assertEqual(model.block_type, block_type)
            self.assertAlmostEqual(model.dropout, expected_dropout)
            self.assertIsInstance(model.drop, nn.Dropout)
            self.assertAlmostEqual(model.drop.p, expected_dropout)

            arch = describe_tile_cnn_architecture(
                num_classes=len(CLASSIFIER_CLASSES),
                width_mult=width_mult,
                block_type=block_type,
                input_size=TILE_INPUT_SIZE,
            )
            self.assertEqual(model.channels, arch["channels"])
            self.assertEqual(sum(p.numel() for p in model.parameters()), arch["params"])
            self.assertEqual(
                sum(1 for m in modules if isinstance(m, nn.Conv2d)),
                arch["conv_layers"],
            )

            x = torch.randn(2, 3, TILE_INPUT_SIZE, TILE_INPUT_SIZE, dtype=torch.float32)
            y = torch.tensor([0, 37], dtype=torch.long)
            logits = model(x)
            self.assertEqual(tuple(logits.shape), (2, 38))

            loss = nn.CrossEntropyLoss()(logits, y)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()

            grads = [p.grad for p in model.parameters() if p.requires_grad]
            self.assertTrue(all(g is not None and torch.isfinite(g).all().item() for g in grads))

        default_model = MahjongTileCNN()
        self.assertEqual(default_model.width_mult, 0.375)
        self.assertEqual(default_model.block_type, "dwsep")
        self.assertAlmostEqual(default_model.dropout, 0.1)
        self.assertEqual(default_model.channels, (16, 24, 48, 96, 144))

        explicit_drop_model = MahjongTileCNN(dropout=0.25)
        self.assertAlmostEqual(explicit_drop_model.dropout, 0.25)
        self.assertAlmostEqual(explicit_drop_model.drop.p, 0.25)
        no_drop_model = MahjongTileCNN(dropout=0.0)
        self.assertIsInstance(no_drop_model.drop, nn.Identity)

    def test_mahjong_locator_cnn_and_loss_forward_backward(self) -> None:
        import torch
        from vision_training.cnn.models import MahjongLocatorCNN, MahjongLocatorLoss

        model = MahjongLocatorCNN(
            base_channels=LOCATOR_BASE_CHANNELS,
            fpn_channels=LOCATOR_FPN_CHANNELS,
        )
        self.assertFalse(hasattr(model, "cls_head"))
        criterion = MahjongLocatorLoss(hm_weight=1.0, box_weight=2.0, alpha=2.0, beta=4.0)

        x = torch.randn(2, 3, LOCATOR_INPUT_SIZE, LOCATOR_INPUT_SIZE, dtype=torch.float32)
        hm_logits, box_pred = model(x)
        fm = LOCATOR_INPUT_SIZE // LOCATOR_STRIDE
        self.assertEqual(tuple(hm_logits.shape), (2, 1, fm, fm))
        self.assertEqual(tuple(box_pred.shape), (2, 4, fm, fm))

        boxes = np.array([[100.0, 200.0, 140.0, 260.0], [300.0, 320.0, 336.0, 372.0]], dtype=np.float32)
        cls_ids = np.array([1, 34], dtype=np.int64)
        np_t = encode_centernet_targets(boxes, cls_ids)
        targets = {
            k: torch.from_numpy(v).unsqueeze(0).repeat(2, *([1] * v.ndim))
            for k, v in np_t.items()
        }

        total, parts = criterion.compute_loss_components((hm_logits, box_pred), targets)
        self.assertEqual(total.ndim, 0)
        self.assertEqual(set(parts.keys()), {"hm_loss", "box_loss", "total_loss"})
        self.assertTrue(torch.isfinite(total).item())
        self.assertAlmostEqual(float(parts["total_loss"].item()), float(total.item()), places=6)
        total.backward()

        grads = [p.grad for p in model.parameters() if p.requires_grad]
        self.assertTrue(all(g is not None and torch.isfinite(g).all().item() for g in grads))

        # Zero positive boxes + bfloat16 inputs must stay finite with box_loss == 0.0
        empty_t = encode_centernet_targets(np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64))
        empty_targets = {k: torch.from_numpy(v).unsqueeze(0) for k, v in empty_t.items()}
        hm_bf16 = torch.randn((1, 1, fm, fm), dtype=torch.bfloat16, requires_grad=True)
        box_bf16 = torch.randn((1, 4, fm, fm), dtype=torch.bfloat16, requires_grad=True)
        total_empty, parts_empty = criterion.compute_loss_components((hm_bf16, box_bf16), empty_targets)
        self.assertEqual(total_empty.dtype, torch.float32)
        self.assertAlmostEqual(float(parts_empty["box_loss"].item()), 0.0, places=6)
        total_empty.backward()
        self.assertTrue(torch.isfinite(hm_bf16.grad).all().item())
        self.assertTrue(torch.isfinite(box_bf16.grad).all().item())

    def test_mahjong_detector_cnn_and_loss_forward_backward(self) -> None:
        import torch
        from vision_training.cnn.models import MahjongDetectorCNN, MahjongDetectorLoss

        model = MahjongDetectorCNN(num_classes=len(TILE_CLASSES), base_channels=32)
        criterion = MahjongDetectorLoss()

        x = torch.randn(2, 3, DETECTOR_INPUT_SIZE, DETECTOR_INPUT_SIZE, dtype=torch.float32)
        hm_logits, box_pred, cls_logits = model(x)
        fm = DETECTOR_INPUT_SIZE // DETECTOR_STRIDE
        self.assertEqual(tuple(hm_logits.shape), (2, 1, fm, fm))
        self.assertEqual(tuple(box_pred.shape), (2, 4, fm, fm))
        self.assertEqual(tuple(cls_logits.shape), (2, 37, fm, fm))

        boxes = np.array([[100.0, 200.0, 140.0, 260.0], [300.0, 320.0, 336.0, 372.0]], dtype=np.float32)
        cls_ids = np.array([1, 34], dtype=np.int64)
        np_t = encode_centernet_targets(boxes, cls_ids)
        targets = {
            k: torch.from_numpy(v).unsqueeze(0).repeat(2, *([1] * v.ndim))
            for k, v in np_t.items()
        }

        loss = criterion((hm_logits, box_pred, cls_logits), targets)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()

        grads = [p.grad for p in model.parameters() if p.requires_grad]
        self.assertTrue(all(g is not None and torch.isfinite(g).all().item() for g in grads))

    def test_detector_loss_fp16_amp_numerical_stability(self) -> None:
        import contextlib
        import torch
        from vision_training.cnn.models import MahjongDetectorLoss

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        criterion = MahjongDetectorLoss().to(device)

        batch_size = 8
        fm = DETECTOR_INPUT_SIZE // DETECTOR_STRIDE  # 160
        boxes = np.array(
            [[16.0 + (i % 5) * 110.0, 20.0 + (i // 5) * 140.0, 48.0 + (i % 5) * 110.0, 68.0 + (i // 5) * 140.0] for i in range(20)],
            dtype=np.float32,
        )
        cls_ids = np.arange(20, dtype=np.int64) % len(TILE_CLASSES)
        np_t = encode_centernet_targets(boxes, cls_ids)
        targets = {
            k: torch.from_numpy(v).unsqueeze(0).repeat(batch_size, *([1] * v.ndim)).to(device)
            for k, v in np_t.items()
        }

        hm_base = torch.linspace(-50.0, 50.0, steps=batch_size * fm * fm, dtype=torch.float32, device=device).reshape(batch_size, 1, fm, fm)
        pos_coords = (targets["heatmap"] == 1.0)
        hm_base[pos_coords] = 25.0
        if pos_coords.sum().item() >= 2:
            flat_pos = torch.nonzero(pos_coords, as_tuple=False)[0]
            hm_base[tuple(flat_pos.tolist())] = -25.0
        hm_base[:, 0, 0, 0] = 25.0

        hm_logits = hm_base.to(torch.float16).detach().requires_grad_(True)
        box_pred = torch.zeros((batch_size, 4, fm, fm), dtype=torch.float16, device=device, requires_grad=True)
        cls_logits = torch.full((batch_size, len(TILE_CLASSES), fm, fm), 12.0, dtype=torch.float16, device=device, requires_grad=True)

        amp_ctx = (
            torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"))
            if (hasattr(torch, "amp") and hasattr(torch.amp, "autocast"))
            else contextlib.nullcontext()
        )
        with amp_ctx:
            total, parts = criterion.compute_loss_components((hm_logits, box_pred, cls_logits), targets)

        self.assertEqual(total.dtype, torch.float32)
        self.assertTrue(torch.isfinite(total).item())
        for name, part in parts.items():
            self.assertTrue(torch.isfinite(part).item(), f"Non-finite loss component {name}: {part}")

        total.backward()
        for name, tensor in (("hm_logits", hm_logits), ("box_pred", box_pred), ("cls_logits", cls_logits)):
            self.assertIsNotNone(tensor.grad, f"Missing grad on {name}")
            self.assertTrue(torch.isfinite(tensor.grad).all().item(), f"Non-finite grad on {name}")

    @unittest.skipUnless(HAS_TORCH and HAS_ONNX, "PyTorch and onnx not installed")
    def test_onnx_export_and_cv2_dnn_parity_and_backends(self) -> None:
        import torch
        from vision_training.cnn.models import MahjongDetectorCNN, MahjongTileCNN

        torch.manual_seed(2026)
        rng = np.random.default_rng(2026)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            export_sig = inspect.signature(torch.onnx.export).parameters

            # 1) Tile classifier ONNX export + cv2.dnn parity + TileCnnBackend (dwsep v2 default + legacy standard fallback)
            tile_model = MahjongTileCNN(
                num_classes=len(CLASSIFIER_CLASSES),
                width_mult=0.375,
                block_type="dwsep",
            ).eval()
            tile_pt_path = tmp_path / "tile_cnn.pt"
            tile_onnx_path = tmp_path / "tile_cnn.onnx"
            torch.save(
                {
                    "model_state_dict": tile_model.state_dict(),
                    "classes": list(CLASSIFIER_CLASSES),
                    "width_mult": 0.375,
                    "block_type": "dwsep",
                    "dropout": 0.1,
                },
                tile_pt_path,
            )

            tile_dummy = torch.randn(1, 3, TILE_INPUT_SIZE, TILE_INPUT_SIZE, dtype=torch.float32)
            tile_kwargs = {
                "opset_version": 13,
                "input_names": ["input"],
                "output_names": ["logits"],
                "do_constant_folding": True,
            }
            if "dynamo" in export_sig:
                tile_kwargs["dynamo"] = False
            torch.onnx.export(tile_model, tile_dummy, str(tile_onnx_path), **tile_kwargs)
            self.assertLess(tile_onnx_path.stat().st_size, 1024 * 1024)

            tile_in = rng.uniform(-1.0, 1.0, size=(1, 3, TILE_INPUT_SIZE, TILE_INPUT_SIZE)).astype(np.float32)
            with torch.no_grad():
                pt_tile_out = tile_model(torch.from_numpy(tile_in)).numpy().astype(np.float32)

            tile_net = cv2.dnn.readNetFromONNX(np.frombuffer(tile_onnx_path.read_bytes(), dtype=np.uint8))
            tile_net.setInput(tile_in)
            cv_tile_out = np.asarray(tile_net.forward(), dtype=np.float32)
            tile_diff = float(np.max(np.abs(pt_tile_out - cv_tile_out)))
            self.assertLess(tile_diff, 1e-3, f"Tile ONNX parity diff too high: {tile_diff}")

            # Legacy standard checkpoint without block_type metadata
            legacy_tile_model = MahjongTileCNN(
                num_classes=len(CLASSIFIER_CLASSES),
                width_mult=1.0,
                block_type="standard",
            ).eval()
            legacy_tile_pt_path = tmp_path / "legacy_tile_cnn.pt"
            torch.save(
                {
                    "model_state_dict": legacy_tile_model.state_dict(),
                    "classes": list(CLASSIFIER_CLASSES),
                },
                legacy_tile_pt_path,
            )

            if _HAS_INFER_SCREENSHOT:
                # Verify TileCnnBackend on .onnx, new dwsep .pt, and legacy standard .pt
                crop = _make_synthetic_tile_bgr(56, 38)
                onnx_tile_backend = TileCnnBackend(tile_onnx_path)
                pt_tile_backend = TileCnnBackend(tile_pt_path)
                lbl_o, conf_o, bad_o = onnx_tile_backend.predict_crop(crop)
                lbl_p, conf_p, bad_p = pt_tile_backend.predict_crop(crop)
                self.assertEqual(lbl_o, lbl_p)
                self.assertAlmostEqual(conf_o, conf_p, places=3)
                self.assertAlmostEqual(bad_o, bad_p, places=3)
                code_c, conf_c = onnx_tile_backend.classify_tile(crop)
                self.assertIn(code_c, TILE_CLASSES)
                self.assertGreaterEqual(conf_c, 0.0)

                legacy_pt_backend = TileCnnBackend(legacy_tile_pt_path)
                lbl_leg, conf_leg, _ = legacy_pt_backend.predict_crop(crop)
                self.assertIn(lbl_leg, CLASSIFIER_CLASSES)
                self.assertGreaterEqual(conf_leg, 0.0)

            # 2) Board detector ONNX export + cv2.dnn parity + BoardDetectorBackend
            det_model = MahjongDetectorCNN(num_classes=len(TILE_CLASSES), base_channels=32).eval()
            det_pt_path = tmp_path / "board_detector.pt"
            det_onnx_path = tmp_path / "board_detector.onnx"
            torch.save(
                {"model_state_dict": det_model.state_dict(), "num_classes": len(TILE_CLASSES), "base_channels": 32},
                det_pt_path,
            )

            det_dummy = torch.randn(1, 3, DETECTOR_INPUT_SIZE, DETECTOR_INPUT_SIZE, dtype=torch.float32)
            det_kwargs = {
                "opset_version": 13,
                "input_names": ["input"],
                "output_names": ["hm_logits", "box_pred", "cls_logits"],
                "do_constant_folding": True,
            }
            if "dynamo" in export_sig:
                det_kwargs["dynamo"] = False
            torch.onnx.export(det_model, det_dummy, str(det_onnx_path), **det_kwargs)

            det_in = rng.uniform(-1.0, 1.0, size=(1, 3, DETECTOR_INPUT_SIZE, DETECTOR_INPUT_SIZE)).astype(np.float32)
            with torch.no_grad():
                pt_hm, pt_box, pt_cls = det_model(torch.from_numpy(det_in))
                pt_by_ch = {
                    1: pt_hm.numpy().astype(np.float32),
                    4: pt_box.numpy().astype(np.float32),
                    len(TILE_CLASSES): pt_cls.numpy().astype(np.float32),
                }

            det_net = cv2.dnn.readNetFromONNX(np.frombuffer(det_onnx_path.read_bytes(), dtype=np.uint8))
            out_names = list(det_net.getUnconnectedOutLayersNames())
            det_net.setInput(det_in)
            cv_outs = det_net.forward(out_names) if out_names else [det_net.forward()]
            if not isinstance(cv_outs, (list, tuple)):
                cv_outs = [cv_outs]
            cv_by_ch = {np.asarray(a).shape[1]: np.asarray(a, dtype=np.float32) for a in cv_outs if np.asarray(a).ndim == 4}
            self.assertEqual(set(cv_by_ch.keys()), {1, 4, 37})
            for ch in (1, 4, 37):
                diff = float(np.max(np.abs(pt_by_ch[ch] - cv_by_ch[ch])))
                self.assertTrue(
                    np.allclose(pt_by_ch[ch], cv_by_ch[ch], rtol=1e-3, atol=1e-3),
                    f"Detector ONNX ch={ch} parity failed: max_abs_diff={diff}",
                )

            if _HAS_INFER_SCREENSHOT:
                # Verify BoardDetectorBackend runs cleanly with ONNX + optional refiner
                board_bgr = np.full((360, 640, 3), (48, 84, 42), dtype=np.uint8)
                detector_backend = BoardDetectorBackend(
                    detector_model_path=det_onnx_path,
                    tile_refiner_path=tile_onnx_path,
                    score_thresh=0.5,
                )
                dets = detector_backend.detect(board_bgr)
                self.assertIsInstance(dets, list)

            # 3) Tile locator ONNX export + cv2.dnn parity ({1, 4} heads only)
            from vision_training import train_cnn
            from vision_training.cnn.models import MahjongLocatorCNN

            loc_model = MahjongLocatorCNN(
                base_channels=LOCATOR_BASE_CHANNELS,
                fpn_channels=LOCATOR_FPN_CHANNELS,
            ).eval()
            loc_onnx_path = tmp_path / "tile_locator.onnx"
            loc_diffs = train_cnn.export_locator_onnx(loc_model, loc_onnx_path, tol=1e-3)
            self.assertEqual(set(loc_diffs.keys()), {"hm_logits", "box_pred"})
            for name, diff in loc_diffs.items():
                self.assertLess(diff, 1e-3, f"Locator ONNX {name} parity failed: {diff}")

    def test_detector_loss_static_masked_parity_zero_boxes_and_bfloat16(self) -> None:
        import torch
        import torch.nn.functional as F
        from vision_training.cnn.models import MahjongDetectorLoss

        criterion = MahjongDetectorLoss(label_smoothing=0.05)
        fm = DETECTOR_INPUT_SIZE // DETECTOR_STRIDE
        boxes = np.array([[20.0, 30.0, 52.0, 78.0], [100.0, 120.0, 140.0, 180.0]], dtype=np.float32)
        cls_ids = np.array([3, 19], dtype=np.int64)
        np_t = encode_centernet_targets(boxes, cls_ids)
        targets = {k: torch.from_numpy(v).unsqueeze(0) for k, v in np_t.items()}

        torch.manual_seed(7)
        hm_logits = torch.randn((1, 1, fm, fm), dtype=torch.bfloat16, requires_grad=True)
        box_pred = torch.randn((1, 4, fm, fm), dtype=torch.bfloat16, requires_grad=True)
        cls_logits = torch.randn((1, len(TILE_CLASSES), fm, fm), dtype=torch.bfloat16, requires_grad=True)

        total, parts = criterion.compute_loss_components((hm_logits, box_pred, cls_logits), targets)
        self.assertEqual(total.dtype, torch.float32)
        self.assertTrue(torch.isfinite(total).item())

        valid_mask = targets["cls_target"].ne(-100)
        ref_cls_loss = F.cross_entropy(
            cls_logits.float().permute(0, 2, 3, 1)[valid_mask],
            targets["cls_target"][valid_mask],
            label_smoothing=0.05,
        )
        self.assertAlmostEqual(float(parts["cls_loss"].item()), float(ref_cls_loss.item()), places=5)
        total.backward()
        self.assertTrue(torch.isfinite(cls_logits.grad).all().item())

        # Zero positive boxes must yield finite 0.0 box/cls loss and finite gradients
        empty_t = encode_centernet_targets(np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64))
        empty_targets = {k: torch.from_numpy(v).unsqueeze(0) for k, v in empty_t.items()}
        hm2 = torch.zeros((1, 1, fm, fm), dtype=torch.float32, requires_grad=True)
        box2 = torch.ones((1, 4, fm, fm), dtype=torch.float32, requires_grad=True)
        cls2 = torch.ones((1, len(TILE_CLASSES), fm, fm), dtype=torch.float32, requires_grad=True)
        total_empty, parts_empty = criterion.compute_loss_components((hm2, box2, cls2), empty_targets)
        self.assertAlmostEqual(float(parts_empty["box_loss"].item()), 0.0, places=6)
        self.assertAlmostEqual(float(parts_empty["cls_loss"].item()), 0.0, places=6)
        total_empty.backward()
        self.assertTrue(torch.isfinite(total_empty).item())
        self.assertTrue(torch.isfinite(box2.grad).all().item())
        self.assertTrue(torch.isfinite(cls2.grad).all().item())

    def test_torch_datasets_pickle_roundtrip_for_spawn_dataloader(self) -> None:
        from vision_training.cnn.dataset import (
            build_table_board_torch_dataset,
            build_tile_torch_dataset,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            p1 = tmp / "1m.png"
            p2 = tmp / "bad.png"
            write_image_png(p1, _make_synthetic_tile_bgr(52, 36, (40, 120, 220), seed=1))
            write_image_png(p2, _make_synthetic_tile_bgr(44, 44, (80, 80, 80), seed=2))
            tile_samples = [
                TileSample(path=p1, label="1m", class_idx=1),
                TileSample(path=p2, label=BAD_CLASS, class_idx=37),
            ]

            tile_ds = build_tile_torch_dataset(tile_samples, augment=True, size=TILE_INPUT_SIZE, seed=99)
            tile_ds.set_epoch(7)
            tile_ds_restored = pickle.loads(pickle.dumps(tile_ds))
            self.assertEqual(tile_ds_restored._epoch, 7)
            self.assertEqual(len(tile_ds_restored), 2)
            x, y = tile_ds_restored[0]
            self.assertEqual(tuple(x.shape), (3, TILE_INPUT_SIZE, TILE_INPUT_SIZE))
            self.assertEqual(y, 1)
            tile_ds.close()
            tile_ds_restored.close()

            # TableBoardDataset in both detector (class_agnostic=False) and locator (class_agnostic=True) modes
            t_img1 = tmp / "t1_raw.png"
            t_img2 = tmp / "t2_raw.png"
            write_image_png(t_img1, _make_synthetic_tile_bgr(300, 400, (50, 90, 50), seed=3))
            write_image_png(t_img2, _make_synthetic_tile_bgr(300, 400, (30, 50, 40), seed=4))
            table_samples = [
                TableSample(
                    image_path=t_img1,
                    annotation_path=tmp / "t1_boxes.txt",
                    width=400,
                    height=300,
                    boxes=[
                        TableBox(40.0, 60.0, 80.0, 120.0, "1m", 1),
                        TableBox(150.0, 100.0, 190.0, 160.0, "unknown_face", -1),
                    ],
                ),
                TableSample(
                    image_path=t_img2,
                    annotation_path=tmp / "t2_boxes.txt",
                    width=400,
                    height=300,
                    boxes=[],
                ),
            ]

            det_ds = build_table_board_torch_dataset(
                table_samples, class_agnostic=False, augment=True, seed=11
            )
            det_ds.set_epoch(5)
            det_restored = pickle.loads(pickle.dumps(det_ds))
            self.assertEqual(det_restored._epoch, 5)
            self.assertEqual(len(det_restored), 2)
            dx0, dt0 = det_restored[0]
            self.assertEqual(tuple(dx0.shape), (3, DETECTOR_INPUT_SIZE, DETECTOR_INPUT_SIZE))
            self.assertEqual(set(dt0.keys()), {"heatmap", "box_reg", "cls_target", "pos_mask"})
            self.assertEqual(int(dt0["pos_mask"].sum().item()), 1)  # unknown_face skipped for detector
            _, dt1 = det_restored[1]
            self.assertEqual(int(dt1["pos_mask"].sum().item()), 0)  # empty negative frame
            det_ds.close()
            det_restored.close()

            loc_ds = build_table_board_torch_dataset(
                table_samples, class_agnostic=True, augment=False, seed=11
            )
            loc_ds.set_epoch(3)
            loc_restored = pickle.loads(pickle.dumps(loc_ds))
            self.assertEqual(loc_restored._epoch, 3)
            lx0, lt0 = loc_restored[0]
            self.assertEqual(tuple(lx0.shape), (3, LOCATOR_INPUT_SIZE, LOCATOR_INPUT_SIZE))
            self.assertEqual(set(lt0.keys()), {"heatmap", "box_reg", "pos_mask"})
            self.assertNotIn("cls_target", lt0)
            self.assertEqual(int(lt0["pos_mask"].sum().item()), 2)  # both boxes kept regardless of label
            loc_ds.close()
            loc_restored.close()

    def test_accelerator_device_forward_backward_and_batchnorm_stats(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from vision_training import train_cnn
        from vision_training.cnn.models import (
            MahjongDetectorCNN,
            MahjongDetectorLoss,
            MahjongLocatorCNN,
            MahjongLocatorLoss,
            MahjongTileCNN,
            _masked_smooth_l1_sum,
        )

        # Verify masked Smooth-L1 helper matches F.smooth_l1_loss value and gradients
        torch.manual_seed(123)
        pred = torch.randn(2, 4, 8, 8, dtype=torch.float32, requires_grad=True)
        targ = torch.randn(2, 4, 8, 8, dtype=torch.float32) * 2.5
        mask = (torch.rand(2, 1, 8, 8) > 0.5).float().expand_as(pred)
        pred_ref = pred.detach().clone().requires_grad_(True)
        ours = _masked_smooth_l1_sum(torch, pred, targ, mask)
        ref = F.smooth_l1_loss(pred_ref * mask, targ * mask, reduction="sum")
        self.assertAlmostEqual(float(ours.item()), float(ref.item()), places=5)
        ours.backward()
        ref.backward()
        self.assertLess(float((pred.grad - pred_ref.grad).abs().max().item()), 1e-5)

        device, backend = train_cnn._resolve_device_with_backend("auto")
        prec_info = train_cnn._resolve_training_precision(device, "auto", backend)
        use_amp = bool(prec_info["use_amp"])
        amp_dtype = prec_info["amp_dtype"]
        if train_cnn._is_tpu_device(device):
            from torch.utils.data import DataLoader, TensorDataset

            dl_kw = train_cnn._dataloader_kwargs_for_device(device, 1)
            self.assertEqual(dl_kw.get("multiprocessing_context"), "spawn")
            if getattr(device, "type", "") == "tpu":
                self.assertEqual(os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD"), "0")
            tiny_dl = DataLoader(TensorDataset(torch.arange(4, dtype=torch.float32)), batch_size=2, num_workers=1, **dl_kw)
            self.assertEqual(len(list(tiny_dl)), 2)

        # 1) Tile classifier on resolved accelerator updates BatchNorm running stats
        tile_model = MahjongTileCNN(num_classes=len(CLASSIFIER_CLASSES)).to(device)
        bn_layers = [m for m in tile_model.modules() if isinstance(m, nn.BatchNorm2d)]
        self.assertGreater(len(bn_layers), 0)
        tile_opt = torch.optim.AdamW(tile_model.parameters(), lr=1e-3)
        tile_model.train()
        for _ in range(2):
            tx = (torch.randn(4, 3, TILE_INPUT_SIZE, TILE_INPUT_SIZE, device=device) * 2.0 + 1.0)
            ty = torch.tensor([0, 1, 2, 37], dtype=torch.long, device=device)
            tile_opt.zero_grad(set_to_none=True)
            with train_cnn._autocast_ctx(device, use_amp, amp_dtype):
                tlogits = tile_model(tx)
            tloss = F.cross_entropy(tlogits.float(), ty)
            tloss.backward()
            torch.nn.utils.clip_grad_norm_(tile_model.parameters(), 5.0)
            train_cnn._step_optimizer(tile_opt, device)

        first_bn = bn_layers[0]
        rm_cpu = first_bn.running_mean.detach().float().cpu()
        rv_cpu = first_bn.running_var.detach().float().cpu()
        self.assertGreater(float(rm_cpu.abs().max().item()), 1e-4)
        self.assertGreater(float((rv_cpu - 1.0).abs().max().item()), 1e-4)

        tile_model.eval()
        with torch.no_grad():
            with train_cnn._autocast_ctx(device, use_amp, amp_dtype):
                eval_out = tile_model(torch.randn(2, 3, TILE_INPUT_SIZE, TILE_INPUT_SIZE, device=device)).float().cpu()
        self.assertTrue(torch.isfinite(eval_out).all().item())

        # 2) Detector & Locator forward + loss + backward on resolved accelerator
        fm = DETECTOR_INPUT_SIZE // DETECTOR_STRIDE
        boxes = np.array([[40.0, 50.0, 80.0, 110.0], [200.0, 220.0, 240.0, 280.0]], dtype=np.float32)
        cls_ids = np.array([1, 15], dtype=np.int64)
        np_t = encode_centernet_targets(boxes, cls_ids)
        targets_dev = {
            k: torch.from_numpy(v).unsqueeze(0).repeat(2, *([1] * v.ndim)).to(device)
            for k, v in np_t.items()
        }
        board_x = torch.randn(2, 3, DETECTOR_INPUT_SIZE, DETECTOR_INPUT_SIZE, device=device)

        det_model = MahjongDetectorCNN(num_classes=len(TILE_CLASSES), base_channels=32).to(device)
        det_crit = MahjongDetectorLoss().to(device)
        det_opt = torch.optim.AdamW(det_model.parameters(), lr=1e-3)
        det_opt.zero_grad(set_to_none=True)
        with train_cnn._autocast_ctx(device, use_amp, amp_dtype):
            det_preds = det_model(board_x)
        det_loss, _ = det_crit.compute_loss_components(det_preds, targets_dev)
        det_loss.backward()
        train_cnn._step_optimizer(det_opt, device)
        self.assertTrue(torch.isfinite(det_loss.detach().float().cpu()).item())

        loc_model = MahjongLocatorCNN(
            base_channels=LOCATOR_BASE_CHANNELS,
            fpn_channels=LOCATOR_FPN_CHANNELS,
        ).to(device)
        loc_crit = MahjongLocatorLoss().to(device)
        loc_opt = torch.optim.AdamW(loc_model.parameters(), lr=1e-3)
        loc_opt.zero_grad(set_to_none=True)
        with train_cnn._autocast_ctx(device, use_amp, amp_dtype):
            loc_preds = loc_model(board_x)
        self.assertEqual(tuple(loc_preds[0].shape), (2, 1, fm, fm))
        loc_loss, _ = loc_crit.compute_loss_components(loc_preds, targets_dev)
        loc_loss.backward()
        train_cnn._step_optimizer(loc_opt, device)
        self.assertTrue(torch.isfinite(loc_loss.detach().float().cpu()).item())


if __name__ == "__main__":
    unittest.main()
