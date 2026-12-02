"""Mahjong Soul CNN screenshot & tile inference module.

Supports both:
- ONNX models via OpenCV DNN (`cv2.dnn.readNetFromONNX`) with NO PyTorch dependency.
- PyTorch checkpoints (`.pt`) via lazy `import torch` when PyTorch is installed.

All file reading/writing uses `Path.read_bytes()` / `np.fromfile` / `cv2.imencode`
so Chinese file paths on Windows work reliably.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Ensure repository root is importable when executed as `python vision_training/infer_screenshot.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision_training.cnn.constants import (
    BAD_CLASS,
    CLASSIFIER_CLASSES,
    DETECTOR_INPUT_SIZE,
    DETECTOR_STRIDE,
    TILE_CLASSES,
    TILE_INPUT_SIZE,
)
from vision_training.cnn.dataset import (
    letterbox_square_rgb,
    normalize_rgb_chw,
    read_image_bgr,
    write_image_png,
)

_PAD_COLOR: Tuple[int, int, int] = (28, 38, 48)


@dataclass
class TileDetection:
    """Single tile detection in original screenshot pixel coordinates."""

    bbox_xyxy: Tuple[float, float, float, float]
    code: str
    confidence: float
    detector_score: float


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    shifted = x - float(np.max(x))
    exp_x = np.exp(shifted)
    denom = float(np.sum(exp_x))
    if denom <= 0.0 or not math.isfinite(denom):
        return np.full_like(x, 1.0 / max(1, x.size), dtype=np.float32)
    return (exp_x / denom).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(x, dtype=np.float32), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


def _load_onnx_net(model_path: Path) -> cv2.dnn.Net:
    """Load an ONNX network from in-memory bytes (Chinese-path safe on Windows)."""
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    raw = model_path.read_bytes()
    buf = np.frombuffer(raw, dtype=np.uint8)
    return cv2.dnn.readNetFromONNX(buf)


def _load_torch_checkpoint(model_path: Path) -> Dict[str, object]:
    """Load a PyTorch checkpoint using a Python binary stream (Chinese-path safe)."""
    if not model_path.exists():
        raise FileNotFoundError(f"PyTorch checkpoint not found: {model_path}")
    import torch

    with model_path.open("rb") as f:
        obj = torch.load(f, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and (
        "model_state_dict" in obj or "state_dict" in obj
    ):
        return obj
    if isinstance(obj, dict):
        return {"model_state_dict": obj}
    raise ValueError(f"Unsupported checkpoint payload in {model_path}: {type(obj)}")


def _load_sibling_labels(model_path: Path) -> Optional[List[str]]:
    labels_file = model_path.parent / "labels.json"
    if not labels_file.exists():
        return None
    try:
        payload = json.loads(labels_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(payload, list) and all(isinstance(x, str) for x in payload):
        return list(payload)
    if isinstance(payload, dict):
        for key in ("classifier_classes", "classes", "labels"):
            val = payload.get(key)
            if isinstance(val, list) and all(isinstance(x, str) for x in val):
                return list(val)
    return None


def _compute_letterbox_params(
    orig_hw: Tuple[int, int], input_size: int
) -> Tuple[float, int, int]:
    orig_h, orig_w = max(1, int(orig_hw[0])), max(1, int(orig_hw[1]))
    scale = min(float(input_size) / float(orig_w), float(input_size) / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    pad_x = (int(input_size) - new_w) // 2
    pad_y = (int(input_size) - new_h) // 2
    return scale, pad_x, pad_y


def _greedy_nms_xyxy(
    boxes: np.ndarray, scores: np.ndarray, iou_thresh: float
) -> List[int]:
    """Class-agnostic greedy NMS over boxes [N, 4] in xyxy format."""
    if boxes.shape[0] == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores, kind="mergesort")

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 1e-6, inter / union, 0.0)
        order = rest[iou <= float(iou_thresh)]
    return keep


def decode_detector_outputs(
    hm_logits: np.ndarray,
    box_pred: np.ndarray,
    cls_logits: np.ndarray,
    orig_hw: Tuple[int, int],
    input_size: int = DETECTOR_INPUT_SIZE,
    stride: int = DETECTOR_STRIDE,
    score_thresh: float = 0.35,
    nms_iou: float = 0.45,
) -> List[TileDetection]:
    """Decode raw CenterNet detector heads into original-image TileDetection items."""
    hm = np.asarray(hm_logits, dtype=np.float32)
    box = np.asarray(box_pred, dtype=np.float32)
    cls = np.asarray(cls_logits, dtype=np.float32)

    if hm.ndim == 4:
        hm = hm[0]
    if hm.ndim == 3:
        hm = hm[0]
    if box.ndim == 4:
        box = box[0]
    if cls.ndim == 4:
        cls = cls[0]

    if hm.ndim != 2 or box.ndim != 3 or cls.ndim != 3:
        raise ValueError(
            f"Unexpected detector head shapes: hm={hm.shape}, box={box.shape}, cls={cls.shape}"
        )

    hm_prob = _sigmoid(hm)
    kernel = np.ones((3, 3), dtype=np.uint8)
    hm_max = cv2.dilate(hm_prob, kernel)
    peak_mask = (hm_prob >= hm_max) & (hm_prob >= float(score_thresh))
    ys, xs = np.where(peak_mask)
    if ys.size == 0:
        return []

    orig_h, orig_w = max(1, int(orig_hw[0])), max(1, int(orig_hw[1]))
    scale, pad_x, pad_y = _compute_letterbox_params((orig_h, orig_w), int(input_size))

    cand_boxes: List[Tuple[float, float, float, float]] = []
    cand_det_scores: List[float] = []
    cand_confidences: List[float] = []
    cand_codes: List[str] = []

    num_cls = cls.shape[0]
    for y_idx, x_idx in zip(ys.tolist(), xs.tolist()):
        dx = float(box[0, y_idx, x_idx])
        dy = float(box[1, y_idx, x_idx])
        lw = float(np.clip(box[2, y_idx, x_idx], -6.0, 6.0))
        lh = float(np.clip(box[3, y_idx, x_idx], -6.0, 6.0))

        cx_in = (float(x_idx) + dx) * float(stride)
        cy_in = (float(y_idx) + dy) * float(stride)
        bw_in = math.exp(lw) * float(stride)
        bh_in = math.exp(lh) * float(stride)

        x1 = max(0.0, min(float(orig_w), (cx_in - 0.5 * bw_in - pad_x) / scale))
        y1 = max(0.0, min(float(orig_h), (cy_in - 0.5 * bh_in - pad_y) / scale))
        x2 = max(0.0, min(float(orig_w), (cx_in + 0.5 * bw_in - pad_x) / scale))
        y2 = max(0.0, min(float(orig_h), (cy_in + 0.5 * bh_in - pad_y) / scale))
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            continue

        cls_probs = _softmax(cls[:, y_idx, x_idx])
        cls_id = int(np.argmax(cls_probs))
        cls_prob = float(cls_probs[cls_id])
        det_score = float(hm_prob[y_idx, x_idx])
        code = TILE_CLASSES[cls_id] if cls_id < len(TILE_CLASSES) else str(cls_id)
        if num_cls > len(TILE_CLASSES) and cls_id >= len(TILE_CLASSES):
            continue

        cand_boxes.append((x1, y1, x2, y2))
        cand_det_scores.append(det_score)
        cand_confidences.append(det_score * cls_prob)
        cand_codes.append(code)

    if not cand_boxes:
        return []

    boxes_arr = np.asarray(cand_boxes, dtype=np.float32)
    scores_arr = np.asarray(cand_det_scores, dtype=np.float32)
    keep_indices = _greedy_nms_xyxy(boxes_arr, scores_arr, iou_thresh=nms_iou)

    detections: List[TileDetection] = []
    for idx in keep_indices:
        x1, y1, x2, y2 = cand_boxes[idx]
        detections.append(
            TileDetection(
                bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                code=cand_codes[idx],
                confidence=float(cand_confidences[idx]),
                detector_score=float(cand_det_scores[idx]),
            )
        )
    return detections


class TileCnnBackend:
    """Single-tile CNN classifier supporting `.onnx` (no torch) and `.pt` checkpoints."""

    def __init__(
        self,
        model_path: Path,
        bad_threshold: float = 0.5,
        labels: Optional[Sequence[str]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.bad_threshold = float(bad_threshold)
        self._net: Optional[cv2.dnn.Net] = None
        self._torch_model = None
        self._torch = None

        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            inferred_labels = list(labels) if labels is not None else _load_sibling_labels(self.model_path)
            self.labels: List[str] = inferred_labels if inferred_labels is not None else list(CLASSIFIER_CLASSES)
            self._net = _load_onnx_net(self.model_path)
        elif suffix in {".pt", ".pth"}:
            ckpt = _load_torch_checkpoint(self.model_path)
            ckpt_labels = ckpt.get("classes") or ckpt.get("labels")
            if labels is not None:
                self.labels = list(labels)
            elif isinstance(ckpt_labels, (list, tuple)) and all(isinstance(x, str) for x in ckpt_labels):
                self.labels = list(ckpt_labels)
            else:
                sibling = _load_sibling_labels(self.model_path)
                self.labels = sibling if sibling is not None else list(CLASSIFIER_CLASSES)

            import torch
            from vision_training.cnn.models import create_tile_cnn

            width_mult = float(ckpt.get("width_mult", 1.0)) if isinstance(ckpt, dict) else 1.0
            dropout = float(ckpt.get("dropout", 0.3)) if isinstance(ckpt, dict) else 0.3
            state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict")
            model = create_tile_cnn(
                num_classes=len(self.labels),
                width_mult=width_mult,
                dropout=dropout,
            )
            model.load_state_dict(state_dict)
            model.eval()
            self._torch = torch
            self._torch_model = model
        else:
            raise ValueError(f"Unsupported tile model extension '{suffix}': {self.model_path}")

        self._bad_idx: Optional[int] = (
            self.labels.index(BAD_CLASS) if BAD_CLASS in self.labels else None
        )
        self._tile_indices: List[int] = [
            i for i, name in enumerate(self.labels) if name != BAD_CLASS
        ]

    def _forward_probs(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb_u8 = letterbox_square_rgb(crop_bgr, size=TILE_INPUT_SIZE, pad_color=_PAD_COLOR)
        chw = normalize_rgb_chw(rgb_u8)
        nchw = np.expand_dims(chw, axis=0).astype(np.float32, copy=False)

        if self._net is not None:
            self._net.setInput(nchw)
            logits = np.asarray(self._net.forward(), dtype=np.float32).reshape(-1)
        else:
            assert self._torch is not None and self._torch_model is not None
            with self._torch.no_grad():
                tensor_in = self._torch.from_numpy(nchw)
                logits = self._torch_model(tensor_in).cpu().numpy().reshape(-1)
        return _softmax(logits)

    def _predict_probs_summary(
        self, crop_bgr: np.ndarray
    ) -> Tuple[str, float, float, str, float, bool]:
        """Return (top_label, top_conf, bad_prob, best_tile, best_tile_prob, is_bad)."""
        if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 4 or crop_bgr.shape[1] < 4:
            fallback_tile = self.labels[self._tile_indices[0]] if self._tile_indices else "5z"
            return BAD_CLASS, 1.0, 1.0, fallback_tile, 0.05, True

        probs = self._forward_probs(crop_bgr)
        bad_prob = float(probs[self._bad_idx]) if self._bad_idx is not None else 0.0
        top_idx = int(np.argmax(probs))
        top_label = self.labels[top_idx]
        top_conf = float(probs[top_idx])

        if self._tile_indices:
            tile_probs = probs[self._tile_indices]
            best_pos = int(np.argmax(tile_probs))
            best_tile_idx = self._tile_indices[best_pos]
            best_tile = self.labels[best_tile_idx]
            best_tile_prob = float(probs[best_tile_idx])
        else:
            best_tile = "5z"
            best_tile_prob = 0.05

        is_bad = (top_label == BAD_CLASS) or (
            self._bad_idx is not None and bad_prob >= self.bad_threshold
        )
        if is_bad and top_label != BAD_CLASS:
            top_label = BAD_CLASS
            top_conf = bad_prob
        return top_label, top_conf, bad_prob, best_tile, best_tile_prob, is_bad

    def predict_crop(self, crop_bgr: np.ndarray) -> Tuple[str, float, float]:
        """Classify a crop into 38 classes (37 tiles + `bad`), returning (label, confidence, bad_prob)."""
        top_label, top_conf, bad_prob, _, _, _ = self._predict_probs_summary(crop_bgr)
        return top_label, top_conf, bad_prob

    def classify_tile(
        self, crop_bgr: np.ndarray, is_low_res: bool = False
    ) -> Tuple[str, float]:
        """Drop-in replacement for RiichiTileClassifier.classify_tile returning (tile_code, confidence)."""
        _ = is_low_res
        _, _, _, best_tile, best_tile_prob, is_bad = self._predict_probs_summary(crop_bgr)
        if is_bad:
            return best_tile, min(best_tile_prob, 0.25)
        return best_tile, best_tile_prob


class BoardDetectorBackend:
    """Full-screenshot Mahjong tile detector with optional 64x64 tile refiner."""

    def __init__(
        self,
        detector_model_path: Path,
        tile_refiner_path: Optional[Path] = None,
        score_thresh: float = 0.35,
        nms_iou: float = 0.45,
        bad_reject_thresh: float = 0.55,
    ) -> None:
        self.detector_model_path = Path(detector_model_path)
        self.score_thresh = float(score_thresh)
        self.nms_iou = float(nms_iou)
        self.bad_reject_thresh = float(bad_reject_thresh)

        self._net: Optional[cv2.dnn.Net] = None
        self._output_names: List[str] = []
        self._torch = None
        self._torch_model = None

        suffix = self.detector_model_path.suffix.lower()
        if suffix == ".onnx":
            self._net = _load_onnx_net(self.detector_model_path)
            self._output_names = list(self._net.getUnconnectedOutLayersNames())
        elif suffix in {".pt", ".pth"}:
            ckpt = _load_torch_checkpoint(self.detector_model_path)
            import torch
            from vision_training.cnn.models import create_detector_cnn

            num_classes = int(ckpt.get("num_classes", len(TILE_CLASSES))) if isinstance(ckpt, dict) else len(TILE_CLASSES)
            base_channels = int(ckpt.get("base_channels", 32)) if isinstance(ckpt, dict) else 32
            state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict")
            model = create_detector_cnn(num_classes=num_classes, base_channels=base_channels)
            model.load_state_dict(state_dict)
            model.eval()
            self._torch = torch
            self._torch_model = model
        else:
            raise ValueError(
                f"Unsupported detector model extension '{suffix}': {self.detector_model_path}"
            )

        self.tile_refiner: Optional[TileCnnBackend] = (
            TileCnnBackend(Path(tile_refiner_path), bad_threshold=self.bad_reject_thresh)
            if tile_refiner_path is not None
            else None
        )

    def _forward_heads(
        self, img_bgr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rgb_u8 = letterbox_square_rgb(
            img_bgr, size=DETECTOR_INPUT_SIZE, pad_color=_PAD_COLOR
        )
        chw = normalize_rgb_chw(rgb_u8)
        nchw = np.expand_dims(chw, axis=0).astype(np.float32, copy=False)

        if self._net is not None:
            self._net.setInput(nchw)
            raw_outs = self._net.forward(self._output_names) if self._output_names else [self._net.forward()]
            if not isinstance(raw_outs, (list, tuple)):
                raw_outs = [raw_outs]
            hm_logits = box_pred = cls_logits = None
            for out in raw_outs:
                arr = np.asarray(out, dtype=np.float32)
                if arr.ndim == 4 and arr.shape[1] == 1:
                    hm_logits = arr
                elif arr.ndim == 4 and arr.shape[1] == 4:
                    box_pred = arr
                elif arr.ndim == 4 and arr.shape[1] == len(TILE_CLASSES):
                    cls_logits = arr
            if hm_logits is None or box_pred is None or cls_logits is None:
                if len(raw_outs) == 3:
                    hm_logits, box_pred, cls_logits = (
                        np.asarray(raw_outs[0], dtype=np.float32),
                        np.asarray(raw_outs[1], dtype=np.float32),
                        np.asarray(raw_outs[2], dtype=np.float32),
                    )
                else:
                    raise RuntimeError(
                        f"Could not match ONNX detector outputs: shapes={[np.asarray(x).shape for x in raw_outs]}"
                    )
            return hm_logits, box_pred, cls_logits

        assert self._torch is not None and self._torch_model is not None
        with self._torch.no_grad():
            hm_t, box_t, cls_t = self._torch_model(self._torch.from_numpy(nchw))
        return (
            hm_t.cpu().numpy().astype(np.float32),
            box_t.cpu().numpy().astype(np.float32),
            cls_t.cpu().numpy().astype(np.float32),
        )

    def detect(self, img_bgr: np.ndarray) -> List[TileDetection]:
        """Detect and classify all visible Mahjong tiles in an arbitrary BGR screenshot."""
        if img_bgr is None or img_bgr.size == 0:
            return []
        orig_h, orig_w = img_bgr.shape[:2]
        hm_logits, box_pred, cls_logits = self._forward_heads(img_bgr)
        detections = decode_detector_outputs(
            hm_logits=hm_logits,
            box_pred=box_pred,
            cls_logits=cls_logits,
            orig_hw=(orig_h, orig_w),
            input_size=DETECTOR_INPUT_SIZE,
            stride=DETECTOR_STRIDE,
            score_thresh=self.score_thresh,
            nms_iou=self.nms_iou,
        )

        if self.tile_refiner is None or not detections:
            return detections

        refined: List[TileDetection] = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            ix1 = max(0, min(orig_w - 1, int(math.floor(x1))))
            iy1 = max(0, min(orig_h - 1, int(math.floor(y1))))
            ix2 = max(ix1 + 1, min(orig_w, int(math.ceil(x2))))
            iy2 = max(iy1 + 1, min(orig_h, int(math.ceil(y2))))
            crop = img_bgr[iy1:iy2, ix1:ix2]
            if crop.shape[0] < 4 or crop.shape[1] < 4:
                continue
            _, _, bad_prob, best_tile, tile_prob, _ = self.tile_refiner._predict_probs_summary(crop)
            if bad_prob >= self.bad_reject_thresh:
                continue
            combined_conf = float(math.sqrt(max(0.0, det.detector_score) * max(0.0, tile_prob)))
            refined.append(
                TileDetection(
                    bbox_xyxy=det.bbox_xyxy,
                    code=best_tile,
                    confidence=combined_conf,
                    detector_score=det.detector_score,
                )
            )
        refined.sort(key=lambda d: d.confidence, reverse=True)
        return refined


def _suit_color(code: str) -> Tuple[int, int, int]:
    if code.endswith("m"):
        return (40, 140, 255)
    if code.endswith("p"):
        return (255, 200, 40)
    if code.endswith("s"):
        return (70, 225, 90)
    return (240, 110, 255)


def annotate_detections_on_image(
    img_bgr: np.ndarray, detections: Sequence[TileDetection]
) -> np.ndarray:
    """Draw colored bounding boxes, MPSZ labels, confidence, and summary banner."""
    vis = img_bgr.copy()
    h, w = vis.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        ix1 = max(0, min(w - 1, int(round(x1))))
        iy1 = max(0, min(h - 1, int(round(y1))))
        ix2 = max(0, min(w - 1, int(round(x2))))
        iy2 = max(0, min(h - 1, int(round(y2))))
        color = _suit_color(det.code)
        cv2.rectangle(vis, (ix1, iy1), (ix2, iy2), color, 2)

        label = f"{det.code} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty_top = max(0, iy1 - th - 6)
        cv2.rectangle(
            vis,
            (ix1, ty_top),
            (min(w - 1, ix1 + tw + 6), ty_top + th + 6),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            vis,
            label,
            (ix1 + 3, ty_top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    banner = f"Detected {len(detections)} tiles"
    (bw, bh), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
    cv2.rectangle(vis, (10, 10), (min(w - 10, 32 + bw), 22 + bh + 10), (20, 20, 20), -1)
    cv2.putText(
        vis,
        banner,
        (20, 16 + bh),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (80, 255, 120),
        2,
        cv2.LINE_AA,
    )
    return vis


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Mahjong Soul CNN screenshot inference (.onnx without torch, or .pt)."
    )
    parser.add_argument("--image", required=True, help="Input screenshot path (supports Chinese paths).")
    parser.add_argument(
        "--mode",
        choices=["detector", "hybrid"],
        default="detector",
        help="Inference mode: end-to-end 'detector' or 'hybrid' (advisor geometry + TileCnnBackend).",
    )
    parser.add_argument(
        "--detector-model",
        default=None,
        help="Detector model path (.onnx or .pt), required in detector mode.",
    )
    parser.add_argument(
        "--tile-model",
        default=None,
        help="Optional 64x64 tile CNN path (.onnx or .pt) used as refiner (detector) or classifier (hybrid).",
    )
    parser.add_argument("--out", default=None, help="Optional annotated PNG output path.")
    parser.add_argument("--json-out", default=None, help="Optional JSON detection output path.")
    parser.add_argument("--score-thresh", type=float, default=0.35, help="Heatmap peak score threshold.")
    parser.add_argument("--nms-iou", type=float, default=0.45, help="Class-agnostic NMS IoU threshold.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: image file not found: {img_path}", file=sys.stderr)
        return 1
    img_bgr = read_image_bgr(img_path)

    if args.mode == "detector":
        if not args.detector_model:
            parser.error("--detector-model is required when --mode detector")
        backend = BoardDetectorBackend(
            detector_model_path=Path(args.detector_model),
            tile_refiner_path=Path(args.tile_model) if args.tile_model else None,
            score_thresh=args.score_thresh,
            nms_iou=args.nms_iou,
        )
        detections = backend.detect(img_bgr)
        print(f"Detected {len(detections)} tiles from {img_path}")
        for det in detections[:20]:
            x1, y1, x2, y2 = det.bbox_xyxy
            print(
                f"  {det.code:>3s}  conf={det.confidence:.3f}  hm={det.detector_score:.3f}  "
                f"box=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
            )
        if args.out:
            vis = annotate_detections_on_image(img_bgr, detections)
            write_image_png(Path(args.out), vis)
        if args.json_out:
            json_path = Path(args.json_out)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "mode": "detector",
                "image": str(img_path),
                "count": len(detections),
                "detections": [asdict(d) for d in detections],
            }
            json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    # Hybrid mode: existing mahjongsoul_advisor geometry + TileCnnBackend
    import mahjongsoul_advisor as advisor

    clf = TileCnnBackend(Path(args.tile_model)) if args.tile_model else None
    result = advisor.analyze_mahjong_image(img_bgr, classifier=clf)
    print(advisor.format_recognition_report(result, f"Local image ({img_path})"))
    if args.out:
        advisor.save_debug_visualization(img_bgr, result, Path(args.out))
    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": "hybrid",
            "image": str(img_path),
            "mahjong_detected": bool(result.mahjong_detected),
            "hand_mpsz": result.mpsz_split_drawn or result.mpsz_compact,
            "rivers": {
                seat: [t.code for t in r.tiles] for seat, r in result.rivers.items()
            },
            "melds": {
                seat: list(m.mpsz_list) for seat, m in result.melds.items()
            },
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
