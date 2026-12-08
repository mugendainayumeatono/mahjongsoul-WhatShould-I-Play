"""Thin CLI wrapper & compatibility re-export module for Mahjong Soul CNN inference.

All core CNN inference backends (`TileCnnBackend`, `BoardDetectorBackend`,
`TileLocatorBackend`), decoders (`decode_detector_outputs`, `decode_locator_outputs`),
structured 2-stage table recognition (`analyze_mahjong_image(..., locator=...)`),
and visualization helpers live in root `mahjongsoul_advisor.py`.

This module re-exports those symbols for backward compatibility with
`vision_training/train_cnn.py` and `vision_training/test/test_cnn_pipeline.py`, and
provides a convenient screenshot inference CLI supporting:
- `--mode detector`: 3-head CenterNet `BoardDetectorBackend` (+ optional 64x64 refiner)
- `--mode hybrid`: existing CV geometry + `TileCnnBackend`
- `--mode locator`: 2-stage `TileLocatorBackend` + `TileCnnBackend` -> full structured
  hand, 4 rivers, 4 melds, and Riichi discard advice via `mahjongsoul_advisor`
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Sequence

# Ensure repository root is importable when executed as `python vision_training/infer_screenshot.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mahjongsoul_advisor as advisor  # noqa: E402
from mahjongsoul_advisor import (  # noqa: E402
    BoardDetectorBackend,
    LocatorBox,
    TileCnnBackend,
    TileDetection,
    TileLocatorBackend,
    _cnn_sigmoid as _sigmoid,
    _cnn_softmax as _softmax,
    _cnn_suit_color as _suit_color,
    _compute_letterbox_params,
    _greedy_nms_xyxy,
    _load_onnx_net,
    _load_torch_checkpoint,
    _read_image_bgr_safe as read_image_bgr,
    _write_image_png_safe as write_image_png,
    annotate_detections_on_image,
    decode_detector_outputs,
    decode_locator_outputs,
)

DEFAULT_LOCATOR_MODEL = "vision_training/outputs/tile_locator.onnx"

__all__ = [
    "LocatorBox",
    "TileDetection",
    "TileCnnBackend",
    "BoardDetectorBackend",
    "TileLocatorBackend",
    "decode_detector_outputs",
    "decode_locator_outputs",
    "annotate_detections_on_image",
    "read_image_bgr",
    "write_image_png",
    "main",
]


def _resolve_model_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.exists() or path.is_absolute():
        return path
    repo_rel = _REPO_ROOT / path
    if repo_rel.exists():
        return repo_rel
    return path


def _serialize_structured_result(
    mode: str,
    img_path: Path,
    result: advisor.HandRecognitionResult,
) -> Dict[str, object]:
    adv_payload: Optional[Dict[str, object]] = None
    if result.discard_advice is not None:
        adv = result.discard_advice
        adv_payload = {
            "hand_mpsz": adv.hand_mpsz,
            "drawn_mpsz": adv.drawn_mpsz,
            "visible_mpsz": adv.visible_mpsz,
            "is_win": bool(adv.is_win),
            "current_shanten": adv.current_shanten,
            "best_discard": adv.best_discard_str,
            "best_info": adv.best_info_str,
            "note": adv.note,
            "options": [
                {
                    "discard": advisor.tile_to_str(opt.discard_idx, chinese=False),
                    "shanten": int(opt.shanten),
                    "ukeire_count": int(opt.ukeire_count),
                }
                for opt in adv.options[:5]
            ],
        }

    return {
        "mode": mode,
        "image": str(img_path),
        "mahjong_detected": bool(result.mahjong_detected),
        "stage_rect": list(result.stage_rect),
        "hand_mpsz": result.mpsz_split_drawn or result.mpsz_compact,
        "hand_tiles": [t.code for t in result.tiles],
        "drawn_tile": result.drawn_tile.code if result.drawn_tile is not None else None,
        "rivers": {
            seat: [t.code for t in r.tiles] for seat, r in result.rivers.items()
        },
        "rivers_mpsz": {
            seat: r.mpsz_ordered for seat, r in result.rivers.items()
        },
        "riichi_indices": {
            seat: [i for i, t in enumerate(r.tiles) if t.is_riichi]
            for seat, r in result.rivers.items()
        },
        "melds": {
            seat: list(m.mpsz_list) for seat, m in result.melds.items()
        },
        "melds_detail": {
            seat: [
                {
                    "type": g.meld_type,
                    "mpsz": g.mpsz,
                    "called_tile": g.called_tile,
                }
                for g in m.melds
            ]
            for seat, m in result.melds.items()
        },
        "table_visible_mpsz": advisor.format_table_visible_mpsz(result),
        "discard_advice": adv_payload,
        "recognition_time_ms": result.recognition_time_ms,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Mahjong Soul CNN screenshot inference via mahjongsoul_advisor (.onnx without torch, or .pt)."
    )
    parser.add_argument("--image", required=True, help="Input screenshot path (supports Chinese paths).")
    parser.add_argument(
        "--mode",
        choices=["detector", "hybrid", "locator"],
        default="detector",
        help=(
            "Inference mode: 'detector' (3-head BoardDetectorBackend), "
            "'hybrid' (CV geometry + TileCnnBackend), or "
            "'locator' (2-stage TileLocatorBackend + TileCnnBackend structured table recognition)."
        ),
    )
    parser.add_argument(
        "--detector-model",
        default=None,
        help="Detector model path (.onnx or .pt), required in detector mode.",
    )
    parser.add_argument(
        "--locator-model",
        default=DEFAULT_LOCATOR_MODEL,
        help=f"Tile locator model path (.onnx or .pt) for locator mode (default: {DEFAULT_LOCATOR_MODEL}).",
    )
    parser.add_argument(
        "--tile-model",
        default=None,
        help="64x64 tile CNN path (.onnx or .pt) used as refiner (detector), classifier (hybrid), or stage-2 classifier (locator).",
    )
    parser.add_argument("--out", default=None, help="Optional annotated PNG output path.")
    parser.add_argument("--json-out", default=None, help="Optional JSON detection output path.")
    parser.add_argument("--score-thresh", type=float, default=0.35, help="Heatmap peak score threshold.")
    parser.add_argument("--nms-iou", type=float, default=0.45, help="Class-agnostic NMS IoU threshold.")
    parser.add_argument(
        "--bad-reject-thresh",
        type=float,
        default=0.55,
        help="Probability threshold for rejecting `bad` crops in detector/locator modes (default: 0.55).",
    )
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
        det_path = _resolve_model_path(args.detector_model)
        if not det_path.exists():
            print(f"Error: detector model file not found: {det_path}", file=sys.stderr)
            return 1
        tile_path = _resolve_model_path(args.tile_model) if args.tile_model else None
        if tile_path is not None and not tile_path.exists():
            print(f"Error: tile model file not found: {tile_path}", file=sys.stderr)
            return 1

        backend = BoardDetectorBackend(
            detector_model_path=det_path,
            tile_refiner_path=tile_path,
            score_thresh=args.score_thresh,
            nms_iou=args.nms_iou,
            bad_reject_thresh=args.bad_reject_thresh,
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

    if args.mode == "locator":
        if not args.tile_model:
            parser.error("--tile-model is required when --mode locator")
        loc_path = _resolve_model_path(args.locator_model)
        if not loc_path.exists():
            print(f"Error: locator model file not found: {loc_path}", file=sys.stderr)
            return 1
        tile_path = _resolve_model_path(args.tile_model)
        if not tile_path.exists():
            print(f"Error: tile model file not found: {tile_path}", file=sys.stderr)
            return 1

        clf = TileCnnBackend(tile_path)
        locator = TileLocatorBackend(
            locator_model_path=loc_path,
            tile_classifier=clf,
            bad_reject_thresh=args.bad_reject_thresh,
            score_thresh=args.score_thresh,
            nms_iou=args.nms_iou,
        )
        result = advisor.analyze_mahjong_image(
            img_bgr,
            classifier=clf,
            locator=locator,
            locator_score_thresh=args.score_thresh,
            locator_nms_iou=args.nms_iou,
            locator_bad_thresh=args.bad_reject_thresh,
        )
        print(advisor.format_recognition_report(result, f"Local image ({img_path})"))
        if args.out:
            advisor.save_debug_visualization(img_bgr, result, Path(args.out))
        if args.json_out:
            json_path = Path(args.json_out)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            payload = _serialize_structured_result("locator", img_path, result)
            json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    # Hybrid mode: existing mahjongsoul_advisor CV geometry + TileCnnBackend
    tile_path = _resolve_model_path(args.tile_model) if args.tile_model else None
    if tile_path is not None and not tile_path.exists():
        print(f"Error: tile model file not found: {tile_path}", file=sys.stderr)
        return 1
    clf = TileCnnBackend(tile_path) if tile_path is not None else None
    result = advisor.analyze_mahjong_image(img_bgr, classifier=clf)
    print(advisor.format_recognition_report(result, f"Local image ({img_path})"))
    if args.out:
        advisor.save_debug_visualization(img_bgr, result, Path(args.out))
    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = _serialize_structured_result("hybrid", img_path, result)
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
