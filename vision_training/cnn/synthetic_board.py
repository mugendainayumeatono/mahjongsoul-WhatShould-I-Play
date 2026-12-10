"""Synthetic Mahjong Soul board generator and CenterNet target encoder."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .constants import (
    BAD_CLASS,
    CLASS_TO_IDX,
    DETECTOR_INPUT_SIZE,
    DETECTOR_STRIDE,
    TILE_CLASSES,
)
from .dataset import (
    SharedEpochCounter,
    TileSample,
    normalize_rgb_chw,
    read_image_bgr,
)


def group_samples_by_class(
    samples: Sequence[TileSample],
) -> Tuple[Dict[int, List[TileSample]], List[TileSample]]:
    """Split samples into `tile_samples_by_class` (0..36) and `bad_samples` (37)."""
    tile_by_class: Dict[int, List[TileSample]] = defaultdict(list)
    bad_samples: List[TileSample] = []
    bad_idx = CLASS_TO_IDX[BAD_CLASS]
    num_tile_classes = len(TILE_CLASSES)

    for sample in samples:
        if 0 <= sample.class_idx < num_tile_classes:
            tile_by_class[sample.class_idx].append(sample)
        elif sample.class_idx == bad_idx or sample.label == BAD_CLASS:
            bad_samples.append(sample)
    return dict(tile_by_class), bad_samples


def _load_sample_bgr(
    sample: TileSample,
    image_cache: Optional[Dict[Path, np.ndarray]] = None,
) -> np.ndarray:
    if image_cache is not None and sample.path in image_cache:
        return image_cache[sample.path]
    img = read_image_bgr(sample.path)
    if image_cache is not None:
        image_cache[sample.path] = img
    return img


def _orient_tile_upright(img: np.ndarray, sample: TileSample) -> np.ndarray:
    if sample.is_rot90l:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def _rotate_by_deg(img: np.ndarray, deg: int) -> np.ndarray:
    deg_norm = deg % 360
    if deg_norm == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg_norm == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg_norm == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _apply_tile_appearance_jitter(
    img: np.ndarray,
    rng: np.random.Generator,
    dim_prob: float = 0.2,
    dora_prob: float = 0.15,
) -> np.ndarray:
    out = img.astype(np.float32)
    alpha = float(rng.uniform(0.86, 1.14))
    beta = float(rng.uniform(-12.0, 12.0))
    out = np.clip(out * alpha + beta, 0.0, 255.0)

    if rng.random() < dora_prob:
        tint = np.array([35.0, 145.0, 235.0], dtype=np.float32)
        strength = float(rng.uniform(0.10, 0.24))
        out = out * (1.0 - strength) + tint.reshape(1, 1, 3) * strength

    out_u8 = out.astype(np.uint8)
    if rng.random() < dim_prob:
        hsv = cv2.cvtColor(out_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * float(rng.uniform(0.65, 0.85)), 0.0, 255.0)
        out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out_u8


def _overlaps_any(
    box: Tuple[float, float, float, float],
    occupied: Sequence[Tuple[float, float, float, float]],
    max_iou: float = 0.05,
    min_gap: float = 0.0,
) -> bool:
    x1, y1, x2, y2 = box
    area_a = max(1.0, (x2 - x1) * (y2 - y1))
    for ox1, oy1, ox2, oy2 in occupied:
        ix1 = max(x1, ox1 - min_gap)
        iy1 = max(y1, oy1 - min_gap)
        ix2 = min(x2, ox2 + min_gap)
        iy2 = min(y2, oy2 + min_gap)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        inter = (ix2 - ix1) * (iy2 - iy1)
        if min_gap > 0.0 and inter > 0.0:
            return True
        area_b = max(1.0, (ox2 - ox1) * (oy2 - oy1))
        union = area_a + area_b - inter
        if union > 0.0 and (inter / union) > max_iou:
            return True
    return False


def _draw_background_and_table(
    img_size: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Render desktop/stage background, felt mat, score compass, and tile walls."""
    canvas = np.zeros((img_size, img_size, 3), dtype=np.uint8)

    # Desktop / stage background
    bg_themes = [
        (36, 30, 26),
        (52, 42, 34),
        (28, 36, 44),
        (65, 58, 52),
        (22, 24, 28),
    ]
    base_bg = np.array(bg_themes[int(rng.integers(0, len(bg_themes)))], dtype=np.float32)
    grad_y = np.linspace(-10.0, 12.0, img_size, dtype=np.float32).reshape(img_size, 1, 1)
    bg = np.clip(base_bg.reshape(1, 1, 3) + grad_y, 0.0, 255.0).astype(np.uint8)
    canvas[:] = bg

    # Either full-screen table or windowed Mahjong table on desktop
    if rng.random() < 0.6:
        tx1, ty1, tx2, ty2 = 0, 0, img_size, img_size
    else:
        margin_x = int(rng.integers(int(img_size * 0.02), int(img_size * 0.12)))
        margin_y = int(rng.integers(int(img_size * 0.03), int(img_size * 0.12)))
        tx1, ty1 = margin_x, margin_y
        tx2, ty2 = img_size - margin_x, img_size - margin_y
        # Window chrome bar
        bar_h = max(12, min(26, ty1))
        cv2.rectangle(canvas, (tx1, max(0, ty1 - bar_h)), (tx2, ty1), (45, 45, 50), -1)
        cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), (24, 30, 36), 2)

    # Felt mat palette (green / teal / navy / dark olive)
    felt_palettes = [
        (58, 92, 42),
        (68, 96, 48),
        (76, 84, 38),
        (82, 62, 34),
        (52, 74, 46),
        (42, 64, 58),
    ]
    felt_bgr = np.array(felt_palettes[int(rng.integers(0, len(felt_palettes)))], dtype=np.int16)
    tw = max(16, tx2 - tx1)
    th = max(16, ty2 - ty1)
    noise = rng.integers(-6, 7, size=(th, tw, 3), dtype=np.int16)
    felt_patch = np.clip(felt_bgr.reshape(1, 1, 3) + noise, 0, 255).astype(np.uint8)
    canvas[ty1:ty2, tx1:tx2] = felt_patch

    # Subtle table frame lines
    cv2.rectangle(
        canvas,
        (tx1 + int(tw * 0.06), ty1 + int(th * 0.06)),
        (tx2 - int(tw * 0.06), ty2 - int(th * 0.06)),
        (40, 62, 34),
        1,
    )

    # Center score compass HUD
    cx = (tx1 + tx2) // 2
    cy = (ty1 + ty2) // 2 - int(th * 0.02)
    comp_half = max(24, int(min(tw, th) * rng.uniform(0.085, 0.115)))
    cv2.rectangle(
        canvas,
        (cx - comp_half, cy - comp_half),
        (cx + comp_half, cy + comp_half),
        (30, 36, 42),
        -1,
    )
    cv2.rectangle(
        canvas,
        (cx - comp_half, cy - comp_half),
        (cx + comp_half, cy + comp_half),
        (95, 130, 145),
        2,
    )
    inner_h = max(10, comp_half // 2)
    cv2.rectangle(
        canvas,
        (cx - inner_h, cy - inner_h),
        (cx + inner_h, cy + inner_h),
        (44, 52, 62),
        -1,
    )
    cv2.putText(
        canvas,
        str(int(rng.integers(1, 9))),
        (cx - 5, cy + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 220, 240),
        1,
        cv2.LINE_AA,
    )
    # Score bars around compass
    for dx, dy in [(0, -comp_half + 9), (0, comp_half - 4), (-comp_half + 4, 0), (comp_half - 20, 0)]:
        cv2.putText(
            canvas,
            "250",
            (cx + dx - 10, cy + dy + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (215, 225, 210),
            1,
            cv2.LINE_AA,
        )

    # Face-down walls (hard distractors around perimeter)
    wall_back_colors = [(160, 110, 42), (145, 92, 34), (58, 125, 165)]
    wall_col = wall_back_colors[int(rng.integers(0, len(wall_back_colors)))]
    edge_col = (
        max(0, wall_col[0] - 35),
        max(0, wall_col[1] - 35),
        max(0, wall_col[2] - 35),
    )
    # Top wall
    wall_tile_w = max(8, int(tw * 0.022))
    wall_tile_h = max(10, int(th * 0.028))
    if rng.random() < 0.85:
        start_x = tx1 + int(tw * 0.25)
        for i in range(int(rng.integers(8, 16))):
            wx = start_x + i * (wall_tile_w + 1)
            wy = ty1 + int(th * 0.12)
            if wx + wall_tile_w < tx2 - int(tw * 0.2):
                cv2.rectangle(canvas, (wx, wy), (wx + wall_tile_w, wy + wall_tile_h), wall_col, -1)
                cv2.rectangle(canvas, (wx, wy), (wx + wall_tile_w, wy + wall_tile_h), edge_col, 1)

    # Left & right walls
    if rng.random() < 0.8:
        start_y = ty1 + int(th * 0.22)
        for i in range(int(rng.integers(6, 13))):
            wy = start_y + i * (wall_tile_w + 1)
            lx = tx1 + int(tw * 0.14)
            rx = tx2 - int(tw * 0.14) - wall_tile_h
            if wy + wall_tile_w < ty2 - int(th * 0.22):
                cv2.rectangle(canvas, (lx, wy), (lx + wall_tile_h, wy + wall_tile_w), wall_col, -1)
                cv2.rectangle(canvas, (lx, wy), (lx + wall_tile_h, wy + wall_tile_w), edge_col, 1)
                cv2.rectangle(canvas, (rx, wy), (rx + wall_tile_h, wy + wall_tile_w), wall_col, -1)
                cv2.rectangle(canvas, (rx, wy), (rx + wall_tile_h, wy + wall_tile_w), edge_col, 1)

    # Top-left Dora indicator panel box
    dora_panel_w = max(70, int(tw * 0.20))
    dora_panel_h = max(26, int(th * 0.08))
    cv2.rectangle(
        canvas,
        (tx1 + 6, ty1 + 6),
        (tx1 + 6 + dora_panel_w, ty1 + 6 + dora_panel_h),
        (26, 30, 38),
        -1,
    )
    cv2.rectangle(
        canvas,
        (tx1 + 6, ty1 + 6),
        (tx1 + 6 + dora_panel_w, ty1 + 6 + dora_panel_h),
        (85, 95, 110),
        1,
    )

    return canvas, (tx1, ty1, tx2, ty2)


def _place_tile_on_canvas(
    canvas: np.ndarray,
    crop_bgr: np.ndarray,
    x: int,
    y: int,
    target_w: int,
    target_h: int,
    rot_deg: int,
    img_size: int,
    occupied: List[Tuple[float, float, float, float]],
    boxes: List[List[float]],
    class_ids: List[int],
    class_id: Optional[int],
    max_iou: float = 0.05,
    min_gap: float = 0.0,
) -> bool:
    """Resize, rotate, check collision/bounds, paste tile onto canvas, and record GT if valid."""
    tile = _rotate_by_deg(crop_bgr, rot_deg)
    if rot_deg % 180 == 90:
        pw, ph = target_h, target_w
    else:
        pw, ph = target_w, target_h

    pw = max(8, int(pw))
    ph = max(8, int(ph))
    if x < 0 or y < 0 or x + pw > img_size or y + ph > img_size:
        return False

    cand_box = (float(x), float(y), float(x + pw), float(y + ph))
    if _overlaps_any(cand_box, occupied, max_iou=max_iou, min_gap=min_gap):
        return False

    interp = cv2.INTER_AREA if (tile.shape[1] > pw or tile.shape[0] > ph) else cv2.INTER_LINEAR
    resized = cv2.resize(tile, (pw, ph), interpolation=interp)
    canvas[y : y + ph, x : x + pw] = resized
    occupied.append(cand_box)
    if class_id is not None:
        boxes.append([cand_box[0], cand_box[1], cand_box[2], cand_box[3]])
        class_ids.append(int(class_id))
    return True


def _sample_tile(
    tile_samples_by_class: Dict[int, List[TileSample]],
    available_classes: Sequence[int],
    rng: np.random.Generator,
    image_cache: Optional[Dict[Path, np.ndarray]] = None,
    dim_prob: float = 0.15,
    dora_prob: float = 0.12,
) -> Tuple[np.ndarray, int]:
    cls_id = int(available_classes[int(rng.integers(0, len(available_classes)))])
    pool = tile_samples_by_class[cls_id]
    sample = pool[int(rng.integers(0, len(pool)))]
    raw = _load_sample_bgr(sample, image_cache=image_cache)
    upright = _orient_tile_upright(raw, sample)
    jittered = _apply_tile_appearance_jitter(
        upright, rng, dim_prob=dim_prob, dora_prob=dora_prob
    )
    return jittered, cls_id


def generate_synthetic_board(
    tile_samples_by_class: Dict[int, List[TileSample]],
    bad_samples: Sequence[TileSample],
    rng: np.random.Generator,
    img_size: int = DETECTOR_INPUT_SIZE,
    image_cache: Optional[Dict[Path, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic 640x640 Mahjong Soul screenshot with exact tile bboxes."""
    canvas, (tx1, ty1, tx2, ty2) = _draw_background_and_table(img_size, rng)
    tw = tx2 - tx1
    th = ty2 - ty1

    available_classes = sorted(
        k for k, v in tile_samples_by_class.items() if v and 0 <= k < len(TILE_CLASSES)
    )

    occupied: List[Tuple[float, float, float, float]] = []
    boxes: List[List[float]] = []
    class_ids: List[int] = []

    if available_classes:
        # 1. Bottom hand (7-14 tiles + optional raised drawn tile)
        n_hand = int(rng.integers(7, 14))
        has_drawn = bool(rng.random() < 0.75)
        hand_w = max(18, int(tw * rng.uniform(0.044, 0.062)))
        hand_h = int(round(hand_w * rng.uniform(1.42, 1.58)))
        gap = max(1, int(rng.integers(1, 3)))
        drawn_gap = max(6, int(hand_w * 0.4))
        total_hand_w = (n_hand + (1 if has_drawn else 0)) * (hand_w + gap) + (
            drawn_gap if has_drawn else 0
        )
        hand_x0 = max(tx1 + 4, tx1 + (tw - total_hand_w) // 2 - int(tw * 0.03))
        hand_y0 = min(ty2 - hand_h - 4, ty2 - hand_h - int(th * rng.uniform(0.02, 0.05)))

        for i in range(n_hand):
            tile_img, cls_id = _sample_tile(
                tile_samples_by_class, available_classes, rng, image_cache, dim_prob=0.05
            )
            px = hand_x0 + i * (hand_w + gap)
            py = hand_y0
            _place_tile_on_canvas(
                canvas, tile_img, px, py, hand_w, hand_h, 0, img_size,
                occupied, boxes, class_ids, cls_id, max_iou=0.02,
            )

        if has_drawn:
            tile_img, cls_id = _sample_tile(
                tile_samples_by_class, available_classes, rng, image_cache, dim_prob=0.05
            )
            px = hand_x0 + n_hand * (hand_w + gap) + drawn_gap
            py = max(0, hand_y0 - int(rng.integers(0, max(2, hand_h // 5))))
            _place_tile_on_canvas(
                canvas, tile_img, px, py, hand_w, hand_h, 0, img_size,
                occupied, boxes, class_ids, cls_id, max_iou=0.02,
            )

        # 2. Small dora strip (top-left)
        dora_w = max(12, int(tw * 0.026))
        dora_h = int(round(dora_w * 1.48))
        n_dora = int(rng.integers(1, 5))
        for i in range(n_dora):
            tile_img, cls_id = _sample_tile(
                tile_samples_by_class, available_classes, rng, image_cache, dim_prob=0.0, dora_prob=0.3
            )
            _place_tile_on_canvas(
                canvas, tile_img, tx1 + 12 + i * (dora_w + 2), ty1 + 12,
                dora_w, dora_h, 0, img_size, occupied, boxes, class_ids, cls_id, max_iou=0.02,
            )

        # 3. 4-seat discard rivers (0/90/180/270 deg, occasional riichi & tsumogiri dimming)
        rw = max(12, int(tw * rng.uniform(0.028, 0.038)))
        rh = int(round(rw * 1.45))
        cx = (tx1 + tx2) // 2
        cy = (ty1 + ty2) // 2 - int(th * 0.02)
        comp_half = max(24, int(min(tw, th) * 0.10))

        # Self river (0 deg)
        n_self = int(rng.integers(2, 13))
        riichi_idx = int(rng.integers(0, n_self)) if (n_self >= 4 and rng.random() < 0.3) else -1
        rx_cursor = cx - 3 * (rw + 1)
        ry_base = cy + comp_half + 8
        for idx in range(n_self):
            row, col = divmod(idx, 6)
            if col == 0:
                rx_cursor = cx - 3 * (rw + 1)
            is_riichi = idx == riichi_idx
            rot_deg = 90 if is_riichi else 0
            tile_img, cls_id = _sample_tile(
                tile_samples_by_class, available_classes, rng, image_cache, dim_prob=0.35
            )
            step_w = rh if is_riichi else rw
            py = ry_base + row * (rh + 2) + ((rh - rw) // 2 if is_riichi else 0)
            placed = _place_tile_on_canvas(
                canvas, tile_img, rx_cursor, py, rw, rh, rot_deg, img_size,
                occupied, boxes, class_ids, cls_id, max_iou=0.02,
            )
            if placed:
                rx_cursor += step_w + 1

        # Across river (180 deg)
        n_across = int(rng.integers(2, 12))
        riichi_idx = int(rng.integers(0, n_across)) if (n_across >= 4 and rng.random() < 0.3) else -1
        ax_cursor = cx + 3 * (rw + 1)
        ay_base = cy - comp_half - rh - 8
        for idx in range(n_across):
            row, col = divmod(idx, 6)
            if col == 0:
                ax_cursor = cx + 3 * (rw + 1)
            is_riichi = idx == riichi_idx
            rot_deg = 270 if is_riichi else 180
            step_w = rh if is_riichi else rw
            ax_cursor -= (step_w + 1)
            tile_img, cls_id = _sample_tile(
                tile_samples_by_class, available_classes, rng, image_cache, dim_prob=0.35
            )
            py = ay_base - row * (rh + 2)
            _place_tile_on_canvas(
                canvas, tile_img, ax_cursor, py, rw, rh, rot_deg, img_size,
                occupied, boxes, class_ids, cls_id, max_iou=0.02,
            )

        # Left river (90 deg)
        n_left = int(rng.integers(2, 11))
        ly_cursor = cy - 3 * (rw + 1)
        lx_base = cx - comp_half - rh - 8
        for idx in range(n_left):
            row, col = divmod(idx, 6)
            if col == 0:
                ly_cursor = cy - 3 * (rw + 1)
            is_riichi = (idx == 4 and rng.random() < 0.25)
            rot_deg = 0 if is_riichi else 90
            step_h = rh if is_riichi else rw
            tile_img, cls_id = _sample_tile(
                tile_samples_by_class, available_classes, rng, image_cache, dim_prob=0.35
            )
            px = lx_base - row * (rh + 2)
            placed = _place_tile_on_canvas(
                canvas, tile_img, px, ly_cursor, rw, rh, rot_deg, img_size,
                occupied, boxes, class_ids, cls_id, max_iou=0.02,
            )
            if placed:
                ly_cursor += step_h + 1

        # Right river (270 deg)
        n_right = int(rng.integers(2, 11))
        ry_cursor = cy + 3 * (rw + 1)
        rx_base = cx + comp_half + 8
        for idx in range(n_right):
            row, col = divmod(idx, 6)
            if col == 0:
                ry_cursor = cy + 3 * (rw + 1)
            is_riichi = (idx == 3 and rng.random() < 0.25)
            rot_deg = 180 if is_riichi else 270
            step_h = rh if is_riichi else rw
            ry_cursor -= (step_h + 1)
            tile_img, cls_id = _sample_tile(
                tile_samples_by_class, available_classes, rng, image_cache, dim_prob=0.35
            )
            px = rx_base + row * (rh + 2)
            _place_tile_on_canvas(
                canvas, tile_img, px, ry_cursor, rw, rh, rot_deg, img_size,
                occupied, boxes, class_ids, cls_id, max_iou=0.02,
            )

        # 4. Meld clusters (self bottom-right, across top-left/right)
        if rng.random() < 0.85:
            mw = max(14, int(tw * 0.034))
            mh = int(round(mw * 1.45))
            called_idx = int(rng.integers(0, 3))
            mx = tx2 - int(tw * 0.24)
            my = ty2 - mh - int(th * 0.04)
            for idx in range(3):
                rot_deg = 90 if idx == called_idx else 0
                step_w = mh if rot_deg == 90 else mw
                tile_img, cls_id = _sample_tile(
                    tile_samples_by_class, available_classes, rng, image_cache, dim_prob=0.1
                )
                py = my + ((mh - mw) if rot_deg == 90 else 0)
                if _place_tile_on_canvas(
                    canvas, tile_img, mx, py, mw, mh, rot_deg, img_size,
                    occupied, boxes, class_ids, cls_id, max_iou=0.02,
                ):
                    mx += step_w + 1

        if rng.random() < 0.70:
            mw = max(12, int(tw * 0.028))
            mh = int(round(mw * 1.45))
            mx = tx2 - int(tw * 0.26)
            my = ty1 + int(th * 0.06)
            called_idx = int(rng.integers(0, 3))
            for idx in range(3):
                rot_deg = 270 if idx == called_idx else 180
                step_w = mh if rot_deg == 270 else mw
                tile_img, cls_id = _sample_tile(
                    tile_samples_by_class, available_classes, rng, image_cache, dim_prob=0.1
                )
                if _place_tile_on_canvas(
                    canvas, tile_img, mx, my, mw, mh, rot_deg, img_size,
                    occupied, boxes, class_ids, cls_id, max_iou=0.02,
                ):
                    mx += step_w + 1

        # 5. Scattered multi-scale tiles (20-76px)
        n_scattered = int(rng.integers(6, 16))
        for _ in range(n_scattered):
            tile_img, cls_id = _sample_tile(
                tile_samples_by_class, available_classes, rng, image_cache, dim_prob=0.25
            )
            scale_w = int(rng.integers(20, 52))
            scale_h = min(76, max(20, int(round(scale_w * rng.uniform(1.32, 1.56)))))
            rot_deg = int(rng.choice([0, 90, 180, 270]))
            eff_w = scale_h if rot_deg % 180 == 90 else scale_w
            eff_h = scale_w if rot_deg % 180 == 90 else scale_h
            if img_size - eff_w <= 2 or img_size - eff_h <= 2:
                continue
            for _attempt in range(15):
                px = int(rng.integers(2, img_size - eff_w - 1))
                py = int(rng.integers(2, img_size - eff_h - 1))
                if _place_tile_on_canvas(
                    canvas, tile_img, px, py, scale_w, scale_h, rot_deg, img_size,
                    occupied, boxes, class_ids, cls_id, max_iou=0.0, min_gap=2.0,
                ):
                    break

    # 6. 6-18 `bad` hard-negative crops with NO ground-truth boxes
    if bad_samples:
        n_bad = int(rng.integers(6, 19))
        for _ in range(n_bad):
            bad_sample = bad_samples[int(rng.integers(0, len(bad_samples)))]
            bad_img = _load_sample_bgr(bad_sample, image_cache=image_cache)
            bad_img = _apply_tile_appearance_jitter(bad_img, rng, dim_prob=0.2, dora_prob=0.1)
            bw = int(rng.integers(18, 56))
            bh = int(rng.integers(18, 64))
            rot_deg = int(rng.choice([0, 90, 180, 270]))
            eff_w = bh if rot_deg % 180 == 90 else bw
            eff_h = bw if rot_deg % 180 == 90 else bh
            if img_size - eff_w <= 2 or img_size - eff_h <= 2:
                continue
            for _attempt in range(12):
                px = int(rng.integers(2, img_size - eff_w - 1))
                py = int(rng.integers(2, img_size - eff_h - 1))
                if _place_tile_on_canvas(
                    canvas, bad_img, px, py, bw, bh, rot_deg, img_size,
                    occupied, boxes, class_ids, class_id=None, max_iou=0.0, min_gap=2.0,
                ):
                    break

    # Subtle global lighting/compression variation
    if rng.random() < 0.5:
        alpha = float(rng.uniform(0.92, 1.08))
        beta = float(rng.uniform(-8.0, 8.0))
        canvas = np.clip(canvas.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.25:
        canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.5)

    if boxes:
        boxes_arr = np.asarray(boxes, dtype=np.float32)
        cls_arr = np.asarray(class_ids, dtype=np.int64)
    else:
        boxes_arr = np.zeros((0, 4), dtype=np.float32)
        cls_arr = np.zeros((0,), dtype=np.int64)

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
    class_ids: np.ndarray,
    img_size: int = DETECTOR_INPUT_SIZE,
    stride: int = DETECTOR_STRIDE,
    num_classes: int = len(TILE_CLASSES),
) -> Dict[str, np.ndarray]:
    """Encode xyxy boxes and 0..36 class IDs into CenterNet dense feature-map targets."""
    fm_size = img_size // stride
    heatmap = np.zeros((1, fm_size, fm_size), dtype=np.float32)
    box_reg = np.zeros((4, fm_size, fm_size), dtype=np.float32)
    cls_target = np.full((fm_size, fm_size), -100, dtype=np.int64)
    pos_mask = np.zeros((1, fm_size, fm_size), dtype=np.float32)

    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return {
            "heatmap": heatmap,
            "box_reg": box_reg,
            "cls_target": cls_target,
            "pos_mask": pos_mask,
        }

    boxes = np.asarray(boxes_xyxy, dtype=np.float32)
    classes = np.asarray(class_ids, dtype=np.int64)

    for box, cls_id in zip(boxes, classes):
        if not (0 <= int(cls_id) < num_classes):
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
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

        cls_target[iy, ix] = int(cls_id)
        pos_mask[0, iy, ix] = 1.0

    return {
        "heatmap": heatmap,
        "box_reg": box_reg,
        "cls_target": cls_target,
        "pos_mask": pos_mask,
    }


class SyntheticBoardDataset:
    """Lazy-PyTorch map-style dataset generating 640x640 synthetic boards on the fly."""

    def __init__(
        self,
        samples: Sequence[TileSample],
        num_samples: int,
        img_size: int = DETECTOR_INPUT_SIZE,
        stride: int = DETECTOR_STRIDE,
        seed: int = 42,
        preload_images: bool = False,
        _epoch_shm_name: Optional[str] = None,
        _initial_epoch: int = 0,
    ) -> None:
        import torch  # noqa: F401 - fail-fast check without storing unpicklable module ref

        self._raw_samples: List[TileSample] = list(samples)
        self.tile_samples_by_class, self.bad_samples = group_samples_by_class(self._raw_samples)
        self.num_samples = int(num_samples)
        self.img_size = int(img_size)
        self.stride = int(stride)
        self.seed = int(seed)
        self.preload_images = bool(preload_images)
        self._epoch_counter = SharedEpochCounter(
            initial=_initial_epoch,
            shm_name=_epoch_shm_name,
        )

        # Process-local crop cache (populated lazily on first access in persistent workers
        # to avoid redundant main-process disk I/O and spawn startup stalls).
        self._image_cache: Dict[Path, np.ndarray] = {}
        if self.preload_images:
            for pool in self.tile_samples_by_class.values():
                for sample in pool:
                    if sample.path not in self._image_cache:
                        self._image_cache[sample.path] = read_image_bgr(sample.path)
            for sample in self.bad_samples:
                if sample.path not in self._image_cache:
                    self._image_cache[sample.path] = read_image_bgr(sample.path)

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
        return self.num_samples

    def __getitem__(self, idx: int):
        import torch

        rng = np.random.default_rng(self.seed + self._epoch * 100003 + idx)
        img_bgr, boxes_xyxy, class_ids = generate_synthetic_board(
            self.tile_samples_by_class,
            self.bad_samples,
            rng=rng,
            img_size=self.img_size,
            image_cache=self._image_cache,
        )
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_chw = normalize_rgb_chw(rgb)
        targets_np = encode_centernet_targets(
            boxes_xyxy,
            class_ids,
            img_size=self.img_size,
            stride=self.stride,
            num_classes=len(TILE_CLASSES),
        )
        targets_torch = {
            key: torch.from_numpy(val) for key, val in targets_np.items()
        }
        return torch.from_numpy(img_chw), targets_torch


def _rebuild_synthetic_board_torch_dataset(
    samples: Sequence[TileSample],
    num_samples: int,
    img_size: int,
    stride: int,
    seed: int,
    epoch: int,
    preload_images: bool = False,
    epoch_shm_name: Optional[str] = None,
):
    return build_synthetic_board_torch_dataset(
        samples=samples,
        num_samples=num_samples,
        img_size=img_size,
        stride=stride,
        seed=seed,
        preload_images=preload_images,
        _epoch_shm_name=epoch_shm_name,
        _initial_epoch=epoch,
    )


def build_synthetic_board_torch_dataset(
    samples: Sequence[TileSample],
    num_samples: int,
    img_size: int = DETECTOR_INPUT_SIZE,
    stride: int = DETECTOR_STRIDE,
    seed: int = 42,
    preload_images: bool = False,
    _epoch_shm_name: Optional[str] = None,
    _initial_epoch: int = 0,
):
    """Create a `torch.utils.data.Dataset` wrapping `SyntheticBoardDataset`."""
    from torch.utils.data import Dataset

    class _TorchSyntheticBoardDataset(SyntheticBoardDataset, Dataset):
        def __reduce__(self):
            return (
                _rebuild_synthetic_board_torch_dataset,
                (
                    self._raw_samples,
                    self.num_samples,
                    self.img_size,
                    self.stride,
                    self.seed,
                    self._epoch,
                    self.preload_images,
                    self._epoch_counter.shm_name,
                ),
            )

    return _TorchSyntheticBoardDataset(
        samples=samples,
        num_samples=num_samples,
        img_size=img_size,
        stride=stride,
        seed=seed,
        preload_images=preload_images,
        _epoch_shm_name=_epoch_shm_name,
        _initial_epoch=_initial_epoch,
    )
