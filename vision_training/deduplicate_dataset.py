#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视觉识别训练数据集去重工具

针对 `vision_training/data_set/`（或任意指定目录）按文件夹独立执行高相似冗余图片检测与清理：
- 相似度评分范围为 0.0 ~ 1000.0（1000.0 为完全一致，0.0 为完全不相似）。
- 融合 60% 分块结构相似度 (12-patch SSIM) 与 40% 归一化 RGB 像素 RMSE 保真度，
  在剔除静态连续冗余截图的同时保留不同光照、宝牌流光、立直暗化与不同采集区域的样本差异。
- 默认非递归处理目标目录；传入 -r / --recursive 时递归遍历所有子目录，并在各自子目录内部独立去重。
- 严格采用交互确认（支持 --dry-run 预览），仅当用户明确输入 y / yes 后才执行实际文件删除。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np


DEFAULT_DATASET_DIR: Path = Path(__file__).resolve().parent / "data_set"
DEFAULT_SIMILARITY_THRESHOLD: float = 960.0
SIMILARITY_MIN: float = 0.0
SIMILARITY_MAX: float = 1000.0
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

FEATURE_WIDTH: int = 24
FEATURE_HEIGHT: int = 36
PATCH_WIDTH: int = 8
PATCH_HEIGHT: int = 9

_PATCH_ROWS: int = FEATURE_HEIGHT // PATCH_HEIGHT
_PATCH_COLS: int = FEATURE_WIDTH // PATCH_WIDTH
_NUM_PATCHES: int = _PATCH_ROWS * _PATCH_COLS
_PATCH_PIXELS: int = PATCH_HEIGHT * PATCH_WIDTH
_PIX_DIM: int = FEATURE_HEIGHT * FEATURE_WIDTH * 3

_SSIM_C1: float = 0.01 ** 2
_SSIM_C2: float = 0.03 ** 2
_MIN_SSIM: float = _SSIM_C1 / (1.0 + _SSIM_C1)


class _ThresholdError(argparse.ArgumentTypeError, ValueError):
    """阈值解析异常：同时兼容 argparse.ArgumentTypeError 与 ValueError。"""


@dataclass
class ImageFeature:
    """单张牌面切片的紧凑特征表示。"""
    path: Path
    width: int
    height: int
    area: int
    digest: bytes
    pix: np.ndarray
    mu: np.ndarray
    var: np.ndarray
    ctr: np.ndarray


@dataclass
class DuplicateCandidate:
    """被判定为高相似冗余的待删除图片候选。"""
    path: Path
    kept_match: Path
    similarity: float


@dataclass
class FolderDedupPlan:
    """单个目录内的去重分析计划。"""
    folder: Path
    total_images: int
    kept_files: List[Path]
    duplicate_candidates: List[DuplicateCandidate]
    unreadable_files: List[Path]


@dataclass
class DedupSummary:
    """一次去重扫描任务的全局汇总结果。"""
    root_dir: Path
    recursive: bool
    threshold: float
    folder_plans: List[FolderDedupPlan]
    skipped_subdirs_count: int
    elapsed_seconds: float

    @property
    def total_folders(self) -> int:
        return len(self.folder_plans)

    @property
    def total_images(self) -> int:
        return sum(p.total_images for p in self.folder_plans)

    @property
    def total_kept(self) -> int:
        return sum(len(p.kept_files) for p in self.folder_plans)

    @property
    def total_to_delete(self) -> int:
        return sum(len(p.duplicate_candidates) for p in self.folder_plans)

    @property
    def total_unreadable(self) -> int:
        return sum(len(p.unreadable_files) for p in self.folder_plans)

    @property
    def all_files_to_delete(self) -> List[Path]:
        return [cand.path for plan in self.folder_plans for cand in plan.duplicate_candidates]


def extract_image_feature(
    img_bgr: np.ndarray,
    *,
    path: Optional[Path] = None,
    digest: bytes = b"",
) -> ImageFeature:
    """从 BGR 图像数组中提取用于快速相似度评估的特征向量与分块统计量。"""
    if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0 or img_bgr.ndim < 2:
        raise ValueError("输入图像无效或为空")

    if img_bgr.ndim == 2:
        bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)
    elif img_bgr.shape[2] == 3:
        bgr = img_bgr
    else:
        raise ValueError(f"不支持的图像通道数: {img_bgr.shape}")

    ih, iw = bgr.shape[:2]
    if iw <= 0 or ih <= 0:
        raise ValueError(f"无效图像尺寸: {iw}x{ih}")

    interp = cv2.INTER_AREA if (iw >= FEATURE_WIDTH and ih >= FEATURE_HEIGHT) else cv2.INTER_LINEAR
    rs_u8 = cv2.resize(bgr, (FEATURE_WIDTH, FEATURE_HEIGHT), interpolation=interp)
    rs = rs_u8.astype(np.float32) / np.float32(255.0)
    pix = np.ascontiguousarray(rs.reshape(-1), dtype=np.float32)

    gray = cv2.cvtColor(rs, cv2.COLOR_BGR2GRAY)
    patches = (
        gray.reshape(_PATCH_ROWS, PATCH_HEIGHT, _PATCH_COLS, PATCH_WIDTH)
        .transpose(0, 2, 1, 3)
        .reshape(_NUM_PATCHES, _PATCH_PIXELS)
    )
    mu = patches.mean(axis=1, dtype=np.float64)
    ctr = np.ascontiguousarray(patches.astype(np.float64) - mu[:, None], dtype=np.float32)
    var = (ctr * ctr).mean(axis=1, dtype=np.float64)

    return ImageFeature(
        path=path if path is not None else Path("<memory>"),
        width=int(iw),
        height=int(ih),
        area=int(iw) * int(ih),
        digest=digest,
        pix=pix,
        mu=mu,
        var=var,
        ctr=ctr,
    )


def load_image_feature(image_path: Path) -> Optional[ImageFeature]:
    """以兼容中文路径的方式读取磁盘图片并提取特征；损坏或无法解码时返回 None。"""
    try:
        raw = image_path.read_bytes()
    except OSError:
        return None
    if not raw:
        return None

    digest = hashlib.blake2b(raw, digest_size=16).digest()
    buf = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None

    try:
        return extract_image_feature(img, path=image_path, digest=digest)
    except ValueError:
        return None


def compute_feature_similarity(feat_a: ImageFeature, feat_b: ImageFeature) -> float:
    """计算两张图像特征之间的对称视觉相似度（0.0 ~ 1000.0）。"""
    diff = feat_a.pix - feat_b.pix
    rmse = math.sqrt(float((diff * diff).mean(dtype=np.float64)))
    sim_col = min(1.0, max(0.0, 1.0 - rmse))

    mu_a = feat_a.mu.astype(np.float64)
    mu_b = feat_b.mu.astype(np.float64)
    var_a = feat_a.var.astype(np.float64)
    var_b = feat_b.var.astype(np.float64)
    cov = (feat_a.ctr * feat_b.ctr).mean(axis=1, dtype=np.float64)

    num = (2.0 * mu_a * mu_b + _SSIM_C1) * (2.0 * cov + _SSIM_C2)
    den = (mu_a * mu_a + mu_b * mu_b + _SSIM_C1) * (var_a + var_b + _SSIM_C2)
    ssim_p = num / den
    ssim_norm = float(np.clip((ssim_p - _MIN_SSIM) / (1.0 - _MIN_SSIM), 0.0, 1.0).mean())

    score = 1000.0 * (0.6 * ssim_norm + 0.4 * sim_col)
    return float(min(SIMILARITY_MAX, max(SIMILARITY_MIN, score)))


def compute_image_similarity(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """直接计算两幅 BGR 图像之间的对称视觉相似度（0.0 ~ 1000.0）。"""
    feat_a = extract_image_feature(img_a)
    feat_b = extract_image_feature(img_b)
    return compute_feature_similarity(feat_a, feat_b)


def parse_similarity_threshold(value: Union[str, float, int]) -> float:
    """校验并解析相似度阈值（必须是 [0, 1000] 区间内的有限数值）。"""
    if isinstance(value, bool):
        raise _ThresholdError(f"无效的相似度阈值: {value!r}")
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise _ThresholdError(f"无效的相似度阈值: {value!r}") from exc
    if not math.isfinite(threshold) or threshold < SIMILARITY_MIN or threshold > SIMILARITY_MAX:
        raise _ThresholdError(
            f"相似度阈值必须位于 [{SIMILARITY_MIN:g}, {SIMILARITY_MAX:g}] 之间，收到: {value!r}"
        )
    return threshold


def discover_target_folders(root_dir: Path, recursive: bool = False) -> Tuple[List[Path], int]:
    """发现需要扫描去重的目标目录列表；非递归模式返回 ([root_dir], 跳过的直接子目录数量)。"""
    root_path = Path(root_dir)
    if not recursive:
        skipped_subdirs = sum(1 for entry in root_path.iterdir() if entry.is_dir())
        return [root_path], skipped_subdirs

    subdirs: List[Path] = []
    for dirpath, dirnames, _ in os.walk(root_path):
        dirnames.sort()
        cur = Path(dirpath)
        for name in dirnames:
            subdirs.append(cur / name)
    subdirs.sort(key=lambda p: p.relative_to(root_path).as_posix())
    return [root_path] + subdirs, 0


def analyze_folder_duplicates(
    folder: Path,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    *,
    executor: Optional[ThreadPoolExecutor] = None,
) -> FolderDedupPlan:
    """在单个目录内部（不跨目录）按文件名顺序执行精确贪心去重规划（不偏向高分辨率，兼顾清晰与模糊/低分辨率样本）。"""
    thresh = parse_similarity_threshold(threshold)
    folder_path = Path(folder)
    image_paths = sorted(
        (
            entry
            for entry in folder_path.iterdir()
            if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name,
    )
    total_images = len(image_paths)
    if total_images == 0:
        return FolderDedupPlan(
            folder=folder_path,
            total_images=0,
            kept_files=[],
            duplicate_candidates=[],
            unreadable_files=[],
        )

    if executor is not None:
        loaded = list(executor.map(load_image_feature, image_paths))
    else:
        loaded = [load_image_feature(p) for p in image_paths]

    readable: List[ImageFeature] = []
    unreadable: List[Path] = []
    for path, feat in zip(image_paths, loaded):
        if feat is None:
            unreadable.append(path)
        else:
            readable.append(feat)

    unreadable.sort(key=lambda p: p.name)
    if len(readable) <= 1:
        return FolderDedupPlan(
            folder=folder_path,
            total_images=total_images,
            kept_files=[f.path for f in readable],
            duplicate_candidates=[],
            unreadable_files=unreadable,
        )

    # 按文件名确定性排序（不偏向高分辨率，兼顾清晰与模糊/低分辨率训练样本）
    readable.sort(key=lambda f: f.path.name)
    n = len(readable)

    pix_all = np.stack([f.pix for f in readable], axis=0)
    n2_all = np.einsum("ij,ij->i", pix_all.astype(np.float64), pix_all.astype(np.float64))

    k_pix = np.empty((n, _PIX_DIM), dtype=np.float32)
    k_n2 = np.empty((n,), dtype=np.float64)
    k_mu = np.empty((n, _NUM_PATCHES), dtype=np.float64)
    k_var = np.empty((n, _NUM_PATCHES), dtype=np.float64)
    k_ctr = np.empty((n, _NUM_PATCHES, _PATCH_PIXELS), dtype=np.float32)

    kept_files: List[Path] = []
    duplicate_candidates: List[DuplicateCandidate] = []
    seen_hashes: Dict[bytes, Path] = {}

    first = readable[0]
    k_pix[0] = first.pix
    k_n2[0] = n2_all[0]
    k_mu[0] = first.mu.astype(np.float64)
    k_var[0] = first.var.astype(np.float64)
    k_ctr[0] = first.ctr
    k_cnt = 1
    kept_files.append(first.path)
    if first.digest:
        seen_hashes[first.digest] = first.path

    # score <= 600 + 400 * sim_col，由此得到无假阴性的快速 BLAS 预筛下界（含 0.005 浮点安全裕度）
    sim_col_min = ((thresh - 600.0) / 400.0) - 0.005

    for i in range(1, n):
        feat = readable[i]
        if feat.digest and thresh <= SIMILARITY_MAX and feat.digest in seen_hashes:
            duplicate_candidates.append(
                DuplicateCandidate(
                    path=feat.path,
                    kept_match=seen_hashes[feat.digest],
                    similarity=SIMILARITY_MAX,
                )
            )
            continue

        pix_i = feat.pix
        dots = (k_pix[:k_cnt] @ pix_i).astype(np.float64)
        d2_approx = np.maximum(0.0, k_n2[:k_cnt] + n2_all[i] - 2.0 * dots)
        sim_col_approx = 1.0 - np.sqrt(d2_approx / float(_PIX_DIM))
        cands = np.flatnonzero(sim_col_approx >= sim_col_min)

        if cands.size > 0:
            diff = k_pix[cands] - pix_i
            rmse = np.sqrt((diff * diff).mean(axis=1, dtype=np.float64))
            sim_col = np.clip(1.0 - rmse, 0.0, 1.0)

            mu_a = k_mu[cands]
            mu_b = feat.mu.astype(np.float64)
            var_a = k_var[cands]
            var_b = feat.var.astype(np.float64)
            cov = (k_ctr[cands] * feat.ctr).mean(axis=2, dtype=np.float64)

            num = (2.0 * mu_a * mu_b + _SSIM_C1) * (2.0 * cov + _SSIM_C2)
            den = (mu_a * mu_a + mu_b * mu_b + _SSIM_C1) * (var_a + var_b + _SSIM_C2)
            ssim_p = num / den
            ssim_norm = np.clip((ssim_p - _MIN_SSIM) / (1.0 - _MIN_SSIM), 0.0, 1.0).mean(axis=1)

            scores = np.clip(1000.0 * (0.6 * ssim_norm + 0.4 * sim_col), SIMILARITY_MIN, SIMILARITY_MAX)
            best_pos = int(np.argmax(scores))
            best_score = float(scores[best_pos])
            if best_score >= thresh:
                duplicate_candidates.append(
                    DuplicateCandidate(
                        path=feat.path,
                        kept_match=kept_files[int(cands[best_pos])],
                        similarity=best_score,
                    )
                )
                continue

        k_pix[k_cnt] = pix_i
        k_n2[k_cnt] = n2_all[i]
        k_mu[k_cnt] = feat.mu.astype(np.float64)
        k_var[k_cnt] = feat.var.astype(np.float64)
        k_ctr[k_cnt] = feat.ctr
        k_cnt += 1
        kept_files.append(feat.path)
        if feat.digest:
            seen_hashes[feat.digest] = feat.path

    return FolderDedupPlan(
        folder=folder_path,
        total_images=total_images,
        kept_files=kept_files,
        duplicate_candidates=duplicate_candidates,
        unreadable_files=unreadable,
    )


def plan_dataset_deduplication(
    target_dir: Path = DEFAULT_DATASET_DIR,
    *,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    recursive: bool = False,
    max_workers: int = 8,
) -> DedupSummary:
    """扫描目标目录并生成完整的去重删除计划（只读分析，不修改任何文件）。"""
    start_ts = time.perf_counter()
    root_path = Path(target_dir)
    thresh = parse_similarity_threshold(threshold)
    workers = max(1, int(max_workers))
    folders, skipped_subdirs = discover_target_folders(root_path, recursive=recursive)

    folder_plans: List[FolderDedupPlan] = []
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for folder in folders:
                folder_plans.append(
                    analyze_folder_duplicates(folder, threshold=thresh, executor=executor)
                )
    else:
        for folder in folders:
            folder_plans.append(
                analyze_folder_duplicates(folder, threshold=thresh, executor=None)
            )

    elapsed = max(0.0, time.perf_counter() - start_ts)
    return DedupSummary(
        root_dir=root_path,
        recursive=recursive,
        threshold=thresh,
        folder_plans=folder_plans,
        skipped_subdirs_count=skipped_subdirs,
        elapsed_seconds=elapsed,
    )


def delete_planned_files(summary: DedupSummary) -> Tuple[int, List[Tuple[Path, str]]]:
    """按扫描计划执行物理删除，返回 (成功删除数量, [(失败路径, 错误信息), ...])。"""
    deleted_count = 0
    errors: List[Tuple[Path, str]] = []
    for file_path in summary.all_files_to_delete:
        try:
            file_path.unlink()
            deleted_count += 1
        except OSError as exc:
            errors.append((file_path, str(exc)))
    return deleted_count, errors


def format_dedup_report(summary: DedupSummary, *, show_files: bool = False) -> str:
    """将去重扫描计划格式化为可读的中文报告文本。"""
    mode_label = "递归全部子目录（按子目录独立去重）" if summary.recursive else "仅当前目录（非递归）"
    lines: List[str] = [
        "=== 牌面训练数据集去重扫描报告 ===",
        f"目标目录: {summary.root_dir}",
        f"扫描模式: {mode_label}",
        f"相似阈值: {summary.threshold:.1f} / 1000.0",
        (
            f"统计汇总: 目录 {summary.total_folders} 个 | 图片 {summary.total_images} 张 | "
            f"保留 {summary.total_kept} 张 | 拟删除 {summary.total_to_delete} 张 | "
            f"无法读取 {summary.total_unreadable} 张 | 耗时 {summary.elapsed_seconds:.2f}s"
        ),
    ]

    if not summary.recursive and summary.skipped_subdirs_count > 0:
        if summary.total_images == 0:
            lines.append(
                f"提示: 当前目录未发现直接图片，已跳过 {summary.skipped_subdirs_count} 个子目录。"
                "如需处理各子目录中的切片，请添加 -r / --recursive 参数，或直接指定具体子目录路径。"
            )
        else:
            lines.append(
                f"提示: 已跳过 {summary.skipped_subdirs_count} 个子目录（如需递归扫描请添加 -r / --recursive）。"
            )

    if summary.recursive or summary.total_folders > 1 or show_files:
        for plan in summary.folder_plans:
            if (
                plan.total_images == 0
                and not plan.duplicate_candidates
                and not plan.unreadable_files
            ):
                continue
            try:
                rel = plan.folder.relative_to(summary.root_dir)
                folder_label = "." if str(rel) == "." else rel.as_posix()
            except ValueError:
                folder_label = str(plan.folder)
            lines.append(
                f"  - [{folder_label}] 总计 {plan.total_images} | "
                f"保留 {len(plan.kept_files)} | 拟删除 {len(plan.duplicate_candidates)} | "
                f"不可读 {len(plan.unreadable_files)}"
            )
            if show_files:
                for cand in plan.duplicate_candidates:
                    lines.append(
                        f"      [删除] {cand.path.name}  (相似度 {cand.similarity:.1f} >= {summary.threshold:.1f}, "
                        f"保留锚点: {cand.kept_match.name})"
                    )
                for bad_path in plan.unreadable_files:
                    lines.append(f"      [跳过不可读] {bad_path.name}")

    return "\n".join(lines)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    input_fn: Callable[[str], str] = input,
) -> int:
    """命令行入口：先扫描并打印完整去重报告，经用户确认后再执行删除。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    parser = argparse.ArgumentParser(
        description="视觉训练数据集高相似冗余切片去重工具（0-1000 视觉相似度，默认按目录独立去重）"
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help=f"要扫描去重的目录路径（与 --dir 互斥，默认：{DEFAULT_DATASET_DIR}）",
    )
    parser.add_argument(
        "--dir",
        dest="dir_opt",
        default=None,
        help="要扫描去重的目录路径（与位置参数 path 互斥）",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=parse_similarity_threshold,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help=f"判定为冗余的最低相似度阈值，范围 [0, 1000]（默认：{DEFAULT_SIMILARITY_THRESHOLD:g}）",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        default=False,
        help="递归遍历全部子目录，并在每个子目录内部独立执行去重（默认关闭）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="仅预览扫描与待删除统计，不询问也不删除任何文件",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="输出每个待删除文件及其匹配锚点与相似度详情",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="并行读取与特征提取的线程数（默认：8）",
    )
    args = parser.parse_args(argv)

    if args.path is not None and args.dir_opt is not None:
        parser.error("位置参数 path 与 --dir 不能同时指定")
    if args.workers < 1:
        parser.error("--workers 必须大于等于 1")

    raw_target = args.dir_opt if args.dir_opt is not None else args.path
    target_dir = Path(raw_target) if raw_target is not None else DEFAULT_DATASET_DIR

    if not target_dir.exists() or not target_dir.is_dir():
        print(f"错误：目标目录不存在或不是有效目录: {target_dir}", file=sys.stderr)
        return 1

    summary = plan_dataset_deduplication(
        target_dir,
        threshold=args.threshold,
        recursive=args.recursive,
        max_workers=args.workers,
    )
    print(format_dedup_report(summary, show_files=args.verbose))

    if summary.total_to_delete == 0:
        print("未发现达到阈值的高相似冗余图片，无需删除。")
        return 0

    if args.dry_run:
        print("已启用 --dry-run 预览模式，未删除任何文件。")
        return 0

    prompt = f"即将删除 {summary.total_to_delete} 个文件（保留 {summary.total_kept} 个），是否确认删除？[y/N]: "
    try:
        answer = input_fn(prompt)
    except (EOFError, KeyboardInterrupt):
        answer = "n"

    if answer.strip().lower() in ("y", "yes"):
        deleted_count, errors = delete_planned_files(summary)
        print(f"已删除 {deleted_count} 个冗余文件。")
        if errors:
            for failed_path, err_msg in errors:
                print(f"删除失败: {failed_path} ({err_msg})", file=sys.stderr)
            return 2
        return 0

    print("已取消删除，未删除任何文件。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
