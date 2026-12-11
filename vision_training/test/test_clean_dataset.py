#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated unit and CLI tests for vision_training/clean_dataset.py.

Safety guarantee: every test writes exclusively inside tempfile.TemporaryDirectory()
and never modifies or deletes any file in vision_training/data_set/.
"""

import io
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np

TEST_DIR = Path(__file__).resolve().parent
VISION_DIR = TEST_DIR.parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

import clean_dataset as dd  # noqa: E402


def _write_png(path: Path, img_bgr: np.ndarray) -> Path:
    """Chinese-path safe PNG writer via cv2.imencode + Path.write_bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", img_bgr)
    if not ok:
        raise AssertionError(f"Failed to encode PNG for {path}")
    path.write_bytes(encoded.tobytes())
    return path


def _read_bgr(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise AssertionError(f"Failed to decode PNG: {path}")
    return img


def _make_textured_tile(
    height: int = 72,
    width: int = 48,
    seed: int = 42,
    *,
    accent_bgr: Tuple[int, int, int] = (40, 60, 210),
    base_bgr: Tuple[int, int, int] = (232, 236, 238),
) -> np.ndarray:
    """Create a deterministic synthetic mahjong-tile-like BGR crop."""
    rng = np.random.default_rng(seed)
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :] = base_bgr
    # Subtle outer frame + inner geometric pips/strokes
    cv2.rectangle(img, (2, 2), (width - 3, height - 3), (185, 195, 198), 2)
    cv2.circle(img, (width // 2, height // 3), max(3, width // 6), accent_bgr, -1)
    cv2.rectangle(
        img,
        (width // 4, (height * 3) // 5),
        ((width * 3) // 4, (height * 4) // 5),
        (30, 140, 45),
        -1,
    )
    jitter = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + jitter, 0, 255).astype(np.uint8)


def _make_checkerboard(height: int = 72, width: int = 48, block: int = 3) -> np.ndarray:
    yy, xx = np.indices((height, width))
    pattern = (((yy // block) + (xx // block)) % 2) * 255
    return np.repeat(pattern[:, :, None], 3, axis=2).astype(np.uint8)


class TestDatasetDeduplicator(unittest.TestCase):
    def test_similarity_scale_and_properties(self) -> None:
        self.assertEqual(dd.DEFAULT_DATASET_DIR, VISION_DIR / "data_set" / "tile")
        self.assertEqual(dd.DEFAULT_SIMILARITY_THRESHOLD, 960.0)
        self.assertEqual(dd.SIMILARITY_MIN, 0.0)
        self.assertEqual(dd.SIMILARITY_MAX, 1000.0)

        solid_white = np.full((48, 36, 3), 255, dtype=np.uint8)
        solid_black = np.zeros((48, 36, 3), dtype=np.uint8)
        textured = _make_textured_tile(72, 48, seed=7)

        # 1) Identical images -> exact 1000.0
        for img in (solid_white, solid_black, textured):
            self.assertAlmostEqual(dd.compute_image_similarity(img, img.copy()), 1000.0, places=6)
            f1 = dd.extract_image_feature(img)
            f2 = dd.extract_image_feature(img.copy())
            self.assertAlmostEqual(dd.compute_feature_similarity(f1, f2), 1000.0, places=6)

        # 2) Solid black vs solid white -> exact 0.0
        self.assertAlmostEqual(dd.compute_image_similarity(solid_black, solid_white), 0.0, places=6)

        # 3) Checkerboard vs inverted checkerboard -> exact 0.0
        checker = _make_checkerboard(72, 48, block=6)
        checker_inv = 255 - checker
        self.assertAlmostEqual(dd.compute_image_similarity(checker, checker_inv), 0.0, places=6)

        # 4) Symmetry and strict monotonicity
        rng = np.random.default_rng(123)
        slight_noise = np.clip(
            textured.astype(np.int16) + rng.integers(-5, 6, size=textured.shape, dtype=np.int16),
            0, 255,
        ).astype(np.uint8)
        shifted = np.clip(textured.astype(np.int16) - 85, 0, 255).astype(np.uint8)
        inverted = 255 - textured

        s_ab = dd.compute_image_similarity(textured, shifted)
        s_ba = dd.compute_image_similarity(shifted, textured)
        self.assertAlmostEqual(s_ab, s_ba, places=9)

        s_ident = dd.compute_image_similarity(textured, textured.copy())
        s_slight = dd.compute_image_similarity(textured, slight_noise)
        s_shift = dd.compute_image_similarity(textured, shifted)
        s_inv = dd.compute_image_similarity(textured, inverted)
        self.assertGreater(s_ident, s_slight)
        self.assertGreater(s_slight, s_shift)
        self.assertGreater(s_shift, s_inv)

        # 5) Blank-tile (5z-like) lighting/dora/dimming sensitivity: all pairs < 960.0
        white_5z = np.full((60, 42, 3), (235, 240, 242), dtype=np.uint8)
        cv2.rectangle(white_5z, (2, 2), (39, 57), (180, 192, 195), 2)
        dim_5z = np.clip(white_5z.astype(np.float32) * 0.58, 0, 255).astype(np.uint8)
        pink_dora_5z = np.full((60, 42, 3), (210, 170, 240), dtype=np.uint8)
        cv2.rectangle(pink_dora_5z, (2, 2), (39, 57), (170, 130, 200), 2)

        for a, b in ((white_5z, dim_5z), (white_5z, pink_dora_5z), (dim_5z, pink_dora_5z)):
            pair_sim = dd.compute_image_similarity(a, b)
            self.assertLess(pair_sim, 960.0)

    def test_threshold_extremes_and_filename_order(self) -> None:
        base = _make_textured_tile(72, 48, seed=19)
        slightly_modified = base.copy()
        slightly_modified[10:22, 10:22] = (0, 0, 255)

        # 1) threshold=1000 deletes only exact byte/feature duplicates, keeps slightly modified
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            p1 = _write_png(folder / "a1.png", base)
            p2 = folder / "a2_exact.png"
            p2.write_bytes(p1.read_bytes())
            p3 = _write_png(folder / "a3_mod.png", slightly_modified)

            plan_1000 = dd.analyze_folder_duplicates(folder, threshold=1000.0)
            self.assertEqual(plan_1000.total_images, 3)
            self.assertEqual(plan_1000.kept_files, [p1, p3])
            self.assertEqual(len(plan_1000.duplicate_candidates), 1)
            self.assertEqual(plan_1000.duplicate_candidates[0].path, p2)
            self.assertEqual(plan_1000.duplicate_candidates[0].kept_match, p1)
            self.assertAlmostEqual(plan_1000.duplicate_candidates[0].similarity, 1000.0, places=6)

        # 2) threshold=0 keeps 1 image per folder and flags all N-1 others
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            distinct_imgs = [
                np.full((48, 36, 3), 0, dtype=np.uint8),
                np.full((48, 36, 3), 255, dtype=np.uint8),
                _make_checkerboard(72, 48, block=6),
                255 - _make_checkerboard(72, 48, block=6),
                _make_textured_tile(48, 36, seed=99),
            ]
            for idx, im in enumerate(distinct_imgs):
                _write_png(folder / f"d_{idx}.png", im)

            plan_0 = dd.analyze_folder_duplicates(folder, threshold=0.0)
            self.assertEqual(plan_0.total_images, 5)
            self.assertEqual(len(plan_0.kept_files), 1)
            self.assertEqual(len(plan_0.duplicate_candidates), 4)

        # 3) Pure filename order (no high-res bias): low-res vs high-res keeps whichever sorts first by filename
        hi = _make_textured_tile(96, 72, seed=55)
        lo = cv2.resize(hi, (36, 48), interpolation=cv2.INTER_AREA)

        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            p_lo = _write_png(folder / "aaa_low.png", lo)
            p_hi = _write_png(folder / "zzz_high.png", hi)

            plan_res = dd.analyze_folder_duplicates(folder, threshold=960.0)
            self.assertEqual(plan_res.kept_files, [p_lo])
            self.assertEqual(len(plan_res.duplicate_candidates), 1)
            self.assertEqual(plan_res.duplicate_candidates[0].path, p_hi)
            self.assertEqual(plan_res.duplicate_candidates[0].kept_match, p_lo)

        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            p_hi = _write_png(folder / "aaa_high.png", hi)
            p_lo = _write_png(folder / "zzz_low.png", lo)

            plan_rev = dd.analyze_folder_duplicates(folder, threshold=960.0)
            self.assertEqual(plan_rev.kept_files, [p_hi])
            self.assertEqual(len(plan_rev.duplicate_candidates), 1)
            self.assertEqual(plan_rev.duplicate_candidates[0].path, p_lo)
            self.assertEqual(plan_rev.duplicate_candidates[0].kept_match, p_hi)

        # 4) Corrupt/unreadable PNG goes to unreadable_files and is NEVER marked for deletion
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            corrupt = folder / "corrupt.png"
            corrupt.write_bytes(b"not-a-valid-png-payload")
            v1 = _write_png(folder / "v1.png", base)
            v2 = folder / "v2.png"
            v2.write_bytes(v1.read_bytes())

            self.assertIsNone(dd.load_image_feature(corrupt))
            plan_bad = dd.analyze_folder_duplicates(folder, threshold=960.0)
            self.assertEqual(plan_bad.total_images, 3)
            self.assertEqual(plan_bad.unreadable_files, [corrupt])
            self.assertEqual(plan_bad.kept_files, [v1])
            self.assertEqual([c.path for c in plan_bad.duplicate_candidates], [v2])
            self.assertNotIn(corrupt, [c.path for c in plan_bad.duplicate_candidates])

    def test_non_recursive_default_and_recursive_isolation(self) -> None:
        img_root = _make_textured_tile(72, 48, seed=1)
        img_sub = _make_textured_tile(72, 48, seed=2, accent_bgr=(210, 50, 50))
        img_nested = _make_textured_tile(72, 48, seed=3, accent_bgr=(40, 180, 200))

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            r1 = _write_png(root / "r1.png", img_root)
            r2 = _write_png(root / "r2.png", img_root)
            sa_x = _write_png(root / "sub_a" / "x.png", img_sub)
            sa_dup = _write_png(root / "sub_a" / "x_dup.png", img_sub)
            sn_1 = _write_png(root / "sub_a" / "nested" / "n1.png", img_nested)
            sn_2 = _write_png(root / "sub_a" / "nested" / "n2.png", img_nested)
            sb_x = _write_png(root / "sub_b" / "x.png", img_sub)

            folders_nr, skipped_nr = dd.discover_target_folders(root, recursive=False)
            self.assertEqual(folders_nr, [root])
            self.assertEqual(skipped_nr, 2)

            sum_nr = dd.plan_dataset_deduplication(root, recursive=False)
            self.assertEqual(sum_nr.total_folders, 1)
            self.assertEqual(sum_nr.total_images, 2)
            self.assertEqual(sum_nr.total_kept, 1)
            self.assertEqual(sum_nr.total_to_delete, 1)
            self.assertEqual(sum_nr.skipped_subdirs_count, 2)
            self.assertEqual(sum_nr.all_files_to_delete, [r2])

            folders_r, skipped_r = dd.discover_target_folders(root, recursive=True)
            self.assertEqual(
                folders_r,
                [root, root / "sub_a", root / "sub_a" / "nested", root / "sub_b"],
            )
            self.assertEqual(skipped_r, 0)

            sum_r = dd.plan_dataset_deduplication(root, recursive=True)
            self.assertEqual(sum_r.total_folders, 4)
            self.assertEqual(sum_r.skipped_subdirs_count, 0)
            self.assertEqual(sum_r.total_images, 7)
            self.assertEqual(sum_r.total_kept, 4)
            self.assertEqual(sum_r.total_to_delete, 3)
            self.assertEqual(set(sum_r.all_files_to_delete), {r2, sa_dup, sn_2})
            kept_all = {p for fp in sum_r.folder_plans for p in fp.kept_files}
            self.assertEqual(kept_all, {r1, sa_x, sn_1, sb_x})

        # Root with 0 direct images and 2 subfolders: non-recursive suggests -r / --recursive
        with tempfile.TemporaryDirectory() as tmpdir:
            root_only_subs = Path(tmpdir)
            _write_png(root_only_subs / "1m" / "a.png", img_root)
            _write_png(root_only_subs / "1m" / "b.png", img_root)
            _write_png(root_only_subs / "2p" / "c.png", img_sub)

            sum_empty_root = dd.plan_dataset_deduplication(root_only_subs, recursive=False)
            self.assertEqual(sum_empty_root.total_images, 0)
            self.assertEqual(sum_empty_root.total_to_delete, 0)
            self.assertEqual(sum_empty_root.skipped_subdirs_count, 2)
            report = dd.format_dedup_report(sum_empty_root)
            self.assertIn("2", report)
            self.assertIn("-r", report)
            self.assertIn("--recursive", report)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = dd.main([str(root_only_subs)])
            self.assertEqual(rc, 0)
            self.assertIn("--recursive", buf.getvalue())

    def test_cli_confirmation_cancel_dry_run_and_chinese_paths(self) -> None:
        tile_1m = _make_textured_tile(72, 48, seed=10)
        tile_1m_near = np.clip(tile_1m.astype(np.int16) + 2, 0, 255).astype(np.uint8)
        tile_2m = _make_textured_tile(72, 48, seed=20, accent_bgr=(200, 40, 40))

        def _populate_chinese_dir(base: Path) -> Tuple[Path, Set[Path], Set[Path]]:
            cn_dir = base / "测试目录" / "一万_测试"
            k1 = _write_png(cn_dir / "一万_01.png", tile_1m)
            d1 = _write_png(cn_dir / "一万_02.png", tile_1m)
            d2 = _write_png(cn_dir / "一万_03.png", tile_1m_near)
            k2 = _write_png(cn_dir / "二万_01.png", tile_2m)
            return cn_dir, {k1, k2}, {d1, d2}

        # 1) Cancellations: 'n', '', EOFError, KeyboardInterrupt, and --dry-run
        with tempfile.TemporaryDirectory() as tmpdir:
            cn_dir, kept_set, del_set = _populate_chinese_dir(Path(tmpdir))
            all_files = kept_set | del_set

            def _raise_eof(_: str) -> str:
                raise EOFError

            def _raise_kb(_: str) -> str:
                raise KeyboardInterrupt

            for fn in (lambda _: "n", lambda _: "", _raise_eof, _raise_kb):
                prompts: List[str] = []

                def _recording_input(prompt: str, _fn=fn, _prompts=prompts) -> str:
                    _prompts.append(prompt)
                    return _fn(prompt)

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = dd.main([str(cn_dir)], input_fn=_recording_input)
                self.assertEqual(rc, 0)
                self.assertEqual(len(prompts), 1)
                self.assertIn("2", prompts[0])
                self.assertIn("已取消删除", buf.getvalue())
                self.assertEqual(set(cn_dir.iterdir()), all_files)

            def _forbidden_input(_: str) -> str:
                raise AssertionError("input_fn must not be called in --dry-run mode")

            buf_dry = io.StringIO()
            with redirect_stdout(buf_dry):
                rc_dry = dd.main(["--dir", str(cn_dir), "--dry-run"], input_fn=_forbidden_input)
            self.assertEqual(rc_dry, 0)
            self.assertIn("--dry-run", buf_dry.getvalue())
            self.assertIn("2", buf_dry.getvalue())
            self.assertEqual(set(cn_dir.iterdir()), all_files)

        # 2) Confirmation via 'y' and 'YES' deletes ONLY planned duplicate files
        for confirm_ans in ("y", "  YES "):
            with tempfile.TemporaryDirectory() as tmpdir:
                cn_dir, kept_set, del_set = _populate_chinese_dir(Path(tmpdir))
                prompts = []
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = dd.main(
                        [str(cn_dir)],
                        input_fn=lambda p: (prompts.append(p), confirm_ans)[1],
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(len(prompts), 1)
                self.assertIn("2", prompts[0])
                self.assertEqual(set(cn_dir.iterdir()), kept_set)
                for p in del_set:
                    self.assertFalse(p.exists())

        # 3) Subprocess CLI validation, cancel, delete, and -v output
        script = str(VISION_DIR / "clean_dataset.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            cn_dir, kept_set, del_set = _populate_chinese_dir(Path(tmpdir))
            all_files = kept_set | del_set

            for bad_args in (
                ["-t", "-1", str(cn_dir)],
                ["-t", "1001", str(cn_dir)],
                ["-t", "nan", str(cn_dir)],
                [str(cn_dir), "--dir", str(cn_dir)],
                ["--workers", "0", str(cn_dir)],
            ):
                proc_bad = subprocess.run(
                    [sys.executable, script, *bad_args],
                    capture_output=True, text=True, encoding="utf-8", check=False,
                )
                self.assertEqual(proc_bad.returncode, 2, f"Expected exit 2 for {bad_args}")

            proc_cancel = subprocess.run(
                [sys.executable, script, str(cn_dir)],
                input="n\n", capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_cancel.returncode, 0, proc_cancel.stderr)
            self.assertIn("已取消删除", proc_cancel.stdout)
            self.assertEqual(set(cn_dir.iterdir()), all_files)

            proc_del = subprocess.run(
                [sys.executable, script, "--dir", str(cn_dir), "-v"],
                input="y\n", capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_del.returncode, 0, proc_del.stderr)
            self.assertIn("一万_02.png", proc_del.stdout)
            self.assertIn("一万_01.png", proc_del.stdout)
            self.assertRegex(proc_del.stdout, r"\d+\.\d{1,2}")
            self.assertEqual(set(cn_dir.iterdir()), kept_set)

    def test_fast_pruning_matches_pairwise_bruteforce(self) -> None:
        rng = np.random.default_rng(2026)
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            a1 = _make_textured_tile(72, 48, seed=101)
            a2 = _make_textured_tile(72, 48, seed=102, accent_bgr=(200, 40, 40))
            a3 = _make_textured_tile(72, 48, seed=103, accent_bgr=(30, 170, 190))

            images: List[np.ndarray] = [
                a1,
                a1.copy(),
                cv2.resize(a1, (36, 54), interpolation=cv2.INTER_AREA),
                np.clip(a1.astype(np.int16) + rng.integers(-3, 4, size=a1.shape, dtype=np.int16), 0, 255).astype(np.uint8),
                np.clip(a1.astype(np.int16) + rng.integers(-10, 11, size=a1.shape, dtype=np.int16), 0, 255).astype(np.uint8),
                np.clip(a1.astype(np.int16) - 25, 0, 255).astype(np.uint8),
                np.clip(a1.astype(np.int16) - 70, 0, 255).astype(np.uint8),
                255 - a1,
                a2,
                a2.copy(),
                cv2.resize(a2, (24, 36), interpolation=cv2.INTER_AREA),
                np.clip(a2.astype(np.int16) + rng.integers(-4, 5, size=a2.shape, dtype=np.int16), 0, 255).astype(np.uint8),
                np.clip(a2.astype(np.int16) + 20, 0, 255).astype(np.uint8),
                a3,
                np.clip(a3.astype(np.int16) + rng.integers(-6, 7, size=a3.shape, dtype=np.int16), 0, 255).astype(np.uint8),
                _make_checkerboard(72, 48, block=3),
                255 - _make_checkerboard(72, 48, block=3),
                _make_checkerboard(72, 48, block=6),
                np.full((72, 48, 3), 240, dtype=np.uint8),
                np.full((72, 48, 3), 232, dtype=np.uint8),
                np.full((72, 48, 3), 150, dtype=np.uint8),
                np.full((72, 48, 3), 15, dtype=np.uint8),
                rng.integers(0, 256, size=(72, 48, 3), dtype=np.uint8),
                rng.integers(0, 256, size=(72, 48, 3), dtype=np.uint8),
                rng.integers(0, 256, size=(48, 32, 3), dtype=np.uint8),
            ]
            self.assertEqual(len(images), 25)
            for idx, im in enumerate(images):
                _write_png(folder / f"img_{idx:02d}.png", im)

            decoded_entries: List[Tuple[int, str, Path, np.ndarray]] = []
            for p in sorted(folder.iterdir()):
                im = _read_bgr(p)
                h, w = im.shape[:2]
                decoded_entries.append((w * h, p.name, p, im))
            decoded_entries.sort(key=lambda item: item[1])

            for thr in (0.0, 700.0, 900.0, 960.0, 995.0, 1000.0):
                plan = dd.analyze_folder_duplicates(folder, threshold=thr)

                ref_kept: List[Tuple[Path, np.ndarray]] = []
                ref_dups: Dict[Path, Tuple[Path, float]] = {}
                for _, _, path, im in decoded_entries:
                    if not ref_kept:
                        ref_kept.append((path, im))
                        continue
                    best_path = ref_kept[0][0]
                    best_score = -1.0
                    for k_path, k_im in ref_kept:
                        sc = dd.compute_image_similarity(k_im, im)
                        if sc > best_score:
                            best_score = sc
                            best_path = k_path
                    if best_score >= thr:
                        ref_dups[path] = (best_path, best_score)
                    else:
                        ref_kept.append((path, im))

                self.assertEqual(plan.kept_files, [p for p, _ in ref_kept], f"thr={thr}")
                self.assertEqual(
                    [c.path for c in plan.duplicate_candidates],
                    list(ref_dups.keys()),
                    f"thr={thr}",
                )
                for cand in plan.duplicate_candidates:
                    _, ref_score = ref_dups[cand.path]
                    self.assertAlmostEqual(cand.similarity, ref_score, places=3, msg=f"thr={thr} {cand.path.name}")

    def test_rotate_image_left_90_geometry_channels_and_errors(self) -> None:
        self.assertEqual(dd.DEFAULT_ROTATE_LEFT_SUFFIX, "_rot90l")

        # 1) Exact 90° CCW corner mapping and (H, W, 3) -> (W, H, 3)
        h, w = 5, 7
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[0, 0] = (10, 20, 30)
        img[0, w - 1] = (40, 50, 60)
        img[h - 1, 0] = (70, 80, 90)
        img[h - 1, w - 1] = (100, 110, 120)

        rot = dd.rotate_image_left_90(img)
        self.assertEqual(rot.shape, (w, h, 3))
        self.assertEqual(tuple(rot[w - 1, 0]), (10, 20, 30))
        self.assertEqual(tuple(rot[0, 0]), (40, 50, 60))
        self.assertEqual(tuple(rot[w - 1, h - 1]), (70, 80, 90))
        self.assertEqual(tuple(rot[0, h - 1]), (100, 110, 120))

        # 2) 4x rotation equals original image identically
        r4 = img
        for _ in range(4):
            r4 = dd.rotate_image_left_90(r4)
        self.assertTrue(np.array_equal(r4, img))

        with self.assertRaises(ValueError):
            dd.rotate_image_left_90(np.empty((0, 0, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            dd.rotate_image_left_90(np.zeros((10,), dtype=np.uint8))

        # 3) Non-overwriting new-file output, collision disambiguation, grayscale & BGRA, Chinese paths
        with tempfile.TemporaryDirectory() as tmpdir:
            cn_dir = Path(tmpdir) / "测试旋转"
            gray = np.arange(24, dtype=np.uint8).reshape(4, 6)
            gray_path = _write_png(cn_dir / "灰度_左转.png", gray)
            gray_orig_bytes = gray_path.read_bytes()

            out_gray = dd.rotate_image_file_left_90(gray_path)
            self.assertEqual(out_gray, cn_dir / "灰度_左转_rot90l.png")
            self.assertEqual(gray_path.read_bytes(), gray_orig_bytes)
            got_gray = cv2.imdecode(np.frombuffer(out_gray.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(got_gray.shape, (6, 4))
            self.assertTrue(np.array_equal(got_gray, np.rot90(gray, k=1)))

            # Repeated calls never overwrite existing _rot90l, producing _rot90l_1 and _rot90l_2
            gray_rot1_bytes = out_gray.read_bytes()
            out_gray_1 = dd.rotate_image_file_left_90(gray_path)
            out_gray_2 = dd.rotate_image_file_left_90(gray_path)
            self.assertEqual(out_gray_1, cn_dir / "灰度_左转_rot90l_1.png")
            self.assertEqual(out_gray_2, cn_dir / "灰度_左转_rot90l_2.png")
            self.assertEqual(gray_path.read_bytes(), gray_orig_bytes)
            self.assertEqual(out_gray.read_bytes(), gray_rot1_bytes)

            # build_rotated_output_path respects reserved set
            reserved: Set[Path] = set()
            c0 = dd.build_rotated_output_path(cn_dir / "新图.png", reserved=reserved)
            c1 = dd.build_rotated_output_path(cn_dir / "新图.png", reserved=reserved)
            self.assertEqual(c0, cn_dir / "新图_rot90l.png")
            self.assertEqual(c1, cn_dir / "新图_rot90l_1.png")

            bgra = np.zeros((4, 6, 4), dtype=np.uint8)
            bgra[0, 0] = (11, 22, 33, 128)
            bgra[0, 5] = (44, 55, 66, 255)
            bgra[3, 0] = (77, 88, 99, 0)
            bgra_path = _write_png(cn_dir / "透明通道_左转.png", bgra)
            bgra_orig_bytes = bgra_path.read_bytes()
            out_bgra = dd.rotate_image_file_left_90(bgra_path)
            self.assertEqual(out_bgra, cn_dir / "透明通道_左转_rot90l.png")
            self.assertEqual(bgra_path.read_bytes(), bgra_orig_bytes)
            got_bgra = cv2.imdecode(np.frombuffer(out_bgra.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(got_bgra.shape, (6, 4, 4))
            self.assertTrue(np.array_equal(got_bgra, np.rot90(bgra, k=1)))

            # Explicit output_path writes there without altering source
            alt_out = cn_dir / "nested" / "副本.png"
            dd.rotate_image_file_left_90(bgra_path, output_path=alt_out)
            self.assertEqual(bgra_path.read_bytes(), bgra_orig_bytes)
            got_alt = cv2.imdecode(np.frombuffer(alt_out.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertTrue(np.array_equal(got_alt, np.rot90(bgra, k=1)))

        # 4) Corrupt PNG produces error, stays untouched, and creates NO *_rot90l file while rotating valid siblings
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            bad_path = folder / "bad.png"
            bad_bytes = b"corrupt-png-bytes"
            bad_path.write_bytes(bad_bytes)
            tile_a = _make_textured_tile(36, 48, seed=11)
            tile_b = _make_textured_tile(40, 56, seed=12)
            ok1 = _write_png(folder / "ok1.png", tile_a)
            ok2 = _write_png(folder / "ok2.png", tile_b)
            ok1_bytes, ok2_bytes = ok1.read_bytes(), ok2.read_bytes()

            plan = dd.plan_rotate_images_left_90(folder)
            self.assertEqual(plan.total_images, 3)
            self.assertEqual(
                plan.output_pairs,
                [
                    (bad_path, folder / "bad_rot90l.png"),
                    (ok1, folder / "ok1_rot90l.png"),
                    (ok2, folder / "ok2_rot90l.png"),
                ],
            )
            rotated_cnt, errors = dd.execute_rotate_left_90(plan)
            self.assertEqual(rotated_cnt, 2)
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0][0], bad_path)
            self.assertTrue(bad_path.exists())
            self.assertEqual(bad_path.read_bytes(), bad_bytes)
            self.assertFalse((folder / "bad_rot90l.png").exists())
            self.assertEqual(ok1.read_bytes(), ok1_bytes)
            self.assertEqual(ok2.read_bytes(), ok2_bytes)
            self.assertTrue(np.array_equal(_read_bgr(folder / "ok1_rot90l.png"), np.rot90(tile_a, k=1)))
            self.assertTrue(np.array_equal(_read_bgr(folder / "ok2_rot90l.png"), np.rot90(tile_b, k=1)))

    def test_cli_rotate_left_single_file_recursive_confirm_and_no_dedup(self) -> None:
        tile_1 = _make_textured_tile(36, 48, seed=31)
        tile_2 = _make_textured_tile(40, 52, seed=32, accent_bgr=(210, 40, 40))

        # 1) Single-file --rotate-left: --dry-run, cancellations, and repeated y/YES saving new files
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            single = _write_png(tmp_root / "测试单张.png", tile_1)
            orig_bytes = single.read_bytes()

            def _forbidden_input(_: str) -> str:
                raise AssertionError("input_fn must not be called in --dry-run mode")

            buf_dry = io.StringIO()
            with redirect_stdout(buf_dry):
                rc_dry = dd.main(["--rotate-left", str(single), "--dry-run"], input_fn=_forbidden_input)
            self.assertEqual(rc_dry, 0)
            self.assertIn("--dry-run", buf_dry.getvalue())
            self.assertEqual(set(tmp_root.iterdir()), {single})
            self.assertEqual(single.read_bytes(), orig_bytes)

            def _raise_eof(_: str) -> str:
                raise EOFError

            def _raise_kb(_: str) -> str:
                raise KeyboardInterrupt

            for fn in (lambda _: "n", lambda _: "", _raise_eof, _raise_kb):
                buf_c = io.StringIO()
                with redirect_stdout(buf_c):
                    rc_c = dd.main(["--rotate-left", "--dir", str(single)], input_fn=fn)
                self.assertEqual(rc_c, 0)
                self.assertIn("已取消旋转", buf_c.getvalue())
                self.assertEqual(set(tmp_root.iterdir()), {single})
                self.assertEqual(single.read_bytes(), orig_bytes)

            # First confirmation -> 测试单张_rot90l.png; second -> 测试单张_rot90l_1.png
            for ans, expected_name in (("y", "测试单张_rot90l.png"), ("  YES ", "测试单张_rot90l_1.png")):
                prompts: List[str] = []
                buf_ok = io.StringIO()
                with redirect_stdout(buf_ok):
                    rc_ok = dd.main(
                        ["--rotate-left", str(single)],
                        input_fn=lambda p: (prompts.append(p), ans)[1],
                    )
                self.assertEqual(rc_ok, 0)
                self.assertEqual(len(prompts), 1)
                self.assertIn("1", prompts[0])
                self.assertIn("已完成左转 90 度并生成新文件：1 个", buf_ok.getvalue())
                self.assertEqual(single.read_bytes(), orig_bytes)
                out_file = tmp_root / expected_name
                self.assertTrue(out_file.exists())
                self.assertTrue(np.array_equal(_read_bgr(out_file), np.rot90(tile_1, k=1)))

        # 2) Directory non-recursive default preserves duplicates & creates new *_rot90l files
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            r1 = _write_png(root / "r1.png", tile_1)
            r2 = root / "r2_identical.png"
            r2.write_bytes(r1.read_bytes())
            r1_bytes, r2_bytes = r1.read_bytes(), r2.read_bytes()
            s1 = _write_png(root / "sub" / "s1.png", tile_2)
            s2 = _write_png(root / "sub" / "s2.png", tile_2)

            buf_nr = io.StringIO()
            with redirect_stdout(buf_nr):
                rc_nr = dd.main(["--rotate-left", str(root)], input_fn=lambda _: "y")
            self.assertEqual(rc_nr, 0)
            self.assertIn("已完成左转 90 度并生成新文件：2 个", buf_nr.getvalue())
            # Root now has 4 files: 2 untouched identical originals + 2 new rotated files
            self.assertEqual(
                {p.name for p in root.iterdir() if p.is_file()},
                {"r1.png", "r1_rot90l.png", "r2_identical.png", "r2_identical_rot90l.png"},
            )
            self.assertEqual(r1.read_bytes(), r1_bytes)
            self.assertEqual(r2.read_bytes(), r2_bytes)
            self.assertTrue(np.array_equal(_read_bgr(root / "r1_rot90l.png"), np.rot90(tile_1, k=1)))
            self.assertTrue(np.array_equal(_read_bgr(root / "r2_identical_rot90l.png"), np.rot90(tile_1, k=1)))
            # Subdir untouched in non-recursive mode
            self.assertEqual({p.name for p in (root / "sub").iterdir()}, {"s1.png", "s2.png"})
            self.assertTrue(np.array_equal(_read_bgr(s1), tile_2))
            self.assertTrue(np.array_equal(_read_bgr(s2), tile_2))

        # Recursive -r on fresh tree creates *_rot90l across root and subdirs without touching originals
        with tempfile.TemporaryDirectory() as tmpdir:
            root_r = Path(tmpdir)
            r1 = _write_png(root_r / "r1.png", tile_1)
            r2 = root_r / "r2_identical.png"
            r2.write_bytes(r1.read_bytes())
            s1 = _write_png(root_r / "sub" / "s1.png", tile_2)
            s2 = _write_png(root_r / "sub" / "s2.png", tile_2)
            orig_map = {p: p.read_bytes() for p in (r1, r2, s1, s2)}

            buf_rec = io.StringIO()
            with redirect_stdout(buf_rec):
                rc_rec = dd.main(["--rotate-left", "-r", str(root_r)], input_fn=lambda _: "y")
            self.assertEqual(rc_rec, 0)
            self.assertIn("已完成左转 90 度并生成新文件：4 个", buf_rec.getvalue())
            self.assertEqual(len(list(root_r.rglob("*.png"))), 8)
            for orig_p, raw in orig_map.items():
                self.assertEqual(orig_p.read_bytes(), raw)
                rot_p = orig_p.with_name(f"{orig_p.stem}_rot90l{orig_p.suffix}")
                self.assertTrue(rot_p.exists())
                expected_arr = np.rot90(tile_1 if orig_p.parent == root_r else tile_2, k=1)
                self.assertTrue(np.array_equal(_read_bgr(rot_p), expected_arr))

        # 0-image root with subdirs shows -r/--recursive hint
        with tempfile.TemporaryDirectory() as tmpdir:
            root_subs = Path(tmpdir)
            c1 = _write_png(root_subs / "c1" / "a.png", tile_1)
            c2 = _write_png(root_subs / "c2" / "b.png", tile_2)
            buf_hint = io.StringIO()
            with redirect_stdout(buf_hint):
                rc_hint = dd.main(["--rotate-left", str(root_subs)])
            self.assertEqual(rc_hint, 0)
            self.assertIn("-r", buf_hint.getvalue())
            self.assertIn("--recursive", buf_hint.getvalue())
            self.assertIn("未发现可左转 90 度的图片文件", buf_hint.getvalue())
            self.assertEqual(len(list(root_subs.rglob("*.png"))), 2)
            self.assertTrue(np.array_equal(_read_bgr(c1), tile_1))
            self.assertTrue(np.array_equal(_read_bgr(c2), tile_2))

        # 3) Subprocess CLI tests: cancel, confirm with -v showing '->', and invalid/unsupported file exit 1
        script = str(VISION_DIR / "clean_dataset.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir) / "旋转目录"
            p1 = _write_png(folder / "牌_01.png", tile_1)
            p2 = _write_png(folder / "牌_02.png", tile_2)
            p1_bytes, p2_bytes = p1.read_bytes(), p2.read_bytes()
            txt = folder / "not_an_image.txt"
            txt.write_text("hello", encoding="utf-8")

            proc_cancel = subprocess.run(
                [sys.executable, script, "--rotate-left", str(folder)],
                input="n\n", capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_cancel.returncode, 0, proc_cancel.stderr)
            self.assertIn("已取消旋转", proc_cancel.stdout)
            self.assertEqual(len(list(folder.glob("*.png"))), 2)
            self.assertEqual(p1.read_bytes(), p1_bytes)
            self.assertEqual(p2.read_bytes(), p2_bytes)

            proc_ok = subprocess.run(
                [sys.executable, script, "--rotate-left", "-v", str(folder)],
                input="y\n", capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)
            self.assertIn("牌_01.png -> 牌_01_rot90l.png", proc_ok.stdout)
            self.assertIn("牌_02.png -> 牌_02_rot90l.png", proc_ok.stdout)
            self.assertIn("已完成左转 90 度并生成新文件：2 个", proc_ok.stdout)
            self.assertEqual(len(list(folder.glob("*.png"))), 4)
            self.assertEqual(p1.read_bytes(), p1_bytes)
            self.assertEqual(p2.read_bytes(), p2_bytes)
            self.assertTrue(np.array_equal(_read_bgr(folder / "牌_01_rot90l.png"), np.rot90(tile_1, k=1)))
            self.assertTrue(np.array_equal(_read_bgr(folder / "牌_02_rot90l.png"), np.rot90(tile_2, k=1)))

            for bad_target in (str(txt), str(folder / "missing.png")):
                proc_bad = subprocess.run(
                    [sys.executable, script, "--rotate-left", bad_target],
                    capture_output=True, text=True, encoding="utf-8", check=False,
                )
                self.assertEqual(proc_bad.returncode, 1, f"Expected exit 1 for {bad_target}")

    def test_recursive_dedup_and_rotate_skip_table_subdir(self) -> None:
        tile_1 = _make_textured_tile(60, 40, seed=71)
        table_img = _make_textured_tile(120, 160, seed=72, accent_bgr=(60, 180, 90))
        with tempfile.TemporaryDirectory() as tmpdir:
            ds_root = Path(tmpdir) / "data_set"
            t1 = _write_png(ds_root / "tile" / "1m" / "a.png", tile_1)
            t2 = ds_root / "tile" / "1m" / "b_dup.png"
            t2.write_bytes(t1.read_bytes())
            tbl1 = _write_png(ds_root / "table" / "frame_01_raw.png", table_img)
            tbl2 = ds_root / "table" / "frame_02_raw.png"
            tbl2.write_bytes(tbl1.read_bytes())

            dedup_summary = dd.plan_dataset_deduplication(ds_root, threshold=960.0, recursive=True, max_workers=1)
            scanned_dedup_folders = {p.folder.resolve() for p in dedup_summary.folder_plans}
            self.assertIn((ds_root / "tile" / "1m").resolve(), scanned_dedup_folders)
            self.assertNotIn((ds_root / "table").resolve(), scanned_dedup_folders)
            self.assertEqual(dedup_summary.all_files_to_delete, [t2])

            rot_plan = dd.plan_rotate_images_left_90(ds_root, recursive=True)
            scanned_rot_folders = {folder.resolve() for folder, _ in rot_plan.folder_image_counts}
            self.assertIn((ds_root / "tile" / "1m").resolve(), scanned_rot_folders)
            self.assertNotIn((ds_root / "table").resolve(), scanned_rot_folders)
            self.assertEqual(set(rot_plan.image_files), {t1, t2})


if __name__ == "__main__":
    unittest.main()
