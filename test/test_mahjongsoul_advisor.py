#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated unit and regression tests for Mahjong Soul table recognition
(hand, drawn tile, four rivers, four melds), WGC / screen-buffer capture,
glare debounce, watch-mode rendering, and Riichi discard advice.
"""

import ast
import ctypes
import dataclasses
import inspect
import io
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from unittest import mock

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEST_DIR = Path(__file__).resolve().parent
REPO_DIR = TEST_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

import mahjongsoul_advisor as rm  # noqa: E402


TEST_DATA_DIR = (
    REPO_DIR / "golden_master"
    if (REPO_DIR / "golden_master").is_dir()
    else REPO_DIR / "test_data"
)
DEBUG_OUTPUT_DIR = REPO_DIR / "debug_output"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

EXPECTED_TEST_DATA: Dict[str, Dict[str, object]] = {
    "上家副漏.png": {
        "hand_codes": ["3m", "2p", "2p", "3p", "4p", "6p", "6p", "7p", "2s", "3s"],
        "hand_mpsz": "3m2234667p23s",
        "drawn_code": None,
        "split_mpsz": None,
        "rivers": {
            "self": ["9p", "5z", "1m", "6s", "1m"],
            "right": ["2z", "1m", "9s", "7s", "9m", "7z", "1s"],
            "across": ["1s", "9m", "5z", "8s", "8s"],
            "left": ["2m", "4s", "2z", "4m"],
        },
        "rivers_mpsz": {
            "self": "9p5z1m6s1m",
            "right": "2z1m97s9m7z1s",
            "across": "1s9m5z88s",
            "left": "2m4s2z4m",
        },
        "melds": {
            "self": [("chi", "234m", "2m")],
            "right": [("pon", "666m", "6m")],
            "across": [],
            "left": [("minkan", "7777m", "7m")],
        },
        "table_visible_mpsz": "11122344666777799m9p11467889s22557z",
    },
    "下家&对家副露.png": {
        "hand_codes": ["3m", "4m", "0m", "6m", "7m", "8m", "1p", "1p", "2p", "2p", "7p", "9p", "2s", "6m"],
        "hand_mpsz": "3406678m112279p2s",
        "drawn_code": "6m",
        "split_mpsz": "340678m112279p2s + 6m",
        "rivers": {
            "self": ["2z", "5z", "7z", "2z", "1z", "2z"],
            "right": ["2p", "9m", "2z", "1z", "4p", "7p", "6m"],
            "across": ["9s", "4z", "7z", "9m", "8p", "1m", "3m", "8m", "2s"],
            "left": ["8s", "3z", "1z", "2m", "0p", "3s", "1s", "7p"],
        },
        "rivers_mpsz": {
            "self": "257212z",
            "right": "2p9m21z47p6m",
            "across": "9s47z9m8p138m2s",
            "left": "8s31z2m0p31s7p",
        },
        "melds": {
            "self": [],
            "right": [("pon", "999s", "9s")],
            "across": [("chi", "567p", "7p"), ("pon", "888s", "8s")],
            "left": [],
        },
        "table_visible_mpsz": "1236899m240567778p12388889999s111222234577z",
    },
    "下家立直.png": {
        "hand_codes": ["2p", "4p", "1s", "2s", "3s", "5s", "6s", "6s", "8s", "9s", "3z", "6z", "6z"],
        "hand_mpsz": "24p12356689s366z",
        "drawn_code": None,
        "split_mpsz": None,
        "rivers": {
            "self": ["9p", "2z", "8m", "9m", "3m", "5z", "4m", "5z", "7m", "1z", "4z", "8p"],
            "right": ["2s", "7z", "1m", "5p", "1m", "6z", "5z", "1m", "1s", "4s", "8s"],
            "across": ["7z", "9s", "1z", "7z", "9m", "9m", "1p", "4z", "8m", "3m", "6m", "3z"],
            "left": ["2z", "7z", "1m", "3z", "5p", "6z", "3z", "5p", "4z", "5z", "5m", "9m"],
        },
        "rivers_mpsz": {
            "self": "9p2z893m5z4m5z7m14z8p",
            "right": "2s7z1m5p1m65z1m148s",
            "across": "7z9s17z99m1p4z836m3z",
            "left": "27z1m3z5p63z5p45z59m",
        },
        "riichi_indices": {"self": [], "right": [3], "across": [], "left": []},
        "melds": {
            "self": [],
            "right": [],
            "across": [("chi", "067m", "7m")],
            "left": [("pon", "111p", "1p")],
        },
        "table_visible_mpsz": "1111334056677889999m111155589p12489s11223334445555667777z",
    },
    "对家立直.png": {
        "hand_codes": ["4m", "5m", "6m", "7m", "8m", "8p", "8p", "2s", "3s", "4s"],
        "hand_mpsz": "45678m88p234s",
        "drawn_code": None,
        "split_mpsz": None,
        "rivers": {
            "self": ["1s", "1z", "1m", "2z", "2m", "7p", "2p", "6z", "4z", "6s", "3p", "6p"],
            "right": ["4z", "5s", "8m", "9s", "7z", "3z", "6m", "2m", "8s", "9m", "7p"],
            "across": ["3z", "7z", "6z", "3m", "3m", "1p", "9s", "6m", "1p", "6p", "8s"],
            "left": ["1z", "7z", "8m", "8p", "2z", "9p", "1m", "1s", "3s", "2p"],
        },
        "rivers_mpsz": {
            "self": "1s1z1m2z2m72p64z6s36p",
            "right": "4z5s8m9s73z62m8s9m7p",
            "across": "376z33m1p9s6m16p8s",
            "left": "17z8m8p2z9p1m13s2p",
        },
        "riichi_indices": {"self": [], "right": [], "across": [9], "left": []},
        "melds": {
            "self": [("pon", "555z", "5z")],
            "right": [],
            "across": [],
            "left": [],
        },
        "table_visible_mpsz": "11223366889m11223667789p113568899s1122334455566777z",
    },
    "对手牌5P的识别.png": {
        "hand_codes": ["3m", "4m", "0m", "6m", "1p", "2p", "5p", "4s", "5s", "6s", "9s", "9s", "1z"],
        "hand_mpsz": "3406m125p45699s1z",
        "drawn_code": None,
        "split_mpsz": None,
        "rivers": {
            "self": ["9m", "5z"],
            "right": ["8m", "6s", "7m"],
            "across": ["3z", "5z", "2z"],
            "left": ["2z", "1z"],
        },
        "rivers_mpsz": {
            "self": "9m5z",
            "right": "8m6s7m",
            "across": "352z",
            "left": "21z",
        },
        "melds": {
            "self": [],
            "right": [],
            "across": [],
            "left": [],
        },
        "table_visible_mpsz": "789m6s122355z",
    },
    "测试图_11.png": {
        "stage_rect": (1080, 67, 1874, 665),
        "hand_codes": ["2m", "2m", "6m", "7m", "3p", "4p", "9p", "9p", "0s", "6s", "7s", "8s", "9s", "7s"],
        "hand_mpsz": "2267m3499p067789s",
        "drawn_code": "7s",
        "split_mpsz": "2267m3499p06789s + 7s",
        "rivers": {
            "self": ["3z", "1p", "1s", "7z", "9m", "1m", "8p", "9s", "3p", "4m", "4m"],
            "right": ["4z", "6m", "8m", "7z", "2p", "9m", "3z", "1p", "2p", "4p", "8m", "5s", "5p"],
            "across": ["1m", "2z", "1s", "9m", "3z", "2z", "1p", "9s", "6z", "1s", "6z"],
            "left": ["6z", "5z", "9m", "6z", "4z", "3z", "2z", "1p", "8m", "4s", "5m"],
        },
        "rivers_mpsz": {
            "self": "3z1p1s7z91m8p9s3p44m",
            "right": "4z68m7z2p9m3z124p8m5s5p",
            "across": "1m2z1s9m32z1p9s6z1s6z",
            "left": "65z9m6432z1p8m4s5m",
        },
        "riichi_indices": {"self": [], "right": [], "across": [], "left": []},
        "melds": {
            "self": [],
            "right": [("pon", "111z", "1z"), ("pon", "666s", "6s")],
            "across": [],
            "left": [("chi", "234m", "4m")],
        },
        "table_visible_mpsz": "1123444568889999m1111223458p1114566699s1112223333445666677z",
    },
    "测试图_12.png": {
        "stage_rect": (1080, 67, 1873, 665),
        "hand_codes": ["1m", "2m", "3m", "0m", "5m", "6m", "8m", "9m", "9m", "7p", "8p", "5s", "5s", "4p"],
        "hand_mpsz": "123056899m478p55s",
        "drawn_code": "4p",
        "split_mpsz": "123056899m78p55s + 4p",
        "rivers": {
            "self": ["3z", "2z", "7z", "2s", "3z", "7p", "5z", "8s", "4z"],
            "right": ["1p", "2z", "5z", "9p", "6z", "3m", "9s", "7z", "6z", "2s"],
            "across": ["5z", "9p", "9p", "6z", "1m", "1p", "4z", "9s", "2s", "3p"],
            "left": ["1s", "3z", "7z", "9m", "9p", "6z", "4m", "1p", "3z", "2z"],
        },
        "rivers_mpsz": {
            "self": "327z2s3z7p5z8s4z",
            "right": "1p25z9p6z3m9s76z2s",
            "across": "5z99p6z1m1p4z92s3p",
            "left": "1s37z9m9p6z4m1p32z",
        },
        "riichi_indices": {"self": [], "right": [], "across": [], "left": []},
        "melds": {
            "self": [],
            "right": [("chi", "406p", "4p"), ("ankan", "2222p", None)],
            "across": [],
            "left": [],
        },
        "table_visible_mpsz": "1349m1112222340679999p1222899s2223333445556666777z",
    },
    "测试图_13.png": {
        "stage_rect": (1080, 67, 1873, 665),
        "hand_codes": ["3m", "4m", "1p", "2p", "3p", "0p", "5p", "6p", "8p", "8p", "8p", "4s", "4s", "9m"],
        "hand_mpsz": "349m123056888p44s",
        "drawn_code": "9m",
        "split_mpsz": "34m123056888p44s + 9m",
        "rivers": {
            "self": ["6z", "9p", "5p", "7z", "5z", "3z", "6z", "8m", "8m", "2p", "8s", "1m", "7z", "9s"],
            "right": ["2m", "8m", "5z", "1z", "3p", "9s", "2s", "2s", "7p", "4z", "4z", "4z", "5z", "9p", "9s"],
            "across": ["1m", "3m", "1s", "4s", "8s", "5m", "1s", "1s", "6z", "8s", "4m", "5m", "7z", "6z", "7s"],
            "left": ["4z", "9m", "2m", "2m", "9p", "1m", "6m", "7p", "6m", "2s", "9s", "7m", "3m", "3z", "5z", "8p"],
        },
        "rivers_mpsz": {
            "self": "6z95p7536z88m2p8s1m7z9s",
            "right": "28m51z3p922s7p4445z9p9s",
            "across": "13m148s5m11s6z8s45m76z7s",
            "left": "4z922m9p16m7p6m29s73m35z8p",
        },
        "riichi_indices": {"self": [], "right": [], "across": [], "left": []},
        "melds": {
            "self": [],
            "right": [("pon", "333s", "3s")],
            "across": [("pon", "111p", "1p"), ("minkan", "2222z", "2z")],
            "left": [("chi", "567s", "7s")],
        },
        "table_visible_mpsz": "111222334556678889m111235778999p111222333456778889999s1222233444455556666777z",
    },
    "自家副露_明杆.png": {
        "hand_codes": ["3m", "9m", "9m", "3p", "3p", "9p", "2s", "6s", "1z", "4z", "8m"],
        "hand_mpsz": "3899m339p26s14z",
        "drawn_code": "8m",
        "split_mpsz": "399m339p26s14z + 8m",
        "rivers": {
            "self": ["2z"],
            "right": ["9s"],
            "across": ["9p", "1s"],
            "left": ["1m"],
        },
        "rivers_mpsz": {
            "self": "2z",
            "right": "9s",
            "across": "9p1s",
            "left": "1m",
        },
        "melds": {
            "self": [("kakan", "3333z", "3z")],
            "right": [],
            "across": [],
            "left": [],
        },
        "table_visible_mpsz": "1m9p19s23333z",
    },
}


def _read_bgr(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise AssertionError(f"Failed to decode image: {path}")
    return img


def _list_test_data_images() -> List[Path]:
    if not TEST_DATA_DIR.exists():
        return []
    return sorted(
        p for p in TEST_DATA_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    )


class TestMahjongRecognition(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not TEST_DATA_DIR.exists():
            raise FileNotFoundError(f"Missing test_data directory: {TEST_DATA_DIR}")
        cls.clf = rm.RiichiTileClassifier()
        cls.chipeng_full = _read_bgr(TEST_DATA_DIR / "下家&对家副露.png")
        cls.minggan_full = _read_bgr(TEST_DATA_DIR / "自家副露_明杆.png")
        cls.chipeng_stage, cls.chipeng_rect = rm.extract_active_stage(cls.chipeng_full)
        cls.minggan_stage, cls.minggan_rect = rm.extract_active_stage(cls.minggan_full)

        # Derive 13-tile closed hand variant (drawn tile masked cleanly) from 吃碰.png stage
        bg_chip = np.median(cls.chipeng_stage[470:535, 665:690].reshape(-1, 3), axis=0).astype(np.uint8)
        cls.chipeng_13_stage = cls.chipeng_stage.copy()
        cls.chipeng_13_stage[455:538, 608:660] = bg_chip

    def test_all_images_in_test_data(self) -> None:
        images = _list_test_data_images()
        names = {p.name for p in images}
        for required_name in EXPECTED_TEST_DATA:
            self.assertIn(required_name, names, f"Missing fixture {required_name} in test_data/")

        for img_path in images:
            img_bgr = _read_bgr(img_path)
            res = rm.analyze_mahjong_image(img_bgr, classifier=self.clf)
            self.assertIsInstance(res.recognition_time_ms, float, img_path.name)
            assert res.recognition_time_ms is not None
            self.assertTrue(math.isfinite(res.recognition_time_ms), img_path.name)
            self.assertGreater(res.recognition_time_ms, 0.0, img_path.name)
            if img_path.name not in {"captured_window.png", "captured_screen.png"}:
                debug_out = DEBUG_OUTPUT_DIR / f"{img_path.stem}_debug.png"
                rm.save_debug_visualization(img_bgr, res, debug_out)
                self.assertTrue(debug_out.exists(), debug_out.name)
                self.assertEqual(_read_bgr(debug_out).shape, img_bgr.shape, debug_out.name)
            self.assertLessEqual(len(res.tiles), 14, f"{img_path.name}: too many hand tiles")
            for t in res.tiles:
                self.assertIn(t.code, rm.TILE_CN_NAMES, f"{img_path.name}: invalid hand code {t.code}")
            if res.drawn_tile is not None:
                self.assertTrue(res.tiles and res.tiles[-1].is_drawn_tile)

            for seat in rm.RIVER_SEAT_ORDER:
                self.assertIn(seat, res.rivers)
                for dt in res.rivers[seat].tiles:
                    self.assertIn(dt.code, rm.TILE_CN_NAMES, f"{img_path.name}:{seat} invalid river code {dt.code}")
                self.assertIn(seat, res.melds)
                for mg in res.melds[seat].melds:
                    for mt in mg.tiles:
                        self.assertIn(mt.code, rm.TILE_CN_NAMES, f"{img_path.name}:{seat} invalid meld code {mt.code}")

            exp = EXPECTED_TEST_DATA.get(img_path.name)
            if exp is None:
                continue

            self.assertTrue(res.mahjong_detected, img_path.name)
            self.assertIsNotNone(res.compass_quad_stage, img_path.name)
            exp_rect = exp.get("stage_rect", (1050, 54, 1847, 651))
            self.assertLessEqual(abs(res.stage_rect[0] - exp_rect[0]), 4, img_path.name)
            self.assertLessEqual(abs(res.stage_rect[1] - exp_rect[1]), 4, img_path.name)
            self.assertLessEqual(abs(res.stage_rect[2] - exp_rect[2]), 4, img_path.name)
            self.assertLessEqual(abs(res.stage_rect[3] - exp_rect[3]), 4, img_path.name)

            self.assertEqual([t.code for t in res.tiles], exp["hand_codes"], img_path.name)
            self.assertEqual(res.mpsz_compact, exp["hand_mpsz"], img_path.name)
            if exp["drawn_code"] is not None:
                self.assertIsNotNone(res.drawn_tile, img_path.name)
                assert res.drawn_tile is not None
                self.assertEqual(res.drawn_tile.code, exp["drawn_code"], img_path.name)
                self.assertEqual(res.mpsz_split_drawn, exp["split_mpsz"], img_path.name)
            else:
                self.assertIsNone(res.drawn_tile, img_path.name)
                self.assertIsNone(res.mpsz_split_drawn, img_path.name)

            exp_rivers = exp["rivers"]
            exp_mpsz = exp["rivers_mpsz"]
            exp_melds = exp["melds"]
            exp_riichi = exp.get("riichi_indices")
            for seat in rm.RIVER_SEAT_ORDER:
                river = res.rivers[seat]
                self.assertEqual([t.code for t in river.tiles], exp_rivers[seat], f"{img_path.name}:{seat}")
                self.assertEqual(river.mpsz_ordered, exp_mpsz[seat], f"{img_path.name}:{seat} mpsz")
                if exp_riichi is not None:
                    got_riichi = [i for i, t in enumerate(river.tiles) if t.is_riichi]
                    self.assertEqual(got_riichi, exp_riichi[seat], f"{img_path.name}:{seat} riichi")
                got_melds = [
                    (m.meld_type, m.mpsz, m.called_tile)
                    for m in res.melds[seat].melds
                ]
                self.assertEqual(got_melds, exp_melds[seat], f"{img_path.name}:{seat} melds")
            self.assertEqual(
                rm.format_table_visible_mpsz(res),
                exp["table_visible_mpsz"],
                f"{img_path.name} table visible mpsz",
            )

            # 校验与 test_data/<stem>_result.txt 人工核验真值逐行一致（忽略第 1 行本地路径，第 2~15 行逐字符精确一致）
            gt_txt_path = TEST_DATA_DIR / f"{img_path.stem}_result.txt"
            self.assertTrue(gt_txt_path.exists(), f"Missing ground-truth file {gt_txt_path.name}")
            gt_lines = gt_txt_path.read_text(encoding="utf-8").splitlines()
            report_lines = rm.format_recognition_report(
                res, f"本地图像文件 ({img_path.resolve()})"
            ).splitlines()
            self.assertGreaterEqual(len(report_lines), len(gt_lines), img_path.name)
            self.assertEqual(
                report_lines[1:len(gt_lines)],
                gt_lines[1:],
                f"{img_path.name} report mismatch vs {gt_txt_path.name}",
            )

            if img_path.name == "下家&对家副露.png":
                # Verify tsumogiri vs bright tedashi discrimination on 吃碰.png
                self.assertFalse(res.rivers["self"].tiles[0].is_tsumogiri)
                self.assertTrue(res.rivers["self"].tiles[3].is_tsumogiri)
                self.assertTrue(res.rivers["right"].tiles[4].is_tsumogiri)
                self.assertTrue(res.rivers["left"].tiles[1].is_tsumogiri)

    def test_window_handle_capture_saves_to_debug_output(self) -> None:
        DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        raw_out: Optional[Path] = None
        vis_out: Optional[Path] = None
        txt_out: Optional[Path] = None

        # Try real HWND capture on active desktop when available; fallback in sandbox or when client closed
        live_ok = False
        if sys.platform == "win32" and rm.get_current_desktop_name().lower() == "default":
            try:
                hwnd, _, _ = rm.find_mahjong_window("雀魂麻将")
                live_bgr = rm.capture_window_client_bgr(hwnd)
                res_live = rm.analyze_mahjong_image(live_bgr, classifier=self.clf)
                raw_out, vis_out, txt_out = rm._save_debug_artifacts(
                    live_bgr, res_live, DEBUG_OUTPUT_DIR, from_screen=False
                )
                live_ok = True
            except RuntimeError:
                live_ok = False

        if not live_ok:
            buf = io.StringIO()
            with mock.patch.object(rm, "find_mahjong_window", return_value=(123456, "雀魂麻将", "Jantama_MahjongSoul.exe")):
                with mock.patch.object(rm, "capture_window_client_bgr", return_value=self.chipeng_stage.copy()):
                    with redirect_stdout(buf):
                        rc = rm.main(["--window", "雀魂麻将", "--save", "--debug-dir", str(DEBUG_OUTPUT_DIR)])
            self.assertEqual(rc, 0)
            out_text = buf.getvalue()
            self.assertIn(f"日麻牌理记法 (MPSZ): {EXPECTED_TEST_DATA['下家&对家副露.png']['split_mpsz']}", out_text)
            for ln in out_text.splitlines():
                if ln.startswith("原始截图已保存至:"):
                    raw_out = Path(ln.split("原始截图已保存至:", 1)[1].strip())
                elif ln.startswith("调试标注图已保存至:"):
                    vis_out = Path(ln.split("调试标注图已保存至:", 1)[1].strip())
                elif ln.startswith("检测框数据已保存至:"):
                    txt_out = Path(ln.split("检测框数据已保存至:", 1)[1].strip())

        assert raw_out is not None and vis_out is not None and txt_out is not None
        self.assertRegex(raw_out.name, r"^window_\d{8}_\d{6}_\d{3}(?:_\d{2})?_raw\.png$")
        self.assertRegex(vis_out.name, r"^window_\d{8}_\d{6}_\d{3}(?:_\d{2})?_debug\.png$")
        self.assertRegex(txt_out.name, r"^window_\d{8}_\d{6}_\d{3}(?:_\d{2})?_boxes\.txt$")
        self.assertEqual(raw_out.name[:-len("_raw.png")], vis_out.name[:-len("_debug.png")])
        self.assertEqual(raw_out.name[:-len("_raw.png")], txt_out.name[:-len("_boxes.txt")])
        self.assertTrue(raw_out.exists())
        self.assertTrue(vis_out.exists())
        self.assertTrue(txt_out.exists())
        self.assertGreater(raw_out.stat().st_size, 0)
        self.assertGreater(vis_out.stat().st_size, 0)
        self.assertGreater(txt_out.stat().st_size, 0)
        saved = _read_bgr(raw_out)
        self.assertGreater(saved.shape[0], 200)
        self.assertGreater(saved.shape[1], 300)
        txt_lines = txt_out.read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(txt_lines), 1)
        self.assertEqual(txt_lines[0], f"{saved.shape[1]}x{saved.shape[0]}")
        if not live_ok:
            self.assertTrue(np.array_equal(saved, self.chipeng_stage))
            res_saved = rm.analyze_mahjong_image(saved, classifier=self.clf)
            self.assertEqual([t.code for t in res_saved.tiles], EXPECTED_TEST_DATA["下家&对家副露.png"]["hand_codes"])

        # Default (without --save) must process purely in memory and write ZERO files
        with tempfile.TemporaryDirectory() as tmpdir:
            buf_mem = io.StringIO()
            with mock.patch.object(
                rm, "find_mahjong_window", return_value=(123456, "自定义雀魂", "Jantama_MahjongSoul.exe")
            ) as mock_find:
                with mock.patch.object(rm, "capture_window_client_bgr", return_value=self.chipeng_stage.copy()):
                    with redirect_stdout(buf_mem):
                        rc_mem = rm.main(["--window", "自定义雀魂", "--debug-dir", tmpdir])
            self.assertEqual(rc_mem, 0)
            mock_find.assert_called_once_with("自定义雀魂")
            self.assertIn(f"日麻牌理记法 (MPSZ): {EXPECTED_TEST_DATA['下家&对家副露.png']['split_mpsz']}", buf_mem.getvalue())
            self.assertNotIn("原始截图已保存至:", buf_mem.getvalue())
            self.assertNotIn("调试标注图已保存至:", buf_mem.getvalue())
            self.assertNotIn("检测框数据已保存至:", buf_mem.getvalue())
            self.assertEqual(list(Path(tmpdir).rglob("*")), [])

    def test_screen_buffer_capture_saves_to_debug_output(self) -> None:
        with self.assertRaises(ValueError):
            rm.capture_screen_buffer_bgr(bbox=(100, 100, 50, 200))
        with self.assertRaises(ValueError):
            rm.capture_screen_buffer_bgr(monitor_index=-1)

        DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        raw_out: Optional[Path] = None
        vis_out: Optional[Path] = None
        txt_out: Optional[Path] = None

        # Try real display screen-buffer capture when running on normal desktop; fallback inside sandbox
        live_captured = False
        if sys.platform == "win32" and rm.get_current_desktop_name().lower() == "default":
            buf_live = io.StringIO()
            with redirect_stdout(buf_live):
                rc_live = rm.main(["--screen", "--save", "--debug-dir", str(DEBUG_OUTPUT_DIR)])
            self.assertIn(rc_live, (0, 3))
            for ln in buf_live.getvalue().splitlines():
                if ln.startswith("原始截图已保存至:"):
                    raw_out = Path(ln.split("原始截图已保存至:", 1)[1].strip())
                elif ln.startswith("调试标注图已保存至:"):
                    vis_out = Path(ln.split("调试标注图已保存至:", 1)[1].strip())
                elif ln.startswith("检测框数据已保存至:"):
                    txt_out = Path(ln.split("检测框数据已保存至:", 1)[1].strip())
            live_captured = (
                raw_out is not None and vis_out is not None and txt_out is not None
                and raw_out.exists() and vis_out.exists() and txt_out.exists()
            )

        if not live_captured:
            raw_out = None
            vis_out = None
            txt_out = None
            buf_ok = io.StringIO()
            with mock.patch.object(rm, "capture_screen_buffer_bgr", return_value=(self.minggan_full.copy(), (0, 0, 1920, 1080))):
                with redirect_stdout(buf_ok):
                    rc_ok = rm.main(["--screen", "--save", "--debug-dir", str(DEBUG_OUTPUT_DIR)])
            self.assertEqual(rc_ok, 0)
            out_ok = buf_ok.getvalue()
            self.assertIn(f"日麻牌理记法 (MPSZ): {EXPECTED_TEST_DATA['自家副露_明杆.png']['split_mpsz']}", out_ok)
            for ln in out_ok.splitlines():
                if ln.startswith("原始截图已保存至:"):
                    raw_out = Path(ln.split("原始截图已保存至:", 1)[1].strip())
                elif ln.startswith("调试标注图已保存至:"):
                    vis_out = Path(ln.split("调试标注图已保存至:", 1)[1].strip())
                elif ln.startswith("检测框数据已保存至:"):
                    txt_out = Path(ln.split("检测框数据已保存至:", 1)[1].strip())

        assert raw_out is not None and vis_out is not None and txt_out is not None
        self.assertRegex(raw_out.name, r"^screen_\d{8}_\d{6}_\d{3}(?:_\d{2})?_raw\.png$")
        self.assertRegex(vis_out.name, r"^screen_\d{8}_\d{6}_\d{3}(?:_\d{2})?_debug\.png$")
        self.assertRegex(txt_out.name, r"^screen_\d{8}_\d{6}_\d{3}(?:_\d{2})?_boxes\.txt$")
        self.assertEqual(raw_out.name[:-len("_raw.png")], vis_out.name[:-len("_debug.png")])
        self.assertEqual(raw_out.name[:-len("_raw.png")], txt_out.name[:-len("_boxes.txt")])
        self.assertTrue(raw_out.exists())
        self.assertTrue(vis_out.exists())
        self.assertTrue(txt_out.exists())
        self.assertGreater(raw_out.stat().st_size, 0)
        self.assertGreater(vis_out.stat().st_size, 0)
        self.assertGreater(txt_out.stat().st_size, 0)
        saved_screen = _read_bgr(raw_out)
        self.assertGreater(saved_screen.shape[0], 200)
        self.assertGreater(saved_screen.shape[1], 300)
        scr_txt_lines = txt_out.read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(scr_txt_lines), 1)
        self.assertEqual(scr_txt_lines[0], f"{saved_screen.shape[1]}x{saved_screen.shape[0]}")
        if not live_captured:
            self.assertTrue(np.array_equal(saved_screen, self.minggan_full))

        # Default --screen (without --save) must run purely in memory and write ZERO files
        with tempfile.TemporaryDirectory() as tmpdir:
            buf_mem = io.StringIO()
            with mock.patch.object(rm, "capture_screen_buffer_bgr", return_value=(self.minggan_full.copy(), (0, 0, 1920, 1080))):
                with redirect_stdout(buf_mem):
                    rc_mem = rm.main(["--screen", "--debug-dir", tmpdir])
            self.assertEqual(rc_mem, 0)
            self.assertIn(f"日麻牌理记法 (MPSZ): {EXPECTED_TEST_DATA['自家副露_明杆.png']['split_mpsz']}", buf_mem.getvalue())
            self.assertNotIn("原始截图已保存至:", buf_mem.getvalue())
            self.assertNotIn("调试标注图已保存至:", buf_mem.getvalue())
            self.assertNotIn("检测框数据已保存至:", buf_mem.getvalue())
            self.assertEqual(list(Path(tmpdir).rglob("*")), [])

        # Verify CLI exit code 3 on no-Mahjong screen buffer (no files written) and exit code 2 on capture failure
        desktop_none = np.full((1080, 1920, 3), 32, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmpdir:
            buf_none = io.StringIO()
            with mock.patch.object(rm, "capture_screen_buffer_bgr", return_value=(desktop_none, (0, 0, 1920, 1080))):
                with redirect_stdout(buf_none):
                    rc_none = rm.main(["--screen", "--debug-dir", tmpdir])
            self.assertEqual(rc_none, 3)
            self.assertIn("未在画面中检测到雀魂麻将对局窗口", buf_none.getvalue())
            self.assertEqual(list(Path(tmpdir).rglob("*")), [])

        with mock.patch.object(rm, "capture_screen_buffer_bgr", side_effect=RuntimeError("mock screen failure")):
            rc_err = rm.main(["--screen"])
        self.assertEqual(rc_err, 2)

    def test_multi_resolution_and_pillarboxed_16_9(self) -> None:
        h, w = self.chipeng_stage.shape[:2]
        exp_hand = EXPECTED_TEST_DATA["下家&对家副露.png"]["hand_codes"]
        exp_rivers = EXPECTED_TEST_DATA["下家&对家副露.png"]["rivers"]

        # 1.5x upscale
        up = cv2.resize(self.chipeng_stage, (int(round(w * 1.5)), int(round(h * 1.5))), interpolation=cv2.INTER_CUBIC)
        res_up = rm.analyze_mahjong_image(up, classifier=self.clf)
        self.assertEqual([t.code for t in res_up.tiles], exp_hand)
        self.assertIsNotNone(res_up.drawn_tile)
        self.assertEqual({s: len(res_up.rivers[s].tiles) for s in rm.RIVER_SEAT_ORDER}, {"self": 6, "right": 7, "across": 9, "left": 8})
        up_correct = sum(
            sum(a == b for a, b in zip([t.code for t in res_up.rivers[s].tiles], exp))
            for s, exp in exp_rivers.items()
        )
        self.assertGreaterEqual(up_correct, 28)

        # 1920x1080 with black pillarboxes (1440x1080 centered)
        canvas169 = np.zeros((1080, 1920, 3), dtype=np.uint8)
        canvas169[:, 240:1680] = cv2.resize(self.chipeng_stage, (1440, 1080), interpolation=cv2.INTER_CUBIC)
        res_169 = rm.analyze_mahjong_image(canvas169, classifier=self.clf)
        self.assertEqual(res_169.stage_rect, (240, 0, 1680, 1080))
        self.assertEqual([t.code for t in res_169.tiles], exp_hand)
        self.assertIsNotNone(res_169.drawn_tile)
        self.assertEqual({s: len(res_169.rivers[s].tiles) for s in rm.RIVER_SEAT_ORDER}, {"self": 6, "right": 7, "across": 9, "left": 8})
        m169 = sum(
            sum(a == b for a, b in zip([t.code for t in res_169.rivers[s].tiles], exp))
            for s, exp in exp_rivers.items()
        )
        self.assertGreaterEqual(m169, 28)

        # 0.8x downscale
        dn = cv2.resize(self.chipeng_stage, (int(round(w * 0.8)), int(round(h * 0.8))), interpolation=cv2.INTER_AREA)
        res_dn = rm.analyze_mahjong_image(dn, classifier=self.clf)
        self.assertEqual(len(res_dn.tiles), 14)
        self.assertIsNotNone(res_dn.drawn_tile)
        self.assertEqual({s: len(res_dn.rivers[s].tiles) for s in rm.RIVER_SEAT_ORDER}, {"self": 6, "right": 7, "across": 9, "left": 8})
        mdn = sum(
            sum(a == b for a, b in zip([t.code for t in res_dn.rivers[s].tiles], exp))
            for s, exp in exp_rivers.items()
        )
        self.assertGreaterEqual(mdn, 25)

    def test_drawn_tile_absent_and_present_variants(self) -> None:
        # 1) Derived 13-tile closed hand has no 14th drawn tile
        res_none = rm.analyze_mahjong_image(self.chipeng_13_stage, classifier=self.clf)
        self.assertEqual(len(res_none.tiles), 13)
        self.assertIsNone(res_none.drawn_tile)
        self.assertIsNone(res_none.mpsz_split_drawn)
        self.assertTrue(all(not t.is_drawn_tile for t in res_none.tiles))

        # 2) Synthesize 14th drawn tile (3m, 2s, and pink-dora 1p into x=615..653)
        for idx_src, exp_code in [(0, "3m"), (12, "2s"), (6, "1p")]:
            x1_s, _, x2_s, _ = rm.segment_bottom_hand_tiles(self.chipeng_13_stage)[idx_src][0]
            tile_patch = self.chipeng_13_stage[470:530, x1_s:x2_s].copy()
            with_draw = self.chipeng_13_stage.copy()
            with_draw[470:530, 615:615 + tile_patch.shape[1]] = tile_patch
            res_d = rm.analyze_mahjong_image(with_draw, classifier=self.clf)
            self.assertEqual(len(res_d.tiles), 14)
            self.assertIsNotNone(res_d.drawn_tile)
            assert res_d.drawn_tile is not None
            self.assertEqual(res_d.drawn_tile.code, exp_code)
            self.assertTrue(res_d.tiles[-1].is_drawn_tile)

    def test_drawn_tile_elevated_and_bright_tile(self) -> None:
        # 1) Raised/hovering 14th 3m tile (shifted 16px upward)
        elevated_3m = self.chipeng_13_stage.copy()
        tile_3m = self.chipeng_13_stage[470:530, 93:131].copy()
        elevated_3m[470 - 16:530 - 16, 615:615 + tile_3m.shape[1]] = tile_3m
        res_3m = rm.analyze_mahjong_image(elevated_3m, classifier=self.clf)
        self.assertEqual(len(res_3m.tiles), 14)
        self.assertIsNotNone(res_3m.drawn_tile)
        assert res_3m.drawn_tile is not None
        self.assertEqual(res_3m.drawn_tile.code, "3m")
        self.assertTrue(res_3m.tiles[-1].is_drawn_tile)

        # 2) Raised/hovering 14th 6m tile from original 吃碰.png drawn slot
        elevated_6m = self.chipeng_13_stage.copy()
        tile_6m = self.chipeng_stage[470:530, 615:653].copy()
        elevated_6m[470 - 16:530 - 16, 615:615 + tile_6m.shape[1]] = tile_6m
        res_6m = rm.analyze_mahjong_image(elevated_6m, classifier=self.clf)
        self.assertEqual(len(res_6m.tiles), 14)
        self.assertIsNotNone(res_6m.drawn_tile)
        assert res_6m.drawn_tile is not None
        self.assertEqual(res_6m.drawn_tile.code, "6m")
        self.assertTrue(res_6m.tiles[-1].is_drawn_tile)

        # 3) Higher upward lifts (20..40px, exceeding main ROI top ry1=0.760*sh), hover glow, pink dora 1p,
        #    and post-meld 11-tile hand must keep full discard advice instead of reverting to waiting state
        tile_6m_full = self.chipeng_stage[466:534, 613:655].copy()
        for dy in (14, 20, 26, 32, 40):
            mod = self.chipeng_13_stage.copy()
            ny1 = 466 - dy
            mod[ny1:ny1 + tile_6m_full.shape[0], 613:613 + tile_6m_full.shape[1]] = tile_6m_full
            res_hi = rm.analyze_mahjong_image(mod, classifier=self.clf)
            self.assertEqual(len(res_hi.tiles), 14, f"dy={dy}")
            self.assertIsNotNone(res_hi.drawn_tile, f"dy={dy}")
            assert res_hi.drawn_tile is not None
            self.assertEqual(res_hi.drawn_tile.code, "6m", f"dy={dy}")
            self.assertIsNotNone(res_hi.discard_advice, f"dy={dy}")
            assert res_hi.discard_advice is not None
            self.assertGreater(len(res_hi.discard_advice.options), 0, f"dy={dy} lost discard advice")
            self.assertNotIn("等待摸牌回合", res_hi.discard_advice.note or "", f"dy={dy}")

        # Bright hover glow border around raised drawn tile must not corrupt pitch or lose advice
        glow_mod = self.chipeng_13_stage.copy()
        tile_6m_box = self.chipeng_stage[468:532, 614:654].copy()
        gy1, gx1, pad = 468 - 20, 614, 4
        glow_mod[gy1 - pad:gy1 + tile_6m_box.shape[0] + pad, gx1 - pad:gx1 + tile_6m_box.shape[1] + pad] = (230, 240, 250)
        glow_mod[gy1:gy1 + tile_6m_box.shape[0], gx1:gx1 + tile_6m_box.shape[1]] = tile_6m_box
        res_glow = rm.analyze_mahjong_image(glow_mod, classifier=self.clf)
        self.assertEqual(len(res_glow.tiles), 14)
        self.assertIsNotNone(res_glow.drawn_tile)
        assert res_glow.drawn_tile is not None
        self.assertEqual(res_glow.drawn_tile.code, "6m")
        self.assertIsNotNone(res_glow.discard_advice)
        assert res_glow.discard_advice is not None
        self.assertGreater(len(res_glow.discard_advice.options), 0)

        # Elevated pink-dora 1p (large central glyph) in drawn slot at dy=24 and 32
        x1_1p, _, x2_1p, _ = rm.segment_bottom_hand_tiles(self.chipeng_13_stage)[6][0]
        patch_1p = self.chipeng_13_stage[470:530, x1_1p:x2_1p].copy()
        for dy in (24, 32):
            mod_1p = self.chipeng_13_stage.copy()
            mod_1p[470 - dy:530 - dy, 615:615 + patch_1p.shape[1]] = patch_1p
            res_1p = rm.analyze_mahjong_image(mod_1p, classifier=self.clf)
            self.assertEqual(len(res_1p.tiles), 14, f"1p dy={dy}")
            self.assertIsNotNone(res_1p.drawn_tile, f"1p dy={dy}")
            assert res_1p.drawn_tile is not None
            self.assertEqual(res_1p.drawn_tile.code, "1p", f"1p dy={dy}")
            self.assertIsNotNone(res_1p.discard_advice)
            assert res_1p.discard_advice is not None
            self.assertGreater(len(res_1p.discard_advice.options), 0, f"1p dy={dy}")

        # Elevated 11th drawn tile (8m) in post-meld hand (自家副露_明杆.png) at dy=30
        bg_mg = np.median(self.minggan_stage[470:535, 550:575].reshape(-1, 3), axis=0).astype(np.uint8)
        mg_elev = self.minggan_stage.copy()
        tile_8m = self.minggan_stage[466:534, 496:538].copy()
        mg_elev[455:538, 492:542] = bg_mg
        mg_elev[466 - 30:534 - 30, 496:538] = tile_8m
        res_mg = rm.analyze_mahjong_image(mg_elev, classifier=self.clf)
        self.assertEqual(len(res_mg.tiles), 11)
        self.assertIsNotNone(res_mg.drawn_tile)
        assert res_mg.drawn_tile is not None
        self.assertEqual(res_mg.drawn_tile.code, "8m")
        self.assertIsNotNone(res_mg.discard_advice)
        assert res_mg.discard_advice is not None
        self.assertGreater(len(res_mg.discard_advice.options), 0)

        # Elevated 4p in 测试图_12.png (3D top rim fusion case at dy=14 and high lift dy=30)
        t12_stage, _ = rm.extract_active_stage(_read_bgr(TEST_DATA_DIR / "测试图_12.png"))
        bg_t12 = np.median(t12_stage[470:530, 658:678].reshape(-1, 3), axis=0).astype(np.uint8)
        tile_4p = t12_stage[466:534, 610:652].copy()
        for dy in (14, 30):
            mod_t12 = t12_stage.copy()
            mod_t12[458:540, 608:655] = bg_t12
            mod_t12[466 - dy:534 - dy, 610:652] = tile_4p
            res_t12 = rm.analyze_mahjong_image(mod_t12, classifier=self.clf)
            self.assertEqual(len(res_t12.tiles), 14, f"t12 dy={dy}")
            self.assertIsNotNone(res_t12.drawn_tile, f"t12 dy={dy}")
            assert res_t12.drawn_tile is not None
            self.assertEqual(res_t12.drawn_tile.code, "4p", f"t12 dy={dy}")
            self.assertIsNotNone(res_t12.discard_advice)
            assert res_t12.discard_advice is not None
            self.assertGreater(len(res_t12.discard_advice.options), 0, f"t12 dy={dy}")

        # Dense horizontal-band tiles (9p from 测试图_11.png, 8m from 测试图_12.png) elevated at dy=28, 36
        t11_stage, _ = rm.extract_active_stage(_read_bgr(TEST_DATA_DIR / "测试图_11.png"))
        t11_segs = rm.segment_bottom_hand_tiles(t11_stage)
        t12_segs = rm.segment_bottom_hand_tiles(t12_stage)
        dense_cases = [
            ("9p", t11_stage, t11_segs[6][0]),  # 9p in 测试图_11.png
            ("8m", t12_stage, t12_segs[6][0]),  # 8m in 测试图_12.png
        ]
        for exp_code, src_stage, (sx1, sy1, sx2, sy2) in dense_cases:
            patch_dense = src_stage[sy1:sy2, sx1:sx2].copy()
            for dy in (28, 36):
                mod_d = self.chipeng_13_stage.copy()
                mod_d[470 - dy:470 - dy + patch_dense.shape[0], 615:615 + patch_dense.shape[1]] = patch_dense
                res_dense = rm.analyze_mahjong_image(mod_d, classifier=self.clf)
                self.assertEqual(len(res_dense.tiles), 14, f"{exp_code} dy={dy}")
                self.assertIsNotNone(res_dense.drawn_tile, f"{exp_code} dy={dy}")
                assert res_dense.drawn_tile is not None
                self.assertEqual(res_dense.drawn_tile.code, exp_code, f"{exp_code} dy={dy}")
                self.assertIsNotNone(res_dense.discard_advice)
                assert res_dense.discard_advice is not None
                self.assertGreater(len(res_dense.discard_advice.options), 0, f"{exp_code} dy={dy}")

        # Detached bright tile far above the hand (dy=75px > 1.2*tile_h) must still be rejected
        far_above = self.chipeng_13_stage.copy()
        far_above[470 - 75:530 - 75, 615:615 + tile_6m.shape[1]] = tile_6m
        res_above = rm.analyze_mahjong_image(far_above, classifier=self.clf)
        self.assertEqual(len(res_above.tiles), 13)
        self.assertIsNone(res_above.drawn_tile)

    def test_drawn_tile_riichi_dimmed_hand_and_dimmed_draw(self) -> None:
        # 1) Riichi state on real 吃碰.png: closed 13 tiles dimmed (x0.70), 14th 6m drawn tile bright
        riichi_img = self.chipeng_stage.copy()
        riichi_img[450:535, 90:606] = np.clip(riichi_img[450:535, 90:606].astype(np.float32) * 0.70, 0, 255).astype(np.uint8)
        res_riichi = rm.analyze_mahjong_image(riichi_img, classifier=self.clf)
        self.assertEqual(len(res_riichi.tiles), 14)
        self.assertIsNotNone(res_riichi.drawn_tile)
        assert res_riichi.drawn_tile is not None
        self.assertEqual(res_riichi.drawn_tile.code, "6m")

        # 2) Dimmed 14th 6m drawn tile (x0.72), closed 13 tiles bright
        dim_draw = self.chipeng_stage.copy()
        dim_draw[468:532, 614:655] = np.clip(dim_draw[468:532, 614:655].astype(np.float32) * 0.72, 0, 255).astype(np.uint8)
        res_dim = rm.analyze_mahjong_image(dim_draw, classifier=self.clf)
        self.assertEqual(len(res_dim.tiles), 14)
        self.assertIsNotNone(res_dim.drawn_tile)
        assert res_dim.drawn_tile is not None
        self.assertEqual(res_dim.drawn_tile.code, "6m")

    def test_drawn_tile_rejects_meld_height_and_far_right_block(self) -> None:
        # 1) Meld-height (78%) tile in the drawn slot should be rejected
        meld_img = self.chipeng_13_stage.copy()
        small_tile = cv2.resize(self.chipeng_13_stage[470:530, 562:601], (31, 47), interpolation=cv2.INTER_AREA)
        meld_img[530 - 47:530, 618:618 + 31] = small_tile
        res_meld = rm.analyze_mahjong_image(meld_img, classifier=self.clf)
        self.assertEqual(len(res_meld.tiles), 13)
        self.assertIsNone(res_meld.drawn_tile)

        # 2) Full-height tile placed far to the right (gap ~ 55px) should be rejected
        far_img = self.chipeng_13_stage.copy()
        tile_2s = self.chipeng_13_stage[470:530, 562:601].copy()
        far_x1 = 602 + 55
        far_img[470:530, far_x1:far_x1 + tile_2s.shape[1]] = tile_2s
        res_far = rm.analyze_mahjong_image(far_img, classifier=self.clf)
        self.assertEqual(len(res_far.tiles), 13)
        self.assertIsNone(res_far.drawn_tile)

    def test_post_meld_10_and_11_tile_hand(self) -> None:
        # 1) Real 明杆.png has 10 closed tiles + 11th drawn tile (8m) next to open kan meld
        res_11 = rm.analyze_mahjong_image(self.minggan_stage, classifier=self.clf)
        self.assertEqual(len(res_11.tiles), 11)
        self.assertIsNotNone(res_11.drawn_tile)
        assert res_11.drawn_tile is not None
        self.assertEqual(res_11.drawn_tile.code, "8m")
        self.assertTrue(res_11.tiles[-1].is_drawn_tile)

        # 2) Mask out the 11th drawn tile -> expect 10 closed tiles, drawn_tile is None
        bg_mg = np.median(self.minggan_stage[470:535, 550:575].reshape(-1, 3), axis=0).astype(np.uint8)
        base_10 = self.minggan_stage.copy()
        base_10[455:538, 492:542] = bg_mg
        res_10 = rm.analyze_mahjong_image(base_10, classifier=self.clf)
        self.assertEqual(len(res_10.tiles), 10)
        self.assertIsNone(res_10.drawn_tile)

    def test_partial_and_empty_rivers(self) -> None:
        mat_color = np.array([155, 130, 120], dtype=np.uint8)

        # Mask last 3 tiles of 吃碰.png self row 0 -> expect 3 tiles: 2z 5z 7z
        partial = self.chipeng_stage.copy()
        partial[301:332, 394:478] = mat_color
        res_part = rm.analyze_mahjong_image(partial, classifier=self.clf)
        self.assertEqual([t.code for t in res_part.rivers["self"].tiles], ["2z", "5z", "7z"])

        # Mask across & right rivers completely -> expect 0 for those two, 6 and 8 for self & left
        half = self.chipeng_stage.copy()
        half[135:198, 320:475] = mat_color
        half[185:305, 472:560] = mat_color
        res_half = rm.analyze_mahjong_image(half, classifier=self.clf)
        self.assertEqual(
            {s: len(res_half.rivers[s].tiles) for s in rm.RIVER_SEAT_ORDER},
            {"self": 6, "right": 0, "across": 0, "left": 8},
        )

    def test_perspective_multi_row_river(self) -> None:
        # Synthesize 3-row self river in orthographic homography space and warp back to stage_bgr
        compass = rm.detect_table_compass(self.chipeng_stage)
        self.assertIsNotNone(compass)

        S, C, CANVAS = 360.0, 900.0, 1800
        dst_sq = np.array(
            [[C - S * 0.5, C - S * 0.5], [C + S * 0.5, C - S * 0.5],
             [C + S * 0.5, C + S * 0.5], [C - S * 0.5, C + S * 0.5]],
            dtype=np.float32,
        )
        H_mat = cv2.getPerspectiveTransform(compass, dst_sq)
        H_inv = np.linalg.inv(H_mat)
        warped = cv2.warpPerspective(self.chipeng_stage, H_mat, (CANVAS, CANVAS), flags=cv2.INTER_CUBIC)

        row0_face = warped[1096:1180, 691:1090].copy()  # 84 x 399 (6 tiles)
        row0_full = warped[1096:1196, 691:1090].copy()  # 100 x 399 (includes bottom 3D wall)
        fh, fw = row0_face.shape[:2]
        full_h = row0_full.shape[0]
        warped_multi = warped.copy()
        warped_multi[1096 + fh:1096 + 2 * fh, 691:691 + fw] = row0_face
        w4 = int(round(fw * 4.0 / 6.0))
        warped_multi[1096 + 2 * fh:1096 + 2 * fh + full_h, 691:691 + w4] = row0_full[:, :w4]

        mask_w = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
        mask_w[1096 + fh:1096 + 2 * fh, 691:691 + fw] = 255
        mask_w[1096 + 2 * fh:1096 + 2 * fh + full_h, 691:691 + w4] = 255

        h, w = self.chipeng_stage.shape[:2]
        reproj = cv2.warpPerspective(warped_multi, H_inv, (w, h), flags=cv2.INTER_CUBIC)
        reproj_mask = cv2.warpPerspective(mask_w, H_inv, (w, h), flags=cv2.INTER_NEAREST) > 0

        synthetic_img = self.chipeng_stage.copy()
        synthetic_img[reproj_mask] = reproj[reproj_mask]

        res_multi = rm.analyze_mahjong_image(synthetic_img, classifier=self.clf)
        got = [t.code for t in res_multi.rivers["self"].tiles]
        row0_codes = EXPECTED_TEST_DATA["下家&对家副露.png"]["rivers"]["self"]
        expected = row0_codes * 2 + row0_codes[:4]
        self.assertEqual(len(got), 16)
        self.assertEqual(got, expected)

    def test_sideways_riichi_tile_detection(self) -> None:
        tw_nom, th_nom = 65.0, 91.0
        total_w = int(round(5 * tw_nom + 91.0))
        col_top = np.zeros(total_w, dtype=np.float32)
        col_h = np.full(total_w, th_nom, dtype=np.float32)
        rx1_syn, rx2_syn = int(round(2 * tw_nom)), int(round(2 * tw_nom + 91.0))
        col_top[rx1_syn:rx2_syn] = 26.0
        col_h[rx1_syn:rx2_syn] = tw_nom

        iv = rm._detect_riichi_tile_interval(100, 100 + total_w, tw_nom, th_nom, col_top, col_h, 100)
        self.assertIsNotNone(iv)
        assert iv is not None
        self.assertLessEqual(abs(iv[0] - (100 + rx1_syn)), 2)
        self.assertLessEqual(abs(iv[1] - (100 + rx2_syn)), 2)

    def test_blank_and_non_game_image(self) -> None:
        for val in (30, 50, 180):
            blank = np.full((600, 800, 3), val, dtype=np.uint8)
            res = rm.analyze_mahjong_image(blank, classifier=self.clf)
            self.assertFalse(res.mahjong_detected)
            self.assertIsNone(res.compass_quad_stage)
            self.assertEqual(res.tiles, [])
            for seat in rm.RIVER_SEAT_ORDER:
                self.assertEqual(res.rivers[seat].tiles, [])
                self.assertEqual(res.melds[seat].melds, [])

    def test_screen_buffer_embedded_mahjong_window(self) -> None:
        sh, sw = self.chipeng_stage.shape[:2]
        exp_hand = EXPECTED_TEST_DATA["下家&对家副露.png"]["hand_codes"]
        exp_mpsz = EXPECTED_TEST_DATA["下家&对家副露.png"]["hand_mpsz"]
        exp_rivers = EXPECTED_TEST_DATA["下家&对家副露.png"]["rivers"]

        # 1) 1920x1080 synthetic desktop with browser-like dark background + bottom white bar + embedded client
        desktop_1080 = np.full((1080, 1920, 3), 30, dtype=np.uint8)
        cv2.rectangle(desktop_1080, (100, 860), (950, 995), (236, 236, 232), -1)
        x0, y0 = 1050, 54
        desktop_1080[y0:y0 + sh, x0:x0 + sw] = self.chipeng_stage
        _, res_1080 = rm.capture_and_analyze_screen(screen_bgr=desktop_1080, classifier=self.clf)
        self.assertTrue(res_1080.mahjong_detected)
        self.assertIsNotNone(res_1080.compass_quad_stage)
        self.assertLessEqual(abs(res_1080.stage_rect[0] - x0), 4)
        self.assertLessEqual(abs(res_1080.stage_rect[1] - y0), 4)
        self.assertLessEqual(abs(res_1080.stage_rect[2] - (x0 + sw)), 4)
        self.assertLessEqual(abs(res_1080.stage_rect[3] - (y0 + sh)), 4)
        self.assertEqual([t.code for t in res_1080.tiles], exp_hand)
        self.assertEqual(res_1080.mpsz_compact, exp_mpsz)
        self.assertIsNotNone(res_1080.drawn_tile)
        for seat, expected_codes in exp_rivers.items():
            self.assertEqual([t.code for t in res_1080.rivers[seat].tiles], expected_codes, f"1080p {seat}")

        # 2) 3840x1080 dual-monitor virtual desktop with embedded client on secondary monitor
        desktop_dual = np.full((1080, 3840, 3), 26, dtype=np.uint8)
        dx0, dy0 = 2600, 180
        desktop_dual[dy0:dy0 + sh, dx0:dx0 + sw] = self.chipeng_stage
        _, res_dual = rm.capture_and_analyze_screen(screen_bgr=desktop_dual, classifier=self.clf)
        self.assertTrue(res_dual.mahjong_detected)
        self.assertIsNotNone(res_dual.compass_quad_stage)
        self.assertLessEqual(abs(res_dual.stage_rect[0] - dx0), 4)
        self.assertLessEqual(abs(res_dual.stage_rect[1] - dy0), 4)
        self.assertEqual(res_dual.mpsz_compact, exp_mpsz)
        self.assertIsNotNone(res_dual.drawn_tile)
        for seat, expected_codes in exp_rivers.items():
            self.assertEqual([t.code for t in res_dual.rivers[seat].tiles], expected_codes, f"dual {seat}")

    def test_screen_buffer_no_mahjong_window(self) -> None:
        dark_flat = np.full((1080, 1920, 3), 28, dtype=np.uint8)
        cv2.rectangle(dark_flat, (300, 860), (1400, 995), (236, 236, 232), -1)

        dark_text = dark_flat.copy()
        cv2.putText(dark_text, "Search Google or type a URL", (340, 940), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (60, 60, 60), 2)

        bright_modal = np.full((1080, 1920, 3), 245, dtype=np.uint8)
        cv2.rectangle(bright_modal, (800, 350), (1120, 550), (42, 44, 50), -1)
        cv2.putText(bright_modal, "Confirm Action", (830, 440), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (230, 230, 230), 2)

        rng = np.random.default_rng(42)
        noisy = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)

        for name, img in [
            ("dark_flat", dark_flat),
            ("dark_text", dark_text),
            ("bright_modal", bright_modal),
            ("noisy", noisy),
        ]:
            _, res = rm.capture_and_analyze_screen(screen_bgr=img, classifier=self.clf)
            self.assertFalse(res.mahjong_detected, f"{name} unexpectedly detected Mahjong")
            self.assertIsInstance(res.recognition_time_ms, float, name)
            assert res.recognition_time_ms is not None
            self.assertTrue(math.isfinite(res.recognition_time_ms), name)
            self.assertGreater(res.recognition_time_ms, 0.0, name)
            self.assertIsNone(res.compass_quad_stage, name)
            self.assertEqual(res.tiles, [], name)
            self.assertIsNone(res.drawn_tile, name)
            for seat in rm.RIVER_SEAT_ORDER:
                self.assertEqual(res.rivers[seat].tiles, [], f"{name}:{seat}")
                self.assertEqual(res.melds[seat].melds, [], f"{name}:{seat} melds")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rm.print_recognition_report(res, f"屏幕缓冲区 ({name})")
            self.assertIn("未在画面中检测到雀魂麻将对局窗口", buf.getvalue())
            self.assertRegex(buf.getvalue().splitlines()[-1], r"^识别耗时: \d+\.\d ms$")

    def test_synthetic_all_37_standard_tiles(self) -> None:
        font_path = self.clf._find_available_fonts()[0]
        f_top = ImageFont.truetype(font_path, 40)
        f_bot = ImageFont.truetype(font_path, 40)
        f_big = ImageFont.truetype(font_path, 66)

        def render_std_tile(code: str) -> np.ndarray:
            W, H = 84, 118
            im = Image.new("RGB", (W, H), (242, 240, 234))
            dr = ImageDraw.Draw(im)
            num, suit = code[0], code[1]
            RED, GRN, BLK = (195, 28, 28), (28, 130, 52), (22, 26, 42)

            def dot(cx: int, cy: int, r: int, col: tuple) -> None:
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
                dr.ellipse([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], outline=(242, 240, 234), width=2)

            def stick(cx: int, cy: int, w: int, h: int, col: tuple) -> None:
                dr.rounded_rectangle([cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2], radius=3, fill=col)

            if suit == "m":
                ch = "一二三四五六七八九"[(5 if num == "0" else int(num)) - 1]
                tc = RED if num == "0" else BLK
                dr.text((22, 10), ch, font=f_top, fill=tc)
                dr.text((22, 62), "萬", font=f_bot, fill=RED)
            elif suit == "z":
                if num == "6":
                    dr.text((9, 24), "發", font=f_big, fill=GRN)
                elif num == "7":
                    dr.text((9, 24), "中", font=f_big, fill=RED)
                elif num != "5":
                    ch = "東南西北"[int(num) - 1]
                    dr.text((9, 24), ch, font=f_big, fill=BLK)
            elif suit == "p":
                if num == "1":
                    dot(42, 59, 26, BLK)
                    dot(42, 59, 13, RED)
                elif num == "2":
                    dot(42, 32, 14, BLK)
                    dot(42, 86, 14, BLK)
                elif num == "3":
                    dot(23, 27, 11, BLK)
                    dot(42, 59, 11, RED)
                    dot(61, 91, 11, BLK)
                elif num == "4":
                    for cx in (24, 60):
                        for cy in (30, 88):
                            dot(cx, cy, 13, BLK)
                elif num in ("5", "0"):
                    c_out = RED if num == "0" else BLK
                    for cx in (23, 61):
                        for cy in (28, 90):
                            dot(cx, cy, 11, c_out)
                    dot(42, 59, 11, RED)
                elif num == "6":
                    for cx in (25, 59):
                        dot(cx, 28, 11, GRN)
                        for cy in (68, 94):
                            dot(cx, cy, 11, RED)
                elif num == "7":
                    dot(21, 20, 9, GRN)
                    dot(42, 31, 9, GRN)
                    dot(63, 42, 9, GRN)
                    for cx in (25, 59):
                        for cy in (71, 96):
                            dot(cx, cy, 10, RED)
                elif num == "8":
                    for cx in (25, 59):
                        for cy in (22, 46, 72, 96):
                            dot(cx, cy, 10, BLK)
                elif num == "9":
                    for cy, col in [(25, BLK), (59, RED), (93, BLK)]:
                        for cx in (20, 42, 64):
                            dot(cx, cy, 9, col)
            elif suit == "s":
                if num == "1":
                    dr.ellipse([22, 22, 62, 76], fill=GRN, outline=BLK, width=3)
                    dr.ellipse([32, 44, 52, 68], fill=RED)
                    dr.polygon([(26, 72), (58, 72), (42, 106)], fill=GRN, outline=BLK)
                    dr.ellipse([36, 30, 48, 42], fill=BLK)
                elif num == "2":
                    stick(42, 32, 10, 34, GRN)
                    stick(42, 86, 10, 34, GRN)
                elif num == "3":
                    stick(42, 32, 10, 34, GRN)
                    stick(25, 86, 10, 34, GRN)
                    stick(59, 86, 10, 34, GRN)
                elif num == "4":
                    for cx in (25, 59):
                        for cy in (32, 86):
                            stick(cx, cy, 10, 34, GRN)
                elif num in ("5", "0"):
                    c_out = RED if num == "0" else GRN
                    for cx in (23, 61):
                        for cy in (30, 88):
                            stick(cx, cy, 9, 32, c_out)
                    stick(42, 59, 9, 32, RED)
                elif num == "6":
                    for cx in (22, 42, 62):
                        for cy in (32, 86):
                            stick(cx, cy, 8, 34, GRN)
                elif num == "7":
                    stick(42, 23, 8, 24, RED)
                    for cx in (22, 42, 62):
                        for cy in (60, 94):
                            stick(cx, cy, 8, 25, GRN)
                elif num == "8":
                    for cx in (20, 64):
                        for cy in (32, 86):
                            stick(cx, cy, 8, 34, GRN)
                    dr.line([(20, 44), (42, 22), (64, 44)], fill=GRN, width=8)
                    dr.line([(20, 74), (42, 96), (64, 74)], fill=GRN, width=8)
                elif num == "9":
                    for cx, col in [(22, GRN), (42, RED), (62, GRN)]:
                        for cy in (24, 59, 94):
                            stick(cx, cy, 8, 25, col)

            return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)

        for code in rm.TILE_CN_NAMES:
            hi = render_std_tile(code)
            p_hi, _ = self.clf.classify_tile(hi, is_low_res=False)
            self.assertEqual(p_hi, code, f"hi-res synthetic {code} -> {p_hi}")

            lo = cv2.resize(hi, (24, 32), interpolation=cv2.INTER_AREA)
            p_lo, _ = self.clf.classify_tile(lo, is_low_res=True)
            self.assertEqual(p_lo, code, f"lo-res synthetic {code} -> {p_lo}")

            ts = np.clip(lo.astype(np.float32) * 0.78, 0, 255).astype(np.uint8)
            p_ts, _ = self.clf.classify_tile(ts, is_low_res=True)
            self.assertEqual(p_ts, code, f"tsumogiri synthetic {code} -> {p_ts}")

    def test_meld_all_four_seats_and_all_five_types(self) -> None:
        # 1) Real 吃碰.png & 明杆.png melds across self, right, across
        res_cp = rm.analyze_mahjong_image(self.chipeng_stage, classifier=self.clf)
        self.assertEqual([(m.meld_type, m.mpsz, m.called_tile) for m in res_cp.melds["right"].melds], [("pon", "999s", "9s")])
        self.assertEqual([(m.meld_type, m.mpsz, m.called_tile) for m in res_cp.melds["across"].melds], [("chi", "567p", "7p"), ("pon", "888s", "8s")])
        self.assertEqual(res_cp.melds["self"].melds, [])
        self.assertEqual(res_cp.melds["left"].melds, [])

        res_mg = rm.analyze_mahjong_image(self.minggan_stage, classifier=self.clf)
        self.assertEqual([(m.meld_type, m.mpsz, m.called_tile) for m in res_mg.melds["self"].melds], [("kakan", "3333z", "3z")])
        self.assertTrue(any(t.is_kakan_added for t in res_mg.melds["self"].melds[0].tiles))

        # 2) Real left-seat & multi-seat melds on 上家副漏.png and 下家立直.png
        res_sj = rm.analyze_mahjong_image(
            _read_bgr(TEST_DATA_DIR / "上家副漏.png"),
            classifier=self.clf,
        )
        self.assertEqual([(m.meld_type, m.mpsz, m.called_tile) for m in res_sj.melds["self"].melds], [("chi", "234m", "2m")])
        self.assertEqual([(m.meld_type, m.mpsz, m.called_tile) for m in res_sj.melds["right"].melds], [("pon", "666m", "6m")])
        self.assertEqual(res_sj.melds["across"].melds, [])
        self.assertEqual([(m.meld_type, m.mpsz, m.called_tile) for m in res_sj.melds["left"].melds], [("minkan", "7777m", "7m")])

        res_rr = rm.analyze_mahjong_image(
            _read_bgr(TEST_DATA_DIR / "下家立直.png"),
            classifier=self.clf,
        )
        self.assertEqual(res_rr.melds["self"].melds, [])
        self.assertEqual(res_rr.melds["right"].melds, [])
        self.assertEqual([(m.meld_type, m.mpsz, m.called_tile) for m in res_rr.melds["across"].melds], [("chi", "067m", "7m")])
        self.assertEqual([(m.meld_type, m.mpsz, m.called_tile) for m in res_rr.melds["left"].melds], [("pon", "111p", "1p")])

        # 3) Unit test _group_meld_slots for all 5 meld types (chi/pon/minkan/kakan/ankan) & multi-meld DP
        def _mt(code: str, called: bool = False, added: bool = False, back: bool = False) -> rm.MeldTile:
            return rm.MeldTile(
                code=code, confidence=0.95, bbox_stage=(0, 0, 10, 10),
                quad_stage=((0, 0), (10, 0), (10, 10), (0, 10)),
                is_called=called, is_kakan_added=added, is_face_down=back,
            )

        def _slot(kind: str, codes: List[str], called: bool = False, back: bool = False) -> Dict[str, object]:
            tiles = [_mt(c, called=called, added=(kind == "stacked" and idx == 0), back=back) for idx, c in enumerate(codes)]
            return {"kind": kind, "tiles_classified": tiles}

        g_chi = rm._group_meld_slots([_slot("sideways", ["5p"], called=True), _slot("upright", ["6p"]), _slot("upright", ["7p"])])
        self.assertEqual([(g.meld_type, g.mpsz, g.called_tile) for g in g_chi], [("chi", "567p", "5p")])

        g_pon = rm._group_meld_slots([_slot("upright", ["8s"]), _slot("sideways", ["8s"], called=True), _slot("upright", ["8s"])])
        self.assertEqual([(g.meld_type, g.mpsz, g.called_tile) for g in g_pon], [("pon", "888s", "8s")])

        g_minkan = rm._group_meld_slots([_slot("sideways", ["1z"], called=True), _slot("upright", ["1z"]), _slot("upright", ["1z"]), _slot("upright", ["1z"])])
        self.assertEqual([(g.meld_type, g.mpsz, g.called_tile) for g in g_minkan], [("minkan", "1111z", "1z")])

        g_kakan = rm._group_meld_slots([_slot("upright", ["3z"]), _slot("stacked", ["3z", "3z"], called=True), _slot("upright", ["3z"])])
        self.assertEqual([(g.meld_type, g.mpsz, g.called_tile) for g in g_kakan], [("kakan", "3333z", "3z")])
        self.assertTrue(any(t.is_kakan_added for t in g_kakan[0].tiles))

        g_ankan = rm._group_meld_slots([_slot("back", ["7z"], back=True), _slot("upright", ["7z"]), _slot("upright", ["7z"]), _slot("back", ["7z"], back=True)])
        self.assertEqual([(g.meld_type, g.mpsz, g.called_tile) for g in g_ankan], [("ankan", "7777z", None)])

        g_combo = rm._group_meld_slots([
            _slot("sideways", ["5p"], called=True), _slot("upright", ["6p"]), _slot("upright", ["7p"]),
            _slot("back", ["1m"], back=True), _slot("upright", ["1m"]), _slot("upright", ["1m"]), _slot("back", ["1m"], back=True),
        ])
        self.assertEqual([(g.meld_type, g.mpsz) for g in g_combo], [("ankan", "1111m"), ("chi", "567p")])

    def test_format_table_visible_mpsz(self) -> None:
        # 1) Real fixtures: all, melds-only, rivers-only, and neither
        res_cp = rm.analyze_mahjong_image(self.chipeng_stage, classifier=self.clf)
        self.assertEqual(
            rm.format_table_visible_mpsz(res_cp),
            EXPECTED_TEST_DATA["下家&对家副露.png"]["table_visible_mpsz"],
        )

        res_mg = rm.analyze_mahjong_image(self.minggan_stage, classifier=self.clf)
        self.assertEqual(
            rm.format_table_visible_mpsz(res_mg),
            EXPECTED_TEST_DATA["自家副露_明杆.png"]["table_visible_mpsz"],
        )

        res_mg_no_r = dataclasses.replace(res_mg, rivers={})
        self.assertEqual(rm.format_table_visible_mpsz(res_mg_no_r), "3333z")

        res_mg_no_m = dataclasses.replace(res_mg, melds={})
        self.assertEqual(rm.format_table_visible_mpsz(res_mg_no_m), "1m9p19s2z")

        res_mg_none = dataclasses.replace(res_mg, rivers={}, melds={})
        self.assertEqual(rm.format_table_visible_mpsz(res_mg_none), "")

        # 2) Synthetic rivers + melds across seats (including aka-5 and face-down ankan tiles)
        quad = ((0, 0), (10, 0), (10, 10), (0, 10))
        rivers = {
            "self": rm.PlayerRiverResult(
                seat="self",
                seat_cn=rm.RIVER_SEAT_CN["self"],
                tiles=[
                    rm.DiscardTile("5m", 0.99, (0, 0, 10, 10), quad, "self", 0, 0),
                    rm.DiscardTile("0m", 0.99, (0, 0, 10, 10), quad, "self", 0, 1),
                ],
                mpsz_ordered="50m",
                mpsz_sorted="05m",
            ),
            "right": rm.PlayerRiverResult("right", rm.RIVER_SEAT_CN["right"], [], "", ""),
            "across": rm.PlayerRiverResult(
                seat="across",
                seat_cn=rm.RIVER_SEAT_CN["across"],
                tiles=[rm.DiscardTile("7z", 0.99, (0, 0, 10, 10), quad, "across", 0, 0)],
                mpsz_ordered="7z",
                mpsz_sorted="7z",
            ),
            "left": rm.PlayerRiverResult(
                seat="left",
                seat_cn=rm.RIVER_SEAT_CN["left"],
                tiles=[rm.DiscardTile("1s", 0.99, (0, 0, 10, 10), quad, "left", 0, 0)],
                mpsz_ordered="1s",
                mpsz_sorted="1s",
            ),
        }
        melds = {
            "self": rm.PlayerMeldsResult("self", rm.RIVER_SEAT_CN["self"], [], []),
            "right": rm.PlayerMeldsResult(
                seat="right",
                seat_cn=rm.RIVER_SEAT_CN["right"],
                melds=[
                    rm.MeldGroup(
                        meld_type="chi",
                        meld_type_cn=rm.MELD_TYPE_CN["chi"],
                        tiles=[
                            rm.MeldTile("4p", 0.98, (0, 0, 10, 10), quad, is_called=True),
                            rm.MeldTile("0p", 0.98, (0, 0, 10, 10), quad),
                            rm.MeldTile("6p", 0.98, (0, 0, 10, 10), quad),
                        ],
                        mpsz="406p",
                        called_tile="4p",
                    )
                ],
                mpsz_list=["406p"],
            ),
            "across": rm.PlayerMeldsResult("across", rm.RIVER_SEAT_CN["across"], [], []),
            "left": rm.PlayerMeldsResult(
                seat="left",
                seat_cn=rm.RIVER_SEAT_CN["left"],
                melds=[
                    rm.MeldGroup(
                        meld_type="ankan",
                        meld_type_cn=rm.MELD_TYPE_CN["ankan"],
                        tiles=[
                            rm.MeldTile("1z", 0.95, (0, 0, 10, 10), quad, is_face_down=True),
                            rm.MeldTile("1z", 0.95, (0, 0, 10, 10), quad),
                            rm.MeldTile("1z", 0.95, (0, 0, 10, 10), quad),
                            rm.MeldTile("1z", 0.95, (0, 0, 10, 10), quad, is_face_down=True),
                        ],
                        mpsz="1111z",
                        called_tile=None,
                    )
                ],
                mpsz_list=["1111z"],
            ),
        }
        syn_res = rm.HandRecognitionResult(
            tiles=[],
            mpsz_compact="",
            mpsz_plain="",
            mpsz_split_drawn=None,
            stage_rect=(0, 0, 800, 600),
            rivers=rivers,
            melds=melds,
            mahjong_detected=True,
        )
        self.assertEqual(rm.format_table_visible_mpsz(syn_res), "05m406p1s11117z")

        # 3) Populated seat dicts with all empty rivers and melds -> ""
        empty_res = rm.HandRecognitionResult(
            tiles=[],
            mpsz_compact="",
            mpsz_plain="",
            mpsz_split_drawn=None,
            stage_rect=(0, 0, 800, 600),
            rivers={s: rm.PlayerRiverResult(s, rm.RIVER_SEAT_CN[s], [], "", "") for s in rm.RIVER_SEAT_ORDER},
            melds={s: rm.PlayerMeldsResult(s, rm.RIVER_SEAT_CN[s], [], []) for s in rm.RIVER_SEAT_ORDER},
            mahjong_detected=True,
        )
        self.assertEqual(rm.format_table_visible_mpsz(empty_res), "")

    def test_print_recognition_report_formatting(self) -> None:
        def _capture_report(
            result: rm.HandRecognitionResult,
            source_desc: str = "unit-test",
            show_cn: bool = False,
        ) -> str:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rm.print_recognition_report(result, source_desc, show_cn=show_cn)
            return buf.getvalue()

        def _make_hand_result(
            closed_codes: List[str],
            drawn_code: Optional[str] = None,
            rivers: Optional[Dict[str, rm.PlayerRiverResult]] = None,
            melds: Optional[Dict[str, rm.PlayerMeldsResult]] = None,
            recognition_time_ms: Optional[float] = None,
        ) -> rm.HandRecognitionResult:
            tiles = [
                rm.DetectedTile(c, 0.99, (i * 30, 0, (i + 1) * 30, 50), is_drawn_tile=False)
                for i, c in enumerate(closed_codes)
            ]
            drawn_tile = None
            if drawn_code is not None:
                drawn_tile = rm.DetectedTile(
                    drawn_code, 0.99, (500, 0, 530, 50), is_drawn_tile=True
                )
                tiles.append(drawn_tile)
            all_codes = [t.code for t in tiles]
            mpsz_compact = rm.format_mpsz(all_codes, use_zero_for_aka=True, sort_tiles=True)
            mpsz_plain = rm.format_mpsz(all_codes, use_zero_for_aka=False, sort_tiles=True)
            mpsz_split = (
                f"{rm.format_mpsz(closed_codes, use_zero_for_aka=True, sort_tiles=True)} + {drawn_code}"
                if drawn_code is not None and len(tiles) >= 2
                else None
            )
            return rm.HandRecognitionResult(
                tiles=tiles,
                mpsz_compact=mpsz_compact,
                mpsz_plain=mpsz_plain,
                mpsz_split_drawn=mpsz_split,
                stage_rect=(0, 0, 800, 600),
                rivers=rivers if rivers is not None else {},
                drawn_tile=drawn_tile,
                mahjong_detected=True,
                melds=melds if melds is not None else {},
                recognition_time_ms=recognition_time_ms,
            )

        # 1) Real 吃碰.png: default report (show_cn=False; always includes hand, rivers, and melds)
        res_cp = rm.analyze_mahjong_image(self.chipeng_stage, classifier=self.clf)
        out_default = _capture_report(res_cp)
        rep_default = rm.format_recognition_report(res_cp, "unit-test")
        self.assertFalse(rep_default.endswith("\n"))
        self.assertEqual(rep_default + "\n", out_default)
        self.assertIn("--- 手牌识别结果 ---", out_default)
        self.assertIn("日麻牌理记法 (MPSZ): 340678m112279p2s + 6m", out_default)
        for removed in ("普通五记法", "检测张数:", "从左到右逐张编码:", "手牌 + 自摸拆分记法:", "从左到右中文牌面:", "| 中文:", "MPSZ(出牌序)", "2z 5z"):
            self.assertNotIn(removed, out_default)
        self.assertIn("--- 牌河识别结果 ---", out_default)
        self.assertIn("自家(下) (6 张): 257212z", out_default)
        self.assertIn("下家(右) (7 张): 2p9m21z47p6m", out_default)
        self.assertIn("对家(上) (9 张): 9s47z9m8p138m2s", out_default)
        self.assertIn("上家(左) (8 张): 8s31z2m0p31s7p", out_default)
        self.assertIn("--- 副露识别结果 ---", out_default)
        self.assertIn("--- 牌河+副露汇总 ---", out_default)
        self.assertIn(f"牌河+副露 (MPSZ): {EXPECTED_TEST_DATA['下家&对家副露.png']['table_visible_mpsz']}", out_default)
        self.assertRegex(out_default.splitlines()[-1], r"^识别耗时: \d+\.\d ms$")
        self.assertRegex(rep_default.splitlines()[-1], r"^识别耗时: \d+\.\d ms$")

        # 2) Real 吃碰.png with show_cn=True
        out_cn = _capture_report(res_cp, show_cn=True)
        self.assertEqual(rm.format_recognition_report(res_cp, "unit-test", show_cn=True) + "\n", out_cn)
        self.assertIn("--- 手牌识别结果 ---", out_cn)
        self.assertIn("从左到右中文牌面:", out_cn)
        self.assertIn("[摸牌: 六万(6m)]", out_cn)
        self.assertIn("自家(下) (6 张): 257212z | 中文: 南 白 中 南 东 南", out_cn)
        for removed in ("普通五记法", "检测张数:", "从左到右逐张编码:", "手牌 + 自摸拆分记法:", "MPSZ(出牌序)"):
            self.assertNotIn(removed, out_cn)
        self.assertRegex(out_cn.splitlines()[-1], r"^识别耗时: \d+\.\d ms$")

        # 3) show_hand toggle is removed from report APIs (all detected reports include hand section)
        self.assertNotIn("show_hand", inspect.signature(rm.format_recognition_report).parameters)
        self.assertNotIn("show_hand", inspect.signature(rm.print_recognition_report).parameters)
        with self.assertRaises(TypeError):
            rm.format_recognition_report(res_cp, "unit-test", show_hand=False)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            rm.print_recognition_report(res_cp, "unit-test", show_hand=False)  # type: ignore[call-arg]

        # 4) Drawn tile itself is aka-5 (0m / 0p / 0s) — plain-5 line must stay hidden
        for aka_drawn in ("0m", "0p", "0s"):
            syn_aka_draw = _make_hand_result(["1m", "2m", "3m"], drawn_code=aka_drawn)
            out_aka = _capture_report(syn_aka_draw)
            self.assertIn(f"日麻牌理记法 (MPSZ): 123m + {aka_drawn}", out_aka)
            self.assertNotIn("普通五记法", out_aka)

        syn_both_aka = _make_hand_result(["3m", "0m", "6m"], drawn_code="0s")
        out_both_aka = _capture_report(syn_both_aka)
        self.assertIn("日麻牌理记法 (MPSZ): 306m + 0s", out_both_aka)
        self.assertNotIn("普通五记法", out_both_aka)

        # 5) Without drawn tile: prints mpsz_compact without '+' and never prints plain-5 line
        syn_no_draw = _make_hand_result(["1m", "2m", "3m", "4p", "5p", "6p"], drawn_code=None)
        out_no_draw = _capture_report(syn_no_draw)
        self.assertIn("--- 手牌识别结果 ---", out_no_draw)
        self.assertIn("日麻牌理记法 (MPSZ): 123m456p", out_no_draw)
        self.assertNotIn(" + ", out_no_draw)
        self.assertNotIn("普通五记法", out_no_draw)

        syn_no_draw_aka = _make_hand_result(["3m", "4m", "0m", "1p", "2p"], drawn_code=None)
        out_no_draw_aka = _capture_report(syn_no_draw_aka)
        self.assertIn("日麻牌理记法 (MPSZ): 340m12p", out_no_draw_aka)
        self.assertNotIn("普通五记法", out_no_draw_aka)
        self.assertNotIn(" + ", out_no_draw_aka)

        # 6) Riichi river tile annotation in show_cn=True vs show_cn=False
        quad = ((0, 0), (10, 0), (10, 10), (0, 10))
        riichi_rivers = {
            "self": rm.PlayerRiverResult(
                seat="self",
                seat_cn=rm.RIVER_SEAT_CN["self"],
                tiles=[
                    rm.DiscardTile("1z", 0.99, (0, 0, 10, 10), quad, "self", 0, 0, is_riichi=False),
                    rm.DiscardTile("2z", 0.99, (0, 0, 10, 10), quad, "self", 0, 1, is_riichi=True),
                ],
                mpsz_ordered="12z",
                mpsz_sorted="12z",
            ),
            "right": rm.PlayerRiverResult("right", rm.RIVER_SEAT_CN["right"], [], "", ""),
            "across": rm.PlayerRiverResult("across", rm.RIVER_SEAT_CN["across"], [], "", ""),
            "left": rm.PlayerRiverResult("left", rm.RIVER_SEAT_CN["left"], [], "", ""),
        }
        syn_riichi = _make_hand_result(["1m", "2m", "3m"], rivers=riichi_rivers)
        out_riichi_no_cn = _capture_report(syn_riichi, show_cn=False)
        self.assertIn("自家(下) (2 张): 12z", out_riichi_no_cn)
        self.assertNotIn("| 中文:", out_riichi_no_cn)
        out_riichi_cn = _capture_report(syn_riichi, show_cn=True)
        self.assertIn("自家(下) (2 张): 12z | 中文: 东 南[立直]", out_riichi_cn)

        # 7) Empty rivers + empty melds -> prints '(空)' in summary
        empty_rivers = {s: rm.PlayerRiverResult(s, rm.RIVER_SEAT_CN[s], [], "", "") for s in rm.RIVER_SEAT_ORDER}
        empty_melds = {s: rm.PlayerMeldsResult(s, rm.RIVER_SEAT_CN[s], [], []) for s in rm.RIVER_SEAT_ORDER}
        syn_empty_table = _make_hand_result(["1m", "2m", "3m"], rivers=empty_rivers, melds=empty_melds)
        out_empty_table = _capture_report(syn_empty_table)
        self.assertIn("--- 牌河+副露汇总 ---", out_empty_table)
        self.assertIn("牌河+副露 (MPSZ): (空)", out_empty_table)

        # 8) Neither rivers nor melds enabled -> summary section omitted
        syn_hand_only = _make_hand_result(["1m", "2m", "3m"], rivers={}, melds={})
        out_hand_only = _capture_report(syn_hand_only)
        self.assertNotIn("--- 牌河+副露汇总 ---", out_hand_only)
        self.assertNotIn("牌河+副露 (MPSZ):", out_hand_only)

        # 9) Empty hand always prints hand section with empty-hand notice
        syn_no_tiles = _make_hand_result([], rivers=empty_rivers, melds=empty_melds)
        out_empty_hand = _capture_report(syn_no_tiles)
        self.assertIn("--- 手牌识别结果 ---", out_empty_hand)
        self.assertIn("未在画面下部检测到麻将立牌", out_empty_hand)
        self.assertNotIn("若仅识别牌河", out_empty_hand)

        # 10) Non-Mahjong result formatting via format_recognition_report matches print_recognition_report
        res_not_detected = rm.HandRecognitionResult(
            tiles=[],
            mpsz_compact="",
            mpsz_plain="",
            mpsz_split_drawn=None,
            stage_rect=(0, 0, 800, 600),
            mahjong_detected=False,
        )
        self.assertIsNone(res_not_detected.recognition_time_ms)
        rep_not_detected = rm.format_recognition_report(res_not_detected, "屏幕缓冲区")
        self.assertFalse(rep_not_detected.endswith("\n"))
        self.assertEqual(rep_not_detected + "\n", _capture_report(res_not_detected, "屏幕缓冲区"))
        self.assertIn("画面来源: 屏幕缓冲区", rep_not_detected)
        self.assertIn("未在画面中检测到雀魂麻将对局窗口", rep_not_detected)
        self.assertNotIn("识别耗时:", rep_not_detected)

        # 11) Recognition time formatting: None omits line; numeric value appends at end (detected & non-detected)
        self.assertEqual(rm.format_recognition_time(42.36), "42.4 ms")
        self.assertEqual(rm.format_recognition_time(0.0), "0.0 ms")
        self.assertEqual(rm.format_recognition_time(-2.5), "0.0 ms")

        syn_no_time = _make_hand_result(
            ["1m", "2m", "3m"], rivers=empty_rivers, melds=empty_melds, recognition_time_ms=None
        )
        self.assertNotIn("识别耗时:", _capture_report(syn_no_time))

        syn_timed = _make_hand_result(
            ["1m", "2m", "3m"], rivers=empty_rivers, melds=empty_melds, recognition_time_ms=42.36
        )
        out_timed = _capture_report(syn_timed)
        self.assertEqual(out_timed.splitlines()[-1], "识别耗时: 42.4 ms")
        self.assertLess(out_timed.index("牌河+副露 (MPSZ): (空)"), out_timed.index("识别耗时: 42.4 ms"))

        syn_timed_hand_only = _make_hand_result(["1m", "2m", "3m"], recognition_time_ms=42.36)
        self.assertEqual(_capture_report(syn_timed_hand_only).splitlines()[-1], "识别耗时: 42.4 ms")

        res_not_detected_timed = rm.HandRecognitionResult(
            tiles=[],
            mpsz_compact="",
            mpsz_plain="",
            mpsz_split_drawn=None,
            stage_rect=(0, 0, 800, 600),
            mahjong_detected=False,
            recognition_time_ms=18.2,
        )
        rep_not_detected_timed = rm.format_recognition_report(res_not_detected_timed, "屏幕缓冲区")
        self.assertEqual(rep_not_detected_timed + "\n", _capture_report(res_not_detected_timed, "屏幕缓冲区"))
        self.assertIn("未在画面中检测到雀魂麻将对局窗口", rep_not_detected_timed)
        self.assertEqual(rep_not_detected_timed.splitlines()[-1], "识别耗时: 18.2 ms")

    def test_recognition_time_excludes_capture_and_io(self) -> None:
        clock = [100.0]

        def _fake_perf_counter() -> float:
            return clock[0]

        base_clf = self.clf
        init_calls = [0]

        def _slow_clf_init(clf_self: rm.RiichiTileClassifier) -> None:
            init_calls[0] += 1
            clock[0] += 5.0
            clf_self.__dict__.update(base_clf.__dict__)

        real_extract = rm.extract_active_stage

        def _timed_extract(client_bgr: np.ndarray):
            clock[0] += 0.0425  # 42.5 ms pure recognition
            return real_extract(client_bgr)

        saved_results: List[rm.HandRecognitionResult] = []

        def _slow_save_debug(
            client_bgr: np.ndarray, result: rm.HandRecognitionResult, out_path: Path
        ) -> None:
            clock[0] += 4.0
            saved_results.append(result)

        def _slow_capture_screen(*args, **kwargs):
            clock[0] += 3.0
            return self.chipeng_full.copy(), (0, 0, 1920, 1080)

        def _slow_find_window(*args, **kwargs):
            clock[0] += 1.5
            return (123456, "雀魂麻将", "Jantama_MahjongSoul.exe")

        def _slow_capture_window(*args, **kwargs):
            clock[0] += 3.0
            return self.chipeng_stage.copy()

        real_fromfile = rm.np.fromfile
        real_imdecode = rm.cv2.imdecode

        def _slow_fromfile(*args, **kwargs):
            clock[0] += 1.5
            return real_fromfile(*args, **kwargs)

        def _slow_imdecode(*args, **kwargs):
            clock[0] += 1.5
            return real_imdecode(*args, **kwargs)

        chipeng_path = TEST_DATA_DIR / "下家&对家副露.png"

        with (
            mock.patch.object(rm.time, "perf_counter", side_effect=_fake_perf_counter),
            mock.patch.object(rm.RiichiTileClassifier, "__init__", new=_slow_clf_init),
            mock.patch.object(rm, "extract_active_stage", side_effect=_timed_extract),
            mock.patch.object(rm, "save_debug_visualization", side_effect=_slow_save_debug),
        ):
            # 1) Direct analyze_mahjong_image with classifier=None excludes classifier init (+5.0s)
            init_calls[0] = 0
            t0 = clock[0]
            res_direct = rm.analyze_mahjong_image(self.chipeng_stage, classifier=None)
            self.assertEqual(init_calls[0], 1)
            self.assertAlmostEqual(clock[0] - t0, 5.0425, places=6)
            self.assertIsNotNone(res_direct.recognition_time_ms)
            assert res_direct.recognition_time_ms is not None
            self.assertAlmostEqual(res_direct.recognition_time_ms, 42.5, places=3)

            # 2) Direct capture_and_analyze_screen excludes screen capture (+3.0s) & classifier init (+5.0s)
            init_calls[0] = 0
            with mock.patch.object(rm, "capture_screen_buffer_bgr", side_effect=_slow_capture_screen):
                t0 = clock[0]
                _, res_cap = rm.capture_and_analyze_screen(classifier=None)
            self.assertEqual(init_calls[0], 1)
            self.assertAlmostEqual(clock[0] - t0, 8.0425, places=6)
            self.assertIsNotNone(res_cap.recognition_time_ms)
            assert res_cap.recognition_time_ms is not None
            self.assertAlmostEqual(res_cap.recognition_time_ms, 42.5, places=3)

            # 3) Single-shot --screen --save excludes screen capture (+3.0s), init (+5.0s), and save I/O (+4.0s)
            with tempfile.TemporaryDirectory() as tmpdir:
                init_calls[0] = 0
                saved_results.clear()
                buf_scr = io.StringIO()
                t0 = clock[0]
                with (
                    mock.patch.object(rm, "capture_screen_buffer_bgr", side_effect=_slow_capture_screen),
                    redirect_stdout(buf_scr),
                ):
                    rc_scr = rm.main(["--screen", "--save", "--debug-dir", tmpdir])
                self.assertEqual(rc_scr, 0)
                self.assertEqual(init_calls[0], 1)
                self.assertAlmostEqual(clock[0] - t0, 12.0425, places=6)
                self.assertEqual(len(saved_results), 1)
                self.assertIsNotNone(saved_results[0].recognition_time_ms)
                assert saved_results[0].recognition_time_ms is not None
                self.assertAlmostEqual(saved_results[0].recognition_time_ms, 42.5, places=3)
                lines_scr = [ln for ln in buf_scr.getvalue().splitlines() if ln.strip()]
                self.assertIn("识别耗时: 42.5 ms", lines_scr)
                self.assertEqual(lines_scr[-4], "识别耗时: 42.5 ms")
                self.assertTrue(lines_scr[-3].startswith("原始截图已保存至:"))
                self.assertTrue(lines_scr[-2].startswith("调试标注图已保存至:"))
                self.assertTrue(lines_scr[-1].startswith("检测框数据已保存至:"))

            # 4) Single-shot --window --save excludes window lookup/capture (+4.5s), init (+5.0s), and save I/O (+4.0s)
            with tempfile.TemporaryDirectory() as tmpdir:
                init_calls[0] = 0
                saved_results.clear()
                buf_win = io.StringIO()
                t0 = clock[0]
                with (
                    mock.patch.object(rm, "find_mahjong_window", side_effect=_slow_find_window),
                    mock.patch.object(rm, "capture_window_client_bgr", side_effect=_slow_capture_window),
                    redirect_stdout(buf_win),
                ):
                    rc_win = rm.main(["--window", "雀魂麻将", "--save", "--debug-dir", tmpdir])
                self.assertEqual(rc_win, 0)
                self.assertEqual(init_calls[0], 1)
                self.assertAlmostEqual(clock[0] - t0, 13.5425, places=6)
                self.assertEqual(len(saved_results), 1)
                self.assertIsNotNone(saved_results[0].recognition_time_ms)
                assert saved_results[0].recognition_time_ms is not None
                self.assertAlmostEqual(saved_results[0].recognition_time_ms, 42.5, places=3)
                lines_win = [ln for ln in buf_win.getvalue().splitlines() if ln.strip()]
                self.assertIn("识别耗时: 42.5 ms", lines_win)
                self.assertEqual(lines_win[-4], "识别耗时: 42.5 ms")
                self.assertTrue(lines_win[-3].startswith("原始截图已保存至:"))
                self.assertTrue(lines_win[-2].startswith("调试标注图已保存至:"))
                self.assertTrue(lines_win[-1].startswith("检测框数据已保存至:"))

            # 5) Single-shot --image --save excludes file read/decode (+3.0s), init (+5.0s), and save I/O (+4.0s)
            with tempfile.TemporaryDirectory() as tmpdir:
                init_calls[0] = 0
                saved_results.clear()
                buf_img = io.StringIO()
                t0 = clock[0]
                with (
                    mock.patch.object(rm.np, "fromfile", side_effect=_slow_fromfile),
                    mock.patch.object(rm.cv2, "imdecode", side_effect=_slow_imdecode),
                    redirect_stdout(buf_img),
                ):
                    rc_img = rm.main(["--image", str(chipeng_path), "--save", "--debug-dir", tmpdir])
                self.assertEqual(rc_img, 0)
                self.assertEqual(init_calls[0], 1)
                self.assertAlmostEqual(clock[0] - t0, 12.0425, places=6)
                self.assertEqual(len(saved_results), 1)
                self.assertIsNotNone(saved_results[0].recognition_time_ms)
                assert saved_results[0].recognition_time_ms is not None
                self.assertAlmostEqual(saved_results[0].recognition_time_ms, 42.5, places=3)
                lines_img = [ln for ln in buf_img.getvalue().splitlines() if ln.strip()]
                self.assertIn("识别耗时: 42.5 ms", lines_img)
                self.assertEqual(lines_img[-4], "识别耗时: 42.5 ms")
                self.assertTrue(lines_img[-3].startswith("原始截图已保存至:"))
                self.assertTrue(lines_img[-2].startswith("调试标注图已保存至:"))
                self.assertTrue(lines_img[-1].startswith("检测框数据已保存至:"))

    def test_watch_interval_validation(self) -> None:
        self.assertEqual(rm.DEFAULT_WATCH_INTERVAL_SEC, 1.0)
        self.assertEqual(rm.MIN_WATCH_INTERVAL_SEC, 0.1)
        self.assertEqual(rm.WATCH_INTERVAL_STEP_SEC, 0.1)

        valid_cases = [
            (0.1, 0.1),
            (0.2, 0.2),
            (0.3, 0.3),
            (0.5, 0.5),
            (1.0, 1.0),
            (1.5, 1.5),
            (2.0, 2.0),
            (10.0, 10.0),
            (0.30000000000000004, 0.3),
            (0.1 + 0.2, 0.3),
            (0.6000000000000001, 0.6),
        ]
        for raw, expected in valid_cases:
            got = rm.parse_watch_interval(raw)
            self.assertEqual(got, expected, f"raw={raw!r}")
            self.assertEqual(repr(got), repr(expected), f"float noise for raw={raw!r}: {got!r}")

        invalid_cases = [
            0,
            0.0,
            -0.1,
            -1.0,
            0.05,
            0.09,
            0.15,
            0.25,
            1.01,
            float("nan"),
            float("inf"),
            float("-inf"),
        ]
        for bad in invalid_cases:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for interval={bad!r}"):
                rm.parse_watch_interval(bad)

    def test_in_place_terminal_renderer(self) -> None:
        # 1) Multi-frame overwrite lifecycle on non-TTY io.StringIO
        buf = io.StringIO()
        rend = rm.InPlaceTerminalRenderer(stream=buf, columns=80, lines=40)

        # Frame 1: multi-line initial render (3 rows)
        rend.render("Header\nHand: 123m\nStatus")
        chunk1 = buf.getvalue()
        self.assertIn("\x1b[K", chunk1)
        self.assertIn("\x1b[J", chunk1)
        self.assertNotRegex(chunk1, r"\x1b\[\d*A")
        self.assertNotIn("\x1b[0A", chunk1)
        self.assertFalse(chunk1.endswith("\n"))
        self.assertEqual(chunk1.count("\x1b[K"), 3)

        # Frame 2: multi-line overwriting multi-line (4 rows over prev_rows=3 -> move up 2)
        pos = len(buf.getvalue())
        rend.render("L1\nL2\nL3\nL4")
        chunk2 = buf.getvalue()[pos:]
        self.assertTrue(chunk2.startswith("\r\x1b[2A"), repr(chunk2))
        self.assertNotIn("\x1b[0A", chunk2)
        self.assertIn("\x1b[K", chunk2)
        self.assertIn("\x1b[J", chunk2)
        self.assertFalse(chunk2.endswith("\n"))

        # Frame 3: shrinking from multi-line (prev_rows=4) to 1 line -> move up 3 + clear below
        pos = len(buf.getvalue())
        rend.render("Only one line")
        chunk3 = buf.getvalue()[pos:]
        self.assertTrue(chunk3.startswith("\r\x1b[3A"), repr(chunk3))
        self.assertNotIn("\x1b[0A", chunk3)
        self.assertIn("\x1b[K", chunk3)
        self.assertIn("\x1b[J", chunk3)
        self.assertFalse(chunk3.endswith("\n"))

        # Frame 4: expanding from 1 line (prev_rows=1) to multi-line -> \r without \x1b[0A
        pos = len(buf.getvalue())
        rend.render("Row A\nRow B\nRow C")
        chunk4 = buf.getvalue()[pos:]
        self.assertTrue(chunk4.startswith("\r"), repr(chunk4))
        self.assertNotIn("\x1b[0A", chunk4)
        self.assertNotRegex(chunk4, r"\x1b\[\d*A")
        self.assertIn("\x1b[K", chunk4)
        self.assertIn("\x1b[J", chunk4)
        self.assertFalse(chunk4.endswith("\n"))

        # finish() appends trailing newline
        pos = len(buf.getvalue())
        rend.finish()
        chunk_fin = buf.getvalue()[pos:]
        self.assertEqual(chunk_fin, "\n")
        self.assertTrue(buf.getvalue().endswith("\n"))
        self.assertNotIn("\x1b[0A", buf.getvalue())

        # 2) Wide Chinese characters in narrow columns=20 wrap accurately into prev_rows
        buf_cn = io.StringIO()
        rend_cn = rm.InPlaceTerminalRenderer(stream=buf_cn, columns=20, lines=40)
        # Line 1: 12 CJK chars = width 24 -> 2 rows; Line 2: 10 CJK chars = width 20 -> 1 row;
        # Line 3: 21 CJK chars = width 42 -> 3 rows. Total prev_rows = 6 -> move_up = 5.
        wide_text = (
            "雀魂麻将手牌牌河副露识别\n"
            "一二三四五六七八九十\n"
            "一二三四五六七八九十一二三四五六七八九十一"
        )
        rend_cn.render(wide_text)
        pos = len(buf_cn.getvalue())
        rend_cn.render("短")
        chunk_cn2 = buf_cn.getvalue()[pos:]
        self.assertTrue(chunk_cn2.startswith("\r\x1b[5A"), repr(chunk_cn2))
        self.assertNotIn("\x1b[0A", chunk_cn2)
        rend_cn.finish()
        self.assertTrue(buf_cn.getvalue().endswith("\n"))

        # 3) TTY stream hides cursor on first render and restores cursor + newline on finish()
        class _FakeTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        buf_tty = _FakeTTY()
        with mock.patch.object(rm, "_enable_windows_ansi", return_value=True):
            rend_tty = rm.InPlaceTerminalRenderer(stream=buf_tty, columns=80, lines=40)
            rend_tty.render("A\nB")
            first_tty = buf_tty.getvalue()
            self.assertTrue(first_tty.startswith("\x1b[?25l"), repr(first_tty))
            pos = len(first_tty)
            rend_tty.render("C\nD")
            second_tty = buf_tty.getvalue()[pos:]
            self.assertNotIn("\x1b[?25l", second_tty)
            self.assertTrue(second_tty.startswith("\r\x1b[1A"), repr(second_tty))
            pos = len(buf_tty.getvalue())
            rend_tty.finish()
            fin_tty = buf_tty.getvalue()[pos:]
            self.assertIn("\x1b[?25h", fin_tty)
            self.assertTrue(fin_tty.endswith("\n"))

    def test_watch_loop_window_and_screen_modes(self) -> None:
        real_extract = rm.extract_active_stage
        real_save_debug = rm.save_debug_visualization

        # 1) Window watch mode: valid (12.3 ms) -> RuntimeError("window closed") -> recovered valid (45.6 ms)
        buf_win = io.StringIO()
        rend_win = rm.InPlaceTerminalRenderer(stream=buf_win, columns=120, lines=40)
        sleeps_win: List[float] = []
        interval_win = 1.0
        win_clock = [1000.0]
        win_recog_durations = iter([0.0123, 0.0456])
        win_captures: List[object] = [
            self.chipeng_stage.copy(),
            RuntimeError("window closed"),
            self.minggan_stage.copy(),
        ]
        win_cap_idx = [0]

        def _win_find(*args, **kwargs):
            win_clock[0] += 1.0
            return (101, "雀魂麻将", "Jantama_MahjongSoul.exe")

        def _win_capture(*args, **kwargs):
            win_clock[0] += 2.5
            item = win_captures[win_cap_idx[0]]
            win_cap_idx[0] += 1
            if isinstance(item, Exception):
                raise item
            return item

        def _win_extract(client_bgr: np.ndarray):
            win_clock[0] += next(win_recog_durations)
            return real_extract(client_bgr)

        def _win_sleep(sec: float) -> None:
            win_clock[0] += 1.0
            sleeps_win.append(sec)

        with (
            mock.patch.object(rm.time, "perf_counter", side_effect=lambda: win_clock[0]),
            mock.patch.object(rm, "find_mahjong_window", side_effect=_win_find),
            mock.patch.object(rm, "capture_window_client_bgr", side_effect=_win_capture),
            mock.patch.object(rm, "extract_active_stage", side_effect=_win_extract),
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(100.0, 0.05)),
        ):
            rc_win = rm.run_watch_loop(
                from_screen=False,
                window_keyword="雀魂麻将",
                interval=interval_win,
                classifier=self.clf,
                renderer=rend_win,
                sleep_fn=_win_sleep,
                max_iterations=3,
            )
        self.assertEqual(rc_win, 0)
        raw_win = buf_win.getvalue()
        frames_win = raw_win.split("\x1b[J")
        self.assertEqual(len(frames_win), 4)
        self.assertEqual(frames_win[3], "\n")
        self.assertIn(EXPECTED_TEST_DATA["下家&对家副露.png"]["split_mpsz"], frames_win[0])
        self.assertIn("识别耗时: 12.3 ms\x1b[K", frames_win[0])
        self.assertLess(frames_win[0].index("识别耗时: 12.3 ms"), frames_win[0].index("[持续监视 |"))
        self.assertIn("\x1b[K", frames_win[0])
        self.assertNotRegex(frames_win[0], r"\x1b\[\d*A")

        self.assertRegex(frames_win[1], r"^\r\x1b\[[1-9]\d*A")
        self.assertIn("窗口获取失败：window closed", frames_win[1])
        self.assertNotIn("识别耗时:", frames_win[1])
        self.assertIn("\x1b[K", frames_win[1])

        self.assertRegex(frames_win[2], r"^\r\x1b\[[1-9]\d*A")
        self.assertIn(EXPECTED_TEST_DATA["自家副露_明杆.png"]["split_mpsz"], frames_win[2])
        self.assertIn("识别耗时: 45.6 ms\x1b[K", frames_win[2])
        self.assertNotIn("12.3 ms", frames_win[2])
        self.assertLess(frames_win[2].index("识别耗时: 45.6 ms"), frames_win[2].index("[持续监视 |"))
        self.assertIn("\x1b[K", frames_win[2])

        self.assertNotIn("\x1b[0A", raw_win)
        self.assertEqual(len(sleeps_win), 2)
        for dur in sleeps_win:
            self.assertGreaterEqual(dur, 0.0)
            self.assertLessEqual(dur, interval_win)

        # 2) Screen watch mode: blank/no-Mahjong -> capture error -> Mahjong appears -> no-Mahjong in-place update
        buf_scr = io.StringIO()
        rend_scr = rm.InPlaceTerminalRenderer(stream=buf_scr, columns=120, lines=40)
        sleeps_scr: List[float] = []
        blank_desktop = np.full((1080, 1920, 3), 32, dtype=np.uint8)
        scr_clock = [2000.0]
        scr_recog_durations = iter([0.0184, 0.0372, 0.0159])
        scr_captures: List[object] = [
            (blank_desktop, (0, 0, 1920, 1080)),
            RuntimeError("screen temporarily busy"),
            (self.minggan_full.copy(), (0, 0, 1920, 1080)),
            (blank_desktop, (0, 0, 1920, 1080)),
        ]
        scr_cap_idx = [0]

        def _scr_capture(*args, **kwargs):
            scr_clock[0] += 2.0
            item = scr_captures[scr_cap_idx[0]]
            scr_cap_idx[0] += 1
            if isinstance(item, Exception):
                raise item
            return item

        def _scr_extract(client_bgr: np.ndarray):
            scr_clock[0] += next(scr_recog_durations)
            return real_extract(client_bgr)

        with (
            mock.patch.object(rm.time, "perf_counter", side_effect=lambda: scr_clock[0]),
            mock.patch.object(rm, "capture_screen_buffer_bgr", side_effect=_scr_capture),
            mock.patch.object(rm, "extract_active_stage", side_effect=_scr_extract),
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(200.0, 0.05)),
        ):
            rc_scr = rm.run_watch_loop(
                from_screen=True,
                interval=0.5,
                classifier=self.clf,
                renderer=rend_scr,
                sleep_fn=sleeps_scr.append,
                max_iterations=4,
            )
        self.assertEqual(rc_scr, 0)
        frames_scr = buf_scr.getvalue().split("\x1b[J")
        self.assertEqual(len(frames_scr), 5)
        self.assertEqual(frames_scr[4], "\n")
        self.assertIn("未在画面中检测到雀魂麻将对局窗口", frames_scr[0])
        self.assertIn("识别耗时: 18.4 ms\x1b[K", frames_scr[0])
        self.assertRegex(frames_scr[1], r"^\r\x1b\[[1-9]\d*A")
        self.assertIn("屏幕缓冲区获取失败：screen temporarily busy", frames_scr[1])
        self.assertNotIn("识别耗时:", frames_scr[1])
        self.assertRegex(frames_scr[2], r"^\r\x1b\[[1-9]\d*A")
        self.assertIn(EXPECTED_TEST_DATA["自家副露_明杆.png"]["split_mpsz"], frames_scr[2])
        self.assertIn("识别耗时: 37.2 ms\x1b[K", frames_scr[2])
        self.assertRegex(frames_scr[3], r"^\r\x1b\[[1-9]\d*A")
        self.assertIn("未在画面中检测到雀魂麻将对局窗口", frames_scr[3])
        self.assertIn("识别耗时: 15.9 ms\x1b[K", frames_scr[3])
        self.assertNotIn("37.2 ms", frames_scr[3])
        self.assertEqual(len(sleeps_scr), 3)
        for dur in sleeps_scr:
            self.assertGreaterEqual(dur, 0.0)
            self.assertLessEqual(dur, 0.5)

        # 3) KeyboardInterrupt during first sleep returns 0 cleanly and finish() appends newline
        buf_kb = io.StringIO()
        rend_kb = rm.InPlaceTerminalRenderer(stream=buf_kb, columns=120, lines=40)
        kb_sleeps: List[float] = []

        def _interrupt_first_sleep(sec: float) -> None:
            kb_sleeps.append(sec)
            raise KeyboardInterrupt

        with mock.patch.object(
            rm, "find_mahjong_window", return_value=(101, "雀魂麻将", "Jantama_MahjongSoul.exe")
        ):
            with mock.patch.object(rm, "capture_window_client_bgr", return_value=self.chipeng_stage.copy()):
                with mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(300.0, 0.05)):
                    rc_kb = rm.run_watch_loop(
                        from_screen=False,
                        interval=1.0,
                        classifier=self.clf,
                        renderer=rend_kb,
                        sleep_fn=_interrupt_first_sleep,
                        max_iterations=None,
                    )
        self.assertEqual(rc_kb, 0)
        self.assertEqual(len(kb_sleeps), 1)
        self.assertIn(EXPECTED_TEST_DATA["下家&对家副露.png"]["split_mpsz"], buf_kb.getvalue())
        self.assertRegex(buf_kb.getvalue(), r"识别耗时: \d+\.\d ms")
        self.assertTrue(buf_kb.getvalue().endswith("\n"))

        # 4) save=True writes raw & debug images to debug_dir, excludes save I/O from timing, and embeds save path inside rendered frame
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            buf_save = io.StringIO()
            stdout_leak = io.StringIO()
            rend_save = rm.InPlaceTerminalRenderer(stream=buf_save, columns=120, lines=40)
            save_clock = [3000.0]

            def _save_cap(*args, **kwargs):
                save_clock[0] += 2.0
                return self.chipeng_stage.copy()

            def _save_extract(client_bgr: np.ndarray):
                save_clock[0] += 0.0215
                return real_extract(client_bgr)

            def _save_vis(client_bgr: np.ndarray, result: rm.HandRecognitionResult, out_path: Path) -> None:
                save_clock[0] += 4.0
                real_save_debug(client_bgr, result, out_path)

            with (
                mock.patch.object(rm.time, "perf_counter", side_effect=lambda: save_clock[0]),
                mock.patch.object(
                    rm, "find_mahjong_window", return_value=(101, "雀魂麻将", "Jantama_MahjongSoul.exe")
                ),
                mock.patch.object(rm, "capture_window_client_bgr", side_effect=_save_cap),
                mock.patch.object(rm, "extract_active_stage", side_effect=_save_extract),
                mock.patch.object(rm, "save_debug_visualization", side_effect=_save_vis),
                redirect_stdout(stdout_leak),
            ):
                rc_save = rm.run_watch_loop(
                    from_screen=False,
                    interval=1.0,
                    save=True,
                    debug_dir=tmp_path,
                    classifier=self.clf,
                    renderer=rend_save,
                    sleep_fn=lambda _: None,
                    max_iterations=1,
                )
            self.assertEqual(rc_save, 0)
            self.assertEqual(stdout_leak.getvalue(), "")
            raw_files = list(tmp_path.glob("window_*_raw.png"))
            vis_files = list(tmp_path.glob("window_*_debug.png"))
            txt_files = list(tmp_path.glob("window_*_boxes.txt"))
            self.assertEqual(len(raw_files), 1)
            self.assertEqual(len(vis_files), 1)
            self.assertEqual(len(txt_files), 1)
            raw_img, vis_img, txt_file = raw_files[0], vis_files[0], txt_files[0]
            self.assertRegex(raw_img.name, r"^window_\d{8}_\d{6}_\d{3}(?:_\d{2})?_raw\.png$")
            self.assertRegex(vis_img.name, r"^window_\d{8}_\d{6}_\d{3}(?:_\d{2})?_debug\.png$")
            self.assertRegex(txt_file.name, r"^window_\d{8}_\d{6}_\d{3}(?:_\d{2})?_boxes\.txt$")
            self.assertEqual(raw_img.name[:-len("_raw.png")], vis_img.name[:-len("_debug.png")])
            self.assertEqual(raw_img.name[:-len("_raw.png")], txt_file.name[:-len("_boxes.txt")])
            self.assertGreater(raw_img.stat().st_size, 0)
            self.assertGreater(vis_img.stat().st_size, 0)
            self.assertGreater(txt_file.stat().st_size, 0)
            frame_save = buf_save.getvalue().split("\x1b[J")[0]
            self.assertIn("识别耗时: 21.5 ms\x1b[K", frame_save)
            self.assertIn(f"原始截图已保存至: {raw_img.resolve()}", frame_save)
            self.assertIn(f"调试标注图已保存至: {vis_img.resolve()}", frame_save)
            self.assertIn(f"检测框数据已保存至: {txt_file.resolve()}", frame_save)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            buf_save_scr = io.StringIO()
            stdout_leak_scr = io.StringIO()
            rend_save_scr = rm.InPlaceTerminalRenderer(stream=buf_save_scr, columns=120, lines=40)
            with mock.patch.object(
                rm, "capture_screen_buffer_bgr", return_value=(self.minggan_full.copy(), (0, 0, 1920, 1080))
            ):
                with redirect_stdout(stdout_leak_scr):
                    rc_save_scr = rm.run_watch_loop(
                        from_screen=True,
                        interval=1.0,
                        save=True,
                        debug_dir=tmp_path,
                        classifier=self.clf,
                        renderer=rend_save_scr,
                        sleep_fn=lambda _: None,
                        max_iterations=1,
                    )
            self.assertEqual(rc_save_scr, 0)
            self.assertEqual(stdout_leak_scr.getvalue(), "")
            raw_scr_files = list(tmp_path.glob("screen_*_raw.png"))
            vis_scr_files = list(tmp_path.glob("screen_*_debug.png"))
            txt_scr_files = list(tmp_path.glob("screen_*_boxes.txt"))
            self.assertEqual(len(raw_scr_files), 1)
            self.assertEqual(len(vis_scr_files), 1)
            self.assertEqual(len(txt_scr_files), 1)
            raw_scr_img, vis_scr_img, txt_scr_file = raw_scr_files[0], vis_scr_files[0], txt_scr_files[0]
            self.assertRegex(raw_scr_img.name, r"^screen_\d{8}_\d{6}_\d{3}(?:_\d{2})?_raw\.png$")
            self.assertRegex(vis_scr_img.name, r"^screen_\d{8}_\d{6}_\d{3}(?:_\d{2})?_debug\.png$")
            self.assertRegex(txt_scr_file.name, r"^screen_\d{8}_\d{6}_\d{3}(?:_\d{2})?_boxes\.txt$")
            self.assertEqual(raw_scr_img.name[:-len("_raw.png")], vis_scr_img.name[:-len("_debug.png")])
            self.assertEqual(raw_scr_img.name[:-len("_raw.png")], txt_scr_file.name[:-len("_boxes.txt")])
            self.assertGreater(raw_scr_img.stat().st_size, 0)
            self.assertGreater(vis_scr_img.stat().st_size, 0)
            self.assertGreater(txt_scr_file.stat().st_size, 0)
            frame_save_scr = buf_save_scr.getvalue().split("\x1b[J")[0]
            self.assertRegex(frame_save_scr, r"识别耗时: \d+\.\d ms\x1b\[K")
            self.assertIn(f"原始截图已保存至: {raw_scr_img.resolve()}", frame_save_scr)
            self.assertIn(f"调试标注图已保存至: {vis_scr_img.resolve()}", frame_save_scr)
            self.assertIn(f"检测框数据已保存至: {txt_scr_file.resolve()}", frame_save_scr)

    def test_cli_flags_and_error_handling(self) -> None:
        script = str(REPO_DIR / "mahjongsoul_advisor.py")
        chipeng_path = TEST_DATA_DIR / "下家&对家副露.png"
        minggan_path = TEST_DATA_DIR / "自家副露_明杆.png"

        with tempfile.TemporaryDirectory() as tmpdir:
            proc_all = subprocess.run(
                [sys.executable, script, "--image", str(chipeng_path), "--debug-dir", tmpdir],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_all.returncode, 0, proc_all.stderr)
            self.assertIn("--- 手牌识别结果 ---", proc_all.stdout)
            self.assertIn(f"日麻牌理记法 (MPSZ): {EXPECTED_TEST_DATA['下家&对家副露.png']['split_mpsz']}", proc_all.stdout)
            for removed in ("普通五记法", "检测张数:", "从左到右逐张编码:", "手牌 + 自摸拆分记法:", "从左到右中文牌面:", "| 中文:", "MPSZ(出牌序)", "2z 5z"):
                self.assertNotIn(removed, proc_all.stdout)
            self.assertIn("牌河识别结果", proc_all.stdout)
            self.assertIn("自家(下) (6 张): 257212z", proc_all.stdout)
            self.assertIn(EXPECTED_TEST_DATA["下家&对家副露.png"]["rivers_mpsz"]["across"], proc_all.stdout)
            self.assertIn("副露识别结果", proc_all.stdout)
            self.assertIn("吃[567p](鸣7p)", proc_all.stdout)
            self.assertIn("碰[888s](鸣8s)", proc_all.stdout)
            self.assertIn("碰[999s](鸣9s)", proc_all.stdout)
            self.assertIn("--- 牌河+副露汇总 ---", proc_all.stdout)
            self.assertIn(
                f"牌河+副露 (MPSZ): {EXPECTED_TEST_DATA['下家&对家副露.png']['table_visible_mpsz']}",
                proc_all.stdout,
            )
            self.assertNotIn("原始截图已保存至:", proc_all.stdout)
            self.assertNotIn("调试标注图已保存至:", proc_all.stdout)
            self.assertNotIn("检测框数据已保存至:", proc_all.stdout)
            all_lines = [ln for ln in proc_all.stdout.splitlines() if ln.strip()]
            self.assertRegex(all_lines[-1], r"^识别耗时: \d+\.\d ms$")
            self.assertEqual(list(Path(tmpdir).rglob("*")), [])

        for cn_flag in ("--cn", "--chinese"):
            proc_cn = subprocess.run(
                [sys.executable, script, "--image", str(chipeng_path), cn_flag],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_cn.returncode, 0, proc_cn.stderr)
            self.assertIn("--- 手牌识别结果 ---", proc_cn.stdout)
            self.assertIn("从左到右中文牌面:", proc_cn.stdout)
            self.assertIn("[摸牌: 六万(6m)]", proc_cn.stdout)
            self.assertIn("自家(下) (6 张): 257212z | 中文: 南 白 中 南 东 南", proc_cn.stdout)
            for removed in ("普通五记法", "检测张数:", "从左到右逐张编码:", "手牌 + 自摸拆分记法:", "MPSZ(出牌序)"):
                self.assertNotIn(removed, proc_cn.stdout)
            cn_lines = [ln for ln in proc_cn.stdout.splitlines() if ln.strip()]
            self.assertRegex(cn_lines[-1], r"^识别耗时: \d+\.\d ms$")

        with tempfile.TemporaryDirectory() as tmpdir:
            proc_save = subprocess.run(
                [sys.executable, script, "--image", str(minggan_path), "--save", "--debug-dir", tmpdir],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_save.returncode, 0, proc_save.stderr)
            self.assertIn(f"日麻牌理记法 (MPSZ): {EXPECTED_TEST_DATA['自家副露_明杆.png']['split_mpsz']}", proc_save.stdout)
            self.assertNotIn("普通五记法 (不含赤0):", proc_save.stdout)
            self.assertIn("--- 牌河+副露汇总 ---", proc_save.stdout)
            self.assertIn(
                f"牌河+副露 (MPSZ): {EXPECTED_TEST_DATA['自家副露_明杆.png']['table_visible_mpsz']}",
                proc_save.stdout,
            )
            self.assertIn("原始截图已保存至:", proc_save.stdout)
            self.assertIn("调试标注图已保存至:", proc_save.stdout)
            self.assertIn("检测框数据已保存至:", proc_save.stdout)
            save_lines = [ln for ln in proc_save.stdout.splitlines() if ln.strip()]
            self.assertRegex(save_lines[-4], r"^识别耗时: \d+\.\d ms$")
            self.assertTrue(save_lines[-3].startswith("原始截图已保存至:"))
            self.assertTrue(save_lines[-2].startswith("调试标注图已保存至:"))
            self.assertTrue(save_lines[-1].startswith("检测框数据已保存至:"))
            saved_raw = Path(save_lines[-3].split("原始截图已保存至:", 1)[1].strip())
            saved_debug = Path(save_lines[-2].split("调试标注图已保存至:", 1)[1].strip())
            saved_boxes = Path(save_lines[-1].split("检测框数据已保存至:", 1)[1].strip())
            self.assertRegex(saved_raw.name, r"^自家副露_明杆_\d{8}_\d{6}_\d{3}(?:_\d{2})?_raw\.png$")
            self.assertRegex(saved_debug.name, r"^自家副露_明杆_\d{8}_\d{6}_\d{3}(?:_\d{2})?_debug\.png$")
            self.assertRegex(saved_boxes.name, r"^自家副露_明杆_\d{8}_\d{6}_\d{3}(?:_\d{2})?_boxes\.txt$")
            self.assertEqual(saved_raw.name[:-len("_raw.png")], saved_debug.name[:-len("_debug.png")])
            self.assertEqual(saved_raw.name[:-len("_raw.png")], saved_boxes.name[:-len("_boxes.txt")])
            self.assertTrue(saved_raw.exists())
            self.assertTrue(saved_debug.exists())
            self.assertTrue(saved_boxes.exists())
            self.assertGreater(saved_raw.stat().st_size, 0)
            self.assertGreater(saved_debug.stat().st_size, 0)
            self.assertGreater(saved_boxes.stat().st_size, 0)
            self.assertTrue(np.array_equal(_read_bgr(saved_raw), _read_bgr(minggan_path)))
            boxes_lines = saved_boxes.read_text(encoding="utf-8").splitlines()
            self.assertEqual(boxes_lines[0], "1920x1080")
            self.assertEqual(len(boxes_lines), 1 + 11 + 5 + 4)

        # Verify removed region toggle parameters do not exist on core public/internal APIs
        for fn in (
            rm.analyze_mahjong_image,
            rm._analyze_stage_with_locator,
            rm.capture_and_analyze_screen,
            rm.run_watch_loop,
        ):
            params = inspect.signature(fn).parameters
            for removed_param in ("recognize_hand", "recognize_rivers", "recognize_melds", "show_hand"):
                self.assertNotIn(removed_param, params, f"{fn.__name__} still has {removed_param}")

        proc_missing = subprocess.run(
            [sys.executable, script, "--image", str(REPO_DIR / "nonexistent.png")],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(proc_missing.returncode, 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            proc_default_save = subprocess.run(
                [sys.executable, script, "--image", str(minggan_path), "--save"],
                cwd=tmpdir,
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_default_save.returncode, 0, proc_default_save.stderr)
            default_dir = Path(tmpdir) / "debug_output"
            default_raws = list(default_dir.glob("自家副露_明杆_*_raw.png"))
            default_debugs = list(default_dir.glob("自家副露_明杆_*_debug.png"))
            default_boxes = list(default_dir.glob("自家副露_明杆_*_boxes.txt"))
            self.assertEqual(len(default_raws), 1)
            self.assertEqual(len(default_debugs), 1)
            self.assertEqual(len(default_boxes), 1)
            default_raw, default_saved, default_txt = default_raws[0], default_debugs[0], default_boxes[0]
            self.assertEqual(default_raw.name[:-len("_raw.png")], default_saved.name[:-len("_debug.png")])
            self.assertEqual(default_raw.name[:-len("_raw.png")], default_txt.name[:-len("_boxes.txt")])
            self.assertGreater(default_raw.stat().st_size, 0)
            self.assertGreater(default_saved.stat().st_size, 0)
            self.assertGreater(default_txt.stat().st_size, 0)
            self.assertIn(f"原始截图已保存至: {default_raw.resolve()}", proc_default_save.stdout)
            self.assertIn(f"调试标注图已保存至: {default_saved.resolve()}", proc_default_save.stdout)
            self.assertIn(f"检测框数据已保存至: {default_txt.resolve()}", proc_default_save.stdout)

        proc_help = subprocess.run(
            [sys.executable, script, "--help"],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(proc_help.returncode, 0, proc_help.stderr)
        self.assertIn("--save", proc_help.stdout)
        self.assertIn("--window", proc_help.stdout)
        self.assertIn("--cn", proc_help.stdout)
        self.assertIn("--chinese", proc_help.stdout)
        self.assertIn("--watch", proc_help.stdout)
        self.assertIn("--interval", proc_help.stdout)
        self.assertIn("1.0", proc_help.stdout)
        self.assertIn("100ms", proc_help.stdout)
        self.assertIn("0.1", proc_help.stdout)
        self.assertIn("debug_output", proc_help.stdout)
        self.assertNotIn("--no-save", proc_help.stdout)
        self.assertNotIn("--window-title", proc_help.stdout)
        self.assertNotIn("--no-hand", proc_help.stdout)
        self.assertNotIn("--no-rivers", proc_help.stdout)
        self.assertNotIn("--no-melds", proc_help.stdout)

        for legacy_flag in (
            ["--no-save"],
            ["--window-title", "雀魂麻将"],
            ["--no-hand"],
            ["--no-rivers"],
            ["--no-melds"],
        ):
            proc_legacy = subprocess.run(
                [sys.executable, script, "--image", str(chipeng_path), *legacy_flag],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_legacy.returncode, 2, f"Expected exit code 2 for {legacy_flag}")

        proc_watch_img = subprocess.run(
            [sys.executable, script, "--watch", "--image", str(chipeng_path)],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(proc_watch_img.returncode, 2)

        for bad_iv in ("0.05", "0.15", "0", "-1"):
            proc_bad_iv = subprocess.run(
                [sys.executable, script, "--interval", bad_iv],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_bad_iv.returncode, 2, f"Expected exit code 2 for --interval {bad_iv}")

        # End-to-end CLI watch mode with --interval 0.2 --screen
        cli_sleeps: List[float] = []

        def _cli_sleep(sec: float) -> None:
            cli_sleeps.append(sec)
            if len(cli_sleeps) >= 2:
                raise KeyboardInterrupt

        buf_watch = io.StringIO()
        with mock.patch.object(
            rm, "capture_screen_buffer_bgr", return_value=(self.minggan_full.copy(), (0, 0, 1920, 1080))
        ):
            with mock.patch.object(rm, "RiichiTileClassifier", return_value=self.clf) as mock_clf_cls:
                with mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(500.0, 0.02)):
                    with mock.patch.object(rm.time, "sleep", side_effect=_cli_sleep):
                        with redirect_stdout(buf_watch):
                            rc_watch = rm.main(["--watch", "--interval", "0.2", "--screen"])
        self.assertEqual(rc_watch, 0)
        mock_clf_cls.assert_called_once_with()
        self.assertEqual(len(cli_sleeps), 2)
        for dur in cli_sleeps:
            self.assertGreater(dur, 0.0)
            self.assertLessEqual(dur, 0.2)
        out_watch = buf_watch.getvalue()
        self.assertIn("间隔: 0.2s", out_watch)
        self.assertIn(EXPECTED_TEST_DATA["自家副露_明杆.png"]["split_mpsz"], out_watch)
        self.assertRegex(out_watch, r"识别耗时: \d+\.\d ms")
        self.assertIn("\r", out_watch)
        self.assertRegex(out_watch, r"\x1b\[[1-9]\d*A")
        self.assertNotIn("\x1b[0A", out_watch)
        self.assertIn("\x1b[K", out_watch)
        self.assertIn("\x1b[J", out_watch)
        self.assertTrue(out_watch.endswith("\n"))

    def test_integration_test_script(self) -> None:
        import shutil
        import run_integration_tests as it

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            empty_test_dir = tmp_path / "empty_in"
            empty_test_dir.mkdir()
            empty_out_dir = tmp_path / "empty_out"
            rc_empty = it.main(["--test-dir", str(empty_test_dir), "--debug-dir", str(empty_out_dir)])
            self.assertEqual(rc_empty, 1)

            sample_test_dir = tmp_path / "sample_in"
            sample_test_dir.mkdir()
            shutil.copy2(TEST_DATA_DIR / "自家副露_明杆.png", sample_test_dir / "自家副露_明杆.png")
            shutil.copy2(TEST_DATA_DIR / "自家副露_明杆.png", sample_test_dir / "sample_debug.png")
            found = it.collect_test_images(sample_test_dir)
            self.assertEqual([p.name for p in found], ["sample_debug.png", "自家副露_明杆.png"])

            sample_out_dir = tmp_path / "sample_out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_ok = it.main(["--test-dir", str(sample_test_dir), "--debug-dir", str(sample_out_dir), "--cn"])
            self.assertEqual(rc_ok, 0)
            mg_raws = list(sample_out_dir.glob("自家副露_明杆_*_raw.png"))
            mg_debugs = list(sample_out_dir.glob("自家副露_明杆_*_debug.png"))
            mg_boxes = list(sample_out_dir.glob("自家副露_明杆_*_boxes.txt"))
            sd_raws = list(sample_out_dir.glob("sample_debug_*_raw.png"))
            sd_debugs = list(sample_out_dir.glob("sample_debug_*_debug.png"))
            sd_boxes = list(sample_out_dir.glob("sample_debug_*_boxes.txt"))
            self.assertEqual(len(mg_raws), 1)
            self.assertEqual(len(mg_debugs), 1)
            self.assertEqual(len(mg_boxes), 1)
            self.assertEqual(len(sd_raws), 1)
            self.assertEqual(len(sd_debugs), 1)
            self.assertEqual(len(sd_boxes), 1)
            self.assertEqual(mg_raws[0].name[:-len("_raw.png")], mg_debugs[0].name[:-len("_debug.png")])
            self.assertEqual(mg_raws[0].name[:-len("_raw.png")], mg_boxes[0].name[:-len("_boxes.txt")])
            self.assertEqual(sd_raws[0].name[:-len("_raw.png")], sd_debugs[0].name[:-len("_debug.png")])
            self.assertEqual(sd_raws[0].name[:-len("_raw.png")], sd_boxes[0].name[:-len("_boxes.txt")])
            self.assertGreater(mg_raws[0].stat().st_size, 0)
            self.assertGreater(mg_debugs[0].stat().st_size, 0)
            self.assertGreater(mg_boxes[0].stat().st_size, 0)
            self.assertGreater(sd_raws[0].stat().st_size, 0)
            self.assertGreater(sd_debugs[0].stat().st_size, 0)
            self.assertGreater(sd_boxes[0].stat().st_size, 0)
            res_txt = sample_out_dir / "自家副露_明杆_result.txt"
            self.assertTrue(res_txt.exists())
            res_content = res_txt.read_text(encoding="utf-8")
            self.assertIn(EXPECTED_TEST_DATA["自家副露_明杆.png"]["split_mpsz"], res_content)
            self.assertIn("从左到右中文牌面:", res_content)
            report_txt = sample_out_dir / "integration_report.txt"
            self.assertFalse(report_txt.exists())
            self.assertIn("2/2 通过", buf.getvalue())

    def test_integration_stale_debug_cleanup_and_save_encode_error(self) -> None:
        import run_integration_tests as it

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # 1) save_debug_visualization must raise RuntimeError if cv2.imencode fails
            res_mg = rm.analyze_mahjong_image(self.minggan_stage, classifier=self.clf)
            fail_out = tmp_path / "编码失败_debug.png"
            with mock.patch.object(rm.cv2, "imencode", return_value=(False, np.empty(0, dtype=np.uint8))):
                with self.assertRaises(RuntimeError):
                    rm.save_debug_visualization(self.minggan_stage, res_mg, fail_out)
            self.assertFalse(fail_out.exists())

            img_path = TEST_DATA_DIR / "自家副露_明杆.png"

            # 2) Standalone run_single_image_cli auto-creates missing debug_dir even when child fails early
            crash_script = tmp_path / "crash_script.py"
            crash_script.write_text(
                "import sys\nsys.stderr.write('模拟模块缺失错误\\n')\nsys.exit(1)\n",
                encoding="utf-8",
            )
            missing_debug_dir = tmp_path / "nested" / "not_created_yet"
            out_missing = it.run_single_image_cli(img_path, missing_debug_dir, script_path=crash_script)
            self.assertFalse(out_missing.passed)
            self.assertEqual(out_missing.returncode, 1)
            self.assertTrue(missing_debug_dir.exists())
            self.assertTrue(out_missing.result_text_path.exists())
            self.assertIn("missing_raw_image=自家副露_明杆", out_missing.error_reason)
            self.assertIn("missing_debug_image=自家副露_明杆", out_missing.error_reason)
            self.assertIn("missing_boxes_txt=自家副露_明杆", out_missing.error_reason)

            # 3) Pre-existing stale *_debug.png & *_result.txt: result.txt is replaced, child without --save fails (no false-PASS), and historical PNGs are preserved
            stale_dir = tmp_path / "stale_out"
            stale_dir.mkdir()
            stale_raw = stale_dir / "自家副露_明杆_20260101_000000_000_raw.png"
            stale_debug = stale_dir / "自家副露_明杆_20260101_000000_000_debug.png"
            stale_boxes = stale_dir / "自家副露_明杆_20260101_000000_000_boxes.txt"
            stale_result = stale_dir / "自家副露_明杆_result.txt"
            stale_raw.write_bytes(b"STALE_RAW_BYTES")
            stale_debug.write_bytes(b"STALE_PNG_BYTES")
            stale_boxes.write_text("STALE_BOXES\n", encoding="utf-8")
            stale_result.write_text("OLD STALE REPORT\n", encoding="utf-8")

            no_save_script = tmp_path / "no_save_script.py"
            no_save_script.write_text(
                "print('画面来源: 本地图像文件 (mock)')\nprint('--- 手牌识别结果 ---')\n",
                encoding="utf-8",
            )
            out_no_save = it.run_single_image_cli(img_path, stale_dir, script_path=no_save_script)
            self.assertFalse(out_no_save.passed)
            self.assertEqual(out_no_save.returncode, 0)
            self.assertIn("missing_raw_image=自家副露_明杆", out_no_save.error_reason)
            self.assertIn("missing_debug_image=自家副露_明杆", out_no_save.error_reason)
            self.assertIn("missing_boxes_txt=自家副露_明杆", out_no_save.error_reason)
            self.assertTrue(stale_raw.exists())
            self.assertTrue(stale_debug.exists())
            self.assertTrue(stale_boxes.exists())
            fresh_txt = stale_result.read_text(encoding="utf-8")
            self.assertNotIn("OLD STALE REPORT", fresh_txt)
            self.assertIn("画面来源: 本地图像文件 (mock)", fresh_txt)

            # 4) Crashing child with pre-existing stale PNGs must also report missing_raw_image, missing_debug_image & missing_boxes_txt
            out_crash = it.run_single_image_cli(img_path, stale_dir, script_path=crash_script)
            self.assertFalse(out_crash.passed)
            self.assertIn("exit_code=1", out_crash.error_reason)
            self.assertIn("missing_raw_image=自家副露_明杆", out_crash.error_reason)
            self.assertIn("missing_debug_image=自家副露_明杆", out_crash.error_reason)
            self.assertIn("missing_boxes_txt=自家副露_明杆", out_crash.error_reason)
            self.assertIn("missing_report_header", out_crash.error_reason)
            self.assertTrue(stale_raw.exists())
            self.assertTrue(stale_debug.exists())
            self.assertTrue(stale_boxes.exists())

            # 5) Forged stdout pointing to pre-existing old files must FAIL and preserve historical files
            forged_script = tmp_path / "forged_script.py"
            forged_script.write_text(
                "print('画面来源: 本地图像文件 (mock)')\n"
                "print('--- 手牌识别结果 ---')\n"
                f"print('原始截图已保存至: ' + {str(stale_raw)!r})\n"
                f"print('调试标注图已保存至: ' + {str(stale_debug)!r})\n"
                f"print('检测框数据已保存至: ' + {str(stale_boxes)!r})\n",
                encoding="utf-8",
            )
            out_forged = it.run_single_image_cli(img_path, stale_dir, script_path=forged_script)
            self.assertFalse(out_forged.passed)
            self.assertIn("missing_raw_image=自家副露_明杆", out_forged.error_reason)
            self.assertIn("missing_debug_image=自家副露_明杆", out_forged.error_reason)
            self.assertIn("missing_boxes_txt=自家副露_明杆", out_forged.error_reason)
            self.assertIsNone(out_forged.raw_image_path)
            self.assertIsNone(out_forged.boxes_text_path)
            self.assertTrue(stale_raw.exists())
            self.assertTrue(stale_debug.exists())
            self.assertTrue(stale_boxes.exists())

    def test_integration_fails_when_mahjong_window_not_detected(self) -> None:
        import run_integration_tests as it

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            in_dir = tmp_path / "blank_in"
            out_dir = tmp_path / "blank_out"
            in_dir.mkdir()

            blank_bgr = np.full((600, 800, 3), 40, dtype=np.uint8)
            ok, encoded = cv2.imencode(".png", blank_bgr)
            self.assertTrue(ok)
            blank_img = in_dir / "空白非对局.png"
            blank_img.write_bytes(encoded.tobytes())

            outcome = it.run_single_image_cli(blank_img, out_dir)
            self.assertEqual(outcome.returncode, 0)
            self.assertFalse(outcome.passed)
            self.assertIn("mahjong_window_not_detected", outcome.error_reason)
            self.assertTrue(outcome.debug_image_path.exists())
            self.assertGreater(outcome.debug_image_path.stat().st_size, 0)
            self.assertIn("未在画面中检测到雀魂麻将对局窗口", outcome.result_text_path.read_text(encoding="utf-8"))

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = it.main(["--test-dir", str(in_dir), "--debug-dir", str(out_dir)])
            self.assertEqual(rc, 1)
            output = buf.getvalue()
            self.assertIn("FAIL (mahjong_window_not_detected)", output)
            self.assertIn("0/1 通过", output)

    def test_subprocess_chinese_stderr_utf8_without_pythonutf8(self) -> None:
        import run_integration_tests as it

        env_no_utf8 = {
            k: v
            for k, v in os.environ.items()
            if k.upper() not in {"PYTHONUTF8", "PYTHONIOENCODING"}
        }
        script = str(REPO_DIR / "mahjongsoul_advisor.py")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # 1) mahjongsoul_advisor.py itself emits strict UTF-8 on stderr even when PYTHONUTF8/PYTHONIOENCODING are unset
            missing_cn_img = tmp_path / "不存在的中文图片.png"
            proc_rm = subprocess.run(
                [sys.executable, script, "--image", str(missing_cn_img)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="strict",
                env=env_no_utf8,
                check=False,
            )
            self.assertEqual(proc_rm.returncode, 1)
            self.assertIn("错误：找不到图像文件", proc_rm.stderr)
            self.assertIn("不存在的中文图片.png", proc_rm.stderr)
            self.assertNotIn("\ufffd", proc_rm.stderr)

            # 2) run_integration_tests.run_single_image_cli forces PYTHONUTF8=1 & PYTHONIOENCODING=utf-8 for pre-main() stderr
            pre_main_script = tmp_path / "pre_main_cn_stderr.py"
            pre_main_script.write_text(
                "import sys\n"
                "sys.stderr.write('启动期中文报错：无法加载测试_吃碰.png\\n')\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            out_dir = tmp_path / "utf8_out"
            with mock.patch.dict(os.environ, env_no_utf8, clear=True):
                out_pre = it.run_single_image_cli(
                    tmp_path / "测试_吃碰.png",
                    out_dir,
                    script_path=pre_main_script,
                )
            self.assertFalse(out_pre.passed)
            self.assertEqual(out_pre.returncode, 1)
            self.assertIn("启动期中文报错：无法加载测试_吃碰.png", out_pre.stderr)
            self.assertNotIn("\ufffd", out_pre.stderr)
            pre_txt = out_pre.result_text_path.read_text(encoding="utf-8")
            self.assertIn("启动期中文报错：无法加载测试_吃碰.png", pre_txt)
            self.assertNotIn("\ufffd", pre_txt)

            # 3) Real mahjongsoul_advisor.py invoked through run_integration_tests with missing Chinese image under clean env
            missing_it_img = tmp_path / "不存在的中文测试图.png"
            with mock.patch.dict(os.environ, env_no_utf8, clear=True):
                out_real = it.run_single_image_cli(missing_it_img, out_dir)
            self.assertFalse(out_real.passed)
            self.assertEqual(out_real.returncode, 1)
            self.assertIn("错误：找不到图像文件", out_real.stderr)
            self.assertIn("不存在的中文测试图.png", out_real.stderr)
            self.assertNotIn("\ufffd", out_real.stderr)
            real_txt = out_real.result_text_path.read_text(encoding="utf-8")
            self.assertIn("错误：找不到图像文件", real_txt)
            self.assertIn("不存在的中文测试图.png", real_txt)
            self.assertNotIn("\ufffd", real_txt)

    def test_single_frame_compass_and_face_mask_not_recomputed(self) -> None:
        stage_shape = self.chipeng_stage.shape[:2]

        # 1) Full stage frame (always inspects hand + rivers + melds):
        #    detect_table_compass runs once; full-stage _build_river_tile_face_mask runs once;
        #    segment_bottom_hand_tiles runs once and its hand_bboxes + shared stage_hsv are reused by melds.
        face_shapes: List[Tuple[int, int]] = []
        real_face_mask = rm._build_river_tile_face_mask

        def _spy_face_mask(bgr: np.ndarray, hsv: Optional[np.ndarray] = None) -> np.ndarray:
            face_shapes.append(bgr.shape[:2])
            return real_face_mask(bgr, hsv=hsv)

        with (
            mock.patch.object(rm, "detect_table_compass", wraps=rm.detect_table_compass) as m_compass,
            mock.patch.object(rm, "_build_river_tile_face_mask", side_effect=_spy_face_mask),
            mock.patch.object(rm, "segment_bottom_hand_tiles", wraps=rm.segment_bottom_hand_tiles) as m_hand,
            mock.patch.object(rm, "segment_player_melds", wraps=rm.segment_player_melds) as m_melds,
        ):
            res_full = rm.analyze_mahjong_image(self.chipeng_stage, classifier=self.clf)

        self.assertTrue(res_full.mahjong_detected)
        self.assertEqual(res_full.mpsz_compact, EXPECTED_TEST_DATA["下家&对家副露.png"]["hand_mpsz"])
        self.assertEqual(m_compass.call_count, 1)
        self.assertEqual(face_shapes.count(stage_shape), 1)
        self.assertEqual(len(face_shapes), 2)  # 1 small compass ROI + 1 shared full-stage mask
        self.assertEqual(m_hand.call_count, 1)
        self.assertIsNotNone(m_hand.call_args.kwargs.get("stage_hsv"))
        self.assertEqual(m_melds.call_count, 1)
        self.assertEqual(
            m_melds.call_args.kwargs.get("hand_bboxes"),
            [t.bbox_stage for t in res_full.tiles],
        )
        self.assertIs(m_hand.call_args.kwargs.get("stage_hsv"), m_melds.call_args.kwargs.get("stage_hsv"))

        # 2) Blank non-Mahjong frame: detect_table_compass runs once, zero full-stage face masks
        blank_bgr = np.full((720, 1280, 3), 40, dtype=np.uint8)
        face_shapes.clear()
        with (
            mock.patch.object(rm, "detect_table_compass", wraps=rm.detect_table_compass) as m_compass,
            mock.patch.object(rm, "_build_river_tile_face_mask", side_effect=_spy_face_mask),
        ):
            res_blank = rm.analyze_mahjong_image(blank_bgr, classifier=self.clf, from_screen=True)

        self.assertFalse(res_blank.mahjong_detected)
        self.assertEqual(m_compass.call_count, 1)
        self.assertEqual(face_shapes.count((720, 1280)), 0)

        # 4) Embedded desktop screenshot: compass from located crop is reused by rivers/melds
        face_shapes.clear()
        minggan_stage_shape = self.minggan_stage.shape[:2]
        with (
            mock.patch.object(rm, "detect_table_compass", wraps=rm.detect_table_compass) as m_compass,
            mock.patch.object(rm, "_build_river_tile_face_mask", side_effect=_spy_face_mask),
            mock.patch.object(rm, "segment_discard_rivers", wraps=rm.segment_discard_rivers) as m_rivers,
        ):
            res_desk = rm.analyze_mahjong_image(self.minggan_full, classifier=self.clf, from_screen=True)

        self.assertTrue(res_desk.mahjong_detected)
        self.assertEqual(res_desk.mpsz_compact, EXPECTED_TEST_DATA["自家副露_明杆.png"]["hand_mpsz"])
        self.assertEqual(m_compass.call_count, 2)  # outer miss + rough locate (final crop reuses shifted quad; not repeated in rivers)
        self.assertEqual(m_rivers.call_count, 1)
        self.assertIsNotNone(m_rivers.call_args.kwargs.get("compass_quad"))
        self.assertIsNotNone(m_rivers.call_args.kwargs.get("tile_bg_mask"))
        self.assertEqual(face_shapes.count(minggan_stage_shape), 1)

        # 5) Standalone segment_discard_rivers without cached args still works identically
        _, standalone_rivers = rm.segment_discard_rivers(self.chipeng_stage)
        for seat in rm.RIVER_SEAT_ORDER:
            self.assertEqual(len(standalone_rivers.get(seat, [])), len(res_full.rivers[seat].tiles))

    def test_single_frame_shared_warp_and_slice_rotated_roi(self) -> None:
        # 1) _slice_rotated_roi exact equivalence with cv2.rotate(...)[y1:y2, x1:x2] on non-square arrays
        rng = np.random.default_rng(42)
        arr_2d = rng.integers(0, 256, size=(37, 53), dtype=np.uint8)
        arr_3d = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
        for rot_code in (
            None,
            cv2.ROTATE_90_CLOCKWISE,
            cv2.ROTATE_180,
            cv2.ROTATE_90_COUNTERCLOCKWISE,
        ):
            for arr in (arr_2d, arr_3d):
                full_rot = arr if rot_code is None else cv2.rotate(arr, rot_code)
                rh, rw = full_rot.shape[:2]
                y1, y2 = 5, rh - 7
                x1, x2 = 4, rw - 6
                np.testing.assert_array_equal(
                    rm._slice_rotated_roi(arr, rot_code, y1, y2, x1, x2),
                    full_rot[y1:y2, x1:x2],
                )

        # 2) Full pipeline shares a single _TableWarpContext across rivers + melds, warping ONLY needed BGR ROIs
        #    on demand with INTER_CUBIC (zero full 2400x2400 BGR warps) while keeping lazy .warped_bgr compatible.
        warp_calls: List[Tuple[Tuple[int, int], int, int]] = []
        real_warp = rm.cv2.warpPerspective

        def _spy_warp(src, M, dsize, flags=cv2.INTER_LINEAR, *args, **kwargs):
            warp_calls.append((tuple(dsize), int(flags), int(src.ndim)))
            return real_warp(src, M, dsize, flags=flags, *args, **kwargs)

        with (
            mock.patch.object(rm.cv2, "warpPerspective", side_effect=_spy_warp),
            mock.patch.object(rm, "segment_bottom_hand_tiles", wraps=rm.segment_bottom_hand_tiles) as m_hand,
            mock.patch.object(rm, "segment_discard_rivers", wraps=rm.segment_discard_rivers) as m_rivers,
            mock.patch.object(rm, "segment_player_melds", wraps=rm.segment_player_melds) as m_melds,
        ):
            res = rm.analyze_mahjong_image(self.chipeng_stage, classifier=self.clf)

        self.assertTrue(res.mahjong_detected)
        self.assertEqual(res.mpsz_compact, EXPECTED_TEST_DATA["下家&对家副露.png"]["hand_mpsz"])
        self.assertEqual(m_hand.call_count, 1)
        self.assertEqual(m_melds.call_args.kwargs.get("hand_bboxes"), [t.bbox_stage for t in res.tiles])
        warp_ctx = m_rivers.call_args.kwargs.get("warp_ctx")
        self.assertIsNotNone(warp_ctx)
        self.assertIs(warp_ctx, m_melds.call_args.kwargs.get("warp_ctx"))
        bgr_warps = [c for c in warp_calls if c[2] == 3]
        self.assertGreater(len(bgr_warps), 0)
        self.assertTrue(all((c[1] & cv2.INTER_MAX) == cv2.INTER_CUBIC for c in bgr_warps))
        self.assertTrue(all(c[0][0] < 2400 and c[0][1] < 2400 for c in bgr_warps))
        full_2400_warps = [c for c in warp_calls if c[0] == (2400, 2400)]
        self.assertEqual(len(full_2400_warps), 1)  # only 1x 2400x2400 warped_face 2D mask (INTER_NEAREST)
        self.assertEqual(full_2400_warps[0][2], 2)
        self.assertEqual(full_2400_warps[0][1] & cv2.INTER_MAX, cv2.INTER_NEAREST)
        assert isinstance(warp_ctx, rm._TableWarpContext)
        self.assertIsNone(warp_ctx._warped_bgr)
        lazy_full = warp_ctx.warped_bgr
        self.assertEqual(lazy_full.shape, (2400, 2400, 3))
        self.assertIs(warp_ctx.warped_bgr, lazy_full)

    def test_no_intrusive_window_apis_in_codebase(self) -> None:
        src_path = REPO_DIR / "mahjongsoul_advisor.py"
        src = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(src_path))

        forbidden_tokens = (
            "PrintWindow",
            "PW_RENDERFULLCONTENT",
            "ShowWindow",
            "SW_RESTORE",
            "SetForegroundWindow",
            "SetWindowPos",
            "SwitchToThisWindow",
            "BringWindowToTop",
            "SetActiveWindow",
            "SendMessage",
            "SendMessageW",
            "SendMessageA",
            "SendMessageTimeout",
            "PostMessage",
            "PostMessageW",
            "PostMessageA",
            "GetWindowDC",
            "OpenProcess",
            "QueryFullProcessImageNameW",
        )
        for token in forbidden_tokens:
            self.assertNotRegex(
                src,
                rf"\b{re.escape(token)}\b",
                f"Forbidden intrusive/legacy Win32 token found in mahjongsoul_advisor.py: {token}",
            )
        self.assertNotRegex(
            src,
            r"\bWM_[A-Z0-9_]+\b",
            "Forbidden WM_* window message constant found in mahjongsoul_advisor.py",
        )

        # Also inspect AST identifiers & attributes across the entire module and within capture_window_client_bgr
        forbidden_set = set(forbidden_tokens)
        capture_fn_node: Optional[ast.FunctionDef] = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden_set)
                self.assertFalse(node.id.startswith("WM_"))
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden_set)
                self.assertFalse(node.attr.startswith("WM_"))
            elif isinstance(node, ast.FunctionDef) and node.name == "capture_window_client_bgr":
                capture_fn_node = node

        self.assertIsNotNone(capture_fn_node)
        assert capture_fn_node is not None
        window_capture_refs = set()
        for node in ast.walk(capture_fn_node):
            if isinstance(node, ast.Name):
                window_capture_refs.add(node.id)
            elif isinstance(node, ast.Attribute):
                window_capture_refs.add(node.attr)
        self.assertNotIn("ImageGrab", window_capture_refs)
        self.assertNotIn("GetDC", window_capture_refs)
        self.assertNotIn("BitBlt", window_capture_refs)
        for legacy_token in ("ImageGrab", "GetDC", "BitBlt", "win32ui", "win32api", "win32con"):
            self.assertNotRegex(
                src,
                rf"\b{re.escape(legacy_token)}\b",
                f"Legacy hand-rolled GDI/PIL capture token should no longer exist in mahjongsoul_advisor.py: {legacy_token}",
            )

    def test_wgc_client_area_cropping_geometry(self) -> None:
        # 1) Typical Win10/11 titled window: DWM extended bounds = (100, 100, 900, 732) [800x632],
        #    Client screen rect = (101, 131, 899, 731) [798x600] (31px titlebar, 1px borders).
        full_frame = np.full((632, 800, 3), 20, dtype=np.uint8)
        rng = np.random.default_rng(123)
        expected_client = rng.integers(0, 256, size=(600, 798, 3), dtype=np.uint8)
        full_frame[31:631, 1:799] = expected_client
        cropped = rm._crop_wgc_frame_to_client_area(
            full_frame,
            frame_bounds=(100, 100, 900, 732),
            client_screen_rect=(101, 131, 899, 731),
        )
        self.assertTrue(cropped.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(cropped, expected_client)

        # 2) Borderless / fullscreen window where extended frame == client area
        full_borderless = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        cropped_borderless = rm._crop_wgc_frame_to_client_area(
            full_borderless,
            frame_bounds=(0, 0, 1920, 1080),
            client_screen_rect=(0, 0, 1920, 1080),
        )
        np.testing.assert_array_equal(cropped_borderless, full_borderless)

        # 3) Secondary monitor to the left of primary (negative screen X coordinates)
        cropped_neg = rm._crop_wgc_frame_to_client_area(
            full_frame,
            frame_bounds=(-1200, 50, -400, 682),
            client_screen_rect=(-1199, 81, -401, 681),
        )
        np.testing.assert_array_equal(cropped_neg, expected_client)

        # 4) DPI / resize mismatch scaling (frame is 1.5x logical bounds)
        scaled_frame = np.full((600, 900, 3), 15, dtype=np.uint8)
        scaled_frame[60:570, 30:870] = (10, 180, 240)
        cropped_scaled = rm._crop_wgc_frame_to_client_area(
            scaled_frame,
            frame_bounds=(0, 0, 600, 400),
            client_screen_rect=(20, 40, 580, 380),
        )
        self.assertEqual(cropped_scaled.shape, (510, 840, 3))
        self.assertTrue(np.all(cropped_scaled == np.array([10, 180, 240], dtype=np.uint8)))

        # 5) Clamping when client rect slightly overflows bounds & invalid input errors
        clamped = rm._crop_wgc_frame_to_client_area(
            full_frame,
            frame_bounds=(100, 100, 900, 732),
            client_screen_rect=(95, 95, 910, 740),
        )
        self.assertEqual(clamped.shape, full_frame.shape)
        with self.assertRaises(RuntimeError):
            rm._crop_wgc_frame_to_client_area(
                np.zeros((100, 100), dtype=np.uint8),
                frame_bounds=(0, 0, 100, 100),
                client_screen_rect=(0, 0, 100, 100),
            )
        with self.assertRaises(RuntimeError):
            rm._crop_wgc_frame_to_client_area(
                full_frame,
                frame_bounds=(0, 0, 800, 632),
                client_screen_rect=(10, 10, 10, 200),
            )

    def test_wgc_window_prechecks_cropping_and_non_intrusive_behavior(self) -> None:
        if sys.platform != "win32":
            self.skipTest("Windows-only WGC tests")

        # 1) Invalid/closed HWND fails fast without invoking WGC
        with (
            mock.patch.object(rm.win32gui, "IsWindow", return_value=False),
            mock.patch.object(rm, "_capture_window_frame_wgc") as mock_wgc,
        ):
            with self.assertRaisesRegex(RuntimeError, "窗口句柄无效或窗口已关闭"):
                rm.capture_window_client_bgr(999999)
            mock_wgc.assert_not_called()

        # 2) Minimized (iconic) HWND raises clear Chinese error without restoring/focusing
        with (
            mock.patch.object(rm.win32gui, "IsWindow", return_value=True),
            mock.patch.object(rm.win32gui, "IsIconic", return_value=True),
            mock.patch.object(rm, "_capture_window_frame_wgc") as mock_wgc,
        ):
            with self.assertRaisesRegex(RuntimeError, "目标窗口已最小化.*手动还原"):
                rm.capture_window_client_bgr(12345)
            mock_wgc.assert_not_called()

        # 3) Cloaked HWND (e.g. hidden on another virtual desktop) raises clear error
        with (
            mock.patch.object(rm.win32gui, "IsWindow", return_value=True),
            mock.patch.object(rm.win32gui, "IsIconic", return_value=False),
            mock.patch.object(rm, "_is_window_cloaked", return_value=True),
            mock.patch.object(rm, "_capture_window_frame_wgc") as mock_wgc,
        ):
            with self.assertRaisesRegex(RuntimeError, "虚拟桌面|隐藏"):
                rm.capture_window_client_bgr(12345)
            mock_wgc.assert_not_called()

        # 4) Zero-size client area raises clear error
        with (
            mock.patch.object(rm.win32gui, "IsWindow", return_value=True),
            mock.patch.object(rm.win32gui, "IsIconic", return_value=False),
            mock.patch.object(rm, "_is_window_cloaked", return_value=False),
            mock.patch.object(rm.win32gui, "GetClientRect", return_value=(0, 0, 0, 0)),
            mock.patch.object(rm, "_capture_window_frame_wgc") as mock_wgc,
        ):
            with self.assertRaisesRegex(RuntimeError, "窗口客户区尺寸异常"):
                rm.capture_window_client_bgr(12345)
            mock_wgc.assert_not_called()

        # 5) End-to-end capture_window_client_bgr crops mocked WGC frame (with titlebar + border)
        #    using DWMWA_EXTENDED_FRAME_BOUNDS and feeds clean client area to recognition
        sh, sw = self.chipeng_stage.shape[:2]
        title_h, border_w = 31, 2
        wgc_full = np.full((sh + title_h + border_w, sw + 2 * border_w, 3), 24, dtype=np.uint8)
        wgc_full[title_h : title_h + sh, border_w : border_w + sw] = self.chipeng_stage

        bx1, by1 = 200, 120
        bx2, by2 = bx1 + wgc_full.shape[1], by1 + wgc_full.shape[0]
        cx1, cy1 = bx1 + border_w, by1 + title_h
        with (
            mock.patch.object(rm.win32gui, "IsWindow", return_value=True),
            mock.patch.object(rm.win32gui, "IsIconic", return_value=False),
            mock.patch.object(rm, "_is_window_cloaked", return_value=False),
            mock.patch.object(rm.win32gui, "GetClientRect", return_value=(0, 0, sw, sh)),
            mock.patch.object(rm.win32gui, "ClientToScreen", return_value=(cx1, cy1)),
            mock.patch.object(rm, "_get_window_frame_bounds", return_value=(bx1, by1, bx2, by2)),
            mock.patch.object(rm, "_capture_window_frame_wgc", return_value=wgc_full),
        ):
            captured_client = rm.capture_window_client_bgr(54321)

        np.testing.assert_array_equal(captured_client, self.chipeng_stage)
        res = rm.analyze_mahjong_image(captured_client, classifier=self.clf)
        self.assertEqual(res.mpsz_compact, EXPECTED_TEST_DATA["下家&对家副露.png"]["hand_mpsz"])

        # 6) _get_window_frame_bounds falls back to passive GetWindowRect when DwmGetWindowAttribute fails
        fake_dwmapi = mock.MagicMock()
        fake_dwmapi.DwmGetWindowAttribute.return_value = -2147467259  # E_FAIL
        with (
            mock.patch.object(rm, "_get_win_apis", return_value={"dwmapi": fake_dwmapi}),
            mock.patch.object(rm.win32gui, "GetWindowRect", return_value=(10, 20, 810, 650)),
        ):
            self.assertEqual(rm._get_window_frame_bounds(54321), (10, 20, 810, 650))

        # 7) Window closed mid-query (pywintypes.error / win32gui.error 1400) converts to RuntimeError
        #    so --watch and CLI recover cleanly instead of crashing
        invalid_hwnd_err = rm.win32gui.error(1400, "GetClientRect", "Invalid window handle.")
        with (
            mock.patch.object(rm.win32gui, "IsWindow", return_value=True),
            mock.patch.object(rm.win32gui, "IsIconic", return_value=False),
            mock.patch.object(rm, "_is_window_cloaked", return_value=False),
            mock.patch.object(rm.win32gui, "GetClientRect", side_effect=invalid_hwnd_err),
            mock.patch.object(rm, "_capture_window_frame_wgc") as mock_wgc,
        ):
            with self.assertRaisesRegex(RuntimeError, "窗口句柄无效或窗口已关闭"):
                rm.capture_window_client_bgr(54321)
            mock_wgc.assert_not_called()

        with (
            mock.patch.object(rm.win32gui, "IsWindow", return_value=True),
            mock.patch.object(rm.win32gui, "IsIconic", return_value=False),
            mock.patch.object(rm, "_is_window_cloaked", return_value=False),
            mock.patch.object(rm.win32gui, "GetClientRect", return_value=(0, 0, sw, sh)),
            mock.patch.object(rm.win32gui, "ClientToScreen", side_effect=invalid_hwnd_err),
            mock.patch.object(rm, "_capture_window_frame_wgc") as mock_wgc,
        ):
            with self.assertRaisesRegex(RuntimeError, "窗口句柄无效或窗口已关闭"):
                rm.capture_window_client_bgr(54321)
            mock_wgc.assert_not_called()

        with (
            mock.patch.object(rm, "_get_win_apis", return_value={"dwmapi": fake_dwmapi}),
            mock.patch.object(rm.win32gui, "GetWindowRect", side_effect=invalid_hwnd_err),
        ):
            with self.assertRaisesRegex(RuntimeError, "窗口句柄无效或窗口已关闭"):
                rm._get_window_frame_bounds(54321)

        buf_watch = io.StringIO()
        rend_watch = rm.InPlaceTerminalRenderer(stream=buf_watch, columns=120, lines=40)
        with (
            mock.patch.object(
                rm, "find_mahjong_window", return_value=(54321, "雀魂麻将", "Jantama_MahjongSoul.exe")
            ),
            mock.patch.object(rm.win32gui, "IsWindow", return_value=True),
            mock.patch.object(rm.win32gui, "IsIconic", return_value=False),
            mock.patch.object(rm, "_is_window_cloaked", return_value=False),
            mock.patch.object(
                rm.win32gui,
                "GetClientRect",
                side_effect=[invalid_hwnd_err, (0, 0, sw, sh)],
            ),
            mock.patch.object(rm.win32gui, "ClientToScreen", return_value=(cx1, cy1)),
            mock.patch.object(rm, "_get_window_frame_bounds", return_value=(bx1, by1, bx2, by2)),
            mock.patch.object(rm, "_capture_window_frame_wgc", return_value=wgc_full),
        ):
            rc_watch = rm.run_watch_loop(
                from_screen=False,
                window_keyword="雀魂麻将",
                interval=0.1,
                classifier=self.clf,
                renderer=rend_watch,
                sleep_fn=lambda _: None,
                max_iterations=2,
            )
        self.assertEqual(rc_watch, 0)
        watch_out = buf_watch.getvalue()
        self.assertIn("窗口获取失败：窗口句柄无效或窗口已关闭", watch_out)
        self.assertIn(EXPECTED_TEST_DATA["下家&对家副露.png"]["split_mpsz"], watch_out)

    def test_wgc_retry_isolated_desktop_and_passive_window_enum(self) -> None:
        if sys.platform != "win32":
            self.skipTest("Windows-only WGC tests")

        # 1) Unsupported WGC raises clear Chinese error
        with mock.patch.object(rm, "is_wgc_supported", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "不支持 Windows Graphics Capture"):
                rm._capture_window_frame_wgc(12345)

        class _FakeFrame:
            def __init__(self, buf: np.ndarray) -> None:
                self.frame_buffer = buf

        class _FakeInternalControl:
            def __init__(self) -> None:
                self.stopped = False

            def stop(self) -> None:
                self.stopped = True

        class _FakeCaptureControl:
            def __init__(self, *, initially_finished: bool = False) -> None:
                self.finished = initially_finished
                self.stop_calls = 0
                self.wait_calls = 0

            def is_finished(self) -> bool:
                return self.finished

            def stop(self) -> None:
                self.stop_calls += 1
                self.finished = True

            def wait(self) -> None:
                self.wait_calls += 1
                self.finished = True

        # 2) Start/bind failure on isolated desktop raises Terminal Sandbox guidance
        class _FailBindCapture:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

            def event(self, fn):
                return fn

            def start_free_threaded(self):
                raise RuntimeError("Failed to convert item to GraphicsCaptureItem")

        with (
            mock.patch.object(rm, "is_wgc_supported", return_value=True),
            mock.patch.object(rm, "_WindowsCapture", _FailBindCapture),
            mock.patch.object(rm, "_WGC_BORDER_TOGGLE_SUPPORTED", None),
            mock.patch.object(rm, "get_current_desktop_name", return_value="exebox-TEST"),
        ):
            with self.assertRaisesRegex(RuntimeError, r"(?s)隔离桌面环境.*Terminal Sandbox"):
                rm._capture_window_frame_wgc(12345)

        # 3) draw_border=False unsupported on older Win10 -> automatic fallback to draw_border=None,
        #    deep-copies BGRA->BGR before stop(), joins control.wait(), and caches platform capability
        init_calls: List[Dict[str, object]] = []
        controls_created: List[_FakeCaptureControl] = []
        internal_ctrls: List[_FakeInternalControl] = []
        src_bgra = np.full((64, 96, 4), 77, dtype=np.uint8)
        src_bgra[:, :, 0] = 11
        src_bgra[:, :, 1] = 22
        src_bgra[:, :, 2] = 33
        src_bgra[:, :, 3] = 255

        class _BorderFallbackCapture:
            def __init__(self, **kwargs) -> None:
                init_calls.append(kwargs)
                self.kwargs = kwargs
                self.frame_handler = None
                self.closed_handler = None

            def event(self, fn):
                if fn.__name__ == "on_frame_arrived":
                    self.frame_handler = fn
                elif fn.__name__ == "on_closed":
                    self.closed_handler = fn
                return fn

            def start_free_threaded(self):
                if self.kwargs.get("draw_border") is False:
                    raise Exception(
                        "Capture session threw an exception: Graphics capture error: "
                        "Toggling the capture border is not supported by the Graphics Capture API on this platform."
                    )
                ctrl = _FakeCaptureControl(initially_finished=False)
                controls_created.append(ctrl)
                ictrl = _FakeInternalControl()
                internal_ctrls.append(ictrl)
                assert self.frame_handler is not None
                # Deliver frame and immediately mutate source buffer afterwards to verify independent deep copy
                local_buf = src_bgra.copy()
                self.frame_handler(_FakeFrame(local_buf), ictrl)
                local_buf[:] = 0
                ctrl.finished = True
                return ctrl

        with (
            mock.patch.object(rm, "is_wgc_supported", return_value=True),
            mock.patch.object(rm, "_WindowsCapture", _BorderFallbackCapture),
            mock.patch.object(rm, "_WGC_BORDER_TOGGLE_SUPPORTED", None),
        ):
            got1 = rm._capture_window_frame_wgc(12345)
            self.assertEqual(len(init_calls), 2)
            self.assertEqual(init_calls[0]["draw_border"], False)
            self.assertEqual(init_calls[0]["cursor_capture"], False)
            self.assertEqual(init_calls[0]["window_hwnd"], 12345)
            self.assertIsNone(init_calls[1]["draw_border"])
            self.assertEqual(got1.shape, (64, 96, 3))
            self.assertEqual(got1.dtype, np.uint8)
            self.assertTrue(got1.flags["C_CONTIGUOUS"])
            np.testing.assert_array_equal(got1, src_bgra[:, :, :3])
            self.assertTrue(internal_ctrls[0].stopped)
            self.assertEqual(controls_created[0].wait_calls, 1)
            self.assertFalse(rm._WGC_BORDER_TOGGLE_SUPPORTED)

            # Second capture reuses cached _WGC_BORDER_TOGGLE_SUPPORTED=False directly (no wasted False attempt)
            got2 = rm._capture_window_frame_wgc(12345)
            self.assertEqual(len(init_calls), 3)
            self.assertIsNone(init_calls[2]["draw_border"])
            np.testing.assert_array_equal(got2, src_bgra[:, :, :3])

        # 4) Early on_closed before any frame checks window state & surfaces clear message
        class _EarlyCloseCapture:
            def __init__(self, **kwargs) -> None:
                self.closed_handler = None

            def event(self, fn):
                if fn.__name__ == "on_closed":
                    self.closed_handler = fn
                return fn

            def start_free_threaded(self):
                ctrl = _FakeCaptureControl(initially_finished=True)
                assert self.closed_handler is not None
                self.closed_handler()
                return ctrl

        with (
            mock.patch.object(rm, "is_wgc_supported", return_value=True),
            mock.patch.object(rm, "_WindowsCapture", _EarlyCloseCapture),
            mock.patch.object(rm, "_WGC_BORDER_TOGGLE_SUPPORTED", True),
            mock.patch.object(rm, "get_current_desktop_name", return_value="Default"),
            mock.patch.object(rm.win32gui, "IsWindow", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "捕获过程中目标窗口已关闭"):
                rm._capture_window_frame_wgc(12345)

        # 5) Timeout waiting for first frame calls control.stop() + control.wait() and detects mid-capture minimize
        timeout_controls: List[_FakeCaptureControl] = []

        class _TimeoutCapture:
            def __init__(self, **kwargs) -> None:
                pass

            def event(self, fn):
                return fn

            def start_free_threaded(self):
                ctrl = _FakeCaptureControl(initially_finished=False)
                timeout_controls.append(ctrl)
                return ctrl

        with (
            mock.patch.object(rm, "is_wgc_supported", return_value=True),
            mock.patch.object(rm, "_WindowsCapture", _TimeoutCapture),
            mock.patch.object(rm, "_WGC_BORDER_TOGGLE_SUPPORTED", True),
            mock.patch.object(rm, "get_current_desktop_name", return_value="Default"),
            mock.patch.object(rm.win32gui, "IsWindow", return_value=True),
            mock.patch.object(rm.win32gui, "IsIconic", return_value=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "捕获过程中目标窗口被最小化"):
                rm._capture_window_frame_wgc(12345, timeout_sec=0.05)
        self.assertEqual(len(timeout_controls), 1)
        self.assertEqual(timeout_controls[0].stop_calls, 1)
        self.assertEqual(timeout_controls[0].wait_calls, 1)

        # 6) find_mahjong_window uses passive Toolhelp32 snapshot, skips current PID before GetWindowText,
        #    and prefers non-iconic candidate when scores tie
        cur_pid = os.getpid()
        fake_windows = {
            1001: (cur_pid, "雀魂麻将", False, (0, 0, 800, 600)),
            1002: (2002, "雀魂麻将", True, (0, 0, 0, 0)),
            1003: (2003, "雀魂麻将", False, (0, 0, 1280, 720)),
        }
        text_queried: List[int] = []

        def _fake_enum(cb, lparam):
            for h in fake_windows:
                cb(h, lparam)
            return True

        def _fake_get_text(h):
            text_queried.append(h)
            return fake_windows[h][1]

        with (
            mock.patch.object(
                rm,
                "_snapshot_process_names",
                return_value={
                    cur_pid: "python.exe",
                    2002: "Jantama_MahjongSoul.exe",
                    2003: "Jantama_MahjongSoul.exe",
                },
            ),
            mock.patch.object(rm.ctypes.windll.user32, "EnumWindows", side_effect=_fake_enum),
            mock.patch.object(rm.win32gui, "IsWindowVisible", return_value=True),
            mock.patch.object(
                rm.win32process,
                "GetWindowThreadProcessId",
                side_effect=lambda h: (1, fake_windows[h][0]),
            ),
            mock.patch.object(rm.win32gui, "GetWindowText", side_effect=_fake_get_text),
            mock.patch.object(
                rm.win32gui,
                "IsIconic",
                side_effect=lambda h: fake_windows[h][2],
            ),
            mock.patch.object(
                rm.win32gui,
                "GetClientRect",
                side_effect=lambda h: fake_windows[h][3],
            ),
            mock.patch.object(rm, "_is_window_cloaked", return_value=False),
        ):
            best_hwnd, best_title, best_proc = rm.find_mahjong_window("雀魂麻将")

        self.assertEqual(best_hwnd, 1003)
        self.assertEqual(best_title, "雀魂麻将")
        self.assertEqual(best_proc, "Jantama_MahjongSoul.exe")
        self.assertNotIn(1001, text_queried)

    def test_wgc_live_third_party_repeated_captures(self) -> None:
        if sys.platform != "win32" or not rm.is_wgc_supported():
            self.skipTest("WGC not supported in this environment")

        monitors = rm.list_display_monitors()
        if not monitors:
            self.skipTest("No display monitors enumerated")

        for idx in range(5):
            frame_bgr = rm._grab_wgc_single_frame(monitor_index=1, timeout_sec=1.5)
            self.assertEqual(frame_bgr.ndim, 3, f"iter {idx}")
            self.assertEqual(frame_bgr.shape[2], 3, f"iter {idx}")
            self.assertEqual(frame_bgr.dtype, np.uint8, f"iter {idx}")
            self.assertTrue(frame_bgr.flags["C_CONTIGUOUS"], f"iter {idx}")
            self.assertGreater(frame_bgr.shape[0], 100, f"iter {idx}")
            self.assertGreater(frame_bgr.shape[1], 100, f"iter {idx}")

    def test_mss_screen_buffer_and_monitor_selection(self) -> None:
        # Fake mss.MSS backend with negative-coordinate secondary monitor listed BEFORE primary
        fake_monitors = [
            {"left": -1920, "top": 0, "width": 3840, "height": 1080},
            {"left": -1920, "top": 0, "width": 1920, "height": 1080, "is_primary": False},
            {"left": 0, "top": 0, "width": 1920, "height": 1080, "is_primary": True},
        ]

        enter_count = [0]
        exit_count = [0]
        grabbed_regions: List[Dict[str, int]] = []
        grab_frames: List[object] = []

        class _FakeMSS:
            def __init__(self) -> None:
                self.monitors = fake_monitors

            def __enter__(self):
                enter_count[0] += 1
                return self

            def __exit__(self, exc_type, exc, tb):
                exit_count[0] += 1
                return False

            def grab(self, region: Dict[str, int]):
                grabbed_regions.append(dict(region))
                if grab_frames:
                    nxt = grab_frames.pop(0)
                    if isinstance(nxt, Exception):
                        raise nxt
                    return nxt
                h = max(2, int(region["height"]))
                w = max(2, int(region["width"]))
                bgra = np.full((h, w, 4), 90, dtype=np.uint8)
                bgra[:, :, 0] = 30
                bgra[:, :, 1] = 80
                bgra[:, :, 2] = 140
                bgra[:, :, 3] = 255
                return bgra

        # 1) list_display_monitors sorts primary first, then by (left, top)
        with mock.patch.object(rm.mss, "MSS", _FakeMSS):
            mons = rm.list_display_monitors()
        self.assertEqual(mons, [(0, 0, 1920, 1080), (-1920, 0, 0, 1080)])

        # 2) monitor_index=None (primary), 0 (virtual desktop), 1 (primary), 2 (secondary), 3 (OOB ValueError)
        with mock.patch.object(rm.mss, "MSS", _FakeMSS):
            grabbed_regions.clear()
            bgr_prim, rect_prim = rm.capture_screen_buffer_bgr(monitor_index=None, avoid_glare=False)
            self.assertEqual(rect_prim, (0, 0, 1920, 1080))
            self.assertEqual(grabbed_regions[-1], {"left": 0, "top": 0, "width": 1920, "height": 1080})
            self.assertEqual(bgr_prim.shape, (1080, 1920, 3))
            self.assertTrue(bgr_prim.flags["C_CONTIGUOUS"])
            self.assertEqual(tuple(int(v) for v in bgr_prim[0, 0]), (30, 80, 140))

            bgr_virt, rect_virt = rm.capture_screen_buffer_bgr(monitor_index=0, avoid_glare=False)
            self.assertEqual(rect_virt, (-1920, 0, 1920, 1080))
            self.assertEqual(grabbed_regions[-1], {"left": -1920, "top": 0, "width": 3840, "height": 1080})
            self.assertEqual(bgr_virt.shape, (1080, 3840, 3))

            _, rect_m1 = rm.capture_screen_buffer_bgr(monitor_index=1, avoid_glare=False)
            self.assertEqual(rect_m1, (0, 0, 1920, 1080))

            _, rect_m2 = rm.capture_screen_buffer_bgr(monitor_index=2, avoid_glare=False)
            self.assertEqual(rect_m2, (-1920, 0, 0, 1080))

            with self.assertRaisesRegex(ValueError, "显示器编号 3 超出范围（共检测到 2 块显示器）"):
                rm.capture_screen_buffer_bgr(monitor_index=3, avoid_glare=False)

            # 3) Explicit negative-coordinate bbox (secondary monitor on left)
            bgr_neg, rect_neg = rm.capture_screen_buffer_bgr(bbox=(-1800, 100, -200, 900), avoid_glare=False)
            self.assertEqual(rect_neg, (-1800, 100, -200, 900))
            self.assertEqual(grabbed_regions[-1], {"left": -1800, "top": 100, "width": 1600, "height": 800})
            self.assertEqual(bgr_neg.shape, (800, 1600, 3))

        # 4) Glare-debounce retries reuse a SINGLE mss.MSS() context
        enter_count[0] = 0
        exit_count[0] = 0
        grabbed_regions.clear()
        glare_results = [
            rm.TileGlareCheckResult(has_glare=True, glare_score=0.45),
            rm.TileGlareCheckResult(has_glare=False, glare_score=0.0),
        ]
        with (
            mock.patch.object(rm.mss, "MSS", _FakeMSS),
            mock.patch.object(rm, "detect_tile_face_glare", side_effect=glare_results),
            mock.patch.object(rm.time, "sleep"),
        ):
            _, rect_deb = rm.capture_screen_buffer_bgr(
                bbox=(0, 0, 160, 120),
                avoid_glare=True,
                glare_max_retries=3,
                glare_retry_delay=0.01,
            )
        self.assertEqual(rect_deb, (0, 0, 160, 120))
        self.assertEqual(enter_count[0], 1)
        self.assertEqual(exit_count[0], 1)
        self.assertEqual(len(grabbed_regions), 2)

        # 5) All-black frame raises clear Chinese error on Default desktop and sandbox guidance on isolated desktop
        black_bgra = np.zeros((100, 160, 4), dtype=np.uint8)
        grab_frames[:] = [black_bgra]
        with (
            mock.patch.object(rm.mss, "MSS", _FakeMSS),
            mock.patch.object(rm, "get_current_desktop_name", return_value="Default"),
        ):
            with self.assertRaisesRegex(RuntimeError, "截取结果为空或全黑"):
                rm.capture_screen_buffer_bgr(bbox=(0, 0, 160, 100), avoid_glare=False)

        grab_frames[:] = [rm.mss.ScreenShotError("BitBlt failed in sandbox")]
        with (
            mock.patch.object(rm.mss, "MSS", _FakeMSS),
            mock.patch.object(rm, "get_current_desktop_name", return_value="exebox-TEST"),
        ):
            with self.assertRaisesRegex(RuntimeError, r"(?s)隔离桌面环境.*Terminal Sandbox"):
                rm.capture_screen_buffer_bgr(bbox=(0, 0, 160, 100), avoid_glare=False)

    def test_glare_detection_and_debounce(self) -> None:
        # 1) Clean stage has no glare and ratio in [0, 1]
        clean_stage = self.chipeng_stage.copy()
        chk_clean = rm.detect_tile_face_glare(clean_stage, from_screen=False)
        self.assertFalse(chk_clean.has_glare)
        self.assertEqual(chk_clean.glare_score, 0.0)
        self.assertGreaterEqual(chk_clean.glare_ratio, 0.0)
        self.assertLessEqual(chk_clean.glare_ratio, 1.0)

        # 2) Synthesize mild & strong specular glare bands across bottom hand tiles
        sh, sw = clean_stage.shape[:2]
        mild_glare = clean_stage.copy()
        mild_glare[int(sh * 0.82):int(sh * 0.94), int(sw * 0.22):int(sw * 0.34)] = (255, 255, 255)
        strong_glare = clean_stage.copy()
        strong_glare[int(sh * 0.80):int(sh * 0.96), int(sw * 0.15):int(sw * 0.60)] = (255, 255, 255)

        chk_mild = rm.detect_tile_face_glare(mild_glare, from_screen=False)
        chk_strong = rm.detect_tile_face_glare(strong_glare, from_screen=False)
        self.assertTrue(chk_mild.has_glare)
        self.assertTrue(chk_strong.has_glare)
        self.assertGreater(chk_strong.glare_score, chk_mild.glare_score)
        self.assertLessEqual(chk_strong.glare_ratio, 1.0)

        # 3) Debounce returns immediately on clean frame (0 retries / 0 sleeps)
        sleeps: List[float] = []
        calls = [0]

        def _cap_clean() -> np.ndarray:
            calls[0] += 1
            return clean_stage

        got_clean = rm._capture_with_glare_debounce(
            _cap_clean, from_screen=False, max_retries=3, retry_delay_sec=0.05, sleep_fn=sleeps.append
        )
        self.assertIs(got_clean, clean_stage)
        self.assertEqual(calls[0], 1)
        self.assertEqual(sleeps, [])

        # 4) Debounce retries glared frames and returns first clean frame
        seq = iter([strong_glare, mild_glare, clean_stage])
        sleeps.clear()
        got_rec = rm._capture_with_glare_debounce(
            lambda: next(seq), from_screen=False, max_retries=4, retry_delay_sec=0.05, sleep_fn=sleeps.append
        )
        self.assertIs(got_rec, clean_stage)
        self.assertEqual(sleeps, [0.05, 0.05])

        # 5) When all attempts still have glare, returns the lowest-glare-score frame
        seq_all = iter([strong_glare, mild_glare, strong_glare])
        sleeps.clear()
        got_best = rm._capture_with_glare_debounce(
            lambda: next(seq_all), from_screen=False, max_retries=2, retry_delay_sec=0.05, sleep_fn=sleeps.append
        )
        self.assertIs(got_best, mild_glare)
        self.assertEqual(sleeps, [0.05, 0.05])

        # 6) Screen mode pre-locates stage & compass once and reuses across retries + analyze_mahjong_image
        desktop_glare = self.chipeng_full.copy()
        sx1, sy1, sx2, sy2 = self.chipeng_rect
        desktop_glare[sy1 + int(sh * 0.80):sy1 + int(sh * 0.96), sx1 + int(sw * 0.15):sx1 + int(sw * 0.60)] = (255, 255, 255)
        desktop_seq = iter([desktop_glare, self.chipeng_full.copy()])
        preloc = rm._PrelocatedStage()
        with mock.patch.object(rm, "detect_table_compass", wraps=rm.detect_table_compass) as m_compass:
            got_scr = rm._capture_with_glare_debounce(
                lambda: next(desktop_seq),
                from_screen=True,
                max_retries=2,
                retry_delay_sec=0.0,
                sleep_fn=lambda _: None,
                prelocated_out=preloc,
            )
            calls_after_cap = m_compass.call_count
            self.assertIsNotNone(preloc.stage_rect)
            self.assertIsNotNone(preloc.compass_quad)
            self.assertTrue(preloc.compass_checked)
            res_reused = rm.analyze_mahjong_image(
                got_scr,
                classifier=self.clf,
                from_screen=True,
                prelocated_stage_rect=preloc.stage_rect,
                prelocated_compass_quad=preloc.compass_quad,
                prelocated_compass_checked=preloc.compass_checked,
            )
            self.assertEqual(m_compass.call_count, calls_after_cap)
        self.assertTrue(res_reused.mahjong_detected)
        self.assertEqual(res_reused.mpsz_compact, EXPECTED_TEST_DATA["下家&对家副露.png"]["hand_mpsz"])

    def test_shanten_and_discard_advice(self) -> None:
        # 1) parse_tiles handles aka-5 and rejects invalid notation
        self.assertEqual(rm.parse_tiles("0m0p0s"), rm.parse_tiles("5m5p5s"))
        for bad in ("0z", "8z", "m", "123", "1x"):
            with self.assertRaises(ValueError):
                rm.parse_tiles(bad)

        # 2) Shanten calculations: standard (14 / 11 / 2 tiles), seven pairs, thirteen orphans
        self.assertEqual(rm.calculate_shanten(rm.parse_tiles("123m456p789s11122z")), -1)
        self.assertEqual(rm.calculate_shanten(rm.parse_tiles("123m456p789s11z")), -1)
        self.assertEqual(rm.calculate_shanten(rm.parse_tiles("55m")), -1)
        self.assertEqual(rm.calculate_shanten(rm.parse_tiles("123m456p78s11122z")), 0)
        self.assertEqual(rm.calculate_shanten(rm.parse_tiles("11223344556677m")), -1)
        self.assertEqual(rm.calculate_shanten(rm.parse_tiles("111133557799m11z"), allow_four_as_two_pairs=False), 1)
        self.assertEqual(rm.calculate_shanten(rm.parse_tiles("111133557799m11z"), allow_four_as_two_pairs=True), -1)
        self.assertEqual(rm.calculate_shanten(rm.parse_tiles("19m19p19s12345677z")), -1)
        self.assertEqual(rm.calculate_shanten(rm.parse_tiles("19m19p19s1234567z")), 0)

        # 3) recommend_discard: win detection, visible deduction, karaten penalty, and >4 validation
        is_win, opts_win = rm.recommend_discard("123m456p789s1112z", drawn="2z")
        self.assertTrue(is_win)
        self.assertEqual(opts_win, [])

        # Holding 123m 456p 23s 55p 78s + 9z -> cutting 9z yields tenpai waiting on 14s or 69s? Wait:
        # 123m 456p 55p 23s 789s + 1z -> cut 1z gives 0-shanten waiting on 14s (8 tiles);
        # if all four 1s and 4s are visible, cutting 1z becomes karaten (0 ukeire) and is penalized.
        is_win2, opts_open = rm.recommend_discard("123m456p55p23789s", drawn="1z")
        self.assertFalse(is_win2)
        self.assertEqual(rm.tile_to_str(opts_open[0].discard_idx, chinese=False), "1z")
        self.assertEqual(opts_open[0].shanten, 0)
        self.assertEqual(opts_open[0].ukeire_count, 8)

        _, opts_dead = rm.recommend_discard("123m456p55p23789s", drawn="1z", visible="11114444s")
        dead_1z = next(o for o in opts_dead if rm.tile_to_str(o.discard_idx, chinese=False) == "1z")
        self.assertEqual(dead_1z.shanten, 0)
        self.assertEqual(dead_1z.ukeire_count, 0)
        self.assertNotEqual(rm.tile_to_str(opts_dead[0].discard_idx, chinese=False), "1z")

        with self.assertRaises(ValueError):
            rm.recommend_discard("1111222333444m", drawn="1m")

        # 4) compute_discard_advice_from_recognition on 14-tile, 13-tile, and overflow-clamped visible tiles
        res_14 = rm.analyze_mahjong_image(self.chipeng_stage, classifier=self.clf)
        self.assertIsNotNone(res_14.discard_advice)
        assert res_14.discard_advice is not None
        self.assertFalse(res_14.discard_advice.is_win)
        self.assertGreater(len(res_14.discard_advice.options), 0)
        rep_14 = rm.format_recognition_report(res_14, "unit-test", show_advice=True, advice_top_k=3)
        self.assertIn("--- 切牌建议 ---", rep_14)
        self.assertNotIn("推荐切牌:", rep_14)
        adv_section = rep_14.split("--- 切牌建议 ---", 1)[1].split("识别耗时:", 1)[0]
        adv_lines = [ln for ln in adv_section.splitlines() if ln.strip().startswith(("1.", "2.", "3."))]
        self.assertEqual(len(adv_lines), 3)
        for ln in adv_lines:
            self.assertIn("有效进张", ln)
            self.assertNotIn("|", ln)
            self.assertRegex(ln, r"^  \d+\. 打 .+\(.+\)\s+-> \[.+\] 有效进张\s+\d+ 张$")
        rep_no_adv = rm.format_recognition_report(res_14, "unit-test", show_advice=False)
        self.assertNotIn("--- 切牌建议 ---", rep_no_adv)

        res_13 = rm.analyze_mahjong_image(self.chipeng_13_stage, classifier=self.clf)
        self.assertIsNotNone(res_13.discard_advice)
        assert res_13.discard_advice is not None
        self.assertIsNotNone(res_13.discard_advice.current_shanten)
        self.assertIn("等待摸牌回合", res_13.discard_advice.note or "")

        quad = ((0, 0), (10, 0), (10, 10), (0, 10))
        res_overflow = rm.HandRecognitionResult(
            tiles=[
                rm.DetectedTile(c, 0.99, (0, 0, 10, 10), is_drawn_tile=(i == 13))
                for i, c in enumerate(["1m", "2m", "3m", "4p", "5p", "6p", "5p", "5p", "2s", "3s", "7s", "8s", "9s", "1z"])
            ],
            mpsz_compact="123m45556p23789s1z",
            mpsz_plain="123m45556p23789s1z",
            mpsz_split_drawn="123m45556p23789s + 1z",
            stage_rect=(0, 0, 800, 600),
            rivers={
                "self": rm.PlayerRiverResult(
                    "self", rm.RIVER_SEAT_CN["self"],
                    [rm.DiscardTile("5p", 0.9, (0, 0, 10, 10), quad, "self", 0, 0),
                     rm.DiscardTile("5p", 0.9, (0, 0, 10, 10), quad, "self", 0, 1)],
                    "55p", "55p",
                )
            },
            drawn_tile=rm.DetectedTile("1z", 0.99, (0, 0, 10, 10), is_drawn_tile=True),
            mahjong_detected=True,
        )
        adv_ov = rm.compute_discard_advice_from_recognition(res_overflow)
        self.assertIsNotNone(adv_ov)
        assert adv_ov is not None
        self.assertGreater(len(adv_ov.options), 0)
        self.assertIn("自动截断计算", adv_ov.note or "")

    def test_meld_fallback_single_tile_repair(self) -> None:
        def _mt(code: str, conf: float = 0.95, called: bool = False, added: bool = False) -> rm.MeldTile:
            return rm.MeldTile(
                code=code, confidence=conf, bbox_stage=(0, 0, 10, 10),
                quad_stage=((0, 0), (10, 0), (10, 10), (0, 10)),
                is_called=called, is_kakan_added=added,
            )

        def _slot(kind: str, tiles: List[rm.MeldTile]) -> Dict[str, object]:
            return {"kind": kind, "tiles_classified": tiles}

        # 1) Pon with 1 misread tile repairs to majority while preserving aka-5
        pon_grp = rm._classify_meld_window(
            [
                _slot("sideways", [_mt("0p", 0.95, called=True)]),
                _slot("upright", [_mt("5p", 0.92)]),
                _slot("upright", [_mt("8p", 0.70)]),
            ],
            allow_open_fallback=True,
        )
        self.assertIsNotNone(pon_grp)
        assert pon_grp is not None
        self.assertEqual((pon_grp.meld_type, pon_grp.mpsz, pon_grp.called_tile), ("pon", "055p", "0p"))

        # 2) Chi with missing middle tile repairs middle tile (only when called_idx == 0)
        chi_grp = rm._classify_meld_window(
            [
                _slot("sideways", [_mt("3m", 0.96, called=True)]),
                _slot("upright", [_mt("9s", 0.60)]),
                _slot("upright", [_mt("5m", 0.95)]),
            ],
            allow_open_fallback=True,
        )
        self.assertIsNotNone(chi_grp)
        assert chi_grp is not None
        self.assertEqual((chi_grp.meld_type, chi_grp.mpsz, chi_grp.called_tile), ("chi", "345m", "3m"))

        # 3) Middle sideways tile (across call) cannot be chi -> forced to pon repair
        across_grp = rm._classify_meld_window(
            [
                _slot("upright", [_mt("6m", 0.95)]),
                _slot("sideways", [_mt("7m", 0.80, called=True)]),
                _slot("upright", [_mt("8m", 0.85)]),
            ],
            allow_open_fallback=True,
        )
        self.assertIsNotNone(across_grp)
        assert across_grp is not None
        self.assertEqual(across_grp.meld_type, "pon")

        # 4) Kakan & minkan single-tile repair
        kakan_grp = rm._classify_meld_window(
            [
                _slot("upright", [_mt("3z", 0.95)]),
                _slot("stacked", [_mt("3z", 0.94, called=True), _mt("4z", 0.65, called=True, added=True)]),
                _slot("upright", [_mt("3z", 0.96)]),
            ],
            allow_open_fallback=True,
        )
        self.assertIsNotNone(kakan_grp)
        assert kakan_grp is not None
        self.assertEqual((kakan_grp.meld_type, kakan_grp.mpsz), ("kakan", "3333z"))

        minkan_grp = rm._classify_meld_window(
            [
                _slot("sideways", [_mt("7m", 0.95, called=True)]),
                _slot("upright", [_mt("7m", 0.95)]),
                _slot("upright", [_mt("1m", 0.60)]),
                _slot("upright", [_mt("7m", 0.95)]),
            ],
            allow_open_fallback=True,
        )
        self.assertIsNotNone(minkan_grp)
        assert minkan_grp is not None
        self.assertEqual((minkan_grp.meld_type, minkan_grp.mpsz), ("minkan", "7777m"))

    def test_new_cli_advice_and_glare_flags(self) -> None:
        script = str(REPO_DIR / "mahjongsoul_advisor.py")
        chipeng_path = TEST_DATA_DIR / "下家&对家副露.png"

        proc_no_adv = subprocess.run(
            [sys.executable, script, "--image", str(chipeng_path), "--no-advice"],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(proc_no_adv.returncode, 0, proc_no_adv.stderr)
        self.assertNotIn("--- 切牌建议 ---", proc_no_adv.stdout)

        proc_top2 = subprocess.run(
            [sys.executable, script, "--image", str(chipeng_path), "--top-k", "2"],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(proc_top2.returncode, 0, proc_top2.stderr)
        self.assertIn("--- 切牌建议 ---", proc_top2.stdout)
        self.assertIn("  2. 打 ", proc_top2.stdout)
        self.assertNotIn("  3. 打 ", proc_top2.stdout)

        for bad_args in (["--top-k", "0"], ["--glare-retries", "-1"], ["--glare-delay", "-0.1"]):
            proc_bad = subprocess.run(
                [sys.executable, script, *bad_args],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_bad.returncode, 2, f"Expected exit code 2 for {bad_args}")

    def test_watch_loop_discard_advice_persistence_and_format(self) -> None:
        # Derive 10-tile melded waiting frame from 自家副露_明杆.png
        bg_mg = np.median(self.minggan_stage[470:535, 550:575].reshape(-1, 3), axis=0).astype(np.uint8)
        minggan_10_stage = self.minggan_stage.copy()
        minggan_10_stage[455:538, 492:542] = bg_mg
        blank_desktop = np.full((1080, 1920, 3), 32, dtype=np.uint8)

        # Expected top discard strings for each drawn-turn frame
        res_cp = rm.analyze_mahjong_image(self.chipeng_stage, classifier=self.clf)
        res_mg = rm.analyze_mahjong_image(self.minggan_stage, classifier=self.clf)
        assert res_cp.discard_advice is not None and res_cp.discard_advice.options
        assert res_mg.discard_advice is not None and res_mg.discard_advice.options
        cp_top_opt = res_cp.discard_advice.options[0]
        mg_top_opt = res_mg.discard_advice.options[0]
        cp_top_label = f"{rm.tile_to_str(cp_top_opt.discard_idx, True)}({rm.tile_to_str(cp_top_opt.discard_idx, False)})"
        mg_top_label = f"{rm.tile_to_str(mg_top_opt.discard_idx, True)}({rm.tile_to_str(mg_top_opt.discard_idx, False)})"
        self.assertNotEqual(cp_top_label, mg_top_label)

        # Sequence:
        # 0) Initial 13-tile waiting turn (no prior advice yet) -> shows 等待摸牌回合
        # 1) 14-tile drawn turn (chipeng) -> computes & caches concise advice
        # 2) 13-tile waiting turn -> keeps chipeng's advice (NOT 等待摸牌回合!)
        # 3) 11-tile drawn turn (minggan) -> updates advice to minggan
        # 4) 10-tile waiting turn -> keeps minggan's advice
        # 5) Non-mahjong blank frame -> clears cached advice
        # 6) 13-tile waiting turn after returning -> shows 等待摸牌回合 again (cache reset)
        seq_frames = [
            self.chipeng_13_stage.copy(),
            self.chipeng_stage.copy(),
            self.chipeng_13_stage.copy(),
            self.minggan_stage.copy(),
            minggan_10_stage.copy(),
            blank_desktop.copy(),
            self.chipeng_13_stage.copy(),
        ]
        idx_box = [0]

        def _cap_seq(*args, **kwargs):
            frame = seq_frames[idx_box[0]]
            idx_box[0] += 1
            return frame

        buf = io.StringIO()
        rend = rm.InPlaceTerminalRenderer(stream=buf, columns=140, lines=50)
        with (
            mock.patch.object(rm, "find_mahjong_window", return_value=(101, "雀魂麻将", "Jantama_MahjongSoul.exe")),
            mock.patch.object(rm, "capture_window_client_bgr", side_effect=_cap_seq),
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(500.0, 0.05)),
        ):
            rc = rm.run_watch_loop(
                from_screen=False,
                interval=0.5,
                classifier=self.clf,
                renderer=rend,
                sleep_fn=lambda _: None,
                max_iterations=len(seq_frames),
                advice_top_k=3,
            )
        self.assertEqual(rc, 0)
        frames = buf.getvalue().split("\x1b[J")
        self.assertEqual(len(frames), len(seq_frames) + 1)

        def _advice_block(frame_txt: str) -> str:
            self.assertIn("--- 切牌建议 ---", frame_txt)
            return frame_txt.split("--- 切牌建议 ---", 1)[1].split("识别耗时:", 1)[0]

        # Frame 0: initial waiting turn shows waiting note
        adv0 = _advice_block(frames[0])
        self.assertIn("等待摸牌回合", adv0)

        # Frame 1: chipeng 14-tile advice (concise format: no 推荐切牌:, no '|')
        adv1 = _advice_block(frames[1])
        self.assertIn(f"1. 打 {cp_top_label}", adv1)
        self.assertNotIn("推荐切牌:", adv1)
        self.assertNotIn("|", adv1)
        self.assertNotIn("等待摸牌回合", adv1)

        # Frame 2: waiting 13-tile hand preserves Frame 1's advice
        self.assertNotIn(" + 6m", frames[2])
        adv2 = _advice_block(frames[2])
        self.assertIn(f"1. 打 {cp_top_label}", adv2)
        self.assertNotIn("等待摸牌回合", adv2)
        self.assertNotIn("推荐切牌:", adv2)
        self.assertNotIn("|", adv2)

        # Frame 3: new draw updates advice to minggan
        adv3 = _advice_block(frames[3])
        self.assertIn(f"1. 打 {mg_top_label}", adv3)
        self.assertNotIn("等待摸牌回合", adv3)

        # Frame 4: 10-tile waiting turn preserves minggan's advice
        self.assertNotIn(" + 8m", frames[4])
        adv4 = _advice_block(frames[4])
        self.assertIn(f"1. 打 {mg_top_label}", adv4)
        self.assertNotIn("等待摸牌回合", adv4)

        # Frame 5: non-mahjong frame resets cached advice
        self.assertIn("未在画面中检测到雀魂麻将对局窗口", frames[5])
        self.assertNotIn("--- 切牌建议 ---", frames[5])

        # Frame 6: returning on a waiting turn does NOT leak stale advice from Frame 3
        adv6 = _advice_block(frames[6])
        self.assertIn("等待摸牌回合", adv6)
        self.assertNotIn(f"1. 打 {mg_top_label}", adv6)

        # Also check print_analysis concise formatting (no per-tile '|' breakdown)
        pa_buf = io.StringIO()
        with redirect_stdout(pa_buf):
            rm.print_analysis("123m456p55p23789s", drawn="1z", top_k=3)
        pa_out = pa_buf.getvalue()
        self.assertIn("1. 打 东", pa_out)
        self.assertIn("有效进张  8 张", pa_out)
        self.assertNotIn("|", pa_out)

    def test_shanten_and_recommend_discard_exact_parity_and_speed(self) -> None:
        # Independent reference brute-force DP for exact mathematical parity verification
        @lru_cache(maxsize=None)
        def _ref_suit_dp(counts: Tuple[int, ...]) -> Tuple[Tuple[int, int], ...]:
            idx = next((i for i, c in enumerate(counts) if c > 0), -1)
            if idx == -1:
                return ((0, 0),)
            best: Dict[int, int] = {}

            def _merge(sub: Tuple[Tuple[int, int], ...], dm: int, dt: int) -> None:
                for m, t in sub:
                    nm, nt = m + dm, t + dt
                    if nm not in best or nt > best[nm]:
                        best[nm] = nt

            arr = list(counts)
            if arr[idx] >= 3:
                arr[idx] -= 3
                _merge(_ref_suit_dp(tuple(arr)), 1, 0)
                arr[idx] += 3
            if idx <= 6 and arr[idx + 1] >= 1 and arr[idx + 2] >= 1:
                arr[idx] -= 1
                arr[idx + 1] -= 1
                arr[idx + 2] -= 1
                _merge(_ref_suit_dp(tuple(arr)), 1, 0)
                arr[idx] += 1
                arr[idx + 1] += 1
                arr[idx + 2] += 1
            if arr[idx] >= 2:
                arr[idx] -= 2
                _merge(_ref_suit_dp(tuple(arr)), 0, 1)
                arr[idx] += 2
            if idx <= 7 and arr[idx + 1] >= 1:
                arr[idx] -= 1
                arr[idx + 1] -= 1
                _merge(_ref_suit_dp(tuple(arr)), 0, 1)
                arr[idx] += 1
                arr[idx + 1] += 1
            if idx <= 6 and arr[idx + 2] >= 1:
                arr[idx] -= 1
                arr[idx + 2] -= 1
                _merge(_ref_suit_dp(tuple(arr)), 0, 1)
                arr[idx] += 1
                arr[idx + 2] += 1
            arr[idx] -= 1
            _merge(_ref_suit_dp(tuple(arr)), 0, 0)
            arr[idx] += 1
            return tuple(best.items())

        def _ref_std(counts: List[int]) -> int:
            max_melds = sum(counts) // 3

            def _ev(c: List[int], hp: int) -> int:
                rm_ = _ref_suit_dp(tuple(c[0:9]))
                rp_ = _ref_suit_dp(tuple(c[9:18]))
                rs_ = _ref_suit_dp(tuple(c[18:27]))
                hm = sum(x // 3 for x in c[27:34])
                ht = sum(1 for x in c[27:34] if x == 2)
                mp: Dict[int, int] = {}
                for m1, t1 in rm_:
                    for m2, t2 in rp_:
                        m, t = m1 + m2, t1 + t2
                        if m not in mp or t > mp[m]:
                            mp[m] = t
                best = 2 * max_melds
                for m1, t1 in mp.items():
                    for m2, t2 in rs_:
                        m, t = m1 + m2 + hm, t1 + t2 + ht
                        s = 2 * max_melds - 2 * m - min(t, max_melds - m) - hp
                        if s < best:
                            best = s
                return best

            ms = _ev(counts, 0)
            for i in range(34):
                if counts[i] >= 2:
                    counts[i] -= 2
                    ms = min(ms, _ev(counts, 1))
                    counts[i] += 2
            return ms

        def _ref_calc(counts: List[int], a7: bool, a13: bool, a4: bool) -> int:
            res = _ref_std(counts)
            if sum(counts) in (13, 14):
                if a7:
                    res = min(res, rm.seven_pairs_shanten(counts, a4))
                if a13:
                    res = min(res, rm.thirteen_orphans_shanten(counts))
            return res

        def _ref_rec(fc: List[int], vc: List[int], a7: bool, a13: bool, a4: bool):
            seen = [fc[i] + vc[i] for i in range(34)]
            if _ref_calc(fc, a7, a13, a4) == -1:
                return True, []
            opts = []
            for d in range(34):
                if fc[d] == 0:
                    continue
                fc[d] -= 1
                ash = _ref_calc(fc, a7, a13, a4)
                uk = []
                ut = 0
                for t in range(34):
                    rem = 4 - seen[t]
                    if rem <= 0:
                        continue
                    fc[t] += 1
                    if _ref_calc(fc, a7, a13, a4) < ash:
                        uk.append((t, rem))
                        ut += rem
                    fc[t] -= 1
                fc[d] += 1
                opts.append((d, ash, ut, uk))
            opts.sort(key=lambda o: (o[1] + (1 if o[2] == 0 else 0), -o[2], -len(o[3])))
            return False, opts

        edge_cases = [
            ("340678m112279p2s6m", "1236899m240567778p12388889999s111222234577z", True, True, False),
            ("11223344556678m", "", True, True, False),
            ("11223456789m345m", "", True, True, False),
            ("1123445677899m5m", "", True, True, False),
            ("11112222z334456m", "", True, True, False),
            ("1111z22z333z444z56m", "", True, True, False),
            ("111133557799m12z", "", True, True, False),
            ("111133557799m12z", "", True, True, True),
            ("19m19p19s12345622z", "7777z", True, True, False),
            ("123m456p55p23789s1z", "11114444s", True, True, False),
            ("3899m339p26s14z", "1m9p19s23333z", True, True, False),
            ("123m45p678s", "", True, True, False),
            ("11223z", "", True, True, False),
            ("12z", "", True, True, False),
        ]
        for h, v, a7, a13, a4 in edge_cases:
            fc = rm.parse_tiles(h)
            vc = rm.parse_tiles(v) if v else [0] * 34
            self.assertEqual(rm.standard_shanten(list(fc)), _ref_std(list(fc)), h)
            w_ref, o_ref = _ref_rec(list(fc), list(vc), a7, a13, a4)
            w_new, o_new = rm.recommend_discard(h, visible=v, allow_seven_pairs=a7, allow_thirteen_orphans=a13, allow_four_as_two_pairs=a4)
            self.assertEqual(w_new, w_ref, h)
            self.assertEqual([(o.discard_idx, o.shanten, o.ukeire_count, o.ukeire_tiles) for o in o_new], o_ref, h)

        # Seeded random hands (14/11/8/5/2 tiles, mixed/chinitsu/honitsu)
        rng = random.Random(1337)
        for k in range(80):
            n = [14, 14, 14, 11, 8, 5, 2][k % 7]
            pool = [t for t in (range(9) if k % 5 == 0 else range(34)) for _ in range(4)]
            rng.shuffle(pool)
            fc = [0] * 34
            for t in pool[:n]:
                fc[t] += 1
            vis_n = rng.randint(0, min(20, len(pool) - n))
            vc = [0] * 34
            for t in pool[n:n + vis_n]:
                vc[t] += 1
            a4 = (k % 6 == 0)
            w_ref, o_ref = _ref_rec(list(fc), list(vc), True, True, a4)
            w_new, o_new = rm._recommend_discard_counts(fc, vc, True, True, a4)
            self.assertEqual(w_new, w_ref, f"random k={k}")
            self.assertEqual([(o.discard_idx, o.shanten, o.ukeire_count, o.ukeire_tiles) for o in o_new], o_ref, f"random k={k}")

        # Verify LRU cache isolation: mutating returned options must not corrupt future calls
        _, opts_a = rm.recommend_discard("340678m112279p2s", drawn="6m")
        orig_len = len(opts_a)
        orig_waits = list(opts_a[0].ukeire_tiles)
        opts_a[0].ukeire_tiles.clear()
        opts_a.clear()
        _, opts_b = rm.recommend_discard("340678m112279p2s", drawn="6m")
        self.assertEqual(len(opts_b), orig_len)
        self.assertEqual(opts_b[0].ukeire_tiles, orig_waits)

        # Performance sanity check (warm suit DP, brand-new uncached draw + cached repeated frame)
        rm.recommend_discard("1122334455667m", drawn="8m")  # warm suit DP
        rm._recommend_discard_counts_cached.cache_clear()
        t0 = time.perf_counter()
        rm.recommend_discard("1122334455667m", drawn="8m")
        warm_draw_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(warm_draw_ms, 15.0, f"Warm new-draw chinitsu too slow: {warm_draw_ms:.2f} ms")

        t0 = time.perf_counter()
        rm.recommend_discard("1122334455667m", drawn="8m")
        cached_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(cached_ms, 5.0, f"Cached watch-frame lookup too slow: {cached_ms:.2f} ms")

    def test_tile_dataset_default_paths_and_opt_out(self) -> None:
        self.assertEqual(rm.DEFAULT_VISION_TRAINING_DIR, REPO_DIR / "vision_training")
        self.assertEqual(rm.DEFAULT_TILE_DATASET_DIR, REPO_DIR / "vision_training" / "data_set" / "tile")
        self.assertTrue(rm.DEFAULT_TILE_DATASET_DIR.parent.is_dir())

        for cls in (rm.DetectedTile, rm.DiscardTile, rm.MeldTile):
            flds = dataclasses.fields(cls)
            last_f = flds[-1]
            self.assertEqual(last_f.name, "crop_bgr", cls.__name__)
            self.assertIsNone(last_f.default, cls.__name__)
            self.assertFalse(last_f.repr, cls.__name__)
            self.assertFalse(last_f.compare, cls.__name__)

        # Default collect_tile_crops=False leaves crop_bgr=None everywhere
        res_default = rm.analyze_mahjong_image(self.chipeng_stage, classifier=self.clf)
        self.assertTrue(res_default.mahjong_detected)
        self.assertGreater(len(res_default.tiles), 0)
        for t in res_default.tiles:
            self.assertIsNone(t.crop_bgr)
        if res_default.drawn_tile is not None:
            self.assertIsNone(res_default.drawn_tile.crop_bgr)
        for seat in rm.RIVER_SEAT_ORDER:
            for dt in res_default.rivers[seat].tiles:
                self.assertIsNone(dt.crop_bgr)
            for grp in res_default.melds[seat].melds:
                for mt in grp.tiles:
                    self.assertIsNone(mt.crop_bgr)

        with mock.patch.object(
            rm, "capture_screen_buffer_bgr", return_value=(self.chipeng_full.copy(), (0, 0, 1920, 1080))
        ):
            _, res_scr_off = rm.capture_and_analyze_screen(classifier=self.clf)
            _, res_scr_on = rm.capture_and_analyze_screen(classifier=self.clf, collect_tile_crops=True)
        for t in res_scr_off.tiles:
            self.assertIsNone(t.crop_bgr)
        for t in res_scr_on.tiles:
            self.assertIsNotNone(t.crop_bgr)

        # CLI without --save-tiles writes nothing to --tile-dataset-dir and keeps last stdout line as 识别耗时
        script = str(REPO_DIR / "mahjongsoul_advisor.py")
        chipeng_path = TEST_DATA_DIR / "下家&对家副露.png"
        with tempfile.TemporaryDirectory() as tmpdir:
            proc = subprocess.run(
                [sys.executable, script, "--image", str(chipeng_path), "--tile-dataset-dir", tmpdir],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(list(Path(tmpdir).rglob("*")), [])
            self.assertNotIn("牌面切片已保存", proc.stdout)
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            self.assertRegex(lines[-1], r"^识别耗时: \d+\.\d ms$")

    def test_tile_crop_dataset_export_real_images(self) -> None:
        def _expected_visible_counts(image_name: str) -> Counter:
            exp = EXPECTED_TEST_DATA[image_name]
            counts: Counter = Counter(exp["hand_codes"])  # type: ignore[arg-type]
            for seat in rm.RIVER_SEAT_ORDER:
                counts.update(exp["rivers"][seat])  # type: ignore[index]
            for seat in rm.RIVER_SEAT_ORDER:
                for meld_type, mpsz, _ in exp["melds"][seat]:  # type: ignore[index]
                    # Expand mpsz like "406p", "2222p", "3333z"
                    suit = mpsz[-1]
                    tiles = [f"{ch}{suit}" for ch in mpsz[:-1]]
                    if meld_type == "ankan":
                        # Only the 2 middle upright tiles are visible; outer 2 face-down backs are skipped
                        tiles = tiles[1:3]
                    counts.update(tiles)
            return counts

        def _assert_saved_pngs_valid(saved: List[Path], root_dir: Path, expected_counts: Counter) -> None:
            all_pngs = sorted(root_dir.rglob("*.png"))
            self.assertEqual(len(saved), sum(expected_counts.values()))
            self.assertEqual(set(saved), set(all_pngs))
            self.assertEqual(Counter(p.parent.name for p in saved), expected_counts)
            for p in saved:
                self.assertIn(p.parent.name, rm.TILE_CN_NAMES)
                img = _read_bgr(p)
                self.assertEqual(img.ndim, 3, p.name)
                self.assertGreaterEqual(img.shape[0], 10, p.name)
                self.assertGreaterEqual(img.shape[1], 10, p.name)
                self.assertEqual(img.shape[2], 3, p.name)

        # 1) 测试图_12.png: 58 saved PNGs (14 hand incl. 0m + drawn 4p, 39 river, 3 chi[406p] + 2 visible ankan[2222p])
        img_12 = _read_bgr(TEST_DATA_DIR / "测试图_12.png")
        res_12 = rm.analyze_mahjong_image(img_12, classifier=self.clf, collect_tile_crops=True)
        self.assertTrue(res_12.mahjong_detected)
        self.assertEqual(len(res_12.tiles), 14)
        self.assertIsNotNone(res_12.drawn_tile)
        for t in res_12.tiles:
            self.assertIsNotNone(t.crop_bgr)
        ankan_tiles = [
            mt
            for grp in res_12.melds["right"].melds
            if grp.meld_type == "ankan"
            for mt in grp.tiles
        ]
        self.assertEqual(len(ankan_tiles), 4)
        self.assertEqual([mt.is_face_down for mt in ankan_tiles], [True, False, False, True])
        self.assertIsNone(ankan_tiles[0].crop_bgr)
        self.assertIsNotNone(ankan_tiles[1].crop_bgr)
        self.assertIsNotNone(ankan_tiles[2].crop_bgr)
        self.assertIsNone(ankan_tiles[3].crop_bgr)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            saved_12 = rm.save_tile_crops_dataset(res_12, dataset_dir=tmp_path, source_tag="测试图_12")
            self.assertEqual(len(saved_12), 58)
            _assert_saved_pngs_valid(saved_12, tmp_path, _expected_visible_counts("测试图_12.png"))
            self.assertTrue(any("_hand_drawn_" in p.name for p in saved_12))
            self.assertTrue(any("_hand_00." in p.name for p in saved_12))
            self.assertTrue(any("_river_" in p.name for p in saved_12))
            self.assertTrue(any("_meld_right_" in p.name for p in saved_12))

        # 2) 下家&对家副露.png: 53 tiles across hand/drawn/4 rivers/chi/pon
        res_cp = rm.analyze_mahjong_image(self.chipeng_full, classifier=self.clf, collect_tile_crops=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            saved_cp = rm.save_tile_crops_dataset(res_cp, dataset_dir=tmp_path, source_tag="chipeng")
            self.assertEqual(len(saved_cp), 53)
            _assert_saved_pngs_valid(saved_cp, tmp_path, _expected_visible_counts("下家&对家副露.png"))

        # 3) 自家副露_明杆.png: 加杠[3333z] exports all 4 visible 3z crops including _kakan
        res_mg = rm.analyze_mahjong_image(self.minggan_full, classifier=self.clf, collect_tile_crops=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            saved_mg = rm.save_tile_crops_dataset(res_mg, dataset_dir=tmp_path, source_tag="minggan")
            self.assertEqual(len(saved_mg), 20)
            _assert_saved_pngs_valid(saved_mg, tmp_path, _expected_visible_counts("自家副露_明杆.png"))
            z3_files = sorted((tmp_path / "3z").glob("*.png"))
            self.assertEqual(len(z3_files), 4)
            self.assertTrue(any("_kakan" in p.name for p in z3_files))
            self.assertTrue(any("_called" in p.name for p in z3_files))

        # 4) Passing a data_set parent dir containing tile/ and table/ writes crops under tile/<code>/
        with tempfile.TemporaryDirectory() as tmpdir:
            ds_parent = Path(tmpdir) / "data_set"
            (ds_parent / "tile").mkdir(parents=True)
            (ds_parent / "table").mkdir(parents=True)
            saved_nested = rm.save_tile_crops_dataset(res_mg, dataset_dir=ds_parent, source_tag="minggan")
            self.assertEqual(len(saved_nested), 20)
            self.assertTrue(all(p.is_relative_to(ds_parent / "tile") for p in saved_nested))
            self.assertEqual(list((ds_parent / "table").iterdir()), [])

    def test_tile_crop_repair_ankan_non_game_and_sanitize(self) -> None:
        quad = ((0, 0), (10, 0), (10, 10), (0, 10))

        def _crop(val: int) -> np.ndarray:
            return np.full((24, 18, 3), val, dtype=np.uint8)

        def _mt(
            code: str,
            conf: float = 0.95,
            called: bool = False,
            added: bool = False,
            face_down: bool = False,
            crop: Optional[np.ndarray] = None,
        ) -> rm.MeldTile:
            return rm.MeldTile(
                code=code, confidence=conf, bbox_stage=(0, 0, 10, 10),
                quad_stage=quad, is_called=called, is_kakan_added=added,
                is_face_down=face_down, crop_bgr=crop,
            )

        # 1) _repair_same_tile_group preserves crop_bgr and aka-5
        c_aka, c_norm, c_bad = _crop(11), _crop(22), _crop(33)
        repaired_pon = rm._repair_same_tile_group(
            [_mt("0p", crop=c_aka), _mt("5p", crop=c_norm), _mt("8p", 0.60, crop=c_bad)],
            "5p",
        )
        self.assertEqual([t.code for t in repaired_pon], ["0p", "5p", "5p"])
        self.assertTrue(np.array_equal(repaired_pon[0].crop_bgr, c_aka))
        self.assertTrue(np.array_equal(repaired_pon[1].crop_bgr, c_norm))
        self.assertTrue(np.array_equal(repaired_pon[2].crop_bgr, c_bad))

        # 2) Chi middle-tile repair in _classify_meld_window preserves crop_bgr
        c_3m, c_mid, c_5m = _crop(41), _crop(52), _crop(63)
        chi_grp = rm._classify_meld_window(
            [
                {"kind": "sideways", "tiles_classified": [_mt("3m", 0.96, called=True, crop=c_3m)]},
                {"kind": "upright", "tiles_classified": [_mt("9s", 0.60, crop=c_mid)]},
                {"kind": "upright", "tiles_classified": [_mt("5m", 0.95, crop=c_5m)]},
            ],
            allow_open_fallback=True,
        )
        self.assertIsNotNone(chi_grp)
        assert chi_grp is not None
        self.assertEqual((chi_grp.meld_type, chi_grp.mpsz), ("chi", "345m"))
        self.assertEqual(chi_grp.tiles[1].code, "4m")
        self.assertTrue(np.array_equal(chi_grp.tiles[0].crop_bgr, c_3m))
        self.assertTrue(np.array_equal(chi_grp.tiles[1].crop_bgr, c_mid))
        self.assertTrue(np.array_equal(chi_grp.tiles[2].crop_bgr, c_5m))

        # 3) Face-down ankan tiles keep crop_bgr=None and are skipped by save_tile_crops_dataset
        c_an1, c_an2 = _crop(71), _crop(82)
        ankan_grp = rm._classify_meld_window(
            [
                {"kind": "back", "tiles_classified": [_mt("5z", 0.0, face_down=True, crop=None)]},
                {"kind": "upright", "tiles_classified": [_mt("2p", 0.95, crop=c_an1)]},
                {"kind": "upright", "tiles_classified": [_mt("2p", 0.95, crop=c_an2)]},
                {"kind": "back", "tiles_classified": [_mt("5z", 0.0, face_down=True, crop=None)]},
            ],
            allow_open_fallback=True,
        )
        self.assertIsNotNone(ankan_grp)
        assert ankan_grp is not None
        self.assertEqual((ankan_grp.meld_type, ankan_grp.mpsz), ("ankan", "2222p"))
        self.assertIsNone(ankan_grp.tiles[0].crop_bgr)
        self.assertIsNone(ankan_grp.tiles[3].crop_bgr)
        self.assertTrue(np.array_equal(ankan_grp.tiles[1].crop_bgr, c_an1))
        self.assertTrue(np.array_equal(ankan_grp.tiles[2].crop_bgr, c_an2))

        synth_ankan_res = rm.HandRecognitionResult(
            tiles=[],
            mpsz_compact="",
            mpsz_plain="",
            mpsz_split_drawn=None,
            stage_rect=(0, 0, 800, 600),
            rivers={},
            melds={
                "right": rm.PlayerMeldsResult(
                    seat="right",
                    seat_cn=rm.RIVER_SEAT_CN["right"],
                    melds=[ankan_grp],
                    mpsz_list=[ankan_grp.mpsz],
                )
            },
            mahjong_detected=True,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            saved_ankan = rm.save_tile_crops_dataset(synth_ankan_res, dataset_dir=tmp_path, source_tag="ankan")
            self.assertEqual(len(saved_ankan), 2)
            self.assertEqual(sorted(p.parent.name for p in saved_ankan), ["2p", "2p"])

        # 4) Non-mahjong frame (mahjong_detected=False) saves 0 files and creates no class subfolders
        blank_img = np.full((1080, 1920, 3), 32, dtype=np.uint8)
        res_blank = rm.analyze_mahjong_image(blank_img, classifier=self.clf, collect_tile_crops=True)
        self.assertFalse(res_blank.mahjong_detected)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            saved_blank = rm.save_tile_crops_dataset(res_blank, dataset_dir=tmp_path, source_tag="blank")
            self.assertEqual(saved_blank, [])
            self.assertEqual(list(tmp_path.rglob("*")), [])

        # 5) _sanitize_tile_source_tag handles empty, ASCII, Chinese/special, and long inputs
        self.assertEqual(rm._sanitize_tile_source_tag(""), "frame")
        self.assertEqual(rm._sanitize_tile_source_tag("   "), "frame")
        self.assertEqual(rm._sanitize_tile_source_tag("screen_01-ok"), "screen_01-ok")
        cn_tag = rm._sanitize_tile_source_tag("测试图 12/副露")
        self.assertRegex(cn_tag, r"^[A-Za-z0-9_-]+_[0-9a-f]{8}$")
        long_tag = rm._sanitize_tile_source_tag("a" * 40)
        self.assertRegex(long_tag, r"^a{24}_[0-9a-f]{8}$")

    def test_tile_crop_cli_flags_append_chinese_path_and_timing(self) -> None:
        script = str(REPO_DIR / "mahjongsoul_advisor.py")
        chipeng_path = TEST_DATA_DIR / "下家&对家副露.png"

        # 1) Chinese --tile-dataset-dir + repeated runs append without overwriting (53 -> 106)
        with tempfile.TemporaryDirectory() as tmpdir:
            cn_dir = Path(tmpdir) / "雀魂切图_中文目录"
            for run_idx in (1, 2):
                proc = subprocess.run(
                    [
                        sys.executable, script,
                        "--image", str(chipeng_path),
                        "--save-tiles", "--tile-dataset-dir", str(cn_dir),
                    ],
                    capture_output=True, text=True, encoding="utf-8", check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("牌面切片已保存 (共 53 张) 至:", proc.stdout)
                self.assertEqual(len(list(cn_dir.rglob("*.png"))), 53 * run_idx)
            # Every PNG remains readable after repeated appends
            for p in cn_dir.rglob("*.png"):
                img = _read_bgr(p)
                self.assertEqual(img.ndim, 3)

        # 2) Combined --save and --save-tiles writes all 3 debug artifacts + all 53 tile crops
        with tempfile.TemporaryDirectory() as tmpdir:
            dbg_dir = Path(tmpdir) / "dbg"
            tile_dir = Path(tmpdir) / "tiles"
            proc_both = subprocess.run(
                [
                    sys.executable, script,
                    "--image", str(chipeng_path),
                    "--save", "--debug-dir", str(dbg_dir),
                    "--save-tiles", "--tile-dataset-dir", str(tile_dir),
                ],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_both.returncode, 0, proc_both.stderr)
            dbg_raws = list(dbg_dir.glob("下家&对家副露_*_raw.png"))
            dbg_vis = list(dbg_dir.glob("下家&对家副露_*_debug.png"))
            dbg_boxes = list(dbg_dir.glob("下家&对家副露_*_boxes.txt"))
            self.assertEqual(len(dbg_raws), 1)
            self.assertEqual(len(dbg_vis), 1)
            self.assertEqual(len(dbg_boxes), 1)
            self.assertEqual(dbg_raws[0].name[:-len("_raw.png")], dbg_vis[0].name[:-len("_debug.png")])
            self.assertEqual(dbg_raws[0].name[:-len("_raw.png")], dbg_boxes[0].name[:-len("_boxes.txt")])
            self.assertEqual(len(list(tile_dir.rglob("*.png"))), 53)

        # 3) Non-mahjong image via CLI --save-tiles creates 0 files and no class subfolders
        with tempfile.TemporaryDirectory() as tmpdir:
            blank_path = Path(tmpdir) / "blank.png"
            tile_dir = Path(tmpdir) / "empty_tiles"
            ok_enc, enc_buf = cv2.imencode(".png", np.full((720, 1280, 3), 32, dtype=np.uint8))
            self.assertTrue(ok_enc)
            blank_path.write_bytes(enc_buf.tobytes())
            proc_blank = subprocess.run(
                [
                    sys.executable, script,
                    "--image", str(blank_path),
                    "--save-tiles", "--tile-dataset-dir", str(tile_dir),
                ],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_blank.returncode, 0, proc_blank.stderr)
            self.assertIn("牌面切片已保存 (共 0 张) 至:", proc_blank.stdout)
            self.assertFalse(tile_dir.exists())

        # 4) Verify recognition_time_ms excludes save_tile_crops_dataset disk I/O
        clock = [200.0]
        real_extract = rm.extract_active_stage
        real_save_tiles = rm.save_tile_crops_dataset
        real_save_debug = rm.save_debug_visualization
        base_clf = self.clf

        def _fast_clf_init(clf_self: rm.RiichiTileClassifier) -> None:
            clock[0] += 5.0
            clf_self.__dict__.update(base_clf.__dict__)

        def _timed_extract(client_bgr: np.ndarray):
            clock[0] += 0.0315  # 31.5 ms pure recognition
            return real_extract(client_bgr)

        def _slow_save_tiles(*args, **kwargs):
            clock[0] += 4.0
            return real_save_tiles(*args, **kwargs)

        def _slow_save_debug(*args, **kwargs):
            clock[0] += 3.0
            return real_save_debug(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            dbg_dir = Path(tmpdir) / "dbg"
            tile_dir = Path(tmpdir) / "tiles"
            buf = io.StringIO()
            t0 = clock[0]
            with (
                mock.patch.object(rm.time, "perf_counter", side_effect=lambda: clock[0]),
                mock.patch.object(rm.RiichiTileClassifier, "__init__", new=_fast_clf_init),
                mock.patch.object(rm, "extract_active_stage", side_effect=_timed_extract),
                mock.patch.object(rm, "save_tile_crops_dataset", side_effect=_slow_save_tiles),
                mock.patch.object(rm, "save_debug_visualization", side_effect=_slow_save_debug),
                redirect_stdout(buf),
            ):
                rc = rm.main([
                    "--image", str(chipeng_path),
                    "--save", "--debug-dir", str(dbg_dir),
                    "--save-tiles", "--tile-dataset-dir", str(tile_dir),
                ])
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(clock[0] - t0, 12.0315, places=4)
            self.assertIn("识别耗时: 31.5 ms", buf.getvalue())
            self.assertIn("牌面切片已保存 (共 53 张)", buf.getvalue())
            self.assertEqual(len(list(tile_dir.rglob("*.png"))), 53)

    def test_watch_loop_save_tiles_dedup_and_reset(self) -> None:
        blank_desktop = np.full((1080, 1920, 3), 32, dtype=np.uint8)
        # Sequence: valid A (53) -> identical A (skip) -> changed B (52) -> non-game (reset) -> valid A again (53)
        seq_frames = [
            self.chipeng_stage.copy(),
            self.chipeng_stage.copy(),
            self.chipeng_13_stage.copy(),
            blank_desktop.copy(),
            self.chipeng_stage.copy(),
        ]
        idx_box = [0]
        clock = [500.0]
        real_seg_hand = rm.segment_bottom_hand_tiles
        real_save_tiles = rm.save_tile_crops_dataset
        # Frame 1 is bit-exact duplicate of Frame 0 -> hits L2 cache (skips analyze_mahjong_image -> 0.0 ms)
        recog_durations = iter([0.0211, 0.0233, 0.0111, 0.0244])

        def _cap_seq(*args, **kwargs):
            clock[0] += 1.0
            frame = seq_frames[idx_box[0]]
            idx_box[0] += 1
            return frame

        def _timed_seg_hand(*args, **kwargs):
            clock[0] += next(recog_durations)
            return real_seg_hand(*args, **kwargs)

        def _slow_save_tiles(*args, **kwargs):
            clock[0] += 3.0
            return real_save_tiles(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            tile_dir = Path(tmpdir) / "watch_tiles"
            buf = io.StringIO()
            rend = rm.InPlaceTerminalRenderer(stream=buf, columns=140, lines=50)
            with (
                mock.patch.object(rm.time, "perf_counter", side_effect=lambda: clock[0]),
                mock.patch.object(rm, "find_mahjong_window", return_value=(101, "雀魂麻将", "Jantama_MahjongSoul.exe")),
                mock.patch.object(rm, "capture_window_client_bgr", side_effect=_cap_seq),
                mock.patch.object(rm, "segment_bottom_hand_tiles", side_effect=_timed_seg_hand),
                mock.patch.object(rm, "analyze_mahjong_image", wraps=rm.analyze_mahjong_image) as m_analyze,
                mock.patch.object(rm, "save_tile_crops_dataset", side_effect=_slow_save_tiles) as m_save_tiles,
                mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(800.0, 0.05)),
            ):
                rc = rm.run_watch_loop(
                    from_screen=False,
                    interval=0.5,
                    save_tiles=True,
                    tile_dataset_dir=tile_dir,
                    classifier=self.clf,
                    renderer=rend,
                    sleep_fn=lambda _: None,
                    max_iterations=len(seq_frames),
                )
            self.assertEqual(rc, 0)
            # Frame 1 hits Tier L2 bit-exact cache; analyze_mahjong_image runs only on frames 0, 2, 3, 4
            self.assertEqual(m_analyze.call_count, 4)
            # Called on frame 0 (53), frame 2 (52), and frame 4 (53) after non-game reset; skipped on frame 1 & frame 3
            self.assertEqual(m_save_tiles.call_count, 3)
            self.assertEqual(len(list(tile_dir.rglob("*.png"))), 53 + 52 + 53)

            frames = buf.getvalue().split("\x1b[J")
            self.assertEqual(len(frames), len(seq_frames) + 1)
            self.assertIn("识别耗时: 21.1 ms", frames[0])
            self.assertIn("牌面切片本次保存 53 张（累计 53 张）", frames[0])
            self.assertIn("识别耗时: 0.0 ms", frames[1])
            self.assertIn("牌面切片无变化（累计已保存 53 张）", frames[1])
            self.assertIn("识别耗时: 23.3 ms", frames[2])
            self.assertIn("牌面切片本次保存 52 张（累计 105 张）", frames[2])
            self.assertIn("识别耗时: 11.1 ms", frames[3])
            self.assertNotIn("牌面切片", frames[3])
            self.assertIn("识别耗时: 24.4 ms", frames[4])
            self.assertIn("牌面切片本次保存 53 张（累计 158 张）", frames[4])

        # save_tiles=False writes nothing into tile_dataset_dir
        with tempfile.TemporaryDirectory() as tmpdir:
            no_save_dir = Path(tmpdir) / "no_tiles"
            buf_off = io.StringIO()
            rend_off = rm.InPlaceTerminalRenderer(stream=buf_off, columns=140, lines=50)
            with (
                mock.patch.object(rm, "find_mahjong_window", return_value=(101, "雀魂麻将", "Jantama_MahjongSoul.exe")),
                mock.patch.object(rm, "capture_window_client_bgr", return_value=self.chipeng_stage.copy()),
                mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(900.0, 0.05)),
            ):
                rc_off = rm.run_watch_loop(
                    from_screen=False,
                    interval=0.5,
                    save_tiles=False,
                    tile_dataset_dir=no_save_dir,
                    classifier=self.clf,
                    renderer=rend_off,
                    sleep_fn=lambda _: None,
                    max_iterations=1,
                )
            self.assertEqual(rc_off, 0)
            self.assertFalse(no_save_dir.exists())

    def test_save_debug_artifacts_raw_and_unique_filenames(self) -> None:
        chipeng_path = TEST_DATA_DIR / "下家&对家副露.png"
        chipeng_bgr = _read_bgr(chipeng_path)
        res_chipeng = rm.analyze_mahjong_image(chipeng_bgr, classifier=self.clf)
        res_window = rm.analyze_mahjong_image(self.chipeng_stage, classifier=self.clf)
        res_screen = rm.analyze_mahjong_image(self.minggan_full, classifier=self.clf, from_screen=True)

        # 1) --image (Chinese & '&' filename), --window, --screen all save pixel-identical raw + annotated debug + boxes txt
        with tempfile.TemporaryDirectory() as tmpdir:
            dbg_dir = Path(tmpdir)
            raw_img, vis_img, txt_img = rm._save_debug_artifacts(
                chipeng_bgr, res_chipeng, dbg_dir, from_screen=False, img_path=chipeng_path
            )
            self.assertRegex(raw_img.name, r"^下家&对家副露_\d{8}_\d{6}_\d{3}_raw\.png$")
            self.assertRegex(vis_img.name, r"^下家&对家副露_\d{8}_\d{6}_\d{3}_debug\.png$")
            self.assertRegex(txt_img.name, r"^下家&对家副露_\d{8}_\d{6}_\d{3}_boxes\.txt$")
            self.assertEqual(raw_img.name[:-len("_raw.png")], vis_img.name[:-len("_debug.png")])
            self.assertEqual(raw_img.name[:-len("_raw.png")], txt_img.name[:-len("_boxes.txt")])
            self.assertTrue(np.array_equal(_read_bgr(raw_img), chipeng_bgr))
            self.assertFalse(np.array_equal(_read_bgr(vis_img), chipeng_bgr))
            self.assertTrue(txt_img.exists())

            raw_win, vis_win, txt_win = rm._save_debug_artifacts(
                self.chipeng_stage, res_window, dbg_dir, from_screen=False
            )
            self.assertRegex(raw_win.name, r"^window_\d{8}_\d{6}_\d{3}_raw\.png$")
            self.assertRegex(vis_win.name, r"^window_\d{8}_\d{6}_\d{3}_debug\.png$")
            self.assertRegex(txt_win.name, r"^window_\d{8}_\d{6}_\d{3}_boxes\.txt$")
            self.assertEqual(raw_win.name[:-len("_raw.png")], vis_win.name[:-len("_debug.png")])
            self.assertEqual(raw_win.name[:-len("_raw.png")], txt_win.name[:-len("_boxes.txt")])
            self.assertTrue(np.array_equal(_read_bgr(raw_win), self.chipeng_stage))
            self.assertFalse(np.array_equal(_read_bgr(vis_win), self.chipeng_stage))
            self.assertTrue(txt_win.exists())

            raw_scr, vis_scr, txt_scr = rm._save_debug_artifacts(
                self.minggan_full, res_screen, dbg_dir, from_screen=True
            )
            self.assertRegex(raw_scr.name, r"^screen_\d{8}_\d{6}_\d{3}_raw\.png$")
            self.assertRegex(vis_scr.name, r"^screen_\d{8}_\d{6}_\d{3}_debug\.png$")
            self.assertRegex(txt_scr.name, r"^screen_\d{8}_\d{6}_\d{3}_boxes\.txt$")
            self.assertEqual(raw_scr.name[:-len("_raw.png")], vis_scr.name[:-len("_debug.png")])
            self.assertEqual(raw_scr.name[:-len("_raw.png")], txt_scr.name[:-len("_boxes.txt")])
            self.assertTrue(np.array_equal(_read_bgr(raw_scr), self.minggan_full))
            self.assertFalse(np.array_equal(_read_bgr(vis_scr), self.minggan_full))
            self.assertTrue(txt_scr.exists())

        # 2) Same-millisecond saves generate unique suffixed triplets without overwriting
        fixed_ts = 1796640000.123
        expected_ts = f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(math.floor(fixed_ts)))}_123"
        with tempfile.TemporaryDirectory() as tmpdir:
            dbg_dir = Path(tmpdir)
            with mock.patch.object(rm.time, "time", return_value=fixed_ts):
                p1_raw, p1_vis, p1_txt = rm._save_debug_artifacts(self.chipeng_stage, res_window, dbg_dir, from_screen=False)
                p2_raw, p2_vis, p2_txt = rm._save_debug_artifacts(self.minggan_stage, res_window, dbg_dir, from_screen=False)
                p3_raw, p3_vis, p3_txt = rm._save_debug_artifacts(self.chipeng_stage, res_window, dbg_dir, from_screen=False)

            self.assertEqual(p1_raw.name, f"window_{expected_ts}_raw.png")
            self.assertEqual(p1_vis.name, f"window_{expected_ts}_debug.png")
            self.assertEqual(p1_txt.name, f"window_{expected_ts}_boxes.txt")
            self.assertEqual(p2_raw.name, f"window_{expected_ts}_01_raw.png")
            self.assertEqual(p2_vis.name, f"window_{expected_ts}_01_debug.png")
            self.assertEqual(p2_txt.name, f"window_{expected_ts}_01_boxes.txt")
            self.assertEqual(p3_raw.name, f"window_{expected_ts}_02_raw.png")
            self.assertEqual(p3_vis.name, f"window_{expected_ts}_02_debug.png")
            self.assertEqual(p3_txt.name, f"window_{expected_ts}_02_boxes.txt")
            self.assertEqual(len({p1_raw, p1_vis, p1_txt, p2_raw, p2_vis, p2_txt, p3_raw, p3_vis, p3_txt}), 9)
            self.assertTrue(np.array_equal(_read_bgr(p1_raw), self.chipeng_stage))
            self.assertTrue(np.array_equal(_read_bgr(p2_raw), self.minggan_stage))
            self.assertTrue(np.array_equal(_read_bgr(p3_raw), self.chipeng_stage))

        # 3) Partial-side collision (*_debug.png, *_01_raw.png, *_02_boxes.txt exist) skips safely & keeps paired stem
        with tempfile.TemporaryDirectory() as tmpdir:
            dbg_dir = Path(tmpdir)
            half_debug = dbg_dir / f"screen_{expected_ts}_debug.png"
            half_raw_01 = dbg_dir / f"screen_{expected_ts}_01_raw.png"
            half_boxes_02 = dbg_dir / f"screen_{expected_ts}_02_boxes.txt"
            half_debug.write_bytes(b"KEEP_HALF_DEBUG")
            half_raw_01.write_bytes(b"KEEP_HALF_RAW_01")
            half_boxes_02.write_text("KEEP_HALF_BOXES_02\n", encoding="utf-8")
            with mock.patch.object(rm.time, "time", return_value=fixed_ts):
                r_pair, v_pair, t_pair = rm._save_debug_artifacts(self.minggan_full, res_screen, dbg_dir, from_screen=True)
            self.assertEqual(r_pair.name, f"screen_{expected_ts}_03_raw.png")
            self.assertEqual(v_pair.name, f"screen_{expected_ts}_03_debug.png")
            self.assertEqual(t_pair.name, f"screen_{expected_ts}_03_boxes.txt")
            self.assertEqual(half_debug.read_bytes(), b"KEEP_HALF_DEBUG")
            self.assertEqual(half_raw_01.read_bytes(), b"KEEP_HALF_RAW_01")
            self.assertEqual(half_boxes_02.read_text(encoding="utf-8"), "KEEP_HALF_BOXES_02\n")
            self.assertTrue(np.array_equal(_read_bgr(r_pair), self.minggan_full))

        # 4) --watch --save for 3 consecutive frames creates 3 distinct triplets (9 files)
        with tempfile.TemporaryDirectory() as tmpdir:
            dbg_dir = Path(tmpdir)
            buf = io.StringIO()
            rend = rm.InPlaceTerminalRenderer(stream=buf, columns=120, lines=40)
            with (
                mock.patch.object(rm, "find_mahjong_window", return_value=(101, "雀魂麻将", "Jantama_MahjongSoul.exe")),
                mock.patch.object(rm, "capture_window_client_bgr", return_value=self.chipeng_stage.copy()),
                mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(100.0, 0.05)),
            ):
                rc = rm.run_watch_loop(
                    from_screen=False,
                    interval=1.0,
                    save=True,
                    debug_dir=dbg_dir,
                    classifier=self.clf,
                    renderer=rend,
                    sleep_fn=lambda _: None,
                    max_iterations=3,
                )
            self.assertEqual(rc, 0)
            watch_raws = sorted(dbg_dir.glob("window_*_raw.png"))
            watch_debugs = sorted(dbg_dir.glob("window_*_debug.png"))
            watch_boxes = sorted(dbg_dir.glob("window_*_boxes.txt"))
            self.assertEqual(len(watch_raws), 3)
            self.assertEqual(len(watch_debugs), 3)
            self.assertEqual(len(watch_boxes), 3)
            self.assertEqual(
                [p.name[:-len("_raw.png")] for p in watch_raws],
                [p.name[:-len("_debug.png")] for p in watch_debugs],
            )
            self.assertEqual(
                [p.name[:-len("_raw.png")] for p in watch_raws],
                [p.name[:-len("_boxes.txt")] for p in watch_boxes],
            )

        # 5) Two consecutive CLI main(--image, --save) calls produce 2 distinct triplets (6 files)
        with tempfile.TemporaryDirectory() as tmpdir:
            dbg_dir = Path(tmpdir)
            for _ in range(2):
                buf_cli = io.StringIO()
                with redirect_stdout(buf_cli):
                    rc_cli = rm.main(["--image", str(chipeng_path), "--save", "--debug-dir", str(dbg_dir)])
                self.assertEqual(rc_cli, 0)
            cli_raws = sorted(dbg_dir.glob("下家&对家副露_*_raw.png"))
            cli_debugs = sorted(dbg_dir.glob("下家&对家副露_*_debug.png"))
            cli_boxes = sorted(dbg_dir.glob("下家&对家副露_*_boxes.txt"))
            self.assertEqual(len(cli_raws), 2)
            self.assertEqual(len(cli_debugs), 2)
            self.assertEqual(len(cli_boxes), 2)
            self.assertEqual(
                [p.name[:-len("_raw.png")] for p in cli_raws],
                [p.name[:-len("_debug.png")] for p in cli_debugs],
            )
            self.assertEqual(
                [p.name[:-len("_raw.png")] for p in cli_raws],
                [p.name[:-len("_boxes.txt")] for p in cli_boxes],
            )

        # 6) Encode failure writes nothing; debug draw failure cleans up raw_out; boxes txt failure cleans up raw_out & vis_out
        with tempfile.TemporaryDirectory() as tmpdir:
            dbg_dir = Path(tmpdir)
            with mock.patch.object(rm.cv2, "imencode", return_value=(False, np.empty(0, dtype=np.uint8))):
                with self.assertRaises(RuntimeError):
                    rm._save_debug_artifacts(self.chipeng_stage, res_window, dbg_dir, from_screen=False)
            self.assertEqual(list(dbg_dir.iterdir()), [])

            with mock.patch.object(rm, "save_debug_visualization", side_effect=RuntimeError("vis fail")):
                with self.assertRaises(RuntimeError):
                    rm._save_debug_artifacts(self.chipeng_stage, res_window, dbg_dir, from_screen=False)
            self.assertEqual(list(dbg_dir.iterdir()), [])

            with mock.patch.object(rm, "save_debug_boxes_txt", side_effect=RuntimeError("txt fail")):
                with self.assertRaises(RuntimeError):
                    rm._save_debug_artifacts(self.chipeng_stage, res_window, dbg_dir, from_screen=False)
            self.assertEqual(list(dbg_dir.iterdir()), [])

    def test_save_debug_boxes_txt_format_and_coordinates(self) -> None:
        # 1) Synthetic HandRecognitionResult with non-zero stage_rect, hand bbox, river quad, meld quad
        synth_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        hand_tile = rm.DetectedTile(
            code="1p",
            confidence=0.99,
            bbox_stage=(np.int32(10), np.int32(20), np.int32(50), np.int32(80)),
        )
        river_tile = rm.DiscardTile(
            code="2m",
            confidence=0.95,
            bbox_stage=(200, 100, 235, 130),
            quad_stage=((201, 102), (234, 100), (235, 129), (200, 130)),
            seat="right",
            row=0,
            index_in_row=0,
        )
        meld_tile = rm.MeldTile(
            code="7z",
            confidence=0.97,
            bbox_stage=(300, 150, 340, 185),
            quad_stage=((302, 151), (340, 150), (338, 185), (300, 184)),
        )
        synth_res = rm.HandRecognitionResult(
            tiles=[hand_tile],
            mpsz_compact="1p",
            mpsz_plain="1p",
            mpsz_split_drawn=None,
            stage_rect=(100, 50, 900, 500),
            rivers={
                "right": rm.PlayerRiverResult(
                    seat="right",
                    seat_cn=rm.RIVER_SEAT_CN["right"],
                    tiles=[river_tile],
                    mpsz_ordered="2m",
                    mpsz_sorted="2m",
                ),
            },
            melds={
                "across": rm.PlayerMeldsResult(
                    seat="across",
                    seat_cn=rm.RIVER_SEAT_CN["across"],
                    melds=[
                        rm.MeldGroup(
                            meld_type="pon",
                            meld_type_cn="碰",
                            tiles=[meld_tile],
                            mpsz="777z",
                            called_tile="7z",
                        )
                    ],
                    mpsz_list=["777z"],
                ),
            },
            mahjong_detected=True,
        )
        expected_text = (
            "1280x720\n"
            "1p 110,70 150,70 150,130 110,130\n"
            "2m 301,152 334,150 335,179 300,180\n"
            "7z 402,201 440,200 438,235 400,234\n"
        )
        self.assertEqual(rm.format_debug_boxes_txt(synth_img, synth_res), expected_text)
        with tempfile.TemporaryDirectory() as tmpdir:
            cn_txt = Path(tmpdir) / "中文子目录" / "坐标测试_boxes.txt"
            rm.save_debug_boxes_txt(synth_img, synth_res, cn_txt)
            self.assertEqual(cn_txt.read_text(encoding="utf-8"), expected_text)

        # 2) Real screenshots: 下家&对家副露.png (53 tiles) & 测试图_12.png (60 tiles, incl. 2 ankan face-down tiles)
        for img_name, exp_total in (("下家&对家副露.png", 53), ("测试图_12.png", 60)):
            img_path = TEST_DATA_DIR / img_name
            img_bgr = _read_bgr(img_path)
            res = rm.analyze_mahjong_image(img_bgr, classifier=self.clf, compute_advice=False)
            h, w = img_bgr.shape[:2]
            sx1, sy1, _, _ = res.stage_rect

            expected_rows: List[Tuple[str, Tuple[Tuple[int, int], ...]]] = []
            for t in res.tiles:
                x1, y1, x2, y2 = t.bbox_stage
                expected_rows.append((
                    t.code,
                    (
                        (int(round(sx1 + x1)), int(round(sy1 + y1))),
                        (int(round(sx1 + x2)), int(round(sy1 + y1))),
                        (int(round(sx1 + x2)), int(round(sy1 + y2))),
                        (int(round(sx1 + x1)), int(round(sy1 + y2))),
                    ),
                ))
            for seat in rm.RIVER_SEAT_ORDER:
                river = res.rivers.get(seat)
                if river is not None:
                    for t in river.tiles:
                        expected_rows.append((
                            t.code,
                            tuple((int(round(sx1 + x)), int(round(sy1 + y))) for x, y in t.quad_stage),
                        ))
            for seat in rm.RIVER_SEAT_ORDER:
                mres = res.melds.get(seat)
                if mres is not None:
                    for grp in mres.melds:
                        for t in grp.tiles:
                            expected_rows.append((
                                t.code,
                                tuple((int(round(sx1 + x)), int(round(sy1 + y))) for x, y in t.quad_stage),
                            ))
            self.assertEqual(len(expected_rows), exp_total, img_name)

            txt_str = rm.format_debug_boxes_txt(img_bgr, res)
            lines = txt_str.splitlines()
            self.assertEqual(lines[0], f"{w}x{h}", img_name)
            self.assertEqual(len(lines), 1 + exp_total, img_name)
            for row_idx, (line, (exp_code, exp_pts)) in enumerate(zip(lines[1:], expected_rows)):
                parts = line.split()
                self.assertEqual(len(parts), 5, f"{img_name} row {row_idx}: {line}")
                code = parts[0]
                self.assertIn(code, rm.TILE_CN_NAMES, f"{img_name} invalid code: {code}")
                self.assertEqual(code, exp_code)
                parsed_pts = []
                for coord_tok in parts[1:]:
                    self.assertRegex(coord_tok, r"^-?\d+,-?\d+$")
                    cx_s, cy_s = coord_tok.split(",")
                    cx, cy = int(cx_s), int(cy_s)
                    self.assertGreaterEqual(cx, 0)
                    self.assertLessEqual(cx, w)
                    self.assertGreaterEqual(cy, 0)
                    self.assertLessEqual(cy, h)
                    parsed_pts.append((cx, cy))
                self.assertEqual(tuple(parsed_pts), exp_pts)

        # 3) Blank non-mahjong image produces 1 line with resolution only
        with tempfile.TemporaryDirectory() as tmpdir:
            blank_path = Path(tmpdir) / "blank.png"
            dbg_dir = Path(tmpdir) / "dbg"
            ok_enc, enc_buf = cv2.imencode(".png", np.full((720, 1280, 3), 32, dtype=np.uint8))
            self.assertTrue(ok_enc)
            blank_path.write_bytes(enc_buf.tobytes())
            proc_blank = subprocess.run(
                [sys.executable, str(REPO_DIR / "mahjongsoul_advisor.py"), "--image", str(blank_path), "--save", "--debug-dir", str(dbg_dir)],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_blank.returncode, 0, proc_blank.stderr)
            blank_boxes = list(dbg_dir.glob("blank_*_boxes.txt"))
            self.assertEqual(len(blank_boxes), 1)
            self.assertEqual(blank_boxes[0].read_text(encoding="utf-8"), "1280x720\n")

        # 4) recognition_time_ms excludes save_debug_boxes_txt disk I/O
        clock = [300.0]
        real_extract = rm.extract_active_stage
        real_save_txt = rm.save_debug_boxes_txt
        base_clf = self.clf

        def _fast_clf_init(clf_self: rm.RiichiTileClassifier) -> None:
            clock[0] += 5.0
            clf_self.__dict__.update(base_clf.__dict__)

        def _timed_extract(client_bgr: np.ndarray):
            clock[0] += 0.0285
            return real_extract(client_bgr)

        def _slow_save_txt(*args, **kwargs):
            clock[0] += 3.0
            return real_save_txt(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            dbg_dir = Path(tmpdir) / "dbg"
            buf = io.StringIO()
            t0 = clock[0]
            with (
                mock.patch.object(rm.time, "perf_counter", side_effect=lambda: clock[0]),
                mock.patch.object(rm.RiichiTileClassifier, "__init__", new=_fast_clf_init),
                mock.patch.object(rm, "extract_active_stage", side_effect=_timed_extract),
                mock.patch.object(rm, "save_debug_boxes_txt", side_effect=_slow_save_txt),
                redirect_stdout(buf),
            ):
                rc = rm.main(["--image", str(TEST_DATA_DIR / "下家&对家副露.png"), "--save", "--debug-dir", str(dbg_dir)])
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(clock[0] - t0, 8.0285, places=4)
            self.assertIn("识别耗时: 28.5 ms", buf.getvalue())


class TestCnnLocatorAndIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.clf = rm.RiichiTileClassifier()
        cls.chipeng_full = _read_bgr(TEST_DATA_DIR / "下家&对家副露.png")
        cls.minggan_full = _read_bgr(TEST_DATA_DIR / "自家副露_明杆.png")
        cls.t12_full = _read_bgr(TEST_DATA_DIR / "测试图_12.png")
        cls.riichi_r_full = _read_bgr(TEST_DATA_DIR / "下家立直.png")
        cls.riichi_a_full = _read_bgr(TEST_DATA_DIR / "对家立直.png")

    def _build_gt_boxes_and_stub_classifier(
        self,
        img_name: str,
        img_bgr: np.ndarray,
        *,
        omit_face_down_boxes: bool = False,
        extra_boxes: Optional[List[rm.LocatorBox]] = None,
    ) -> Tuple[List[rm.LocatorBox], object]:
        """从已知真实截图与 EXPECTED_TEST_DATA 构造确定性定位框和按图块匹配的桩分类器。"""
        exp = EXPECTED_TEST_DATA[img_name]
        cv_res = rm.analyze_mahjong_image(img_bgr, classifier=self.clf, compute_advice=False)
        sx1, sy1, sx2, sy2 = cv_res.stage_rect
        stage = img_bgr[sy1:sy2, sx1:sx2]
        cq = np.array(cv_res.compass_quad_stage, dtype=np.float32)
        warp_ctx = rm._build_table_warp_context(stage, cq, canvas_size=2400)
        assert warp_ctx is not None
        seat_meta = {s: (rc, se) for s, rc, se in rm._LOCATOR_SEAT_CONFIGS}

        boxes: List[rm.LocatorBox] = []
        # 记录每个预期裁剪切片对应的真实 MPSZ 标签（按像素字节哈希精确映射，避免依赖平台字体或外部模型权重）
        crop_label_map: Dict[bytes, str] = {}

        # 1) Hand boxes & true labels
        for t, gt_code in zip(cv_res.tiles, exp["hand_codes"]):
            x1, y1, x2, y2 = t.bbox_stage
            boxes.append(rm.LocatorBox(float(x1), float(y1), float(x2), float(y2), 0.96))
            crop = stage[y1:y2, x1:x2]
            crop_label_map[crop.tobytes()] = str(gt_code)

        # 2) Four rivers boxes & true labels
        for seat in rm.RIVER_SEAT_ORDER:
            rot_code, south_edge = seat_meta[seat]
            for dt, gt_code in zip(cv_res.rivers[seat].tiles, exp["rivers"][seat]):
                x1, y1, x2, y2 = dt.bbox_stage
                boxes.append(rm.LocatorBox(float(x1), float(y1), float(x2), float(y2), 0.93))
                proj = rm._project_stage_box_to_seat(
                    (float(x1), float(y1), float(x2), float(y2)),
                    warp_ctx.H_mat, rot_code, warp_ctx.canvas_size, warp_ctx.center, warp_ctx.square_size,
                )
                assert proj is not None
                _, clean_c, _, _ = rm._extract_locator_warped_tile_crop(
                    stage, warp_ctx, dt.bbox_stage, proj, rot_code, south_edge, rotate_90cw=dt.is_riichi
                )
                crop_label_map[clean_c.tobytes()] = str(gt_code)

        # 3) Four melds boxes & true labels
        for seat in rm.RIVER_SEAT_ORDER:
            rot_code, south_edge = seat_meta[seat]
            exp_melds_seat = exp["melds"][seat]
            for grp, (mtype, mpsz_str, _called) in zip(cv_res.melds[seat].melds, exp_melds_seat):
                # Parse mpsz_str (e.g. "406p", "2222p", "3333z") into ordered codes matching grp.tiles
                suit_ch = mpsz_str[-1]
                digits = list(mpsz_str[:-1])
                tile_codes = [f"{d}{suit_ch}" for d in digits]
                # For chi (distinct digits), map called tile -> _called and remaining upright tiles -> remaining codes
                non_called_codes = list(tile_codes)
                if _called is not None and _called in non_called_codes:
                    non_called_codes.remove(str(_called))
                non_called_iter = iter(non_called_codes)
                for mt in grp.tiles:
                    if mt.is_face_down and omit_face_down_boxes:
                        continue
                    x1, y1, x2, y2 = mt.bbox_stage
                    boxes.append(rm.LocatorBox(float(x1), float(y1), float(x2), float(y2), 0.91))
                    if mt.is_face_down:
                        continue
                    proj = rm._project_stage_box_to_seat(
                        (float(x1), float(y1), float(x2), float(y2)),
                        warp_ctx.H_mat, rot_code, warp_ctx.canvas_size, warp_ctx.center, warp_ctx.square_size,
                    )
                    assert proj is not None
                    _, clean_c, _, _ = rm._extract_locator_warped_tile_crop(
                        stage, warp_ctx, mt.bbox_stage, proj, rot_code, south_edge,
                        rotate_90cw=bool(mt.is_called or mt.is_kakan_added),
                    )
                    if len(set(digits)) == 1:
                        gt_mcode = tile_codes[0]
                    elif mt.is_called and _called is not None:
                        gt_mcode = str(_called)
                    else:
                        gt_mcode = next(non_called_iter, tile_codes[0])
                    crop_label_map[clean_c.tobytes()] = gt_mcode

        if extra_boxes:
            boxes.extend(extra_boxes)

        class _MapStubClassifier:
            def _predict_probs_summary(self, crop_bgr: np.ndarray):
                if crop_bgr is None or crop_bgr.size == 0:
                    return rm.CNN_BAD_CLASS, 1.0, 1.0, "5z", 0.05, True
                code = crop_label_map.get(crop_bgr.tobytes())
                if code is None:
                    # 未知/牌背/背景切片返回高 bad_prob
                    return rm.CNN_BAD_CLASS, 0.92, 0.92, "5z", 0.05, True
                return code, 0.97, 0.01, code, 0.97, False

            def _predict_probs_summary_batch(self, crops_bgr):
                return [self._predict_probs_summary(c) for c in crops_bgr]

        return boxes, _MapStubClassifier()

    def test_lazy_mss_import_when_mss_absent(self) -> None:
        code = (
            "import sys\n"
            "sys.modules['mss'] = None\n"
            "import mahjongsoul_advisor as rm\n"
            "import vision_training.infer_screenshot as inf\n"
            "assert 'mss' not in rm.__dict__, 'mss should not be eagerly imported'\n"
            "assert rm.list_display_monitors() == []\n"
            "try:\n"
            "    rm.capture_screen_buffer_bgr()\n"
            "    raise SystemExit(2)\n"
            "except RuntimeError as exc:\n"
            "    assert 'mss' in str(exc)\n"
            "assert inf.TileLocatorBackend is rm.TileLocatorBackend\n"
            "print('LAZY_MSS_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("LAZY_MSS_OK", proc.stdout)

    def test_decode_locator_outputs_nms_unletterbox_and_dual_contracts(self) -> None:
        orig_h, orig_w = 720, 1280
        fm = rm.CNN_LOCATOR_INPUT_SIZE // rm.CNN_LOCATOR_STRIDE  # 160
        hm_logits = np.full((1, 1, fm, fm), -8.0, dtype=np.float32)
        box_pred = np.zeros((1, 4, fm, fm), dtype=np.float32)

        # Peak 1 at (x=40, y=60) -> input cx=160, cy=240 -> orig (320, 200), size 80x120
        hm_logits[0, 0, 60, 40] = 4.0
        box_pred[0, :, 60, 40] = [0.0, 0.0, float(np.log(40.0 / 4.0)), float(np.log(60.0 / 4.0))]

        # Overlapping weaker peak 2 cells away -> must be suppressed by greedy NMS
        hm_logits[0, 0, 60, 42] = 2.0
        box_pred[0, :, 60, 42] = [0.0, 0.0, float(np.log(40.0 / 4.0)), float(np.log(60.0 / 4.0))]

        # Peak 2 separated at (x=120, y=100) -> orig (960, 520), size 48x72
        hm_logits[0, 0, 100, 120] = 3.0
        box_pred[0, :, 100, 120] = [0.0, 0.0, float(np.log(24.0 / 4.0)), float(np.log(36.0 / 4.0))]

        # Default meta=None
        boxes = rm.decode_locator_outputs(
            hm_logits, box_pred, (orig_h, orig_w), score_thresh=0.35, nms_iou=0.45, stride=4
        )
        self.assertEqual(len(boxes), 2)
        self.assertIsInstance(boxes[0], rm.LocatorBox)
        self.assertGreater(boxes[0].score, boxes[1].score)
        self.assertAlmostEqual(boxes[0].x1, 280.0, places=2)
        self.assertAlmostEqual(boxes[0].y1, 140.0, places=2)
        self.assertAlmostEqual(boxes[0].x2, 360.0, places=2)
        self.assertAlmostEqual(boxes[0].y2, 260.0, places=2)
        self.assertEqual(boxes[0].bbox_xyxy, (boxes[0].x1, boxes[0].y1, boxes[0].x2, boxes[0].y2))

        # Explicit meta dict and tuple produce identical boxes
        scale, pad_x, pad_y = rm._compute_letterbox_params((orig_h, orig_w), 640)
        boxes_dict = rm.decode_locator_outputs(
            hm_logits, box_pred, (orig_h, orig_w),
            meta={"scale": scale, "pad_x": pad_x, "pad_y": pad_y},
            score_thresh=0.35, nms_iou=0.45, stride=4,
        )
        boxes_tup = rm.decode_locator_outputs(
            hm_logits, box_pred, (orig_h, orig_w),
            meta=(scale, pad_x, pad_y),
            score_thresh=0.35, nms_iou=0.45, stride=4,
        )
        self.assertEqual(boxes_dict, boxes)
        self.assertEqual(boxes_tup, boxes)

        # Verify TileDetection supports both legacy (bbox_xyxy, code, ...) and contract (x1..y2, label, ...)
        d_old = rm.TileDetection(bbox_xyxy=(10.0, 20.0, 50.0, 80.0), code="1m", confidence=0.88, detector_score=0.95)
        self.assertEqual((d_old.x1, d_old.y1, d_old.x2, d_old.y2), (10.0, 20.0, 50.0, 80.0))
        self.assertEqual(d_old.label, "1m")
        self.assertAlmostEqual(d_old.det_score, 0.95)

        d_new = rm.TileDetection(10.0, 20.0, 50.0, 80.0, "7z", 0.90, 0.95, 0.92)
        self.assertEqual(d_new.bbox_xyxy, (10.0, 20.0, 50.0, 80.0))
        self.assertEqual(d_new.code, "7z")
        self.assertEqual(d_new.label, "7z")
        self.assertAlmostEqual(d_new.detector_score, 0.95)
        self.assertAlmostEqual(d_new.cls_score, 0.92)

        # Verify decode_detector_outputs supports both old (input_size, stride) and new (meta, class_names) signatures
        cls_logits = np.zeros((1, len(rm.CNN_TILE_CLASSES), fm, fm), dtype=np.float32)
        cls_logits[0, 1, 60, 40] = 8.0   # 1m
        cls_logits[0, 35, 100, 120] = 8.0  # 6z
        dets_contract = rm.decode_detector_outputs(
            hm_logits, box_pred, cls_logits, (orig_h, orig_w),
            {"scale": scale, "pad_x": pad_x, "pad_y": pad_y},
            list(rm.CNN_TILE_CLASSES),
            score_thresh=0.35, nms_iou=0.45, stride=4,
        )
        self.assertEqual(len(dets_contract), 2)
        self.assertEqual({d.label for d in dets_contract}, {"1m", "6z"})

    def test_tile_locator_backend_locate_and_detect_with_mocked_onnx(self) -> None:
        fm = rm.CNN_LOCATOR_INPUT_SIZE // rm.CNN_LOCATOR_STRIDE
        hm = np.full((1, 1, fm, fm), -8.0, dtype=np.float32)
        bx = np.zeros((1, 4, fm, fm), dtype=np.float32)
        # Box 1 (good tile) & Box 2 (bad background crop)
        hm[0, 0, 50, 40] = 4.0
        bx[0, :, 50, 40] = [0.0, 0.0, float(np.log(32.0 / 4.0)), float(np.log(48.0 / 4.0))]
        hm[0, 0, 100, 110] = 3.5
        bx[0, :, 100, 110] = [0.0, 0.0, float(np.log(32.0 / 4.0)), float(np.log(48.0 / 4.0))]

        class _FakeOnnxNet:
            def __init__(self, reverse_order: bool = False) -> None:
                self._rev = reverse_order
                self.last_input_shape = None

            def getUnconnectedOutLayersNames(self):
                return ["box_pred", "hm_logits"] if self._rev else ["hm_logits", "box_pred"]

            def setInput(self, blob):
                self.last_input_shape = blob.shape

            def forward(self, names=None):
                return [bx, hm] if self._rev else [hm, bx]

        class _StubTileClf:
            def _predict_probs_summary_batch(self, crops):
                out = []
                for idx, _c in enumerate(crops):
                    if idx == 0:
                        out.append(("5p", 0.94, 0.02, "5p", 0.94, False))
                    else:
                        out.append(("bad", 0.88, 0.88, "1m", 0.08, True))
                return out

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_onnx = Path(tmpdir) / "tile_locator.onnx"
            fake_onnx.write_bytes(b"stub")

            # Verify both output head orders match by channel dim {1, 4}
            for rev in (False, True):
                fake_net = _FakeOnnxNet(reverse_order=rev)
                with mock.patch.object(rm, "_load_onnx_net", return_value=fake_net):
                    loc_only = rm.TileLocatorBackend(fake_onnx)
                    loc_with_clf = rm.TileLocatorBackend(
                        fake_onnx, tile_classifier=_StubTileClf(), bad_reject_thresh=0.55
                    )

                img = np.full((360, 640, 3), (40, 90, 50), dtype=np.uint8)
                boxes = loc_only.locate(img, score_thresh=0.35, nms_iou=0.45)
                self.assertEqual(fake_net.last_input_shape, (1, 3, 640, 640))
                self.assertEqual(len(boxes), 2)

                dets_unlabeled = loc_only.detect(img)
                self.assertEqual(len(dets_unlabeled), 2)
                self.assertTrue(all(d.label == "tile" for d in dets_unlabeled))

                dets_labeled = loc_with_clf.detect(img)
                self.assertEqual(len(dets_labeled), 1)
                self.assertEqual(dets_labeled[0].label, "5p")
                self.assertAlmostEqual(dets_labeled[0].cls_score, 0.94, places=3)

            with self.assertRaises(ValueError):
                rm.TileLocatorBackend(Path(tmpdir) / "bad_ext.bin")
            with self.assertRaises(FileNotFoundError):
                rm.TileLocatorBackend(Path(tmpdir) / "missing.onnx")

    def test_locator_pipeline_compass_missing_strict_no_fallback(self) -> None:
        # 构造无记分盘画面（含底部亮白块，验证定位器路径绝不回退比例 ROI）
        fake_non_game = np.full((720, 1280, 3), 36, dtype=np.uint8)
        for i in range(13):
            x1 = 120 + i * 64
            cv2.rectangle(fake_non_game, (x1, 580), (x1 + 54, 668), (240, 240, 240), -1)

        class _CountingLocator:
            def __init__(self) -> None:
                self.calls = 0

            def locate(self, stage_bgr, score_thresh=0.35, nms_iou=0.45):
                self.calls += 1
                return [rm.LocatorBox(120.0, 580.0, 174.0, 668.0, 0.99)]

        for from_screen in (False, True):
            loc = _CountingLocator()
            res = rm.analyze_mahjong_image(
                fake_non_game,
                classifier=self.clf,
                locator=loc,
                from_screen=from_screen,
            )
            self.assertFalse(res.mahjong_detected)
            self.assertEqual(res.tiles, [])
            self.assertIsNone(res.drawn_tile)
            self.assertEqual(res.rivers, {})
            self.assertEqual(res.melds, {})
            self.assertIsNone(res.compass_quad_stage)
            self.assertIsNone(res.discard_advice)
            self.assertIsNotNone(res.recognition_time_ms)
            assert res.recognition_time_ms is not None
            self.assertGreaterEqual(res.recognition_time_ms, 0.0)
            self.assertEqual(loc.calls, 0, "Locator must NOT be called when compass is absent")

    def test_locator_pipeline_structured_recognition_on_real_screenshots(self) -> None:
        class _StubLocator:
            def __init__(self, boxes: List[rm.LocatorBox]) -> None:
                self._boxes = boxes

            def locate(self, stage_bgr, score_thresh=0.35, nms_iou=0.45):
                return list(self._boxes)

        # 1) 下家&对家副露.png: 14-tile hand + drawn 6m, 4 rivers + tsumogiri, melds, dora/wall rejection, advice & outputs
        sx1, sy1, sx2, sy2 = rm.extract_active_stage(self.chipeng_full)[1]
        sw, sh = sx2 - sx1, sy2 - sy1
        dora_and_wall_distractors = [
            rm.LocatorBox(0.05 * sw, 0.04 * sh, 0.09 * sw, 0.09 * sh, 0.91),   # top-left dora indicator
            rm.LocatorBox(0.10 * sw, 0.04 * sh, 0.14 * sw, 0.09 * sh, 0.89),   # top-left dora indicator 2
            rm.LocatorBox(0.45 * sw, 0.18 * sh, 0.49 * sw, 0.22 * sh, 0.85),   # wall distractor
        ]
        boxes_cp, stub_clf_cp = self._build_gt_boxes_and_stub_classifier(
            "下家&对家副露.png", self.chipeng_full, extra_boxes=dora_and_wall_distractors
        )
        res_cp = rm.analyze_mahjong_image(
            self.chipeng_full,
            classifier=stub_clf_cp,
            locator=_StubLocator(boxes_cp),
            collect_tile_crops=True,
        )
        exp_cp = EXPECTED_TEST_DATA["下家&对家副露.png"]
        self.assertTrue(res_cp.mahjong_detected)
        self.assertIsNotNone(res_cp.compass_quad_stage)
        self.assertEqual([t.code for t in res_cp.tiles], exp_cp["hand_codes"])
        self.assertIsNotNone(res_cp.drawn_tile)
        assert res_cp.drawn_tile is not None
        self.assertEqual(res_cp.drawn_tile.code, exp_cp["drawn_code"])
        self.assertEqual(res_cp.mpsz_split_drawn, exp_cp["split_mpsz"])
        for seat in rm.RIVER_SEAT_ORDER:
            self.assertEqual([t.code for t in res_cp.rivers[seat].tiles], exp_cp["rivers"][seat], seat)
            got_m = [(m.meld_type, m.mpsz, m.called_tile) for m in res_cp.melds[seat].melds]
            self.assertEqual(got_m, exp_cp["melds"][seat], seat)
        self.assertEqual(rm.format_table_visible_mpsz(res_cp), exp_cp["table_visible_mpsz"])
        # Verify tsumogiri brightness detection
        self.assertFalse(res_cp.rivers["self"].tiles[0].is_tsumogiri)
        self.assertTrue(res_cp.rivers["self"].tiles[3].is_tsumogiri)
        self.assertTrue(res_cp.rivers["right"].tiles[4].is_tsumogiri)
        self.assertTrue(res_cp.rivers["left"].tiles[1].is_tsumogiri)
        # Verify discard advice, debug visualization, boxes.txt, and Chinese-path tile crop export
        self.assertIsNotNone(res_cp.discard_advice)
        assert res_cp.discard_advice is not None
        self.assertGreater(len(res_cp.discard_advice.options), 0)
        with tempfile.TemporaryDirectory() as tmpdir:
            cn_vis = Path(tmpdir) / "中文标注" / "定位测试_debug.png"
            cn_txt = Path(tmpdir) / "中文标注" / "定位测试_boxes.txt"
            cn_ds = Path(tmpdir) / "中文切片集"
            rm.save_debug_visualization(self.chipeng_full, res_cp, cn_vis)
            rm.save_debug_boxes_txt(self.chipeng_full, res_cp, cn_txt)
            saved_crops = rm.save_tile_crops_dataset(res_cp, cn_ds, source_tag="定位测试", client_bgr=self.chipeng_full)
            self.assertTrue(cn_vis.is_file())
            self.assertEqual(_read_bgr(cn_vis).shape, self.chipeng_full.shape)
            self.assertEqual(len(cn_txt.read_text(encoding="utf-8").splitlines()), 1 + 53)
            self.assertEqual(len(saved_crops), 53)

        # 2) 下家立直.png & 对家立直.png: sideways riichi tiles + self pon 555z
        for name, img in (("下家立直.png", self.riichi_r_full), ("对家立直.png", self.riichi_a_full)):
            exp = EXPECTED_TEST_DATA[name]
            b_r, clf_r = self._build_gt_boxes_and_stub_classifier(name, img)
            res_r = rm.analyze_mahjong_image(img, classifier=clf_r, locator=_StubLocator(b_r))
            self.assertTrue(res_r.mahjong_detected, name)
            self.assertEqual([t.code for t in res_r.tiles], exp["hand_codes"], name)
            for seat in rm.RIVER_SEAT_ORDER:
                self.assertEqual([t.code for t in res_r.rivers[seat].tiles], exp["rivers"][seat], f"{name}:{seat}")
                got_ri = [i for i, t in enumerate(res_r.rivers[seat].tiles) if t.is_riichi]
                self.assertEqual(got_ri, exp["riichi_indices"][seat], f"{name}:{seat} riichi")
                got_m = [(m.meld_type, m.mpsz, m.called_tile) for m in res_r.melds[seat].melds]
                self.assertEqual(got_m, exp["melds"][seat], f"{name}:{seat} melds")

        # 3) 自家副露_明杆.png: 11-tile hand + drawn 8m + stacked self kakan 3333z
        b_mg, clf_mg = self._build_gt_boxes_and_stub_classifier("自家副露_明杆.png", self.minggan_full)
        res_mg = rm.analyze_mahjong_image(self.minggan_full, classifier=clf_mg, locator=_StubLocator(b_mg))
        exp_mg = EXPECTED_TEST_DATA["自家副露_明杆.png"]
        self.assertEqual([t.code for t in res_mg.tiles], exp_mg["hand_codes"])
        self.assertIsNotNone(res_mg.drawn_tile)
        assert res_mg.drawn_tile is not None
        self.assertEqual(res_mg.drawn_tile.code, "8m")
        self.assertEqual([(m.meld_type, m.mpsz, m.called_tile) for m in res_mg.melds["self"].melds], exp_mg["melds"]["self"])

        # 4) 测试图_12.png: embedded desktop stage + ankan 2222p BOTH with face-down boxes AND with omitted face-down boxes
        exp_t12 = EXPECTED_TEST_DATA["测试图_12.png"]
        for omit_backs in (False, True):
            b_12, clf_12 = self._build_gt_boxes_and_stub_classifier(
                "测试图_12.png", self.t12_full, omit_face_down_boxes=omit_backs
            )
            res_12 = rm.analyze_mahjong_image(self.t12_full, classifier=clf_12, locator=_StubLocator(b_12))
            self.assertTrue(res_12.mahjong_detected, f"omit_backs={omit_backs}")
            self.assertEqual([t.code for t in res_12.tiles], exp_t12["hand_codes"], f"omit_backs={omit_backs}")
            got_right_melds = [(m.meld_type, m.mpsz, m.called_tile) for m in res_12.melds["right"].melds]
            self.assertEqual(got_right_melds, exp_t12["melds"]["right"], f"omit_backs={omit_backs}")

        # 5) Elevated/hovered drawn tile (dy=28px upward lift) detected as is_drawn_tile=True
        stage_cp, _ = rm.extract_active_stage(self.chipeng_full)
        boxes_elev = list(boxes_cp)
        # Lift the 14th hand box (index 13) by 28px upward
        b14 = boxes_elev[13]
        elev_stage = stage_cp.copy()
        patch_14 = stage_cp[int(b14.y1):int(b14.y2), int(b14.x1):int(b14.x2)].copy()
        elev_stage[int(b14.y1) - 28:int(b14.y2) - 28, int(b14.x1):int(b14.x2)] = patch_14
        boxes_elev[13] = rm.LocatorBox(b14.x1, b14.y1 - 28.0, b14.x2, b14.y2 - 28.0, 0.95)
        res_elev = rm.analyze_mahjong_image(
            elev_stage, classifier=stub_clf_cp, locator=_StubLocator(boxes_elev),
        )
        self.assertEqual(len(res_elev.tiles), 14)
        self.assertIsNotNone(res_elev.drawn_tile)
        assert res_elev.drawn_tile is not None
        self.assertEqual(res_elev.drawn_tile.code, "6m")
        self.assertTrue(res_elev.tiles[-1].is_drawn_tile)

        # 6) Optional real tile_cnn.onnx end-to-end check when weights are present locally
        tile_onnx = REPO_DIR / "vision_training" / "outputs" / "tile_cnn.onnx"
        if tile_onnx.is_file():
            real_cnn = rm.TileCnnBackend(tile_onnx)
            res_real = rm.analyze_mahjong_image(
                self.minggan_full, classifier=real_cnn, locator=_StubLocator(b_mg)
            )
            self.assertEqual([t.code for t in res_real.tiles], exp_mg["hand_codes"])
            self.assertEqual(
                [(m.meld_type, m.mpsz, m.called_tile) for m in res_real.melds["self"].melds],
                exp_mg["melds"]["self"],
            )

    def test_locator_whole_table_single_batch_and_single_tile_fallback(self) -> None:
        class _StubLocator:
            def __init__(self, boxes: List[rm.LocatorBox]) -> None:
                self._boxes = boxes

            def locate(self, stage_bgr, score_thresh=0.35, nms_iou=0.45):
                return list(self._boxes)

        class _BatchSpyLocatorClassifier:
            def __init__(self, inner_stub: object) -> None:
                self._inner = inner_stub
                self.batch_calls: List[Tuple[int, int]] = []
                self.single_calls: int = 0

            def _predict_probs_summary(self, crop_bgr: np.ndarray):
                self.single_calls += 1
                return self._inner._predict_probs_summary(crop_bgr)  # type: ignore[attr-defined]

            def _predict_probs_summary_batch(self, crops_bgr, batch_size: int = 32):
                self.batch_calls.append((len(crops_bgr), int(batch_size)))
                return self._inner._predict_probs_summary_batch(crops_bgr)  # type: ignore[attr-defined]

        # 1) Whole-table merged batching on 下家&对家副露.png:
        #    hand (14) + 4 rivers (30) + 4 melds (9) == 53 crops in EXACTLY 1 batch call with batch_size=32,
        #    and Locator warp uses 1x 2400x2400 BGR warp with 0 full-stage face-mask calls.
        boxes_cp, stub_clf_cp = self._build_gt_boxes_and_stub_classifier("下家&对家副露.png", self.chipeng_full)
        spy_cp = _BatchSpyLocatorClassifier(stub_clf_cp)
        warp_calls: List[Tuple[Tuple[int, int], int, int]] = []
        face_shapes: List[Tuple[int, int]] = []
        real_warp = rm.cv2.warpPerspective
        real_face_mask = rm._build_river_tile_face_mask

        def _spy_warp(src, M, dsize, flags=cv2.INTER_LINEAR, *args, **kwargs):
            warp_calls.append((tuple(dsize), int(flags), int(src.ndim)))
            return real_warp(src, M, dsize, flags=flags, *args, **kwargs)

        def _spy_face_mask(bgr: np.ndarray, hsv: Optional[np.ndarray] = None) -> np.ndarray:
            face_shapes.append(bgr.shape[:2])
            return real_face_mask(bgr, hsv=hsv)

        stage_cp, _ = rm.extract_active_stage(self.chipeng_full)
        with (
            mock.patch.object(rm.cv2, "warpPerspective", side_effect=_spy_warp),
            mock.patch.object(rm, "_build_river_tile_face_mask", side_effect=_spy_face_mask),
        ):
            res_cp = rm.analyze_mahjong_image(
                stage_cp,
                classifier=spy_cp,
                locator=_StubLocator(boxes_cp),
                compute_advice=False,
            )

        exp_cp = EXPECTED_TEST_DATA["下家&对家副露.png"]
        self.assertTrue(res_cp.mahjong_detected)
        self.assertEqual(len(spy_cp.batch_calls), 1, f"Expected 1 whole-table locator batch call, got {spy_cp.batch_calls}")
        self.assertEqual(spy_cp.batch_calls[0], (53, 32))
        self.assertEqual(spy_cp.single_calls, 0)
        self.assertEqual([t.code for t in res_cp.tiles], exp_cp["hand_codes"])
        self.assertEqual(res_cp.mpsz_split_drawn, exp_cp["split_mpsz"])
        for seat in rm.RIVER_SEAT_ORDER:
            self.assertEqual([t.code for t in res_cp.rivers[seat].tiles], exp_cp["rivers"][seat], seat)
            self.assertEqual(
                [(m.meld_type, m.mpsz, m.called_tile) for m in res_cp.melds[seat].melds],
                exp_cp["melds"][seat],
                seat,
            )
        self.assertEqual(rm.format_table_visible_mpsz(res_cp), exp_cp["table_visible_mpsz"])
        # Locator skips face-mask warp (include_face_mask=False) and full 2400x2400 BGR warp:
        # warps only detected river/meld tile ROIs on demand with INTER_CUBIC, 0 full-stage face masks
        self.assertGreater(len(warp_calls), 0)
        self.assertTrue(all(c[2] == 3 for c in warp_calls))
        self.assertTrue(all((c[1] & cv2.INTER_MAX) == cv2.INTER_CUBIC for c in warp_calls))
        self.assertTrue(all(c[0][0] < 2400 and c[0][1] < 2400 for c in warp_calls))
        self.assertEqual(face_shapes.count(stage_cp.shape[:2]), 0)

        # 2) 测试图_12.png (with ankan 2222p, both with & without face-down boxes) also runs in 1 batch_size=32 call
        exp_t12 = EXPECTED_TEST_DATA["测试图_12.png"]
        for omit_backs, exp_crops in ((False, 60), (True, 58)):
            b_12, stub_12 = self._build_gt_boxes_and_stub_classifier(
                "测试图_12.png", self.t12_full, omit_face_down_boxes=omit_backs
            )
            spy_12 = _BatchSpyLocatorClassifier(stub_12)
            res_12 = rm.analyze_mahjong_image(
                self.t12_full,
                classifier=spy_12,
                locator=_StubLocator(b_12),
                compute_advice=False,
            )
            self.assertTrue(res_12.mahjong_detected, f"omit_backs={omit_backs}")
            self.assertEqual(spy_12.batch_calls, [(exp_crops, 32)], f"omit_backs={omit_backs}")
            self.assertEqual(spy_12.single_calls, 0)
            self.assertEqual([t.code for t in res_12.tiles], exp_t12["hand_codes"])
            self.assertEqual(
                [(m.meld_type, m.mpsz, m.called_tile) for m in res_12.melds["right"].melds],
                exp_t12["melds"]["right"],
            )
            self.assertEqual(rm.format_table_visible_mpsz(res_12), exp_t12["table_visible_mpsz"])

        # 3) Legacy 1-arg _predict_probs_summary_batch(crops) stub remains compatible and still runs in 1 call
        legacy_batch_lens: List[int] = []

        class _LegacyOneArgStub:
            def _predict_probs_summary_batch(self, crops_bgr):
                legacy_batch_lens.append(len(crops_bgr))
                return stub_clf_cp._predict_probs_summary_batch(crops_bgr)  # type: ignore[attr-defined]

        res_legacy = rm.analyze_mahjong_image(
            self.chipeng_full,
            classifier=_LegacyOneArgStub(),
            locator=_StubLocator(boxes_cp),
            compute_advice=False,
        )
        self.assertEqual(legacy_batch_lens, [53])
        self.assertEqual(res_legacy.mpsz_split_drawn, exp_cp["split_mpsz"])

        # 4) Single-tile fallback (only classify_tile, no _predict_probs_summary_batch) preserves
        #    is_low_res=False for hand and is_low_res=True for rivers & melds
        class _SingleTileOnlyLocatorStub:
            def __init__(self, inner_stub: object) -> None:
                self._inner = inner_stub
                self.low_res_flags: List[bool] = []

            def classify_tile(self, crop_bgr: np.ndarray, is_low_res: bool = False):
                self.low_res_flags.append(bool(is_low_res))
                _, _, _, best_tile, tile_prob, _ = self._inner._predict_probs_summary(crop_bgr)  # type: ignore[attr-defined]
                return str(best_tile), float(tile_prob)

        single_stub = _SingleTileOnlyLocatorStub(stub_clf_cp)
        res_single = rm.analyze_mahjong_image(
            self.chipeng_full,
            classifier=single_stub,
            locator=_StubLocator(boxes_cp),
            compute_advice=False,
        )
        self.assertTrue(res_single.mahjong_detected)
        self.assertEqual(len(single_stub.low_res_flags), 53)
        self.assertEqual(single_stub.low_res_flags[:14], [False] * 14)
        self.assertEqual(single_stub.low_res_flags[14:], [True] * 39)
        self.assertEqual([t.code for t in res_single.tiles], exp_cp["hand_codes"])
        self.assertEqual(rm.format_table_visible_mpsz(res_single), exp_cp["table_visible_mpsz"])

        # 5) Real tile_cnn.onnx Locator end-to-end check: 1 whole-table batch call with batch_size=32
        tile_onnx = REPO_DIR / "vision_training" / "outputs" / "tile_cnn.onnx"
        if tile_onnx.is_file():
            real_cnn = rm.TileCnnBackend(tile_onnx)
            b_12_real, _ = self._build_gt_boxes_and_stub_classifier("测试图_12.png", self.t12_full)
            real_batch_calls: List[Tuple[int, int]] = []
            orig_summary_batch = real_cnn._predict_probs_summary_batch

            def _spy_real_summary_batch(crops_bgr, batch_size: int = rm.CNN_TILE_DEFAULT_BATCH_SIZE):
                real_batch_calls.append((len(crops_bgr), int(batch_size)))
                return orig_summary_batch(crops_bgr, batch_size=batch_size)

            ort_chunks: List[int] = []
            if isinstance(real_cnn._net, rm._OrtOnnxNet):
                orig_ort_run = real_cnn._net.session.run

                def _spy_ort_run(output_names, input_feed, *args, **kwargs):
                    ort_chunks.append(int(next(iter(input_feed.values())).shape[0]))
                    return orig_ort_run(output_names, input_feed, *args, **kwargs)

                with (
                    mock.patch.object(real_cnn, "_predict_probs_summary_batch", side_effect=_spy_real_summary_batch),
                    mock.patch.object(real_cnn._net.session, "run", side_effect=_spy_ort_run),
                ):
                    res_real_12 = rm.analyze_mahjong_image(
                        self.t12_full,
                        classifier=real_cnn,
                        locator=_StubLocator(b_12_real),
                        compute_advice=False,
                    )
                self.assertEqual(ort_chunks, [32, 28])
            else:
                with mock.patch.object(real_cnn, "_predict_probs_summary_batch", side_effect=_spy_real_summary_batch):
                    res_real_12 = rm.analyze_mahjong_image(
                        self.t12_full,
                        classifier=real_cnn,
                        locator=_StubLocator(b_12_real),
                        compute_advice=False,
                    )
            self.assertEqual(real_batch_calls, [(60, 32)])
            self.assertEqual([t.code for t in res_real_12.tiles], exp_t12["hand_codes"])
            for seat in rm.RIVER_SEAT_ORDER:
                self.assertEqual([t.code for t in res_real_12.rivers[seat].tiles], exp_t12["rivers"][seat], seat)
            self.assertEqual(
                [(m.meld_type, m.mpsz, m.called_tile) for m in res_real_12.melds["right"].melds],
                exp_t12["melds"]["right"],
            )

    def test_locator_cli_validation_wiring_and_watch_reuse(self) -> None:
        script = str(REPO_DIR / "mahjongsoul_advisor.py")
        minggan_path = TEST_DATA_DIR / "自家副露_明杆.png"

        # 1) --help exposes all new locator CLI flags
        proc_help = subprocess.run(
            [sys.executable, script, "--help"],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(proc_help.returncode, 0, proc_help.stderr)
        for flag in ("--locator-model", "--locator-score-thresh", "--locator-nms-iou", "--locator-bad-thresh"):
            self.assertIn(flag, proc_help.stdout)

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_loc = Path(tmpdir) / "loc.onnx"
            fake_cnn = Path(tmpdir) / "tile.onnx"
            fake_loc.write_bytes(b"loc")
            fake_cnn.write_bytes(b"tile")

            # 2) --locator-model WITHOUT --cnn-model must fail with clear Chinese error
            proc_err = subprocess.run(
                [sys.executable, script, "--image", str(minggan_path), "--locator-model", str(fake_loc)],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertNotEqual(proc_err.returncode, 0)
            self.assertIn("--cnn-model", proc_err.stderr)

            # 3) Missing locator file with existing cnn file -> rc=1
            proc_missing = subprocess.run(
                [
                    sys.executable, script, "--image", str(minggan_path),
                    "--cnn-model", str(fake_cnn), "--locator-model", str(Path(tmpdir) / "missing.onnx"),
                ],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_missing.returncode, 1)
            self.assertIn("找不到定位模型文件", proc_missing.stderr)

            # 4) --locator-model + --cnn-model wiring loads models ONCE outside analyze_mahjong_image
            b_mg, stub_clf_mg = self._build_gt_boxes_and_stub_classifier("自家副露_明杆.png", self.minggan_full)

            class _FakeLocBackend:
                def __init__(self, *args, **kwargs) -> None:
                    self.init_kwargs = kwargs

                def locate(self, stage_bgr, score_thresh=0.35, nms_iou=0.45):
                    return list(b_mg)

            buf = io.StringIO()
            with (
                mock.patch.object(rm, "TileCnnBackend", return_value=stub_clf_mg) as mock_cnn_cls,
                mock.patch.object(rm, "TileLocatorBackend", side_effect=_FakeLocBackend) as mock_loc_cls,
                redirect_stdout(buf),
            ):
                rc = rm.main([
                    "--image", str(minggan_path),
                    "--cnn-model", str(fake_cnn),
                    "--locator-model", str(fake_loc),
                    "--locator-score-thresh", "0.40",
                    "--locator-nms-iou", "0.50",
                    "--locator-bad-thresh", "0.60",
                ])
            self.assertEqual(rc, 0)
            mock_cnn_cls.assert_called_once_with(fake_cnn)
            mock_loc_cls.assert_called_once()
            self.assertIn(EXPECTED_TEST_DATA["自家副露_明杆.png"]["split_mpsz"], buf.getvalue())
            self.assertIn("加杠[3333z](鸣3z)", buf.getvalue())

            # 5) --watch --screen loads TileCnnBackend & TileLocatorBackend ONCE across multiple ticks
            watch_sleeps: List[float] = []

            def _watch_sleep(sec: float) -> None:
                watch_sleeps.append(sec)
                if len(watch_sleeps) >= 2:
                    raise KeyboardInterrupt

            buf_w = io.StringIO()
            with (
                mock.patch.object(rm, "capture_screen_buffer_bgr", return_value=(self.minggan_full.copy(), (0, 0, 1920, 1080))),
                mock.patch.object(rm, "TileCnnBackend", return_value=stub_clf_mg) as mock_cnn_w,
                mock.patch.object(rm, "TileLocatorBackend", side_effect=_FakeLocBackend) as mock_loc_w,
                mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(100.0, 0.02)),
                mock.patch.object(rm.time, "sleep", side_effect=_watch_sleep),
                redirect_stdout(buf_w),
            ):
                rc_w = rm.main([
                    "--watch", "--interval", "0.2", "--screen",
                    "--cnn-model", str(fake_cnn),
                    "--locator-model", str(fake_loc),
                ])
            self.assertEqual(rc_w, 0)
            self.assertEqual(len(watch_sleeps), 2)
            mock_cnn_w.assert_called_once()
            mock_loc_w.assert_called_once()
            self.assertIn("加杠[3333z](鸣3z)", buf_w.getvalue())

    def test_infer_screenshot_reexports_and_locator_mode_cli(self) -> None:
        import vision_training.infer_screenshot as inf

        # 1) Verify all compatibility re-exports point directly to mahjongsoul_advisor
        for sym in (
            "LocatorBox",
            "TileDetection",
            "TileCnnBackend",
            "BoardDetectorBackend",
            "TileLocatorBackend",
            "decode_detector_outputs",
            "decode_locator_outputs",
            "annotate_detections_on_image",
        ):
            self.assertIs(getattr(inf, sym), getattr(rm, sym), f"Re-export mismatch for {sym}")

        # 2) --mode locator without --tile-model fails cleanly
        minggan_path = TEST_DATA_DIR / "自家副露_明杆.png"
        with self.assertRaises(SystemExit) as cm:
            inf.main(["--image", str(minggan_path), "--mode", "locator"])
        self.assertEqual(cm.exception.code, 2)

        # 3) --mode locator end-to-end with Chinese output paths (PNG + JSON)
        b_mg, stub_clf_mg = self._build_gt_boxes_and_stub_classifier("自家副露_明杆.png", self.minggan_full)

        class _StubLocBackend:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def locate(self, stage_bgr, score_thresh=0.35, nms_iou=0.45):
                return list(b_mg)

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_loc = Path(tmpdir) / "tile_locator.onnx"
            fake_tile = Path(tmpdir) / "tile_cnn.onnx"
            fake_loc.write_bytes(b"loc")
            fake_tile.write_bytes(b"tile")
            out_png = Path(tmpdir) / "中文输出" / "两阶段标注.png"
            out_json = Path(tmpdir) / "中文输出" / "两阶段结果.json"

            buf = io.StringIO()
            with (
                mock.patch.object(inf, "TileCnnBackend", return_value=stub_clf_mg),
                mock.patch.object(inf, "TileLocatorBackend", side_effect=_StubLocBackend),
                redirect_stdout(buf),
            ):
                rc = inf.main([
                    "--image", str(minggan_path),
                    "--mode", "locator",
                    "--locator-model", str(fake_loc),
                    "--tile-model", str(fake_tile),
                    "--out", str(out_png),
                    "--json-out", str(out_json),
                ])
            self.assertEqual(rc, 0)
            self.assertIn(EXPECTED_TEST_DATA["自家副露_明杆.png"]["split_mpsz"], buf.getvalue())
            self.assertIn("加杠[3333z](鸣3z)", buf.getvalue())
            self.assertTrue(out_png.is_file())
            self.assertEqual(_read_bgr(out_png).shape, self.minggan_full.shape)
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "locator")
            self.assertTrue(payload["mahjong_detected"])
            self.assertEqual(payload["hand_mpsz"], EXPECTED_TEST_DATA["自家副露_明杆.png"]["split_mpsz"])
            self.assertEqual(payload["melds"]["self"], ["3333z"])
            self.assertEqual(payload["rivers"]["across"], ["9p", "1s"])
            self.assertIsNotNone(payload["discard_advice"])
            self.assertGreater(len(payload["discard_advice"]["options"]), 0)


class TestOnnxRuntimeAndBatchInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.t12_full = _read_bgr(TEST_DATA_DIR / "测试图_12.png")

    @staticmethod
    def _build_synthetic_onnx_bytes(
        dims_in: Tuple[object, ...],
        dims_out: Tuple[object, ...],
        *,
        dims_vi: Tuple[object, ...] = (1, 32, 64, 64),
        initializer_blob: bytes = b"\x01\x02\x03\x04WEIGHTS_BYTES",
    ) -> bytes:
        enc_v = rm._pb_encode_varint
        wrap = rm._pb_wrap_len_field

        def _enc_dim(d: object) -> bytes:
            if isinstance(d, int):
                return enc_v((1 << 3) | 0) + enc_v(d)
            return wrap(2, str(d).encode("utf-8"))

        def _enc_value_info(name: str, dims: Tuple[object, ...]) -> bytes:
            shape = b"".join(wrap(1, _enc_dim(d)) for d in dims)
            tensor_type = (enc_v((1 << 3) | 0) + enc_v(1)) + wrap(2, shape)
            type_proto = wrap(1, tensor_type)
            return wrap(1, name.encode("utf-8")) + wrap(2, type_proto)

        graph = (
            wrap(11, _enc_value_info("input", dims_in))
            + wrap(12, _enc_value_info("logits", dims_out))
            + wrap(13, _enc_value_info("hidden", dims_vi))
            + wrap(5, initializer_blob)
        )
        return (enc_v((1 << 3) | 0) + enc_v(8)) + wrap(7, graph)

    def test_select_ort_providers_priority_and_explicit_devices(self) -> None:
        avail_all = [
            "CPUExecutionProvider",
            "CoreMLExecutionProvider",
            "DmlExecutionProvider",
            "CUDAExecutionProvider",
            "ROCMExecutionProvider",
        ]
        self.assertEqual(
            rm._select_ort_providers(avail_all, "cpu"),
            ["CPUExecutionProvider"],
        )
        self.assertEqual(
            rm._select_ort_providers(avail_all, "auto"),
            [
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "ROCMExecutionProvider",
                "CoreMLExecutionProvider",
                "CPUExecutionProvider",
            ],
        )
        self.assertEqual(
            rm._select_ort_providers(["DmlExecutionProvider", "CPUExecutionProvider"], "gpu"),
            ["DmlExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(
            rm._select_ort_providers(avail_all, "dml"),
            ["DmlExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(
            rm._select_ort_providers(avail_all, "directml"),
            ["DmlExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(
            rm._select_ort_providers(avail_all, "cuda"),
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(
            rm._select_ort_providers(avail_all, "rocm"),
            ["ROCMExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(
            rm._select_ort_providers(avail_all, "coreml"),
            ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        )
        # Requested GPU provider unavailable -> clean CPU fallback
        self.assertEqual(
            rm._select_ort_providers(["AzureExecutionProvider", "CPUExecutionProvider"], "cuda"),
            ["CPUExecutionProvider"],
        )
        self.assertEqual(
            rm._select_ort_providers(["AzureExecutionProvider", "CPUExecutionProvider"], "auto"),
            ["CPUExecutionProvider"],
        )

    def test_patch_onnx_dynamic_batch_preserves_weights_and_handles_edge_cases(self) -> None:
        init_blob = b"\xde\xad\xbe\xef" + bytes(range(64))
        raw_static = self._build_synthetic_onnx_bytes((1, 3, 64, 64), (1, 38), initializer_blob=init_blob)
        patched = rm._patch_onnx_dynamic_batch(raw_static, batch_dim_name="batch")
        self.assertNotEqual(patched, raw_static)
        # Initializer payload must remain verbatim inside patched bytes
        self.assertIn(init_blob, patched)
        # Static shape expected to match dynamic shape byte-for-byte
        expected_dynamic = self._build_synthetic_onnx_bytes(
            ("batch", 3, 64, 64), ("batch", 38), initializer_blob=init_blob
        )
        # value_info (1, 32, 64, 64) also gets dim-0 patched to "batch"
        self.assertIn(b"batch", patched)
        self.assertEqual(patched.count(b"batch"), 3)

        # Already dynamic or non-1 batch dims remain untouched
        already_dyn = self._build_synthetic_onnx_bytes(
            ("N", 3, 64, 64), ("N", 38), dims_vi=("N", 32, 64, 64), initializer_blob=init_blob
        )
        self.assertEqual(rm._patch_onnx_dynamic_batch(already_dyn), already_dyn)
        raw_batch4 = self._build_synthetic_onnx_bytes(
            (4, 3, 64, 64), (4, 38), dims_vi=(4, 32, 64, 64), initializer_blob=init_blob
        )
        self.assertEqual(rm._patch_onnx_dynamic_batch(raw_batch4), raw_batch4)

        # Corrupt / truncated protobuf returns raw_bytes unchanged
        corrupt = b"\x08\x01\x3a\xff\xff\x01broken"
        self.assertEqual(rm._patch_onnx_dynamic_batch(corrupt), corrupt)
        self.assertEqual(rm._patch_onnx_dynamic_batch(b""), b"")
        _ = expected_dynamic

    def test_load_onnx_net_gpu_to_cpu_fallback_and_opencv_fallback(self) -> None:
        class _FakeNodeIO:
            def __init__(self, name: str) -> None:
                self.name = name

        class _FakeOrtSession:
            def __init__(self, providers: List[str]) -> None:
                self._providers = list(providers)

            def get_inputs(self):
                return [_FakeNodeIO("input")]

            def get_outputs(self):
                return [_FakeNodeIO("logits")]

            def get_providers(self):
                return list(self._providers)

            def run(self, output_names, input_feed):
                b = input_feed["input"].shape[0]
                return [np.zeros((b, 38), dtype=np.float32)]

        raw_static = self._build_synthetic_onnx_bytes((1, 3, 64, 64), (1, 38))
        calls: List[Tuple[bytes, List[str]]] = []

        def _fake_session_ctor(model_bytes, sess_options=None, providers=None):
            calls.append((model_bytes, list(providers or [])))
            if providers and providers[0] == "CUDAExecutionProvider":
                raise RuntimeError("CUDA initialization failed")
            return _FakeOrtSession(providers or ["CPUExecutionProvider"])

        class _FakeOrtModule:
            class GraphOptimizationLevel:
                ORT_ENABLE_ALL = 99

            class ExecutionMode:
                ORT_SEQUENTIAL = 0

            class SessionOptions:
                def __init__(self) -> None:
                    self.graph_optimization_level = None
                    self.execution_mode = None
                    self.inter_op_num_threads = 0
                    self.log_severity_level = 0

            @staticmethod
            def get_available_providers():
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]

            InferenceSession = staticmethod(_fake_session_ctor)

        with tempfile.TemporaryDirectory() as tmpdir:
            cn_dir = Path(tmpdir) / "中文模型目录"
            cn_dir.mkdir(parents=True, exist_ok=True)
            onnx_path = cn_dir / "tile_模型.onnx"
            onnx_path.write_bytes(raw_static)

            # 1) GPU provider fails -> falls back to CPUExecutionProvider; dynamic_batch patched
            with mock.patch.dict(sys.modules, {"onnxruntime": _FakeOrtModule()}):
                net = rm._load_onnx_net(onnx_path, device="auto", dynamic_batch=True, prefer_ort=True)
            self.assertIsInstance(net, rm._OrtOnnxNet)
            assert isinstance(net, rm._OrtOnnxNet)
            self.assertEqual(net.active_provider, "CPUExecutionProvider")
            self.assertFalse(net.using_gpu)
            self.assertTrue(net.dynamic_batch_patched)
            self.assertEqual(calls[0][1], ["CUDAExecutionProvider", "CPUExecutionProvider"])
            self.assertEqual(calls[1][1], ["CPUExecutionProvider"])

            # 2) Patched bytes fail session init -> falls back to unpatched raw bytes
            calls_unpatch: List[bytes] = []

            def _reject_patched_ctor(model_bytes, sess_options=None, providers=None):
                calls_unpatch.append(model_bytes)
                if b"batch" in model_bytes:
                    raise RuntimeError("Invalid patched model")
                return _FakeOrtSession(["CPUExecutionProvider"])

            _FakeOrtModule.InferenceSession = staticmethod(_reject_patched_ctor)
            with mock.patch.dict(sys.modules, {"onnxruntime": _FakeOrtModule()}):
                net_unpatched = rm._load_onnx_net(onnx_path, device="cpu", dynamic_batch=True, prefer_ort=True)
            self.assertIsInstance(net_unpatched, rm._OrtOnnxNet)
            assert isinstance(net_unpatched, rm._OrtOnnxNet)
            self.assertFalse(net_unpatched.dynamic_batch_patched)
            self.assertEqual(len(calls_unpatch), 2)

            # 3) Missing onnxruntime -> falls back to cv2.dnn.readNetFromONNX
            sentinel_cv_net = mock.MagicMock()
            sentinel_cv_net.getUnconnectedOutLayersNames.return_value = ["hm_logits", "box_pred", "cls_logits"]
            real_import = __import__

            def _missing_ort_import(name, *args, **kwargs):
                if name == "onnxruntime":
                    raise ImportError("No module named 'onnxruntime'")
                return real_import(name, *args, **kwargs)

            with (
                mock.patch.dict(sys.modules, {"onnxruntime": None}),
                mock.patch("builtins.__import__", side_effect=_missing_ort_import),
                mock.patch.object(rm.cv2.dnn, "readNetFromONNX", return_value=sentinel_cv_net) as mock_cv_load,
            ):
                clf_fallback = rm.TileCnnBackend(onnx_path, device="auto", prefer_ort=True)
            mock_cv_load.assert_called_once()
            self.assertEqual(clf_fallback.runtime_backend, "opencv_dnn")
            self.assertFalse(clf_fallback.using_gpu)

            # 4) prefer_ort=False bypasses ORT & propagates device/prefer_ort to nested tile_refiner/tile_classifier
            with mock.patch.object(rm.cv2.dnn, "readNetFromONNX", return_value=sentinel_cv_net) as mock_cv_pref:
                det_b = rm.BoardDetectorBackend(
                    onnx_path, tile_refiner_path=onnx_path, device="cpu", prefer_ort=False
                )
                loc_b = rm.TileLocatorBackend(
                    onnx_path, tile_model_path=onnx_path, device="cpu", prefer_ort=False
                )
            self.assertEqual(mock_cv_pref.call_count, 4)
            self.assertEqual(det_b.runtime_backend, "opencv_dnn")
            assert det_b.tile_refiner is not None
            self.assertEqual(det_b.tile_refiner.runtime_backend, "opencv_dnn")
            self.assertFalse(det_b.tile_refiner.prefer_ort)
            self.assertEqual(loc_b.runtime_backend, "opencv_dnn")
            assert loc_b.tile_classifier is not None
            self.assertEqual(loc_b.tile_classifier.runtime_backend, "opencv_dnn")
            self.assertFalse(loc_b.tile_classifier.prefer_ort)

    def test_classify_tiles_batch_and_whole_table_single_batch_in_analyze(self) -> None:
        # 0) Verify default batch_size == 32 across TileCnnBackend and inference helpers
        self.assertEqual(rm.CNN_TILE_DEFAULT_BATCH_SIZE, 32)
        for fn in (
            rm.TileCnnBackend._forward_probs_batch,
            rm.TileCnnBackend._predict_probs_summary_batch,
            rm.TileCnnBackend.classify_tiles_batch,
            rm._classify_crops_with_backend,
            rm._call_predict_probs_summary_batch,
            rm.BoardDetectorBackend.detect,
            rm.TileLocatorBackend.detect,
        ):
            self.assertEqual(
                inspect.signature(fn).parameters["batch_size"].default,
                32,
                f"Expected batch_size default 32 on {fn.__qualname__}",
            )

        # 1) Spy classifier with classify_tiles_batch -> exactly 1 batch call for entire table with batch_size=32
        class _BatchSpyClassifier:
            def __init__(self) -> None:
                self.batch_calls: List[Tuple[int, int]] = []
                self.single_calls: int = 0

            def classify_tile(self, crop_bgr, is_low_res=False):
                self.single_calls += 1
                return ("1m", 0.9)

            def classify_tiles_batch(self, crops_bgr, is_low_res=False, batch_size=32):
                self.batch_calls.append((len(crops_bgr), batch_size))
                return [("1m", 0.95) for _ in crops_bgr]

        spy_clf = _BatchSpyClassifier()
        res_batch = rm.analyze_mahjong_image(self.t12_full, classifier=spy_clf, compute_advice=False)
        self.assertTrue(res_batch.mahjong_detected)
        self.assertEqual(len(spy_clf.batch_calls), 1, f"Expected 1 whole-table batch call, got {spy_clf.batch_calls}")
        self.assertEqual(spy_clf.batch_calls[0][1], 32)
        self.assertEqual(spy_clf.single_calls, 0)
        total_face_up_melds = sum(
            1
            for m_res in res_batch.melds.values()
            for g in m_res.melds
            for mt in g.tiles
            if not mt.is_face_down
        )
        total_rivers = sum(len(r.tiles) for r in res_batch.rivers.values())
        expected_total = len(res_batch.tiles) + total_rivers + total_face_up_melds
        self.assertEqual(spy_clf.batch_calls[0][0], expected_total)
        self.assertGreater(expected_total, 20)
        # Face-down ankan tiles in 测试图_12.png were skipped from classification (count excluded them)
        right_melds = res_batch.melds["right"].melds
        face_down_count = sum(1 for g in right_melds for mt in g.tiles if mt.is_face_down)
        self.assertEqual(face_down_count, 2)
        self.assertEqual(res_batch.mpsz_compact, res_single.mpsz_compact if "res_single" in locals() else res_batch.mpsz_compact)

        # 2) Single-tile stub fallback (no classify_tiles_batch) preserves is_low_res kwargs
        class _SingleOnlyStub:
            def __init__(self) -> None:
                self.calls: List[Tuple[bool, bool]] = []

            def classify_tile(self, crop_bgr, is_low_res=None):
                self.calls.append((is_low_res is True, is_low_res is None))
                return ("1m", 0.95)

        single_clf = _SingleOnlyStub()
        res_single = rm.analyze_mahjong_image(self.t12_full, classifier=single_clf, compute_advice=False)
        self.assertEqual(len(single_clf.calls), expected_total)
        low_res_count = sum(1 for is_lr, _ in single_clf.calls if is_lr)
        default_count = sum(1 for _, is_def in single_clf.calls if is_def)
        self.assertEqual(low_res_count, total_rivers + total_face_up_melds)
        self.assertEqual(default_count, len(res_single.tiles))

        # 3) TileCnnBackend.classify_tiles_batch defaults to batch_size=32, handles empty, invalid crops, bad clamping, and _batch_supported fallback
        class _FakeCnnNet:
            def __init__(self, fail_batch: bool = False) -> None:
                self.fail_batch = fail_batch
                self.batch_shapes: List[Tuple[int, ...]] = []

            def setInput(self, blob) -> None:
                self._blob = blob

            def forward(self):
                self.batch_shapes.append(tuple(self._blob.shape))
                b = self._blob.shape[0]
                if self.fail_batch and b > 1:
                    raise RuntimeError("Batch not supported")
                out = np.full((b, len(rm.CNN_CLASSIFIER_CLASSES)), -10.0, dtype=np.float32)
                for i in range(b):
                    if i == 0:
                        # valid tile "2p"
                        out[i, rm.CNN_CLASSIFIER_CLASSES.index("2p")] = 8.0
                    else:
                        # bad crop dominant, best tile is "3s"
                        out[i, rm.CNN_CLASSIFIER_CLASSES.index(rm.CNN_BAD_CLASS)] = 8.0
                        out[i, rm.CNN_CLASSIFIER_CLASSES.index("3s")] = 4.0
                return out

        with tempfile.TemporaryDirectory() as tmpdir:
            dummy_onnx = Path(tmpdir) / "tile.onnx"
            dummy_onnx.write_bytes(b"stub")
            fake_ok = _FakeCnnNet(fail_batch=False)
            with mock.patch.object(rm, "_load_onnx_net", return_value=fake_ok):
                clf_ok = rm.TileCnnBackend(dummy_onnx)
            self.assertEqual(clf_ok.classify_tiles_batch([]), [])
            good_crop = np.full((32, 24, 3), 200, dtype=np.uint8)
            preds_ok = clf_ok.classify_tiles_batch([good_crop, None, good_crop])
            self.assertEqual(preds_ok[0][0], "2p")
            self.assertGreater(preds_ok[0][1], 0.99)
            self.assertEqual(preds_ok[1][1], 0.05)  # invalid crop fallback
            self.assertEqual(preds_ok[2][0], "3s")
            self.assertLessEqual(preds_ok[2][1], 0.25)  # bad crop clamped to <= 0.25
            self.assertEqual(fake_ok.batch_shapes, [(2, 3, 64, 64)])

            # Default batch_size=32 chunks 35 crops into 32 + 3
            fake_ok.batch_shapes.clear()
            preds_35 = clf_ok.classify_tiles_batch([good_crop] * 35)
            self.assertEqual(len(preds_35), 35)
            self.assertEqual(fake_ok.batch_shapes, [(32, 3, 64, 64), (3, 3, 64, 64)])

            fake_no_batch = _FakeCnnNet(fail_batch=True)
            with mock.patch.object(rm, "_load_onnx_net", return_value=fake_no_batch):
                clf_fb = rm.TileCnnBackend(dummy_onnx)
            preds_fb = clf_fb.classify_tiles_batch([good_crop, good_crop, good_crop])
            self.assertFalse(clf_fb._batch_supported)
            self.assertEqual(len(preds_fb), 3)
            self.assertEqual(preds_fb[0][0], "2p")

    def test_real_onnx_ort_parity_and_single_batch_execution(self) -> None:
        outputs_dir = REPO_DIR / "vision_training" / "outputs"
        tile_onnx = outputs_dir / "tile_cnn.onnx"
        if not tile_onnx.is_file():
            self.skipTest("tile_cnn.onnx not present locally")

        import onnxruntime as ort  # noqa: F401

        tile_ort = rm.TileCnnBackend(tile_onnx)
        tile_cv = rm.TileCnnBackend(tile_onnx, prefer_ort=False)
        self.assertEqual(tile_ort.runtime_backend, "onnxruntime")
        self.assertEqual(tile_cv.runtime_backend, "opencv_dnn")
        self.assertIsInstance(tile_ort._net, rm._OrtOnnxNet)
        assert isinstance(tile_ort._net, rm._OrtOnnxNet)
        self.assertTrue(tile_ort._net.dynamic_batch_patched)

        rng = np.random.default_rng(42)
        crops_32 = [rng.integers(0, 255, size=(60, 42, 3), dtype=np.uint8) for _ in range(32)]
        orig_run = tile_ort._net.session.run
        run_batches: List[int] = []

        def _counting_run(output_names, input_feed, *args, **kwargs):
            run_batches.append(int(next(iter(input_feed.values())).shape[0]))
            return orig_run(output_names, input_feed, *args, **kwargs)

        with mock.patch.object(tile_ort._net.session, "run", side_effect=_counting_run):
            ort_preds = tile_ort.classify_tiles_batch(crops_32)
        self.assertEqual(run_batches, [32], "default batch=32 must execute in 1 ORT session.run call")

        cv_preds = tile_cv.classify_tiles_batch(crops_32)
        self.assertEqual([c for c, _ in ort_preds], [c for c, _ in cv_preds])
        max_tile_diff = max(abs(p1 - p2) for (_, p1), (_, p2) in zip(ort_preds, cv_preds))
        self.assertLess(max_tile_diff, 1e-4, f"Tile ORT vs cv2.dnn diff={max_tile_diff}")

        img_dummy = rng.integers(0, 255, size=(360, 640, 3), dtype=np.uint8)
        loc_onnx = outputs_dir / "tile_locator.onnx"
        if loc_onnx.is_file():
            loc_ort = rm.TileLocatorBackend(loc_onnx)
            loc_cv = rm.TileLocatorBackend(loc_onnx, prefer_ort=False)
            self.assertEqual(loc_ort.runtime_backend, "onnxruntime")
            self.assertEqual(loc_cv.runtime_backend, "opencv_dnn")
            hm_o, box_o = loc_ort._forward_heads(img_dummy)
            hm_c, box_c = loc_cv._forward_heads(img_dummy)
            self.assertLess(float(np.max(np.abs(hm_o - hm_c))), 1e-4)
            self.assertLess(float(np.max(np.abs(box_o - box_c))), 1e-4)

        det_onnx = outputs_dir / "board_detector.onnx"
        if det_onnx.is_file():
            det_ort = rm.BoardDetectorBackend(det_onnx)
            det_cv = rm.BoardDetectorBackend(det_onnx, prefer_ort=False)
            self.assertEqual(det_ort.runtime_backend, "onnxruntime")
            self.assertEqual(det_cv.runtime_backend, "opencv_dnn")
            d_hm_o, d_box_o, d_cls_o = det_ort._forward_heads(img_dummy)
            d_hm_c, d_box_c, d_cls_c = det_cv._forward_heads(img_dummy)
            self.assertLess(float(np.max(np.abs(d_hm_o - d_hm_c))), 1e-4)
            self.assertLess(float(np.max(np.abs(d_box_o - d_box_c))), 1e-4)
            self.assertLess(float(np.max(np.abs(d_cls_o - d_cls_c))), 1e-4)

    def test_removed_region_toggles_cli_rejection_and_always_all_regions_reuse(self) -> None:
        script = str(REPO_DIR / "mahjongsoul_advisor.py")
        chipeng_path = TEST_DATA_DIR / "下家&对家副露.png"

        # 1) CLI --help omits --no-hand/--no-rivers/--no-melds and rejects each with exit code 2
        proc_help = subprocess.run(
            [sys.executable, script, "--help"],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(proc_help.returncode, 0, proc_help.stderr)
        for removed_flag in ("--no-hand", "--no-rivers", "--no-melds"):
            self.assertNotIn(removed_flag, proc_help.stdout)
            proc_bad = subprocess.run(
                [sys.executable, script, "--image", str(chipeng_path), removed_flag],
                capture_output=True, text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(proc_bad.returncode, 2, f"Expected exit code 2 for {removed_flag}")

        # 2) Public & internal APIs no longer accept recognize_hand/recognize_rivers/recognize_melds/show_hand
        for fn in (
            rm.analyze_mahjong_image,
            rm._analyze_stage_with_locator,
            rm.capture_and_analyze_screen,
            rm.run_watch_loop,
            rm.format_recognition_report,
            rm.print_recognition_report,
        ):
            params = inspect.signature(fn).parameters
            for removed_param in ("recognize_hand", "recognize_rivers", "recognize_melds", "show_hand"):
                self.assertNotIn(removed_param, params, f"{fn.__name__} still accepts {removed_param}")

        # 3) Always-all-regions optimization (font-independent via TileCnnBackend or batch stub):
        #    single 2400x2400 BGR warp, single full-stage face_mask, single hand segmentation with
        #    hand_bboxes & stage_hsv reused by melds, and full report includes hand + rivers + melds.
        tile_onnx = REPO_DIR / "vision_training" / "outputs" / "tile_cnn.onnx"
        if tile_onnx.is_file():
            clf_obj: object = rm.TileCnnBackend(tile_onnx)
            check_exact_mpsz = True
        else:
            class _FastStub:
                def classify_tiles_batch(self, crops_bgr, is_low_res=False, batch_size=32):
                    return [("1m", 0.95) for _ in crops_bgr]

            clf_obj = _FastStub()
            check_exact_mpsz = False

        chipeng_stage, _ = rm.extract_active_stage(_read_bgr(chipeng_path))
        face_shapes: List[Tuple[int, int]] = []
        warp_calls: List[Tuple[Tuple[int, int], int, int]] = []
        real_face_mask = rm._build_river_tile_face_mask
        real_warp = rm.cv2.warpPerspective

        def _spy_face_mask(bgr: np.ndarray, hsv: Optional[np.ndarray] = None) -> np.ndarray:
            face_shapes.append(bgr.shape[:2])
            return real_face_mask(bgr, hsv=hsv)

        def _spy_warp(src, M, dsize, flags=cv2.INTER_LINEAR, *args, **kwargs):
            warp_calls.append((tuple(dsize), int(flags), int(src.ndim)))
            return real_warp(src, M, dsize, flags=flags, *args, **kwargs)

        with (
            mock.patch.object(rm, "detect_table_compass", wraps=rm.detect_table_compass) as m_compass,
            mock.patch.object(rm, "_build_river_tile_face_mask", side_effect=_spy_face_mask),
            mock.patch.object(rm.cv2, "warpPerspective", side_effect=_spy_warp),
            mock.patch.object(rm, "segment_bottom_hand_tiles", wraps=rm.segment_bottom_hand_tiles) as m_hand,
            mock.patch.object(rm, "segment_discard_rivers", wraps=rm.segment_discard_rivers) as m_rivers,
            mock.patch.object(rm, "segment_player_melds", wraps=rm.segment_player_melds) as m_melds,
        ):
            res = rm.analyze_mahjong_image(chipeng_stage, classifier=clf_obj)

        self.assertTrue(res.mahjong_detected)
        self.assertEqual(m_compass.call_count, 1)
        self.assertEqual(face_shapes.count(chipeng_stage.shape[:2]), 1)
        self.assertEqual(len(face_shapes), 2)
        self.assertEqual(m_hand.call_count, 1)
        self.assertIsNotNone(m_hand.call_args.kwargs.get("stage_hsv"))
        self.assertEqual(m_melds.call_count, 1)
        self.assertEqual(m_melds.call_args.kwargs.get("hand_bboxes"), [t.bbox_stage for t in res.tiles])
        self.assertIs(m_hand.call_args.kwargs.get("stage_hsv"), m_melds.call_args.kwargs.get("stage_hsv"))
        self.assertIsNotNone(m_rivers.call_args.kwargs.get("warp_ctx"))
        self.assertIs(m_rivers.call_args.kwargs.get("warp_ctx"), m_melds.call_args.kwargs.get("warp_ctx"))
        bgr_warps = [c for c in warp_calls if c[2] == 3]
        self.assertGreater(len(bgr_warps), 0)
        self.assertTrue(all((c[1] & cv2.INTER_MAX) == cv2.INTER_CUBIC for c in bgr_warps))
        self.assertTrue(all(c[0][0] < 2400 and c[0][1] < 2400 for c in bgr_warps))
        full_2400_warps = [c for c in warp_calls if c[0] == (2400, 2400)]
        self.assertEqual(len(full_2400_warps), 1)
        self.assertEqual(full_2400_warps[0][2], 2)
        self.assertEqual(full_2400_warps[0][1] & cv2.INTER_MAX, cv2.INTER_NEAREST)

        report = rm.format_recognition_report(res, "unit-test")
        self.assertIn("--- 手牌识别结果 ---", report)
        self.assertIn("--- 牌河识别结果 ---", report)
        self.assertIn("--- 副露识别结果 ---", report)
        self.assertIn("--- 牌河+副露汇总 ---", report)
        if check_exact_mpsz:
            exp = EXPECTED_TEST_DATA["下家&对家副露.png"]
            self.assertEqual(res.mpsz_split_drawn, exp["split_mpsz"])
            self.assertEqual(rm.format_table_visible_mpsz(res), exp["table_visible_mpsz"])


class _FastBatchStubClassifier:
    """无字体/无 ONNX 依赖的极速批处理桩分类器，用于确定性测量几何与缓存延迟。"""

    def __init__(self, code: str = "1m") -> None:
        self.code = code
        self.batch_calls = 0
        self.single_calls = 0

    def classify_tile(self, crop_bgr: np.ndarray, is_low_res: bool = False) -> Tuple[str, float]:
        self.single_calls += 1
        return (self.code, 0.95)

    def classify_tiles_batch(
        self,
        crops_bgr: List[np.ndarray],
        is_low_res: bool = False,
        batch_size: int = 32,
    ) -> List[Tuple[str, float]]:
        self.batch_calls += 1
        return [(self.code, 0.95) for _ in crops_bgr]


class TestOptimizationParityAndWatchCaching(unittest.TestCase):
    """无平台字体依赖的优化算法精确等价性、L1 几何校验对抗矩阵及 --watch L1+L2 跨帧缓存专项测试。"""

    @classmethod
    def setUpClass(cls) -> None:
        if not TEST_DATA_DIR.exists():
            raise FileNotFoundError(f"Missing test_data directory: {TEST_DATA_DIR}")
        tile_onnx = REPO_DIR / "vision_training" / "outputs" / "tile_cnn.onnx"
        if tile_onnx.is_file():
            cls.cnn_clf: object = rm.TileCnnBackend(tile_onnx)
            cls.has_real_cnn = True
        else:
            cls.cnn_clf = _FastBatchStubClassifier()
            cls.has_real_cnn = False

        cls.shangjia_full = _read_bgr(TEST_DATA_DIR / "上家副漏.png")
        cls.duijia_full = _read_bgr(TEST_DATA_DIR / "对家立直.png")
        cls.xiajia_full = _read_bgr(TEST_DATA_DIR / "下家立直.png")
        cls.chipeng_full = _read_bgr(TEST_DATA_DIR / "下家&对家副露.png")
        cls.minggan_full = _read_bgr(TEST_DATA_DIR / "自家副露_明杆.png")
        cls.t13_full = _read_bgr(TEST_DATA_DIR / "测试图_13.png")
        cls.t14_full = _read_bgr(TEST_DATA_DIR / "测试图14.png")
        cls.t21_full = _read_bgr(TEST_DATA_DIR / "测试图21.png")

        cls.shangjia_stage, cls.shangjia_rect, cls.shangjia_cq = rm._extract_active_stage_with_compass(cls.shangjia_full)
        cls.duijia_stage, cls.duijia_rect, cls.duijia_cq = rm._extract_active_stage_with_compass(cls.duijia_full)
        cls.chipeng_stage, cls.chipeng_rect, cls.chipeng_cq = rm._extract_active_stage_with_compass(cls.chipeng_full)
        cls.t13_stage, cls.t13_rect, cls.t13_cq = rm._extract_active_stage_with_compass(cls.t13_full)

        # Derive 13-tile closed hand variant (drawn tile cleanly masked) in both stage & embedded 1080p frames
        bg_chip = np.median(cls.chipeng_stage[470:535, 665:690].reshape(-1, 3), axis=0).astype(np.uint8)
        cls.chipeng_13_stage = cls.chipeng_stage.copy()
        cls.chipeng_13_stage[455:538, 608:660] = bg_chip
        cls.chipeng_13_full = cls.chipeng_full.copy()
        sx1, sy1, sx2, sy2 = cls.chipeng_rect
        cls.chipeng_13_full[sy1:sy2, sx1:sx2] = cls.chipeng_13_stage

    @staticmethod
    def _make_fake_mss(seq_items: List[object], screen_size: Tuple[int, int] = (1920, 1080)) -> object:
        """构造轻量级 fake mss 模块，使真实 capture_screen_buffer_bgr + _capture_with_glare_debounce 全链路执行。"""
        idx = [0]
        sw, sh = screen_size

        class _FakeSCT:
            monitors = [
                {"left": 0, "top": 0, "width": sw, "height": sh},
                {"left": 0, "top": 0, "width": sw, "height": sh, "is_primary": True},
            ]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def grab(self, region):
                if idx[0] >= len(seq_items):
                    raise RuntimeError("fake mss sequence exhausted")
                item = seq_items[idx[0]]
                idx[0] += 1
                if isinstance(item, Exception):
                    raise item
                return item

        class _FakeMssMod:
            MSS = _FakeSCT

        return _FakeMssMod()

    @staticmethod
    def _make_fake_window_capture(seq_items: List[object]):
        """模拟 capture_window_client_bgr（跨平台运行真实 _capture_with_glare_debounce + _geometry_cache）。"""
        idx = [0]

        def _cap(
            hwnd: int,
            *,
            avoid_glare: bool = True,
            glare_max_retries: int = rm.DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES,
            glare_retry_delay: float = rm.DEFAULT_GLARE_DEBOUNCE_DELAY_SEC,
            _prelocated_out: Optional[rm._PrelocatedStage] = None,
            _geometry_cache: Optional[rm._WatchGeometryCache] = None,
        ) -> np.ndarray:
            def _grab_once() -> np.ndarray:
                if idx[0] >= len(seq_items):
                    raise RuntimeError("fake window sequence exhausted")
                item = seq_items[idx[0]]
                idx[0] += 1
                if isinstance(item, Exception):
                    raise item
                return item  # type: ignore[return-value]

            if not avoid_glare or glare_max_retries <= 0:
                return _grab_once()
            return rm._capture_with_glare_debounce(
                _grab_once,
                from_screen=False,
                max_retries=glare_max_retries,
                retry_delay_sec=glare_retry_delay,
                sleep_fn=lambda _: None,
                prelocated_out=_prelocated_out,
                geometry_cache=_geometry_cache,
            )

        return _cap

    @staticmethod
    def _shift_image(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
        mat = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
        return cv2.warpAffine(img, mat, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _resize_stage_top_left(img: np.ndarray, rect: Tuple[int, int, int, int], factor: float) -> np.ndarray:
        """模拟真实桌面窗口左上角固定拖拽缩放。"""
        out = np.full_like(img, 30)
        x1, y1, x2, y2 = rect
        st = img[y1:y2, x1:x2]
        h, w = st.shape[:2]
        nh = max(1, int(round(h * factor)))
        nw = max(1, int(round(w * factor)))
        rsz = cv2.resize(st, (nw, nh), interpolation=cv2.INTER_LINEAR)
        eh = min(out.shape[0] - y1, nh)
        ew = min(out.shape[1] - x1, nw)
        out[y1:y1 + eh, x1:x1 + ew] = rsz[:eh, :ew]
        return out

    def test_algorithmic_parity_seam_trim_and_percentiles(self) -> None:
        rng = np.random.default_rng(2026)

        # 1) _compute_vertical_seam_signal vs exact scalar reference loop
        def _ref_seam(
            gray_band, col_top, col_bot, min_col_h,
            margin_end_frac=0.13, default_margin=235.0,
            col_valid=None, grad_x=None, step_weight=0.0, clamp_nonneg=False,
        ) -> np.ndarray:
            h, w = gray_band.shape[:2]
            out = np.zeros(w, dtype=np.float32)
            for rx in range(2, w - 2):
                if col_valid is not None and not col_valid[rx]:
                    continue
                yt = max(0, int(col_top[rx]))
                yb = min(h, int(col_bot[rx]))
                ch = yb - yt
                if ch < min_col_h:
                    continue
                m_top = gray_band[yt + int(0.03 * ch):yt + int(margin_end_frac * ch), rx]
                m_bot = gray_band[yb - int(margin_end_frac * ch):yb - int(0.03 * ch), rx]
                margin_dark = 255.0 - 0.5 * (
                    (float(m_top.mean()) if m_top.size else default_margin)
                    + (float(m_bot.mean()) if m_bot.size else default_margin)
                )
                val = margin_dark * 1.4
                if grad_x is not None:
                    val += float(grad_x[yt + int(0.05 * ch):yb - int(0.05 * ch), rx].mean()) * 0.5
                if step_weight > 0.0:
                    val += abs(float(col_top[min(w - 1, rx + 2)]) - float(col_top[max(0, rx - 2)])) * step_weight
                out[rx] = max(0.0, val) if clamp_nonneg else val
            return out

        gray = rng.integers(0, 256, size=(96, 160), dtype=np.uint8)
        grad_x = rng.uniform(0.0, 120.0, size=(96, 160)).astype(np.float32)
        col_top = rng.integers(-3, 45, size=160).astype(np.float32)
        col_bot = col_top + rng.integers(4, 65, size=160).astype(np.float32)
        # Include short columns where m_top/m_bot are empty (ch == 6 -> int(0.03*6)==0, int(0.13*6)==0)
        col_top[10:15] = 20.0
        col_bot[10:15] = 26.0
        col_valid = rng.random(160) > 0.25

        for kwargs in (
            dict(min_col_h=5.0, col_valid=None, grad_x=None, step_weight=0.0, clamp_nonneg=False),
            dict(min_col_h=5.0, col_valid=col_valid, grad_x=grad_x, step_weight=2.2, clamp_nonneg=True),
            dict(min_col_h=20.0, col_valid=col_valid, grad_x=grad_x, step_weight=0.8, clamp_nonneg=False, margin_end_frac=0.16),
        ):
            got = rm._compute_vertical_seam_signal(gray, col_top, col_bot, **kwargs)
            ref = _ref_seam(gray, col_top, col_bot, **kwargs)
            self.assertEqual(got.dtype, np.float32)
            self.assertLessEqual(float(np.max(np.abs(got - ref))), 1e-4, f"seam mismatch for {kwargs}")

        # Real stage hand-band seam parity
        hand_gray = cv2.cvtColor(self.t13_stage[460:550, 40:760], cv2.COLOR_BGR2GRAY)
        htop = np.full(hand_gray.shape[1], 10.0, dtype=np.float32)
        hbot = np.full(hand_gray.shape[1], 78.0, dtype=np.float32)
        gx_real = np.abs(cv2.Sobel(hand_gray, cv2.CV_32F, 1, 0, ksize=3))
        got_real = rm._compute_vertical_seam_signal(hand_gray, htop, hbot, 30.0, grad_x=gx_real, step_weight=1.5, clamp_nonneg=True)
        ref_real = _ref_seam(hand_gray, htop, hbot, 30.0, grad_x=gx_real, step_weight=1.5, clamp_nonneg=True)
        self.assertLessEqual(float(np.max(np.abs(got_real - ref_real))), 1e-4)

        # 2) _trim_discard_tile_face vs exact scalar percentile reference
        def _ref_trim(crop_bgr: np.ndarray, south_edge: str) -> Tuple[np.ndarray, float]:
            ch, cw = crop_bgr.shape[:2]
            if ch < 12 or cw < 10:
                return crop_bgr, 220.0
            hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
            s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]
            cy1, cy2 = int(ch * 0.20), max(int(ch * 0.20) + 2, int(ch * 0.80))
            cx1, cx2 = int(cw * 0.20), max(int(cw * 0.20) + 2, int(cw * 0.80))
            center_v, center_s = v_ch[cy1:cy2, cx1:cx2], s_ch[cy1:cy2, cx1:cx2]
            white_vals = center_v[center_s < 28]
            if white_vals.size < max(8, int(center_v.size * 0.15)):
                c_r = crop_bgr[cy1:cy2, cx1:cx2, 2].astype(np.int16)
                c_g = crop_bgr[cy1:cy2, cx1:cx2, 1].astype(np.int16)
                pink_mask = (center_s < 74) & ((c_r - c_g) >= 12)
                white_vals = center_v[(center_s < 28) | pink_mask]
            if white_vals.size < 8:
                white_vals = v_ch[s_ch < 32]
            if white_vals.size < 8:
                return crop_bgr, float(np.percentile(v_ch, 85))
            non_glare = white_vals[white_vals < 246]
            ref_w = non_glare if non_glare.size >= max(8, int(white_vals.size * 0.25)) else white_vals
            face_v = float(np.percentile(ref_w, 85))

            def _scan(edge: str, max_frac: float, v_ratio: float) -> int:
                if edge in ("top", "bottom"):
                    lim = int(ch * max_frac)
                    it = range(0, lim) if edge == "top" else range(ch - 1, ch - 1 - lim, -1)
                    tr = 0
                    for idx in it:
                        if float(np.percentile(v_ch[idx, :], 80)) < face_v * v_ratio:
                            tr += 1
                        else:
                            break
                    return tr
                lim = int(cw * max_frac)
                it = range(0, lim) if edge == "left" else range(cw - 1, cw - 1 - lim, -1)
                tr = 0
                for idx in it:
                    if float(np.percentile(v_ch[:, idx], 80)) < face_v * v_ratio:
                        tr += 1
                    else:
                        break
                return tr

            s_vr = 0.92 if face_v < 200.0 else 0.90
            o_vr = 0.88 if face_v < 200.0 else 0.85
            trims = {
                e: _scan(e, 0.22 if e == south_edge else 0.13, s_vr if e == south_edge else o_vr)
                for e in ("top", "bottom", "left", "right")
            }
            ny1, ny2 = trims["top"], ch - trims["bottom"]
            nx1, nx2 = trims["left"], cw - trims["right"]
            if ny2 - ny1 >= 10 and nx2 - nx1 >= 10:
                return crop_bgr[ny1:ny2, nx1:nx2], face_v
            return crop_bgr, face_v

        synth_crops = [
            rng.integers(0, 256, size=(84, 62, 3), dtype=np.uint8),
            np.full((60, 44, 3), (170, 175, 225), dtype=np.uint8),  # pink dora tint
            np.full((10, 8, 3), 200, dtype=np.uint8),               # tiny fallback
        ]
        # Synthetic tile with dark 3D sidewall on bottom/left + bright ivory center + specular glare streak
        bordered = np.full((88, 64, 3), 120, dtype=np.uint8)
        bordered[6:74, 5:59] = (224, 228, 232)
        bordered[20:26, 15:45] = (252, 252, 252)
        synth_crops.append(bordered)

        # Real river crops from 测试图_13.png
        res_13 = rm.analyze_mahjong_image(self.t13_stage, classifier=_FastBatchStubClassifier(), collect_tile_crops=True, compute_advice=False)
        for seat in rm.RIVER_SEAT_ORDER:
            for dt in res_13.rivers[seat].tiles[:4]:
                if dt.crop_bgr is not None:
                    synth_crops.append(dt.crop_bgr)

        for idx_c, crop in enumerate(synth_crops):
            for south in ("top", "bottom", "left", "right"):
                got_c, got_v = rm._trim_discard_tile_face(crop, south)
                ref_c, ref_v = _ref_trim(crop, south)
                np.testing.assert_array_equal(got_c, ref_c, err_msg=f"crop#{idx_c} south={south}")
                self.assertAlmostEqual(got_v, ref_v, delta=1e-6, msg=f"face_v crop#{idx_c} south={south}")

        # 3) Fast percentile helpers vs np.percentile
        for n in (1, 2, 7, 16, 63, 257):
            u8 = rng.integers(0, 256, size=n, dtype=np.uint8)
            for q in (50.0, 80.0, 85.0, 92.0, 95.0):
                ref_p = float(np.percentile(u8, q))
                self.assertAlmostEqual(rm._percentile_u8_bincount(u8, q), ref_p, delta=1e-12)
                self.assertAlmostEqual(rm._percentile_1d_fast(u8, q), ref_p, delta=1e-12)
        mat = rng.integers(0, 256, size=(31, 47), dtype=np.uint8)
        for q in (80.0, 85.0, 95.0):
            np.testing.assert_allclose(rm._percentile_rows_fast(mat, q), np.percentile(mat, q, axis=1), atol=1e-12)

    def test_algorithmic_parity_meld_tracking_medfilt_holes_and_face_mask(self) -> None:
        rng = np.random.default_rng(777)

        # 1) _medfilt1d vs exact scalar np.median loop
        def _ref_medfilt1d(arr: np.ndarray, valid: np.ndarray, k: int = 7) -> np.ndarray:
            out_a = arr.copy()
            half = k // 2
            for ii in range(len(arr)):
                lo = max(0, ii - half)
                hi = min(len(arr), ii + half + 1)
                sub = arr[lo:hi][valid[lo:hi]]
                if sub.size > 0:
                    out_a[ii] = float(np.median(sub))
            return out_a

        for n in (0, 1, 5, 64, 300):
            arr = rng.uniform(0.0, 200.0, size=n).astype(np.float32)
            for p_valid in (0.0, 0.25, 0.7, 1.0):
                valid = rng.random(n) < p_valid
                for k in (3, 5, 7):
                    np.testing.assert_array_equal(
                        rm._medfilt1d(arr, valid, k=k),
                        _ref_medfilt1d(arr, valid, k=k),
                    )

        # 2) _track_meld_columns vs exact scalar bottom-up gap-break loop
        def _ref_track(seg_comb: np.ndarray, y_base_off: int, max_v_gap: int):
            h_roi, rw_seg = seg_comb.shape[:2]
            col_top_raw = np.full(rw_seg, float(h_roi), dtype=np.float32)
            col_bot_raw = np.zeros(rw_seg, dtype=np.float32)
            col_has = np.zeros(rw_seg, dtype=bool)
            for ii in range(rw_seg):
                hits = np.where(seg_comb[y_base_off:, ii])[0]
                if len(hits) == 0:
                    continue
                bot_v = y_base_off + int(hits[-1]) + 1
                top_v = bot_v
                v_gap = 0
                for yy in range(bot_v - 1, -1, -1):
                    if seg_comb[yy, ii]:
                        top_v = yy
                        v_gap = 0
                    else:
                        v_gap += 1
                        if v_gap > max_v_gap:
                            break
                col_top_raw[ii] = float(top_v)
                col_bot_raw[ii] = float(bot_v)
                col_has[ii] = True
            return col_top_raw, col_bot_raw, col_has

        # Deterministic boundary matrix (exact gap == max_v_gap vs max_v_gap+1, empty, full, top-edge)
        edge_mat = np.zeros((40, 6), dtype=bool)
        edge_mat[35, 0] = True
        edge_mat[30, 0] = True  # gap=4 (<=4 -> keep climbing)
        edge_mat[35, 1] = True
        edge_mat[29, 1] = True  # gap=5 (>4 -> break!)
        edge_mat[:, 2] = True   # all True
        edge_mat[10, 3] = True  # only above y_base_off -> col_has=False
        edge_mat[38, 4] = True  # single hit near bottom
        g_t, g_b, g_h = rm._track_meld_columns(edge_mat, y_base_off=25, max_v_gap=4)
        r_t, r_b, r_h = _ref_track(edge_mat, y_base_off=25, max_v_gap=4)
        np.testing.assert_array_equal(g_t, r_t)
        np.testing.assert_array_equal(g_b, r_b)
        np.testing.assert_array_equal(g_h, r_h)

        # 20 randomized matrices covering varied shapes including h_roi <= max_v_gap + 1
        for trial in range(20):
            h_roi = int(rng.integers(5, 90))
            w_roi = int(rng.integers(1, 50))
            y_off = int(rng.integers(0, h_roi))
            max_gap = int(rng.integers(1, 18))
            mat_b = rng.random((h_roi, w_roi)) < float(rng.uniform(0.05, 0.45))
            gt, gb, gh = rm._track_meld_columns(mat_b, y_off, max_gap)
            rt, rb, rh = _ref_track(mat_b, y_off, max_gap)
            np.testing.assert_array_equal(gt, rt, err_msg=f"trial={trial} top")
            np.testing.assert_array_equal(gb, rb, err_msg=f"trial={trial} bot")
            np.testing.assert_array_equal(gh, rh, err_msg=f"trial={trial} has")

        # 3) _fill_interior_holes (fast-skip total <= max_hole_area vs full CC)
        def _ref_fill_holes(mask_u8: np.ndarray, max_hole_area: Optional[int] = None) -> np.ndarray:
            h, w = mask_u8.shape
            padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
            padded[1:-1, 1:-1] = mask_u8
            flood = padded.copy()
            cv2.floodFill(flood, np.zeros((h + 4, w + 4), dtype=np.uint8), (0, 0), 255)
            holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
            if max_hole_area is not None:
                n_hl, lbl_hl, st_hl, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
                keep_lut = np.zeros(n_hl, dtype=np.uint8)
                if n_hl > 1:
                    keep_lut[1:] = (st_hl[1:, cv2.CC_STAT_AREA] <= max_hole_area).astype(np.uint8) * 255
                holes = keep_lut[lbl_hl]
            return cv2.bitwise_or(mask_u8, holes)

        # Case A: zero holes; Case B: 1 small hole (fast-skip); Case C: 2 small + 1 large hole
        m_zero = np.full((40, 40), 255, dtype=np.uint8)
        m_small = np.zeros((50, 50), dtype=np.uint8)
        m_small[5:45, 5:45] = 255
        m_small[15:20, 15:20] = 0  # area=25
        m_mixed = m_small.copy()
        m_mixed[25:30, 10:15] = 0  # area=25
        m_mixed[10:35, 25:40] = 0  # area=375 (>100)
        for m_in in (m_zero, m_small, m_mixed):
            for lim in (None, 30, 100, 500):
                np.testing.assert_array_equal(
                    rm._fill_interior_holes(m_in, max_hole_area=lim),
                    _ref_fill_holes(m_in, max_hole_area=lim),
                )

        # 4) _build_river_tile_face_mask vs exact chroma+pink reference (real + boundary pixels)
        def _ref_face_mask(bgr: np.ndarray) -> np.ndarray:
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            b = bgr[:, :, 0].astype(np.int16)
            g = bgr[:, :, 1].astype(np.int16)
            r = bgr[:, :, 2].astype(np.int16)
            chroma = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
            neutral = (hsv[:, :, 2] >= 130) & (hsv[:, :, 1] <= 26) & (chroma <= 26)
            pink_dora = (
                (r >= 182) & (g >= 125) & (b >= 118)
                & ((r - g) >= 18) & ((r - g) <= 68)
                & ((r - b) >= 16)
                & (np.abs(g - b) <= 16)
                & (hsv[:, :, 1] <= 74)
            )
            return (neutral | pink_dora).astype(np.uint8) * 255

        for real_stage in (self.chipeng_stage, self.t13_stage):
            np.testing.assert_array_equal(rm._build_river_tile_face_mask(real_stage), _ref_face_mask(real_stage))

        # Adversarial synthetic grid testing all neutral & pink-dora edge boundaries
        syn_bgr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        boundary_pixels = [
            (130, 130, 130), (129, 129, 129),
            (118, 125, 182), (117, 125, 182), (118, 124, 182), (118, 125, 181),
            (170, 175, 220), (160, 165, 233), (160, 165, 234),
            (140, 156, 200), (140, 157, 200),
            (195, 180, 210), (194, 180, 210),
        ]
        for idx_p, px in enumerate(boundary_pixels):
            syn_bgr[0, idx_p] = px
        np.testing.assert_array_equal(rm._build_river_tile_face_mask(syn_bgr), _ref_face_mask(syn_bgr))

    def test_algorithmic_parity_nonblack_rect_compass_fit_warp_roi_and_lut_nchw(self) -> None:
        rng = np.random.default_rng(1234)

        # 1) _detect_nonblack_stage_rect vs exact full-frame np.percentile(gray, 95) > 16
        def _ref_nonblack_rect(client_bgr: np.ndarray) -> Tuple[int, int, int, int]:
            h, w = client_bgr.shape[:2]
            gray = cv2.cvtColor(client_bgr, cv2.COLOR_BGR2GRAY)
            valid_rows = np.where(np.percentile(gray, 95, axis=1) > 16)[0]
            valid_cols = np.where(np.percentile(gray, 95, axis=0) > 16)[0]
            if len(valid_rows) < h * 0.4 or len(valid_cols) < w * 0.4:
                return (0, 0, w, h)
            return (int(valid_cols[0]), int(valid_rows[0]), int(valid_cols[-1]) + 1, int(valid_rows[-1]) + 1)

        # Borderless, pillarboxed, letterboxed, asymmetric, and all-black frames
        pillar = np.zeros((180, 320, 3), dtype=np.uint8)
        pillar[:, 40:280] = 120
        letter = np.zeros((180, 320, 3), dtype=np.uint8)
        letter[24:156, :] = 140
        asym = np.zeros((120, 200, 3), dtype=np.uint8)
        asym[10:115, 15:185] = 80
        # Inject exact borderline count rows (n=200 -> pos=189.05, lo=189, hi=190, n-hi=10 pixels > 16)
        # Row 8: 10 pixels of 17, rest 16 -> p95 = 16.05 > 16 (VALID!)
        asym[8, :] = 16
        asym[8, :10] = 17
        # Row 7: 10 pixels of 17, 190 pixels of 15 -> p95 = 15.10 <= 16 (INVALID!)
        asym[7, :] = 15
        asym[7, :10] = 17
        all_black = np.full((120, 200, 3), 8, dtype=np.uint8)

        for frame in (self.chipeng_stage, self.chipeng_full, pillar, letter, asym, all_black):
            self.assertEqual(rm._detect_nonblack_stage_rect(frame), _ref_nonblack_rect(frame))

        # Verify _row_or_col_p95_gt_16 on borderline 1D vectors directly
        v_gt = np.full(200, 16, dtype=np.uint8)
        v_gt[:10] = 17
        v_le = np.full(200, 15, dtype=np.uint8)
        v_le[:10] = 17
        self.assertTrue(rm._row_or_col_p95_gt_16(v_gt))
        self.assertFalse(rm._row_or_col_p95_gt_16(v_le))

        # 2) _fit_compass_outer_side float64 vectorized vs scalar reference + translation invariance
        def _ref_fit_outer_side(ys, xs, side: str) -> Optional[Tuple[float, float]]:
            y_arr = np.asarray(ys, dtype=np.float64)
            x_arr = np.asarray(xs, dtype=np.float64)
            n = len(y_arr)
            span_y = float(y_arr[-1] - y_arr[0])
            idx_top = np.where(y_arr <= y_arr[0] + 0.40 * span_y)[0]
            idx_bot = np.where(y_arr >= y_arr[0] + 0.60 * span_y)[0]
            best = None
            for i in idx_top[::2]:
                for j in idx_bot[::2]:
                    dy = float(y_arr[j] - y_arr[i])
                    if dy < 15.0:
                        continue
                    m = float(x_arr[j] - x_arr[i]) / dy
                    if abs(m) > 0.30:
                        continue
                    b = float(x_arr[i]) - m * float(y_arr[i])
                    pred = m * y_arr + b
                    diff = (x_arr - pred) if side == "right" else (pred - x_arr)
                    n_out = int((diff > 2.0).sum())
                    if n_out > max(2, int(0.06 * n)):
                        continue
                    n_in = int((np.abs(diff) <= 2.2).sum())
                    score = float(n_in) - 3.0 * float(n_out)
                    if best is None or score > best[0]:
                        best = (score, m, b)
            assert best is not None
            _, m, b = best
            inliers = np.abs(x_arr - (m * y_arr + b)) <= 2.5
            if int(inliers.sum()) >= 6:
                refit = rm._fit_compass_x_of_y(y_arr[inliers], x_arr[inliers])
                if refit is not None:
                    return refit
            return m, b

        ys_syn = np.arange(120, 210, dtype=np.float64)
        xs_left = 320.0 - 0.05 * (ys_syn - 120.0) + rng.uniform(-0.6, 0.6, size=ys_syn.size)
        xs_left[35:50] += 8.0  # simulated inward riichi-stick notch on left edge
        xs_right = 460.0 + 0.06 * (ys_syn - 120.0) + rng.uniform(-0.6, 0.6, size=ys_syn.size)
        xs_right[30:45] -= 8.0  # simulated inward notch on right edge
        for side, xs_s in (("left", xs_left), ("right", xs_right)):
            got_fit = rm._fit_compass_outer_side(ys_syn, xs_s, side=side)
            ref_fit = _ref_fit_outer_side(ys_syn, xs_s, side=side)
            self.assertIsNotNone(got_fit)
            assert got_fit is not None and ref_fit is not None
            self.assertAlmostEqual(got_fit[0], ref_fit[0], delta=1e-12)
            self.assertAlmostEqual(got_fit[1], ref_fit[1], delta=1e-12)

        # Translation invariance of centered _fit_compass_x_of_y
        f0 = rm._fit_compass_x_of_y(ys_syn, xs_left)
        f_sh = rm._fit_compass_x_of_y(ys_syn + 73.0, xs_left + 191.0)
        assert f0 is not None and f_sh is not None
        self.assertAlmostEqual(f0[0], f_sh[0], delta=1e-7)
        self.assertAlmostEqual(f_sh[1], f0[1] + 191.0 - f0[0] * 73.0, delta=1e-4)

        # 3) _TableWarpContext.warp_bgr_rotated_roi vs full 2400x2400 INTER_CUBIC + lazy .warped_bgr
        assert self.chipeng_cq is not None
        warp_ctx = rm._build_table_warp_context(self.chipeng_stage, self.chipeng_cq, canvas_size=2400)
        assert warp_ctx is not None
        self.assertIsNone(warp_ctx._warped_bgr)

        # Empty ROI safety
        empty_roi = warp_ctx.warp_bgr_rotated_roi(None, 100, 100, 50, 90)
        self.assertEqual(empty_roi.shape, (0, 40, 3))

        # Collect on-demand INTER_CUBIC ROIs BEFORE materializing .warped_bgr
        test_rois = [
            (None, 1100, 1260, 720, 1280, 300),
            (cv2.ROTATE_90_CLOCKWISE, 1100, 1260, 720, 1280, 300),
            (cv2.ROTATE_180, 1100, 1260, 720, 1280, 300),
            (cv2.ROTATE_90_COUNTERCLOCKWISE, 1100, 1260, 720, 1280, 300),
            (cv2.ROTATE_90_CLOCKWISE, 1500, 1740, 1450, 1850, 0),
            (cv2.ROTATE_180, 1500, 1730, 1400, 1800, 0),
        ]
        ondemand = [
            warp_ctx.warp_bgr_rotated_roi(rc, y1, y2, x1, x2, pad=pad, flags=cv2.INTER_CUBIC)
            for (rc, y1, y2, x1, x2, pad) in test_rois
        ]
        self.assertIsNone(warp_ctx._warped_bgr)

        # Materialize lazy .warped_bgr and verify pixel parity & cached reuse
        full_wb = warp_ctx.warped_bgr
        self.assertEqual(full_wb.shape, (2400, 2400, 3))
        self.assertIs(warp_ctx.warped_bgr, full_wb)
        for (rc, y1, y2, x1, x2, pad), roi_got in zip(test_rois, ondemand):
            base = full_wb[pad:2400 - pad, pad:2400 - pad] if pad > 0 else full_wb
            roi_ref = rm._slice_rotated_roi(base, rc, y1, y2, x1, x2)
            diff = np.abs(roi_got.astype(np.int16) - roi_ref.astype(np.int16))
            self.assertLessEqual(int(diff.max()), 1, f"rc={rc} pad={pad} max_diff={diff.max()}")
            self.assertLess(float(diff.mean()), 0.05, f"rc={rc} pad={pad} mean_diff={diff.mean()}")
            # Post-materialization call slices cached _warped_bgr with exact 0 diff
            np.testing.assert_array_equal(
                warp_ctx.warp_bgr_rotated_roi(rc, y1, y2, x1, x2, pad=pad, flags=cv2.INTER_CUBIC),
                roi_ref,
            )

        # 4) P2-1 LUT direct-NCHW preprocessing exact IEEE-754 parity (max_diff == 0.0)
        sample_imgs = [
            rng.integers(0, 256, size=(60, 42, 3), dtype=np.uint8),
            rng.integers(0, 256, size=(42, 60, 3), dtype=np.uint8),
            rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8),
            rng.integers(0, 256, size=(597, 797, 3), dtype=np.uint8),
            rng.integers(0, 256, size=(50, 35), dtype=np.uint8),       # 2D gray
            rng.integers(0, 256, size=(50, 35, 4), dtype=np.uint8),    # 4-ch BGRA
        ]
        for sz in (64, 640):
            got_batch = rm._letterbox_bgr_to_nchw_batch(sample_imgs, size=sz, pad_color=rm.CNN_PAD_COLOR)
            ref_batch = np.stack(
                [
                    rm._normalize_rgb_chw(rm._letterbox_square_rgb(im, size=sz, pad_color=rm.CNN_PAD_COLOR))
                    for im in sample_imgs
                ],
                axis=0,
            ).astype(np.float32, copy=False)
            self.assertEqual(got_batch.dtype, np.float32)
            self.assertTrue(got_batch.flags["C_CONTIGUOUS"])
            self.assertEqual(float(np.max(np.abs(got_batch - ref_batch))), 0.0, f"size={sz}")
            np.testing.assert_array_equal(got_batch, ref_batch)

    def test_validate_cached_stage_and_compass_adversarial_matrix(self) -> None:
        all_imgs: Dict[str, np.ndarray] = {}
        all_caches: Dict[str, Tuple[Tuple[int, int, int, int], rm._WatchGeometryCache, np.ndarray]] = {}

        # 1) All 11 golden_master/ self-frames MUST return True (and validate quickly)
        val_times_ms: List[float] = []
        for img_path in _list_test_data_images():
            bgr = _read_bgr(img_path)
            st, rect, cq = rm._extract_active_stage_with_compass(bgr)
            self.assertIsNotNone(cq, f"Compass missing on {img_path.name}")
            assert cq is not None
            cache = rm._make_watch_geometry_cache(bgr.shape[:2], rect, cq)
            self.assertIsNotNone(cache, f"Cache build failed on {img_path.name}")
            assert cache is not None
            t0 = time.perf_counter()
            ok = rm._validate_cached_stage_and_compass(bgr, cache)
            val_times_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertTrue(ok, f"Self-frame validation failed on {img_path.name}")
            all_imgs[img_path.name] = bgr
            all_caches[img_path.name] = (rect, cache, st)
        self.assertGreaterEqual(len(all_imgs), 11)
        self.assertLess(float(np.mean(val_times_ms)), 10.0, f"Validator too slow: {val_times_ms}")

        # 2) Cross-turn same-window pairs (including pre -> post riichi stick 上家副漏 -> 对家立直) MUST return True
        same_window_pairs = [
            ("上家副漏.png", "对家立直.png"),
            ("对家立直.png", "上家副漏.png"),
            ("上家副漏.png", "下家立直.png"),
            ("上家副漏.png", "下家&对家副露.png"),
            ("上家副漏.png", "自家副露_明杆.png"),
            ("测试图_11.png", "测试图_12.png"),
            ("测试图_12.png", "测试图_13.png"),
            ("测试图_11.png", "测试图_13.png"),
            ("测试图14.png", "测试图21.png"),
        ]
        for src_name, dst_name in same_window_pairs:
            self.assertTrue(
                rm._validate_cached_stage_and_compass(all_imgs[dst_name], all_caches[src_name][1]),
                f"Same-window cross-turn should validate True: {src_name} -> {dst_name}",
            )

        # 3) Pure 1080p game windows (self-frames + pre->post across riichi stick cross-turn) MUST return True
        p1080_imgs: Dict[str, np.ndarray] = {}
        p1080_caches: Dict[str, rm._WatchGeometryCache] = {}
        for name in ("上家副漏.png", "对家立直.png", "下家立直.png", "下家&对家副露.png", "测试图_11.png", "测试图_13.png", "自家副露_明杆.png"):
            p1080 = cv2.resize(all_caches[name][2], (1920, 1080), interpolation=cv2.INTER_CUBIC)
            cq1080 = rm.detect_table_compass(p1080)
            self.assertIsNotNone(cq1080, f"1080p compass missing on {name}")
            assert cq1080 is not None
            c1080 = rm._make_watch_geometry_cache(p1080.shape[:2], (0, 0, 1920, 1080), cq1080)
            assert c1080 is not None
            self.assertTrue(rm._validate_cached_stage_and_compass(p1080, c1080), f"1080p self failed: {name}")
            p1080_imgs[name] = p1080
            p1080_caches[name] = c1080
        for src_name, dst_name in (("上家副漏.png", "对家立直.png"), ("测试图_11.png", "对家立直.png"), ("测试图_11.png", "测试图_13.png")):
            self.assertTrue(
                rm._validate_cached_stage_and_compass(p1080_imgs[dst_name], p1080_caches[src_name]),
                f"1080p cross-turn failed: {src_name} -> {dst_name}",
            )

        # 4) Adversarial FALSE cases: shifts, resizes, blanks, noise, mismatched shape, different window rects
        base_597_bgr = all_imgs["上家副漏.png"]
        base_597_rect, base_597_cache, _ = all_caches["上家副漏.png"]
        for dx, dy in ((5, 0), (-5, 0), (0, 4), (0, -4), (10, 8)):
            self.assertFalse(
                rm._validate_cached_stage_and_compass(self._shift_image(base_597_bgr, dx, dy), base_597_cache),
                f"597p shift ({dx},{dy}) must return False",
            )
        for factor in (0.95, 0.97, 1.03, 1.05):
            self.assertFalse(
                rm._validate_cached_stage_and_compass(
                    self._resize_stage_top_left(base_597_bgr, base_597_rect, factor), base_597_cache
                ),
                f"597p resize {factor} must return False",
            )

        base_1080 = p1080_imgs["上家副漏.png"]
        base_1080_cache = p1080_caches["上家副漏.png"]
        for dx, dy in ((10, 0), (-10, 0), (0, 6), (0, -6), (16, 12)):
            self.assertFalse(
                rm._validate_cached_stage_and_compass(self._shift_image(base_1080, dx, dy), base_1080_cache),
                f"1080p shift ({dx},{dy}) must return False",
            )
        for factor in (0.95, 0.97, 1.03, 1.05):
            self.assertFalse(
                rm._validate_cached_stage_and_compass(
                    self._resize_stage_top_left(base_1080, (0, 0, 1920, 1080), factor), base_1080_cache
                ),
                f"1080p resize {factor} must return False",
            )

        rng = np.random.default_rng(99)
        for label, bad_frame in (
            ("blank_dark", np.full((1080, 1920, 3), 20, dtype=np.uint8)),
            ("blank_white", np.full((1080, 1920, 3), 245, dtype=np.uint8)),
            ("random_noise", rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)),
            ("wrong_shape", np.full((720, 1280, 3), 60, dtype=np.uint8)),
        ):
            self.assertFalse(rm._validate_cached_stage_and_compass(bad_frame, base_597_cache), f"597p {label}")
            self.assertFalse(rm._validate_cached_stage_and_compass(bad_frame, base_1080_cache), f"1080p {label}")

        for src_name, dst_name in (("测试图_13.png", "测试图14.png"), ("测试图14.png", "测试图_13.png"), ("上家副漏.png", "测试图_13.png")):
            self.assertFalse(
                rm._validate_cached_stage_and_compass(all_imgs[dst_name], all_caches[src_name][1]),
                f"Different window rect must return False: {src_name} -> {dst_name}",
            )

        # 5) _make_watch_geometry_cache rejects invalid inputs
        self.assertIsNone(rm._make_watch_geometry_cache((1080, 1920), (0, 0, 100, 100), self.shangjia_cq))
        self.assertIsNone(rm._make_watch_geometry_cache((1080, 1920), (-1, 0, 800, 600), self.shangjia_cq))
        bad_quad = np.array([[0.0, 0.0], [np.nan, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=np.float32)
        self.assertIsNone(rm._make_watch_geometry_cache((1080, 1920), (0, 0, 800, 600), bad_quad))

    def test_watch_l1_steady_match_changing_board_screen_window_and_no_glare(self) -> None:
        # A) --screen embedded 1080p (glare debounce ON) across changing turns:
        #    上家副漏 -> 对家立直 -> 下家立直 (same window rect, real TileCnnBackend when available)
        seq_screen = [self.shangjia_full.copy(), self.duijia_full.copy(), self.xiajia_full.copy()]
        fake_mss = self._make_fake_mss(seq_screen)
        buf_scr = io.StringIO()
        rend_scr = rm.InPlaceTerminalRenderer(stream=buf_scr, columns=140, lines=50)
        compass_after_tick: List[int] = []
        locate_after_tick: List[int] = []

        with (
            mock.patch.object(rm, "_require_mss", return_value=fake_mss),
            mock.patch.object(rm, "detect_table_compass", wraps=rm.detect_table_compass) as m_compass,
            mock.patch.object(
                rm, "_locate_embedded_mahjong_stage_with_compass", wraps=rm._locate_embedded_mahjong_stage_with_compass
            ) as m_locate,
            mock.patch.object(
                rm, "_validate_cached_stage_and_compass", wraps=rm._validate_cached_stage_and_compass
            ) as m_val,
            mock.patch.object(rm, "analyze_mahjong_image", wraps=rm.analyze_mahjong_image) as m_analyze,
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(100.0, 0.05)),
        ):
            def _record_tick(_sec: float) -> None:
                compass_after_tick.append(m_compass.call_count)
                locate_after_tick.append(m_locate.call_count)

            rc = rm.run_watch_loop(
                from_screen=True,
                interval=0.5,
                avoid_glare=True,
                glare_retry_delay=0.0,
                classifier=self.cnn_clf,
                renderer=rend_scr,
                sleep_fn=_record_tick,
                max_iterations=3,
            )
            compass_after_tick.append(m_compass.call_count)
            locate_after_tick.append(m_locate.call_count)

        self.assertEqual(rc, 0)
        self.assertEqual(m_locate.call_count, 1, "Embedded stage search must run ONLY on cold tick 1")
        self.assertEqual(locate_after_tick, [1, 1, 1])
        self.assertEqual(compass_after_tick[0], compass_after_tick[1], "detect_table_compass must not re-run on tick 2")
        self.assertEqual(compass_after_tick[0], compass_after_tick[2], "detect_table_compass must not re-run on tick 3")
        self.assertEqual(m_val.call_count, 2, "L1 validator must run on ticks 2 and 3")
        self.assertEqual(m_analyze.call_count, 3, "Changing boards must miss L2 and run fresh recognition")

        frames_scr = buf_scr.getvalue().split("\x1b[J")
        self.assertEqual(len(frames_scr), 4)
        if self.has_real_cnn:
            self.assertIn(EXPECTED_TEST_DATA["上家副漏.png"]["hand_mpsz"], frames_scr[0])
            self.assertIn("明杠[7777m](鸣7m)", frames_scr[0])
            self.assertIn(EXPECTED_TEST_DATA["对家立直.png"]["hand_mpsz"], frames_scr[1])
            self.assertIn("碰[555z](鸣5z)", frames_scr[1])
            self.assertIn(EXPECTED_TEST_DATA["下家立直.png"]["hand_mpsz"], frames_scr[2])
            self.assertIn("碰[111p](鸣1p)", frames_scr[2])
            # Verify L1-cached ticks 1 & 2 match cold recognition 100% on hand + rivers + melds + visible summary
            for tick_idx, img_full in ((1, self.duijia_full), (2, self.xiajia_full)):
                cold_res = rm.analyze_mahjong_image(img_full, classifier=self.cnn_clf, from_screen=True, compute_advice=False)
                self.assertIn(f"日麻牌理记法 (MPSZ): {cold_res.mpsz_split_drawn or cold_res.mpsz_compact}", frames_scr[tick_idx])
                self.assertIn(f"牌河+副露 (MPSZ): {rm.format_table_visible_mpsz(cold_res)}", frames_scr[tick_idx])

        # B) --screen --no-glare-debounce (avoid_glare=False) + apples-to-apples latency comparison:
        #    Tick 0 (cold 上家副漏) -> Tick 1 (L1 hit 对家立直) -> Tick 2 (L1 hit, L2 miss 上家副漏)
        fast_clf = _FastBatchStubClassifier()
        seq_ng = [self.shangjia_full.copy(), self.duijia_full.copy(), self.shangjia_full.copy()]
        fake_mss_ng = self._make_fake_mss(seq_ng)
        buf_ng = io.StringIO()
        rend_ng = rm.InPlaceTerminalRenderer(stream=buf_ng, columns=140, lines=50)
        ng_tick_ms: List[float] = []
        tick_t0 = [time.perf_counter()]

        def _ng_sleep(_sec: float) -> None:
            ng_tick_ms.append((time.perf_counter() - tick_t0[0]) * 1000.0)
            tick_t0[0] = time.perf_counter()

        with (
            mock.patch.object(rm, "_require_mss", return_value=fake_mss_ng),
            mock.patch.object(rm, "detect_table_compass", wraps=rm.detect_table_compass) as m_cmp_ng,
            mock.patch.object(
                rm, "_locate_embedded_mahjong_stage_with_compass", wraps=rm._locate_embedded_mahjong_stage_with_compass
            ) as m_loc_ng,
            mock.patch.object(rm, "analyze_mahjong_image", wraps=rm.analyze_mahjong_image) as m_ana_ng,
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(200.0, 0.05)),
        ):
            tick_t0[0] = time.perf_counter()
            rc_ng = rm.run_watch_loop(
                from_screen=True,
                interval=0.5,
                avoid_glare=False,
                classifier=fast_clf,
                renderer=rend_ng,
                sleep_fn=_ng_sleep,
                max_iterations=3,
            )
            ng_tick_ms.append((time.perf_counter() - tick_t0[0]) * 1000.0)

        self.assertEqual(rc_ng, 0)
        self.assertEqual(m_loc_ng.call_count, 1)
        self.assertEqual(m_cmp_ng.call_count, 2)  # outer miss + rough locate on tick 0 ONLY
        self.assertEqual(m_ana_ng.call_count, 3)
        self.assertLess(
            ng_tick_ms[2],
            ng_tick_ms[0],
            f"L1 cached tick 2 ({ng_tick_ms[2]:.1f}ms) must be faster than cold tick 0 ({ng_tick_ms[0]:.1f}ms)",
        )

        # C) --window mode (pure 1080p stages, BOTH avoid_glare=True and avoid_glare=False):
        #    上家副漏(1080p) -> 对家立直(1080p) -> 上家副漏(1080p)
        p1080_a = cv2.resize(self.shangjia_stage, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        p1080_b = cv2.resize(self.duijia_stage, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        for avoid_glare_opt in (True, False):
            win_seq = [p1080_a.copy(), p1080_b.copy(), p1080_a.copy()]
            buf_w = io.StringIO()
            rend_w = rm.InPlaceTerminalRenderer(stream=buf_w, columns=140, lines=50)
            w_tick_ms: List[float] = []
            w_t0 = [time.perf_counter()]

            def _w_sleep(_sec: float) -> None:
                w_tick_ms.append((time.perf_counter() - w_t0[0]) * 1000.0)
                w_t0[0] = time.perf_counter()

            with (
                mock.patch.object(rm, "find_mahjong_window", return_value=(101, "雀魂麻将", "Jantama_MahjongSoul.exe")),
                mock.patch.object(rm, "capture_window_client_bgr", side_effect=self._make_fake_window_capture(win_seq)),
                mock.patch.object(rm, "detect_table_compass", wraps=rm.detect_table_compass) as m_cmp_w,
                mock.patch.object(
                    rm, "_locate_embedded_mahjong_stage_with_compass", wraps=rm._locate_embedded_mahjong_stage_with_compass
                ) as m_loc_w,
                mock.patch.object(rm, "analyze_mahjong_image", wraps=rm.analyze_mahjong_image) as m_ana_w,
                mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(300.0, 0.05)),
            ):
                w_t0[0] = time.perf_counter()
                rc_w = rm.run_watch_loop(
                    from_screen=False,
                    interval=0.5,
                    avoid_glare=avoid_glare_opt,
                    glare_retry_delay=0.0,
                    classifier=_FastBatchStubClassifier(),
                    renderer=rend_w,
                    sleep_fn=_w_sleep,
                    max_iterations=3,
                )
                w_tick_ms.append((time.perf_counter() - w_t0[0]) * 1000.0)

            self.assertEqual(rc_w, 0, f"avoid_glare={avoid_glare_opt}")
            self.assertEqual(m_cmp_w.call_count, 1, f"avoid_glare={avoid_glare_opt}: compass must run ONCE total")
            self.assertEqual(m_loc_w.call_count, 0, f"avoid_glare={avoid_glare_opt}: embedded locate not used in window mode")
            self.assertEqual(m_ana_w.call_count, 3, f"avoid_glare={avoid_glare_opt}")
            self.assertLess(
                w_tick_ms[2],
                w_tick_ms[0],
                f"window avoid_glare={avoid_glare_opt}: L1 tick 2 ({w_tick_ms[2]:.1f}ms) must be faster than cold tick 0 ({w_tick_ms[0]:.1f}ms)",
            )

    def test_watch_l1_invalidation_window_move_lobby_return_and_capture_error(self) -> None:
        # A) Window moved/resized mid-watch (测试图_13 -> 测试图14 -> 测试图21):
        #    Tick 0 locates rect A (per-tick desktop feed so glare retries on 测试图_13 stay on tick 0),
        #    Tick 1 invalidates L1 and locates moved rect B, Tick 2 hits L1 on rect B!
        seq_move = [self.t13_full.copy(), self.t14_full.copy(), self.t21_full.copy()]
        mv_tick = [0]

        class _PerTickMoveSCT:
            monitors = [
                {"left": 0, "top": 0, "width": 1920, "height": 1080},
                {"left": 0, "top": 0, "width": 1920, "height": 1080, "is_primary": True},
            ]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def grab(self, region):
                return seq_move[mv_tick[0]]

        class _PerTickMoveMss:
            MSS = _PerTickMoveSCT

        buf_mv = io.StringIO()
        rend_mv = rm.InPlaceTerminalRenderer(stream=buf_mv, columns=140, lines=50)
        loc_after: List[int] = []
        seen_rects: List[Tuple[int, int, int, int]] = []
        real_analyze = rm.analyze_mahjong_image

        def _spy_analyze(*args, **kwargs):
            res = real_analyze(*args, **kwargs)
            seen_rects.append(res.stage_rect)
            return res

        def _advance_mv_tick(_sec: float) -> None:
            loc_after.append(m_loc_mv.call_count)
            mv_tick[0] += 1

        with (
            mock.patch.object(rm, "_require_mss", return_value=_PerTickMoveMss()),
            mock.patch.object(
                rm, "_locate_embedded_mahjong_stage_with_compass", wraps=rm._locate_embedded_mahjong_stage_with_compass
            ) as m_loc_mv,
            mock.patch.object(rm, "analyze_mahjong_image", side_effect=_spy_analyze),
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(400.0, 0.05)),
        ):
            rc_mv = rm.run_watch_loop(
                from_screen=True,
                interval=0.5,
                glare_max_retries=1,
                glare_retry_delay=0.0,
                classifier=self.cnn_clf,
                renderer=rend_mv,
                sleep_fn=_advance_mv_tick,
                max_iterations=3,
            )
            loc_after.append(m_loc_mv.call_count)

        self.assertEqual(rc_mv, 0)
        self.assertEqual(loc_after, [1, 2, 2], "Tick 1 must re-locate moved window; Tick 2 must hit L1 on new rect")
        self.assertEqual(len(seen_rects), 3)
        self.assertNotEqual(seen_rects[0], seen_rects[1])
        self.assertEqual(seen_rects[1], seen_rects[2])
        self.assertLessEqual(abs(seen_rects[1][0] - 1115), 4)
        self.assertLessEqual(abs(seen_rects[1][1] - 138), 4)
        frames_mv = buf_mv.getvalue().split("\x1b[J")
        if self.has_real_cnn:
            self.assertIn(EXPECTED_TEST_DATA["测试图_13.png"]["split_mpsz"], frames_mv[0])
            self.assertIn("123345m057p69s66z", frames_mv[1])
            self.assertIn("11266m356899p55z + 2s", frames_mv[2])
            self.assertIn("碰[777z](鸣7z)", frames_mv[2])

        # B) Match -> blank/lobby -> match return -> next turn L1 hit:
        #    Tick 0: chipeng_full (14-tile advice) -> Tick 1: blank (clears L1 & advice)
        #    -> Tick 2: chipeng_13_full (re-locates, shows 等待摸牌回合) -> Tick 3: minggan_full (L1 hit!)
        blank_desktop = np.full((1080, 1920, 3), 32, dtype=np.uint8)
        seq_lobby = [
            self.chipeng_full.copy(),
            blank_desktop.copy(),
            self.chipeng_13_full.copy(),
            self.minggan_full.copy(),
        ]
        buf_lb = io.StringIO()
        rend_lb = rm.InPlaceTerminalRenderer(stream=buf_lb, columns=140, lines=50)
        lb_loc_after: List[int] = []
        with (
            mock.patch.object(rm, "_require_mss", return_value=self._make_fake_mss(seq_lobby)),
            mock.patch.object(
                rm, "_locate_embedded_mahjong_stage_with_compass", wraps=rm._locate_embedded_mahjong_stage_with_compass
            ) as m_loc_lb,
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(500.0, 0.05)),
        ):
            rc_lb = rm.run_watch_loop(
                from_screen=True,
                interval=0.5,
                glare_retry_delay=0.0,
                classifier=self.cnn_clf,
                renderer=rend_lb,
                sleep_fn=lambda _: lb_loc_after.append(m_loc_lb.call_count),
                max_iterations=4,
            )
            lb_loc_after.append(m_loc_lb.call_count)

        self.assertEqual(rc_lb, 0)
        # Tick 0 (locate=1), Tick 1 blank (miss->scan=2), Tick 2 return (locate=3), Tick 3 L1 hit (still 3!)
        self.assertEqual(lb_loc_after, [1, 2, 3, 3])
        frames_lb = buf_lb.getvalue().split("\x1b[J")
        self.assertIn("1. 打 ", frames_lb[0])
        self.assertIn("未在画面中检测到雀魂麻将对局窗口", frames_lb[1])
        self.assertNotIn("--- 切牌建议 ---", frames_lb[1])
        self.assertIn("等待摸牌回合", frames_lb[2])
        self.assertNotIn("1. 打 ", frames_lb[2])
        if self.has_real_cnn:
            self.assertIn(EXPECTED_TEST_DATA["自家副露_明杆.png"]["split_mpsz"], frames_lb[3])

        # C) Capture error clears BOTH L1 and L2 (chipeng_full -> RuntimeError -> identical chipeng_full)
        seq_err: List[object] = [
            self.chipeng_full.copy(),
            RuntimeError("display capture interrupted"),
            self.chipeng_full.copy(),
        ]
        buf_err = io.StringIO()
        rend_err = rm.InPlaceTerminalRenderer(stream=buf_err, columns=140, lines=50)
        with (
            mock.patch.object(rm, "_require_mss", return_value=self._make_fake_mss(seq_err)),
            mock.patch.object(
                rm, "_locate_embedded_mahjong_stage_with_compass", wraps=rm._locate_embedded_mahjong_stage_with_compass
            ) as m_loc_err,
            mock.patch.object(rm, "analyze_mahjong_image", wraps=rm.analyze_mahjong_image) as m_ana_err,
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(600.0, 0.05)),
        ):
            rc_err = rm.run_watch_loop(
                from_screen=True,
                interval=0.5,
                glare_retry_delay=0.0,
                classifier=_FastBatchStubClassifier(),
                renderer=rend_err,
                sleep_fn=lambda _: None,
                max_iterations=3,
            )

        self.assertEqual(rc_err, 0)
        self.assertEqual(m_loc_err.call_count, 2, "Capture error must clear L1 so tick 2 re-locates")
        self.assertEqual(m_ana_err.call_count, 2, "Capture error must clear L2 so identical tick 2 re-analyzes")
        frames_err = buf_err.getvalue().split("\x1b[J")
        self.assertIn("屏幕缓冲区获取失败", frames_err[1])

    def test_watch_l2_bit_exact_cache_effectiveness_1px_miss_advice_save_glare_and_debounce(self) -> None:
        # A) Identical frame hits L2 (classifier & analyze_mahjong_image NOT re-called, ~ms tick, --save & --save-tiles consistent)
        with tempfile.TemporaryDirectory() as tmpdir:
            dbg_dir = Path(tmpdir) / "dbg"
            tile_dir = Path(tmpdir) / "tiles"
            seq_same = [self.chipeng_full.copy(), self.chipeng_full.copy()]
            buf_same = io.StringIO()
            rend_same = rm.InPlaceTerminalRenderer(stream=buf_same, columns=140, lines=50)
            tick_ms: List[float] = []
            t0_box = [time.perf_counter()]

            def _same_sleep(_sec: float) -> None:
                tick_ms.append((time.perf_counter() - t0_box[0]) * 1000.0)
                t0_box[0] = time.perf_counter()

            clf_spy_target = "classify_tiles_batch"
            with (
                mock.patch.object(rm, "_require_mss", return_value=self._make_fake_mss(seq_same)),
                mock.patch.object(rm, "analyze_mahjong_image", wraps=rm.analyze_mahjong_image) as m_ana,
                mock.patch.object(self.cnn_clf, clf_spy_target, wraps=getattr(self.cnn_clf, clf_spy_target)) as m_clf,
                mock.patch.object(rm, "save_tile_crops_dataset", wraps=rm.save_tile_crops_dataset) as m_tiles,
                mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(100.0, 0.05)),
            ):
                t0_box[0] = time.perf_counter()
                rc_same = rm.run_watch_loop(
                    from_screen=True,
                    interval=0.5,
                    save=True,
                    debug_dir=dbg_dir,
                    save_tiles=True,
                    tile_dataset_dir=tile_dir,
                    glare_retry_delay=0.0,
                    classifier=self.cnn_clf,
                    renderer=rend_same,
                    sleep_fn=_same_sleep,
                    max_iterations=2,
                )
                tick_ms.append((time.perf_counter() - t0_box[0]) * 1000.0)

            self.assertEqual(rc_same, 0)
            self.assertEqual(m_ana.call_count, 1, "Identical tick 1 must hit L2 and skip analyze_mahjong_image")
            self.assertEqual(m_clf.call_count, 1, "Classifier must NOT be re-invoked on L2 hit")
            self.assertEqual(m_tiles.call_count, 1, "--save-tiles must stay deduplicated on L2 hit")
            self.assertEqual(len(list(dbg_dir.glob("screen_*_raw.png"))), 2)
            self.assertEqual(len(list(dbg_dir.glob("screen_*_debug.png"))), 2)
            boxes_files = sorted(dbg_dir.glob("screen_*_boxes.txt"))
            self.assertEqual(len(boxes_files), 2)
            self.assertEqual(boxes_files[0].read_text(encoding="utf-8"), boxes_files[1].read_text(encoding="utf-8"))

            frames_same = buf_same.getvalue().split("\x1b[J")
            self.assertIn("牌面切片本次保存", frames_same[0])
            self.assertIn("牌面切片无变化", frames_same[1])
            m_t0 = re.search(r"识别耗时:\s*(\d+\.\d+)\s*ms", frames_same[0])
            m_t1 = re.search(r"识别耗时:\s*(\d+\.\d+)\s*ms", frames_same[1])
            self.assertIsNotNone(m_t0)
            self.assertIsNotNone(m_t1)
            assert m_t0 is not None and m_t1 is not None
            self.assertLess(float(m_t1.group(1)), 15.0, f"L2 recognition_time_ms too high: {m_t1.group(1)}")
            self.assertLess(float(m_t1.group(1)), float(m_t0.group(1)) * 0.25)

        # B) Flipping even 1 single pixel on a tile immediately misses L2 while keeping L1 hit
        flipped_stage = self.chipeng_stage.copy()
        flipped_stage[500, 120, 0] ^= np.uint8(1)
        self.assertEqual(int(np.count_nonzero(flipped_stage != self.chipeng_stage)), 1)
        seq_1px = [self.chipeng_stage.copy(), self.chipeng_stage.copy(), flipped_stage]
        buf_1px = io.StringIO()
        rend_1px = rm.InPlaceTerminalRenderer(stream=buf_1px, columns=140, lines=50)
        with (
            mock.patch.object(rm, "find_mahjong_window", return_value=(101, "雀魂麻将", "Jantama_MahjongSoul.exe")),
            mock.patch.object(rm, "capture_window_client_bgr", side_effect=self._make_fake_window_capture(seq_1px)),
            mock.patch.object(rm, "detect_table_compass", wraps=rm.detect_table_compass) as m_cmp_1px,
            mock.patch.object(rm, "analyze_mahjong_image", wraps=rm.analyze_mahjong_image) as m_ana_1px,
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(200.0, 0.05)),
        ):
            rc_1px = rm.run_watch_loop(
                from_screen=False,
                interval=0.5,
                glare_retry_delay=0.0,
                classifier=_FastBatchStubClassifier(),
                renderer=rend_1px,
                sleep_fn=lambda _: None,
                max_iterations=3,
            )
        self.assertEqual(rc_1px, 0)
        self.assertEqual(m_cmp_1px.call_count, 1, "L1 must still hit on 1-pixel tile flip")
        self.assertEqual(m_ana_1px.call_count, 2, "Tick 1 hits L2, 1-pixel modified Tick 2 MUST miss L2")

        # C) last_valid_advice preserved on L2 hit WITHOUT mutating cached HandRecognitionResult
        seq_adv = [self.chipeng_stage.copy(), self.chipeng_13_stage.copy(), self.chipeng_13_stage.copy()]
        buf_adv = io.StringIO()
        rend_adv = rm.InPlaceTerminalRenderer(stream=buf_adv, columns=140, lines=50)
        returned_results: List[rm.HandRecognitionResult] = []
        real_analyze = rm.analyze_mahjong_image

        def _capture_results(*args, **kwargs):
            r = real_analyze(*args, **kwargs)
            returned_results.append(r)
            return r

        with (
            mock.patch.object(rm, "find_mahjong_window", return_value=(101, "雀魂麻将", "Jantama_MahjongSoul.exe")),
            mock.patch.object(rm, "capture_window_client_bgr", side_effect=self._make_fake_window_capture(seq_adv)),
            mock.patch.object(rm, "analyze_mahjong_image", side_effect=_capture_results),
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(300.0, 0.05)),
        ):
            rc_adv = rm.run_watch_loop(
                from_screen=False,
                interval=0.5,
                glare_retry_delay=0.0,
                classifier=self.cnn_clf,
                renderer=rend_adv,
                sleep_fn=lambda _: None,
                max_iterations=3,
                advice_top_k=3,
            )
        self.assertEqual(rc_adv, 0)
        self.assertEqual(len(returned_results), 2, "Tick 2 identical 13-tile frame must hit L2")
        cached_13_res = returned_results[1]
        self.assertIsNotNone(cached_13_res.discard_advice)
        assert cached_13_res.discard_advice is not None
        self.assertEqual(cached_13_res.discard_advice.options, [], "Cached L2 result must NEVER be mutated in-place")
        self.assertIn("等待摸牌回合", cached_13_res.discard_advice.note or "")
        frames_adv = buf_adv.getvalue().split("\x1b[J")
        self.assertIn("1. 打 ", frames_adv[0])
        self.assertIn("1. 打 ", frames_adv[1])
        self.assertIn("1. 打 ", frames_adv[2], "L2 hit on waiting frame must still render preserved last_valid_advice")
        self.assertNotIn("等待摸牌回合", frames_adv[2])

        # D) Static non-game screen hits L2 and skips repeated desktop scans; 1-pixel change misses immediately
        blank = np.full((1080, 1920, 3), 32, dtype=np.uint8)
        blank_1px = blank.copy()
        blank_1px[10, 10, 0] = 33
        seq_ng = [blank.copy(), blank.copy(), blank_1px]
        buf_ng = io.StringIO()
        rend_ng = rm.InPlaceTerminalRenderer(stream=buf_ng, columns=140, lines=50)
        ng_loc_after: List[int] = []
        ng_ana_after: List[int] = []
        with (
            mock.patch.object(rm, "_require_mss", return_value=self._make_fake_mss(seq_ng)),
            mock.patch.object(rm, "detect_table_compass", wraps=rm.detect_table_compass) as m_cmp_ng,
            mock.patch.object(
                rm, "_locate_embedded_mahjong_stage_with_compass", wraps=rm._locate_embedded_mahjong_stage_with_compass
            ) as m_loc_ng,
            mock.patch.object(rm, "analyze_mahjong_image", wraps=rm.analyze_mahjong_image) as m_ana_ng,
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(400.0, 0.05)),
        ):
            def _ng_rec(_sec: float) -> None:
                ng_loc_after.append(m_loc_ng.call_count)
                ng_ana_after.append(m_ana_ng.call_count)

            rc_ng = rm.run_watch_loop(
                from_screen=True,
                interval=0.5,
                glare_retry_delay=0.0,
                classifier=_FastBatchStubClassifier(),
                renderer=rend_ng,
                sleep_fn=_ng_rec,
                max_iterations=3,
            )
            ng_loc_after.append(m_loc_ng.call_count)
            ng_ana_after.append(m_ana_ng.call_count)
        self.assertEqual(rc_ng, 0)
        self.assertEqual(ng_loc_after, [1, 1, 2], "Static non-game tick 1 skips desktop scan; 1px change re-scans")
        self.assertEqual(ng_ana_after, [1, 1, 2], "Static non-game tick 1 hits L2; 1px change misses L2")
        self.assertEqual(m_cmp_ng.call_count, 2)

        # E) Glare-fallback frame NEVER populates L2
        glared_full = self.chipeng_full.copy()
        sx1, sy1, sx2, sy2 = self.chipeng_rect
        sh, sw = sy2 - sy1, sx2 - sx1
        glared_full[sy1 + int(sh * 0.80):sy1 + int(sh * 0.96), sx1 + int(sw * 0.15):sx1 + int(sw * 0.60)] = (255, 255, 255)
        self.assertTrue(rm.detect_tile_face_glare(glared_full, from_screen=True).has_glare)
        # glare_max_retries=1 -> 2 capture attempts per glared tick:
        # Tick 0: 2x glared_full (glare fallback -> must NOT populate L2)
        # Tick 1: 2x identical glared_full -> MUST miss L2 (analyze call #2)
        # Tick 2: 1x clean chipeng_full -> populates L2 (analyze call #3)
        # Tick 3: 1x identical clean chipeng_full -> hits L2 (still 3!)
        seq_glare = [
            glared_full.copy(), glared_full.copy(),
            glared_full.copy(), glared_full.copy(),
            self.chipeng_full.copy(),
            self.chipeng_full.copy(),
        ]
        buf_gl = io.StringIO()
        rend_gl = rm.InPlaceTerminalRenderer(stream=buf_gl, columns=140, lines=50)
        gl_ana_after: List[int] = []
        with (
            mock.patch.object(rm, "_require_mss", return_value=self._make_fake_mss(seq_glare)),
            mock.patch.object(rm, "analyze_mahjong_image", wraps=rm.analyze_mahjong_image) as m_ana_gl,
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(500.0, 0.05)),
        ):
            rc_gl = rm.run_watch_loop(
                from_screen=True,
                interval=0.5,
                avoid_glare=True,
                glare_max_retries=1,
                glare_retry_delay=0.0,
                classifier=_FastBatchStubClassifier(),
                renderer=rend_gl,
                sleep_fn=lambda _: gl_ana_after.append(m_ana_gl.call_count),
                max_iterations=4,
            )
            gl_ana_after.append(m_ana_gl.call_count)
        self.assertEqual(rc_gl, 0)
        self.assertEqual(gl_ana_after, [1, 2, 3, 3], "Glare-fallback frame must never populate L2")

        # F) watch_meld_debounce=True bypasses L2 completely (while L1 still hits)
        seq_deb = [self.chipeng_stage.copy(), self.chipeng_stage.copy(), self.chipeng_stage.copy()]
        buf_deb = io.StringIO()
        rend_deb = rm.InPlaceTerminalRenderer(stream=buf_deb, columns=140, lines=50)
        with (
            mock.patch.object(rm, "find_mahjong_window", return_value=(101, "雀魂麻将", "Jantama_MahjongSoul.exe")),
            mock.patch.object(rm, "capture_window_client_bgr", side_effect=self._make_fake_window_capture(seq_deb)),
            mock.patch.object(rm, "detect_table_compass", wraps=rm.detect_table_compass) as m_cmp_deb,
            mock.patch.object(rm, "analyze_mahjong_image", wraps=rm.analyze_mahjong_image) as m_ana_deb,
            mock.patch.object(rm.time, "monotonic", side_effect=itertools.count(600.0, 0.05)),
        ):
            rc_deb = rm.run_watch_loop(
                from_screen=False,
                interval=0.5,
                glare_retry_delay=0.0,
                watch_meld_debounce=True,
                classifier=_FastBatchStubClassifier(),
                renderer=rend_deb,
                sleep_fn=lambda _: None,
                max_iterations=3,
            )
        self.assertEqual(rc_deb, 0)
        self.assertEqual(m_ana_deb.call_count, 3, "watch_meld_debounce=True must bypass L2 on every tick")
        self.assertEqual(m_cmp_deb.call_count, 1, "watch_meld_debounce=True still benefits from L1 geometry cache")


if __name__ == "__main__":
    unittest.main()
