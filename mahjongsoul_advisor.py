#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
雀魂麻将 (Mahjong Soul) 零入侵实时捕获、牌桌识别与何切建议主程序

功能：
1. 自动查找本地运行的“雀魂麻将”窗口（支持桌面客户端 Jantama_MahjongSoul 与浏览器窗口），
   自动适配 Windows 高 DPI 缩放，采用 Windows Graphics Capture (WGC) 零入侵捕获 WebGL 硬件加速画面
   （不向目标窗口发送消息、不抢占焦点、不改变窗口状态），并支持直接读取屏幕缓冲区或本地截图分析。
2. 内置截图高光防抖机制（同时覆盖窗口截图与直接读屏两种方式）：截屏后自动检测牌面是否存在高光/宝牌流光遮挡，
   若检测到高光遮挡则短暂停顿后自动重新截图，直至获取无遮挡画面（或达到重试上限时选取遮挡最轻帧）再继续后续识别流程。
3. 自动去除窗口黑边还原游戏画布，识别全部 37 种日麻牌面（1m-9m/0m, 1p-9p/0p, 1s-9s/0s, 1z-7z），
   完整覆盖下部手牌（兼容第 14 张动态摸牌、悬停抬起与宝牌光效）、四家牌河（含横置立直牌）及四家副露（吃/碰/明杠/加杠/暗杠），
   按日本立直麻将标准 MPSZ 记录法输出结果。
4. 内置毫秒级精确日麻牌理引擎（标准形 / 七对子 / 国士无双），结合场上全部可见牌实时扣减剩余有效进张并给出最优切牌建议；
   支持 `--watch` 持续监视原地刷新，等待摸牌回合自动保留上一轮切牌建议并在新摸牌时实时更新。

用法：
    python mahjongsoul_advisor.py
    python mahjongsoul_advisor.py --image path/to/screenshot.png
    python mahjongsoul_advisor.py --window "雀魂麻将" --save --debug-dir debug_output
    python mahjongsoul_advisor.py --screen --watch --interval 0.5
"""

from __future__ import annotations

import argparse
import ctypes
from functools import lru_cache
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _require_mss() -> object:
    """惰性按需加载 mss（仅在 --screen 屏幕缓冲截屏或枚举显示器时导入，便于无 mss 的 Colab 环境导入本模块）。"""
    existing = globals().get("mss")
    if existing is not None:
        return existing
    try:
        import mss as _mss_mod  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "未安装 mss 库，无法使用屏幕缓冲区截屏（--screen）。请安装 mss 后重试。"
        ) from exc
    globals()["mss"] = _mss_mod
    return _mss_mod


def __getattr__(name: str) -> object:
    if name == "mss":
        return _require_mss()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Windows 平台按需导入只读窗口查询 (pywin32) 与 WGC 捕获库 (windows-capture)
if sys.platform == "win32":
    import win32gui
    import win32process
    try:
        from windows_capture import WindowsCapture as _WindowsCapture
    except ImportError:
        _WindowsCapture = None
else:
    _WindowsCapture = None


# ============================================================================
# 日麻牌面元数据与常见记法 (MPSZ)
# ============================================================================

TILE_CN_NAMES: Dict[str, str] = {
    "1m": "一万", "2m": "二万", "3m": "三万", "4m": "四万", "5m": "五万",
    "0m": "赤五万", "6m": "六万", "7m": "七万", "8m": "八万", "9m": "九万",
    "1p": "一筒", "2p": "二筒", "3p": "三筒", "4p": "四筒", "5p": "五筒",
    "0p": "赤五筒", "6p": "六筒", "7p": "七筒", "8p": "八筒", "9p": "九筒",
    "1s": "一索", "2s": "二索", "3s": "三索", "4s": "四索", "5s": "五索",
    "0s": "赤五索", "6s": "六索", "7s": "七索", "8s": "八索", "9s": "九索",
    "1z": "东", "2z": "南", "3z": "西", "4z": "北",
    "5z": "白", "6z": "发", "7z": "中",
}

EXCLUDED_PROCESS_NAMES = {
    "code.exe",
    "antigravity.exe",
    "powershell.exe",
    "pwsh.exe",
    "cmd.exe",
    "windowsterminal.exe",
    "conhost.exe",
    "python.exe",
    "pythonw.exe",
    "explorer.exe",
}


RIVER_SEAT_ORDER: Tuple[str, ...] = ("self", "right", "across", "left")
RIVER_SEAT_CN: Dict[str, str] = {
    "self": "自家(下)",
    "right": "下家(右)",
    "across": "对家(上)",
    "left": "上家(左)",
}

DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES: int = 5
DEFAULT_GLARE_DEBOUNCE_DELAY_SEC: float = 0.12
DEFAULT_VISION_TRAINING_DIR: Path = Path(__file__).resolve().parent / "vision_training"
DEFAULT_TILE_DATASET_DIR: Path = DEFAULT_VISION_TRAINING_DIR / "data_set" / "tile"


@dataclass
class _PrelocatedStage:
    """前置高光防抖阶段已定位的游戏舞台与记分盘结果，供 analyze_mahjong_image 直接复用"""
    stage_rect: Optional[Tuple[int, int, int, int]] = None
    compass_quad: Optional[np.ndarray] = None
    compass_checked: bool = False
    glare_detected: bool = False


@dataclass
class _WatchGeometryCache:
    """--watch 模式 Tier L1 跨帧游戏舞台与记分盘几何缓存"""
    frame_shape: Tuple[int, int]
    stage_rect: Tuple[int, int, int, int]
    compass_quad: np.ndarray
    H_val_96: np.ndarray


@dataclass
class TileGlareCheckResult:
    """手牌区域整体高光遮挡检测结果"""
    has_glare: bool
    glare_score: float
    glare_ratio: float = 0.0
    stage_rect: Optional[Tuple[int, int, int, int]] = None
    compass_quad: Optional[np.ndarray] = None
    compass_checked: bool = False


@dataclass
class DetectedTile:
    """单张检测到的手牌信息"""
    code: str                     # 日麻单张编码，如 '1m', '0p', '7z'
    confidence: float             # 分类置信度 (0~1)
    bbox_stage: Tuple[int, int, int, int]  # 在 16:9 游戏舞台中的 (x1, y1, x2, y2)
    is_drawn_tile: bool = False   # 是否为右侧独立自摸牌（与主手牌存在明显间距）
    crop_bgr: Optional[np.ndarray] = field(default=None, repr=False, compare=False)


@dataclass
class DiscardTile:
    """牌河中单张舍牌信息"""
    code: str
    confidence: float
    bbox_stage: Tuple[int, int, int, int]
    quad_stage: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int]]
    seat: str
    row: int
    index_in_row: int
    is_riichi: bool = False
    is_tsumogiri: bool = False
    crop_bgr: Optional[np.ndarray] = field(default=None, repr=False, compare=False)


@dataclass
class PlayerRiverResult:
    """单家牌河识别结果（按出牌时间顺序排列）"""
    seat: str
    seat_cn: str
    tiles: List[DiscardTile]
    mpsz_ordered: str
    mpsz_sorted: str


MELD_TYPE_CN: Dict[str, str] = {
    "chi": "吃",
    "pon": "碰",
    "minkan": "明杠",
    "kakan": "加杠",
    "ankan": "暗杠",
    "open": "副露",
}


@dataclass
class MeldTile:
    """副露区中的单张麻将牌"""
    code: str
    confidence: float
    bbox_stage: Tuple[int, int, int, int]
    quad_stage: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int]]
    is_called: bool = False
    is_kakan_added: bool = False
    is_face_down: bool = False
    crop_bgr: Optional[np.ndarray] = field(default=None, repr=False, compare=False)


@dataclass
class MeldGroup:
    """单组副露（吃/碰/明杠/加杠/暗杠）"""
    meld_type: str
    meld_type_cn: str
    tiles: List[MeldTile]
    mpsz: str
    called_tile: Optional[str] = None


@dataclass
class PlayerMeldsResult:
    """单家副露汇总（按鸣牌时间顺序，通常由右至左，即最早鸣牌在前）"""
    seat: str
    seat_cn: str
    melds: List[MeldGroup]
    mpsz_list: List[str]


@dataclass
class HandRecognitionResult:
    """整副手牌、四家牌河与四家副露识别结果"""
    tiles: List[DetectedTile]
    mpsz_compact: str             # 标准合并记法（赤五记为0），如 12306m456p789s112z
    mpsz_plain: str               # 不区分赤宝牌记法（赤五记为5），如 12356m456p789s112z
    mpsz_split_drawn: Optional[str]  # 若存在摸牌间距，输出如 "12306m456p789s11z + 2z"
    stage_rect: Tuple[int, int, int, int]  # (sx1, sy1, sx2, sy2)
    rivers: Dict[str, PlayerRiverResult] = field(default_factory=dict)
    compass_quad_stage: Optional[Tuple[Tuple[float, float], ...]] = None
    drawn_tile: Optional[DetectedTile] = None
    mahjong_detected: bool = False
    melds: Dict[str, PlayerMeldsResult] = field(default_factory=dict)
    recognition_time_ms: Optional[float] = None  # 纯图像识别耗时（毫秒），不含截屏、文件读写与分类器初始化
    discard_advice: Optional["DiscardAdviceResult"] = None  # 牌理向听与切牌建议


def _tile_sort_key(code: str) -> Tuple[int, float, int]:
    """日麻理牌顺序：万(m) -> 筒(p) -> 索(s) -> 字(z)，赤五(0)排在普通5前"""
    suit_order = {"m": 0, "p": 1, "s": 2, "z": 3}
    num_ch, suit_ch = code[0], code[1]
    suit_idx = suit_order.get(suit_ch, 9)
    if num_ch == "0":
        return (suit_idx, 4.9, 0)
    return (suit_idx, float(int(num_ch)), 1)


def format_mpsz(tile_codes: Sequence[str], use_zero_for_aka: bool = True, sort_tiles: bool = True) -> str:
    """
    将牌编码列表转换为日麻标准 MPSZ 字符串（天凤/雀魂牌理通用格式）。
    例如: ['2m', '3m', '0m', '4p', '5p', '6p', '1z', '1z'] -> '230m456p11z'
    """
    if not tile_codes:
        return ""
    items = sorted(tile_codes, key=_tile_sort_key) if sort_tiles else list(tile_codes)
    groups: List[str] = []
    cur_suit: Optional[str] = None
    cur_nums: List[str] = []

    for code in items:
        if len(code) != 2:
            continue
        num_ch, suit_ch = code[0], code[1]
        if not use_zero_for_aka and num_ch == "0":
            num_ch = "5"
        if suit_ch != cur_suit:
            if cur_suit is not None and cur_nums:
                groups.append("".join(cur_nums) + cur_suit)
            cur_suit = suit_ch
            cur_nums = [num_ch]
        else:
            cur_nums.append(num_ch)

    if cur_suit is not None and cur_nums:
        groups.append("".join(cur_nums) + cur_suit)
    return "".join(groups)


def format_table_visible_mpsz(result: HandRecognitionResult) -> str:
    """
    汇总四家牌河与四家副露中全部可见麻将牌，合并为一个按日麻标准排序的 MPSZ 字符串（不区分座位）。
    """
    codes: List[str] = []
    for seat in RIVER_SEAT_ORDER:
        if result.rivers:
            river = result.rivers.get(seat)
            if river is not None:
                codes.extend(t.code for t in river.tiles)
        if result.melds:
            mres = result.melds.get(seat)
            if mres is not None:
                for grp in mres.melds:
                    codes.extend(t.code for t in grp.tiles)
    return format_mpsz(codes, use_zero_for_aka=True, sort_tiles=True)


# ============================================================================
# Windows 窗口定位与高清截图
# ============================================================================

def enable_dpi_awareness() -> None:
    """启用 Per-Monitor DPI 感知，防止 Windows 高 DPI 缩放导致窗口底部被裁切"""
    if sys.platform != "win32":
        return
    for fn in (
        lambda: ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)),
        lambda: ctypes.windll.shcore.SetProcessDpiAwareness(2),
        lambda: ctypes.windll.user32.SetProcessDPIAware(),
    ):
        try:
            fn()
            return
        except Exception:
            pass


def get_current_desktop_name() -> str:
    """获取当前进程所属的 Win32 Desktop 名称（用于检测是否处于隔离桌面沙箱中）"""
    if sys.platform != "win32":
        return "non-windows"
    try:
        u32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        hdesk = u32.GetThreadDesktop(k32.GetCurrentThreadId())
        buf = ctypes.create_unicode_buffer(256)
        needed = ctypes.c_ulong()
        u32.GetUserObjectInformationW(hdesk, 2, buf, 512, ctypes.byref(needed))
        return buf.value
    except Exception:
        return "unknown"


def _isolated_desktop_error_message(action_desc: str) -> Optional[str]:
    """若当前进程运行在隔离桌面沙箱中，返回统一的用户指引错误信息；否则返回 None。"""
    desk = get_current_desktop_name()
    if desk.lower() == "default":
        return None
    return (
        f"当前终端运行在隔离桌面环境 ({desk}) 中，{action_desc}。\n"
        "请在普通 Windows 终端（PowerShell / CMD）中直接运行本脚本，或在设置中关闭终端沙箱 (Terminal Sandbox) 后重试。"
    )


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("cntUsage", ctypes.c_uint32),
        ("th32ProcessID", ctypes.c_uint32),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", ctypes.c_uint32),
        ("cntThreads", ctypes.c_uint32),
        ("th32ParentProcessID", ctypes.c_uint32),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", ctypes.c_uint32),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_DWMWA_CLOAKED = 14
_WGC_DEFAULT_TIMEOUT_SEC = 1.5

_WIN_API_LOCK = threading.Lock()
_WIN_APIS: Optional[Dict[str, object]] = None
_WGC_BORDER_TOGGLE_SUPPORTED: Optional[bool] = None


def _get_win_apis() -> Dict[str, object]:
    """惰性加载并绑定只读 Windows DLL 原型（kernel32 进程快照 + dwmapi 窗口属性），避免 64 位指针截断。"""
    global _WIN_APIS
    if _WIN_APIS is not None:
        return _WIN_APIS
    with _WIN_API_LOCK:
        if _WIN_APIS is not None:
            return _WIN_APIS

        def _bind(dll, name: str, restype, *argtypes) -> None:
            if hasattr(dll, name):
                fn = getattr(dll, name)
                fn.argtypes = list(argtypes)
                fn.restype = restype

        p_proc = ctypes.POINTER(_PROCESSENTRY32W)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _bind(kernel32, "CreateToolhelp32Snapshot", ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32)
        _bind(kernel32, "Process32FirstW", ctypes.c_int, ctypes.c_void_p, p_proc)
        _bind(kernel32, "Process32NextW", ctypes.c_int, ctypes.c_void_p, p_proc)
        _bind(kernel32, "CloseHandle", ctypes.c_int, ctypes.c_void_p)

        dwmapi = ctypes.WinDLL("dwmapi")
        _bind(dwmapi, "DwmGetWindowAttribute", ctypes.c_long, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32)

        _WIN_APIS = {
            "kernel32": kernel32,
            "dwmapi": dwmapi,
        }
        return _WIN_APIS


def _snapshot_process_names() -> Dict[int, str]:
    """通过内核进程快照获取 {pid: exe_name}，不向任何目标进程申请句柄。"""
    if sys.platform != "win32":
        return {}
    pid_map: Dict[int, str] = {}
    try:
        k32 = _get_win_apis()["kernel32"]
        TH32CS_SNAPPROCESS = 0x00000002
        invalid_handle = ctypes.c_void_p(-1).value
        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap or snap == invalid_handle:
            return pid_map
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            if k32.Process32FirstW(snap, ctypes.byref(entry)):
                while True:
                    pid_map[int(entry.th32ProcessID)] = entry.szExeFile
                    if not k32.Process32NextW(snap, ctypes.byref(entry)):
                        break
        finally:
            k32.CloseHandle(snap)
    except Exception:
        pass
    return pid_map


def _is_window_cloaked(hwnd: int) -> bool:
    """只读查询 DWM 窗口是否处于 Cloaked 状态（如隐藏在其它虚拟桌面或挂起）。"""
    if sys.platform != "win32":
        return False
    try:
        dwmapi = _get_win_apis()["dwmapi"]
        cloaked = ctypes.c_uint32(0)
        hr = int(
            dwmapi.DwmGetWindowAttribute(
                ctypes.c_void_p(int(hwnd)),
                _DWMWA_CLOAKED,
                ctypes.byref(cloaked),
                ctypes.sizeof(cloaked),
            )
        )
        return hr >= 0 and cloaked.value != 0
    except Exception:
        return False


def _get_window_frame_bounds(hwnd: int) -> Tuple[int, int, int, int]:
    """
    获取与 WGC 帧边界对齐的窗口外框坐标 (left, top, right, bottom)。
    优先使用只读的 DWMWA_EXTENDED_FRAME_BOUNDS（去除 Win10/11 不可见阴影边框），
    失败时回退到只读的 GetWindowRect。
    """
    if sys.platform == "win32":
        try:
            dwmapi = _get_win_apis()["dwmapi"]
            rect = _RECT()
            hr = int(
                dwmapi.DwmGetWindowAttribute(
                    ctypes.c_void_p(int(hwnd)),
                    _DWMWA_EXTENDED_FRAME_BOUNDS,
                    ctypes.byref(rect),
                    ctypes.sizeof(rect),
                )
            )
            if hr >= 0 and rect.right > rect.left and rect.bottom > rect.top:
                return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
        except Exception:
            pass
    try:
        wx1, wy1, wx2, wy2 = win32gui.GetWindowRect(hwnd)
    except win32gui.error as exc:
        raise RuntimeError(f"窗口句柄无效或窗口已关闭 (HWND={hwnd})。") from exc
    return int(wx1), int(wy1), int(wx2), int(wy2)


def _get_window_capture_geometry(
    hwnd: int,
) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """
    以纯只读方式校验目标窗口状态，并返回 (frame_bounds, client_screen_rect)。
    绝不向目标窗口发送任何消息，绝不还原最小化窗口或抢占焦点。
    """
    try:
        if not win32gui.IsWindow(hwnd):
            raise RuntimeError(f"窗口句柄无效或窗口已关闭 (HWND={hwnd})。")
        if win32gui.IsIconic(hwnd):
            raise RuntimeError(
                f"目标窗口已最小化 (HWND={hwnd})，请手动还原窗口后重试"
                "（为避免向目标窗口发送消息或改变窗口状态，程序不会自动还原或置顶窗口）。"
            )
        if _is_window_cloaked(hwnd):
            raise RuntimeError(
                f"目标窗口当前处于隐藏或位于其它虚拟桌面状态 (HWND={hwnd})，"
                "请切换到该窗口所在桌面并确保窗口可见后重试。"
            )

        cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
        client_w, client_h = int(cr - cl), int(cb - ct)
        if client_w <= 0 or client_h <= 0:
            raise RuntimeError(
                f"窗口客户区尺寸异常: client=({client_w}x{client_h})，请确认窗口未最小化且处于正常显示状态。"
            )
        cx1, cy1 = win32gui.ClientToScreen(hwnd, (int(cl), int(ct)))
        cx1, cy1 = int(cx1), int(cy1)
        client_screen_rect = (cx1, cy1, cx1 + client_w, cy1 + client_h)

        frame_bounds = _get_window_frame_bounds(hwnd)
    except win32gui.error as exc:
        raise RuntimeError(f"窗口句柄无效或窗口已关闭 (HWND={hwnd})。") from exc

    frame_w = frame_bounds[2] - frame_bounds[0]
    frame_h = frame_bounds[3] - frame_bounds[1]
    if frame_w <= 0 or frame_h <= 0:
        raise RuntimeError(
            f"窗口外框尺寸异常: frame=({frame_w}x{frame_h}), client=({client_w}x{client_h})"
        )
    return frame_bounds, client_screen_rect


def _crop_wgc_frame_to_client_area(
    frame_bgr: np.ndarray,
    frame_bounds: Tuple[int, int, int, int],
    client_screen_rect: Tuple[int, int, int, int],
) -> np.ndarray:
    """
    将 WGC 捕获的整窗帧（对齐 DWMWA_EXTENDED_FRAME_BOUNDS 或 GetWindowRect）
    精确裁剪为窗口客户区 (Client Area)，返回连续的 OpenCV BGR 数组。
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise RuntimeError(f"WGC 捕获帧格式异常: shape={frame_bgr.shape}")
    fh, fw = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    bx1, by1, bx2, by2 = (int(v) for v in frame_bounds)
    cx1, cy1, cx2, cy2 = (int(v) for v in client_screen_rect)
    bw, bh = bx2 - bx1, by2 - by1
    cw, ch = cx2 - cx1, cy2 - cy1
    if fw <= 0 or fh <= 0 or bw <= 0 or bh <= 0 or cw <= 0 or ch <= 0:
        raise RuntimeError(
            f"WGC 客户区裁剪参数异常: frame=({fw}x{fh}), bounds=({bw}x{bh}), client=({cw}x{ch})"
        )

    if fw == bw and fh == bh:
        ox1 = cx1 - bx1
        oy1 = cy1 - by1
        ox2 = ox1 + cw
        oy2 = oy1 + ch
    else:
        sx = fw / float(bw)
        sy = fh / float(bh)
        ox1 = int(round((cx1 - bx1) * sx))
        oy1 = int(round((cy1 - by1) * sy))
        ox2 = int(round((cx2 - bx1) * sx))
        oy2 = int(round((cy2 - by1) * sy))

    ox1 = max(0, min(fw - 1, ox1))
    oy1 = max(0, min(fh - 1, oy1))
    ox2 = max(ox1 + 1, min(fw, ox2))
    oy2 = max(oy1 + 1, min(fh, oy2))
    return np.ascontiguousarray(frame_bgr[oy1:oy2, ox1:ox2])


def find_mahjong_window(target_title: str = "雀魂麻将") -> Tuple[int, str, str]:
    """
    以严格只读方式查找“雀魂麻将”窗口，返回 (hwnd, window_title, process_name)。
    不发送窗口消息、不打开目标进程句柄、不修改任何窗口状态。
    优先级：
1. 进程名为 Jantama_MahjongSoul.exe 或标题完全等于 "雀魂麻将"
2. 标题包含 target_title（排除编辑器和终端窗口）
3. 标题包含 "雀魂" / "Mahjong Soul" / "Jantama"
    """
    if sys.platform != "win32":
        raise RuntimeError("窗口捕获仅支持 Windows 平台，非 Windows 环境请使用 --image 参数。")

    enable_dpi_awareness()
    pid_map = _snapshot_process_names()
    current_pid = os.getpid()
    candidates: List[Tuple[int, int, int, int, str, str]] = []

    def _enum_cb(hwnd: int, _) -> bool:
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
        except Exception:
            return True
        if int(pid) == current_pid:
            return True

        proc_name = pid_map.get(int(pid), "")
        proc_lower = proc_name.lower()
        if proc_lower in EXCLUDED_PROCESS_NAMES:
            return True

        try:
            title = win32gui.GetWindowText(hwnd).strip()
        except Exception:
            return True
        if not title:
            return True

        try:
            is_iconic = bool(win32gui.IsIconic(hwnd))
        except Exception:
            return True
        # 过滤过小的悬浮框/辅助窗口（保留已最小化窗口，以便在捕获阶段给出清晰还原提示）
        try:
            l, t, r, b = win32gui.GetClientRect(hwnd)
            if (r - l) < 320 or (b - t) < 200:
                if not is_iconic:
                    return True
        except Exception:
            pass

        score = 0
        if proc_lower == "jantama_mahjongsoul.exe":
            score += 100
        if title == target_title:
            score += 90
        elif target_title and target_title in title:
            score += 70
        elif any(k in title for k in ("雀魂", "雀魂麻將", "Mahjong Soul", "MahjongSoul", "Jantama")):
            score += 50

        if score > 0:
            is_cloaked = _is_window_cloaked(hwnd)
            candidates.append((score, 0 if is_iconic else 1, 0 if is_cloaked else 1, hwnd, title, proc_name))
        return True

    # 使用 ctypes 调用 EnumWindows，避免 pywin32 在隔离桌面句柄上因残留 LastError 抛出异常
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    @WNDENUMPROC
    def _c_enum_cb(hwnd_ptr, lparam) -> bool:
        if hwnd_ptr:
            _enum_cb(int(hwnd_ptr), None)
        return True

    ctypes.windll.kernel32.SetLastError(0)
    ctypes.windll.user32.EnumWindows(_c_enum_cb, 0)

    if not candidates:
        iso_msg = _isolated_desktop_error_message(f"无法跨沙箱枚举用户主桌面 (Default) 上的“{target_title}”窗口")
        if iso_msg is not None:
            raise RuntimeError(iso_msg)
        raise RuntimeError(f"未找到标题包含“{target_title}”的可见窗口，请确认雀魂麻将已打开。")

    candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    _, _, _, best_hwnd, best_title, best_proc = candidates[0]
    return best_hwnd, best_title, best_proc


def is_wgc_supported() -> bool:
    """检查当前 Windows 系统环境是否支持 Windows Graphics Capture (WGC)。"""
    if sys.platform != "win32" or _WindowsCapture is None:
        return False
    try:
        winver = sys.getwindowsversion()
        # Windows Graphics Capture 要求 Windows 10 1903 (build 18362) 及以上版本
        return (winver.major > 10) or (winver.major == 10 and winver.build >= 18362)
    except Exception:
        return False


def _grab_wgc_single_frame(
    *,
    window_hwnd: Optional[int] = None,
    monitor_index: Optional[int] = None,
    timeout_sec: float = _WGC_DEFAULT_TIMEOUT_SEC,
) -> np.ndarray:
    """
    通过第三方库 windows-capture (WGC) 抓取单帧并深拷贝为独立连续 BGR 数组。
    - 优先尝试关闭系统黄色捕获边框 (draw_border=False)；若在 Windows 10 旧版本上不受支持，
      自动降级为 draw_border=None 重试一次并缓存平台能力，避免后续 --watch 重复触发异常。
    - 始终在 finally 中确保后台抓帧线程停止并退出，杜绝句柄与线程泄漏。
    """
    global _WGC_BORDER_TOGGLE_SUPPORTED
    if _WindowsCapture is None:
        raise RuntimeError("未安装 windows-capture 库，无法使用 Windows Graphics Capture (WGC)。")

    def _run_once(draw_border: Optional[bool]) -> np.ndarray:
        done_event = threading.Event()
        state_lock = threading.Lock()
        captured_bgr: Optional[np.ndarray] = None
        closed_early = False
        callback_error: Optional[Exception] = None

        capture = _WindowsCapture(
            cursor_capture=False,
            draw_border=draw_border,
            window_hwnd=(int(window_hwnd) if window_hwnd is not None else None),
            monitor_index=(int(monitor_index) if monitor_index is not None else None),
        )

        @capture.event
        def on_frame_arrived(frame, capture_control) -> None:
            nonlocal captured_bgr, callback_error
            try:
                with state_lock:
                    if captured_bgr is None:
                        buf = getattr(frame, "frame_buffer", None)
                        if buf is None or buf.ndim != 3 or buf.shape[2] < 3 or buf.size == 0:
                            raise RuntimeError(
                                f"WGC 捕获帧缓冲异常: shape={None if buf is None else buf.shape}"
                            )
                        # 在回调退出与 capture_control.stop() 之前深拷贝为独立连续 BGR 数组，
                        # 避免底层 Rust/GPU 映射内存释放后产生悬垂视图
                        captured_bgr = np.ascontiguousarray(buf[:, :, :3])
            except Exception as exc:
                with state_lock:
                    if callback_error is None:
                        callback_error = exc
            finally:
                try:
                    capture_control.stop()
                except Exception:
                    pass
                done_event.set()

        @capture.event
        def on_closed() -> None:
            nonlocal closed_early
            with state_lock:
                if captured_bgr is None:
                    closed_early = True
            done_event.set()

        control = capture.start_free_threaded()
        try:
            signaled = done_event.wait(max(0.05, float(timeout_sec)))
        finally:
            if not control.is_finished():
                try:
                    control.stop()
                except Exception:
                    pass
            try:
                control.wait()
            except Exception:
                pass

        with state_lock:
            if callback_error is not None:
                raise RuntimeError(str(callback_error)) from callback_error
            if captured_bgr is not None:
                return captured_bgr
            if closed_early:
                raise EOFError("WGC capture session closed before first frame arrived")
            if not signaled:
                raise TimeoutError("WGC 等待窗口画面帧超时。")
            raise RuntimeError("WGC 捕获未能获取有效帧。")

    border_attempts: Tuple[Optional[bool], ...] = (
        (None,) if _WGC_BORDER_TOGGLE_SUPPORTED is False else (False, None)
    )
    for idx, draw_border in enumerate(border_attempts):
        try:
            frame_bgr = _run_once(draw_border)
            if draw_border is False:
                _WGC_BORDER_TOGGLE_SUPPORTED = True
            elif idx > 0:
                _WGC_BORDER_TOGGLE_SUPPORTED = False
            return frame_bgr
        except (TimeoutError, EOFError):
            raise
        except Exception as exc:
            msg_low = str(exc).lower()
            is_border_err = draw_border is False and (
                "border" in msg_low
                or "边框" in msg_low
                or "not supported" in msg_low
                or "unsupported" in msg_low
            )
            if is_border_err and idx + 1 < len(border_attempts):
                continue
            raise
    raise RuntimeError("WGC 单帧捕获失败。")


def _capture_window_frame_wgc(
    hwnd: int,
    timeout_sec: float = _WGC_DEFAULT_TIMEOUT_SEC,
) -> np.ndarray:
    """通过 windows-capture (WGC) 捕获指定 HWND 的完整 DWM 窗口帧（BGR）。"""
    if not is_wgc_supported():
        raise RuntimeError(
            "当前系统环境不支持 Windows Graphics Capture (WGC)，"
            "请确认系统为 Windows 10 1903 及以上版本且已安装 windows-capture。"
        )

    def _check_window_state_error(fallback_msg: str, cause: Exception) -> RuntimeError:
        try:
            is_win = bool(win32gui.IsWindow(hwnd))
            is_min = bool(win32gui.IsIconic(hwnd)) if is_win else False
        except Exception:
            is_win = False
            is_min = False
        if not is_win:
            return RuntimeError(f"捕获过程中目标窗口已关闭 (HWND={hwnd})。")
        if is_min:
            return RuntimeError(
                f"捕获过程中目标窗口被最小化 (HWND={hwnd})，请手动还原窗口后重试。"
            )
        return RuntimeError(fallback_msg)

    try:
        return _grab_wgc_single_frame(window_hwnd=int(hwnd), timeout_sec=timeout_sec)
    except EOFError as exc:
        iso_msg = _isolated_desktop_error_message(
            f"Windows Graphics Capture (WGC) 无法跨沙箱捕获用户主桌面 (Default) 上的窗口 (HWND={hwnd})"
        )
        if iso_msg is not None:
            raise RuntimeError(iso_msg) from exc
        raise _check_window_state_error(
            f"Windows Graphics Capture (WGC) 会话在收到首帧前已关闭 (HWND={hwnd})。",
            exc,
        ) from exc
    except TimeoutError as exc:
        iso_msg = _isolated_desktop_error_message(
            f"Windows Graphics Capture (WGC) 等待窗口画面帧超时 (HWND={hwnd})"
        )
        if iso_msg is not None:
            raise RuntimeError(iso_msg) from exc
        raise _check_window_state_error(
            f"Windows Graphics Capture (WGC) 等待窗口画面帧超时 (HWND={hwnd})，"
            "请确认目标窗口未最小化且正常渲染。",
            exc,
        ) from exc
    except Exception as exc:
        iso_msg = _isolated_desktop_error_message(
            f"Windows Graphics Capture (WGC) 无法跨沙箱捕获用户主桌面 (Default) 上的窗口 (HWND={hwnd})"
        )
        if iso_msg is not None:
            raise RuntimeError(iso_msg) from exc
        raise RuntimeError(
            f"Windows Graphics Capture (WGC) 无法绑定或捕获目标窗口 (HWND={hwnd}): {exc}"
        ) from exc


# ============================================================================
# 牌面高光遮挡检测与截屏防抖（手牌区整体快速检测）
# ============================================================================

def _fast_strip_black_borders_with_rect(client_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """降采样快速裁去窗口纯黑边（仅耗时 <0.2ms），返回 (stage_bgr, (sx1, sy1, sx2, sy2))"""
    h, w = client_bgr.shape[:2]
    if h < 80 or w < 120:
        return client_bgr, (0, 0, w, h)
    step_y = max(1, h // 180)
    step_x = max(1, w // 320)
    small_max = client_bgr[::step_y, ::step_x].max(axis=2)
    valid_r = np.where(small_max.max(axis=1) > 18)[0]
    valid_c = np.where(small_max.max(axis=0) > 18)[0]
    if len(valid_r) < len(small_max) * 0.4 or len(valid_c) < small_max.shape[1] * 0.4:
        return client_bgr, (0, 0, w, h)
    sy1 = int(valid_r[0]) * step_y
    sy2 = min(h, (int(valid_r[-1]) + 1) * step_y)
    sx1 = int(valid_c[0]) * step_x
    sx2 = min(w, (int(valid_c[-1]) + 1) * step_x)
    return client_bgr[sy1:sy2, sx1:sx2], (sx1, sy1, sx2, sy2)


_WATCH_VAL_96_DST: np.ndarray = np.array(
    [[16.0, 16.0], [80.0, 16.0], [80.0, 80.0], [16.0, 80.0]],
    dtype=np.float32,
)


def _make_watch_geometry_cache(
    frame_shape: Tuple[int, int],
    stage_rect: Tuple[int, int, int, int],
    compass_quad: Union[np.ndarray, Sequence[Tuple[float, float]]],
) -> Optional[_WatchGeometryCache]:
    """根据已定位的舞台矩形与记分盘四角构造 Tier L1 几何验证缓存（预计算 96x96 透视矩阵）。"""
    fh, fw = int(frame_shape[0]), int(frame_shape[1])
    sx1, sy1, sx2, sy2 = (int(stage_rect[0]), int(stage_rect[1]), int(stage_rect[2]), int(stage_rect[3]))
    if not (0 <= sx1 < sx2 <= fw and 0 <= sy1 < sy2 <= fh and (sx2 - sx1) >= 240 and (sy2 - sy1) >= 180):
        return None
    quad = np.asarray(compass_quad, dtype=np.float32).reshape(-1, 2)
    if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
        return None
    quad_copy = np.ascontiguousarray(quad, dtype=np.float32).copy()
    try:
        h_val = cv2.getPerspectiveTransform(quad_copy, _WATCH_VAL_96_DST)
    except cv2.error:
        return None
    if h_val is None or not np.all(np.isfinite(h_val)):
        return None
    return _WatchGeometryCache(
        frame_shape=(fh, fw),
        stage_rect=(sx1, sy1, sx2, sy2),
        compass_quad=quad_copy,
        H_val_96=h_val,
    )


def _validate_cached_stage_and_compass(
    client_bgr: np.ndarray,
    cache: _WatchGeometryCache,
) -> bool:
    """
    < 1 ms 极速校验缓存的舞台矩形与记分盘四角在当前帧中是否仍然精确对齐：
    1. 校验整帧尺寸与舞台矩形越界。
    2. 仅透视变换 96x96 记分盘检验片，检查内部深灰主体、金色文字与亮度对比度。
    3. 检查四条边框内外带对比度（灵敏捕获窗口拖拽/缩放，同时容忍立直棒与回合发光条）。
    """
    if client_bgr is None or client_bgr.ndim != 3 or client_bgr.shape[:2] != cache.frame_shape:
        return False
    fh, fw = client_bgr.shape[:2]
    sx1, sy1, sx2, sy2 = cache.stage_rect
    if not (0 <= sx1 < sx2 <= fw and 0 <= sy1 < sy2 <= fh and (sx2 - sx1) >= 240 and (sy2 - sy1) >= 180):
        return False

    stage_bgr = client_bgr[sy1:sy2, sx1:sx2]
    patch = cv2.warpPerspective(stage_bgr, cache.H_val_96, (96, 96), flags=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    body, gold = _compass_body_and_gold(hsv)

    # 1) 内部区域校验 [20:76, 20:76]
    if float(body[20:76, 20:76].mean()) < 0.55:
        return False
    if float(gold[20:76, 20:76].mean()) < 0.008:
        return False
    if float(gray[20:76, 20:76].std()) < 12.0:
        return False

    # 2) 四边对齐校验（容忍立直棒亮白条与回合金色发光条，拒绝窗口平移/缩放/换界面）
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    inside_ok = (
        body
        | ((v_ch >= 165) & (s_ch <= 55))
        | ((h_ch >= 14) & (h_ch <= 42) & (s_ch >= 45) & (v_ch >= 130))
    )

    in_ok_top = float(inside_ok[17:22, 26:70].mean())
    in_ok_bot = float(inside_ok[74:79, 26:70].mean())
    in_ok_left = float(inside_ok[26:70, 17:22].mean())
    in_ok_right = float(inside_ok[26:70, 74:79].mean())
    if in_ok_top < 0.58 or in_ok_bot < 0.58 or in_ok_left < 0.58 or in_ok_right < 0.58:
        return False

    raw_body_edges = (
        float(body[17:22, 26:70].mean()),
        float(body[74:79, 26:70].mean()),
        float(body[26:70, 17:22].mean()),
        float(body[26:70, 74:79].mean()),
    )
    if sum(1 for val in raw_body_edges if val >= 0.70) < 2:
        return False

    out_top = float(body[8:14, 26:70].mean())
    out_bot = float(body[82:88, 26:70].mean())
    out_left = float(body[26:70, 11:15].mean())
    out_right = float(body[26:70, 81:85].mean())
    if out_top > 0.42 or out_bot > 0.35 or out_left > 0.35 or out_right > 0.35:
        return False

    if (
        (in_ok_top - out_top) < 0.30
        or (in_ok_bot - out_bot) < 0.30
        or (in_ok_left - out_left) < 0.30
        or (in_ok_right - out_right) < 0.30
    ):
        return False

    # 3) 紧贴边界 1-2px 阶跃对齐校验（记分盘外框映射到 [16..80]，精准捕获小幅拖拽与缩放；顶边适度放宽以兼容对家立直棒）
    if (
        float(inside_ok[26:70, 17:19].mean()) < 0.65
        or float(inside_ok[26:70, 78:80].mean()) < 0.65
        or float(inside_ok[78:80, 26:70].mean()) < 0.65
        or float(inside_ok[18:20, 26:70].mean()) < 0.50
    ):
        return False
    if (
        float(body[26:70, 14:16].mean()) > 0.25
        or float(body[26:70, 81:83].mean()) > 0.25
        or float(body[81:82, 26:70].mean()) > 0.35
    ):
        return False

    return True


def _locate_stage_for_glare_check(
    client_bgr: np.ndarray,
    from_screen: bool,
    stage_rect_hint: Optional[Tuple[int, int, int, int]] = None,
    compass_quad_hint: Optional[np.ndarray] = None,
    geometry_cache: Optional[_WatchGeometryCache] = None,
    static_nogame_bgr: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]], Optional[np.ndarray], bool]:
    """
    为高光预检定位雀魂游戏舞台，返回 (stage_bgr, stage_rect, compass_quad, compass_checked)：
    - 若传入 --watch Tier L1 几何缓存且极速验证命中，直接复用舞台矩形与记分盘四角（同时加速 --screen 与 --window）。
    - 窗口捕获模式 (from_screen=False)：未命中缓存时仅快速裁黑边 (<0.2ms)，不执行记分盘检测。
    - 直接读屏模式 (from_screen=True)：不假设窗口全屏/最大化，通过桌央记分盘自动查找并裁出桌面中任意位置/大小的雀魂窗口；
      重截期间优先复用首帧定位到的 stage_rect_hint 与 compass_quad_hint，并透传给后续 analyze_mahjong_image 避免重复定位。
    """
    h, w = client_bgr.shape[:2]
    if stage_rect_hint is None and geometry_cache is not None:
        if _validate_cached_stage_and_compass(client_bgr, geometry_cache):
            cx1, cy1, cx2, cy2 = geometry_cache.stage_rect
            return client_bgr[cy1:cy2, cx1:cx2], geometry_cache.stage_rect, geometry_cache.compass_quad, True

    if not from_screen:
        if stage_rect_hint is not None and compass_quad_hint is not None:
            hx1, hy1, hx2, hy2 = stage_rect_hint
            if 0 <= hx1 < hx2 <= w and 0 <= hy1 < hy2 <= h and (hx2 - hx1) >= 240 and (hy2 - hy1) >= 180:
                return client_bgr[hy1:hy2, hx1:hx2], stage_rect_hint, compass_quad_hint, True
        stage, rect = _fast_strip_black_borders_with_rect(client_bgr)
        return stage, rect, None, False

    if stage_rect_hint is not None:
        hx1, hy1, hx2, hy2 = stage_rect_hint
        if 0 <= hx1 < hx2 <= w and 0 <= hy1 < hy2 <= h and (hx2 - hx1) >= 240 and (hy2 - hy1) >= 180:
            return client_bgr[hy1:hy2, hx1:hx2], stage_rect_hint, compass_quad_hint, (compass_quad_hint is not None)

    if (
        static_nogame_bgr is not None
        and client_bgr.shape == static_nogame_bgr.shape
        and np.array_equal(client_bgr, static_nogame_bgr)
    ):
        return None, None, None, True

    base_stage, (sx1, sy1, sx2, sy2) = _fast_strip_black_borders_with_rect(client_bgr)
    compass = detect_table_compass(base_stage)
    if compass is not None:
        return base_stage, (sx1, sy1, sx2, sy2), compass, True

    located = _locate_embedded_mahjong_stage_with_compass(base_stage)
    if located is not None:
        (ex1, ey1, ex2, ey2), crop, crop_compass = located
        return crop, (sx1 + ex1, sy1 + ey1, sx1 + ex2, sy1 + ey2), crop_compass, True

    return None, None, None, True


def detect_tile_face_glare(
    client_bgr: np.ndarray,
    from_screen: bool = False,
    stage_rect_hint: Optional[Tuple[int, int, int, int]] = None,
    compass_quad_hint: Optional[np.ndarray] = None,
    geometry_cache: Optional[_WatchGeometryCache] = None,
    static_nogame_bgr: Optional[np.ndarray] = None,
) -> TileGlareCheckResult:
    """
    手牌区整体极速高光遮挡检测（不做牌河检测、不做逐张手牌切分）：
    - 窗口捕获模式直接快速去黑边并检测下部手牌带（~3ms）。
    - 直接读屏模式 (--screen) 先在屏幕画面中通过记分盘自动查找雀魂游戏窗口区域（兼容非全屏/小窗悬浮），
      再对其下部手牌带做整体高光检测；定位出的 stage_rect 与 compass_quad 会一并返回供主识别直接复用。
    """
    if client_bgr is None or client_bgr.size == 0:
        return TileGlareCheckResult(has_glare=False, glare_score=0.0)

    stage, stage_rect, compass_quad, compass_checked = _locate_stage_for_glare_check(
        client_bgr,
        from_screen=from_screen,
        stage_rect_hint=stage_rect_hint,
        compass_quad_hint=compass_quad_hint,
        geometry_cache=geometry_cache,
        static_nogame_bgr=static_nogame_bgr,
    )
    if stage is None:
        return TileGlareCheckResult(
            has_glare=False,
            glare_score=0.0,
            stage_rect=None,
            compass_quad=None,
            compass_checked=compass_checked,
        )

    sh, sw = stage.shape[:2]
    if sh < 120 or sw < 160:
        return TileGlareCheckResult(
            has_glare=False,
            glare_score=0.0,
            stage_rect=stage_rect,
            compass_quad=compass_quad,
            compass_checked=compass_checked,
        )

    # 仅取下部手牌水平带并按步进降采样（保留原始峰值亮度，避免插值稀释窄高光带）
    ry1 = int(round(sh * 0.78))
    ry2 = int(round(sh * 0.985))
    rx1 = int(round(sw * 0.04))
    rx2 = int(round(sw * 0.96))
    strip = stage[ry1:ry2, rx1:rx2]
    if strip.size == 0:
        return TileGlareCheckResult(
            has_glare=False,
            glare_score=0.0,
            stage_rect=stage_rect,
            compass_quad=compass_quad,
            compass_checked=compass_checked,
        )

    stride = max(1, strip.shape[1] // 640)
    roi = strip[::stride, ::stride]
    rh, rw = roi.shape[:2]
    if rh < 12 or rw < 40:
        return TileGlareCheckResult(
            has_glare=False,
            glare_score=0.0,
            stage_rect=stage_rect,
            compass_quad=compass_quad,
            compass_checked=compass_checked,
        )

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]
    b_ch, g_ch, r_ch = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    min_rgb = np.minimum(np.minimum(b_ch, g_ch), r_ch)

    # 整体锁定手牌象牙白/高光牌面像素池；排除无手牌暗画面或整屏纯白桌面窗口
    tile_pool = (v_ch >= 150) & (s_ch <= 72) & (min_rgb >= 115)
    pool_ratio = float(tile_pool.mean())
    if pool_ratio < 0.08 or pool_ratio > 0.92:
        return TileGlareCheckResult(
            has_glare=False,
            glare_score=0.0,
            stage_rect=stage_rect,
            compass_quad=compass_quad,
            compass_checked=compass_checked,
        )

    tile_pix_count = float(int(tile_pool.sum()))
    low_s_vals = v_ch[tile_pool & (s_ch <= 40)]
    ref_v = float(np.median(low_s_vals)) if low_s_vals.size >= 32 else float(np.median(v_ch[tile_pool]))

    # 自适应高光阈值（高亮度/高 Gamma 显示器自动抬高门槛，正常白板与普通手牌不误触发）
    v_hi = max(244, min(253, int(round(ref_v + 10.0))))
    white_glare = tile_pool & (v_ch >= v_hi) & (min_rgb >= max(232, v_hi - 8)) & (s_ch <= 35)
    warm_glare = (
        tile_pool
        & (v_ch >= max(246, v_hi))
        & (r_ch >= max(244, v_hi - 2))
        & (g_ch >= 228)
        & (min_rgb >= 175)
        & (s_ch <= 95)
    )
    extreme_clip = tile_pool & (min_rgb >= 252) & (v_ch >= 253)

    raw_glare = white_glare | warm_glare | extreme_clip
    raw_ratio = float(int(raw_glare.sum())) / tile_pix_count
    clip_ratio = float(int(extreme_clip.sum())) / tile_pix_count

    # 快速通道：绝大多数无高光帧直接在此返回，不执行形态学与连通域统计
    if raw_ratio < 0.012 and clip_ratio < 0.15:
        return TileGlareCheckResult(
            has_glare=False,
            glare_score=0.0,
            glare_ratio=raw_ratio,
            stage_rect=stage_rect,
            compass_quad=compass_quad,
            compass_checked=compass_checked,
        )

    glare_u8 = cv2.morphologyEx(
        raw_glare.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        np.ones((2, 2), dtype=np.uint8),
    )
    glare_bool = (glare_u8 > 0) & tile_pool
    glare_u8 = glare_bool.astype(np.uint8) * 255
    glare_ratio = float(int(glare_bool.sum())) / tile_pix_count
    if glare_ratio < 0.012 and clip_ratio < 0.15:
        return TileGlareCheckResult(
            has_glare=False,
            glare_score=0.0,
            glare_ratio=glare_ratio,
            stage_rect=stage_rect,
            compass_quad=compass_quad,
            compass_checked=compass_checked,
        )

    glare_mean_v = float(v_ch[glare_bool].mean()) if glare_bool.any() else 0.0
    contrast_jump = glare_mean_v - ref_v

    # 校验高光是否构成连续亮斑/流光带（估算单张手牌面积约为牌面总像素的 1/13）
    est_single_tile_area = max(40.0, tile_pix_count / 13.0)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(glare_u8, connectivity=8)
    max_blob_area = 0
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area > max_blob_area:
            max_blob_area = area

    has_blob = max_blob_area >= est_single_tile_area * 0.08
    has_glare = (
        ((has_blob or glare_ratio >= 0.06) and contrast_jump >= 9.0)
        or (clip_ratio >= 0.20 and (ref_v < 246.0 or contrast_jump >= 6.0))
        or (clip_ratio >= 0.45)
    )
    score = max(glare_ratio, clip_ratio) if has_glare else 0.0
    return TileGlareCheckResult(
        has_glare=has_glare,
        glare_score=score,
        glare_ratio=glare_ratio,
        stage_rect=stage_rect,
        compass_quad=compass_quad,
        compass_checked=compass_checked,
    )


def _capture_with_glare_debounce(
    capture_fn: Callable[[], np.ndarray],
    *,
    from_screen: bool = False,
    max_retries: int = DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES,
    retry_delay_sec: float = DEFAULT_GLARE_DEBOUNCE_DELAY_SEC,
    sleep_fn: Optional[Callable[[float], None]] = None,
    prelocated_out: Optional[_PrelocatedStage] = None,
    geometry_cache: Optional[_WatchGeometryCache] = None,
    static_nogame_bgr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    通用截图高光防抖包装器：
    1. 执行 capture_fn() 获取截图并检测手牌区整体高光遮挡。
    2. 若无高光遮挡，立即返回该帧继续后续流程（零额外截屏开销）。
    3. 若存在高光遮挡，则等待 retry_delay_sec 后重新截图，最多重试 max_retries 次；
       --screen 模式下首帧定位到雀魂窗口与记分盘后，后续重试直接复用该坐标，并通过 prelocated_out
       回传给后续 analyze_mahjong_image 避免重复定位；若全部重试仍有轻微高光，则返回遮挡得分最低的一帧。
    """
    attempts = max(1, int(max_retries) + 1)
    delay = max(0.0, float(retry_delay_sec))
    sleeper = sleep_fn if sleep_fn is not None else time.sleep

    best_frame: Optional[np.ndarray] = None
    best_check: Optional[TileGlareCheckResult] = None
    best_score = float("inf")
    cached_stage_rect: Optional[Tuple[int, int, int, int]] = None
    cached_compass_quad: Optional[np.ndarray] = None

    def _fill_prelocated(chk: Optional[TileGlareCheckResult]) -> None:
        if prelocated_out is not None and chk is not None:
            if from_screen or chk.compass_checked:
                prelocated_out.stage_rect = chk.stage_rect
                prelocated_out.compass_quad = chk.compass_quad
                prelocated_out.compass_checked = chk.compass_checked
            prelocated_out.glare_detected = bool(chk.has_glare)

    for attempt in range(attempts):
        frame = capture_fn()
        glare_kwargs: Dict[str, object] = {
            "from_screen": from_screen,
            "stage_rect_hint": cached_stage_rect,
            "compass_quad_hint": cached_compass_quad,
        }
        if attempt == 0 and geometry_cache is not None:
            glare_kwargs["geometry_cache"] = geometry_cache
        if attempt == 0 and static_nogame_bgr is not None:
            glare_kwargs["static_nogame_bgr"] = static_nogame_bgr
        check = detect_tile_face_glare(frame, **glare_kwargs)  # type: ignore[arg-type]
        if check.stage_rect is not None and (from_screen or check.compass_checked):
            cached_stage_rect = check.stage_rect
        if check.compass_quad is not None:
            cached_compass_quad = check.compass_quad
        if not check.has_glare:
            _fill_prelocated(check)
            return frame
        if best_frame is None or check.glare_score < best_score:
            best_frame = frame
            best_check = check
            best_score = check.glare_score
        if attempt + 1 < attempts and delay > 0.0:
            sleeper(delay)

    _fill_prelocated(best_check)
    assert best_frame is not None
    return best_frame

def capture_window_client_bgr(
    hwnd: int,
    *,
    avoid_glare: bool = True,
    glare_max_retries: int = DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES,
    glare_retry_delay: float = DEFAULT_GLARE_DEBOUNCE_DELAY_SEC,
    _prelocated_out: Optional[_PrelocatedStage] = None,
    _geometry_cache: Optional[_WatchGeometryCache] = None,
) -> np.ndarray:
    """
    通过 Windows Graphics Capture (WGC) 零入侵捕获指定窗口的客户区 (Client Area) 画面，
    返回 OpenCV BGR 数组。

    特性：
- 仅从 DWM 合成器读取窗口帧并按客户区几何裁剪，不向目标窗口发送任何窗口消息。
- 绝不调用窗口还原或置顶操作；若目标窗口最小化或不可见，直接抛出清晰提示。
- 默认开启牌面高光防抖：若截图中检测到牌面高光遮挡，将自动短暂停顿并重截，直至无遮挡或达到重试上限。
- Windows 11 (22000+) 上自动尝试关闭 WGC 黄色捕获边框；Windows 10 上受系统 API 限制，单次抓帧期间可能短暂显示系统捕获边框。
    """
    if sys.platform != "win32":
        raise RuntimeError("窗口捕获仅支持 Windows 平台，非 Windows 环境请使用 --image 参数。")

    enable_dpi_awareness()

    def _grab_once() -> np.ndarray:
        frame_bounds, client_screen_rect = _get_window_capture_geometry(hwnd)
        frame_bgr = _capture_window_frame_wgc(hwnd)
        client_bgr = _crop_wgc_frame_to_client_area(frame_bgr, frame_bounds, client_screen_rect)
        if client_bgr.size == 0:
            raise RuntimeError(f"WGC 捕获窗口客户区为空 (HWND={hwnd})。")
        return client_bgr

    if not avoid_glare or glare_max_retries <= 0:
        return _grab_once()
    return _capture_with_glare_debounce(
        _grab_once,
        from_screen=False,
        max_retries=glare_max_retries,
        retry_delay_sec=glare_retry_delay,
        prelocated_out=_prelocated_out,
        geometry_cache=_geometry_cache,
    )


def _mss_rect_tuple(mon: Dict[str, int]) -> Tuple[int, int, int, int]:
    """将 mss 显示器字典 {left, top, width, height} 转换为 (left, top, right, bottom)。"""
    left = int(mon["left"])
    top = int(mon["top"])
    return (left, top, left + int(mon["width"]), top + int(mon["height"]))


def _sorted_physical_monitors_from_mss(sct: object) -> List[Tuple[int, int, int, int]]:
    """从已打开的 mss 实例提取物理显示器区域列表，并确保主显示器排在第一位（索引 0）。"""
    raw_monitors = list(getattr(sct, "monitors", []) or [])
    if len(raw_monitors) > 1:
        physical = [
            (bool(m.get("is_primary", False)), _mss_rect_tuple(m))
            for m in raw_monitors[1:]
            if int(m.get("width", 0)) > 0 and int(m.get("height", 0)) > 0
        ]
        if physical:
            if not any(is_prim for is_prim, _ in physical):
                physical = [((rect[0] == 0 and rect[1] == 0), rect) for _, rect in physical]
            physical.sort(key=lambda item: (0 if item[0] else 1, item[1][0], item[1][1]))
            return [rect for _, rect in physical]
    if raw_monitors:
        virt = _mss_rect_tuple(raw_monitors[0])
        if virt[2] > virt[0] and virt[3] > virt[1]:
            return [virt]
    return []


def list_display_monitors() -> List[Tuple[int, int, int, int]]:
    """
    通过 mss 枚举当前系统所有显示器的桌面坐标区域 [(left, top, right, bottom), ...]，
    并将主显示器排在第一位（索引 0）。
    """
    enable_dpi_awareness()
    try:
        mss_mod = _require_mss()
        with mss_mod.MSS() as sct:  # type: ignore[attr-defined]
            return _sorted_physical_monitors_from_mss(sct)
    except Exception:
        return []


def capture_screen_buffer_bgr(
    monitor_index: Optional[int] = None,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    *,
    avoid_glare: bool = True,
    glare_max_retries: int = DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES,
    glare_retry_delay: float = DEFAULT_GLARE_DEBOUNCE_DELAY_SEC,
    _prelocated_out: Optional[_PrelocatedStage] = None,
    _geometry_cache: Optional[_WatchGeometryCache] = None,
    _static_nogame_bgr: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    通过 mss 直接从系统屏幕显示缓冲区抓取屏幕图像，返回 (screen_bgr, (left, top, right, bottom))。
    默认开启牌面高光防抖：若截图中检测到牌面高光遮挡，将在同一 mss 会话内自动短暂停顿并重截，直至无遮挡或达到重试上限。

    参数:
        monitor_index: None 表示主显示器；0 表示跨所有显示器的完整虚拟桌面；
                       >= 1 表示第 N 块显示器（1-based，按 list_display_monitors() 顺序）。
        bbox: 可选的显式截取区域 (left, top, right, bottom)，优先级高于 monitor_index（支持负坐标副屏）。
        avoid_glare: 是否启用牌面高光防抖重截（默认 True）。
        glare_max_retries: 检测到高光遮挡时的最大重截次数。
        glare_retry_delay: 两次重截之间的等待秒数。
    """
    if bbox is not None:
        left, top, right, bottom = (int(v) for v in bbox)
        if right <= left or bottom <= top:
            raise ValueError(f"截取区域 bbox 无效: {bbox}")
    elif monitor_index is not None and monitor_index < 0:
        raise ValueError(f"显示器编号 monitor_index 不能为负数: {monitor_index}")

    enable_dpi_awareness()

    mss_mod = _require_mss()
    with mss_mod.MSS() as sct:  # type: ignore[attr-defined]
        if bbox is not None:
            left, top, right, bottom = (int(v) for v in bbox)
        elif monitor_index == 0:
            raw_monitors = list(getattr(sct, "monitors", []) or [])
            if not raw_monitors:
                raise RuntimeError("无法枚举系统虚拟桌面区域。")
            left, top, right, bottom = _mss_rect_tuple(raw_monitors[0])
        else:
            monitors = _sorted_physical_monitors_from_mss(sct)
            if monitor_index is None:
                if not monitors:
                    raise RuntimeError("未检测到可用显示器。")
                left, top, right, bottom = monitors[0]
            else:
                if monitor_index > len(monitors):
                    raise ValueError(f"显示器编号 {monitor_index} 超出范围（共检测到 {len(monitors)} 块显示器）")
                left, top, right, bottom = monitors[monitor_index - 1]

        width = right - left
        height = bottom - top
        if width <= 0 or height <= 0:
            raise RuntimeError(f"屏幕缓冲区尺寸异常: ({width}x{height})")

        region = {"left": left, "top": top, "width": width, "height": height}

        def _grab_once() -> np.ndarray:
            screen_bgr: Optional[np.ndarray] = None
            grab_exc: Optional[Exception] = None
            try:
                shot = sct.grab(region)
                raw = np.asarray(shot, dtype=np.uint8)
                if raw.ndim == 3 and raw.shape[2] >= 3 and raw.size > 0:
                    candidate = np.ascontiguousarray(raw[:, :, :3])
                    if float(candidate.std()) > 1.0 or float(candidate.mean()) > 1.0:
                        screen_bgr = candidate
            except Exception as exc:
                grab_exc = exc
                screen_bgr = None

            if screen_bgr is None:
                iso_msg = _isolated_desktop_error_message("无法跨沙箱读取用户主桌面 (Default) 的屏幕缓冲区")
                if iso_msg is not None:
                    raise RuntimeError(iso_msg) from grab_exc
                if grab_exc is not None:
                    raise RuntimeError(f"无法从屏幕缓冲区获取有效画面：{grab_exc}") from grab_exc
                raise RuntimeError("无法从屏幕缓冲区获取有效画面（截取结果为空或全黑）。")

            return screen_bgr

        if avoid_glare and glare_max_retries > 0:
            final_bgr = _capture_with_glare_debounce(
                _grab_once,
                from_screen=True,
                max_retries=glare_max_retries,
                retry_delay_sec=glare_retry_delay,
                prelocated_out=_prelocated_out,
                geometry_cache=_geometry_cache,
                static_nogame_bgr=_static_nogame_bgr,
            )
        else:
            final_bgr = _grab_once()

    return final_bgr, (left, top, right, bottom)


# ============================================================================
# 16:9 游戏舞台提取与下部手牌分割
# ============================================================================

def _compass_body_and_gold(hsv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """返回桌央记分盘候选掩码 (深灰框 | 红角标) 与金色文字掩码。"""
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    body = ((v_ch < 120) & (s_ch < 130)) | (((h_ch <= 12) | (h_ch >= 168)) & (s_ch > 110) & (v_ch < 195))
    gold = (h_ch >= 12) & (h_ch <= 38) & (s_ch >= 50) & (v_ch >= 85)
    return body, gold


def _locate_embedded_mahjong_stage_with_compass(
    full_bgr: np.ndarray,
) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray, np.ndarray]]:
    """
    当输入图像为整张桌面截图（含浏览器/任务栏等其它窗口）而非单纯游戏窗口时，
    全局搜索桌央场风/记分盘并吸附到游戏窗口四边，返回 ((x1, y1, x2, y2), crop_bgr, compass_quad)。
    """
    fh, fw = full_bgr.shape[:2]
    if fh < 240 or fw < 320:
        return None

    ref_dim = max(min(fh, fw) * (16.0 / 9.0), 1.0)
    scale = min(1.0, 960.0 / ref_dim)
    if max(fh, fw) * scale > 2400.0:
        scale = 2400.0 / float(max(fh, fw))
    sw_s = max(64, int(round(fw * scale)))
    sh_s = max(64, int(round(fh * scale)))
    small = cv2.resize(full_bgr, (sw_s, sh_s), interpolation=cv2.INTER_AREA) if scale < 1.0 else full_bgr

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    tile_bg = _build_river_tile_face_mask(small, hsv=hsv)
    tile_bar = cv2.dilate(tile_bg, np.ones((3, 3), dtype=np.uint8))

    body_mask, _ = _compass_body_and_gold(hsv)
    cmask = ((tile_bar == 0) & body_mask).astype(np.uint8) * 255
    cmask = cv2.morphologyEx(cmask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    cmask = cv2.morphologyEx(cmask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))

    nc, lbls, stats, _ = cv2.connectedComponentsWithStats(cmask, connectivity=8)
    max_c_w = min(sw_s, int(round(sh_s * 1.8))) * 0.40
    cands: List[Tuple[float, float, float, float, float]] = []
    for lbl in range(1, nc):
        bx, by, bw, bh, area = stats[lbl]
        if bw < 35 or bh < 28 or bw > max_c_w or bh > sh_s * 0.40:
            continue
        asp = float(bw) / float(bh)
        if not (1.05 <= asp <= 1.75):
            continue
        comp_sub = ((lbls[by:by + bh, bx:bx + bw] == lbl).astype(np.uint8)) * 255
        comp_filled = _fill_interior_holes(comp_sub)
        fill = float((comp_filled > 0).mean())
        if fill < 0.65:
            continue
        if float(gray[by:by + bh, bx:bx + bw].std()) < 15.0:
            continue
        sub_h = hsv[by:by + bh, bx:bx + bw]
        gold_frac = float(
            ((sub_h[:, :, 0] >= 12) & (sub_h[:, :, 0] <= 38) & (sub_h[:, :, 1] >= 60) & (sub_h[:, :, 2] >= 100)).mean()
        )
        if gold_frac <= 0.015:
            continue
        rx1 = max(0, bx - int(bw * 0.55))
        rx2 = min(sw_s, bx + bw + int(bw * 0.55))
        ry1 = max(0, by - int(bh * 0.65))
        ry2 = min(sh_s, by + bh + int(bh * 0.65))
        ring_frac = float((tile_bg[ry1:ry2, rx1:rx2] > 0).mean())
        score = gold_frac * 5.0 + ring_frac * 3.0 + fill
        cands.append((
            score,
            (bx + bw * 0.5) / scale,
            (by + bh * 0.5) / scale,
            bw / scale,
            bh / scale,
        ))

    if not cands:
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    _, fcx, fcy, fcw, fch = cands[0]

    h_est = fch * 6.03
    # 先用粗略 4:3 画幅裁剪调用 detect_table_compass 精修记分盘四角，避免内层 UI 强边缘拉偏外框
    wy1_r = max(0, int(round(fcy - 0.418 * h_est)))
    wy2_r = min(fh, int(round(fcy + 0.582 * h_est)))
    h_r = max(1, wy2_r - wy1_r)
    wx1_r = max(0, int(round(fcx - 0.5 * h_r * (4.0 / 3.0))))
    wx2_r = min(fw, int(round(fcx + 0.5 * h_r * (4.0 / 3.0))))
    q_rough: Optional[np.ndarray] = None
    if (wx2_r - wx1_r) >= 240 and (wy2_r - wy1_r) >= 180:
        q_rough = detect_table_compass(full_bgr[wy1_r:wy2_r, wx1_r:wx2_r])
        if q_rough is not None:
            q_abs = q_rough.astype(np.float64) + np.array([wx1_r, wy1_r], dtype=np.float64)
            q_top = 0.5 * float(q_abs[0, 1] + q_abs[1, 1])
            q_bot = 0.5 * float(q_abs[2, 1] + q_abs[3, 1])
            q_h = q_bot - q_top
            if q_h >= 24.0:
                h_est = q_h / 0.1658
                fcx = float(q_abs[:, 0].mean())
                wy1_est = int(round(q_top - 0.335 * h_est))
                wy2_est = int(round(wy1_est + h_est))
            else:
                wy1_est = wy1_r
                wy2_est = wy2_r
        else:
            wy1_est = wy1_r
            wy2_est = wy2_r
    else:
        wy1_est = wy1_r
        wy2_est = wy2_r

    xa_h = max(0, int(round(fcx - 1.5 * fcw)))
    xb_h = min(fw, int(round(fcx + 1.5 * fcw)))
    if xb_h - xa_h < 20:
        return None
    h_strip_gray = cv2.cvtColor(full_bgr[:, xa_h:xb_h], cv2.COLOR_BGR2GRAY)
    dy = cv2.absdiff(h_strip_gray[1:, :], h_strip_gray[:-1, :]).mean(axis=1)
    snap_y = max(3, int(round(0.025 * h_est)))
    ty_a = max(0, wy1_est - snap_y)
    ty_b = min(fh - 2, wy1_est + snap_y)
    if ty_b > ty_a and float(dy[ty_a:ty_b].max()) >= 5.0:
        wy1 = ty_a + int(np.argmax(dy[ty_a:ty_b])) + 1
    else:
        wy1 = max(0, min(fh - 2, wy1_est))

    by_a = max(0, wy2_est - snap_y)
    by_b = min(fh - 2, wy2_est + snap_y)
    if by_b > by_a and float(dy[by_a:by_b].max()) >= 5.0:
        wy2 = by_a + int(np.argmax(dy[by_a:by_b])) + 1
    else:
        wy2 = max(wy1 + 1, min(fh, wy2_est))

    h_snap = wy2 - wy1
    if h_snap < 240:
        return None

    ya_v = max(wy1 + 10, int(round(fcy - 1.2 * fch)))
    yb_v = min(wy2 - 10, int(round(fcy + 1.5 * fch)))
    if yb_v - ya_v < 20:
        return None
    v_strip_gray = cv2.cvtColor(full_bgr[ya_v:yb_v, :], cv2.COLOR_BGR2GRAY)
    dx = cv2.absdiff(v_strip_gray[:, 1:], v_strip_gray[:, :-1]).mean(axis=0)

    best_pair: Optional[Tuple[int, int]] = None
    best_edge = 5.0
    snap_x = max(3, int(round(0.025 * h_snap)))
    for aspect in (4.0 / 3.0, 16.0 / 9.0):
        hw = 0.5 * h_snap * aspect
        la = int(round(fcx - hw - snap_x))
        lb = int(round(fcx - hw + snap_x))
        ra = int(round(fcx + hw - snap_x))
        rb = int(round(fcx + hw + snap_x))
        la_c, lb_c = max(0, la), min(fw - 2, lb)
        ra_c, rb_c = max(0, ra), min(fw - 2, rb)
        if lb_c > la_c and rb_c > ra_c and la >= -int(0.04 * h_snap) and rb <= fw + int(0.04 * h_snap):
            lx = la_c + int(np.argmax(dx[la_c:lb_c])) + 1
            rx = ra_c + int(np.argmax(dx[ra_c:rb_c])) + 1
            edge_s = float(dx[lx - 1]) + float(dx[rx - 1])
            if edge_s > best_edge * 1.10:
                best_edge = edge_s
                best_pair = (lx, rx)

    if best_pair is not None:
        wx1, wx2 = best_pair
    else:
        w43 = h_snap * (4.0 / 3.0)
        wx1 = max(0, int(round(fcx - 0.5 * w43)))
        wx2 = min(fw, int(round(fcx + 0.5 * w43)))

    if (wx2 - wx1) < 320 or (wy2 - wy1) < 240:
        return None
    crop = full_bgr[wy1:wy2, wx1:wx2]
    crop_compass: Optional[np.ndarray] = None
    if q_rough is not None:
        cw_crop = float(wx2 - wx1)
        ch_crop = float(wy2 - wy1)
        h_diff_ratio = abs(float(wy2_r - wy1_r) - ch_crop) / max(ch_crop, 1.0)
        q_shifted = (
            q_rough.astype(np.float64) + np.array([wx1_r - wx1, wy1_r - wy1], dtype=np.float64)
        ).astype(np.float32)
        if (
            h_diff_ratio <= 0.15
            and float(q_shifted[:, 0].min()) >= 0.33 * cw_crop
            and float(q_shifted[:, 0].max()) <= 0.67 * cw_crop
            and float(q_shifted[:, 1].min()) >= 0.24 * ch_crop
            and float(q_shifted[:, 1].max()) <= 0.60 * ch_crop
        ):
            crop_compass = q_shifted
    if crop_compass is None:
        crop_compass = detect_table_compass(crop)
    if crop_compass is None:
        return None
    return (wx1, wy1, wx2, wy2), crop, crop_compass


def _row_or_col_p95_gt_16(vec_u8: np.ndarray) -> bool:
    """精确判定 uint8 一维向量的 95 分位数是否严格大于 16（与 np.percentile(..., 95) > 16 位精确等价）。"""
    n = vec_u8.size
    if n == 0:
        return False
    pos = 0.95 * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    cnt = int(np.count_nonzero(vec_u8 > 16))
    if cnt >= n - lo:
        return True
    if lo == hi or cnt < n - hi:
        return False
    return float(np.percentile(vec_u8, 95)) > 16.0


def _detect_nonblack_stage_rect(client_bgr: np.ndarray) -> Tuple[int, int, int, int]:
    """
    精确检测上下左右纯黑边 (95 分位 <= 16) 并返回有效画布矩形 (sx1, sy1, sx2, sy2)。
    与全帧 np.percentile(gray, 95, axis=1/0) 数学上 100% 等价：无黑边帧仅需检测四条最外边缘 (<0.05ms)。
    """
    h, w = client_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return (0, 0, w, h)

    # 若四条最外边界的 p95 均 > 16，无论内部如何，有效行/列首尾必覆盖全画幅 (0, 0, w, h)
    top_gray = cv2.cvtColor(client_bgr[0:1, :], cv2.COLOR_BGR2GRAY)[0]
    bot_gray = cv2.cvtColor(client_bgr[h - 1:h, :], cv2.COLOR_BGR2GRAY)[0]
    left_gray = cv2.cvtColor(client_bgr[:, 0:1], cv2.COLOR_BGR2GRAY)[:, 0]
    right_gray = cv2.cvtColor(client_bgr[:, w - 1:w], cv2.COLOR_BGR2GRAY)[:, 0]
    if (
        _row_or_col_p95_gt_16(top_gray)
        and _row_or_col_p95_gt_16(bot_gray)
        and _row_or_col_p95_gt_16(left_gray)
        and _row_or_col_p95_gt_16(right_gray)
    ):
        return (0, 0, w, h)

    gray = cv2.cvtColor(client_bgr, cv2.COLOR_BGR2GRAY)
    gt16 = gray > 16

    def _valid_indices(cnts: np.ndarray, axis_len: int, is_row: bool) -> np.ndarray:
        pos = 0.95 * float(axis_len - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        valid = cnts >= (axis_len - lo)
        if lo < hi:
            borderline = np.where(cnts == (axis_len - hi))[0]
            for idx in borderline:
                line = gray[idx, :] if is_row else gray[:, idx]
                if float(np.percentile(line, 95)) > 16.0:
                    valid[idx] = True
        return np.where(valid)[0]

    valid_rows = _valid_indices(np.count_nonzero(gt16, axis=1), w, is_row=True)
    valid_cols = _valid_indices(np.count_nonzero(gt16, axis=0), h, is_row=False)

    if len(valid_rows) < h * 0.4 or len(valid_cols) < w * 0.4:
        return (0, 0, w, h)
    return (
        int(valid_cols[0]),
        int(valid_rows[0]),
        int(valid_cols[-1]) + 1,
        int(valid_rows[-1]) + 1,
    )


def _extract_active_stage_with_compass(
    client_bgr: np.ndarray,
) -> Tuple[np.ndarray, Tuple[int, int, int, int], Optional[np.ndarray]]:
    """
    去除窗口黑边并定位雀魂画布，同时返回已检测到的桌央记分盘四角坐标以避免重复检测。
    """
    h, w = client_bgr.shape[:2]
    sx1, sy1, sx2, sy2 = _detect_nonblack_stage_rect(client_bgr)
    if (sx1, sy1, sx2, sy2) == (0, 0, w, h):
        stage_bgr = client_bgr
    else:
        stage_bgr = client_bgr[sy1:sy2, sx1:sx2]

    compass_quad = detect_table_compass(stage_bgr)
    if compass_quad is None:
        located = _locate_embedded_mahjong_stage_with_compass(stage_bgr)
        if located is not None:
            (ex1, ey1, ex2, ey2), crop, crop_compass = located
            return crop, (sx1 + ex1, sy1 + ey1, sx1 + ex2, sy1 + ey2), crop_compass

    return stage_bgr, (sx1, sy1, sx2, sy2), compass_quad


_STAGE_COMPASS_TLS = threading.local()


def extract_active_stage(client_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    去除窗口非 16:9 比例产生的上下/左右黑边，并支持从整张桌面截图中自动裁剪出雀魂游戏画布。
    返回 (stage_bgr, (sx1, sy1, sx2, sy2))。
    """
    stage_bgr, stage_rect, compass_quad = _extract_active_stage_with_compass(client_bgr)
    capture = getattr(_STAGE_COMPASS_TLS, "capture", None)
    if capture is not None:
        capture["stage"] = stage_bgr
        capture["compass"] = compass_quad
    return stage_bgr, stage_rect


def _percentile_u8_bincount(arr: np.ndarray, q: float) -> float:
    """利用 256-bin 直方图精确计算 uint8 数组的线性插值分位数（与 np.percentile 位精确等价）。"""
    flat = arr.ravel()
    n = flat.size
    if n == 0:
        return 0.0
    if n == 1:
        return float(flat[0])
    pos = (q / 100.0) * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    hist = np.bincount(flat, minlength=256)
    cdf = np.cumsum(hist)
    v_lo = int(np.searchsorted(cdf, lo + 1, side="left"))
    if lo == hi:
        return float(v_lo)
    v_hi = int(np.searchsorted(cdf, hi + 1, side="left"))
    return float(v_lo) + float(v_hi - v_lo) * (pos - float(lo))


def _percentile_1d_fast(arr: np.ndarray, q: float) -> float:
    """基于 np.partition 的一维精确线性插值分位数（等价于 np.percentile(arr, q)）。"""
    flat = arr.ravel()
    n = flat.size
    if n == 0:
        return 0.0
    if n == 1:
        return float(flat[0])
    pos = (q / 100.0) * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(np.partition(flat, lo)[lo])
    part = np.partition(flat, (lo, hi))
    v_lo = float(part[lo])
    v_hi = float(part[hi])
    return v_lo + (v_hi - v_lo) * (pos - float(lo))


def _percentile_rows_fast(mat: np.ndarray, q: float) -> np.ndarray:
    """基于 np.partition 的按行批量线性插值分位数（等价于 np.percentile(mat, q, axis=1)）。"""
    m = mat.shape[1]
    if m == 0:
        return np.zeros(mat.shape[0], dtype=np.float64)
    if m == 1:
        return mat[:, 0].astype(np.float64)
    pos = (q / 100.0) * float(m - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return np.partition(mat, lo, axis=1)[:, lo].astype(np.float64)
    part = np.partition(mat, (lo, hi), axis=1)
    v_lo = part[:, lo].astype(np.float64)
    v_hi = part[:, hi].astype(np.float64)
    return v_lo + (v_hi - v_lo) * (pos - float(lo))


def _compute_vertical_seam_signal(
    gray_band: np.ndarray, col_top: np.ndarray, col_bot: np.ndarray, min_col_h: float,
    margin_end_frac: float = 0.13, default_margin: float = 235.0,
    col_valid: Optional[np.ndarray] = None, grad_x: Optional[np.ndarray] = None,
    step_weight: float = 0.0, clamp_nonneg: bool = False,
) -> np.ndarray:
    """计算相邻麻将牌垂直拼缝响应信号（复用手牌、牌河与副露三处共用的上下留白暗度 + 可选梯度/高度阶跃逻辑）。"""
    h, w = gray_band.shape[:2]
    seam_sig = np.zeros(w, dtype=np.float32)
    if w <= 4 or h <= 0:
        return seam_sig

    rx_all = np.arange(2, w - 2, dtype=np.intp)
    yt_all = np.maximum(0, col_top[rx_all].astype(np.intp))
    yb_all = np.minimum(h, col_bot[rx_all].astype(np.intp))
    ch_all = yb_all - yt_all
    active = ch_all >= min_col_h
    if col_valid is not None:
        active &= np.asarray(col_valid[rx_all], dtype=bool)
    if not np.any(active):
        return seam_sig

    rx = rx_all[active]
    yt = yt_all[active]
    yb = yb_all[active]
    ch_f = (yb - yt).astype(np.float64)
    k = np.arange(rx.size, dtype=np.intp)

    cs_gray = np.empty((h + 1, rx.size), dtype=np.float64)
    cs_gray[0, :] = 0.0
    np.cumsum(gray_band[:, rx], axis=0, dtype=np.float64, out=cs_gray[1:, :])

    t1 = np.clip(yt + (0.03 * ch_f).astype(np.intp), 0, h)
    t2 = np.clip(yt + (float(margin_end_frac) * ch_f).astype(np.intp), 0, h)
    b1 = np.clip(yb - (float(margin_end_frac) * ch_f).astype(np.intp), 0, h)
    b2 = np.clip(yb - (0.03 * ch_f).astype(np.intp), 0, h)

    t_cnt = t2 - t1
    b_cnt = b2 - b1
    t_mean = np.where(
        t_cnt > 0,
        (cs_gray[t2, k] - cs_gray[t1, k]) / np.maximum(t_cnt, 1),
        float(default_margin),
    )
    b_mean = np.where(
        b_cnt > 0,
        (cs_gray[b2, k] - cs_gray[b1, k]) / np.maximum(b_cnt, 1),
        float(default_margin),
    )
    val = (255.0 - 0.5 * (t_mean + b_mean)) * 1.4

    if grad_x is not None:
        cs_gx = np.empty((h + 1, rx.size), dtype=np.float64)
        cs_gx[0, :] = 0.0
        np.cumsum(grad_x[:, rx], axis=0, dtype=np.float64, out=cs_gx[1:, :])
        g1 = np.clip(yt + (0.05 * ch_f).astype(np.intp), 0, h)
        g2 = np.clip(yb - (0.05 * ch_f).astype(np.intp), 0, h)
        g_cnt = g2 - g1
        g_mean = np.where(
            g_cnt > 0,
            (cs_gx[g2, k] - cs_gx[g1, k]) / np.maximum(g_cnt, 1),
            np.nan,
        )
        val = val + g_mean * 0.5

    if step_weight > 0.0:
        val = val + np.abs(
            col_top[rx + 2].astype(np.float64) - col_top[rx - 2].astype(np.float64)
        ) * float(step_weight)

    if clamp_nonneg:
        val = np.maximum(0.0, val)
    seam_sig[rx] = val.astype(np.float32)
    return seam_sig


def _fill_interior_holes(mask_u8: np.ndarray, max_hole_area: Optional[int] = None) -> np.ndarray:
    """填充二值掩码内部封闭孔洞（使麻将牌白底内部的彩色图案变成实心白色矩形）；可选限制最大孔洞面积以防误填大块背景"""
    h, w = mask_u8.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask_u8
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(padded[1:-1, 1:-1])
    if max_hole_area is not None:
        total_holes = cv2.countNonZero(holes)
        if total_holes == 0:
            return mask_u8.copy()
        if total_holes > max_hole_area:
            n_hl, lbl_hl, st_hl, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
            if n_hl > 1:
                keep_lut = np.zeros(n_hl, dtype=np.uint8)
                keep_lut[1:] = (st_hl[1:, cv2.CC_STAT_AREA] <= max_hole_area).astype(np.uint8) * 255
                holes = keep_lut[lbl_hl]
            else:
                holes = np.zeros_like(holes)
    return cv2.bitwise_or(mask_u8, holes)


def segment_bottom_hand_tiles(
    stage_bgr: np.ndarray,
    stage_hsv: Optional[np.ndarray] = None,
) -> List[Tuple[Tuple[int, int, int, int], bool]]:
    """
    在 16:9 游戏画面下部定位并分割玩家立牌手牌。
    返回列表: [((x1, y1, x2, y2), is_drawn_tile), ...]，坐标相对于 stage_bgr。
    """
    sh, sw = stage_bgr.shape[:2]
    # 雀魂下部手牌区域（兼容悬停弹起牌，纵向取 76% ~ 99.2%，横向取 2.5% ~ 96.5%）
    ry1 = int(round(sh * 0.760))
    ry2 = int(round(sh * 0.992))
    rx1 = int(round(sw * 0.025))
    rx2 = int(round(sw * 0.965))
    roi = stage_bgr[ry1:ry2, rx1:rx2]
    rh, rw = roi.shape[:2]

    hsv = (
        stage_hsv[ry1:ry2, rx1:rx2]
        if (stage_hsv is not None and stage_hsv.shape[:2] == (sh, sw))
        else cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    )
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    H_ch, S_ch, V_ch = cv2.split(hsv)
    L_ch = lab[:, :, 0]

    # 自适应象牙白牌底阈值（兼顾正常亮牌与立直/食替变暗状态）
    p92_v = _percentile_u8_bincount(V_ch, 92.0)
    v_thresh = max(130, min(172, int(round(p92_v * 0.68))))
    ivory = ((V_ch >= v_thresh) & (S_ch <= 68) & (L_ch >= max(125, v_thresh - 10))).astype(np.uint8) * 255

    # 轻微闭运算弥合抗锯齿边缘（水平核保持为1，避免把两张略微分离的牌连在一起）
    ivory = cv2.morphologyEx(ivory, cv2.MORPH_CLOSE, np.ones((5, 3), dtype=np.uint8))
    solid = _fill_interior_holes(ivory)
    # 去除细小噪点毛刺
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((5, 3), dtype=np.uint8))

    # 在立牌期望高度范围内寻找连通块
    expected_face_h_min = sh * 0.088
    expected_face_h_max = sh * 0.155
    expected_single_w = sw * 0.0455  # 1920宽下约 87px

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    blocks: List[Tuple[int, int, int, int, float]] = []  # (bx1, by1, bx2, by2, median_col_h)

    for lbl in range(1, num_labels):
        bx, by, bw, bh, area = stats[lbl]
        if bw < expected_single_w * 0.55 or bh < expected_face_h_min * 0.80:
            continue
        comp_mask = (labels[by:by + bh, bx:bx + bw] == lbl)
        col_heights = comp_mask.sum(axis=0)
        valid_cols = col_heights[col_heights >= expected_face_h_min * 0.70]
        if len(valid_cols) < expected_single_w * 0.50:
            continue
        med_h = float(np.median(valid_cols))
        fill_ratio = float(area) / float(max(bw * med_h, 1.0))
        # 立牌正面块高度在合理区间内，排除副露横置牌或上方扁平按钮
        if expected_face_h_min <= med_h <= expected_face_h_max and fill_ratio >= 0.55:
            blocks.append((bx, by, bx + bw, by + bh, med_h))

    if not blocks:
        return []

    blocks.sort(key=lambda b: b[0])

    # 主手牌立牌的高度基准（过滤右侧尺寸明显偏小的副露明牌块，雀魂副露牌高度约为立牌的 75%~82%）
    widest_block = max(blocks, key=lambda b: b[2] - b[0])
    ref_face_h = widest_block[4]
    standing_blocks = [
        b for b in blocks
        if 0.86 * ref_face_h <= b[4] <= 1.16 * ref_face_h
    ]
    standing_blocks.sort(key=lambda b: b[0])

    # 若存在宽度接近单张牌的独立块（如右侧自摸牌），优先用其宽度校准单牌节距；
    # 同时以先验节距护栏防止悬停光晕/3D缩放偏宽的独立块污染主手牌节距估算
    prior_pitch = 0.5 * (0.722 * ref_face_h) + 0.5 * (0.0458 * sw)
    single_widths = [
        (b[2] - b[0]) for b in standing_blocks
        if 0.60 * ref_face_h <= (b[2] - b[0]) <= 0.86 * ref_face_h
        and 0.82 * prior_pitch <= (b[2] - b[0]) <= 1.12 * prior_pitch
    ]
    est_pitch = float(np.median(single_widths)) if single_widths else prior_pitch

    # 以最宽主手牌块为锚点，过滤左侧离散杂块及右侧过远/非单张摸牌的副露或UI块
    main_idx = max(range(len(standing_blocks)), key=lambda idx: standing_blocks[idx][2] - standing_blocks[idx][0])
    filtered_blocks: List[Tuple[int, int, int, int, float]] = [standing_blocks[main_idx]]

    cur_left_x1 = standing_blocks[main_idx][0]
    for idx in range(main_idx - 1, -1, -1):
        blk = standing_blocks[idx]
        if cur_left_x1 - blk[2] <= 0.25 * est_pitch:
            filtered_blocks.insert(0, blk)
            cur_left_x1 = blk[0]
        else:
            break

    cur_right_x2 = standing_blocks[main_idx][2]
    for idx in range(main_idx + 1, len(standing_blocks)):
        blk = standing_blocks[idx]
        gap_b = blk[0] - cur_right_x2
        bw_b = blk[2] - blk[0]
        if gap_b < 0.14 * est_pitch:
            filtered_blocks.append(blk)
            cur_right_x2 = blk[2]
        elif (0.14 * est_pitch <= gap_b <= 0.85 * est_pitch) and (0.68 * est_pitch <= bw_b <= 1.28 * est_pitch):
            filtered_blocks.append(blk)
            break
        else:
            break

    filtered_blocks.sort(key=lambda b: b[0])
    merged_blocks: List[Tuple[int, int, int, int, float]] = []
    for blk in filtered_blocks:
        if not merged_blocks:
            merged_blocks.append(blk)
            continue
        bx1, by1, bx2, by2, mh1 = merged_blocks[-1]
        nx1, ny1, nx2, ny2, mh2 = blk
        if nx1 < bx2 - 0.10 * est_pitch:
            w1 = max(1, bx2 - bx1)
            w2 = max(1, nx2 - nx1)
            weighted_mh = (mh1 * w1 + mh2 * w2) / float(w1 + w2)
            merged_blocks[-1] = (min(bx1, nx1), min(by1, ny1), max(bx2, nx2), max(by2, ny2), weighted_mh)
        else:
            merged_blocks.append(blk)

    standing_blocks = merged_blocks

    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    raw_tiles: List[Tuple[int, int, int, int, int]] = []  # (x1, y1, x2, y2, block_idx)

    for b_idx, (bx1, by1, bx2, by2, med_h) in enumerate(standing_blocks):
        bw = bx2 - bx1
        block_solid = solid[by1:by2, bx1:bx2] > 0

        # 确定该连续块包含几张紧挨着的牌
        approx_n = max(1, int(round(bw / est_pitch)))
        cand_ns = [
            n for n in range(max(1, approx_n - 2), approx_n + 3)
            if 0.63 * med_h <= (bw / n) <= 0.86 * med_h
        ]
        if not cand_ns:
            cand_ns = [approx_n]

        if len(cand_ns) == 1 and cand_ns[0] == 1:
            n_tiles = 1
        else:
            # 计算垂直拼缝特征信号：利用牌面上下纯白留白边缘 + 水平梯度寻找相邻牌交界暗缝
            col_top = np.argmax(block_solid, axis=0)
            col_bot = (by2 - by1) - np.argmax(block_solid[::-1, :], axis=0)
            block_gray = gray_roi[by1:by2, bx1:bx2]
            grad_x = np.abs(cv2.Sobel(block_gray, cv2.CV_32F, 1, 0, ksize=3))
            seam_sig = _compute_vertical_seam_signal(
                block_gray,
                col_top,
                col_bot,
                min_col_h=med_h * 0.6,
                margin_end_frac=0.13,
                default_margin=240.0,
                grad_x=grad_x,
                step_weight=4.0,
            )

            # 对候选张数做梳状滤波评分，选出拼缝响应最强且节距最合理的 N
            best_n = approx_n
            best_score = -1e9
            for n in cand_ns:
                pitch_n = bw / float(n)
                pitch_prior = -abs(pitch_n - est_pitch) * 1.8
                if n == 1:
                    score = pitch_prior + 18.0
                else:
                    vals = []
                    for k in range(1, n):
                        cx = int(round(k * pitch_n))
                        w1 = max(2, cx - 4)
                        w2 = min(bw - 2, cx + 5)
                        vals.append(float(seam_sig[w1:w2].max()) if w2 > w1 else 0.0)
                    score = float(np.mean(vals)) + pitch_prior
                if score > best_score:
                    best_score = score
                    best_n = n
            n_tiles = best_n
            if n_tiles >= 3 and (float(block_gray.std()) < 10.0 or float(np.percentile(grad_x, 90)) < 35.0):
                continue

        # 切分该连续块中的每一张单牌，利用拼缝信号峰值在局部 ±4px 精确对齐边界（不受牌面内部深色花纹牵引）
        pitch = bw / float(n_tiles)
        cuts = [0]
        if n_tiles > 1:
            for k in range(1, n_tiles):
                cx = int(round(k * pitch))
                w1 = max(3, cx - 4)
                w2 = min(bw - 3, cx + 5)
                if w2 > w1 and float(seam_sig[w1:w2].max()) > 0.0:
                    snap_x = w1 + int(np.argmax(seam_sig[w1:w2]))
                else:
                    snap_x = cx
                cuts.append(snap_x)
        cuts.append(bw)

        block_ys_rel: List[Tuple[int, int, int, int]] = []
        for k in range(n_tiles):
            tx1_rel, tx2_rel = cuts[k], cuts[k + 1]
            slice_mask = block_solid[:, tx1_rel:tx2_rel]
            if n_tiles == 1:
                col_h_slice = slice_mask.sum(axis=0)
                full_cols = np.where(col_h_slice >= med_h * 0.65)[0]
                if len(full_cols) >= est_pitch * 0.60:
                    tx2_rel = tx1_rel + int(full_cols[-1]) + 1
                    tx1_rel = tx1_rel + int(full_cols[0])
                    slice_mask = block_solid[:, tx1_rel:tx2_rel]
            # 取中间 60% 列的上下边界中位数，避免圆角或斜角影响
            sw_slice = max(1, tx2_rel - tx1_rel)
            c1 = int(sw_slice * 0.2)
            c2 = max(c1 + 1, int(sw_slice * 0.8))
            inner_cols = slice_mask[:, c1:c2]
            valid_x = np.where(inner_cols.sum(axis=0) >= med_h * 0.55)[0]
            if len(valid_x) > 0:
                tops = np.argmax(inner_cols[:, valid_x], axis=0)
                bots = (by2 - by1) - np.argmax(inner_cols[::-1, valid_x], axis=0)
                ty1_rel = int(np.median(tops))
                ty2_rel = int(np.median(bots))
            else:
                ty1_rel, ty2_rel = 0, by2 - by1

            if n_tiles == 1 and (ty2_rel - ty1_rel) > ref_face_h * 1.06:
                ty1_rel = max(0, ty2_rel - int(round(ref_face_h)))
            elif (ty2_rel - ty1_rel) > med_h * 1.12:
                ty1_rel = max(0, ty2_rel - int(round(med_h)))
            block_ys_rel.append((tx1_rel, ty1_rel, tx2_rel, ty2_rel))

        # 恢复被宝牌斜向暗影截断底边或顶边的单牌高度（不影响正常高度的悬停弹起牌）
        if n_tiles >= 2:
            full_h_tiles = [(y1r, y2r) for _, y1r, _, y2r in block_ys_rel if (y2r - y1r) >= med_h * 0.90]
            if full_h_tiles:
                blk_y1_med = float(np.median([p[0] for p in full_h_tiles]))
                blk_y2_med = float(np.median([p[1] for p in full_h_tiles]))
                restored_ys: List[Tuple[int, int, int, int]] = []
                for tx1_rel, ty1_rel, tx2_rel, ty2_rel in block_ys_rel:
                    if (ty2_rel - ty1_rel) < med_h * 0.92:
                        if abs(ty1_rel - blk_y1_med) <= med_h * 0.08:
                            ty2_rel = min(by2 - by1, ty1_rel + int(round(med_h)))
                        elif abs(ty2_rel - blk_y2_med) <= med_h * 0.08:
                            ty1_rel = max(0, ty2_rel - int(round(med_h)))
                    restored_ys.append((tx1_rel, ty1_rel, tx2_rel, ty2_rel))
                block_ys_rel = restored_ys

        for tx1_rel, ty1_rel, tx2_rel, ty2_rel in block_ys_rel:
            gx1 = rx1 + bx1 + tx1_rel
            gx2 = rx1 + bx1 + tx2_rel
            gy1 = ry1 + by1 + ty1_rel
            gy2 = ry1 + by1 + ty2_rel
            raw_tiles.append((gx1, gy1, gx2, gy2, b_idx))

    if not raw_tiles:
        return []

    # 判断最后一张牌是否为存在明显间距的自摸牌（与前一张间距在 [0.14, 0.85] * 单牌宽度 且右侧仅1张）
    results: List[Tuple[Tuple[int, int, int, int], bool]] = []
    for i, (x1, y1, x2, y2, _) in enumerate(raw_tiles):
        is_drawn = False
        if i == len(raw_tiles) - 1 and len(raw_tiles) >= 2:
            prev_x2 = raw_tiles[i - 1][2]
            gap = x1 - prev_x2
            avg_w = float(np.median([t[2] - t[0] for t in raw_tiles]))
            if avg_w * 0.14 <= gap <= avg_w * 0.85:
                is_drawn = True
        results.append(((x1, y1, x2, y2), is_drawn))

    if len(results) >= 2 and results[-1][1]:
        # 若悬停/选中抬起的摸牌顶部触及主 ROI 上沿 ry1 或高度因截断/顶棱并入发生畸变，改用无上沿截断的探测框精确还原
        _, dy1, _, dy2 = results[-1][0]
        dh = dy2 - dy1
        top_clipped = dy1 <= ry1 + 2
        if top_clipped or dh < ref_face_h * 0.94 or dh > ref_face_h * 1.06:
            probed_drawn = _probe_drawn_tile_right_of_hand(stage_bgr, results[:-1])
            if probed_drawn is not None:
                _, py1_d, _, py2_d = probed_drawn[0]
                ph_d = py2_d - py1_d
                if (ref_face_h * 0.88 <= ph_d <= ref_face_h * 1.14) and (
                    top_clipped or abs(ph_d - ref_face_h) < abs(dh - ref_face_h)
                ):
                    results[-1] = probed_drawn
    elif 1 <= len(results) <= 13 and not results[-1][1]:
        probed_drawn = _probe_drawn_tile_right_of_hand(stage_bgr, results)
        if probed_drawn is not None:
            results.append(probed_drawn)

    return results


def _probe_drawn_tile_right_of_hand(
    stage_bgr: np.ndarray,
    hand_results: Sequence[Tuple[Tuple[int, int, int, int], bool]],
) -> Optional[Tuple[Tuple[int, int, int, int], bool]]:
    """
    当主连通域流程未检出右侧独立摸牌或悬停抬起摸牌触及主 ROI 上沿被截断时（含深色图案贴边、选中抬高、粉色宝牌），
    基于已有手牌几何尺度和白底亮度，在最后一手牌右侧窄带内精确探测第 14 张（或副露后第 11/8/5/2 张）摸牌。
    若右侧为空白桌面、远端副露或高度不符的 UI 元素，严格返回 None。
    """
    sh, sw = stage_bgr.shape[:2]
    if not hand_results:
        return None

    tile_w = float(np.median([b[2] - b[0] for b, _ in hand_results]))
    tile_h = float(np.median([b[3] - b[1] for b, _ in hand_results]))
    y_top_med = int(round(np.median([b[1] for b, _ in hand_results])))
    y_bot_med = int(round(np.median([b[3] for b, _ in hand_results])))
    first_x1 = hand_results[0][0][0]
    last_x2 = hand_results[-1][0][2]

    hand_crop = stage_bgr[max(0, y_top_med):min(sh, y_bot_med), max(0, first_x1):min(sw, last_x2)]
    hand_face_v = 215.0
    if hand_crop.size > 0:
        h_hsv = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2HSV)
        low_s_v = h_hsv[:, :, 2][h_hsv[:, :, 1] < 35]
        if low_s_v.size >= 24:
            hand_face_v = float(np.percentile(low_s_v, 85))

    px1 = last_x2 + max(2, int(round(0.10 * tile_w)))
    px2 = min(sw - 1, last_x2 + int(round(1.90 * tile_w)))
    # 向上预留至多 0.85 * tile_h 的空间，完整覆盖选中/悬停/摸牌下落动画中的抬高摸牌
    py1 = max(0, y_top_med - int(round(0.85 * tile_h)))
    py2 = min(sh, y_bot_med + int(round(0.15 * tile_h)))
    if (px2 - px1) < 0.85 * tile_w or (py2 - py1) < 0.85 * tile_h:
        return None

    probe_bgr = stage_bgr[py1:py2, px1:px2]
    p_hsv = cv2.cvtColor(probe_bgr, cv2.COLOR_BGR2HSV)
    p_bgr_i16 = probe_bgr.astype(np.int16)
    p_b = p_bgr_i16[:, :, 0]
    p_g = p_bgr_i16[:, :, 1]
    p_r = p_bgr_i16[:, :, 2]
    p_chroma = np.maximum(np.maximum(p_b, p_g), p_r) - np.minimum(np.minimum(p_b, p_g), p_r)

    v_min = max(122, min(168, int(round(hand_face_v * 0.62))))
    p_neutral = (p_hsv[:, :, 2] >= v_min) & (p_hsv[:, :, 1] <= 46) & (p_chroma <= 46)
    # 兼容粉红/暖色宝牌光效底色（与牌河白底掩码的宝牌色域保持一致）
    p_pink_dora = (
        (p_hsv[:, :, 2] >= v_min)
        & (p_r >= max(160, v_min + 20))
        & (p_g >= max(110, v_min - 20))
        & (p_b >= max(105, v_min - 25))
        & ((p_r - p_g) >= 14) & ((p_r - p_g) <= 72)
        & ((p_r - p_b) >= 12)
        & (np.abs(p_g - p_b) <= 20)
        & (p_hsv[:, :, 1] <= 76)
    )
    p_ivory = p_neutral | p_pink_dora
    p_clean = cv2.morphologyEx(p_ivory.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

    # 先过滤掉牌间高亮竖条/小噪点，同时保留 9p/8m 等宽横纹牌面切分出的整宽水平白带，再闭运算还原完整单牌
    n_pre, lbl_pre, st_pre, _ = cv2.connectedComponentsWithStats(p_clean, connectivity=8)
    filtered_fg = np.zeros_like(p_clean)
    min_pre_area = tile_w * tile_h * 0.14
    min_pre_h = tile_h * 0.52
    min_band_w = tile_w * 0.55
    min_band_area = tile_w * tile_h * 0.06
    for lbl in range(1, n_pre):
        _, _, cw_i, ch_i, area_i = st_pre[lbl]
        if area_i >= min_pre_area or ch_i >= min_pre_h or (cw_i >= min_band_w and area_i >= min_band_area):
            filtered_fg[lbl_pre == lbl] = 255

    if int((filtered_fg > 0).sum()) < int(tile_w * tile_h * 0.25):
        return None

    close_h = max(5, int(round(0.24 * tile_h)))
    close_w = max(5, int(round(0.14 * tile_w)))
    merged = cv2.morphologyEx(filtered_fg, cv2.MORPH_CLOSE, np.ones((close_h, close_w), dtype=np.uint8))

    n_comp, _, st_comp, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    cands = [st_comp[lbl] for lbl in range(1, n_comp)]
    cands.sort(key=lambda s: s[0])

    for cx, cy, cw, ch, _ in cands:
        # 剥离左侧/右侧贴附的 3D 侧棱短条（高度明显不足半张牌的边缘高亮），还原真实牌面水平边界
        sub_iv = p_ivory[cy:cy + ch, cx:cx + cw]
        full_cols = np.where(sub_iv.sum(axis=0) >= tile_h * 0.50)[0]
        if len(full_cols) >= 4 and (int(full_cols[-1]) - int(full_cols[0]) + 1) >= tile_w * 0.65:
            cx_adj = int(cx) + int(full_cols[0])
            cw_adj = int(full_cols[-1]) - int(full_cols[0]) + 1
            cx, cw = cx_adj, cw_adj

        # 剥离顶部/底部贴附的 3D 顶棱或悬停高亮边缘，防止抬起摸牌的牌面纵向上下偏移
        sub_iv_v = p_ivory[cy:cy + ch, cx:cx + cw]
        full_rows = np.where(sub_iv_v.sum(axis=1) >= tile_w * 0.45)[0]
        if len(full_rows) >= 4 and (int(full_rows[-1]) - int(full_rows[0]) + 1) >= tile_h * 0.85:
            cy_adj = int(cy) + int(full_rows[0])
            ch_adj = int(full_rows[-1]) - int(full_rows[0]) + 1
            cy, ch = cy_adj, ch_adj
        if tile_h * 1.06 < ch <= tile_h * 1.32:
            trim_h = int(round(tile_h))
            cy = int(cy) + int(ch) - trim_h
            ch = trim_h

        gx1, gy1, gx2, gy2 = px1 + int(cx), py1 + int(cy), px1 + int(cx + cw), py1 + int(cy + ch)
        gap = gx1 - last_x2
        if not (0.10 * tile_w <= gap <= 0.78 * tile_w):
            continue
        if not (0.78 * tile_w <= cw <= 1.28 * tile_w):
            continue
        if not (0.85 * tile_h <= ch <= 1.18 * tile_h):
            continue
        # 非对称纵向范围：允许向上抬起至多 ~0.80 * tile_h，同时拒绝向下错位或脱离手牌带过远的上方 UI
        if (
            gy1 < (y_top_med - 0.82 * tile_h)
            or gy2 < (y_top_med + 0.15 * tile_h)
            or gy2 > (y_bot_med + 0.18 * tile_h)
        ):
            continue

        box_iv = p_ivory[cy:cy + ch, cx:cx + cw]
        if box_iv.size == 0 or float(box_iv.mean()) < 0.30:
            continue

        st_w = max(2, int(round(cw * 0.14)))
        st_h = max(2, int(round(ch * 0.12)))
        strips = [
            float(box_iv[:st_h, :].mean()),
            float(box_iv[-st_h:, :].mean()),
            float(box_iv[:, :st_w].mean()),
            float(box_iv[:, -st_w:].mean()),
        ]
        if sum(s >= 0.50 for s in strips) < 3 or (sum(strips) / 4.0) < 0.62:
            continue

        box_v = p_hsv[cy:cy + ch, cx:cx + cw, 2]
        iv_vs = box_v[box_iv]
        if iv_vs.size == 0 or float(np.percentile(iv_vs, 85)) < max(135.0, hand_face_v * 0.68):
            continue

        # 确认右侧外缘独立，避免误把紧邻副露牌块最左端当成摸牌
        rx_a = min(sw - 1, gx2 + 2)
        rx_b = min(sw, gx2 + max(4, int(round(0.18 * tile_w))))
        if rx_b > rx_a:
            r_patch = stage_bgr[gy1:gy2, rx_a:rx_b]
            r_hsv = cv2.cvtColor(r_patch, cv2.COLOR_BGR2HSV)
            r_i16 = r_patch.astype(np.int16)
            r_chr = r_i16.max(axis=2) - r_i16.min(axis=2)
            r_iv = (r_hsv[:, :, 2] >= v_min) & (r_hsv[:, :, 1] <= 38) & (r_chr <= 38)
            if float(r_iv.mean()) >= 0.45:
                continue

        return ((gx1, gy1, gx2, gy2), True)

    return None


# ============================================================================
# 牌河定位、透视校正与四家舍牌分割
# ============================================================================

def _build_river_tile_face_mask(
    stage_bgr: np.ndarray,
    hsv: Optional[np.ndarray] = None,
) -> np.ndarray:
    """构建牌河白色/模切灰白/粉色宝牌底二值掩码，排除高饱和桌布花纹干扰"""
    if hsv is None:
        hsv = cv2.cvtColor(stage_bgr, cv2.COLOR_BGR2HSV)
    # 数学上在 OpenCV uint8 HSV 空间中 (V >= 130) & (S <= 26) 必蕴含 chroma <= 26（与原式位精确等价）
    fm = cv2.inRange(hsv, (0, 0, 130), (255, 26, 255))
    pink_cand = cv2.inRange(stage_bgr, (118, 125, 182), (255, 255, 255))
    cv2.subtract(pink_cand, fm, dst=pink_cand)
    pts = cv2.findNonZero(pink_cand)
    if pts is not None:
        xy = pts.reshape(-1, 2)
        xs = xy[:, 0]
        ys = xy[:, 1]
        s_ok = hsv[ys, xs, 1] <= 74
        if np.any(s_ok):
            ys = ys[s_ok]
            xs = xs[s_ok]
            px = stage_bgr[ys, xs]
            b = px[:, 0].astype(np.int16)
            g = px[:, 1].astype(np.int16)
            r = px[:, 2].astype(np.int16)
            rg = r - g
            ok = (rg >= 18) & (rg <= 68) & ((r - b) >= 16) & (np.abs(g - b) <= 16)
            if np.any(ok):
                fm[ys[ok], xs[ok]] = 255
    return fm


def _fit_compass_x_of_y(ys: np.ndarray, xs: np.ndarray) -> Optional[Tuple[float, float]]:
    # 先以首点平移归零再调用 Huber fitLine，确保跨窗口裁剪原点平移完全不变 (0 ULP 漂移)
    y_ref = float(ys[0])
    x_ref = float(xs[0])
    pts = np.stack([xs - x_ref, ys - y_ref], axis=1).reshape(-1, 1, 2).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
    if abs(float(vy)) < 1e-4:
        return None
    m = float(vx) / float(vy)
    b = (float(x0) - m * float(y0)) + x_ref - m * y_ref
    return m, b


def _fit_compass_outer_side(
    ys: Sequence[float] | np.ndarray,
    xs: Sequence[float] | np.ndarray,
    side: str,
) -> Optional[Tuple[float, float]]:
    """拟合外包络直线，免疫彩色/异形立直棒或回合发光条在边中段造成的内凹缺口（float64 向量化等价实现）。"""
    y_arr = np.asarray(ys, dtype=np.float64)
    x_arr = np.asarray(xs, dtype=np.float64)
    n = y_arr.size
    span_y = float(y_arr[-1] - y_arr[0]) if n >= 2 else 0.0
    if n < 8 or span_y < 15.0:
        return _fit_compass_x_of_y(y_arr, x_arr)
    idx_top = np.where(y_arr <= y_arr[0] + 0.40 * span_y)[0][::2]
    idx_bot = np.where(y_arr >= y_arr[0] + 0.60 * span_y)[0][::2]
    if idx_top.size == 0 or idx_bot.size == 0:
        return _fit_compass_x_of_y(y_arr, x_arr)

    yi = y_arr[idx_top][:, None]
    xi = x_arr[idx_top][:, None]
    yj = y_arr[idx_bot][None, :]
    xj = x_arr[idx_bot][None, :]
    dy = yj - yi
    valid_pair = dy >= 15.0
    safe_dy = np.where(valid_pair, dy, 1.0)
    m_mat = (xj - xi) / safe_dy
    valid_pair &= np.abs(m_mat) <= 0.30
    if not np.any(valid_pair):
        return _fit_compass_x_of_y(y_arr, x_arr)

    ii_flat, jj_flat = np.nonzero(valid_pair)
    m_cand = m_mat[ii_flat, jj_flat]
    b_cand = x_arr[idx_top[ii_flat]] - m_cand * y_arr[idx_top[ii_flat]]
    pred = m_cand[:, None] * y_arr[None, :] + b_cand[:, None]
    diff = (x_arr[None, :] - pred) if side == "right" else (pred - x_arr[None, :])
    n_out = np.count_nonzero(diff > 2.0, axis=1)
    max_out = max(2, int(0.06 * n))
    ok_cand = n_out <= max_out
    if not np.any(ok_cand):
        return _fit_compass_x_of_y(y_arr, x_arr)

    n_in = np.count_nonzero(np.abs(diff) <= 2.2, axis=1)
    scores = np.where(ok_cand, n_in.astype(np.float64) - 3.0 * n_out.astype(np.float64), -np.inf)
    best_k = int(np.argmax(scores))
    m = float(m_cand[best_k])
    b = float(b_cand[best_k])
    inliers = np.abs(x_arr - (m * y_arr + b)) <= 2.5
    if int(np.count_nonzero(inliers)) >= 6:
        refit = _fit_compass_x_of_y(y_arr[inliers], x_arr[inliers])
        if refit is not None:
            return refit
    return m, b


def detect_table_compass(
    stage_bgr: np.ndarray,
    tile_bg_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """
    定位桌央深色场风/记分盘四边形角点 (TL, TR, BR, BL)，坐标相对于 stage_bgr。
    在固定高度 (H_WORK=600) 下执行检测并按比例映射回原图坐标，确保跨分辨率一致。
    未找到有效记分盘时返回 None。
    """
    orig_h, orig_w = stage_bgr.shape[:2]
    if orig_h < 60 or orig_w < 80:
        return None

    H_WORK = 600
    is_work_native = 540 <= orig_h <= 660
    if not is_work_native:
        scale = float(H_WORK) / float(orig_h)
        work_w = max(64, int(round(orig_w * scale)))
        work_h = H_WORK
    else:
        work_w, work_h = orig_w, orig_h

    rx1, rx2 = int(round(work_w * 0.33)), int(round(work_w * 0.67))
    ry1, ry2 = int(round(work_h * 0.24)), int(round(work_h * 0.60))
    if rx2 - rx1 < 40 or ry2 - ry1 < 40:
        return None

    if not is_work_native:
        ox1 = max(0, min(orig_w - 1, int(round(float(rx1) * float(orig_w) / float(work_w)))))
        ox2 = max(ox1 + 1, min(orig_w, int(round(float(rx2) * float(orig_w) / float(work_w)))))
        oy1 = max(0, min(orig_h - 1, int(round(float(ry1) * float(orig_h) / float(work_h)))))
        oy2 = max(oy1 + 1, min(orig_h, int(round(float(ry2) * float(orig_h) / float(work_h)))))
        interp = cv2.INTER_AREA if orig_h > H_WORK else cv2.INTER_CUBIC
        roi_bgr = cv2.resize(stage_bgr[oy1:oy2, ox1:ox2], (rx2 - rx1, ry2 - ry1), interpolation=interp)
    else:
        ox1, oy1, ox2, oy2 = rx1, ry1, rx2, ry2
        roi_bgr = stage_bgr[ry1:ry2, rx1:rx2]

    roi_h, roi_w = roi_bgr.shape[:2]
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    # 将桌央白底掩码中的狭长立直棒（宽/高<=16px、长宽比>=2.0）与四角小字标从河牌隔离带中剔除，
    # 避免立直棒在记分盘边框内挖出凹槽导致单应性矩阵畸变；仅计算中心 ROI 的牌面掩码避免整帧开销
    if tile_bg_mask is not None and is_work_native:
        raw_tm = tile_bg_mask[ry1:ry2, rx1:rx2]
    else:
        raw_tm = _build_river_tile_face_mask(roi_bgr, hsv=roi_hsv)
    n_tm, lbl_tm, st_tm, _ = cv2.connectedComponentsWithStats(raw_tm, connectivity=8)
    clean_lut = np.zeros(n_tm, dtype=np.uint8)
    stick_lut = np.zeros(n_tm, dtype=np.uint8)
    for t_lbl in range(1, n_tm):
        tx, ty, tw, th, t_area = st_tm[t_lbl]
        touches_border = (tx <= 1 or ty <= 1 or (tx + tw) >= (roi_w - 1) or (ty + th) >= (roi_h - 1))
        short_side = min(tw, th)
        long_side = max(tw, th)
        if (not touches_border) and short_side <= 15 and long_side >= 20 and (float(long_side) / float(max(short_side, 1)) >= 2.1) and t_area <= 550:
            stick_lut[t_lbl] = 255
            continue
        if (not touches_border) and t_area < 250 and short_side <= 16 and long_side <= 22:
            continue
        clean_lut[t_lbl] = 255
    clean_tm = clean_lut[lbl_tm]
    stick_mask = stick_lut[lbl_tm]

    tile_barrier = cv2.dilate(clean_tm, np.ones((3, 3), dtype=np.uint8))
    stick_fill = cv2.dilate(stick_mask, np.ones((5, 5), dtype=np.uint8)) > 0

    body_mask, gold_mask = _compass_body_and_gold(roi_hsv)
    near_core = cv2.dilate(((tile_barrier == 0) & body_mask).astype(np.uint8) * 255, np.ones((7, 7), dtype=np.uint8)) > 0
    c_mask = ((tile_barrier == 0) & (body_mask | (stick_fill & near_core))).astype(np.uint8) * 255

    c_mask = cv2.morphologyEx(c_mask, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
    c_mask = cv2.morphologyEx(c_mask, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8))
    c_mask = _fill_interior_holes(c_mask)

    num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(c_mask, connectivity=8)
    min_area = work_w * work_h * 0.008
    max_area = work_w * work_h * 0.14
    best_lbl = -1
    best_area = 0.0

    for lbl in range(1, num_lbl):
        bx, by, bw, bh, area = stats[lbl]
        if area < min_area or area > max_area or bh <= 0:
            continue
        if bx <= 1 or by <= 1 or (bx + bw) >= (roi_w - 1) or (by + bh) >= (roi_h - 1):
            continue
        aspect = float(bw) / float(bh)
        if not (0.85 <= aspect <= 1.95):
            continue
        cx = (rx1 + float(centroids[lbl][0])) / float(work_w)
        cy = (ry1 + float(centroids[lbl][1])) / float(work_h)
        if 0.40 <= cx <= 0.60 and 0.30 <= cy <= 0.55:
            comp_roi = labels == lbl
            if float(roi_gray[comp_roi].std()) < 12.0:
                continue
            gold_frac = float(gold_mask[comp_roi].mean())
            if gold_frac < 0.008:
                continue
            if area > best_area:
                best_area = float(area)
                best_lbl = lbl

    if best_lbl < 0:
        return None

    bx, by, bw, bh, _ = stats[best_lbl]
    comp_box = labels[by:by + bh, bx:bx + bw] == best_lbl

    yr_a, yr_b = int(bh * 0.12), int(bh * 0.88)
    if yr_b > yr_a:
        row_sub = comp_box[yr_a:yr_b, :]
        row_ok = np.count_nonzero(row_sub, axis=1) > (bw * 0.55)
        if np.any(row_ok):
            row_sel = row_sub[row_ok]
            ys_arr = (ry1 + by + yr_a + np.nonzero(row_ok)[0]).astype(np.float64)
            ls_arr = (rx1 + bx + np.argmax(row_sel, axis=1)).astype(np.float64)
            rs_arr = (rx1 + bx + (bw - 1 - np.argmax(row_sel[:, ::-1], axis=1))).astype(np.float64)
        else:
            ys_arr = ls_arr = rs_arr = np.empty(0, dtype=np.float64)
    else:
        ys_arr = ls_arr = rs_arr = np.empty(0, dtype=np.float64)

    xr_a, xr_b = int(bw * 0.18), int(bw * 0.82)
    if xr_b > xr_a:
        col_sub = comp_box[:, xr_a:xr_b]
        col_ok = np.count_nonzero(col_sub, axis=0) > (bh * 0.55)
        if np.any(col_ok):
            col_sel = col_sub[:, col_ok]
            tops_arr = (ry1 + by + np.argmax(col_sel, axis=0)).astype(np.float64)
            bots_arr = (ry1 + by + (bh - 1 - np.argmax(col_sel[::-1, :], axis=0))).astype(np.float64)
        else:
            tops_arr = bots_arr = np.empty(0, dtype=np.float64)
    else:
        tops_arr = bots_arr = np.empty(0, dtype=np.float64)

    if ys_arr.size < 8 or tops_arr.size < 8 or bots_arr.size < 8:
        return None

    def _outer_plateau(vals: np.ndarray, want_min: bool) -> float:
        """取最外侧平台中位数，同时忽略极端角落风牌凸起与中段立直棒凹槽"""
        arr = np.sort(vals.astype(np.float32))
        if not want_min:
            arr = arr[::-1]
        min_cnt = max(4, int(round(0.12 * len(arr))))
        for v in arr:
            inliers = arr[np.abs(arr - v) <= 2.0]
            if len(inliers) >= min_cnt:
                return float(np.median(inliers))
        return float(np.median(arr))

    fit_l = _fit_compass_outer_side(ys_arr, ls_arr, side="left")
    fit_r = _fit_compass_outer_side(ys_arr, rs_arr, side="right")
    if fit_l is None or fit_r is None:
        return None

    ml, bl = fit_l
    mr, br = fit_r
    y_top = _outer_plateau(tops_arr, want_min=True)
    y_bot = _outer_plateau(bots_arr, want_min=False)
    if y_bot - y_top <= 20.0:
        return None

    tl = [ml * y_top + bl, y_top]
    tr = [mr * y_top + br, y_top]
    br_pt = [mr * y_bot + br, y_bot]
    bl_pt = [ml * y_bot + bl, y_bot]

    top_w = tr[0] - tl[0]
    bot_w = br_pt[0] - bl_pt[0]
    if top_w <= 20.0 or bot_w <= 20.0:
        return None
    if not (0.65 <= (top_w / bot_w) <= 1.12):
        return None

    quad_work = np.array([tl, tr, br_pt, bl_pt], dtype=np.float32)
    if not is_work_native:
        inv_sx = float(ox2 - ox1) / float(rx2 - rx1)
        inv_sy = float(oy2 - oy1) / float(ry2 - ry1)
        quad_work[:, 0] = float(ox1) + (quad_work[:, 0] - float(rx1)) * inv_sx
        quad_work[:, 1] = float(oy1) + (quad_work[:, 1] - float(ry1)) * inv_sy
    return quad_work


def _trim_discard_tile_face(crop_bgr: np.ndarray, south_edge: str) -> Tuple[np.ndarray, float]:
    """
    剥离雀魂舍牌在原画面南侧(+y)露出的 3D 牌身厚度立面，以及其余三边相邻拼缝阴影。
    返回 (裁剪后的纯净牌面图像, 牌面参考白亮度 face_v)。
    """
    ch, cw = crop_bgr.shape[:2]
    if ch < 12 or cw < 10:
        return crop_bgr, 220.0

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    cy1, cy2 = int(ch * 0.20), max(int(ch * 0.20) + 2, int(ch * 0.80))
    cx1, cx2 = int(cw * 0.20), max(int(cw * 0.20) + 2, int(cw * 0.80))
    center_v = v_ch[cy1:cy2, cx1:cx2]
    center_s = s_ch[cy1:cy2, cx1:cx2]
    white_vals = center_v[center_s < 28]
    if white_vals.size < max(8, int(center_v.size * 0.15)):
        c_r = crop_bgr[cy1:cy2, cx1:cx2, 2].astype(np.int16)
        c_g = crop_bgr[cy1:cy2, cx1:cx2, 1].astype(np.int16)
        pink_mask = (center_s < 74) & ((c_r - c_g) >= 12)
        white_vals = center_v[(center_s < 28) | pink_mask]
    if white_vals.size < 8:
        white_vals = v_ch[s_ch < 32]
    if white_vals.size < 8:
        return crop_bgr, _percentile_1d_fast(v_ch, 85.0)

    # 排除宝牌流光/镜面高光像素 (V>=246) 对基准象牙白亮度的拉偏，防止 3D 侧壁剥离误吞正常牌面
    non_glare_vals = white_vals[white_vals < 246]
    ref_white_vals = non_glare_vals if non_glare_vals.size >= max(8, int(white_vals.size * 0.25)) else white_vals
    face_v = _percentile_1d_fast(ref_white_vals, 85.0)

    def _scan_trim(edge: str, max_frac: float, v_ratio: float) -> int:
        thresh = face_v * v_ratio
        if edge in ("top", "bottom"):
            limit = int(ch * max_frac)
            if limit <= 0:
                return 0
            strip = v_ch[:limit, :] if edge == "top" else v_ch[ch - limit:ch, :][::-1]
        else:
            limit = int(cw * max_frac)
            if limit <= 0:
                return 0
            if edge == "left":
                strip = np.ascontiguousarray(v_ch[:, :limit].T)
            else:
                strip = np.ascontiguousarray(v_ch[:, cw - limit:cw][:, ::-1].T)
        p80 = _percentile_rows_fast(strip, 80.0)
        ok = p80 >= thresh
        if not np.any(ok):
            return limit
        return int(np.argmax(ok))

    south_v_ratio = 0.92 if face_v < 200.0 else 0.90
    other_v_ratio = 0.88 if face_v < 200.0 else 0.85
    trims: Dict[str, int] = {}
    for edge in ("top", "bottom", "left", "right"):
        if edge == south_edge:
            trims[edge] = _scan_trim(edge, max_frac=0.22, v_ratio=south_v_ratio)
        else:
            trims[edge] = _scan_trim(edge, max_frac=0.13, v_ratio=other_v_ratio)

    ny1 = trims["top"]
    ny2 = ch - trims["bottom"]
    nx1 = trims["left"]
    nx2 = cw - trims["right"]
    if ny2 - ny1 >= 10 and nx2 - nx1 >= 10:
        return crop_bgr[ny1:ny2, nx1:nx2], face_v
    return crop_bgr, face_v


def _forward_rotate_points(pts: np.ndarray, rot_code: Optional[int], size: int) -> np.ndarray:
    """将旋转前 size x size 正方形画布上的点映射到旋转后画布坐标（_inverse_rotate_points 的逆变换）。"""
    if rot_code is None:
        return pts
    out = np.empty_like(pts, dtype=np.float32)
    n_m1 = float(size - 1)
    if rot_code == cv2.ROTATE_90_CLOCKWISE:
        out[:, 0] = n_m1 - pts[:, 1]
        out[:, 1] = pts[:, 0]
    elif rot_code == cv2.ROTATE_180:
        out[:, 0] = n_m1 - pts[:, 0]
        out[:, 1] = n_m1 - pts[:, 1]
    elif rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
        out[:, 0] = pts[:, 1]
        out[:, 1] = n_m1 - pts[:, 0]
    else:
        return pts
    return out


def _rotation_homography(rot_code: Optional[int], size: int) -> np.ndarray:
    """返回等价于 cv2.rotate(size x size, rot_code) 的 3x3 像素坐标变换矩阵 (float64)。"""
    n_m1 = float(size - 1)
    if rot_code is None:
        return np.eye(3, dtype=np.float64)
    if rot_code == cv2.ROTATE_90_CLOCKWISE:
        return np.array([[0.0, -1.0, n_m1], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    if rot_code == cv2.ROTATE_180:
        return np.array([[-1.0, 0.0, n_m1], [0.0, -1.0, n_m1], [0.0, 0.0, 1.0]], dtype=np.float64)
    if rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
        return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, n_m1], [0.0, 0.0, 1.0]], dtype=np.float64)
    raise ValueError(f"Unsupported rot_code: {rot_code}")


def _inverse_rotate_points(pts: np.ndarray, rot_code: Optional[int], size: int) -> np.ndarray:
    """将旋转后 size x size 正方形画布上的点映射回旋转前画布坐标"""
    if rot_code is None:
        return pts
    out = np.empty_like(pts, dtype=np.float32)
    if rot_code == cv2.ROTATE_90_CLOCKWISE:
        # 顺时针90°: (x', y') = (size - 1 - y, x) -> (x, y) = (y', size - 1 - x')
        out[:, 0] = pts[:, 1]
        out[:, 1] = float(size - 1) - pts[:, 0]
    elif rot_code == cv2.ROTATE_180:
        out[:, 0] = float(size - 1) - pts[:, 0]
        out[:, 1] = float(size - 1) - pts[:, 1]
    elif rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
        # 逆时针90°: (x', y') = (y, size - 1 - x) -> (x, y) = (size - 1 - y', x')
        out[:, 0] = float(size - 1) - pts[:, 1]
        out[:, 1] = pts[:, 0]
    else:
        return pts
    return out


def _project_warped_rect_to_stage(
    tx1: int, ty1: int, tx2: int, ty2: int, rot_code: Optional[int],
    canvas_size: int, h_inv: np.ndarray, sw: int, sh: int, pad: int = 0,
) -> Tuple[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int]], Tuple[int, int, int, int]]:
    """将旋转后透视画布中的矩形四角逆旋转并逆单应性投影回 stage_bgr，返回 (quad_stage, bbox_stage)。"""
    pts_rot = np.array([[tx1, ty1], [tx2, ty1], [tx2, ty2], [tx1, ty2]], dtype=np.float32)
    pts_warped = _inverse_rotate_points(pts_rot, rot_code, canvas_size)
    if pad > 0:
        pts_warped = pts_warped + float(pad)
    pts_stage = cv2.perspectiveTransform(pts_warped.reshape(1, 4, 2), h_inv).reshape(4, 2)
    pts_stage[:, 0] = np.clip(pts_stage[:, 0], 0, sw - 1)
    pts_stage[:, 1] = np.clip(pts_stage[:, 1], 0, sh - 1)
    quad_stage = tuple((int(round(px)), int(round(py))) for px, py in pts_stage)
    bx1 = int(np.floor(pts_stage[:, 0].min()))
    by1 = int(np.floor(pts_stage[:, 1].min()))
    bx2 = int(np.ceil(pts_stage[:, 0].max()))
    by2 = int(np.ceil(pts_stage[:, 1].max()))
    return quad_stage, (bx1, by1, bx2, by2)  # type: ignore[return-value]


def _split_river_upright_span(
    x_start: int,
    x_end: int,
    tw_nom: float,
    seam_sig: np.ndarray,
    x_origin: int,
    max_tiles: Optional[int] = None,
) -> List[Tuple[int, int, bool]]:
    """将连续的直立舍牌水平区间切分为等宽单张区间 [(tx1, tx2, False), ...]"""
    span = x_end - x_start
    if span < tw_nom * 0.48:
        return []
    n_tiles = max(1, int(round(float(span) / tw_nom)))
    if max_tiles is not None:
        n_tiles = min(n_tiles, max_tiles)
    pitch = float(span) / float(n_tiles)
    cuts = [x_start]
    for k in range(1, n_tiles):
        cx = x_start + int(round(k * pitch))
        rel = cx - x_origin
        w1 = max(2, rel - 3)
        w2 = min(len(seam_sig) - 2, rel + 4)
        if w2 > w1 and float(seam_sig[w1:w2].max()) > 0.0:
            snap_x = x_origin + w1 + int(np.argmax(seam_sig[w1:w2]))
        else:
            snap_x = cx
        cuts.append(snap_x)
    cuts.append(x_end)
    return [(cuts[k], cuts[k + 1], False) for k in range(n_tiles) if cuts[k + 1] - cuts[k] >= 6]


def _detect_riichi_tile_interval(
    x_start: int, x_end: int, tw_nom: float, th_nom: float,
    col_top_full: np.ndarray, col_height_full: np.ndarray, x_origin: int,
    w_img_row: Optional[np.ndarray] = None, row_msk_full: Optional[np.ndarray] = None,
    seam_sig: Optional[np.ndarray] = None,
) -> Optional[Tuple[int, int]]:
    """在连续舍牌区间 [x_start, x_end] 中基于亮牌面高度与横置宽高比检测横置立直宣言牌。"""
    span = x_end - x_start
    rel_a, rel_b = max(0, x_start - x_origin), min(len(col_top_full), x_end - x_origin)
    if span < tw_nom * 1.15 or (rel_b - rel_a) < int(tw_nom * 1.1):
        return None

    heights_seg = col_height_full[rel_a:rel_b]
    valid_h = heights_seg > (th_nom * 0.35)
    if int(valid_h.sum()) < int(tw_nom * 0.8):
        return None
    if 1.18 * tw_nom <= span <= 1.62 * tw_nom and float(np.median(heights_seg[valid_h])) < 0.84 * th_nom:
        return (x_start, x_end)
    def _longest_true_run(mask_1d: np.ndarray) -> Optional[Tuple[int, int]]:
        best_l, best_s, c_st = 0, None, None
        for idx_r, flg in enumerate(mask_1d):
            if flg and c_st is None:
                c_st = idx_r
            elif not flg and c_st is not None:
                if idx_r - c_st > best_l:
                    best_l, best_s = idx_r - c_st, (c_st, idx_r)
                c_st = None
        if c_st is not None and (len(mask_1d) - c_st) > best_l:
            best_s = (c_st, len(mask_1d))
        return best_s

    if w_img_row is None or row_msk_full is None:
        # 纯轮廓退化路径（兼容无彩色图像的调用与合成单元测试）
        tops_seg = col_top_full[rel_a:rel_b]
        upright_est = span / tw_nom
        frac_mod = upright_est - math.floor(upright_est)
        if not (0.18 <= frac_mod <= 0.72):
            return None
        ref_top = float(np.percentile(tops_seg[valid_h], 25))
        ref_h = float(np.percentile(heights_seg[valid_h], 80))
        low_mask = valid_h & (
            ((tops_seg - ref_top) >= max(4.0, 0.12 * th_nom))
            | ((ref_h - heights_seg) >= max(8.0, 0.11 * th_nom))
        )
        best_seg = _longest_true_run(low_mask)
        if best_seg is None:
            return None
        best_len = best_seg[1] - best_seg[0]
        if 1.06 * tw_nom <= best_len <= 1.62 * tw_nom:
            return (x_start + best_seg[0], x_start + best_seg[1])
        return None

    sub_img, sub_msk = w_img_row[:, rel_a:rel_b], row_msk_full[:, rel_a:rel_b] > 0
    if sub_img.size == 0 or not sub_msk.any():
        return None
    sub_hsv = cv2.cvtColor(sub_img, cv2.COLOR_BGR2HSV)
    v_r, s_r = sub_hsv[:, :, 2], sub_hsv[:, :, 1]
    neutral_v = v_r[sub_msk & (s_r < 32)]
    if neutral_v.size < 20:
        neutral_v = v_r[sub_msk]
    if neutral_v.size < 20:
        return None

    b_msk = sub_msk & (v_r >= _percentile_u8_bincount(neutral_v, 85.0) * 0.85)
    b_has, rh_sub = b_msk.any(axis=0), b_msk.shape[0]
    b_top = np.where(b_has, np.argmax(b_msk, axis=0), rh_sub).astype(np.float32)
    b_bot = np.where(b_has, rh_sub - np.argmax(b_msk[::-1, :], axis=0), 0).astype(np.float32)
    b_h = np.maximum(0.0, b_bot - b_top)
    b_valid = b_h > (th_nom * 0.30)
    if int(b_valid.sum()) < int(tw_nom * 0.8):
        return None

    b_ref_h = _percentile_1d_fast(b_h[b_valid], 80.0)
    low_b = b_valid & ((b_ref_h - b_h) >= max(8.0, 0.12 * th_nom))
    low_b_u8 = cv2.morphologyEx((low_b.astype(np.uint8))[None, :] * 255, cv2.MORPH_CLOSE, np.ones((1, 7), dtype=np.uint8))[0] > 0

    seg_b = _longest_true_run(low_b_u8)
    if seg_b is None:
        return None

    sa, sb = seg_b
    best_l = sb - sa
    sub_h_vals = b_h[sa:sb][b_valid[sa:sb]]
    med_h = float(np.median(sub_h_vals)) if sub_h_vals.size else b_ref_h
    if not (1.00 * tw_nom <= best_l <= 1.62 * tw_nom and b_ref_h > 1.0 and (med_h / b_ref_h) <= 0.84 and med_h > 1.0 and (float(best_l) / med_h) >= 1.10):
        return None

    rx_a, rx_b = x_start + sa, x_start + sb
    if seam_sig is not None and len(seam_sig) > 4:
        for is_left, cond, off_l, off_r in ((True, (rx_a - x_start) >= 0.45 * tw_nom, 8, 6), (False, (x_end - rx_b) >= 0.45 * tw_nom, 5, 10)):
            if cond:
                r_rel = (rx_a if is_left else rx_b) - x_origin
                w1, w2 = max(2, r_rel - off_l), min(len(seam_sig) - 2, r_rel + off_r)
                if w2 > w1 and float(seam_sig[w1:w2].max()) > 0.0:
                    snapped = x_origin + w1 + int(np.argmax(seam_sig[w1:w2]))
                    if is_left:
                        rx_a = snapped
                    else:
                        rx_b = snapped
    return (rx_a, rx_b) if (1.04 * tw_nom <= (rx_b - rx_a) <= 1.62 * tw_nom) else None


@dataclass
class _TableWarpContext:
    """单帧共用的桌央透视校正上下文（按需组合单应性 INTER_CUBIC 局部变换 + 惰性完整 2400x2400 画布）"""
    compass_quad: np.ndarray
    H_mat: np.ndarray
    H_inv: np.ndarray
    stage_bgr: np.ndarray
    warped_face: Optional[np.ndarray]
    canvas_size: int = 2400
    square_size: float = 360.0
    center: float = 1200.0
    _warped_bgr: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def warped_bgr(self) -> np.ndarray:
        """惰性生成完整 canvas_size x canvas_size 的 INTER_CUBIC 透视画布（保持向后兼容）。"""
        if self._warped_bgr is None:
            self._warped_bgr = cv2.warpPerspective(
                self.stage_bgr, self.H_mat, (self.canvas_size, self.canvas_size), flags=cv2.INTER_CUBIC
            )
        return self._warped_bgr

    def warp_rotated_roi(
        self,
        src: np.ndarray,
        rot_code: Optional[int],
        y1: int,
        y2: int,
        x1: int,
        x2: int,
        pad: int = 0,
        flags: int = cv2.INTER_CUBIC,
    ) -> np.ndarray:
        """组合平移 + 旋转 + H_mat，直接对源图 (BGR 或单通道掩码) 按需透视变换出目标旋转 ROI。"""
        out_h = int(y2) - int(y1)
        out_w = int(x2) - int(x1)
        if out_h <= 0 or out_w <= 0:
            shape = (max(0, out_h), max(0, out_w)) + src.shape[2:]
            return np.empty(shape, dtype=src.dtype)
        rot_h = _rotation_homography(rot_code, self.canvas_size)
        trans_h = np.array(
            [[1.0, 0.0, -float(x1 + pad)], [0.0, 1.0, -float(y1 + pad)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        m_roi = (trans_h @ rot_h) @ self.H_mat.astype(np.float64, copy=False)
        return cv2.warpPerspective(src, m_roi, (out_w, out_h), flags=flags)

    def warp_bgr_rotated_roi(
        self,
        rot_code: Optional[int],
        y1: int,
        y2: int,
        x1: int,
        x2: int,
        pad: int = 0,
        flags: int = cv2.INTER_CUBIC,
    ) -> np.ndarray:
        """等价于 _slice_rotated_roi(warped_bgr[pad:N-pad, pad:N-pad], rot_code, y1, y2, x1, x2)，仅对目标 ROI 做 INTER_CUBIC 透视变换。"""
        if self._warped_bgr is not None and flags == cv2.INTER_CUBIC:
            base = (
                self._warped_bgr[pad:self.canvas_size - pad, pad:self.canvas_size - pad]
                if pad > 0
                else self._warped_bgr
            )
            return _slice_rotated_roi(base, rot_code, y1, y2, x1, x2)
        return self.warp_rotated_roi(self.stage_bgr, rot_code, y1, y2, x1, x2, pad=pad, flags=flags)


def _build_table_warp_context(
    stage_bgr: np.ndarray,
    compass_quad: np.ndarray,
    tile_face_mask: Optional[np.ndarray] = None,
    canvas_size: int = 2400,
    include_face_mask: bool = True,
) -> Optional[_TableWarpContext]:
    """构建牌河与副露共用的单应性透视上下文（BGR 采用按需 ROI INTER_CUBIC 变换，避免整张 2400x2400 冗余计算）"""
    S = 360.0
    C = float(canvas_size) * 0.5
    dst_sq = np.array(
        [
            [C - S * 0.5, C - S * 0.5],
            [C + S * 0.5, C - S * 0.5],
            [C + S * 0.5, C + S * 0.5],
            [C - S * 0.5, C + S * 0.5],
        ],
        dtype=np.float32,
    )
    H_mat = cv2.getPerspectiveTransform(compass_quad, dst_sq)
    try:
        H_inv = np.linalg.inv(H_mat)
    except np.linalg.LinAlgError:
        return None

    warped_face: Optional[np.ndarray] = None
    if include_face_mask:
        face_mask = tile_face_mask if tile_face_mask is not None else _build_river_tile_face_mask(stage_bgr)
        warped_face = cv2.warpPerspective(face_mask, H_mat, (canvas_size, canvas_size), flags=cv2.INTER_NEAREST)
    return _TableWarpContext(
        compass_quad=compass_quad,
        H_mat=H_mat,
        H_inv=H_inv,
        stage_bgr=stage_bgr,
        warped_face=warped_face,
        canvas_size=canvas_size,
        square_size=S,
        center=C,
    )


def _slice_rotated_roi(
    arr: np.ndarray,
    rot_code: Optional[int],
    y1: int,
    y2: int,
    x1: int,
    x2: int,
) -> np.ndarray:
    """等价于 cv2.rotate(arr, rot_code)[y1:y2, x1:x2]，仅对目标 ROI 切片后再旋转以减少内存拷贝"""
    if rot_code is None:
        return arr[y1:y2, x1:x2]
    h, w = arr.shape[:2]
    if rot_code == cv2.ROTATE_90_CLOCKWISE:
        return cv2.rotate(arr[h - x2:h - x1, y1:y2], cv2.ROTATE_90_CLOCKWISE)
    if rot_code == cv2.ROTATE_180:
        return cv2.rotate(arr[h - y2:h - y1, w - x2:w - x1], cv2.ROTATE_180)
    if rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
        return cv2.rotate(arr[x1:x2, w - y2:w - y1], cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported rot_code: {rot_code}")


def segment_discard_rivers(
    stage_bgr: np.ndarray,
    compass_quad: Optional[np.ndarray] = None,
    tile_bg_mask: Optional[np.ndarray] = None,
    warp_ctx: Optional[_TableWarpContext] = None,
) -> Tuple[Optional[np.ndarray], Dict[str, List[dict]]]:
    """
    基于桌央记分盘单应性变换，将四家牌河统一旋转到正下方标准视角并逐张切分。
    返回 (compass_quad_stage, {seat: [tile_dict, ...]})。
    """
    sh, sw = stage_bgr.shape[:2]
    if warp_ctx is not None:
        compass_quad = warp_ctx.compass_quad
    else:
        if compass_quad is None:
            compass_quad = detect_table_compass(stage_bgr, tile_bg_mask)
        if compass_quad is None:
            return None, {}
        warp_ctx = _build_table_warp_context(
            stage_bgr,
            compass_quad,
            tile_face_mask=tile_bg_mask,
            canvas_size=1800,
        )
        if warp_ctx is None:
            return compass_quad, {}

    S = 360.0
    C = 900.0
    CANVAS = 1800
    pad = (warp_ctx.canvas_size - CANVAS) // 2
    H_inv = warp_ctx.H_inv
    raw_warped_face = warp_ctx.warped_face
    if raw_warped_face is None:
        face_mask = tile_bg_mask if tile_bg_mask is not None else _build_river_tile_face_mask(stage_bgr)
        raw_warped_face = cv2.warpPerspective(
            face_mask, warp_ctx.H_mat, (warp_ctx.canvas_size, warp_ctx.canvas_size), flags=cv2.INTER_NEAREST
        )
    w_tile = raw_warped_face[pad:pad + CANVAS, pad:pad + CANVAS] if pad > 0 else raw_warped_face
    max_river_hole_area = int(round(0.12 * S * S))
    morph_k5 = np.ones((5, 5), dtype=np.uint8)

    seat_configs = [
        ("self",   None,                          "bottom", 0.181),
        ("right",  cv2.ROTATE_90_CLOCKWISE,       "left",   0.181),
        ("across", cv2.ROTATE_180,                "top",    0.180),
        ("left",   cv2.ROTATE_90_COUNTERCLOCKWISE, "right",  0.181),
    ]

    rivers_raw: Dict[str, List[dict]] = {seat: [] for seat in RIVER_SEAT_ORDER}

    x_zone1 = int(round(C - 0.66 * S))
    x_zone2 = int(round(C + 1.40 * S))
    slot0_a = int(round(C - 0.55 * S))
    slot0_b = int(round(C - 0.35 * S))
    y_scan_a = int(round(C + 0.52 * S))
    y_scan_b = int(round(C + 0.72 * S))
    y_roi1 = max(0, int(round(C + 0.45 * S)))
    y_roi_end = min(CANVAS, int(round(C + 1.62 * S)))

    for seat, rot_code, south_edge, tw_ratio in seat_configs:
        w_raw_t_roi = _slice_rotated_roi(w_tile, rot_code, y_roi1, y_roi_end, x_zone1, x_zone2)
        if cv2.countNonZero(w_raw_t_roi) == 0:
            continue
        w_msk_roi = cv2.morphologyEx(w_raw_t_roi, cv2.MORPH_CLOSE, morph_k5)
        # 限制最大填洞面积 (~2.5 张牌)，防止桌面闭合反光线围成的整块桌布背景被误填成虚假第 3 排牌河
        w_msk_roi = _fill_interior_holes(w_msk_roi, max_hole_area=max_river_hole_area)
        w_msk_roi = cv2.morphologyEx(w_msk_roi, cv2.MORPH_OPEN, morph_k5)

        # 定位第 0 排起始 y（先判空，无河牌的座位直接跳过，避免无意义的 BGR ROI 透视变换与灰度转换）
        slot0_row_occ = (
            w_msk_roi[y_scan_a - y_roi1:y_scan_b - y_roi1, slot0_a - x_zone1:slot0_b - x_zone1] > 0
        ).mean(axis=1)
        hit_y = np.where(slot0_row_occ >= 0.30)[0]
        if len(hit_y) == 0:
            continue

        tw_nom = tw_ratio * S
        th_nom = 0.252 * S

        ry_cur = y_scan_a + int(hit_y[0])
        x_row0_start: Optional[int] = None
        prev_seam_line: Optional[Tuple[float, float, float]] = None

        for r_idx in range(3):
            if r_idx > 0:
                # 仅当上一排满 6 张（或含横置立直牌 >= 5 张）时才继续探测下一排
                prev_row_tiles = [t for t in rivers_raw[seat] if t["row"] == r_idx - 1]
                prev_has_riichi = any(t["is_riichi"] for t in prev_row_tiles)
                if len(prev_row_tiles) < (5 if prev_has_riichi else 6):
                    break

                # 在上一排底边下方寻找第 r_idx 排起始 y
                sx_a = max(x_zone1, x_row0_start if x_row0_start is not None else slot0_a)
                sx_b = min(x_zone2, sx_a + int(round(0.20 * S)))
                if prev_seam_line is not None:
                    sm_p, y0_p, x0_p = prev_seam_line
                    sx_mid = 0.5 * float(sx_a + sx_b)
                    search_ya = max(ry_cur + int(0.18 * S), int(round(y0_p + sm_p * (sx_mid - x0_p))))
                else:
                    search_ya = max(ry_cur + int(0.18 * S), ry_prev_bot)
                search_yb = min(y_roi_end, CANVAS - int(0.20 * S), search_ya + int(0.14 * S))
                if search_yb <= search_ya or sx_b <= sx_a:
                    break
                occ_next = (
                    w_msk_roi[search_ya - y_roi1:search_yb - y_roi1, sx_a - x_zone1:sx_b - x_zone1] > 0
                ).mean(axis=1)
                hits_next = np.where(occ_next >= 0.30)[0]
                if len(hits_next) == 0:
                    break
                ry_cand = search_ya + int(hits_next[0])
                # 确认左侧第 0 张位置确实存在实体白底牌块（同时校验填洞前原始白底掩码，防止误入桌布/头像/按钮）
                check_h = min(y_roi_end, ry_cand + int(round(0.20 * S)))
                if (
                    check_h <= ry_cand
                    or float((w_msk_roi[ry_cand - y_roi1:check_h - y_roi1, sx_a - x_zone1:sx_b - x_zone1] > 0).mean()) < 0.35
                    or float((w_raw_t_roi[ry_cand - y_roi1:check_h - y_roi1, sx_a - x_zone1:sx_b - x_zone1] > 0).mean()) < 0.25
                ):
                    break
                ry_cur = ry_cand

            # 按需仅对当前有效排执行 INTER_CUBIC 局部透视变换（保留完整三次插值锐度，跳过空排与无用区域）
            x_row_max = min(x_zone2, int(round(C + 0.92 * S))) if r_idx < 2 else x_zone2
            row_w = x_row_max - x_zone1
            extra_top_shift = int(round(0.08 * S)) if (r_idx == 0 and south_edge == "top") else 0
            extra_bot_margin = int(round(0.04 * S)) if r_idx == 2 else 0
            y_band1 = max(y_roi1, ry_cur - int(round(0.06 * S)))
            y_band2 = min(y_roi_end, ry_cur + extra_top_shift + int(round(0.295 * S)) + extra_bot_margin)
            if y_band2 <= y_band1 or row_w <= 0:
                break
            w_img_band = warp_ctx.warp_bgr_rotated_roi(
                rot_code, y_band1, y_band2, x_zone1, x_row_max, pad=pad, flags=cv2.INTER_CUBIC
            )
            w_gray_band = cv2.cvtColor(w_img_band, cv2.COLOR_BGR2GRAY).astype(np.float32)

            # 对家(across)第0排顶边在原画面为南侧(+y)，先剥离顶边露出的3D牌身立面再搜索排间暗缝
            if r_idx == 0 and south_edge == "top":
                fv_ya = min(y_band2 - 2, ry_cur + int(round(0.08 * S)))
                fv_yb = min(y_band2 - 1, ry_cur + int(round(0.18 * S)))
                if fv_yb > fv_ya:
                    fv_top = _percentile_1d_fast(
                        w_gray_band[fv_ya - y_band1:fv_yb - y_band1, slot0_a - x_zone1:slot0_b - x_zone1],
                        85.0,
                    )
                    top_lim = min(y_band2 - 2, ry_cur + int(round(0.08 * S)))
                    if top_lim > ry_cur:
                        top_p85 = _percentile_rows_fast(
                            w_gray_band[ry_cur - y_band1:top_lim - y_band1, slot0_a - x_zone1:slot0_b - x_zone1],
                            85.0,
                        )
                        ok_top = top_p85 >= fv_top * 0.90
                        ry_cur += int(np.argmax(ok_top)) if np.any(ok_top) else (top_lim - ry_cur)

            # 确定本排底边 ry2：默认约 0.285*S，若下方存在紧邻下一排则在 [0.195*S, 0.285*S] 找水平/微倾暗缝谷底
            ry_max = min(y_band2, ry_cur + int(round(0.295 * S)))
            seam_ya = ry_cur + int(round(0.21 * S))
            seam_yb = min(ry_max, ry_cur + int(round(0.288 * S)))
            ry2 = ry_max
            cur_seam_line: Optional[Tuple[float, float, float]] = None
            if seam_yb > seam_ya + 4:
                x_check_a = max(x_zone1, x_row0_start if x_row0_start is not None else slot0_a)
                x_check_b = min(x_row_max, x_check_a + int(round(0.95 * S)))
                row_fill_seam = (
                    w_msk_roi[seam_ya - y_roi1:seam_yb - y_roi1, x_check_a - x_zone1:x_check_b - x_zone1] > 0
                ).mean(axis=1)
                min_idx = int(np.argmin(row_fill_seam))
                if float(row_fill_seam[min_idx]) < 0.38:
                    ry2 = seam_ya + min_idx + 1
                else:
                    # 掩码上下排连在一起时，按单牌切片采样暗缝谷底并拟合微倾直线，防止斜视角下左右牌上下互侵
                    seam_g_ya = ry_cur + int(round(0.195 * S))
                    seam_g_yb = min(ry_max, ry_cur + int(round(0.285 * S)))
                    if seam_g_yb > seam_g_ya + 2:
                        row_p85_seam = _percentile_rows_fast(
                            w_gray_band[seam_g_ya - y_band1:seam_g_yb - y_band1, x_check_a - x_zone1:x_check_b - x_zone1],
                            85.0,
                        )
                        ry2 = seam_g_ya + int(np.argmin(row_p85_seam)) + 1
                        s_pts_x: List[float] = []
                        s_pts_y: List[float] = []
                        for k_sl in range(6):
                            sl_a = int(round(x_check_a + k_sl * tw_nom))
                            sl_b = min(x_row_max, int(round(x_check_a + (k_sl + 1) * tw_nom)))
                            if sl_b - sl_a < 16:
                                break
                            if float((w_msk_roi[seam_g_ya - y_roi1:seam_g_yb - y_roi1, sl_a - x_zone1:sl_b - x_zone1] > 0).mean()) >= 0.50:
                                sl_p85 = _percentile_rows_fast(
                                    w_gray_band[seam_g_ya - y_band1:seam_g_yb - y_band1, sl_a - x_zone1:sl_b - x_zone1],
                                    85.0,
                                )
                                s_pts_x.append(0.5 * float(sl_a + sl_b))
                                s_pts_y.append(float(seam_g_ya + int(np.argmin(sl_p85)) + 1))
                        if len(s_pts_x) >= 3:
                            s_pts = np.stack([s_pts_x, s_pts_y], axis=1).reshape(-1, 1, 2).astype(np.float32)
                            vx_s, vy_s, x0_s, y0_s = cv2.fitLine(s_pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
                            if abs(float(vx_s)) > 1e-4:
                                sm_s = float(np.clip(float(vy_s) / float(vx_s), -0.06, 0.06))
                                if abs(sm_s) * 5.0 * tw_nom >= 4.0:
                                    y_at_ca = float(y0_s) + sm_s * (float(x_check_a) - float(x0_s))
                                    cur_seam_line = (sm_s, y_at_ca, float(x_check_a))
                                    ry2 = min(ry_max, max(ry2, int(round(y_at_ca + sm_s * max(0.0, 5.5 * tw_nom)))))

            if ry2 - ry_cur < int(0.14 * S):
                break

            row_msk = w_msk_roi[ry_cur - y_roi1:ry2 - y_roi1, :row_w] > 0
            row_gray = w_gray_band[ry_cur - y_band1:ry2 - y_band1, :]
            col_fill = row_msk.mean(axis=0)

            # 寻找本排最左侧起点 x_start（第 0 排在初始左侧槽位附近搜索，第 1+ 排约束在 x_row0_start 附近）
            if r_idx > 0 and x_row0_start is not None:
                init_rel_a = max(0, x_row0_start - int(round(0.025 * S)) - x_zone1)
                init_rel_b = min(row_msk.shape[1], x_row0_start + int(round(0.10 * S)) - x_zone1)
            else:
                init_rel_a = max(0, int(round(C - 0.65 * S)) - x_zone1)
                init_rel_b = min(row_msk.shape[1], int(round(C - 0.35 * S)) - x_zone1)
            start_hits = np.where(col_fill[init_rel_a:init_rel_b] >= 0.35)[0]
            if len(start_hits) == 0:
                break
            rel_start = init_rel_a + int(start_hits[0])
            x_start = x_zone1 + rel_start
            if r_idx == 0:
                x_row0_start = x_start

            # 从 x_start 向右连续追踪，遇到 > 0.08*S 空隙即止，严禁跨越空隙吞入 UI 元素
            max_span = 6.55 * tw_nom if r_idx < 2 else float(x_zone2 - x_start)
            rel_limit = min(row_msk.shape[1], int(round(rel_start + max_span)))
            stop_gap = int(round(0.08 * S))
            rel_end = rel_start
            gap_run = 0
            for rx in range(rel_start, rel_limit):
                if col_fill[rx] >= 0.32:
                    rel_end = rx + 1
                    gap_run = 0
                else:
                    gap_run += 1
                    if gap_run > stop_gap:
                        break
            x_end = x_zone1 + rel_end
            if x_end - x_start < int(round(0.48 * tw_nom)):
                break

            # 剥离左右两家首/尾牌在原图南侧(+y)突出的 3D 牌身立面（仅对首/尾窄带转 HSV，自家/对家零开销）
            if south_edge == "left":
                ref_a = max(0, rel_start + int(round(0.06 * S)))
                ref_b = min(row_w, rel_start + int(round(0.16 * S)))
                trim_lim = min(rel_end - int(round(0.45 * tw_nom)), rel_start + int(round(0.08 * S)))
                if ref_b > ref_a:
                    strip_a = rel_start
                    strip_b = max(ref_b, trim_lim)
                    if strip_b > strip_a:
                        w_hsv_strip = cv2.cvtColor(
                            w_img_band[ry_cur - y_band1:ry2 - y_band1, strip_a:strip_b],
                            cv2.COLOR_BGR2HSV,
                        )
                        v_strip = w_hsv_strip[:, :, 2]
                        s_strip = w_hsv_strip[:, :, 1]
                        ra_s, rb_s = ref_a - strip_a, ref_b - strip_a
                        ref_vals = v_strip[:, ra_s:rb_s][s_strip[:, ra_s:rb_s] < 74]
                        if ref_vals.size >= 12:
                            ng_vals = ref_vals[ref_vals < 246]
                            use_vals = ng_vals if ng_vals.size >= max(8, int(ref_vals.size * 0.25)) else ref_vals
                            fv0 = _percentile_1d_fast(use_vals, 85.0)
                            if trim_lim > rel_start:
                                col_p80 = _percentile_rows_fast(
                                    np.ascontiguousarray(v_strip[:, :trim_lim - strip_a].T),
                                    80.0,
                                )
                                ok_cols = col_p80 >= fv0 * 0.90
                                rel_start += int(np.argmax(ok_cols)) if np.any(ok_cols) else (trim_lim - rel_start)
                            x_start = x_zone1 + rel_start
                            if r_idx == 0:
                                x_row0_start = x_start
            elif south_edge == "right":
                ref_a = max(0, rel_end - int(round(0.16 * S)))
                ref_b = min(row_w, rel_end - int(round(0.06 * S)))
                trim_lim = max(rel_start + int(round(0.45 * tw_nom)), rel_end - int(round(0.08 * S)))
                if ref_b > ref_a:
                    strip_a = min(ref_a, trim_lim)
                    strip_b = rel_end
                    if strip_b > strip_a:
                        w_hsv_strip = cv2.cvtColor(
                            w_img_band[ry_cur - y_band1:ry2 - y_band1, strip_a:strip_b],
                            cv2.COLOR_BGR2HSV,
                        )
                        v_strip = w_hsv_strip[:, :, 2]
                        s_strip = w_hsv_strip[:, :, 1]
                        ra_s, rb_s = ref_a - strip_a, ref_b - strip_a
                        ref_vals = v_strip[:, ra_s:rb_s][s_strip[:, ra_s:rb_s] < 74]
                        if ref_vals.size >= 12:
                            ng_vals = ref_vals[ref_vals < 246]
                            use_vals = ng_vals if ng_vals.size >= max(8, int(ref_vals.size * 0.25)) else ref_vals
                            fvn = _percentile_1d_fast(use_vals, 85.0)
                            if rel_end > trim_lim:
                                col_p80 = _percentile_rows_fast(
                                    np.ascontiguousarray(
                                        v_strip[:, trim_lim - strip_a:rel_end - strip_a][:, ::-1].T
                                    ),
                                    80.0,
                                )
                                ok_cols = col_p80 >= fvn * 0.90
                                rel_end -= int(np.argmax(ok_cols)) if np.any(ok_cols) else (rel_end - trim_lim)
                            x_end = x_zone1 + rel_end

            if x_end - x_start < int(round(0.48 * tw_nom)):
                break

            # 计算垂直拼缝信号与每列顶边/高度（用于精确定位切分边界与横置立直牌）
            rh = ry2 - ry_cur
            col_has = row_msk.any(axis=0)
            col_top = np.where(col_has, np.argmax(row_msk, axis=0), rh).astype(np.float32)
            col_bot = np.where(col_has, rh - np.argmax(row_msk[::-1, :], axis=0), 0).astype(np.float32)
            col_h = np.maximum(0.0, col_bot - col_top)

            seam_sig = _compute_vertical_seam_signal(
                row_gray,
                col_top,
                col_bot,
                min_col_h=th_nom * 0.45,
                margin_end_frac=0.13,
                default_margin=235.0,
                col_valid=col_has,
                step_weight=3.0,
            )

            riichi_iv = _detect_riichi_tile_interval(
                x_start, x_end, tw_nom, th_nom, col_top, col_h, x_zone1,
                w_img_row=w_img_band[ry_cur - y_band1:ry2 - y_band1, :],
                row_msk_full=row_msk,
                seam_sig=seam_sig,
            )
            intervals: List[Tuple[int, int, bool]] = []
            if riichi_iv is not None:
                rx_a, rx_b = riichi_iv
                if rx_a - x_start >= int(tw_nom * 0.48):
                    intervals.extend(_split_river_upright_span(x_start, rx_a, tw_nom, seam_sig, x_zone1))
                intervals.append((rx_a, rx_b, True))
                if x_end - rx_b >= int(tw_nom * 0.48):
                    intervals.extend(_split_river_upright_span(rx_b, x_end, tw_nom, seam_sig, x_zone1))
                if r_idx < 2 and len(intervals) > 6:
                    intervals = intervals[:6]
            else:
                intervals = _split_river_upright_span(
                    x_start, x_end, tw_nom, seam_sig, x_zone1,
                    max_tiles=(6 if r_idx < 2 else None),
                )

            # 先测量本排直立牌的上下边界（若存在倾斜排间暗缝则按每张牌横向中心计算局部顶/底界）
            upright_ys: List[Tuple[int, int]] = []
            tile_ys: List[Tuple[int, int]] = []
            has_tilted_seam = (prev_seam_line is not None) or (cur_seam_line is not None)
            for tx1, tx2, is_riichi in intervals:
                tx_ctr = 0.5 * float(tx1 + tx2)
                loc_ry1 = ry_cur
                if prev_seam_line is not None:
                    sm_p, y0_p, x0_p = prev_seam_line
                    loc_ry1 = max(y_roi1, min(ry2 - 14, int(round(y0_p + sm_p * (tx_ctr - x0_p)))))
                loc_ry2 = ry2
                if cur_seam_line is not None:
                    sm_c, y0_c, x0_c = cur_seam_line
                    loc_ry2 = min(y_roi_end, max(loc_ry1 + 14, int(round(y0_c + sm_c * (tx_ctr - x0_c)))))

                tw_slice = max(1, tx2 - tx1)
                mc1 = tx1 + int(tw_slice * 0.20)
                mc2 = max(mc1 + 1, tx2 - int(tw_slice * 0.20))
                inner_msk = w_msk_roi[loc_ry1 - y_roi1:loc_ry2 - y_roi1, mc1 - x_zone1:mc2 - x_zone1] > 0
                valid_cols = np.where(inner_msk.sum(axis=0) >= th_nom * 0.35)[0]
                if len(valid_cols) > 0:
                    tops = np.argmax(inner_msk[:, valid_cols], axis=0)
                    bots = (loc_ry2 - loc_ry1) - np.argmax(inner_msk[::-1, valid_cols], axis=0)
                    ty1_i = loc_ry1 + int(np.median(tops))
                    ty2_i = loc_ry1 + int(np.median(bots))
                else:
                    ty1_i, ty2_i = loc_ry1, loc_ry2
                tile_ys.append((ty1_i, ty2_i))
                if not is_riichi and (ty2_i - ty1_i) >= th_nom * 0.72:
                    upright_ys.append((ty1_i, ty2_i))

            if upright_ys:
                row_ty1 = int(np.median([p[0] for p in upright_ys]))
                row_ty2 = int(np.median([p[1] for p in upright_ys]))
            else:
                row_ty1, row_ty2 = ry_cur, ry2

            for idx_in_row, ((tx1, tx2, is_riichi), (ty1, ty2)) in enumerate(zip(intervals, tile_ys)):
                if (not has_tilted_seam) and (not is_riichi) and (
                    (ty2 - ty1) < (row_ty2 - row_ty1) * 0.84
                    or (ty2 - ty1) > (row_ty2 - row_ty1) * 1.12
                ):
                    ty1, ty2 = row_ty1, row_ty2

                if ty2 - ty1 < 12 or tx2 - tx1 < 10:
                    continue

                if y_band1 <= ty1 < ty2 <= y_band2 and x_zone1 <= tx1 < tx2 <= x_row_max:
                    raw_crop = w_img_band[ty1 - y_band1:ty2 - y_band1, tx1 - x_zone1:tx2 - x_zone1]
                else:
                    raw_crop = warp_ctx.warp_bgr_rotated_roi(
                        rot_code, ty1, ty2, tx1, tx2, pad=pad, flags=cv2.INTER_CUBIC
                    )
                clean_crop, face_v = _trim_discard_tile_face(raw_crop, south_edge=south_edge)
                if is_riichi:
                    clean_crop = cv2.rotate(clean_crop, cv2.ROTATE_90_CLOCKWISE)

                quad_stage, bbox_stage = _project_warped_rect_to_stage(
                    tx1, ty1, tx2, ty2, rot_code, CANVAS, H_inv, sw, sh, pad=pad
                )

                rivers_raw[seat].append(
                    {
                        "crop_bgr": clean_crop,
                        "face_v": face_v,
                        "quad_stage": quad_stage,
                        "bbox_stage": bbox_stage,
                        "row": r_idx,
                        "index_in_row": idx_in_row,
                        "is_riichi": is_riichi,
                    }
                )

            ry_prev_bot = ry2
            prev_seam_line = cur_seam_line

    return compass_quad, rivers_raw


def _build_tile_back_mask(
    stage_bgr: np.ndarray,
    hsv: Optional[np.ndarray] = None,
) -> np.ndarray:
    """构建雀魂青绿色牌背二值掩码（用于暗杠两端扣放牌检测），排除蓝色桌布底色"""
    if hsv is None:
        hsv = cv2.cvtColor(stage_bgr, cv2.COLOR_BGR2HSV)
    out = cv2.inRange(hsv, (52, 24, 95), (92, 115, 225))
    pts = cv2.findNonZero(out)
    if pts is None:
        return out
    xy = pts.reshape(-1, 2)
    xs = xy[:, 0]
    ys = xy[:, 1]
    px = stage_bgr[ys, xs]
    b = px[:, 0].astype(np.int16)
    g = px[:, 1].astype(np.int16)
    r = px[:, 2].astype(np.int16)
    drop = ~(((g - r) > 6) & ((b - g) <= 12))
    if np.any(drop):
        out[ys[drop], xs[drop]] = 0
    return out


def _track_meld_columns(
    seg_comb: np.ndarray,
    y_base_off: int,
    max_v_gap: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    向量化前缀和副露逐列底座向上连通追踪，返回 (col_top_raw, col_bot_raw, col_has)。
    与逐列向下找底再向上追踪至 > max_v_gap 空隙止的循环数学上 100% 位精确等价。
    """
    h_roi, rw_seg = seg_comb.shape[:2]
    col_top_raw = np.full(rw_seg, float(h_roi), dtype=np.float32)
    col_bot_raw = np.zeros(rw_seg, dtype=np.float32)
    if rw_seg == 0 or h_roi == 0 or y_base_off >= h_roi:
        return col_top_raw, col_bot_raw, np.zeros(rw_seg, dtype=bool)

    base_slice = seg_comb[y_base_off:, :]
    col_has = base_slice.any(axis=0)
    if not np.any(col_has):
        return col_top_raw, col_bot_raw, col_has

    bot_v = h_roi - np.argmax(base_slice[::-1, :], axis=0)
    win = int(max_v_gap) + 1
    first_true = np.argmax(seg_comb, axis=0)
    if h_roi > win:
        cs = np.empty((h_roi + 1, rw_seg), dtype=np.int32)
        cs[0, :] = 0
        np.cumsum(seg_comb, axis=0, dtype=np.int32, out=cs[1:, :])
        zero_win = (cs[win:, :] - cs[:-win, :]) == 0
        rows = np.arange(h_roi - win + 1, dtype=np.intp)[:, None]
        is_break = zero_win & (rows < (bot_v[None, :] - win))
        has_break = is_break.any(axis=0)
        n_rows = is_break.shape[0]
        max_break_r = (n_rows - 1) - np.argmax(is_break[::-1, :], axis=0)
        top_v = np.where(has_break, max_break_r + win, first_true)
    else:
        top_v = first_true

    col_top_raw = np.where(col_has, top_v, h_roi).astype(np.float32)
    col_bot_raw = np.where(col_has, bot_v, 0).astype(np.float32)
    return col_top_raw, col_bot_raw, col_has


def _medfilt1d(arr: np.ndarray, valid: np.ndarray, k: int = 7) -> np.ndarray:
    """向量化带有效掩码的一维中值滤波（与逐元素 np.median 循环 100% 位精确等价）。"""
    out_a = arr.copy()
    n = arr.size
    if n == 0:
        return out_a
    half = int(k) // 2
    win_len = 2 * half + 1
    vals = np.where(valid, arr.astype(np.float64), np.nan)
    padded = np.pad(vals, (half, half), mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, win_len)
    sorted_w = np.sort(windows, axis=1)
    cnt = np.count_nonzero(~np.isnan(sorted_w), axis=1)
    idx = np.nonzero(cnt > 0)[0]
    if idx.size > 0:
        c = cnt[idx]
        mid_lo = (c - 1) // 2
        mid_hi = c // 2
        med = 0.5 * (sorted_w[idx, mid_lo] + sorted_w[idx, mid_hi])
        out_a[idx] = med.astype(out_a.dtype)
    return out_a


def _adjust_meld_run_3d_sidewall(
    merged_runs: List[Tuple[str, int, int]], w_img_roi: np.ndarray,
    col_top: np.ndarray, valid_cols: np.ndarray, rel_start: int,
    y_up_top_rel: float, roi_h: int, min_run: int, square_size: float,
) -> None:
    """处理下家/上家斜视角下直立牌 3D 暗色侧壁悬垂遮挡横置牌造成的 H/U 交界偏移（原地更新 merged_runs）。"""
    v_img = cv2.cvtColor(w_img_roi, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    max_shift = max(8, int(round(0.08 * square_size)))
    for idx in range(len(merged_runs) - 1):
        l1, a1, b1 = merged_runs[idx]
        l2, a2, b2 = merged_runs[idx + 1]
        if abs(a2 - b1) > 6 or not ((l1 == "H" and l2 == "U") or (l1 == "U" and l2 == "H")):
            continue
        is_hu = (l1 == "H")
        ua, ub = (a2, b2) if is_hu else (a1, b1)
        u_tops = col_top[ua:ub][valid_cols[ua:ub]]
        y_ov1 = max(0, int(round(float(np.median(u_tops)) if u_tops.size else y_up_top_rel)) + 2)
        y_ov2 = min(roi_h, y_ov1 + max(8, int(round(0.045 * square_size))))
        if y_ov2 <= y_ov1 + 2:
            continue
        uw = ub - ua
        if is_hu:
            ref_slice = v_img[y_ov1:y_ov2, rel_start + ua + max(4, uw // 3):rel_start + ub - max(2, uw // 8)]
        else:
            ref_slice = v_img[y_ov1:y_ov2, rel_start + ua + max(2, uw // 8):rel_start + ub - max(4, uw // 3)]
        if ref_slice.size == 0:
            continue
        ref_v = float(np.percentile(ref_slice, 80))
        lim = min(max_shift, max(0, uw - min_run))
        shift = 0
        while shift < lim:
            col_idx = (rel_start + ua + shift) if is_hu else (rel_start + ub - 1 - shift)
            if float(np.percentile(v_img[y_ov1:y_ov2, col_idx], 80)) >= ref_v * 0.90:
                break
            shift += 1
        if shift > 0:
            if is_hu:
                merged_runs[idx] = ("H", a1, a2 + shift)
                merged_runs[idx + 1] = ("U", a2 + shift, b2)
            else:
                merged_runs[idx] = ("U", a1, b1 - shift)
                merged_runs[idx + 1] = ("H", b1 - shift, b2)


def _extract_meld_slot_y_bounds(
    tx1: int, tx2: int, x_origin_abs: int, rw_seg: int,
    col_top: np.ndarray, col_bot: np.ndarray, valid_cols: np.ndarray,
    ya: int, yb: int, default_top: int, default_bot: int, top_percentile: Optional[float] = None,
) -> Tuple[int, int]:
    """根据副露单槽位水平区间提取其在旋转画布中的垂直上下界 (ty1, ty2)。"""
    ca = max(0, tx1 - x_origin_abs + 2)
    cb = min(rw_seg, tx2 - x_origin_abs - 2)
    if cb <= ca:
        ca, cb = max(0, tx1 - x_origin_abs), min(rw_seg, tx2 - x_origin_abs)
    tops_sub = col_top[ca:cb][valid_cols[ca:cb]]
    bots_sub = col_bot[ca:cb][valid_cols[ca:cb]]
    if tops_sub.size:
        top_val = float(np.percentile(tops_sub, top_percentile)) if top_percentile is not None else float(np.median(tops_sub))
        ty1 = max(ya, ya + int(round(top_val)))
    else:
        ty1 = default_top
    ty2 = min(yb, ya + int(round(float(np.median(bots_sub))))) if bots_sub.size else default_bot
    return ty1, ty2


def _make_meld_tile_info(
    crop_bgr: Optional[np.ndarray], quad_stage: Tuple[Tuple[int, int], ...],
    bbox_stage: Tuple[int, int, int, int], *,
    is_called: bool = False, is_kakan_added: bool = False, is_face_down: bool = False,
) -> Dict[str, object]:
    return {
        "crop_bgr": crop_bgr, "quad_stage": quad_stage, "bbox_stage": bbox_stage,
        "is_called": is_called, "is_kakan_added": is_kakan_added, "is_face_down": is_face_down,
    }


def segment_player_melds(
    stage_bgr: np.ndarray,
    compass_quad: Optional[np.ndarray] = None,
    hand_bboxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    tile_face_mask: Optional[np.ndarray] = None,
    warp_ctx: Optional[_TableWarpContext] = None,
    stage_hsv: Optional[np.ndarray] = None,
) -> Dict[str, List[Dict[str, object]]]:
    """
    利用桌央场风记分盘单应性校正，在四家各自正交坐标系下检测并切分副露槽位。
    返回 {seat: [slot_dict, ...]}，每个 slot 含 kind('upright'|'sideways'|'stacked'|'back') 及正交排序后的牌片。
    """
    melds_raw: Dict[str, List[Dict[str, object]]] = {s: [] for s in RIVER_SEAT_ORDER}
    if warp_ctx is not None:
        compass_quad = warp_ctx.compass_quad
    else:
        if compass_quad is None:
            compass_quad = detect_table_compass(stage_bgr)
        if compass_quad is None:
            return melds_raw
        warp_ctx = _build_table_warp_context(
            stage_bgr,
            compass_quad,
            tile_face_mask=tile_face_mask,
            canvas_size=2400,
        )
        if warp_ctx is None:
            return melds_raw

    sh, sw = stage_bgr.shape[:2]
    S = warp_ctx.square_size
    C = warp_ctx.center
    CANVAS = warp_ctx.canvas_size
    H_mat = warp_ctx.H_mat
    H_inv = warp_ctx.H_inv

    # 预先计算下部手牌立牌区域的擦除多边形，按座位局部裁剪后再擦除（免除 5.76MB 整图拷贝与 2400x2400 牌背变换）
    if hand_bboxes is None:
        hand_bboxes = [bbox for bbox, _ in segment_bottom_hand_tiles(stage_bgr, stage_hsv=stage_hsv)]
    raw_warped_face = warp_ctx.warped_face
    if raw_warped_face is None:
        face_mask = (
            tile_face_mask
            if tile_face_mask is not None
            else _build_river_tile_face_mask(stage_bgr, hsv=stage_hsv)
        )
        raw_warped_face = cv2.warpPerspective(
            face_mask, H_mat, (CANVAS, CANVAS), flags=cv2.INTER_NEAREST
        )

    hand_stage_rects: List[Tuple[int, int, int, int]] = []
    hand_polys_unrot: List[np.ndarray] = []
    for hx1, hy1, hx2, hy2 in hand_bboxes:
        px1 = max(0, int(hx1) - 4)
        py1 = max(0, int(hy1) - 4)
        px2 = min(sw, int(hx2) + 4)
        py2 = min(sh, int(hy2) + 4)
        if px2 > px1 and py2 > py1:
            hand_stage_rects.append((px1, py1, px2, py2))
            box_pts = np.array(
                [[px1, py1], [px2, py1], [px2, py2], [px1, py2]],
                dtype=np.float32,
            ).reshape(1, 4, 2)
            poly_w = cv2.perspectiveTransform(box_pts, H_mat).reshape(4, 2)
            hand_polys_unrot.append(poly_w)

    use_lazy_stage_back = (sh * sw) <= 700_000
    stage_back_mask: Optional[np.ndarray] = None

    seat_cfgs = {
        "self":   {"rot": None,                          "south": "bottom", "y_base": (2.00, 2.48), "y_kakan": 1.78, "x_anchor": (1.90, 2.38), "x_min": 0.25, "tw_up": 0.194 * S, "tw_side": 0.264 * S},
        "right":  {"rot": cv2.ROTATE_90_CLOCKWISE,       "south": "left",   "y_base": (1.90, 2.35), "y_kakan": 1.68, "x_anchor": (1.76, 2.12), "x_min": 0.10, "tw_up": 0.180 * S, "tw_side": 0.236 * S},
        "across": {"rot": cv2.ROTATE_180,                "south": "top",    "y_base": (1.68, 2.12), "y_kakan": 1.48, "x_anchor": (1.76, 2.10), "x_min": 0.10, "tw_up": 0.170 * S, "tw_side": 0.232 * S},
        "left":   {"rot": cv2.ROTATE_90_COUNTERCLOCKWISE, "south": "right",  "y_base": (2.10, 2.66), "y_kakan": 1.88, "x_anchor": (1.76, 2.25), "x_min": 0.10, "tw_up": 0.202 * S, "tw_side": 0.265 * S},
    }

    def _project_rect(tx1: int, ty1: int, tx2: int, ty2: int, rot_code: Optional[int]) -> Tuple[Tuple[Tuple[int, int], ...], Tuple[int, int, int, int]]:
        return _project_warped_rect_to_stage(tx1, ty1, tx2, ty2, rot_code, CANVAS, H_inv, sw, sh)

    morph_k3 = np.ones((3, 3), dtype=np.uint8)
    morph_k75 = np.ones((7, 5), dtype=np.uint8)

    for seat in RIVER_SEAT_ORDER:
        cfg = seat_cfgs[seat]
        rot_code = cfg["rot"]
        south_edge = str(cfg["south"])

        ya = max(0, int(round(C + cfg["y_kakan"] * S)))
        yb = min(CANVAS, int(round(C + cfg["y_base"][1] * S)))
        y_base_a = max(0, int(round(C + cfg["y_base"][0] * S))) - ya
        xa = max(0, int(round(C + cfg["x_min"] * S)))
        xb = min(CANVAS, int(round(C + cfg["x_anchor"][1] * S)))
        if yb - ya < 30 or xb - xa < 40:
            continue

        w_face_roi = _slice_rotated_roi(raw_warped_face, rot_code, ya, yb, xa, xb)
        local_hand_polys: List[np.ndarray] = []
        if hand_polys_unrot:
            offset_xy = np.array([float(xa), float(ya)], dtype=np.float32)
            for poly_w in hand_polys_unrot:
                poly_r = _forward_rotate_points(poly_w, rot_code, CANVAS)
                if (
                    float(poly_r[:, 0].max()) >= xa
                    and float(poly_r[:, 0].min()) < xb
                    and float(poly_r[:, 1].max()) >= ya
                    and float(poly_r[:, 1].min()) < yb
                ):
                    local_hand_polys.append(np.round(poly_r - offset_xy).astype(np.int32))
            if local_hand_polys:
                if rot_code is None:
                    w_face_roi = w_face_roi.copy()
                for poly_loc in local_hand_polys:
                    cv2.fillConvexPoly(w_face_roi, poly_loc, 0)

        face_roi = cv2.morphologyEx(w_face_roi, cv2.MORPH_OPEN, morph_k3)
        face_roi = cv2.morphologyEx(face_roi, cv2.MORPH_CLOSE, morph_k75)
        face_roi = _fill_interior_holes(face_roi)

        has_face_cols = (face_roi > 0).any(axis=0)
        if not has_face_cols.any():
            continue

        # 仅对存在亮牌面的座位按需计算局部牌背掩码（INTER_NEAREST 与逐像素掩码完全可交换）
        if use_lazy_stage_back:
            if stage_back_mask is None:
                stage_back_mask = _build_tile_back_mask(stage_bgr, hsv=stage_hsv)
                for px1, py1, px2, py2 in hand_stage_rects:
                    stage_back_mask[py1:py2, px1:px2] = 0
            w_back_roi = warp_ctx.warp_rotated_roi(
                stage_back_mask, rot_code, ya, yb, xa, xb, pad=0, flags=cv2.INTER_NEAREST
            )
        else:
            roi_bgr_nn = warp_ctx.warp_rotated_roi(
                stage_bgr, rot_code, ya, yb, xa, xb, pad=0, flags=cv2.INTER_NEAREST
            )
            w_back_roi = _build_tile_back_mask(roi_bgr_nn)
            if local_hand_polys:
                for poly_loc in local_hand_polys:
                    cv2.fillConvexPoly(w_back_roi, poly_loc, 0)

        # 仅保留真正成块的暗杠牌背（宽度 >= 0.13*S 且位于底座高度，剥离 3D 牌身侧面薄绿边），且要求水平上邻近亮牌面
        back_roi_base = np.zeros_like(w_back_roi)
        if cv2.countNonZero(w_back_roi) > 0:
            back_raw = cv2.morphologyEx(w_back_roi, cv2.MORPH_OPEN, morph_k3)
            back_roi = _fill_interior_holes(back_raw)
            y_base_off_b = max(0, y_base_a)
            b_nc, b_lbls, b_stats, _ = cv2.connectedComponentsWithStats(back_roi[y_base_off_b:, :], connectivity=8)
            min_back_w = max(16, int(round(0.13 * S)))
            min_back_h = max(18, int(round(0.16 * S)))
            face_horiz = cv2.dilate(
                (has_face_cols.astype(np.uint8))[None, :] * 255,
                np.ones((1, max(3, int(round(0.24 * S)))), dtype=np.uint8),
            )[0] > 0
            for blbl in range(1, b_nc):
                bbx, bby, bbw, bbh, barea = b_stats[blbl]
                if bbw >= min_back_w and bbh >= min_back_h and barea >= min_back_w * min_back_h * 0.55:
                    sub_f = float((face_roi[y_base_off_b + bby:y_base_off_b + bby + bbh, bbx:bbx + bbw] > 0).mean())
                    sub_raw_b = float((back_raw[y_base_off_b + bby:y_base_off_b + bby + bbh, bbx:bbx + bbw] > 0).mean())
                    if (sub_f < 0.25 or (sub_f < 0.48 and sub_raw_b >= 0.30)) and bool(face_horiz[bbx:bbx + bbw].any()):
                        sub_b = (b_lbls[bby:bby + bbh, bbx:bbx + bbw] == blbl)
                        back_roi_base[y_base_off_b + bby:y_base_off_b + bby + bbh, bbx:bbx + bbw][sub_b] = 255

        comb_roi = (face_roi > 0) | (back_roi_base > 0)
        base_occ = (comb_roi[max(0, y_base_a):, :]).mean(axis=0)

        # 从右侧锚点区间向内追踪最右副露边界
        anch_a = max(0, int(round(C + cfg["x_anchor"][0] * S)) - xa)
        anch_b = min(comb_roi.shape[1], int(round(C + cfg["x_anchor"][1] * S)) - xa)
        if anch_b <= anch_a:
            continue
        anch_hits = np.where(base_occ[anch_a:anch_b] >= 0.25)[0]
        if len(anch_hits) < max(6, int(round(0.08 * S))):
            continue
        # 确认锚点内存在足够连续宽度
        rel_end = anch_a + int(anch_hits[-1]) + 1

        max_gap = int(round(0.12 * S))
        rel_start = rel_end
        gap_run = 0
        for rx in range(rel_end - 1, -1, -1):
            if base_occ[rx] >= 0.22:
                rel_start = rx
                gap_run = 0
            else:
                gap_run += 1
                if gap_run > max_gap:
                    break

        if (rel_end - rel_start) < int(round(0.45 * S)):
            continue

        # 按列从底座向上连通追踪轮廓并用中值滤波消除锯齿（隔离上方头像/牌墙等非副露像素）
        seg_comb = comb_roi[:, rel_start:rel_end]
        rw_seg = rel_end - rel_start
        max_v_gap = max(14, int(round(0.05 * S)))
        y_base_off = max(0, y_base_a)
        col_top_raw, col_bot_raw, col_has = _track_meld_columns(seg_comb, y_base_off, max_v_gap)

        col_top = _medfilt1d(col_top_raw, col_has, k=7)
        col_bot = _medfilt1d(col_bot_raw, col_has, k=7)
        valid_cols = col_has & ((col_bot - col_top) >= 0.10 * S)
        if int(valid_cols.sum()) < int(round(0.35 * S)):
            continue

        y_bot = int(round(float(np.median(col_bot[valid_cols])))) + ya
        # 拟合副露底边 Huber 直线（斜率限幅 ±0.10），消除斜视角下副露排微倾导致的顶/底边漂移
        vc_xs = np.where(valid_cols)[0].astype(np.float32)
        b_slope = 0.0
        b_inter = float(np.median(col_bot[valid_cols]))
        if len(vc_xs) >= 12:
            b_pts = np.stack([vc_xs, col_bot[valid_cols].astype(np.float32)], axis=1).reshape(-1, 1, 2)
            vx_b, vy_b, x0_b, y0_b = cv2.fitLine(b_pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
            if abs(float(vx_b)) > 1e-4:
                b_slope = float(np.clip(float(vy_b) / float(vx_b), -0.10, 0.10))
                b_inter = float(y0_b) - b_slope * float(x0_b)
        xs_all = np.arange(rw_seg, dtype=np.float32)
        base_line = b_slope * xs_all + b_inter
        h_local = base_line - col_top

        non_stacked = valid_cols & (h_local < 0.34 * S)
        top_ref_pool = col_top[non_stacked] if non_stacked.any() else col_top[valid_cols]
        y_up_top_rel = float(np.percentile(top_ref_pool, 20))
        y_up_top = int(round(y_up_top_rel)) + ya
        h_ref_pool = h_local[non_stacked] if non_stacked.any() else h_local[valid_cols]
        h_up_ref = float(np.percentile(h_ref_pool, 80))

        # 逐列标注：'S' 加杠上下叠牌、'H' 横置吃碰杠、'B' 暗杠牌背、'U' 直立牌面、'.' 空隙
        seg_back_col = (back_roi_base[:, rel_start:rel_end] > 0).mean(axis=0) > 0.20
        labels: List[str] = []
        for i in range(rw_seg):
            if not valid_cols[i]:
                labels.append(".")
                continue
            hl = float(h_local[i])
            if hl >= max(0.34 * S, h_up_ref + 0.08 * S):
                labels.append("S")
            elif hl <= h_up_ref - 0.032 * S:
                labels.append("H")
            elif seg_back_col[i]:
                labels.append("B")
            else:
                labels.append("U")

        # 合并连续分段并吸收过窄(<0.08*S)的边界过渡碎段
        runs: List[Tuple[str, int, int]] = []
        cur_lbl = labels[0]
        cur_a = 0
        for i in range(1, len(labels)):
            if labels[i] != cur_lbl:
                runs.append((cur_lbl, cur_a, i))
                cur_lbl = labels[i]
                cur_a = i
        runs.append((cur_lbl, cur_a, len(labels)))

        cleaned_runs: List[Tuple[str, int, int]] = []
        min_run = max(6, int(round(0.08 * S)))
        for lbl, ra, rb in runs:
            if lbl == ".":
                continue
            if (rb - ra) < min_run and cleaned_runs:
                prev_lbl, pa, pb = cleaned_runs[-1]
                if (ra - pb) <= 4:
                    cleaned_runs[-1] = (prev_lbl, pa, rb)
                    continue
            if cleaned_runs and cleaned_runs[-1][0] == lbl and (ra - cleaned_runs[-1][2]) <= 6:
                prev_lbl, pa, _ = cleaned_runs[-1]
                cleaned_runs[-1] = (prev_lbl, pa, rb)
            else:
                cleaned_runs.append((lbl, ra, rb))

        # 吸收末尾或首部紧邻的小碎段
        merged_runs: List[Tuple[str, int, int]] = []
        for lbl, ra, rb in cleaned_runs:
            if (rb - ra) < min_run and merged_runs:
                pl, pa, pb = merged_runs[-1]
                if (ra - pb) <= 4:
                    merged_runs[-1] = (pl, pa, rb)
                    continue
            merged_runs.append((lbl, ra, rb))
        if len(merged_runs) >= 2 and (merged_runs[0][2] - merged_runs[0][1]) < min_run:
            if (merged_runs[1][1] - merged_runs[0][2]) <= 4:
                merged_runs[1] = (merged_runs[1][0], merged_runs[0][1], merged_runs[1][2])
                merged_runs.pop(0)

        x_origin_abs = xa + rel_start
        w_img_seg = warp_ctx.warp_bgr_rotated_roi(
            rot_code, ya, yb, x_origin_abs, xa + rel_end, pad=0, flags=cv2.INTER_CUBIC
        )

        if len(merged_runs) >= 2 and south_edge in ("left", "right"):
            _adjust_meld_run_3d_sidewall(
                merged_runs,
                w_img_seg,
                col_top,
                valid_cols,
                0,
                y_up_top_rel,
                yb - ya,
                min_run,
                S,
            )

        seg_gray = cv2.cvtColor(w_img_seg, cv2.COLOR_BGR2GRAY).astype(np.float32)
        seam_sig = _compute_vertical_seam_signal(
            seg_gray,
            col_top,
            col_bot,
            min_col_h=20.0,
            margin_end_frac=0.14,
            default_margin=235.0,
            col_valid=valid_cols,
            clamp_nonneg=True,
        )

        tw_up = float(cfg["tw_up"])
        tw_side = float(cfg["tw_side"])

        for lbl, ra, rb in merged_runs:
            run_x1 = x_origin_abs + ra
            run_x2 = x_origin_abs + rb
            tw_nom = tw_up if lbl in ("U", "B") else tw_side
            sub_ivs = _split_river_upright_span(run_x1, run_x2, tw_nom, seam_sig, x_origin_abs)
            for tx1, tx2, _ in sub_ivs:
                if tx2 - tx1 < 10:
                    continue
                if lbl == "S":
                    ty_top_s, ty_bot_s = _extract_meld_slot_y_bounds(
                        tx1, tx2, x_origin_abs, rw_seg, col_top, col_bot, valid_cols,
                        ya, yb, ya, min(yb, y_bot), top_percentile=20.0,
                    )
                    if ty_bot_s - ty_top_s < 24:
                        continue
                    mid_nom = int(round(0.5 * (ty_top_s + ty_bot_s)))
                    s_win = max(6, int(round(0.05 * S)))
                    my_a = max(ty_top_s + 10, mid_nom - s_win)
                    my_b = min(ty_bot_s - 10, mid_nom + s_win)
                    if my_b > my_a:
                        col_mid = cv2.cvtColor(
                            w_img_seg[my_a - ya:my_b - ya, tx1 + 4 - x_origin_abs:max(tx1 + 5, tx2 - 4) - x_origin_abs],
                            cv2.COLOR_BGR2GRAY,
                        )
                        y_mid = my_a + int(np.argmin(_percentile_rows_fast(col_mid, 85.0))) + 1
                    else:
                        y_mid = mid_nom

                    clean_up, _ = _trim_discard_tile_face(
                        w_img_seg[ty_top_s - ya:y_mid - ya, tx1 - x_origin_abs:tx2 - x_origin_abs],
                        south_edge=south_edge,
                    )
                    clean_lo, _ = _trim_discard_tile_face(
                        w_img_seg[y_mid - ya:ty_bot_s - ya, tx1 - x_origin_abs:tx2 - x_origin_abs],
                        south_edge=south_edge,
                    )
                    quad_lo, bbox_lo = _project_rect(tx1, y_mid, tx2, ty_bot_s, rot_code)
                    quad_up, bbox_up = _project_rect(tx1, ty_top_s, tx2, y_mid, rot_code)
                    melds_raw[seat].append(
                        {
                            "kind": "stacked",
                            "x_center": 0.5 * (tx1 + tx2),
                            "tiles": [
                                _make_meld_tile_info(
                                    cv2.rotate(clean_lo, cv2.ROTATE_90_CLOCKWISE),
                                    quad_lo, bbox_lo, is_called=True,
                                ),
                                _make_meld_tile_info(
                                    cv2.rotate(clean_up, cv2.ROTATE_90_CLOCKWISE),
                                    quad_up, bbox_up, is_called=True, is_kakan_added=True,
                                ),
                            ],
                        }
                    )
                    continue

                ty1, ty2 = _extract_meld_slot_y_bounds(
                    tx1, tx2, x_origin_abs, rw_seg, col_top, col_bot, valid_cols,
                    ya, yb, max(ya, y_up_top), min(yb, y_bot),
                )
                if ty2 - ty1 < 12:
                    continue
                quad_s, bbox_s = _project_rect(tx1, ty1, tx2, ty2, rot_code)
                if lbl == "B":
                    kind, tile_info = "back", _make_meld_tile_info(None, quad_s, bbox_s, is_face_down=True)
                elif lbl == "U":
                    sub_back = float((w_back_roi[ty1 - ya:ty2 - ya, tx1 - xa:tx2 - xa] > 0).mean())
                    sub_back_filled = float((back_roi_base[ty1 - ya:ty2 - ya, tx1 - xa:tx2 - xa] > 0).mean())
                    sub_face = float((w_face_roi[ty1 - ya:ty2 - ya, tx1 - xa:tx2 - xa] > 0).mean())
                    if (sub_back > 0.36 and sub_face < 0.28) or (sub_back_filled > 0.55 and sub_back > 0.26 and sub_face < 0.45):
                        kind, tile_info = "back", _make_meld_tile_info(None, quad_s, bbox_s, is_face_down=True)
                    else:
                        clean_crop, _ = _trim_discard_tile_face(
                            w_img_seg[ty1 - ya:ty2 - ya, tx1 - x_origin_abs:tx2 - x_origin_abs],
                            south_edge=south_edge,
                        )
                        kind, tile_info = "upright", _make_meld_tile_info(clean_crop, quad_s, bbox_s)
                else:
                    clean_crop, _ = _trim_discard_tile_face(
                        w_img_seg[ty1 - ya:ty2 - ya, tx1 - x_origin_abs:tx2 - x_origin_abs],
                        south_edge=south_edge,
                    )
                    kind = "sideways"
                    tile_info = _make_meld_tile_info(
                        cv2.rotate(clean_crop, cv2.ROTATE_90_CLOCKWISE),
                        quad_s, bbox_s, is_called=True,
                    )
                melds_raw[seat].append({"kind": kind, "x_center": 0.5 * (tx1 + tx2), "tiles": [tile_info]})

        melds_raw[seat].sort(key=lambda item: float(item["x_center"]))

    return melds_raw


def _norm_meld_code(code: str) -> str:
    """将赤宝牌 0m/0p/0s 统一映射为 5m/5p/5s 以便比较顺子或刻子"""
    if len(code) == 2 and code[0] == "0":
        return "5" + code[1]
    return code


def _repair_same_tile_group(tiles: Sequence[MeldTile], target_norm: str) -> List[MeldTile]:
    """用目标规范牌面（如 5p）修复刻子/杠中个别因流光或低分辨率闪错的单张牌，保留原有赤宝牌 0。"""
    repaired: List[MeldTile] = []
    for t in tiles:
        if _norm_meld_code(t.code) == target_norm:
            repaired.append(t)
        else:
            repaired.append(
                MeldTile(
                    target_norm, t.confidence, t.bbox_stage, t.quad_stage,
                    is_called=t.is_called, is_kakan_added=t.is_kakan_added, is_face_down=t.is_face_down,
                    crop_bgr=t.crop_bgr,
                )
            )
    return repaired


def _pick_majority_norm_code(tiles: Sequence[MeldTile]) -> Tuple[str, int]:
    """统计一组副露牌中出现次数最多（并列时取总置信度最高）的规范牌面及计数。"""
    counts: Dict[str, int] = {}
    conf_sums: Dict[str, float] = {}
    for t in tiles:
        nc = _norm_meld_code(t.code)
        counts[nc] = counts.get(nc, 0) + 1
        conf_sums[nc] = conf_sums.get(nc, 0.0) + float(t.confidence)
    best_norm = max(counts.keys(), key=lambda c: (counts[c], conf_sums[c]))
    return best_norm, counts[best_norm]


def _classify_meld_window(
    window: Sequence[Dict[str, object]],
    allow_open_fallback: bool = False,
) -> Optional[MeldGroup]:
    """判定连续 3 或 4 个副露槽位是否构成有效 吃/碰/明杠/加杠/暗杠"""
    n_slots = len(window)
    kinds = [str(s["kind"]) for s in window]
    tiles_all: List[MeldTile] = []
    for s in window:
        tiles_all.extend(s["tiles_classified"])  # type: ignore[arg-type]

    if n_slots == 3:
        if kinds.count("stacked") == 1 and kinds.count("upright") == 2 and len(tiles_all) == 4:
            norm_codes = [_norm_meld_code(t.code) for t in tiles_all]
            if len(set(norm_codes)) == 1:
                called = next((t.code for t in tiles_all if t.is_called and not t.is_kakan_added), tiles_all[0].code)
                mpsz = format_mpsz([t.code for t in tiles_all], use_zero_for_aka=True, sort_tiles=True)
                return MeldGroup("kakan", MELD_TYPE_CN["kakan"], tiles_all, mpsz, called_tile=called)
            if allow_open_fallback:
                maj_norm, maj_cnt = _pick_majority_norm_code(tiles_all)
                fixed = _repair_same_tile_group(tiles_all, maj_norm) if maj_cnt >= 2 else tiles_all
                called = next((t.code for t in fixed if t.is_called and not t.is_kakan_added), fixed[0].code)
                mpsz = format_mpsz([t.code for t in fixed], use_zero_for_aka=True, sort_tiles=True)
                return MeldGroup("kakan", MELD_TYPE_CN["kakan"], fixed, mpsz, called_tile=called)
            return None

        if kinds.count("sideways") == 1 and kinds.count("upright") == 2 and len(tiles_all) == 3:
            norm_codes = [_norm_meld_code(t.code) for t in tiles_all]
            called_idx = kinds.index("sideways")
            called_code = tiles_all[called_idx].code
            mpsz = format_mpsz([t.code for t in tiles_all], use_zero_for_aka=True, sort_tiles=True)
            if len(set(norm_codes)) == 1:
                return MeldGroup("pon", MELD_TYPE_CN["pon"], tiles_all, mpsz, called_tile=called_code)
            # 吃：日麻规则严格限定只能吃上家（最左侧槽位横置 called_idx == 0）且同花色三连张
            if called_idx == 0:
                suits = {c[1] for c in norm_codes if len(c) == 2}
                if len(suits) == 1 and next(iter(suits)) in ("m", "p", "s"):
                    nums = sorted(int(c[0]) for c in norm_codes)
                    if nums[1] == nums[0] + 1 and nums[2] == nums[1] + 1:
                        return MeldGroup("chi", MELD_TYPE_CN["chi"], tiles_all, mpsz, called_tile=called_code)
            if allow_open_fallback:
                maj_norm, maj_cnt = _pick_majority_norm_code(tiles_all)
                # 2 张相同或横置牌不在最左侧（对家/下家来牌按规则必为碰）-> 归类为碰并修复单张误识
                if maj_cnt >= 2 or called_idx != 0:
                    fixed = _repair_same_tile_group(tiles_all, maj_norm)
                    fixed_called = fixed[called_idx].code
                    fixed_mpsz = format_mpsz([t.code for t in fixed], use_zero_for_aka=True, sort_tiles=True)
                    return MeldGroup("pon", MELD_TYPE_CN["pon"], fixed, fixed_mpsz, called_tile=fixed_called)
                # 上家来牌且三张互异：若其中存在同花色数牌顺子对（差1或差2），归类为吃（差2时补全中张）
                for i_a, i_b, i_other in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                    ca, cb = norm_codes[i_a], norm_codes[i_b]
                    if len(ca) == 2 and len(cb) == 2 and ca[1] == cb[1] and ca[1] in ("m", "p", "s"):
                        na, nb = int(ca[0]), int(cb[0])
                        diff = abs(na - nb)
                        if diff == 2:
                            mid_code = f"{(na + nb) // 2}{ca[1]}"
                            fixed = list(tiles_all)
                            to = fixed[i_other]
                            fixed[i_other] = MeldTile(
                                mid_code, to.confidence, to.bbox_stage, to.quad_stage,
                                is_called=to.is_called, is_kakan_added=to.is_kakan_added, is_face_down=to.is_face_down,
                                crop_bgr=to.crop_bgr,
                            )
                            fixed_mpsz = format_mpsz([t.code for t in fixed], use_zero_for_aka=True, sort_tiles=True)
                            return MeldGroup("chi", MELD_TYPE_CN["chi"], fixed, fixed_mpsz, called_tile=fixed[called_idx].code)
                        if diff == 1:
                            return MeldGroup("chi", MELD_TYPE_CN["chi"], tiles_all, mpsz, called_tile=called_code)
                return MeldGroup("open", MELD_TYPE_CN["open"], tiles_all, mpsz, called_tile=called_code)
            return None
        return None

    if n_slots == 4 and len(tiles_all) == 4:
        if kinds == ["back", "upright", "upright", "back"]:
            mid_codes = [tiles_all[1].code, tiles_all[2].code]
            norm_mid = [_norm_meld_code(c) for c in mid_codes]
            if norm_mid[0] == norm_mid[1]:
                inf_code = mid_codes[1] if mid_codes[1][0] != "0" else mid_codes[0]
                inf_conf = 0.5 * (tiles_all[1].confidence + tiles_all[2].confidence)
                fixed_tiles = [
                    MeldTile(inf_code, inf_conf, tiles_all[0].bbox_stage, tiles_all[0].quad_stage, is_face_down=True),
                    tiles_all[1],
                    tiles_all[2],
                    MeldTile(inf_code, inf_conf, tiles_all[3].bbox_stage, tiles_all[3].quad_stage, is_face_down=True),
                ]
                mpsz = format_mpsz([t.code for t in fixed_tiles], use_zero_for_aka=True, sort_tiles=True)
                return MeldGroup("ankan", MELD_TYPE_CN["ankan"], fixed_tiles, mpsz, called_tile=None)
            if allow_open_fallback:
                mpsz = format_mpsz([t.code for t in tiles_all], use_zero_for_aka=True, sort_tiles=True)
                return MeldGroup("ankan", MELD_TYPE_CN["ankan"], tiles_all, mpsz, called_tile=None)
            return None

        if kinds.count("sideways") == 1 and kinds.count("upright") == 3:
            norm_codes = [_norm_meld_code(t.code) for t in tiles_all]
            called_idx = kinds.index("sideways")
            if len(set(norm_codes)) == 1:
                called_code = tiles_all[called_idx].code
                mpsz = format_mpsz([t.code for t in tiles_all], use_zero_for_aka=True, sort_tiles=True)
                return MeldGroup("minkan", MELD_TYPE_CN["minkan"], tiles_all, mpsz, called_tile=called_code)
            if allow_open_fallback:
                maj_norm, maj_cnt = _pick_majority_norm_code(tiles_all)
                fixed = _repair_same_tile_group(tiles_all, maj_norm) if maj_cnt >= 2 else tiles_all
                called_code = fixed[called_idx].code
                mpsz = format_mpsz([t.code for t in fixed], use_zero_for_aka=True, sort_tiles=True)
                return MeldGroup("minkan", MELD_TYPE_CN["minkan"], fixed, mpsz, called_tile=called_code)
            return None
        return None

    return None


def _group_meld_slots(slots: List[Dict[str, object]]) -> List[MeldGroup]:
    """
    通过动态规划将左到右的副露槽位序列划分为若干合法副露组（吃/碰/明杠/加杠/暗杠），
    返回按鸣牌先后排序的副露组列表（雀魂桌面最右侧最早鸣牌排在最前）。
    """
    m = len(slots)
    if m < 3:
        return []

    def _solve_dp(allow_open: bool) -> Optional[List[MeldGroup]]:
        dp: List[Optional[Tuple[float, List[MeldGroup]]]] = [None] * (m + 1)
        dp[0] = (0.0, [])
        for i in range(m):
            cur = dp[i]
            if cur is None:
                continue
            cur_score, cur_groups = cur
            for size in (3, 4):
                if i + size > m:
                    continue
                grp = _classify_meld_window(slots[i:i + size], allow_open_fallback=allow_open)
                if grp is None:
                    continue
                grp_conf = float(np.mean([t.confidence for t in grp.tiles]))
                type_bonus = 0.0 if grp.meld_type == "open" else 1.0
                cand_score = cur_score + size + type_bonus + 0.1 * grp_conf
                prev = dp[i + size]
                if prev is None or cand_score > prev[0]:
                    dp[i + size] = (cand_score, cur_groups + [grp])
        return dp[m][1] if dp[m] is not None else None

    exact = _solve_dp(allow_open=False)
    if exact is not None:
        return list(reversed(exact))

    relaxed = _solve_dp(allow_open=True)
    if relaxed is not None:
        return list(reversed(relaxed))

    return []


# ============================================================================
# 37种日麻牌面高精度分类器（颜色解耦 + 拓扑几何不变量 + 多字体笔迹模板融合）
# ============================================================================

class RiichiTileClassifier:
    """日本立直麻将 37 种牌面分类器"""

    def __init__(self) -> None:
        self._man_templates = self._build_kanji_templates("一二三四五伍六七八九")
        self._wind_templates = self._build_kanji_templates("東南西北")

    @staticmethod
    def _find_available_fonts() -> List[str]:
        candidates = [
            r"C:\Windows\Fonts\simkai.ttf",
            r"C:\Windows\Fonts\STKAITI.TTF",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
            # macOS / Linux 离线 --image 识别中文字体回退
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/Library/Fonts/Songti.ttc",
            "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/arphic/ukai.ttc",
        ]
        return [p for p in candidates if os.path.exists(p)]

    @staticmethod
    def _normalize_glyph_mask(mask_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        将二值笔迹掩码归一化为：
1. 保持长宽比的 48x48 高斯平滑特征图
2. 拉伸填满的 48x48 高斯平滑特征图
3. 紧致包围盒高宽比 h / w
        """
        ys, xs = np.where(mask_u8 > 0)
        if len(ys) < 4:
            z = np.zeros((48, 48), dtype=np.float32)
            return z, z, 1.0
        crop = mask_u8[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32) / 255.0
        h, w = crop.shape
        ar = float(h) / float(max(w, 1))

        # 保持比例置于 48x48 中心
        keep = np.zeros((48, 48), dtype=np.float32)
        scale = min(40.0 / max(h, 1), 40.0 / max(w, 1))
        nh = max(1, int(round(h * scale)))
        nw = max(1, int(round(w * scale)))
        rs_keep = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        y0, x0 = (48 - nh) // 2, (48 - nw) // 2
        keep[y0:y0 + nh, x0:x0 + nw] = rs_keep
        keep = cv2.GaussianBlur(keep, (5, 5), 1.25)

        # 拉伸归一化到 40x40 内嵌于 48x48
        stretch = np.zeros((48, 48), dtype=np.float32)
        rs_str = cv2.resize(crop, (40, 40), interpolation=cv2.INTER_AREA)
        stretch[4:44, 4:44] = rs_str
        stretch = cv2.GaussianBlur(stretch, (5, 5), 1.25)

        return keep, stretch, ar

    def _build_kanji_templates(self, chars: str) -> Dict[str, List[Tuple[np.ndarray, np.ndarray, float, float]]]:
        """利用系统楷书与黑体构建多笔画粗细汉字模板库（楷体赋予更高先验权重）"""
        fonts = self._find_available_fonts()
        templates: Dict[str, List[Tuple[np.ndarray, np.ndarray, float, float]]] = {ch: [] for ch in chars}
        for fp in fonts:
            fname = os.path.basename(fp).lower()
            # 雀魂牌面采用传统楷书毛笔字形，楷体模板权重高于无衬线字体
            weight = 1.00 if ("kai" in fname) else 0.90
            try:
                font = ImageFont.truetype(fp, 68)
            except Exception:
                continue
            for ch in chars:
                for dil in (0, 1, 2):
                    img = Image.new("L", (128, 128), 255)
                    draw = ImageDraw.Draw(img)
                    draw.text((24, 20), ch, font=font, fill=0)
                    arr = (255 - np.array(img)) > 90
                    mask_u8 = (arr.astype(np.uint8)) * 255
                    if dil > 0:
                        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil * 2 + 1, dil * 2 + 1))
                        mask_u8 = cv2.dilate(mask_u8, k)
                    keep, stretch, ar = self._normalize_glyph_mask(mask_u8)
                    templates[ch].append((keep, stretch, ar, weight))
        return templates

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        if den < 1e-6:
            return 0.0
        return float((a * b).sum()) / den

    @staticmethod
    def _sym_iou(mask: np.ndarray, axis: int) -> float:
        """先裁剪紧致包围盒再计算镜像对称 IoU，消除单牌切分几像素平移带来的对称度下降"""
        ys, xs = np.where(mask > 0)
        if len(ys) < 6:
            return 1.0
        tight = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
        blur = cv2.GaussianBlur(tight, (7, 7), 1.8)
        flipped = np.flip(blur, axis=axis)
        inter = float(np.minimum(blur, flipped).sum())
        union = float(np.maximum(blur, flipped).sum()) + 1e-6
        return inter / union

    @staticmethod
    def _count_enclosed_holes(crop_bool: np.ndarray) -> int:
        """统计字形内部封闭孔洞数量（如 四/東/西/南 的框内空白孔）"""
        h, w = crop_bool.shape
        padded = np.zeros((h + 4, w + 4), dtype=np.uint8)
        padded[2:-2, 2:-2] = (crop_bool.astype(np.uint8)) * 255
        # 轻微闭运算防止毛笔断笔导致封闭框漏气
        padded = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        inv = cv2.bitwise_not(padded)
        num_lbl, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        # lbl=0 为前景，lbl=1 通常为外围连通背景，其余面积>=8的为内部封闭孔洞
        holes = 0
        for lbl in range(1, num_lbl):
            x, y, bw, bh, area = stats[lbl]
            if x == 0 or y == 0 or (x + bw) >= (w + 4) or (y + bh) >= (h + 4):
                continue
            if area >= 6:
                holes += 1
        return holes

    def _classify_manzu_numeral(self, top_mask: np.ndarray) -> Tuple[str, float]:
        """识别万子上半部的黑字数字（一~九 -> 1m~9m）"""
        # 过滤边缘极小噪点
        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(top_mask.astype(np.uint8), connectivity=8)
        clean = np.zeros_like(top_mask, dtype=np.uint8)
        total_fg = max(1, int(top_mask.sum()))
        for lbl in range(1, num_lbl):
            if stats[lbl, cv2.CC_STAT_AREA] >= max(5, int(total_fg * 0.025)):
                clean[labels == lbl] = 255

        ys, xs = np.where(clean > 0)
        if len(ys) < 6:
            return "1m", 0.50

        crop = clean[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
        gh, gw = crop.shape
        ar = float(gh) / float(max(gw, 1))

        # 1. 横向投影带计数（区分 一 / 二 / 三 / 六）
        proj_y = crop.mean(axis=1)
        active_y = proj_y > 0.02
        bands: List[Tuple[int, int]] = []
        in_b = False
        b_start = 0
        for idx, val in enumerate(active_y):
            if val and not in_b:
                in_b = True
                b_start = idx
            elif not val and in_b:
                in_b = False
                if idx - b_start >= 2:
                    bands.append((b_start, idx))
        if in_b and (gh - b_start) >= 2:
            bands.append((b_start, gh))

        # 一万：单一扁横画
        if len(bands) == 1 and ar < 0.34:
            return "1m", 0.98

        # 三万：三条水平分离横画
        if len(bands) == 3:
            # 确认最下方一段也是单横而非八字双腿
            b3 = crop[bands[2][0]:bands[2][1], :]
            if b3[:, int(0.42 * gw):int(0.58 * gw)].mean() > 0.12:
                return "3m", 0.96

        # 二万 vs 六万（两者都可能呈现上下两段水平分离：二为上下两横且中间留白明显，六为上“亠”下“八”双腿）
        if len(bands) == 2:
            bot_band = crop[bands[1][0]:bands[1][1], :]
            bot_center = float(bot_band[:, int(0.42 * gw):int(0.58 * gw)].mean())
            bot_low_center = float(bot_band[int(0.40 * bot_band.shape[0]):, int(0.40 * gw):int(0.60 * gw)].mean())
            bot_ar = float(bands[1][1] - bands[1][0]) / float(max(gw, 1))
            gap_ratio = float(bands[1][0] - bands[0][1]) / float(max(gh, 1))
            top_h_ratio = float(bands[0][1] - bands[0][0]) / float(max(gh, 1))
            if bot_center > 0.18 and bot_low_center > 0.15 and bot_ar < 0.36 and gap_ratio >= 0.16:
                return "2m", 0.96
            if bot_center > 0.38 and bot_low_center > 0.20 and bot_ar < 0.32 and gap_ratio < 0.16 and top_h_ratio >= 0.38:
                return "3m", 0.92
            if bot_center < 0.08 or (bot_low_center < 0.12 and bot_ar >= 0.25):
                return "6m", 0.95

        # 2. 多字体模板匹配 + 结构拓扑先验打分
        q_keep, q_stretch, q_ar = self._normalize_glyph_mask(clean)
        holes = self._count_enclosed_holes(crop)

        # 八万特征：上半窄、下半向左右撇捺张开且底部中央全空，顶部无横画
        bot_half_center = float(crop[int(0.55 * gh):, int(0.40 * gw):int(0.60 * gw)].mean())
        top_ys, top_xs = np.where(crop[:max(2, int(0.32 * gh)), :])
        top_w_ratio = ((top_xs.max() - top_xs.min() + 1) / float(max(gw, 1))) if len(top_xs) > 0 else 0.0

        # 四万特征：左右两侧皆有竖直外框壁，且内部至少有封闭孔洞且中部留空（区别于“伍”的中间横画）
        left_wall = float(crop[int(0.18 * gh):int(0.85 * gh), :max(2, int(0.22 * gw))].mean())
        right_wall = float(crop[int(0.18 * gh):int(0.85 * gh), min(gw - 1, int(0.78 * gw)):].mean())
        bot_bar = float(crop[min(gh - 1, int(0.80 * gh)):, int(0.18 * gw):int(0.82 * gw)].mean())
        mid_band = float(crop[int(0.42 * gh):int(0.62 * gh), int(0.22 * gw):int(0.85 * gw)].mean())

        bonuses: Dict[str, float] = {ch: 0.0 for ch in "一二三四五六七八九"}
        if ar < 0.40:
            bonuses["一"] += 0.25
        elif ar >= 0.42:
            bonuses["一"] -= 0.28
        if len(bands) == 2:
            bonuses["二"] += 0.12
            bonuses["六"] += 0.10
        if len(bands) >= 3:
            bonuses["三"] += 0.20
        bot_tip_center = float(crop[int(0.72 * gh):, int(0.38 * gw):int(0.62 * gw)].mean())
        row_max = float(crop[int(0.20 * gh):int(0.55 * gh), :].mean(axis=1).max())
        if holes >= 2 and left_wall > 0.24 and right_wall > 0.24 and mid_band < 0.72 and top_w_ratio > 0.45 and bot_tip_center >= 0.10:
            bonuses["四"] += 0.18
        elif holes == 0:
            bonuses["四"] -= 0.10
        top_right_corner = float(crop[:max(2, int(0.45 * gh)), min(gw - 1, int(0.72 * gw)):].mean())
        bot_right_hook = float(crop[int(0.55 * gh):, min(gw - 1, int(0.68 * gw)):].mean())
        if holes == 0 and top_right_corner < 0.10 and bot_right_hook > 0.20 and bot_half_center > 0.15:
            bonuses["九"] += 0.12
        if holes >= 1 and bot_bar > 0.32 and (left_wall < 0.22 or mid_band >= 0.74):
            bonuses["五"] += 0.12
        if bot_half_center < 0.05 and len(bands) >= 1 and top_w_ratio > 0.58:
            bonuses["六"] += 0.14
        if (bot_tip_center < 0.06 and top_w_ratio < 0.42 and row_max > 0.55 and ar < 0.72) or (bot_tip_center < 0.08 and row_max > 0.65 and ar < 0.85):
            bonuses["六"] += 0.24
        if bot_half_center < 0.04 and top_w_ratio < 0.58 and holes == 0:
            bonuses["八"] += 0.22
        if holes == 0 and left_wall < 0.20 and right_wall < 0.22 and bot_half_center > 0.08:
            bonuses["七"] += 0.08

        best_num = 5
        best_score = -1e9
        second_score = -1e9
        man_candidates = [
            ("一", 1), ("二", 2), ("三", 3), ("四", 4),
            ("五", 5), ("伍", 5), ("六", 6), ("七", 7), ("八", 8), ("九", 9),
        ]
        num_scores: Dict[int, float] = {}
        for ch, num in man_candidates:
            cand_best = -1e9
            bonus_key = "五" if ch == "伍" else ch
            for t_keep, t_stretch, t_ar, w_prior in self._man_templates.get(ch, []):
                s1 = self._cosine(q_keep, t_keep)
                s2 = self._cosine(q_stretch, t_stretch)
                ar_pen = 0.12 * abs(q_ar - t_ar)
                sc = (0.55 * s1 + 0.45 * s2 - ar_pen) * w_prior + bonuses[bonus_key]
                if sc > cand_best:
                    cand_best = sc
            if num not in num_scores or cand_best > num_scores[num]:
                num_scores[num] = cand_best

        for num, cand_best in num_scores.items():
            if cand_best > best_score:
                second_score = best_score
                best_score = cand_best
                best_num = num
            elif cand_best > second_score:
                second_score = cand_best

        conf = float(np.clip(0.75 + (best_score - second_score) * 1.5, 0.55, 0.99))
        return f"{best_num}m", conf

    def _classify_wind_kanji(self, cool_mask: np.ndarray) -> Tuple[str, float]:
        """识别风牌字形（東南西北 -> 1z~4z）"""
        clean = cv2.morphologyEx((cool_mask.astype(np.uint8)) * 255, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
        ys, xs = np.where(clean > 0)
        if len(ys) < 10:
            return "1z", 0.50

        crop = clean[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
        gh, gw = crop.shape
        q_keep, q_stretch, q_ar = self._normalize_glyph_mask(clean)

        # 结构不变量区分 東 / 南 / 西 / 北：
        # 1) 北：左右分离（爿+匕），竖直中轴线笔迹密度低，且无封闭外框
        mid_col = float(crop[:, int(0.44 * gw):int(0.56 * gw)].mean())
        valley_x = self._center_valley_x(crop, half_win=7)
        if valley_x < 0.08:
            return "4z", 0.98
        # 2) 西：顶部即为宽平横画，顶端无中央竖画凸出
        top_slice = crop[:max(2, int(0.15 * gh)), :]
        top_xs = np.where(top_slice.sum(axis=0) > 0)[0]
        top_span = ((top_xs.max() - top_xs.min() + 1) / float(max(gw, 1))) if len(top_xs) > 0 else 0.0
        top_mid = float(top_slice[:, int(0.35 * gw):int(0.65 * gw)].mean())
        # 3) 東 vs 南：下半部 (65%~92%) 南有左右两侧外框竖壁 (冂)，東则为向两侧撇捺且中轴有竖木杆
        low_left = float(crop[int(0.62 * gh):int(0.92 * gh), :max(2, int(0.18 * gw))].mean())
        low_right = float(crop[int(0.62 * gh):int(0.92 * gh), min(gw - 1, int(0.82 * gw)):].mean())
        low_center = float(crop[int(0.68 * gh):int(0.95 * gh), int(0.43 * gw):int(0.57 * gw)].mean())

        bonuses = {"東": 0.0, "南": 0.0, "西": 0.0, "北": 0.0}
        if mid_col < 0.22:
            bonuses["北"] += 0.18
        if top_span > 0.72 and top_mid > 0.20 and valley_x >= 0.12:
            bonuses["西"] += 0.16
        if top_span < 0.42 and low_left > 0.45 and low_right > 0.45:
            bonuses["南"] += 0.15
        if top_span < 0.42 and low_center > 0.25 and (low_left < 0.45 or low_right < 0.45):
            bonuses["東"] += 0.15

        wind_map = {"東": "1z", "南": "2z", "西": "3z", "北": "4z"}
        best_code = "1z"
        best_score = -1e9
        second_score = -1e9
        for ch, code in wind_map.items():
            cand_best = -1e9
            for t_keep, t_stretch, t_ar, w_prior in self._wind_templates.get(ch, []):
                s1 = self._cosine(q_keep, t_keep)
                s2 = self._cosine(q_stretch, t_stretch)
                sc = (0.55 * s1 + 0.45 * s2 - 0.10 * abs(q_ar - t_ar)) * w_prior + bonuses[ch]
                if sc > cand_best:
                    cand_best = sc
            if cand_best > best_score:
                second_score = best_score
                best_score = cand_best
                best_code = code
            elif cand_best > second_score:
                second_score = cand_best

        conf = float(np.clip(0.75 + (best_score - second_score) * 1.5, 0.55, 0.99))
        return best_code, conf

    @staticmethod
    def _center_valley_x(mask: np.ndarray, half_win: int = 7) -> float:
        """
        对牌面水平偏移鲁棒的中轴纵向走廊检测：
        围绕图案自身水平包围盒中心 ±half_win 像素，计算 3px 平滑后的最小列墨迹密度。
        对于左右双列结构（4p/8p/4s/6p下半红饼等）恒接近 0.0；对于居中字符/居中圆饼（萬/2p/7p上半等）显著大于 0.10。
        """
        ys, xs = np.where(mask > 0)
        if len(xs) < 6:
            return 0.0
        w = mask.shape[1]
        cx = int(round(0.5 * (float(xs.min()) + float(xs.max()))))
        col = mask.astype(np.float32).mean(axis=0)
        smooth = np.convolve(col, np.ones(3, dtype=np.float32) / 3.0, mode="same")
        x1 = max(2, cx - half_win)
        x2 = min(w - 2, cx + half_win + 1)
        return float(smooth[x1:x2].min()) if x2 > x1 else float(smooth[cx])

    @staticmethod
    def _center_valley_y(mask: np.ndarray, half_win: int = 8) -> float:
        """围绕图案自身垂直包围盒中心 ±half_win 像素，计算 3px 平滑后的最小行墨迹密度"""
        ys, xs = np.where(mask > 0)
        if len(ys) < 6:
            return 0.0
        h = mask.shape[0]
        cy = int(round(0.5 * (float(ys.min()) + float(ys.max()))))
        row = mask.astype(np.float32).mean(axis=1)
        smooth = np.convolve(row, np.ones(3, dtype=np.float32) / 3.0, mode="same")
        y1 = max(2, cy - half_win)
        y2 = min(h - 2, cy + half_win + 1)
        return float(smooth[y1:y2].min()) if y2 > y1 else float(smooth[cy])

    @staticmethod
    def _is_stick_vs_circle(mask: np.ndarray) -> bool:
        """判断独立元素是细长索子竹条 (True) 还是圆形筒子饼纹 (False)"""
        # 优先基于各独立连通域自身高宽比判断，避免四角区域误把中心竹条/饰纹并入包围盒拉扁长宽比
        tot = max(int(mask.sum()), 1)
        n_c, _, st_c, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        comp_ratios: List[float] = []
        for lbl in range(1, n_c):
            bw = int(st_c[lbl, cv2.CC_STAT_WIDTH])
            bh = int(st_c[lbl, cv2.CC_STAT_HEIGHT])
            area = int(st_c[lbl, cv2.CC_STAT_AREA])
            if max(30, int(0.06 * tot)) <= area <= int(0.40 * tot):
                comp_ratios.append(float(bh) / float(max(bw, 1)))
        if len(comp_ratios) >= 3:
            return float(np.median(comp_ratios)) > 1.48

        h, w = mask.shape
        quads = [
            mask[:int(0.46 * h), :int(0.46 * w)],
            mask[:int(0.46 * h), int(0.54 * w):],
            mask[int(0.54 * h):, :int(0.46 * w)],
            mask[int(0.54 * h):, int(0.54 * w):],
        ]
        ratios: List[float] = []
        for q in quads:
            nq, _, sq, _ = cv2.connectedComponentsWithStats(q.astype(np.uint8), connectivity=8)
            if nq > 1:
                best_q = max(range(1, nq), key=lambda k: int(sq[k, cv2.CC_STAT_AREA]))
                if int(sq[best_q, cv2.CC_STAT_AREA]) >= 16:
                    bh = float(sq[best_q, cv2.CC_STAT_HEIGHT])
                    bw = float(max(int(sq[best_q, cv2.CC_STAT_WIDTH]), 1))
                    ratios.append(bh / bw)
        if not ratios:
            return False
        return float(np.median(ratios)) > 1.48

    @staticmethod
    def _strip_edge_seam_artifacts(
        mask: np.ndarray,
        color_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """剥离低分辨率舍牌外围残留的紧贴边界窄条拼缝/3D牌背绿边噪点（保留贴边真实花纹与居中横画）"""
        h, w = mask.shape
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        out = mask.copy()
        for lbl in range(1, n_lbl):
            x, y, bw, bh, area = stats[lbl]
            x2, y2 = x + bw, y + bh
            comp_mask = labels == lbl
            # 1) 紧贴上下底边且贯穿整张牌宽的细长条（含 3D 绿底牌身厚度边）必为边框伪影，优先剔除
            if (y <= 2 or y2 >= h - 2) and bh <= int(0.14 * h) and bw >= int(0.75 * w) and (x <= 3 or x2 >= w - 3):
                out[comp_mask] = False
                continue
            # 2) 紧贴左右侧边的竖条暗缝/3D侧壁立面（整高细条或极细高长宽比竖线，非圆饼或字形笔画）
            if (x <= 2 or x2 >= w - 2) and (
                (bw <= int(0.18 * w) and bh >= int(0.75 * h))
                or (bw <= int(0.08 * w) and (float(bh) / float(max(bw, 1)) >= 3.5))
            ):
                if color_mask is None or area == 0 or float(color_mask[comp_mask].mean()) < 0.25:
                    out[comp_mask] = False
                continue
            # 3) 紧贴上下角边缘的极薄横条暗影（保留居中厚横画如 一/二 的顶横）
            if (y <= 2 or y2 >= h - 2) and bh <= int(0.09 * h) and (x <= 4 or x2 >= w - 4):
                if color_mask is None or area == 0 or float(color_mask[comp_mask].mean()) < 0.25:
                    out[comp_mask] = False
        return out

    def classify_tile(
        self,
        tile_bgr: np.ndarray,
        is_low_res: Optional[bool] = None,
    ) -> Tuple[str, float]:
        """对单张切分出的麻将立牌/舍牌正面图像进行分类，返回 (tile_code, confidence)"""
        th, tw = tile_bgr.shape[:2]
        if th < 12 or tw < 10:
            return "5z", 0.30

        is_small = (min(tw, th) < 38) if is_low_res is None else bool(is_low_res)
        # 裁剪内部核心牌面（剔除四周立体倒角边框与相邻拼缝阴影）
        if is_small:
            mx = max(1, int(round(tw * 0.08)))
            my_top = max(1, int(round(th * 0.07)))
            my_bot = max(1, int(round(th * 0.07)))
        else:
            mx = int(round(tw * 0.095))
            my_top = int(round(th * 0.075))
            my_bot = int(round(th * 0.075))
        core_bgr = tile_bgr[my_top:max(my_top + 6, th - my_bot), mx:max(mx + 6, tw - mx)]

        W, H = 96, 132
        interp = cv2.INTER_CUBIC if (core_bgr.shape[1] < W or core_bgr.shape[0] < H) else cv2.INTER_AREA
        norm_bgr = cv2.resize(core_bgr, (W, H), interpolation=interp)
        rgb = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB)

        # 单牌自适应白平衡（兼容立直灰暗牌、摸切灰暗牌、暖色护眼屏幕等）
        border_mask = np.zeros((H, W), dtype=bool)
        border_mask[:12, :] = True
        border_mask[-12:, :] = True
        border_mask[:, :10] = True
        border_mask[:, -10:] = True
        bg_rgb = np.maximum(np.percentile(rgb[border_mask], 85, axis=0), 105.0)
        wb_rgb = np.clip(rgb.astype(np.float32) * (245.0 / bg_rgb[None, None, :]), 0, 255).astype(np.uint8)

        R_ch, G_ch, B_ch = wb_rgb[:, :, 0], wb_rgb[:, :, 1], wb_rgb[:, :, 2]
        hsv = cv2.cvtColor(wb_rgb, cv2.COLOR_RGB2HSV)
        Hc, Sc, Vc = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        absorb = 245.0 - np.minimum(np.minimum(R_ch, G_ch), B_ch).astype(np.float32)

        # 检测宝牌动态特效产生的平坦中性灰斜向暗带：与真实深黑字迹/圆饼（陡峭梯度或极低亮度）区分，
        # 仅在确实存在大面积平坦中灰暗带时自适应抬高中性灰墨迹阈值，消除暗带误识别为黑墨
        gray_wb = cv2.cvtColor(wb_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx_wb = cv2.Sobel(gray_wb, cv2.CV_32F, 1, 0, ksize=3)
        gy_wb = cv2.Sobel(gray_wb, cv2.CV_32F, 0, 1, ksize=3)
        grad_wb = np.hypot(gx_wb, gy_wb)
        flat_gray = (absorb > 48.0) & (absorb < 118.0) & (Sc <= 26) & (grad_wb < 42.0)
        flat_core = cv2.erode((flat_gray.astype(np.uint8)) * 255, np.ones((5, 5), dtype=np.uint8)) > 0
        if float(flat_core.mean()) >= 0.035:
            dark_abs_thresh = min(132.0, max(108.0, float(np.percentile(absorb[flat_core], 95)) + 16.0))
            is_ink = (
                (absorb > dark_abs_thresh)
                | ((Sc > 38) & (absorb > 48.0))
                | ((Sc > 65) & (Vc < 228))
            )
        else:
            is_ink = (absorb > 48.0) | ((Sc > 65) & (Vc < 228))
        is_ink = cv2.morphologyEx(is_ink.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8)) > 0
        if is_small:
            chroma_rg = (
                (((Hc <= 16) | (Hc >= 160)) & (Sc >= 46) & (Vc >= 44) & ((R_ch.astype(np.int16) - G_ch.astype(np.int16)) > 20))
                | ((Hc >= 34) & (Hc <= 95) & (Sc >= 34) & (Vc >= 34) & ((G_ch.astype(np.int16) - R_ch.astype(np.int16)) >= 8))
            )
            is_ink = self._strip_edge_seam_artifacts(is_ink, color_mask=chroma_rg)

        ink_ratio = float(is_ink.mean())
        # 1. 白板 (5z)：牌面几乎全白无墨迹
        if ink_ratio < 0.030:
            return "5z", 0.99

        # 2. 墨迹色彩通道解耦：红 (red)、绿 (green)、金黄点缀 (gold)、纯深蓝黑 (pure_dark)
        if is_small:
            red = is_ink & (
                ((Hc <= 16) | (Hc >= 160)) & (Sc >= 46) & (Vc >= 44) &
                ((R_ch.astype(np.int16) - G_ch.astype(np.int16)) > 20)
            )
            gold = is_ink & (~red) & (Hc >= 17) & (Hc <= 33) & (Sc >= 65) & (Vc >= 110)
            green = is_ink & (~red) & (~gold) & (
                (Hc >= 34) & (Hc <= 95) & (Sc >= 34) & (Vc >= 34) &
                ((G_ch.astype(np.int16) - R_ch.astype(np.int16)) >= 8)
            )
        else:
            red = is_ink & (
                ((Hc <= 15) | (Hc >= 162)) & (Sc >= 58) & (Vc >= 52) &
                ((R_ch.astype(np.int16) - G_ch.astype(np.int16)) > 26)
            )
            gold = is_ink & (~red) & (Hc >= 16) & (Hc <= 33) & (Sc >= 65) & (Vc >= 110)
            green = is_ink & (~red) & (~gold) & (
                (Hc >= 34) & (Hc <= 95) & (Sc >= 40) & (Vc >= 40) &
                ((G_ch.astype(np.int16) - R_ch.astype(np.int16)) >= 10)
            )
        dark_raw = is_ink & (~red) & (~gold) & (~green)

        # 膨胀红绿区域，剥离红/绿图案外围的抗锯齿/深色描边，得到真正独立的黑/深藏青笔迹；
        # 低分辨率下采用双层光晕保护强黑字迹，避免紧邻红“萬”的 二/六 下笔画被吞没
        rg_u8 = ((red | green | gold).astype(np.uint8)) * 255
        if is_small:
            halo_tight = cv2.dilate(rg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
            halo_wide = cv2.dilate(rg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
            strong_black = (absorb >= 105.0) & (Sc <= 36)
            pure_dark = dark_raw & (~halo_tight) & (strong_black | (~halo_wide))
        else:
            halo = cv2.dilate(rg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
            pure_dark = dark_raw & (~halo)
        cool = pure_dark | green

        tot = float(max(int(is_ink.sum()), 1))
        r_frac = float(red.sum()) / tot
        g_frac = float(green.sum()) / tot
        d_frac = float(pure_dark.sum()) / tot

        # 中式带框白板兼容检测：正中心全空，但上下中轴有单框横线且无红色
        if r_frac < 0.04 and float(is_ink[int(0.32 * H):int(0.68 * H), int(0.32 * W):int(0.68 * W)].mean()) < 0.01:
            top_mid = float(is_ink[int(0.08 * H):int(0.28 * H), int(0.45 * W):int(0.55 * W)].mean())
            bot_mid = float(is_ink[int(0.72 * H):int(0.92 * H), int(0.45 * W):int(0.55 * W)].mean())
            mid_lr = float(is_ink[int(0.45 * H):int(0.55 * H), :int(0.30 * W)].mean())
            if top_mid > 0.08 and bot_mid > 0.08 and mid_lr > 0.08:
                return "5z", 0.92

        # 分支 A：全红牌面 -> 红中 (7z) 或 赤五 (0m / 0p / 0s)
        red_wide = cv2.dilate((red.astype(np.uint8)) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
        far_dark_frac = float((pure_dark & (~red_wide)).sum()) / tot
        red_tot_pre = float(max(int(red.sum()), 1))
        cool_tot_pre = float(max(int(cool.sum()), 1))
        red_top_pre = float(red[:int(0.47 * H), :].sum()) / red_tot_pre
        red_bot_pre = float(red[int(0.46 * H):, :].sum()) / red_tot_pre
        cool_top_pre = float(cool[:int(0.50 * H), :].sum()) / cool_tot_pre
        is_red_centered = (
            r_frac > 0.50
            and g_frac < 0.08
            and red_top_pre > 0.26
            and red_bot_pre > 0.35
            and cool_top_pre < 0.42
        )
        if (r_frac > 0.60 and g_frac < 0.10 and d_frac < 0.12) or (r_frac > 0.44 and g_frac < 0.08 and far_dark_frac < 0.07) or is_red_centered:
            return self._classify_all_red_tile(red, W, H)

        # 分支 B：纯绿牌面 -> 2s / 3s / 4s / 6s / 8s / 6z(发)（兼顾低分辨率少红 1s）
        if g_frac > 0.65 and r_frac < 0.055 and d_frac < 0.09:
            return self._classify_pure_green_tile(green, W, H, is_small, r_frac, d_frac)

        # 分支 C：无红色冷色牌面 -> 风牌 (1z~4z) / 纯冷色筒子 (2p / 4p / 8p) / 少红一索 (1s)
        if r_frac < 0.05:
            return self._classify_cool_tile(cool, W, H, g_frac, d_frac, r_frac)

        # 分支 D：红+冷混合色牌面 -> 万子(1m~9m) / 筒子(1p,3p,5p,6p,7p,9p) / 索子(1s,5s,7s,9s)
        return self._classify_mixed_red_cool_tile(is_ink, red, green, pure_dark, cool, absorb, W, H, g_frac, d_frac)

    def _classify_all_red_tile(self, red: np.ndarray, W: int, H: int) -> Tuple[str, float]:
        """分支 A：识别全红牌面 -> 红中 (7z) 或 赤五 (0m / 0p / 0s)。"""
        top_r_xs = np.where(red[int(0.10 * H):int(0.34 * H), :])[1]
        bot_r_xs = np.where(red[int(0.66 * H):int(0.90 * H), :])[1]
        top_r_span = (float(top_r_xs.max() - top_r_xs.min() + 1) / W) if len(top_r_xs) else 0.0
        bot_r_span = (float(bot_r_xs.max() - bot_r_xs.min() + 1) / W) if len(bot_r_xs) else 0.0

        # 红中 (7z)：上下两端仅为中央单竖“丨”（横向跨度很窄），仅中部有扁框“口”
        if top_r_span < 0.34 and bot_r_span < 0.34:
            return "7z", 0.97
        top_tip_xs = np.where(red[int(0.06 * H):int(0.22 * H), :])[1]
        bot_tip_xs = np.where(red[int(0.78 * H):int(0.94 * H), :])[1]
        top_tip_span = (float(top_tip_xs.max() - top_tip_xs.min() + 1) / W) if len(top_tip_xs) else 0.0
        bot_tip_span = (float(bot_tip_xs.max() - bot_tip_xs.min() + 1) / W) if len(bot_tip_xs) else 0.0
        if (0.04 < top_tip_span < 0.44) and (0.04 < bot_tip_span < 0.36):
            return "7z", 0.96
        rys_a, rxs_a = np.where(red)
        if len(rys_a) >= 6:
            ry_min, ry_max = int(rys_a.min()), int(rys_a.max())
            rx_min, rx_max = int(rxs_a.min()), int(rxs_a.max())
            rh_a = max(1, ry_max - ry_min + 1)
            rw_a = max(1, rx_max - rx_min + 1)
            tip_h = max(2, int(round(0.18 * rh_a)))
            top_xs_b = np.where(red[ry_min:ry_min + tip_h, :])[1]
            bot_xs_b = np.where(red[ry_max - tip_h + 1:ry_max + 1, :])[1]
            if len(top_xs_b) > 0 and len(bot_xs_b) > 0:
                top_rel_span = float(top_xs_b.max() - top_xs_b.min() + 1) / float(rw_a)
                bot_rel_span = float(bot_xs_b.max() - bot_xs_b.min() + 1) / float(rw_a)
                if top_rel_span < 0.48 and bot_rel_span < 0.36:
                    return "7z", 0.97
                # 兼容上部带装饰笔触的艺术字体“中”：底部1/3仍唯一表现为居中窄竖杆（0m/0p/0s底部皆满宽）
                bot_r_density = float(red[int(0.66 * H):, :].mean())
                mid_r_density = float(red[int(0.30 * H):int(0.65 * H), :].mean())
                if bot_r_span < 0.28 and bot_rel_span < 0.30 and bot_r_density < 0.22 and mid_r_density > 0.15:
                    return "7z", 0.96

        # 赤五万 vs 赤五筒 / 赤五索
        sym_ud_r = self._sym_iou(red, axis=0)
        mid_y_r = self._center_valley_y(red, half_win=10)
        center_r = float(red[int(0.38 * H):int(0.62 * H), int(0.34 * W):int(0.66 * W)].mean())
        is_five_pattern = (
            mid_y_r >= 0.10
            and center_r >= 0.40
            and (sym_ud_r >= 0.60 or (mid_y_r >= 0.22 and center_r >= 0.55))
        )

        top_center_red = float(red[int(0.10 * H):int(0.34 * H), int(0.43 * W):int(0.57 * W)].mean())
        bot_center_red = float(red[int(0.64 * H):int(0.90 * H), int(0.43 * W):int(0.57 * W)].mean())
        if (not is_five_pattern) and (
            (top_center_red > 0.10 and bot_center_red > 0.12)
            or (sym_ud_r < 0.52 and mid_y_r < 0.06)
        ):
            return "0m", 0.96

        if self._is_stick_vs_circle(red):
            return "0s", 0.95
        return "0p", 0.95

    def _classify_pure_green_tile(
        self, green: np.ndarray, W: int, H: int, is_small: bool, r_frac: float, d_frac: float,
    ) -> Tuple[str, float]:
        """分支 B：识别纯绿牌面 -> 2s / 3s / 4s / 6s / 8s / 6z(发)（兼顾低分辨率少红 1s）。"""
        if is_small and r_frac > 0.025 and d_frac > 0.04:
            return "1s", 0.90
        ys, xs = np.where(green)
        x_span = float(xs.max() - xs.min() + 1) / W if len(xs) else 0.0
        mid_y = self._center_valley_y(green, half_win=10)
        cx_g = int(round(0.5 * (float(xs.min()) + float(xs.max())))) if len(xs) else (W // 2)
        mid_x = float(green[:, max(0, cx_g - 6):min(W, cx_g + 7)].mean())

        cy_g = int(round(0.5 * (float(ys.min()) + float(ys.max())))) if len(ys) else int(0.50 * H)
        top_xs = np.where(green[:max(2, cy_g - 2), :])[1]
        bot_xs = np.where(green[min(H - 2, cy_g + 2):, :])[1]
        top_x_span = float(top_xs.max() - top_xs.min() + 1) / W if len(top_xs) else 0.0
        bot_x_span = float(bot_xs.max() - bot_xs.min() + 1) / W if len(bot_xs) else 0.0

        if x_span < 0.38 and mid_y < 0.05:
            return "2s", 0.97
        if top_x_span < 0.38 and bot_x_span > 0.48 and mid_y < 0.09:
            return "3s", 0.97
        if mid_x < 0.035 and mid_y < 0.05 and top_x_span > 0.45 and bot_x_span > 0.45:
            return "4s", 0.97

        sym_ud = self._sym_iou(green, axis=0)
        sym_lr = self._sym_iou(green, axis=1)
        if mid_y > 0.09 or (sym_ud < 0.56 and sym_lr < 0.62):
            return "6z", 0.96

        gx1 = int(xs.min()) if len(xs) else 0
        gx2 = int(xs.max()) + 1 if len(xs) else W
        gw_g = max(3, gx2 - gx1)
        px_rel = green[:, gx1:gx2].mean(axis=0)
        val_l = float(px_rel[int(0.22 * gw_g):max(int(0.22 * gw_g) + 1, int(0.42 * gw_g))].min())
        val_r = float(px_rel[int(0.58 * gw_g):max(int(0.58 * gw_g) + 1, int(0.78 * gw_g))].min())
        center_col = float(px_rel[int(0.42 * gw_g):max(int(0.42 * gw_g) + 1, int(0.58 * gw_g))].max())
        outer_col = max(
            float(px_rel[:max(1, int(0.26 * gw_g))].max()),
            float(px_rel[min(gw_g - 1, int(0.74 * gw_g)):].max()),
            1e-4,
        )
        if val_l < 0.16 and val_r < 0.16 and center_col > 0.65 * outer_col:
            return "6s", 0.96
        return "8s", 0.95

    def _classify_cool_tile(
        self, cool: np.ndarray, W: int, H: int, g_frac: float, d_frac: float, r_frac: float,
    ) -> Tuple[str, float]:
        """分支 C：识别无红色冷色牌面 -> 风牌 (1z~4z) / 纯冷色筒子 (2p / 4p / 8p) / 少红一索 (1s)。"""
        ys, xs = np.where(cool)
        y_span = float(ys.max() - ys.min() + 1) / H if len(ys) else 0.0
        x_span = float(xs.max() - xs.min() + 1) / W if len(xs) else 0.0
        mid_y = self._center_valley_y(cool, half_win=8)
        mid_x = self._center_valley_x(cool, half_win=7)
        sym_lr = self._sym_iou(cool, axis=1)
        sym_ud = self._sym_iou(cool, axis=0)

        tight_mid_y = 1.0
        top_wh = 1.0
        bot_wh = 1.0
        if len(ys) >= 6:
            ty1_c, ty2_c = int(ys.min()), int(ys.max()) + 1
            tx1_c, tx2_c = int(xs.min()), int(xs.max()) + 1
            tight_c = cool[ty1_c:ty2_c, tx1_c:tx2_c]
            th_t, tw_t = tight_c.shape
            tight_mid_y = float(tight_c[int(0.42 * th_t):max(int(0.42 * th_t) + 1, int(0.58 * th_t)), :].mean())
            top_half = tight_c[:max(2, th_t // 2), :]
            thy, thx = np.where(top_half)
            if len(thy) >= 4:
                top_wh = float(thx.max() - thx.min() + 1) / float(max(1, thy.max() - thy.min() + 1))
            bot_half = tight_c[min(th_t - 2, th_t // 2):, :]
            bhy, bhx = np.where(bot_half)
            if len(bhy) >= 4:
                bot_wh = float(bhx.max() - bhx.min() + 1) / float(max(1, bhy.max() - bhy.min() + 1))

        max_half_wh = max(top_wh, bot_wh)
        if mid_y < 0.035 and tight_mid_y < 0.08 and (
            (mid_x < 0.06 and x_span > 0.45)
            or (x_span >= 0.80 and max_half_wh >= 1.50)
        ):
            return "4p", 0.97
        if mid_y < 0.035 and mid_x >= 0.06 and max_half_wh < 1.50:
            return "2p", 0.97

        side_col_max = max(
            float(cool.mean(axis=0)[int(0.14 * W):int(0.40 * W)].max()),
            float(cool.mean(axis=0)[int(0.60 * W):int(0.86 * W)].max()),
            1e-4,
        )
        if y_span > 0.74 and top_wh < 1.50 and sym_lr > 0.65 and sym_ud > 0.62 and (
            mid_x < 0.030
            or (sym_lr > 0.76 and sym_ud > 0.62 and x_span <= 0.85)
            or (sym_lr > 0.70 and sym_ud > 0.70 and mid_x < 0.55 * side_col_max)
        ):
            return "8p", 0.97

        if g_frac > 0.45 and mid_y >= 0.05 and (d_frac >= 0.06 or r_frac >= 0.02):
            return "1s", 0.90

        return self._classify_wind_kanji(cool)

    def _classify_mixed_red_cool_tile(
        self, is_ink: np.ndarray, red: np.ndarray, green: np.ndarray,
        pure_dark: np.ndarray, cool: np.ndarray, absorb: np.ndarray,
        W: int, H: int, g_frac: float, d_frac: float,
    ) -> Tuple[str, float]:
        """分支 D：识别红+冷混合色牌面 -> 万子(1m~9m) / 筒子(1p,3p,5p,6p,7p,9p) / 索子(1s,5s,7s,9s)。"""
        red_tot = float(max(int(red.sum()), 1))
        cool_tot = float(max(int(cool.sum()), 1))

        red_top_share = float(red[:int(0.47 * H), :].sum()) / red_tot
        red_bot_share = float(red[int(0.46 * H):, :].sum()) / red_tot
        cool_top_share = float(cool[:int(0.50 * H), :].sum()) / cool_tot
        cool_top_60 = float(cool[:int(0.60 * H), :].sum()) / cool_tot

        # D1. 上冷下红：万子 (1m~9m) 或 6p / 7p
        if red_top_share < 0.14 and red_bot_share > 0.82 and (cool_top_share > 0.62 or cool_top_60 > 0.78):
            bot_red_roi = red[int(0.48 * H):int(0.94 * H), :]
            bot_red_xs = np.where(bot_red_roi)[1]
            bot_red_bbox = (
                bot_red_roi[:, int(bot_red_xs.min()):int(bot_red_xs.max()) + 1]
                if len(bot_red_xs) >= 8 and (int(bot_red_xs.max()) - int(bot_red_xs.min()) + 1) >= 24
                else bot_red_roi
            )
            bot_red_valley = min(
                self._center_valley_x(bot_red_roi, half_win=3),
                self._center_valley_x(bot_red_bbox, half_win=3),
            )
            bot_red_sym = max(self._sym_iou(bot_red_roi, axis=1), self._sym_iou(bot_red_bbox, axis=1))
            bb_mid_r = bot_red_bbox.shape[1] // 2
            bot_red_col_min = float(
                bot_red_bbox.mean(axis=0)[max(0, bb_mid_r - 6):min(bot_red_bbox.shape[1], bb_mid_r + 7)].min()
            ) if bot_red_bbox.shape[1] >= 12 else 1.0
            if g_frac < 0.45 and (
                (bot_red_valley < 0.045 and bot_red_sym > 0.52)
                or (bot_red_col_min < 0.07 and bot_red_sym > 0.68)
            ):
                top_cool_roi = cool[int(0.05 * H):int(0.47 * H), :]
                top_cool_xs = np.where(top_cool_roi)[1]
                top_cool_bbox = (
                    top_cool_roi[:, int(top_cool_xs.min()):int(top_cool_xs.max()) + 1]
                    if len(top_cool_xs) >= 8 and (int(top_cool_xs.max()) - int(top_cool_xs.min()) + 1) >= 24
                    else top_cool_roi
                )
                top_cool_valley = min(
                    self._center_valley_x(top_cool_roi, half_win=4),
                    self._center_valley_x(top_cool_bbox, half_win=4),
                )
                top_cool_sym = max(self._sym_iou(top_cool_roi, axis=1), self._sym_iou(top_cool_bbox, axis=1))
                if top_cool_valley < 0.035 or top_cool_sym > 0.65:
                    return "6p", 0.96
                return "7p", 0.96

            red_ys_d1 = np.where(red)[0]
            top_cut = min(int(0.60 * H), max(int(0.46 * H), int(red_ys_d1.min()))) if len(red_ys_d1) else int(0.50 * H)
            top_numeral_mask = pure_dark[:top_cut, :].copy()
            if int(top_numeral_mask.sum()) < 12:
                top_numeral_mask = cool[:top_cut, :].copy()
            # 强黑字迹下按峰值暗度自适应收紧阈值，剥离紧贴数字外围的柔和倒角/宝牌暗影晕边
            if top_numeral_mask.any():
                p90_abs = float(np.percentile(absorb[:top_cut, :][top_numeral_mask], 90))
                if p90_abs >= 165.0:
                    tightened = top_numeral_mask & (absorb[:top_cut, :] >= max(48.0, 0.42 * p90_abs))
                    if int(tightened.sum()) >= 12:
                        top_numeral_mask = tightened
            n_tn, lbl_tn, st_tn, _ = cv2.connectedComponentsWithStats(top_numeral_mask.astype(np.uint8), connectivity=8)
            for tl in range(1, n_tn):
                tx_n, ty_n, tw_n, th_n, _ = st_tn[tl]
                if (tx_n <= 2 or (tx_n + tw_n) >= (W - 2)) and tw_n <= 8 and th_n >= max(12, int(2.5 * tw_n)):
                    top_numeral_mask[lbl_tn == tl] = False
            return self._classify_manzu_numeral(top_numeral_mask)

        # D2. 上红下绿：七索 (7s)
        red_ys, red_xs = np.where(red)
        mean_red_y = float(red_ys.mean()) / H if len(red_ys) else 0.5
        if mean_red_y < 0.36 and red_bot_share < 0.12 and g_frac > 0.22:
            return "7s", 0.97

        # D3. 九筒 (9p)
        red_mid_row_share = float(red[int(0.34 * H):int(0.66 * H), :].sum()) / red_tot
        red_x_span = (float(red_xs.max() - red_xs.min() + 1) / W) if len(red_xs) else 0.0
        cool_top_third = float(cool[:int(0.35 * H), :].mean())
        cool_bot_third = float(cool[int(0.65 * H):, :].mean())
        cool_mid_sides = 0.5 * (
            float(cool[int(0.38 * H):int(0.62 * H), :int(0.24 * W)].mean()) +
            float(cool[int(0.38 * H):int(0.62 * H), int(0.76 * W):].mean())
        )
        if (
            red_mid_row_share > 0.78
            and red_x_span > 0.66
            and cool_top_third > 0.06
            and cool_bot_third > 0.06
            and (red_x_span > 0.80 or cool_mid_sides < 0.22)
        ):
            return "9p", 0.97

        # D4. 九索 (9s)
        red_mid_col_share = float(red[:, int(0.35 * W):int(0.65 * W)].sum()) / red_tot
        red_y_span = (float(red_ys.max() - red_ys.min() + 1) / H) if len(red_ys) else 0.0
        ink_xs_all = np.where(is_ink)[1]
        if len(ink_xs_all) >= 6:
            ix1, ix2 = int(ink_xs_all.min()), int(ink_xs_all.max()) + 1
            iw = max(3, ix2 - ix1)
            rel_red_mid = float(red[:, ix1 + int(0.30 * iw):ix1 + int(0.70 * iw)].sum()) / red_tot
            green_left = float(green[:, ix1:ix1 + max(2, int(0.32 * iw))].mean())
            green_right = float(green[:, ix1 + int(0.68 * iw):ix2].mean())
        else:
            rel_red_mid = red_mid_col_share
            green_left = float(green[:, :int(0.35 * W)].mean())
            green_right = float(green[:, int(0.65 * W):].mean())
        if rel_red_mid > 0.72 and red_y_span > 0.50 and red_mid_row_share < 0.72 and green_left > 0.06 and green_right > 0.06:
            return "9s", 0.97

        # D5. 中心红图案类：5p / 5s / 3p / 1p / 1s(幺鸡)
        tl = float(cool[:int(0.38 * H), :int(0.38 * W)].mean())
        tr = float(cool[:int(0.38 * H), int(0.62 * W):].mean())
        bl = float(cool[int(0.62 * H):, :int(0.38 * W)].mean())
        br = float(cool[int(0.62 * H):, int(0.62 * W):].mean())
        red_ring = cv2.dilate((red.astype(np.uint8)) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
        cool_outer = cool & (~red_ring)
        cool_mid_x = self._center_valley_x(cool_outer, half_win=7)
        cool_mid_y = self._center_valley_y(cool_outer, half_win=8)
        red_mid_col_wide = float(red[:, int(0.25 * W):int(0.75 * W)].sum()) / red_tot

        if (
            min(tl, tr, bl, br) > 0.045
            and (
                (cool_mid_x < 0.075 and cool_mid_y < 0.075)
                or (min(tl, tr, bl, br) > 0.18 and cool_mid_y < 0.04 and cool_mid_x < 0.35)
            )
            and (red_mid_col_share > 0.55 or (red_mid_col_wide > 0.85 and min(tl, tr, bl, br) > 0.18))
            and red_mid_row_share > 0.42
        ):
            if (g_frac > 0.42 and d_frac < 0.12) or (g_frac >= 0.12 and self._is_stick_vs_circle(cool)):
                return "5s", 0.96
            return "5p", 0.96

        diag1_ok = (
            (min(tl, br) > 0.065 and max(tr, bl) < 0.025)
            or (min(tl, br) > 0.25 and max(tr, bl) < 0.08 and min(tr, bl) < 0.015)
        )
        diag2_ok = (
            (min(tr, bl) > 0.065 and max(tl, br) < 0.025)
            or (min(tr, bl) > 0.25 and max(tl, br) < 0.08 and min(tl, br) < 0.015)
        )
        if (diag1_ok or diag2_ok) and red_mid_row_share > 0.60:
            return "3p", 0.97

        top_strip = float(is_ink[:int(0.13 * H), :].mean())
        bot_strip = float(is_ink[int(0.87 * H):, :].mean())
        ink_ys, ink_xs = np.where(is_ink)
        ink_h = float(ink_ys.max() - ink_ys.min() + 1) if len(ink_ys) else 0.0
        ink_w = float(ink_xs.max() - ink_xs.min() + 1) if len(ink_xs) else 1.0
        sym_ud_all = self._sym_iou(is_ink, axis=0)

        if top_strip < 0.035 and bot_strip < 0.035 and (ink_h / max(ink_w, 1.0)) < 1.22 and sym_ud_all > 0.62:
            return "1p", 0.96
        if g_frac < 0.08 and red_mid_col_share > 0.45 and red_mid_row_share > 0.45 and (ink_h / max(ink_w, 1.0)) < 1.38:
            return "1p", 0.93

        return "1s", 0.93


# ============================================================================
# CNN 牌位定位、整图检测与单牌分类推理后端（支持 .onnx 零 Torch 与 .pt 检查点）
# ============================================================================

CNN_TILE_CLASSES: Tuple[str, ...] = (
    "0m", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
    "0p", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
    "0s", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
    "1z", "2z", "3z", "4z", "5z", "6z", "7z",
)
CNN_BAD_CLASS: str = "bad"
CNN_CLASSIFIER_CLASSES: Tuple[str, ...] = CNN_TILE_CLASSES + (CNN_BAD_CLASS,)
CNN_TILE_INPUT_SIZE: int = 64
CNN_TILE_DEFAULT_BATCH_SIZE: int = 32
CNN_DETECTOR_INPUT_SIZE: int = 640
CNN_DETECTOR_STRIDE: int = 4
CNN_LOCATOR_INPUT_SIZE: int = 640
CNN_LOCATOR_STRIDE: int = 4
CNN_NORM_MEAN: float = 0.5
CNN_NORM_STD: float = 0.5
CNN_PAD_COLOR: Tuple[int, int, int] = (28, 38, 48)


def _read_image_bgr_safe(path: Union[str, Path]) -> np.ndarray:
    """安全读取任意路径（兼容 Windows 中文路径）图像并统一转为 3 通道 BGR uint8。"""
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


def _write_image_png_safe(path: Union[str, Path], img_bgr: np.ndarray) -> None:
    """安全写入 PNG 图像（兼容 Windows 中文路径）。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError(f"Failed to encode PNG image for {out_path}")
    out_path.write_bytes(buf.tobytes())


def _letterbox_square_rgb(
    bgr: np.ndarray,
    size: int = CNN_TILE_INPUT_SIZE,
    pad_color: Tuple[int, int, int] = CNN_PAD_COLOR,
) -> np.ndarray:
    """按比例缩放 BGR 图像并居中填充至 size x size 的 RGB uint8 画布。"""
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
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


_CNN_NORM_LUT: np.ndarray = (
    (np.arange(256, dtype=np.uint8).astype(np.float32) / 255.0 - CNN_NORM_MEAN) / CNN_NORM_STD
).astype(np.float32)


def _normalize_rgb_chw(rgb_u8: np.ndarray) -> np.ndarray:
    """将 uint8 RGB 图像 (H, W, 3) 归一化为 [-1, 1] 区间 float32 CHW 张量。"""
    arr = (rgb_u8.astype(np.float32) / 255.0 - CNN_NORM_MEAN) / CNN_NORM_STD
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw, dtype=np.float32)


def _letterbox_bgr_into_chw(
    bgr: np.ndarray,
    out_chw: np.ndarray,
    size: int = CNN_TILE_INPUT_SIZE,
    pad_color: Tuple[int, int, int] = CNN_PAD_COLOR,
) -> None:
    """直接对 BGR 缩放并经预计算 float32 LUT 写入预分配 (3, size, size) CHW 缓冲（IEEE-754 位精确等价）。"""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.ndim == 3 and bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

    src_h, src_w = bgr.shape[:2]
    if src_h <= 0 or src_w <= 0:
        raise ValueError(f"Invalid crop dimensions: {bgr.shape}")

    scale = min(float(size) / float(src_h), float(size) / float(src_w))
    new_w = max(1, min(size, int(round(src_w * scale))))
    new_h = max(1, min(size, int(round(src_h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_bgr = cv2.resize(bgr, (new_w, new_h), interpolation=interp)

    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    if y0 > 0 or (y0 + new_h) < size or x0 > 0 or (x0 + new_w) < size:
        out_chw[0].fill(_CNN_NORM_LUT[pad_color[0]])
        out_chw[1].fill(_CNN_NORM_LUT[pad_color[1]])
        out_chw[2].fill(_CNN_NORM_LUT[pad_color[2]])

    out_chw[0, y0:y0 + new_h, x0:x0 + new_w] = _CNN_NORM_LUT[resized_bgr[:, :, 2]]
    out_chw[1, y0:y0 + new_h, x0:x0 + new_w] = _CNN_NORM_LUT[resized_bgr[:, :, 1]]
    out_chw[2, y0:y0 + new_h, x0:x0 + new_w] = _CNN_NORM_LUT[resized_bgr[:, :, 0]]


def _letterbox_bgr_to_nchw_batch(
    bgrs: Sequence[np.ndarray],
    size: int = CNN_TILE_INPUT_SIZE,
    pad_color: Tuple[int, int, int] = CNN_PAD_COLOR,
) -> np.ndarray:
    """批量将 BGR 图像经 LUT 直接预处理为连续 (N, 3, size, size) float32 NCHW 张量。"""
    n = len(bgrs)
    batch = np.empty((n, 3, size, size), dtype=np.float32)
    for idx, bgr in enumerate(bgrs):
        _letterbox_bgr_into_chw(bgr, batch[idx], size=size, pad_color=pad_color)
    return batch


def _cnn_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    shifted = x - float(np.max(x))
    exp_x = np.exp(shifted)
    denom = float(np.sum(exp_x))
    if denom <= 0.0 or not math.isfinite(denom):
        return np.full_like(x, 1.0 / max(1, x.size), dtype=np.float32)
    return (exp_x / denom).astype(np.float32)


def _cnn_softmax_batch(logits: np.ndarray) -> np.ndarray:
    """对二维 (N, C) logits 做向量化数值稳定 Softmax。"""
    x = np.asarray(logits, dtype=np.float32)
    if x.ndim == 1:
        return _cnn_softmax(x)
    row_max = np.max(x, axis=-1, keepdims=True)
    shifted = x - row_max
    exp_x = np.exp(shifted)
    denom = np.sum(exp_x, axis=-1, keepdims=True)
    bad_mask = (~np.isfinite(denom)) | (denom <= 0.0)
    safe_denom = np.where(bad_mask, 1.0, denom)
    probs = (exp_x / safe_denom).astype(np.float32)
    if np.any(bad_mask):
        uniform = np.float32(1.0 / max(1, x.shape[-1]))
        probs = np.where(bad_mask, uniform, probs).astype(np.float32)
    return probs


def _cnn_sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(x, dtype=np.float32), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


_ORT_GPU_PROVIDER_PRIORITY: Tuple[str, ...] = (
    "CUDAExecutionProvider",
    "DmlExecutionProvider",
    "ROCMExecutionProvider",
    "CoreMLExecutionProvider",
)


def _select_ort_providers(
    available_providers: Sequence[str],
    device: str = "auto",
) -> List[str]:
    """根据可用 ONNX Runtime 执行提供者与目标设备选择 GPU 优先 + CPU 回退列表。"""
    avail_set = {str(p) for p in available_providers}
    dev_raw = str(device or "auto").strip()
    dev = dev_raw.lower()
    if dev == "cpu":
        return ["CPUExecutionProvider"]
    if dev in ("auto", "gpu"):
        selected = [p for p in _ORT_GPU_PROVIDER_PRIORITY if p in avail_set]
        selected.append("CPUExecutionProvider")
        return selected
    alias_map = {
        "cuda": "CUDAExecutionProvider",
        "dml": "DmlExecutionProvider",
        "directml": "DmlExecutionProvider",
        "rocm": "ROCMExecutionProvider",
        "coreml": "CoreMLExecutionProvider",
    }
    target = alias_map.get(dev)
    if target is None and ":" in dev:
        target = alias_map.get(dev.split(":", 1)[0])
    if target is None and dev_raw in avail_set and dev_raw != "CPUExecutionProvider":
        target = dev_raw
    selected_list: List[str] = []
    if target is not None and target in avail_set:
        selected_list.append(target)
    selected_list.append("CPUExecutionProvider")
    return selected_list


class _ProtobufParseError(ValueError):
    """ONNX protobuf 线格式解析异常。"""


def _pb_read_varint(buf: memoryview, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift >= 70:
            raise _ProtobufParseError("Varint exceeds 64 bits")
    raise _ProtobufParseError("Truncated varint")


def _pb_encode_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_wrap_len_field(field_num: int, payload: bytes) -> bytes:
    return _pb_encode_varint((field_num << 3) | 2) + _pb_encode_varint(len(payload)) + payload


def _pb_rewrite_message(
    buf: memoryview,
    on_field: Callable[[int, int, int, int, memoryview], Optional[bytes]],
) -> Optional[bytes]:
    n = len(buf)
    pos = 0
    chunks: Optional[List[Union[bytes, memoryview]]] = None
    last_copied = 0
    while pos < n:
        field_start = pos
        tag, pos = _pb_read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num <= 0:
            raise _ProtobufParseError(f"Invalid field number: {field_num}")
        if wire_type == 0:
            val_or_len, pos = _pb_read_varint(buf, pos)
            payload_start = pos
        elif wire_type == 1:
            val_or_len = 8
            payload_start = pos
            pos += 8
            if pos > n:
                raise _ProtobufParseError("Truncated 64-bit field")
        elif wire_type == 2:
            val_or_len, payload_start = _pb_read_varint(buf, pos)
            pos = payload_start + val_or_len
            if val_or_len < 0 or pos > n:
                raise _ProtobufParseError("Truncated length-delimited field")
        elif wire_type == 5:
            val_or_len = 4
            payload_start = pos
            pos += 4
            if pos > n:
                raise _ProtobufParseError("Truncated 32-bit field")
        else:
            raise _ProtobufParseError(f"Unsupported wire type: {wire_type}")

        replacement = on_field(field_num, wire_type, val_or_len, payload_start, buf)
        if replacement is not None:
            if chunks is None:
                chunks = []
            if field_start > last_copied:
                chunks.append(buf[last_copied:field_start])
            chunks.append(replacement)
            last_copied = pos

    if chunks is None:
        return None
    if last_copied < n:
        chunks.append(buf[last_copied:n])
    return b"".join(chunks)


def _patch_onnx_dynamic_batch(raw_bytes: bytes, batch_dim_name: str = "batch") -> bytes:
    """零依赖 protobuf 线格式修补：将静态 batch=1 的输入/输出/value_info 首维改为符号维。"""
    if not raw_bytes or not batch_dim_name:
        return raw_bytes
    try:
        dim_param_field = _pb_wrap_len_field(2, str(batch_dim_name).encode("utf-8"))

        def _patch_dimension(
            field_num: int, wire_type: int, val_or_len: int, _pstart: int, _buf: memoryview
        ) -> Optional[bytes]:
            if field_num == 1 and wire_type == 0 and val_or_len == 1:
                return dim_param_field
            return None

        def _patch_shape_maker() -> Callable[[int, int, int, int, memoryview], Optional[bytes]]:
            seen_first_dim = False

            def _patch_shape(
                field_num: int, wire_type: int, val_or_len: int, pstart: int, buf: memoryview
            ) -> Optional[bytes]:
                nonlocal seen_first_dim
                if field_num == 1 and wire_type == 2 and not seen_first_dim:
                    seen_first_dim = True
                    new_dim = _pb_rewrite_message(buf[pstart:pstart + val_or_len], _patch_dimension)
                    if new_dim is not None:
                        return _pb_wrap_len_field(1, new_dim)
                return None

            return _patch_shape

        def _patch_tensor_type(
            field_num: int, wire_type: int, val_or_len: int, pstart: int, buf: memoryview
        ) -> Optional[bytes]:
            if field_num == 2 and wire_type == 2:
                new_shape = _pb_rewrite_message(buf[pstart:pstart + val_or_len], _patch_shape_maker())
                if new_shape is not None:
                    return _pb_wrap_len_field(2, new_shape)
            return None

        def _patch_type(
            field_num: int, wire_type: int, val_or_len: int, pstart: int, buf: memoryview
        ) -> Optional[bytes]:
            if field_num == 1 and wire_type == 2:
                new_tt = _pb_rewrite_message(buf[pstart:pstart + val_or_len], _patch_tensor_type)
                if new_tt is not None:
                    return _pb_wrap_len_field(1, new_tt)
            return None

        def _patch_value_info(
            field_num: int, wire_type: int, val_or_len: int, pstart: int, buf: memoryview
        ) -> Optional[bytes]:
            if field_num == 2 and wire_type == 2:
                new_type = _pb_rewrite_message(buf[pstart:pstart + val_or_len], _patch_type)
                if new_type is not None:
                    return _pb_wrap_len_field(2, new_type)
            return None

        def _patch_graph(
            field_num: int, wire_type: int, val_or_len: int, pstart: int, buf: memoryview
        ) -> Optional[bytes]:
            if field_num in (11, 12, 13) and wire_type == 2:
                new_vi = _pb_rewrite_message(buf[pstart:pstart + val_or_len], _patch_value_info)
                if new_vi is not None:
                    return _pb_wrap_len_field(field_num, new_vi)
            return None

        def _patch_model(
            field_num: int, wire_type: int, val_or_len: int, pstart: int, buf: memoryview
        ) -> Optional[bytes]:
            if field_num == 7 and wire_type == 2:
                new_graph = _pb_rewrite_message(buf[pstart:pstart + val_or_len], _patch_graph)
                if new_graph is not None:
                    return _pb_wrap_len_field(7, new_graph)
            return None

        patched = _pb_rewrite_message(memoryview(raw_bytes), _patch_model)
        return raw_bytes if patched is None else patched
    except Exception:
        return raw_bytes


class _OrtOnnxNet:
    """ONNX Runtime InferenceSession 轻量封装，兼容 cv2.dnn.Net 接口并提供零拷贝 run() 快速路径。"""

    def __init__(self, session: object, *, dynamic_batch_patched: bool = False) -> None:
        self.session = session
        inputs = session.get_inputs()  # type: ignore[attr-defined]
        outputs = session.get_outputs()  # type: ignore[attr-defined]
        self.input_name: str = str(inputs[0].name)
        self.output_names: List[str] = [str(o.name) for o in outputs]
        self.providers: List[str] = list(session.get_providers())  # type: ignore[attr-defined]
        self.active_provider: str = self.providers[0] if self.providers else "CPUExecutionProvider"
        self.using_gpu: bool = self.active_provider in _ORT_GPU_PROVIDER_PRIORITY
        self.backend_name: str = "onnxruntime"
        self.dynamic_batch_patched: bool = bool(dynamic_batch_patched)
        self._pending_input: Optional[np.ndarray] = None

    def run(
        self, blob: np.ndarray, output_names: Optional[Sequence[str]] = None
    ) -> List[np.ndarray]:
        arr = np.ascontiguousarray(blob, dtype=np.float32)
        names = list(output_names) if output_names is not None else self.output_names
        raw_outs = self.session.run(names, {self.input_name: arr})  # type: ignore[attr-defined]
        return [np.asarray(o, dtype=np.float32) for o in raw_outs]

    def getUnconnectedOutLayersNames(self) -> List[str]:
        return list(self.output_names)

    def setInput(self, blob: np.ndarray) -> None:
        self._pending_input = np.ascontiguousarray(blob, dtype=np.float32)

    def forward(
        self, output_names: Optional[Union[str, Sequence[str]]] = None
    ) -> Union[np.ndarray, List[np.ndarray]]:
        if self._pending_input is None:
            raise RuntimeError("_OrtOnnxNet.setInput() must be called before forward()")
        if output_names is None:
            outs = self.run(self._pending_input, None)
            return outs[0] if len(outs) == 1 else outs
        if isinstance(output_names, str):
            return self.run(self._pending_input, [output_names])[0]
        return self.run(self._pending_input, list(output_names))


def _load_onnx_net(
    model_path: Union[str, Path],
    *,
    device: str = "auto",
    dynamic_batch: bool = False,
    prefer_ort: bool = True,
) -> Union[_OrtOnnxNet, cv2.dnn.Net]:
    """从内存字节流加载 ONNX 网络（优先 ONNX Runtime GPU/CPU，不可用或失败时回退 OpenCV DNN）。"""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"ONNX model not found: {path}")
    raw = path.read_bytes()

    if prefer_ort:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess_opts.inter_op_num_threads = 1
            sess_opts.log_severity_level = 3

            providers = _select_ort_providers(ort.get_available_providers(), device=device)

            def _create_ort_session(model_bytes: bytes) -> object:
                try:
                    return ort.InferenceSession(
                        model_bytes, sess_options=sess_opts, providers=providers
                    )
                except Exception:
                    if providers != ["CPUExecutionProvider"]:
                        return ort.InferenceSession(
                            model_bytes,
                            sess_options=sess_opts,
                            providers=["CPUExecutionProvider"],
                        )
                    raise

            if dynamic_batch:
                patched_bytes = _patch_onnx_dynamic_batch(raw)
                if patched_bytes != raw:
                    try:
                        sess = _create_ort_session(patched_bytes)
                        return _OrtOnnxNet(sess, dynamic_batch_patched=True)
                    except Exception:
                        pass

            sess = _create_ort_session(raw)
            return _OrtOnnxNet(sess, dynamic_batch_patched=False)
        except Exception:
            pass

    buf = np.frombuffer(raw, dtype=np.uint8)
    return cv2.dnn.readNetFromONNX(buf)


def _load_torch_checkpoint(model_path: Union[str, Path]) -> Dict[str, object]:
    """惰性导入 PyTorch 并以二进制文件流加载 .pt/.pth 检查点（兼容中文路径）。"""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"PyTorch checkpoint not found: {path}")
    import torch

    with path.open("rb") as f:
        obj = torch.load(f, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and (
        "model_state_dict" in obj or "model_state" in obj or "state_dict" in obj
    ):
        return obj
    if isinstance(obj, dict):
        return {"model_state_dict": obj}
    raise ValueError(f"Unsupported checkpoint payload in {path}: {type(obj)}")


def _extract_state_dict(ckpt: Dict[str, object]) -> object:
    for key in ("model_state_dict", "model_state", "state_dict"):
        val = ckpt.get(key)
        if val is not None:
            return val
    return ckpt


def _load_labels_from_file(labels_file: Union[str, Path]) -> Optional[List[str]]:
    path = Path(labels_file)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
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


def _load_sibling_labels(model_path: Union[str, Path]) -> Optional[List[str]]:
    return _load_labels_from_file(Path(model_path).parent / "labels.json")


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


def _resolve_letterbox_meta(
    orig_hw: Tuple[int, int],
    meta: Optional[object],
    default_input_size: int,
) -> Tuple[float, float, float]:
    """解析 letterbox 元信息，支持 None、int(input_size)、dict 或 (scale, pad_x, pad_y) 元组。"""
    if meta is None:
        scale, pad_x, pad_y = _compute_letterbox_params(orig_hw, int(default_input_size))
        return float(scale), float(pad_x), float(pad_y)
    if isinstance(meta, (int, np.integer)):
        scale, pad_x, pad_y = _compute_letterbox_params(orig_hw, int(meta))
        return float(scale), float(pad_x), float(pad_y)
    if isinstance(meta, dict):
        if "scale" in meta and "pad_x" in meta and "pad_y" in meta:
            return float(meta["scale"]), float(meta["pad_x"]), float(meta["pad_y"])
        inp = int(meta.get("input_size", default_input_size))
        scale, pad_x, pad_y = _compute_letterbox_params(orig_hw, inp)
        return float(scale), float(pad_x), float(pad_y)
    if isinstance(meta, (tuple, list)) and len(meta) == 3:
        return float(meta[0]), float(meta[1]), float(meta[2])
    raise ValueError(f"Unsupported letterbox meta: {meta!r}")


def _greedy_nms_xyxy(
    boxes: np.ndarray, scores: np.ndarray, iou_thresh: float
) -> List[int]:
    """对 xyxy 格式候选框 [N, 4] 执行类别无关贪心 NMS。"""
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


@dataclass
class LocatorBox:
    """单张纯定位候选框（无牌面类别，原图/舞台像素坐标）。"""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def bbox_xyxy(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass(init=False)
class TileDetection:
    """原图像素坐标系下的单张麻将牌检测结果（兼容 bbox_xyxy/code 与 x1..y2/label 两种接口）。"""

    bbox_xyxy: Tuple[float, float, float, float]
    code: str
    confidence: float
    detector_score: float
    cls_score: float = 1.0

    def __init__(
        self,
        *args: object,
        bbox_xyxy: Optional[Tuple[float, float, float, float]] = None,
        code: Optional[str] = None,
        confidence: Optional[float] = None,
        detector_score: Optional[float] = None,
        x1: Optional[float] = None,
        y1: Optional[float] = None,
        x2: Optional[float] = None,
        y2: Optional[float] = None,
        label: Optional[str] = None,
        det_score: Optional[float] = None,
        cls_score: Optional[float] = None,
    ) -> None:
        if args:
            if len(args) in (4, 5) and isinstance(args[0], (tuple, list, np.ndarray)) and len(args[0]) == 4:
                b0 = args[0]
                bbox_xyxy = (float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]))
                code = str(args[1]) if code is None else code
                confidence = float(args[2]) if confidence is None else confidence
                detector_score = float(args[3]) if detector_score is None else detector_score
                if len(args) == 5 and cls_score is None:
                    cls_score = float(args[4])
            elif len(args) == 8:
                x1, y1, x2, y2 = float(args[0]), float(args[1]), float(args[2]), float(args[3])
                label = str(args[4]) if label is None else label
                confidence = float(args[5]) if confidence is None else confidence
                det_score = float(args[6]) if det_score is None else det_score
                cls_score = float(args[7]) if cls_score is None else cls_score
            else:
                raise TypeError(
                    f"TileDetection expected (bbox_xyxy, code, confidence, detector_score) or "
                    f"(x1, y1, x2, y2, label, confidence, det_score, cls_score), got {len(args)} positional args"
                )

        if bbox_xyxy is not None:
            bx = (float(bbox_xyxy[0]), float(bbox_xyxy[1]), float(bbox_xyxy[2]), float(bbox_xyxy[3]))
        elif x1 is not None and y1 is not None and x2 is not None and y2 is not None:
            bx = (float(x1), float(y1), float(x2), float(y2))
        else:
            raise TypeError("TileDetection requires either bbox_xyxy or (x1, y1, x2, y2)")

        resolved_code = code if code is not None else label
        if resolved_code is None:
            raise TypeError("TileDetection requires code or label")
        resolved_det = detector_score if detector_score is not None else det_score
        if resolved_det is None:
            resolved_det = float(confidence) if confidence is not None else 0.0
        resolved_conf = float(confidence) if confidence is not None else float(resolved_det)
        if cls_score is None:
            resolved_cls = (
                min(1.0, max(0.0, resolved_conf / float(resolved_det)))
                if float(resolved_det) > 1e-6
                else 1.0
            )
        else:
            resolved_cls = float(cls_score)

        self.bbox_xyxy = bx
        self.code = str(resolved_code)
        self.confidence = float(resolved_conf)
        self.detector_score = float(resolved_det)
        self.cls_score = float(resolved_cls)

    @property
    def x1(self) -> float:
        return self.bbox_xyxy[0]

    @property
    def y1(self) -> float:
        return self.bbox_xyxy[1]

    @property
    def x2(self) -> float:
        return self.bbox_xyxy[2]

    @property
    def y2(self) -> float:
        return self.bbox_xyxy[3]

    @property
    def label(self) -> str:
        return self.code

    @property
    def det_score(self) -> float:
        return self.detector_score


def decode_locator_outputs(
    hm_logits: np.ndarray,
    box_pred: np.ndarray,
    orig_hw: Tuple[int, int],
    meta: Optional[object] = None,
    score_thresh: float = 0.35,
    nms_iou: float = 0.45,
    stride: int = CNN_LOCATOR_STRIDE,
    input_size: int = CNN_LOCATOR_INPUT_SIZE,
) -> List[LocatorBox]:
    """将 2-head CenterNet 牌位定位模型输出解码为原图像素坐标下的 LocatorBox 列表。"""
    hm = np.asarray(hm_logits, dtype=np.float32)
    box = np.asarray(box_pred, dtype=np.float32)

    if hm.ndim == 4:
        hm = hm[0]
    if hm.ndim == 3:
        hm = hm[0]
    if box.ndim == 4:
        box = box[0]

    if hm.ndim != 2 or box.ndim != 3 or box.shape[0] < 4:
        raise ValueError(
            f"Unexpected locator head shapes: hm={hm.shape}, box={box.shape}"
        )

    hm_prob = _cnn_sigmoid(hm)
    kernel = np.ones((3, 3), dtype=np.uint8)
    hm_max = cv2.dilate(hm_prob, kernel)
    peak_mask = (hm_prob >= hm_max) & (hm_prob >= float(score_thresh))
    ys, xs = np.where(peak_mask)
    if ys.size == 0:
        return []

    orig_h, orig_w = max(1, int(orig_hw[0])), max(1, int(orig_hw[1]))
    scale, pad_x, pad_y = _resolve_letterbox_meta((orig_h, orig_w), meta, int(input_size))

    cand_boxes: List[Tuple[float, float, float, float]] = []
    cand_scores: List[float] = []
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

        cand_boxes.append((x1, y1, x2, y2))
        cand_scores.append(float(hm_prob[y_idx, x_idx]))

    if not cand_boxes:
        return []

    boxes_arr = np.asarray(cand_boxes, dtype=np.float32)
    scores_arr = np.asarray(cand_scores, dtype=np.float32)
    keep_indices = _greedy_nms_xyxy(boxes_arr, scores_arr, iou_thresh=nms_iou)

    return [
        LocatorBox(
            x1=float(cand_boxes[idx][0]),
            y1=float(cand_boxes[idx][1]),
            x2=float(cand_boxes[idx][2]),
            y2=float(cand_boxes[idx][3]),
            score=float(cand_scores[idx]),
        )
        for idx in keep_indices
    ]


def decode_detector_outputs(
    hm_logits: np.ndarray,
    box_pred: np.ndarray,
    cls_logits: np.ndarray,
    orig_hw: Tuple[int, int],
    *args: object,
    input_size: Optional[int] = None,
    stride: Optional[int] = None,
    meta: Optional[object] = None,
    class_names: Optional[Sequence[str]] = None,
    score_thresh: float = 0.35,
    nms_iou: float = 0.45,
) -> List[TileDetection]:
    """将 3-head CenterNet 整图检测模型输出解码为原图像素坐标下的 TileDetection 列表。"""
    # 兼容新旧两种参数调用约定：
    # 1) decode_detector_outputs(hm, box, cls, orig_hw, input_size=640, stride=4, score_thresh=0.35, nms_iou=0.45)
    # 2) decode_detector_outputs(hm, box, cls, orig_hw, meta, class_names, score_thresh=0.35, nms_iou=0.45, stride=4)
    resolved_meta: Optional[object] = meta
    resolved_input_size: int = CNN_DETECTOR_INPUT_SIZE if input_size is None else int(input_size)
    resolved_stride: int = CNN_DETECTOR_STRIDE if stride is None else int(stride)
    resolved_classes: Sequence[str] = class_names if class_names is not None else CNN_TILE_CLASSES

    if args:
        arg0 = args[0]
        if isinstance(arg0, (int, np.integer)) and not isinstance(arg0, bool):
            # Legacy positional: (input_size, stride, score_thresh, nms_iou)
            if input_size is None:
                resolved_input_size = int(arg0)
            if len(args) >= 2 and stride is None:
                resolved_stride = int(args[1])  # type: ignore[arg-type]
            if len(args) >= 3:
                score_thresh = float(args[2])  # type: ignore[arg-type]
            if len(args) >= 4:
                nms_iou = float(args[3])  # type: ignore[arg-type]
        else:
            # Contract positional: (meta, class_names, score_thresh, nms_iou, stride)
            if resolved_meta is None:
                resolved_meta = arg0
            if len(args) >= 2 and class_names is None and args[1] is not None:
                resolved_classes = args[1]  # type: ignore[assignment]
            if len(args) >= 3:
                score_thresh = float(args[2])  # type: ignore[arg-type]
            if len(args) >= 4:
                nms_iou = float(args[3])  # type: ignore[arg-type]
            if len(args) >= 5 and stride is None:
                resolved_stride = int(args[4])  # type: ignore[arg-type]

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

    hm_prob = _cnn_sigmoid(hm)
    kernel = np.ones((3, 3), dtype=np.uint8)
    hm_max = cv2.dilate(hm_prob, kernel)
    peak_mask = (hm_prob >= hm_max) & (hm_prob >= float(score_thresh))
    ys, xs = np.where(peak_mask)
    if ys.size == 0:
        return []

    orig_h, orig_w = max(1, int(orig_hw[0])), max(1, int(orig_hw[1]))
    scale, pad_x, pad_y = _resolve_letterbox_meta((orig_h, orig_w), resolved_meta, resolved_input_size)

    cand_boxes: List[Tuple[float, float, float, float]] = []
    cand_det_scores: List[float] = []
    cand_cls_scores: List[float] = []
    cand_confidences: List[float] = []
    cand_codes: List[str] = []

    num_cls = cls.shape[0]
    for y_idx, x_idx in zip(ys.tolist(), xs.tolist()):
        dx = float(box[0, y_idx, x_idx])
        dy = float(box[1, y_idx, x_idx])
        lw = float(np.clip(box[2, y_idx, x_idx], -6.0, 6.0))
        lh = float(np.clip(box[3, y_idx, x_idx], -6.0, 6.0))

        cx_in = (float(x_idx) + dx) * float(resolved_stride)
        cy_in = (float(y_idx) + dy) * float(resolved_stride)
        bw_in = math.exp(lw) * float(resolved_stride)
        bh_in = math.exp(lh) * float(resolved_stride)

        x1 = max(0.0, min(float(orig_w), (cx_in - 0.5 * bw_in - pad_x) / scale))
        y1 = max(0.0, min(float(orig_h), (cy_in - 0.5 * bh_in - pad_y) / scale))
        x2 = max(0.0, min(float(orig_w), (cx_in + 0.5 * bw_in - pad_x) / scale))
        y2 = max(0.0, min(float(orig_h), (cy_in + 0.5 * bh_in - pad_y) / scale))
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            continue

        cls_probs = _cnn_softmax(cls[:, y_idx, x_idx])
        cls_id = int(np.argmax(cls_probs))
        cls_prob = float(cls_probs[cls_id])
        det_score = float(hm_prob[y_idx, x_idx])
        if num_cls > len(resolved_classes) and cls_id >= len(resolved_classes):
            continue
        code = resolved_classes[cls_id] if cls_id < len(resolved_classes) else str(cls_id)

        cand_boxes.append((x1, y1, x2, y2))
        cand_det_scores.append(det_score)
        cand_cls_scores.append(cls_prob)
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
                cls_score=float(cand_cls_scores[idx]),
            )
        )
    return detections


def _resolve_onnx_runtime_meta(net: object) -> Tuple[str, str, bool]:
    if isinstance(net, _OrtOnnxNet):
        return "onnxruntime", net.active_provider, net.using_gpu
    return "opencv_dnn", "cpu", False


def _resolve_torch_device(device: str, torch_mod: object) -> Tuple[object, str, bool]:
    resolved_dev = str(device or "auto").strip()
    if resolved_dev.lower() in ("auto", "gpu"):
        resolved_dev = "cuda" if torch_mod.cuda.is_available() else "cpu"  # type: ignore[attr-defined]
    torch_dev = torch_mod.device(resolved_dev)  # type: ignore[attr-defined]
    return torch_dev, str(torch_dev), (torch_dev.type == "cuda")


class TileCnnBackend:
    """64x64 单张麻将牌 CNN 分类器（支持 .onnx ONNX Runtime/OpenCV DNN 无 Torch 推理与 .pt 检查点）。"""

    def __init__(
        self,
        model_path: Union[str, Path],
        labels_path: Optional[Union[str, Path, float]] = None,
        device: str = "auto",
        *,
        bad_threshold: float = 0.5,
        labels: Optional[Sequence[str]] = None,
        prefer_ort: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if isinstance(labels_path, (int, float)) and not isinstance(labels_path, bool):
            bad_threshold = float(labels_path)
            labels_path = None
        self.labels_path: Optional[Path] = Path(labels_path) if labels_path is not None else None
        self.device: str = str(device or "auto")
        self.prefer_ort: bool = bool(prefer_ort)
        self.bad_threshold = float(bad_threshold)
        self.input_size: int = CNN_TILE_INPUT_SIZE
        self._net: Optional[Union[_OrtOnnxNet, cv2.dnn.Net]] = None
        self._torch_model = None
        self._torch = None
        self._torch_device = None
        self._batch_supported: bool = True
        self.runtime_backend: str = "opencv_dnn"
        self.execution_provider: str = "cpu"
        self.using_gpu: bool = False

        explicit_labels: Optional[List[str]] = (
            list(labels)
            if labels is not None
            else (_load_labels_from_file(self.labels_path) if self.labels_path is not None else None)
        )

        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            inferred_labels = (
                explicit_labels
                if explicit_labels is not None
                else _load_sibling_labels(self.model_path)
            )
            self.labels: List[str] = (
                inferred_labels if inferred_labels is not None else list(CNN_CLASSIFIER_CLASSES)
            )
            self._net = _load_onnx_net(
                self.model_path,
                device=self.device,
                dynamic_batch=True,
                prefer_ort=self.prefer_ort,
            )
            self.runtime_backend, self.execution_provider, self.using_gpu = _resolve_onnx_runtime_meta(
                self._net
            )
        elif suffix in {".pt", ".pth"}:
            ckpt = _load_torch_checkpoint(self.model_path)
            ckpt_labels = ckpt.get("classes") or ckpt.get("labels")
            if explicit_labels is not None:
                self.labels = explicit_labels
            elif isinstance(ckpt_labels, (list, tuple)) and all(isinstance(x, str) for x in ckpt_labels):
                self.labels = list(ckpt_labels)
            else:
                sibling = _load_sibling_labels(self.model_path)
                self.labels = sibling if sibling is not None else list(CNN_CLASSIFIER_CLASSES)

            import torch
            from vision_training.cnn.models import create_tile_cnn

            width_mult = float(ckpt.get("width_mult", 1.0)) if isinstance(ckpt, dict) else 1.0
            dropout = float(ckpt.get("dropout", 0.3)) if isinstance(ckpt, dict) else 0.3
            self.input_size = int(ckpt.get("input_size", CNN_TILE_INPUT_SIZE)) if isinstance(ckpt, dict) else CNN_TILE_INPUT_SIZE
            state_dict = _extract_state_dict(ckpt)
            model = create_tile_cnn(
                num_classes=len(self.labels),
                width_mult=width_mult,
                dropout=dropout,
            )
            model.load_state_dict(state_dict)
            torch_dev, self.execution_provider, self.using_gpu = _resolve_torch_device(
                self.device, torch
            )
            model.to(torch_dev)
            model.eval()
            self._torch = torch
            self._torch_model = model
            self._torch_device = torch_dev
            self.runtime_backend = "torch"
        else:
            raise ValueError(f"Unsupported tile model extension '{suffix}': {self.model_path}")

        self._bad_idx: Optional[int] = (
            self.labels.index(CNN_BAD_CLASS) if CNN_BAD_CLASS in self.labels else None
        )
        self._tile_indices: List[int] = [
            i for i, name in enumerate(self.labels) if name != CNN_BAD_CLASS
        ]

    def _preprocess_crop_chw(self, crop_bgr: np.ndarray) -> np.ndarray:
        chw = np.empty((3, self.input_size, self.input_size), dtype=np.float32)
        _letterbox_bgr_into_chw(crop_bgr, chw, size=self.input_size, pad_color=CNN_PAD_COLOR)
        return chw

    def _forward_probs(self, crop_bgr: np.ndarray) -> np.ndarray:
        nchw = _letterbox_bgr_to_nchw_batch([crop_bgr], size=self.input_size, pad_color=CNN_PAD_COLOR)

        if self._net is not None:
            if isinstance(self._net, _OrtOnnxNet):
                logits = np.asarray(self._net.run(nchw)[0], dtype=np.float32).reshape(-1)
            else:
                self._net.setInput(nchw)
                logits = np.asarray(self._net.forward(), dtype=np.float32).reshape(-1)
        else:
            assert self._torch is not None and self._torch_model is not None
            with self._torch.no_grad():
                tensor_in = self._torch.from_numpy(nchw).to(self._torch_device)
                logits = self._torch_model(tensor_in).cpu().numpy().reshape(-1)
        return _cnn_softmax(logits)

    def _forward_probs_batch(
        self,
        crops_bgr: Sequence[np.ndarray],
        batch_size: int = CNN_TILE_DEFAULT_BATCH_SIZE,
    ) -> List[np.ndarray]:
        """批量前向推理多个牌面切片（若底层 ONNX 拒绝 batch>1 自动无缝回退逐张前向）。"""
        if not crops_bgr:
            return []
        if len(crops_bgr) == 1 or not self._batch_supported:
            return [self._forward_probs(c) for c in crops_bgr]

        results: List[np.ndarray] = []
        bs = max(1, int(batch_size))
        for start in range(0, len(crops_bgr), bs):
            chunk = crops_bgr[start:start + bs]
            if len(chunk) == 1 or not self._batch_supported:
                for c in chunk:
                    results.append(self._forward_probs(c))
                continue
            batch_nchw = _letterbox_bgr_to_nchw_batch(
                chunk, size=self.input_size, pad_color=CNN_PAD_COLOR
            )
            try:
                if self._net is not None:
                    if isinstance(self._net, _OrtOnnxNet):
                        out = np.asarray(self._net.run(batch_nchw)[0], dtype=np.float32)
                    else:
                        self._net.setInput(batch_nchw)
                        out = np.asarray(self._net.forward(), dtype=np.float32)
                else:
                    assert self._torch is not None and self._torch_model is not None
                    with self._torch.no_grad():
                        tensor_in = self._torch.from_numpy(batch_nchw).to(self._torch_device)
                        out = self._torch_model(tensor_in).cpu().numpy().astype(np.float32)
                if out.ndim == 2 and out.shape[0] == len(chunk):
                    probs_mat = _cnn_softmax_batch(out)
                    for i in range(probs_mat.shape[0]):
                        results.append(probs_mat[i])
                    continue
            except Exception:
                pass
            self._batch_supported = False
            for c in chunk:
                results.append(self._forward_probs(c))
        return results

    def _summarize_probs(self, probs: np.ndarray) -> Tuple[str, float, float, str, float, bool]:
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

        is_bad = (top_label == CNN_BAD_CLASS) or (
            self._bad_idx is not None and bad_prob >= self.bad_threshold
        )
        if is_bad and top_label != CNN_BAD_CLASS:
            top_label = CNN_BAD_CLASS
            top_conf = bad_prob
        return top_label, top_conf, bad_prob, best_tile, best_tile_prob, is_bad

    def _predict_probs_summary(
        self, crop_bgr: np.ndarray
    ) -> Tuple[str, float, float, str, float, bool]:
        """返回 (top_label, top_conf, bad_prob, best_tile, best_tile_prob, is_bad)。"""
        if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 4 or crop_bgr.shape[1] < 4:
            fallback_tile = self.labels[self._tile_indices[0]] if self._tile_indices else "5z"
            return CNN_BAD_CLASS, 1.0, 1.0, fallback_tile, 0.05, True
        return self._summarize_probs(self._forward_probs(crop_bgr))

    def _predict_probs_summary_batch(
        self,
        crops_bgr: Sequence[Optional[np.ndarray]],
        batch_size: int = CNN_TILE_DEFAULT_BATCH_SIZE,
    ) -> List[Tuple[str, float, float, str, float, bool]]:
        """批量预测多张切片的概率摘要，跳过无效切片并保持索引一一对应。"""
        fallback_tile = self.labels[self._tile_indices[0]] if self._tile_indices else "5z"
        fallback_tuple = (CNN_BAD_CLASS, 1.0, 1.0, fallback_tile, 0.05, True)
        summaries: List[Tuple[str, float, float, str, float, bool]] = [fallback_tuple] * len(crops_bgr)
        valid_indices: List[int] = []
        valid_crops: List[np.ndarray] = []
        for idx, crop in enumerate(crops_bgr):
            if crop is not None and crop.size > 0 and crop.shape[0] >= 4 and crop.shape[1] >= 4:
                valid_indices.append(idx)
                valid_crops.append(crop)
        if valid_crops:
            probs_list = self._forward_probs_batch(valid_crops, batch_size=batch_size)
            for idx, probs in zip(valid_indices, probs_list):
                summaries[idx] = self._summarize_probs(probs)
        return summaries

    def predict_crop(self, crop_bgr: np.ndarray) -> Tuple[str, float, float]:
        """对单张切片做 38 类分类（37 种牌面 + `bad`），返回 (label, confidence, bad_prob)。"""
        top_label, top_conf, bad_prob, _, _, _ = self._predict_probs_summary(crop_bgr)
        return top_label, top_conf, bad_prob

    def classify_tile(
        self, crop_bgr: np.ndarray, is_low_res: bool = False
    ) -> Tuple[str, float]:
        """与 RiichiTileClassifier.classify_tile 兼容的接口，返回 (tile_code, confidence)。"""
        _ = is_low_res
        _, _, _, best_tile, best_tile_prob, is_bad = self._predict_probs_summary(crop_bgr)
        if is_bad:
            return best_tile, min(best_tile_prob, 0.25)
        return best_tile, best_tile_prob

    def classify_tiles_batch(
        self,
        crops_bgr: Sequence[Optional[np.ndarray]],
        is_low_res: bool = False,
        batch_size: int = CNN_TILE_DEFAULT_BATCH_SIZE,
    ) -> List[Tuple[str, float]]:
        """批量分类多张牌面切片，返回与输入等长的 [(tile_code, confidence), ...]。"""
        _ = is_low_res
        if not crops_bgr:
            return []
        summaries = self._predict_probs_summary_batch(crops_bgr, batch_size=batch_size)
        results: List[Tuple[str, float]] = []
        for _, _, _, best_tile, best_tile_prob, is_bad in summaries:
            if is_bad:
                results.append((best_tile, min(best_tile_prob, 0.25)))
            else:
                results.append((best_tile, best_tile_prob))
        return results


def _call_predict_probs_summary_batch(
    classifier: object,
    crops: Sequence[Optional[np.ndarray]],
    batch_size: int = CNN_TILE_DEFAULT_BATCH_SIZE,
) -> List[Tuple[str, float, float, str, float, bool]]:
    """调用分类器的 _predict_probs_summary_batch，显式传递 batch_size 并兼容仅接收单参数的测试桩。"""
    if (
        isinstance(TileCnnBackend, type)
        and isinstance(classifier, TileCnnBackend)
        and "_predict_probs_summary_batch" not in getattr(classifier, "__dict__", {})
        and type(classifier)._predict_probs_summary_batch is TileCnnBackend._predict_probs_summary_batch
    ):
        return classifier._predict_probs_summary_batch(crops, batch_size=batch_size)
    fn = classifier._predict_probs_summary_batch  # type: ignore[attr-defined]
    accepts_batch_size = False
    try:
        sig = inspect.signature(fn)
        for param in sig.parameters.values():
            if (
                (param.name == "batch_size" and param.kind != inspect.Parameter.POSITIONAL_ONLY)
                or param.kind == inspect.Parameter.VAR_KEYWORD
            ):
                accepts_batch_size = True
                break
    except (TypeError, ValueError):
        accepts_batch_size = True
    if accepts_batch_size:
        return list(fn(crops, batch_size=batch_size))
    return list(fn(crops))


class BoardDetectorBackend:
    """3-head 整图麻将牌检测器（支持可选 64x64 单牌分类精修器）。"""

    def __init__(
        self,
        detector_model_path: Union[str, Path],
        tile_model_path: Optional[Union[str, Path]] = None,
        labels_path: Optional[Union[str, Path]] = None,
        device: str = "auto",
        bad_reject_thresh: float = 0.55,
        *,
        tile_refiner_path: Optional[Union[str, Path]] = None,
        score_thresh: float = 0.35,
        nms_iou: float = 0.45,
        prefer_ort: bool = True,
    ) -> None:
        self.detector_model_path = Path(detector_model_path)
        self.device: str = str(device or "auto")
        self.prefer_ort: bool = bool(prefer_ort)
        self.score_thresh = float(score_thresh)
        self.nms_iou = float(nms_iou)
        self.bad_reject_thresh = float(bad_reject_thresh)
        self.input_size: int = CNN_DETECTOR_INPUT_SIZE
        self.stride: int = CNN_DETECTOR_STRIDE

        self._net: Optional[Union[_OrtOnnxNet, cv2.dnn.Net]] = None
        self._output_names: List[str] = []
        self._torch = None
        self._torch_model = None
        self._torch_device = None
        self.runtime_backend: str = "opencv_dnn"
        self.execution_provider: str = "cpu"
        self.using_gpu: bool = False

        suffix = self.detector_model_path.suffix.lower()
        if suffix == ".onnx":
            self._net = _load_onnx_net(
                self.detector_model_path,
                device=self.device,
                dynamic_batch=False,
                prefer_ort=self.prefer_ort,
            )
            self._output_names = list(self._net.getUnconnectedOutLayersNames())
            self.runtime_backend, self.execution_provider, self.using_gpu = _resolve_onnx_runtime_meta(
                self._net
            )
        elif suffix in {".pt", ".pth"}:
            ckpt = _load_torch_checkpoint(self.detector_model_path)
            import torch
            from vision_training.cnn.models import create_detector_cnn

            num_classes = (
                int(ckpt.get("num_classes", len(CNN_TILE_CLASSES)))
                if isinstance(ckpt, dict)
                else len(CNN_TILE_CLASSES)
            )
            base_channels = int(ckpt.get("base_channels", 32)) if isinstance(ckpt, dict) else 32
            self.input_size = int(ckpt.get("input_size", CNN_DETECTOR_INPUT_SIZE)) if isinstance(ckpt, dict) else CNN_DETECTOR_INPUT_SIZE
            self.stride = int(ckpt.get("stride", CNN_DETECTOR_STRIDE)) if isinstance(ckpt, dict) else CNN_DETECTOR_STRIDE
            state_dict = _extract_state_dict(ckpt)
            model = create_detector_cnn(num_classes=num_classes, base_channels=base_channels)
            model.load_state_dict(state_dict)
            torch_dev, self.execution_provider, self.using_gpu = _resolve_torch_device(
                self.device, torch
            )
            model.to(torch_dev)
            model.eval()
            self._torch = torch
            self._torch_model = model
            self._torch_device = torch_dev
            self.runtime_backend = "torch"
        else:
            raise ValueError(
                f"Unsupported detector model extension '{suffix}': {self.detector_model_path}"
            )

        resolved_tile_path = tile_model_path if tile_model_path is not None else tile_refiner_path
        self.tile_refiner: Optional[TileCnnBackend] = (
            TileCnnBackend(
                Path(resolved_tile_path),
                labels_path=labels_path,
                device=self.device,
                bad_threshold=self.bad_reject_thresh,
                prefer_ort=self.prefer_ort,
            )
            if resolved_tile_path is not None
            else None
        )

    def _forward_heads(
        self, img_bgr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        nchw = _letterbox_bgr_to_nchw_batch(
            [img_bgr], size=self.input_size, pad_color=CNN_PAD_COLOR
        )

        if self._net is not None:
            if isinstance(self._net, _OrtOnnxNet):
                raw_outs: Union[List[np.ndarray], np.ndarray] = self._net.run(
                    nchw, self._output_names or None
                )
            else:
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
                elif arr.ndim == 4 and arr.shape[1] == len(CNN_TILE_CLASSES):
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
            hm_t, box_t, cls_t = self._torch_model(
                self._torch.from_numpy(nchw).to(self._torch_device)
            )
        return (
            hm_t.cpu().numpy().astype(np.float32),
            box_t.cpu().numpy().astype(np.float32),
            cls_t.cpu().numpy().astype(np.float32),
        )

    def detect(
        self,
        img_bgr: np.ndarray,
        score_thresh: Optional[float] = None,
        nms_iou: Optional[float] = None,
        batch_size: int = CNN_TILE_DEFAULT_BATCH_SIZE,
    ) -> List[TileDetection]:
        """检测并识别输入截图中的全部可见麻将牌。"""
        if img_bgr is None or img_bgr.size == 0:
            return []
        eff_score = self.score_thresh if score_thresh is None else float(score_thresh)
        eff_iou = self.nms_iou if nms_iou is None else float(nms_iou)
        orig_h, orig_w = img_bgr.shape[:2]
        hm_logits, box_pred, cls_logits = self._forward_heads(img_bgr)
        detections = decode_detector_outputs(
            hm_logits=hm_logits,
            box_pred=box_pred,
            cls_logits=cls_logits,
            orig_hw=(orig_h, orig_w),
            input_size=self.input_size,
            stride=self.stride,
            score_thresh=eff_score,
            nms_iou=eff_iou,
        )

        if self.tile_refiner is None or not detections:
            return detections

        crops: List[Optional[np.ndarray]] = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            ix1 = max(0, min(orig_w - 1, int(math.floor(x1))))
            iy1 = max(0, min(orig_h - 1, int(math.floor(y1))))
            ix2 = max(ix1 + 1, min(orig_w, int(math.ceil(x2))))
            iy2 = max(iy1 + 1, min(orig_h, int(math.ceil(y2))))
            crop = img_bgr[iy1:iy2, ix1:ix2]
            crops.append(crop if (crop.shape[0] >= 4 and crop.shape[1] >= 4) else None)

        summaries = _call_predict_probs_summary_batch(
            self.tile_refiner, crops, batch_size=batch_size
        )
        refined: List[TileDetection] = []
        for det, crop, (_, _, bad_prob, best_tile, tile_prob, _) in zip(detections, crops, summaries):
            if crop is None or bad_prob >= self.bad_reject_thresh:
                continue
            combined_conf = float(math.sqrt(max(0.0, det.detector_score) * max(0.0, tile_prob)))
            refined.append(
                TileDetection(
                    bbox_xyxy=det.bbox_xyxy,
                    code=best_tile,
                    confidence=combined_conf,
                    detector_score=det.detector_score,
                    cls_score=tile_prob,
                )
            )
        refined.sort(key=lambda d: d.confidence, reverse=True)
        return refined


class TileLocatorBackend:
    """2-head 牌位定位器后端（仅预测 hm_logits[ch=1] + box_pred[ch=4]），可级联 TileCnnBackend。"""

    def __init__(
        self,
        locator_model_path: Union[str, Path],
        tile_model_path: Optional[Union[str, Path]] = None,
        labels_path: Optional[Union[str, Path]] = None,
        device: str = "auto",
        bad_reject_thresh: float = 0.55,
        *,
        tile_classifier: Optional[TileCnnBackend] = None,
        score_thresh: float = 0.35,
        nms_iou: float = 0.45,
        prefer_ort: bool = True,
    ) -> None:
        self.locator_model_path = Path(locator_model_path)
        self.device: str = str(device or "auto")
        self.prefer_ort: bool = bool(prefer_ort)
        self.bad_reject_thresh = float(bad_reject_thresh)
        self.score_thresh = float(score_thresh)
        self.nms_iou = float(nms_iou)
        self.input_size: int = CNN_LOCATOR_INPUT_SIZE
        self.stride: int = CNN_LOCATOR_STRIDE

        self._net: Optional[Union[_OrtOnnxNet, cv2.dnn.Net]] = None
        self._output_names: List[str] = []
        self._torch = None
        self._torch_model = None
        self._torch_device = None
        self.runtime_backend: str = "opencv_dnn"
        self.execution_provider: str = "cpu"
        self.using_gpu: bool = False

        suffix = self.locator_model_path.suffix.lower()
        if suffix == ".onnx":
            self._net = _load_onnx_net(
                self.locator_model_path,
                device=self.device,
                dynamic_batch=False,
                prefer_ort=self.prefer_ort,
            )
            self._output_names = list(self._net.getUnconnectedOutLayersNames())
            self.runtime_backend, self.execution_provider, self.using_gpu = _resolve_onnx_runtime_meta(
                self._net
            )
        elif suffix in {".pt", ".pth"}:
            ckpt = _load_torch_checkpoint(self.locator_model_path)
            import torch
            from vision_training.cnn.models import create_locator_cnn

            base_channels = int(ckpt.get("base_channels", 32)) if isinstance(ckpt, dict) else 32
            fpn_channels = int(ckpt.get("fpn_channels", 96)) if isinstance(ckpt, dict) else 96
            self.input_size = int(ckpt.get("input_size", CNN_LOCATOR_INPUT_SIZE)) if isinstance(ckpt, dict) else CNN_LOCATOR_INPUT_SIZE
            self.stride = int(ckpt.get("stride", CNN_LOCATOR_STRIDE)) if isinstance(ckpt, dict) else CNN_LOCATOR_STRIDE
            state_dict = _extract_state_dict(ckpt)
            model = create_locator_cnn(base_channels=base_channels, fpn_channels=fpn_channels)
            model.load_state_dict(state_dict)
            torch_dev, self.execution_provider, self.using_gpu = _resolve_torch_device(
                self.device, torch
            )
            model.to(torch_dev)
            model.eval()
            self._torch = torch
            self._torch_model = model
            self._torch_device = torch_dev
            self.runtime_backend = "torch"
        else:
            raise ValueError(
                f"Unsupported locator model extension '{suffix}': {self.locator_model_path}"
            )

        if tile_classifier is not None:
            self.tile_classifier: Optional[TileCnnBackend] = tile_classifier
        elif tile_model_path is not None:
            self.tile_classifier = TileCnnBackend(
                Path(tile_model_path),
                labels_path=labels_path,
                device=self.device,
                bad_threshold=self.bad_reject_thresh,
                prefer_ort=self.prefer_ort,
            )
        else:
            self.tile_classifier = None

    def _forward_heads(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nchw = _letterbox_bgr_to_nchw_batch(
            [img_bgr], size=self.input_size, pad_color=CNN_PAD_COLOR
        )

        if self._net is not None:
            if isinstance(self._net, _OrtOnnxNet):
                raw_outs: Union[List[np.ndarray], np.ndarray] = self._net.run(
                    nchw, self._output_names or None
                )
            else:
                self._net.setInput(nchw)
                raw_outs = self._net.forward(self._output_names) if self._output_names else [self._net.forward()]
            if not isinstance(raw_outs, (list, tuple)):
                raw_outs = [raw_outs]
            hm_logits = box_pred = None
            for out in raw_outs:
                arr = np.asarray(out, dtype=np.float32)
                if arr.ndim == 4 and arr.shape[1] == 1:
                    hm_logits = arr
                elif arr.ndim == 4 and arr.shape[1] == 4:
                    box_pred = arr
            if hm_logits is None or box_pred is None:
                if len(raw_outs) == 2:
                    hm_logits = np.asarray(raw_outs[0], dtype=np.float32)
                    box_pred = np.asarray(raw_outs[1], dtype=np.float32)
                else:
                    raise RuntimeError(
                        f"Could not match ONNX locator outputs: shapes={[np.asarray(x).shape for x in raw_outs]}"
                    )
            return hm_logits, box_pred

        assert self._torch is not None and self._torch_model is not None
        with self._torch.no_grad():
            hm_t, box_t = self._torch_model(
                self._torch.from_numpy(nchw).to(self._torch_device)
            )
        return (
            hm_t.cpu().numpy().astype(np.float32),
            box_t.cpu().numpy().astype(np.float32),
        )

    def locate(
        self,
        img_bgr: np.ndarray,
        score_thresh: Optional[float] = None,
        nms_iou: Optional[float] = None,
    ) -> List[LocatorBox]:
        """定位输入图像中所有麻将牌候选框（返回原图坐标下的 LocatorBox 列表）。"""
        if img_bgr is None or img_bgr.size == 0:
            return []
        eff_score = self.score_thresh if score_thresh is None else float(score_thresh)
        eff_iou = self.nms_iou if nms_iou is None else float(nms_iou)
        orig_h, orig_w = img_bgr.shape[:2]
        hm_logits, box_pred = self._forward_heads(img_bgr)
        return decode_locator_outputs(
            hm_logits=hm_logits,
            box_pred=box_pred,
            orig_hw=(orig_h, orig_w),
            score_thresh=eff_score,
            nms_iou=eff_iou,
            stride=self.stride,
            input_size=self.input_size,
        )

    def detect(
        self,
        img_bgr: np.ndarray,
        score_thresh: Optional[float] = None,
        nms_iou: Optional[float] = None,
        batch_size: int = CNN_TILE_DEFAULT_BATCH_SIZE,
    ) -> List[TileDetection]:
        """两阶段扁平检测：先定位牌框，再调用单牌分类器识别牌面并过滤 `bad` 误检。"""
        if img_bgr is None or img_bgr.size == 0:
            return []
        boxes = self.locate(img_bgr, score_thresh=score_thresh, nms_iou=nms_iou)
        if not boxes:
            return []
        if self.tile_classifier is None:
            return [
                TileDetection(
                    x1=b.x1,
                    y1=b.y1,
                    x2=b.x2,
                    y2=b.y2,
                    label="tile",
                    confidence=b.score,
                    det_score=b.score,
                    cls_score=1.0,
                )
                for b in boxes
            ]

        orig_h, orig_w = img_bgr.shape[:2]
        crops: List[Optional[np.ndarray]] = []
        for b in boxes:
            ix1 = max(0, min(orig_w - 1, int(math.floor(b.x1))))
            iy1 = max(0, min(orig_h - 1, int(math.floor(b.y1))))
            ix2 = max(ix1 + 1, min(orig_w, int(math.ceil(b.x2))))
            iy2 = max(iy1 + 1, min(orig_h, int(math.ceil(b.y2))))
            crop = img_bgr[iy1:iy2, ix1:ix2]
            crops.append(crop if (crop.shape[0] >= 4 and crop.shape[1] >= 4) else None)

        summaries = _call_predict_probs_summary_batch(
            self.tile_classifier, crops, batch_size=batch_size
        )
        detections: List[TileDetection] = []
        for b, crop, (_, _, bad_prob, best_tile, tile_prob, _) in zip(boxes, crops, summaries):
            if crop is None or bad_prob >= self.bad_reject_thresh:
                continue
            combined_conf = float(math.sqrt(max(0.0, b.score) * max(0.0, tile_prob)))
            detections.append(
                TileDetection(
                    x1=b.x1,
                    y1=b.y1,
                    x2=b.x2,
                    y2=b.y2,
                    label=best_tile,
                    confidence=combined_conf,
                    det_score=b.score,
                    cls_score=tile_prob,
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


def _cnn_suit_color(code: str) -> Tuple[int, int, int]:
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
    """在原图上绘制扁平 CNN 检测框、MPSZ 标签、置信度与汇总横幅。"""
    vis = img_bgr.copy()
    h, w = vis.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        ix1 = max(0, min(w - 1, int(round(x1))))
        iy1 = max(0, min(h - 1, int(round(y1))))
        ix2 = max(0, min(w - 1, int(round(x2))))
        iy2 = max(0, min(h - 1, int(round(y2))))
        color = _cnn_suit_color(det.code)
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


# ============================================================================
# 日麻牌理向听计算与最优切牌建议
# ============================================================================

# 34种麻将牌编码：
# 0..8:  1m..9m (万)
# 9..17: 1p..9p (筒)
# 18..26: 1s..9s (条)
# 27..33: 1z..7z (东 南 西 北 白 发 中)
SUIT_OFFSETS = {"m": 0, "p": 9, "s": 18, "z": 27}
ORPHAN_INDICES = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
HONOR_NAMES = ("东", "南", "西", "北", "白", "发", "中")
_POW5: Tuple[int, ...] = (1, 5, 25, 125, 625, 3125, 15625, 78125, 390625)
_IS_ORPHAN: Tuple[bool, ...] = tuple(i in ORPHAN_INDICES for i in range(34))
_CODE_TO_IDX: Dict[str, int] = {
    **{f"{d}m": d - 1 for d in range(1, 10)},
    **{f"{d}p": 9 + d - 1 for d in range(1, 10)},
    **{f"{d}s": 18 + d - 1 for d in range(1, 10)},
    **{f"{d}z": 27 + d - 1 for d in range(1, 8)},
    "0m": 4,
    "0p": 13,
    "0s": 22,
}

# 用于识别并清理上一次运行自动追加在注释末尾的统计标签，保证重复运行不叠加
AUTO_INFO_RE = re.compile(
    r"\s*\[(?:已自摸和牌|(?:听牌|\d+向听)(?:/(?:空听|无进张))?,\s*进张\d+张|错误:[^\]]*)\]\s*$"
)


def tile_to_str(idx: int, chinese: bool = True) -> str:
    """将 0..33 牌索引转换为可读字符串。"""
    if idx < 9:
        return f"{idx + 1}万" if chinese else f"{idx + 1}m"
    if idx < 18:
        return f"{idx - 8}筒" if chinese else f"{idx - 8}p"
    if idx < 27:
        return f"{idx - 17}条" if chinese else f"{idx - 17}s"
    return HONOR_NAMES[idx - 27] if chinese else f"{idx - 26}z"


def parse_tiles(notation: str) -> List[int]:
    """
    解析 MPSZ 格式的手牌字符串，返回长度为 34 的计数数组（兼容赤五 0m/0p/0s 自动按 5 计数）。
    例如: "123m456p789s1122z" 或 "12306m456p789s112z"
    """
    counts = [0] * 34
    digits: List[int] = []

    for ch in notation.replace(" ", "").lower():
        if ch.isdigit():
            digits.append(int(ch))
        elif ch in SUIT_OFFSETS:
            if not digits:
                raise ValueError(f"花色 '{ch}' 前缺少数字")
            offset = SUIT_OFFSETS[ch]
            max_num = 7 if ch == "z" else 9
            for d in digits:
                if d == 0 and ch in ("m", "p", "s"):
                    d = 5
                if not (1 <= d <= max_num):
                    raise ValueError(f"无效的牌: {d}{ch}")
                counts[offset + d - 1] += 1
            digits.clear()
        else:
            raise ValueError(f"无法识别的字符: '{ch}'")

    if digits:
        raise ValueError(f"末尾数字 {digits} 缺少花色标记 (m/p/s/z)")
    return counts


def _norm_suit_code(code: int) -> int:
    """将单一数牌花色的 base-5 编码右移去除低位 0，利用平移不变性大幅压缩 DP 状态空间。"""
    if code <= 0:
        return 0
    while code % 5 == 0:
        code //= 5
    return code


def _encode_suit_counts(counts: Sequence[int], offset: int) -> int:
    """将 counts[offset : offset + 9]（每项 0..4）编码为 base-5 整数。"""
    return (
        counts[offset]
        + counts[offset + 1] * 5
        + counts[offset + 2] * 25
        + counts[offset + 3] * 125
        + counts[offset + 4] * 625
        + counts[offset + 5] * 3125
        + counts[offset + 6] * 15625
        + counts[offset + 7] * 78125
        + counts[offset + 8] * 390625
    )


@lru_cache(maxsize=None)
def _suit_dp_code(code: int) -> Tuple[Tuple[int, int], ...]:
    """
    计算已归一化（code == 0 或 code % 5 != 0）单花色 base-5 编码的帕累托最优 (面子数, 搭子数) 列表。
    利用 2*m + min(t, M - m) = m + min(m + t, M) 对 (m, m+t) 的单调性过滤被严格支配的状态。
    """
    if code == 0:
        return ((0, 0),)

    c0 = code % 5
    r1 = code // 5
    c1 = r1 % 5
    c2 = (r1 // 5) % 5

    # 快速通道：当前最低位牌与后续牌距离 >= 3（c1 == c2 == 0），无法组成顺子/两面/嵌张
    if c1 == 0 and c2 == 0:
        rest = _norm_suit_code(r1 // 25)
        sub = _suit_dp_code(rest)
        if c0 == 1:
            return sub
        if c0 == 2:
            return tuple((m, t + 1) for m, t in sub)
        if c0 == 3:
            return tuple((m + 1, t) for m, t in sub if m < 4)
        # c0 == 4: 可拆为 1 刻子 (1, 0) 或 2 对子搭子 (0, 2)
        best4 = [-1, -1, -1, -1, -1]
        for m, t in sub:
            if m < 4 and t > best4[m + 1]:
                best4[m + 1] = t
            nt = t + 2
            if nt > best4[m]:
                best4[m] = nt
        res4: List[Tuple[int, int]] = []
        max_mt4 = -1
        for m in range(4, -1, -1):
            t = best4[m]
            if t >= 0 and (m + t) > max_mt4:
                res4.append((m, t))
                max_mt4 = m + t
        return tuple(res4)

    best = [-1, -1, -1, -1, -1]

    def _merge(nc: int, dm: int, dt: int) -> None:
        while nc and (nc % 5 == 0):
            nc //= 5
        for m, t in _suit_dp_code(nc):
            nm = m + dm
            if nm <= 4:
                nt = t + dt
                if nt > best[nm]:
                    best[nm] = nt

    # 1. 刻子 (0, 0, 0)
    if c0 >= 3:
        _merge(code - 3, 1, 0)
    # 2. 顺子 (0, 1, 2)
    if c1 >= 1 and c2 >= 1:
        _merge(code - 31, 1, 0)
    # 3. 对子搭子 (0, 0)
    if c0 >= 2:
        _merge(code - 2, 0, 1)
    # 4. 两面/边张搭子 (0, 1)
    if c1 >= 1:
        _merge(code - 6, 0, 1)
    # 5. 嵌张搭子 (0, 2)
    if c2 >= 1:
        _merge(code - 26, 0, 1)
    # 6. 将当前牌作为孤张跳过
    _merge(code - 1, 0, 0)

    res: List[Tuple[int, int]] = []
    max_mt = -1
    for m in range(4, -1, -1):
        t = best[m]
        if t >= 0 and (m + t) > max_mt:
            res.append((m, t))
            max_mt = m + t
    return tuple(res)


@lru_cache(maxsize=None)
def _suit_pair_dp(
    code: int,
) -> Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]:
    """
    返回已归一化单花色 base-5 编码的 (不取雀头的帕累托 (m, t), 取 1 对雀头的帕累托 (m, t))。
    """
    if code == 0:
        return (((0, 0),), ())

    np_res = _suit_dp_code(code)

    best_wp = [-1, -1, -1, -1, -1]
    has_wp = False
    tmp = code
    p5 = 1
    while tmp:
        d = tmp % 5
        if d >= 2:
            has_wp = True
            nc = code - 2 * p5
            while nc and (nc % 5 == 0):
                nc //= 5
            for m, t in _suit_dp_code(nc):
                if t > best_wp[m]:
                    best_wp[m] = t
        tmp //= 5
        p5 *= 5

    if not has_wp:
        return (np_res, ())

    wp_list: List[Tuple[int, int]] = []
    max_mt = -1
    for m in range(4, -1, -1):
        t = best_wp[m]
        if t >= 0 and (m + t) > max_mt:
            wp_list.append((m, t))
            max_mt = m + t
    return (np_res, tuple(wp_list))


def _honor_pair_dp(
    counts: Sequence[int],
) -> Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]:
    """O(1) 计算字牌（索引 27..33）在不取雀头与取 1 对雀头下的帕累托 (m, t) 组合。"""
    h_m = 0
    h_t = 0
    has2 = False
    has3 = False
    has4 = False
    for i in range(27, 34):
        x = counts[i]
        if x == 2:
            h_t += 1
            has2 = True
        elif x == 3:
            h_m += 1
            has3 = True
        elif x == 4:
            h_m += 1
            has4 = True
    np_z = ((h_m, h_t),)
    if has2 and has4:
        return (np_z, ((h_m, h_t - 1), (h_m - 1, h_t + 1)))
    if has2:
        return (np_z, ((h_m, h_t - 1),))
    if has4:
        return (np_z, ((h_m - 1, h_t + 1),))
    if has3:
        return (np_z, ((h_m - 1, h_t),))
    return (np_z, ())


def _combine_pair_groups(
    a: Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]],
    b: Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]],
) -> Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]:
    """合并两组花色的 (无雀头, 含雀头) 帕累托前沿。"""
    a_np, a_wp = a
    b_np, b_wp = b

    best_np = [-1, -1, -1, -1, -1]
    for m1, t1 in a_np:
        for m2, t2 in b_np:
            m = m1 + m2
            if m <= 4:
                t = t1 + t2
                if t > best_np[m]:
                    best_np[m] = t
    np_list: List[Tuple[int, int]] = []
    max_mt = -1
    for m in range(4, -1, -1):
        t = best_np[m]
        if t >= 0 and (m + t) > max_mt:
            np_list.append((m, t))
            max_mt = m + t

    if not a_wp and not b_wp:
        return (tuple(np_list), ())

    best_wp = [-1, -1, -1, -1, -1]
    for m1, t1 in a_wp:
        for m2, t2 in b_np:
            m = m1 + m2
            if m <= 4:
                t = t1 + t2
                if t > best_wp[m]:
                    best_wp[m] = t
    for m1, t1 in a_np:
        for m2, t2 in b_wp:
            m = m1 + m2
            if m <= 4:
                t = t1 + t2
                if t > best_wp[m]:
                    best_wp[m] = t
    wp_list: List[Tuple[int, int]] = []
    max_mt = -1
    for m in range(4, -1, -1):
        t = best_wp[m]
        if t >= 0 and (m + t) > max_mt:
            wp_list.append((m, t))
            max_mt = m + t

    return (tuple(np_list), tuple(wp_list))


def _min_shanten_from_two(
    a_np: Tuple[Tuple[int, int], ...],
    a_wp: Tuple[Tuple[int, int], ...],
    b_np: Tuple[Tuple[int, int], ...],
    b_wp: Tuple[Tuple[int, int], ...],
    max_melds: int,
) -> int:
    """由两组互补花色前沿直接求标准胡牌型最小向听数（零字典分配）。"""
    two_m = 2 * max_melds
    best = two_m
    for m1, t1 in a_np:
        for m2, t2 in b_np:
            m = m1 + m2
            t = t1 + t2
            rem = max_melds - m
            eff_t = t if t < rem else rem
            s = two_m - 2 * m - eff_t
            if s < best:
                best = s
    two_m_p = two_m - 1
    for m1, t1 in a_wp:
        for m2, t2 in b_np:
            m = m1 + m2
            t = t1 + t2
            rem = max_melds - m
            eff_t = t if t < rem else rem
            s = two_m_p - 2 * m - eff_t
            if s < best:
                best = s
    for m1, t1 in a_np:
        for m2, t2 in b_wp:
            m = m1 + m2
            t = t1 + t2
            rem = max_melds - m
            eff_t = t if t < rem else rem
            s = two_m_p - 2 * m - eff_t
            if s < best:
                best = s
    return best


@lru_cache(maxsize=None)
def _suit_dp(counts: Tuple[int, ...]) -> Tuple[Tuple[int, int], ...]:
    """
    计算单一数牌花色(9张牌)所有帕累托最优的 (面子数, 搭子数) 组合。
    兼容外部直接调用；常规合法牌数（每张 0..4 且总张数 <= 14）直接委托至 base-5 极速 DP。
    """
    if len(counts) == 9 and max(counts) <= 4 and min(counts) >= 0 and sum(counts) <= 14:
        return _suit_dp_code(_norm_suit_code(_encode_suit_counts(counts, 0)))

    idx = -1
    for i, c in enumerate(counts):
        if c > 0:
            idx = i
            break
    if idx == -1:
        return ((0, 0),)

    best: Dict[int, int] = {}

    def merge(sub_res: Tuple[Tuple[int, int], ...], dm: int, dt: int) -> None:
        for m, t in sub_res:
            nm, nt = m + dm, t + dt
            if nm not in best or nt > best[nm]:
                best[nm] = nt

    arr = list(counts)
    if arr[idx] >= 3:
        arr[idx] -= 3
        merge(_suit_dp(tuple(arr)), 1, 0)
        arr[idx] += 3
    if idx <= 6 and arr[idx + 1] >= 1 and arr[idx + 2] >= 1:
        arr[idx] -= 1
        arr[idx + 1] -= 1
        arr[idx + 2] -= 1
        merge(_suit_dp(tuple(arr)), 1, 0)
        arr[idx] += 1
        arr[idx + 1] += 1
        arr[idx + 2] += 1
    if arr[idx] >= 2:
        arr[idx] -= 2
        merge(_suit_dp(tuple(arr)), 0, 1)
        arr[idx] += 2
    if idx <= 7 and arr[idx + 1] >= 1:
        arr[idx] -= 1
        arr[idx + 1] -= 1
        merge(_suit_dp(tuple(arr)), 0, 1)
        arr[idx] += 1
        arr[idx + 1] += 1
    if idx <= 6 and arr[idx + 2] >= 1:
        arr[idx] -= 1
        arr[idx + 2] -= 1
        merge(_suit_dp(tuple(arr)), 0, 1)
        arr[idx] += 1
        arr[idx + 2] += 1
    arr[idx] -= 1
    merge(_suit_dp(tuple(arr)), 0, 0)
    arr[idx] += 1
    return tuple(best.items())


def standard_shanten(counts: List[int]) -> int:
    """计算标准胡牌型 (max_melds 组面子 + 1 对雀头) 的向听数。"""
    total = sum(counts)
    max_melds = total // 3

    if total <= 14 and max(counts) <= 4 and min(counts) >= 0:
        gm = _suit_pair_dp(_norm_suit_code(_encode_suit_counts(counts, 0)))
        gp = _suit_pair_dp(_norm_suit_code(_encode_suit_counts(counts, 9)))
        gs = _suit_pair_dp(_norm_suit_code(_encode_suit_counts(counts, 18)))
        gz = _honor_pair_dp(counts)
        gmp = _combine_pair_groups(gm, gp)
        gsz = _combine_pair_groups(gs, gz)
        return _min_shanten_from_two(gmp[0], gmp[1], gsz[0], gsz[1], max_melds)

    def evaluate(c: List[int], has_pair: int) -> int:
        res_m = _suit_dp(tuple(c[0:9]))
        res_p = _suit_dp(tuple(c[9:18]))
        res_s = _suit_dp(tuple(c[18:27]))
        h_m = sum(x // 3 for x in c[27:34])
        h_t = sum(1 for x in c[27:34] if x == 2)
        mp: Dict[int, int] = {}
        for m1, t1 in res_m:
            for m2, t2 in res_p:
                m, t = m1 + m2, t1 + t2
                if m not in mp or t > mp[m]:
                    mp[m] = t
        best = 2 * max_melds
        for m1, t1 in mp.items():
            for m2, t2 in res_s:
                m = m1 + m2 + h_m
                t = t1 + t2 + h_t
                eff_t = min(t, max_melds - m)
                shanten = 2 * max_melds - 2 * m - eff_t - has_pair
                if shanten < best:
                    best = shanten
        return best

    min_shanten = evaluate(counts, has_pair=0)
    for i in range(34):
        if counts[i] >= 2:
            counts[i] -= 2
            s = evaluate(counts, has_pair=1)
            if s < min_shanten:
                min_shanten = s
            counts[i] += 2
    return min_shanten


def seven_pairs_shanten(counts: List[int], allow_four_as_two_pairs: bool = False) -> int:
    """
    计算七对子向听数（仅限门前清 13/14 张牌）。
    allow_four_as_two_pairs=False: 日麻规则（不允许4张相同算两对）
    allow_four_as_two_pairs=True:  国标/川麻规则（允许龙七对/豪华七对）
    """
    if allow_four_as_two_pairs:
        pairs = sum(c // 2 for c in counts)
        return 6 - pairs

    pairs = sum(1 for c in counts if c >= 2)
    unique_types = sum(1 for c in counts if c >= 1)
    return 6 - pairs + max(0, 7 - unique_types)


def thirteen_orphans_shanten(counts: List[int]) -> int:
    """计算十三幺（国士无双）向听数（仅限门前清 13/14 张牌）。"""
    unique_orphans = sum(1 for i in ORPHAN_INDICES if counts[i] >= 1)
    has_pair = 1 if any(counts[i] >= 2 for i in ORPHAN_INDICES) else 0
    return 13 - unique_orphans - has_pair


def calculate_shanten(
    counts: List[int],
    allow_seven_pairs: bool = True,
    allow_thirteen_orphans: bool = True,
    allow_four_as_two_pairs: bool = False,
) -> int:
    """综合计算手牌的最小向听数（-1表示已和牌，0表示听牌）。"""
    total = sum(counts)
    res = standard_shanten(counts)

    # 特殊牌型仅在未副露（13张或14张）时成立
    if total in (13, 14):
        if allow_seven_pairs:
            res = min(res, seven_pairs_shanten(counts, allow_four_as_two_pairs))
        if allow_thirteen_orphans:
            res = min(res, thirteen_orphans_shanten(counts))

    return res


@dataclass
class DiscardOption:
    discard_idx: int
    shanten: int
    ukeire_count: int                    # 有效进张总张数（扣除已知牌）
    ukeire_tiles: List[Tuple[int, int]]  # [(牌索引, 牌山剩余张数), ...]


@dataclass
class DiscardAdviceResult:
    """整合到识别结果中的切牌建议"""
    hand_mpsz: str
    drawn_mpsz: str
    visible_mpsz: str
    is_win: bool = False
    options: List[DiscardOption] = field(default_factory=list)
    current_shanten: Optional[int] = None   # 非 3n+2（如 13 张等待态）时的当前向听数
    best_discard_str: str = ""              # 如 "8s" 或 "2s/6s" 或 "和牌"
    best_info_str: str = ""                 # 如 "[听牌, 进张11张]"
    note: Optional[str] = None              # 提示或异常原因（如非摸牌回合、牌数异常或可见牌截断提示）


@lru_cache(maxsize=256)
def _recommend_discard_counts_cached(
    full_counts_t: Tuple[int, ...],
    seen_counts_t: Tuple[int, ...],
    allow_seven_pairs: bool,
    allow_thirteen_orphans: bool,
    allow_four_as_two_pairs: bool,
) -> Tuple[bool, Tuple[Tuple[int, int, int, Tuple[Tuple[int, int], ...]], ...]]:
    """
    核心切牌建议精确引擎（按计数元组缓存，供 recommend_discard 与识别流水线直接复用）：
    - 仅更新发生变化的单花色并复用其余 3 门预合并前沿，彻底消除 14x34 次全手重算；
    - 七对与国士无双使用 O(1) 增量计数更新；
    - 返回不可变元组，外部包装为独立 DiscardOption 列表防止调用方污染缓存。
    """
    full = list(full_counts_t)
    total = sum(full)
    max_melds = total // 3
    use_special = total == 14

    codes = [
        _encode_suit_counts(full, 0),
        _encode_suit_counts(full, 9),
        _encode_suit_counts(full, 18),
    ]
    base_g = (
        _suit_pair_dp(_norm_suit_code(codes[0])),
        _suit_pair_dp(_norm_suit_code(codes[1])),
        _suit_pair_dp(_norm_suit_code(codes[2])),
        _honor_pair_dp(full),
    )

    base_c_ge2 = 0
    base_c_div2 = 0
    base_c_uniq = 0
    base_k_uniq = 0
    base_k_pairs = 0
    if use_special:
        for i, c in enumerate(full):
            if c >= 1:
                base_c_uniq += 1
                if c >= 2:
                    base_c_ge2 += 1
                    base_c_div2 += c // 2
                if _IS_ORPHAN[i]:
                    base_k_uniq += 1
                    if c >= 2:
                        base_k_pairs += 1

    g01_base = _combine_pair_groups(base_g[0], base_g[1])
    g23_base = _combine_pair_groups(base_g[2], base_g[3])
    current_shanten = _min_shanten_from_two(
        g01_base[0], g01_base[1], g23_base[0], g23_base[1], max_melds
    )
    if use_special:
        if allow_seven_pairs:
            s7 = (
                (6 - base_c_div2)
                if allow_four_as_two_pairs
                else (6 - base_c_ge2 + (7 - base_c_uniq if base_c_uniq < 7 else 0))
            )
            if s7 < current_shanten:
                current_shanten = s7
        if allow_thirteen_orphans:
            s13 = 13 - base_k_uniq - (1 if base_k_pairs > 0 else 0)
            if s13 < current_shanten:
                current_shanten = s13

    if current_shanten == -1:
        return (True, ())

    avail_draws: List[Tuple[int, int]] = [
        (t, 4 - seen_counts_t[t]) for t in range(34) if seen_counts_t[t] < 4
    ]

    # 预计算每张潜在进张对未变动花色产生的 (np, wp)，跨 14 种切牌直接 O(1) 复用
    base_plus_t: List[Optional[Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]]] = [None] * 27
    for t, _ in avail_draws:
        if t < 27:
            st = t // 9
            r = t - st * 9
            base_off = st * 9
            lo = base_off if r < 2 else t - 2
            hi = base_off + 8 if r > 6 else t + 2
            has_near = False
            for k in range(lo, hi + 1):
                if full[k] > 0:
                    has_near = True
                    break
            if has_near:
                base_plus_t[t] = _suit_pair_dp(_norm_suit_code(codes[st] + _POW5[r]))

    raw_options: List[Tuple[int, int, int, Tuple[Tuple[int, int], ...]]] = []

    for d in range(34):
        cd_before = full[d]
        if cd_before == 0:
            continue

        full[d] = cd_before - 1
        sd = d // 9
        old_code_d = 0
        if sd < 3:
            old_code_d = codes[sd]
            codes[sd] = old_code_d - _POW5[d - sd * 9]
            g_d = _suit_pair_dp(_norm_suit_code(codes[sd]))
        else:
            g_d = _honor_pair_dp(full)

        cur_g0 = g_d if sd == 0 else base_g[0]
        cur_g1 = g_d if sd == 1 else base_g[1]
        cur_g2 = g_d if sd == 2 else base_g[2]
        cur_g3 = g_d if sd == 3 else base_g[3]

        g01 = _combine_pair_groups(cur_g0, cur_g1)
        g23 = _combine_pair_groups(cur_g2, cur_g3)
        after_std = _min_shanten_from_two(g01[0], g01[1], g23[0], g23[1], max_melds)
        after_shanten = after_std

        a_c_ge2 = 0
        a_c_div2 = 0
        a_c_uniq = 0
        a_k_uniq = 0
        a_k_pairs = 0
        if use_special:
            a_c_ge2 = base_c_ge2 - (1 if cd_before == 2 else 0)
            a_c_div2 = base_c_div2 - (1 if (cd_before == 2 or cd_before == 4) else 0)
            a_c_uniq = base_c_uniq - (1 if cd_before == 1 else 0)
            if _IS_ORPHAN[d]:
                a_k_uniq = base_k_uniq - (1 if cd_before == 1 else 0)
                a_k_pairs = base_k_pairs - (1 if cd_before == 2 else 0)
            else:
                a_k_uniq = base_k_uniq
                a_k_pairs = base_k_pairs
            if allow_seven_pairs:
                a_s7 = (
                    (6 - a_c_div2)
                    if allow_four_as_two_pairs
                    else (6 - a_c_ge2 + (7 - a_c_uniq if a_c_uniq < 7 else 0))
                )
                if a_s7 < after_shanten:
                    after_shanten = a_s7
            if allow_thirteen_orphans:
                a_s13 = 13 - a_k_uniq - (1 if a_k_pairs > 0 else 0)
                if a_s13 < after_shanten:
                    after_shanten = a_s13

        others = (
            _combine_pair_groups(cur_g1, g23),
            _combine_pair_groups(cur_g0, g23),
            _combine_pair_groups(g01, cur_g3),
            _combine_pair_groups(g01, cur_g2),
        )

        ukeire_tiles: List[Tuple[int, int]] = []
        ukeire_total = 0

        for t, remaining in avail_draws:
            if t == d:
                next_shanten = current_shanten
            else:
                st = t // 9
                if st == 3:
                    if full[t] == 0:
                        next_std = after_std
                    else:
                        full[t] += 1
                        gt = _honor_pair_dp(full)
                        full[t] -= 1
                        o_np, o_wp = others[3]
                        next_std = _min_shanten_from_two(gt[0], gt[1], o_np, o_wp, max_melds)
                else:
                    if codes[st] == 0:
                        next_std = after_std
                    else:
                        r = t - st * 9
                        base_off = st * 9
                        lo = base_off if r < 2 else t - 2
                        hi = base_off + 8 if r > 6 else t + 2
                        has_near = False
                        for k in range(lo, hi + 1):
                            if full[k] > 0:
                                has_near = True
                                break
                        if not has_near:
                            next_std = after_std
                        else:
                            if st != sd:
                                gt_cached = base_plus_t[t]
                                gt = (
                                    gt_cached
                                    if gt_cached is not None
                                    else _suit_pair_dp(_norm_suit_code(codes[st] + _POW5[r]))
                                )
                            else:
                                gt = _suit_pair_dp(_norm_suit_code(codes[st] + _POW5[r]))
                            o_np, o_wp = others[st]
                            next_std = _min_shanten_from_two(gt[0], gt[1], o_np, o_wp, max_melds)

                next_shanten = next_std
                if use_special and next_shanten >= after_shanten:
                    ct = full[t]
                    if allow_seven_pairs:
                        if allow_four_as_two_pairs:
                            n_s7 = 6 - (a_c_div2 + (1 if (ct == 1 or ct == 3) else 0))
                        else:
                            n_pairs = a_c_ge2 + (1 if ct == 1 else 0)
                            n_uniq = a_c_uniq + (1 if ct == 0 else 0)
                            n_s7 = 6 - n_pairs + (7 - n_uniq if n_uniq < 7 else 0)
                        if n_s7 < next_shanten:
                            next_shanten = n_s7
                    if allow_thirteen_orphans and next_shanten >= after_shanten:
                        if _IS_ORPHAN[t]:
                            n_ku = a_k_uniq + (1 if ct == 0 else 0)
                            n_kp = 1 if (a_k_pairs > 0 or ct == 1) else 0
                            n_s13 = 13 - n_ku - n_kp
                        else:
                            n_s13 = 13 - a_k_uniq - (1 if a_k_pairs > 0 else 0)
                        if n_s13 < next_shanten:
                            next_shanten = n_s13

            if next_shanten < after_shanten:
                ukeire_tiles.append((t, remaining))
                ukeire_total += remaining

        full[d] = cd_before
        if sd < 3:
            codes[sd] = old_code_d

        raw_options.append((d, after_shanten, ukeire_total, tuple(ukeire_tiles)))

    # 排序规则：
    # 1. 有效向听数越小越好（若进张数为 0 属于“空听/死向听”，惩罚 +1）
    # 2. 有效进张总张数越多越好
    # 3. 进张种类数越多越好
    raw_options.sort(
        key=lambda o: (
            o[1] + (1 if o[2] == 0 else 0),
            -o[2],
            -len(o[3]),
        )
    )
    return (False, tuple(raw_options))


def _recommend_discard_counts(
    full_counts: Sequence[int],
    visible_counts: Sequence[int],
    allow_seven_pairs: bool = True,
    allow_thirteen_orphans: bool = True,
    allow_four_as_two_pairs: bool = False,
) -> Tuple[bool, List[DiscardOption]]:
    """基于 34 维计数数组校验并计算最优切牌建议（返回独立可变 DiscardOption 列表）。"""
    total = sum(full_counts)
    if total % 3 != 2 or not (2 <= total <= 14):
        raise ValueError(f"摸牌后的手牌总数应为 3n+2（通常为14张），当前为 {total} 张")

    seen_counts = tuple(full_counts[i] + visible_counts[i] for i in range(34))
    for i, c in enumerate(seen_counts):
        if c > 4:
            raise ValueError(f"牌 {tile_to_str(i)} 总数超过 4 张（当前 {c} 张）")

    is_win, raw_options = _recommend_discard_counts_cached(
        tuple(full_counts),
        seen_counts,
        allow_seven_pairs,
        allow_thirteen_orphans,
        allow_four_as_two_pairs,
    )
    if is_win:
        return True, []
    return False, [
        DiscardOption(
            discard_idx=d,
            shanten=sh,
            ukeire_count=uk_cnt,
            ukeire_tiles=list(uk_tiles),
        )
        for d, sh, uk_cnt, uk_tiles in raw_options
    ]


def recommend_discard(
    hand: str,
    drawn: str = "",
    visible: str = "",
    allow_seven_pairs: bool = True,
    allow_thirteen_orphans: bool = True,
    allow_four_as_two_pairs: bool = False,
) -> Tuple[bool, List[DiscardOption]]:
    """
    分析手牌 + 新摸牌，返回 (是否已自摸和牌, 按优劣排序的切牌建议列表)。

    参数:
        hand:    原有手牌 (如 13 张)，或已合并摸牌的 14 张手牌
        drawn:   新摸入的 1 张牌 (如 "4s")；若已包含在 hand 中则留空
        visible: 场上其他已现牌（牌河、他人副露等），用于精确扣减剩余进张
    """
    full_counts = parse_tiles(hand)
    if drawn:
        drawn_counts = parse_tiles(drawn)
        if sum(drawn_counts) != 1:
            raise ValueError("drawn 参数必须恰好为 1 张牌")
        for i in range(34):
            full_counts[i] += drawn_counts[i]

    visible_counts = parse_tiles(visible) if visible else [0] * 34
    return _recommend_discard_counts(
        full_counts,
        visible_counts,
        allow_seven_pairs=allow_seven_pairs,
        allow_thirteen_orphans=allow_thirteen_orphans,
        allow_four_as_two_pairs=allow_four_as_two_pairs,
    )


def print_analysis(hand: str, drawn: str = "", visible: str = "", top_k: int = 5) -> None:
    is_win, options = recommend_discard(hand, drawn, visible)
    print(f"手牌: {hand}" + (f"  +  摸入: {drawn}" if drawn else ""))
    if visible:
        print(f"已现牌: {visible}")

    if is_win:
        print("结论: 已自摸和牌！")
        return

    print(f"\n最优切牌建议（前 {min(top_k, len(options))} 项）：")
    for rank, opt in enumerate(options[:top_k], start=1):
        status = "听牌" if opt.shanten == 0 else f"{opt.shanten}向听"
        if opt.ukeire_count == 0:
            status += "（空听/无进张）"
        print(
            f"{rank}. 打 {tile_to_str(opt.discard_idx):<3} -> "
            f"[{status}] 有效进张 {opt.ukeire_count:>2} 张"
        )


def _parse_input_expr(expr: str) -> Tuple[str, str, str]:
    """解析 '手牌 [+ 摸牌] [| 已现牌]'，返回 (hand, drawn, visible)。"""
    if expr.count("|") > 1:
        raise ValueError("只能包含一个 '|'")
    hand_part, _, visible_part = expr.partition("|")

    if hand_part.count("+") > 1:
        raise ValueError("只能包含一个 '+'")
    hand_str, has_plus, drawn_str = hand_part.partition("+")

    hand = "".join(hand_str.split())
    drawn = "".join(drawn_str.split())
    visible = "".join(visible_part.split())

    if not hand:
        raise ValueError("缺少手牌")
    if has_plus and not drawn:
        raise ValueError("'+' 后缺少摸入牌")

    return hand, drawn, visible


def _format_best_result(is_win: bool, options: List[DiscardOption]) -> Tuple[str, str]:
    """
    返回 (牌码结果, 注释后的状态信息)。
    例如: ("8s", "[听牌, 进张11张]") 或 ("2s/6s", "[听牌, 进张6张]")
    """
    if is_win:
        return "和牌", "[已自摸和牌]"

    best = options[0]
    best_eff_shanten = best.shanten + (1 if best.ukeire_count == 0 else 0)

    # 收集向听数与进张数完全并列的最优切牌（使用 MPSZ 编码）
    best_tiles = [
        tile_to_str(opt.discard_idx, chinese=False)
        for opt in options
        if (opt.shanten + (1 if opt.ukeire_count == 0 else 0)) == best_eff_shanten
        and opt.ukeire_count == best.ukeire_count
    ]
    discard_str = "/".join(best_tiles)

    status = "听牌" if best.shanten == 0 else f"{best.shanten}向听"
    if best.ukeire_count == 0:
        status += "/空听" if best.shanten == 0 else "/无进张"

    info_str = f"[{status}, 进张{best.ukeire_count}张]"
    return discard_str, info_str


def analyze_file_inplace(
    file_path: str | Path,
    allow_seven_pairs: bool = True,
    allow_thirteen_orphans: bool = True,
    allow_four_as_two_pairs: bool = False,
) -> Tuple[int, int]:
    """
    原地读取并更新文本文件：
    格式为 `手牌 [+ 摸牌] [| 已现牌] => 8s # 原注释 [听牌, 进张11张]`
    """
    path = Path(file_path)
    original_lines = path.read_text(encoding="utf-8").splitlines()
    updated_lines: List[str] = []
    ok_count = 0
    err_count = 0

    for raw_line in original_lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            updated_lines.append(raw_line)
            continue

        # 1. 分离行尾注释，并剥离上次自动写入的 [...] 状态信息，保留用户原注释
        before_comment, _, raw_comment = raw_line.partition("#")
        user_comment = AUTO_INFO_RE.sub("", raw_comment).strip()

        # 2. 剥离上次写入的 '=> ...' 结果，提取原始手牌输入
        expr = before_comment.partition("=>")[0].strip()
        if not expr:
            updated_lines.append(raw_line)
            continue

        try:
            hand, drawn, visible = _parse_input_expr(expr)
            is_win, options = recommend_discard(
                hand=hand,
                drawn=drawn,
                visible=visible,
                allow_seven_pairs=allow_seven_pairs,
                allow_thirteen_orphans=allow_thirteen_orphans,
                allow_four_as_two_pairs=allow_four_as_two_pairs,
            )
            discard_str, info_str = _format_best_result(is_win, options)
            ok_count += 1
        except ValueError as exc:
            discard_str = "ERR"
            info_str = f"[错误: {exc}]"
            err_count += 1

        comment_text = f"{user_comment} {info_str}" if user_comment else info_str
        updated_lines.append(f"{expr} => {discard_str} # {comment_text}")

    path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
    return ok_count, err_count


def analyze_folder(
    folder_name: str = "hands",
    pattern: str = "*",
    recursive: bool = False,
    allow_seven_pairs: bool = True,
    allow_thirteen_orphans: bool = True,
    allow_four_as_two_pairs: bool = False,
) -> Dict[Path, Tuple[int, int]]:
    """
    批量处理与当前脚本同级的 folder_name 文件夹内的全部文件，
    并将每行最优切牌结果原地写回原文件。
    """
    script_dir = Path(__file__).resolve().parent
    target_dir = script_dir / folder_name

    if not target_dir.is_dir():
        raise FileNotFoundError(f"未找到文件夹: {target_dir}")

    iterator = target_dir.rglob(pattern) if recursive else target_dir.glob(pattern)
    files = sorted(
        p for p in iterator
        if p.is_file() and not p.name.startswith(".")
    )

    if not files:
        print(f"文件夹中未找到待处理文件: {target_dir}")
        return {}

    summary: Dict[Path, Tuple[int, int]] = {}
    for file_path in files:
        rel_name = file_path.relative_to(target_dir)
        try:
            ok, err = analyze_file_inplace(
                file_path,
                allow_seven_pairs=allow_seven_pairs,
                allow_thirteen_orphans=allow_thirteen_orphans,
                allow_four_as_two_pairs=allow_four_as_two_pairs,
            )
            summary[file_path] = (ok, err)
            print(f"[完成] {rel_name} -> 成功 {ok}，失败 {err}")
        except UnicodeDecodeError:
            print(f"[跳过] {rel_name} -> 非 UTF-8 文本文件")

    return summary


def _counts_to_mpsz(counts: Sequence[int]) -> str:
    """将 34 维计数数组直接格式化为标准排序的 MPSZ 字符串（O(34) 零排序开销）。"""
    parts: List[str] = []
    for suit_ch, offset, length in (("m", 0, 9), ("p", 9, 9), ("s", 18, 9), ("z", 27, 7)):
        digits: List[str] = []
        for i in range(length):
            cnt = counts[offset + i]
            if cnt > 0:
                digits.append(str(i + 1) * cnt)
        if digits:
            parts.append("".join(digits) + suit_ch)
    return "".join(parts)


def compute_discard_advice_from_recognition(
    result: HandRecognitionResult,
) -> Optional[DiscardAdviceResult]:
    """
    将识别出的手牌（含摸牌）以及全部四家牌河+副露可见牌直接映射为 34 维计数数组，
    传入缓存加速的牌理引擎计算最优切牌建议（避免多余字符串往返解析）。
    - 3n+2 张手牌（如 14/11/8/5/2 张）：计算自摸或完整切牌建议列表。
    - 3n+1 张手牌（如 13/10/7/4/1 张，非摸牌回合）：计算当前向听数并给出提示。
    - 若牌河/副露个别误识导致某张牌合计超过 4 张，自动将可见牌计数上限截断至 4-手牌数，避免中断建议输出。
    """
    if not result.tiles:
        return None

    full_counts = [0] * 34
    closed_counts = [0] * 34
    has_drawn_split = result.drawn_tile is not None and len(result.tiles) >= 2
    last_idx = len(result.tiles) - 1
    drawn_mpsz = ""

    for pos, tile in enumerate(result.tiles):
        idx = _CODE_TO_IDX.get(tile.code)
        if idx is None:
            hand_fb = result.mpsz_plain
            drawn_fb = result.drawn_tile.code if has_drawn_split and result.drawn_tile is not None else ""
            return DiscardAdviceResult(
                hand_mpsz=hand_fb,
                drawn_mpsz=drawn_fb,
                visible_mpsz="",
                note=f"手牌解析失败：无效的牌 '{tile.code}'",
            )
        full_counts[idx] += 1
        if has_drawn_split and pos == last_idx:
            drawn_mpsz = tile_to_str(idx, chinese=False)
        else:
            closed_counts[idx] += 1

    hand_mpsz = _counts_to_mpsz(closed_counts) if has_drawn_split else _counts_to_mpsz(full_counts)

    vis_counts = [0] * 34
    has_vis = False
    if result.rivers:
        for seat in RIVER_SEAT_ORDER:
            river = result.rivers.get(seat)
            if river is not None:
                for t in river.tiles:
                    idx = _CODE_TO_IDX.get(t.code)
                    if idx is not None:
                        vis_counts[idx] += 1
                        has_vis = True
    if result.melds:
        for seat in RIVER_SEAT_ORDER:
            mres = result.melds.get(seat)
            if mres is not None:
                for grp in mres.melds:
                    for t in grp.tiles:
                        idx = _CODE_TO_IDX.get(t.code)
                        if idx is not None:
                            vis_counts[idx] += 1
                            has_vis = True

    total = len(result.tiles)
    if any(c > 4 for c in full_counts):
        visible_mpsz = _counts_to_mpsz(vis_counts) if has_vis else ""
        over = ", ".join(f"{tile_to_str(i)}({c}张)" for i, c in enumerate(full_counts) if c > 4)
        return DiscardAdviceResult(
            hand_mpsz=hand_mpsz,
            drawn_mpsz=drawn_mpsz,
            visible_mpsz=visible_mpsz,
            note=f"手牌存在超过 4 张的牌面（{over}），可能存在识别误差，暂不计算切牌建议",
        )

    # 非摸牌回合（如 13/10/7/4/1 张）：计算当前向听数
    if total % 3 == 1 and 1 <= total <= 13:
        visible_mpsz = _counts_to_mpsz(vis_counts) if has_vis else ""
        cur_shanten = calculate_shanten(full_counts)
        status = "听牌" if cur_shanten == 0 else f"{cur_shanten}向听"
        return DiscardAdviceResult(
            hand_mpsz=hand_mpsz,
            drawn_mpsz=drawn_mpsz,
            visible_mpsz=visible_mpsz,
            current_shanten=cur_shanten,
            note=f"当前手牌 {total} 张（等待摸牌回合），当前状态：[{status}]",
        )

    if total % 3 != 2 or not (2 <= total <= 14):
        visible_mpsz = _counts_to_mpsz(vis_counts) if has_vis else ""
        return DiscardAdviceResult(
            hand_mpsz=hand_mpsz,
            drawn_mpsz=drawn_mpsz,
            visible_mpsz=visible_mpsz,
            note=f"当前手牌为 {total} 张（应为 3n+2 张才可切牌），暂不计算切牌建议",
        )

    # 校验可见牌：若因个别河牌/副露误识导致某张牌合计超过 4 张，截断可见牌上限以保证仍能输出建议
    clamp_note: Optional[str] = None
    if has_vis:
        clamped_tiles: List[str] = []
        for i in range(34):
            max_vis = max(0, 4 - full_counts[i])
            if vis_counts[i] > max_vis:
                clamped_tiles.append(tile_to_str(i))
                vis_counts[i] = max_vis
        if clamped_tiles:
            clamp_note = f"注：已现牌中 {'/'.join(clamped_tiles)} 合计超过 4 张，已按上限 4 张自动截断计算"

    eff_visible_mpsz = _counts_to_mpsz(vis_counts) if has_vis else ""

    try:
        is_win, options = _recommend_discard_counts(full_counts, vis_counts)
    except ValueError as exc:
        return DiscardAdviceResult(
            hand_mpsz=hand_mpsz,
            drawn_mpsz=drawn_mpsz,
            visible_mpsz=eff_visible_mpsz,
            note=f"无法计算切牌建议：{exc}",
        )

    discard_str, info_str = _format_best_result(is_win, options)
    return DiscardAdviceResult(
        hand_mpsz=hand_mpsz,
        drawn_mpsz=drawn_mpsz,
        visible_mpsz=eff_visible_mpsz,
        is_win=is_win,
        options=options,
        best_discard_str=discard_str,
        best_info_str=info_str,
        note=clamp_note,
    )


# ============================================================================
# 完整识别流水线与调试可视化
# ============================================================================

_LOCATOR_SEAT_CONFIGS: Tuple[Tuple[str, Optional[int], str], ...] = (
    ("self", None, "bottom"),
    ("right", cv2.ROTATE_90_CLOCKWISE, "left"),
    ("across", cv2.ROTATE_180, "top"),
    ("left", cv2.ROTATE_90_COUNTERCLOCKWISE, "right"),
)

_LOCATOR_MELD_ZONE_CFGS: Dict[str, Dict[str, float]] = {
    "self": {"y_min": 1.66, "y_max": 2.55, "x_min": 0.22, "x_max": 2.46, "anchor_min": 1.62, "tw_up": 0.194},
    "right": {"y_min": 1.56, "y_max": 2.42, "x_min": 0.08, "x_max": 2.20, "anchor_min": 1.48, "tw_up": 0.180},
    "across": {"y_min": 1.44, "y_max": 2.12, "x_min": 0.08, "x_max": 2.14, "anchor_min": 1.48, "tw_up": 0.170},
    "left": {"y_min": 1.76, "y_max": 2.72, "x_min": 0.08, "x_max": 2.32, "anchor_min": 1.48, "tw_up": 0.202},
}


def _forward_rotate_points(pts: np.ndarray, rot_code: Optional[int], size: int) -> np.ndarray:
    """将 size x size 正方形画布坐标按 rot_code 正向旋转（_inverse_rotate_points 的精确逆变换）。"""
    if rot_code is None:
        return pts.astype(np.float32, copy=True)
    out = np.empty_like(pts, dtype=np.float32)
    last = float(size - 1)
    if rot_code == cv2.ROTATE_90_CLOCKWISE:
        out[:, 0] = last - pts[:, 1]
        out[:, 1] = pts[:, 0]
    elif rot_code == cv2.ROTATE_180:
        out[:, 0] = last - pts[:, 0]
        out[:, 1] = last - pts[:, 1]
    elif rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
        out[:, 0] = pts[:, 1]
        out[:, 1] = last - pts[:, 0]
    else:
        return pts.astype(np.float32, copy=True)
    return out


def _project_stage_box_to_seat(
    bbox: Tuple[float, float, float, float],
    h_mat: np.ndarray,
    rot_code: Optional[int],
    canvas_size: int,
    center: float,
    square_size: float,
) -> Optional[Dict[str, float]]:
    """将 stage_bgr 像素框投影到指定座位的标准旋转透视坐标系，剥离透视斜切外扩并返回中心/宽高/纵横比与内切矩形。"""
    x1, y1, x2, y2 = bbox
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    pts = np.array(
        [
            [x1, cy], [x2, cy], [cx, y1], [cx, y2], [cx, cy],
            [x1, y1], [x2, y1], [x2, y2], [x1, y2],
        ],
        dtype=np.float32,
    ).reshape(1, 9, 2)
    wp = cv2.perspectiveTransform(pts, h_mat).reshape(9, 2)
    if not np.isfinite(wp).all():
        return None
    rp = _forward_rotate_points(wp, rot_code, canvas_size)
    rc_x = float(rp[4, 0])
    rc_y = float(rp[4, 1])
    if rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        mid_w = float(np.linalg.norm(rp[3] - rp[2]))
        mid_h = float(np.linalg.norm(rp[1] - rp[0]))
    else:
        mid_w = float(np.linalg.norm(rp[1] - rp[0]))
        mid_h = float(np.linalg.norm(rp[3] - rp[2]))
    if mid_w <= 1.0 or mid_h <= 1.0:
        return None

    # 投影四角在旋转规范画布中构成受透视斜切影响的平行四边形，取中间两分位构成的内切轴对齐矩形可精确剥离斜切外扩
    c_xs = sorted(float(v) for v in rp[5:9, 0])
    c_ys = sorted(float(v) for v in rp[5:9, 1])
    in_x1, in_x2 = c_xs[1], c_xs[2]
    in_y1, in_y2 = c_ys[1], c_ys[2]
    in_w = in_x2 - in_x1
    in_h = in_y2 - in_y1

    if in_w >= 0.45 * mid_w and in_w <= 1.15 * mid_w:
        wx1, wx2, cw_px = in_x1, in_x2, in_w
    else:
        wx1, wx2, cw_px = rc_x - 0.5 * mid_w, rc_x + 0.5 * mid_w, mid_w

    if in_h >= 0.45 * mid_h and in_h <= 1.15 * mid_h:
        wy1, wy2, ch_px = in_y1, in_y2, in_h
    else:
        wy1, wy2, ch_px = rc_y - 0.5 * mid_h, rc_y + 0.5 * mid_h, mid_h

    s_inv = 1.0 / max(float(square_size), 1.0)
    return {
        "ux": (0.5 * (wx1 + wx2) - center) * s_inv,
        "uy": (0.5 * (wy1 + wy2) - center) * s_inv,
        "cw_s": cw_px * s_inv,
        "ch_s": ch_px * s_inv,
        "aspect": cw_px / max(ch_px, 1e-4),
        "wx1": float(wx1),
        "wy1": float(wy1),
        "wx2": float(wx2),
        "wy2": float(wy2),
    }


def _classify_crops_with_backend(
    classifier: object,
    crops: Sequence[Optional[np.ndarray]],
    bad_reject_thresh: float,
    *,
    is_low_res: bool = False,
    batch_size: int = CNN_TILE_DEFAULT_BATCH_SIZE,
) -> List[Tuple[str, float, float, bool]]:
    """统一调用 TileCnnBackend / RiichiTileClassifier / 自定义分类器桩，返回 [(code, conf, bad_prob, is_bad), ...]。"""
    if not crops:
        return []
    if hasattr(classifier, "_predict_probs_summary_batch"):
        summaries = _call_predict_probs_summary_batch(
            classifier, crops, batch_size=batch_size
        )
        out_batch: List[Tuple[str, float, float, bool]] = []
        for crop, (_, _, bad_prob, best_tile, tile_prob, _) in zip(crops, summaries):
            invalid = crop is None or crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4
            is_bad = invalid or (float(bad_prob) >= float(bad_reject_thresh))
            out_batch.append((str(best_tile), float(tile_prob), float(bad_prob), is_bad))
        return out_batch

    out: List[Tuple[str, float, float, bool]] = []
    has_summary = hasattr(classifier, "_predict_probs_summary")
    has_predict_crop = hasattr(classifier, "predict_crop")
    for crop in crops:
        if crop is None or crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
            out.append(("5z", 0.0, 1.0, True))
            continue
        if has_summary:
            _, _, bad_prob, best_tile, tile_prob, _ = classifier._predict_probs_summary(crop)  # type: ignore[attr-defined]
            out.append((str(best_tile), float(tile_prob), float(bad_prob), float(bad_prob) >= float(bad_reject_thresh)))
        elif has_predict_crop:
            lbl, conf, bad_prob = classifier.predict_crop(crop)  # type: ignore[attr-defined]
            is_bad = (str(lbl) == CNN_BAD_CLASS) or (float(bad_prob) >= float(bad_reject_thresh))
            out.append((str(lbl), float(conf), float(bad_prob), is_bad))
        else:
            code, conf = classifier.classify_tile(crop, is_low_res=is_low_res)  # type: ignore[attr-defined]
            out.append((str(code), float(conf), 0.0, False))
    return out


def _extract_locator_warped_tile_crop(
    stage_bgr: np.ndarray,
    warp_ctx: _TableWarpContext,
    bbox_stage: Tuple[int, int, int, int],
    proj: Dict[str, float],
    rot_code: Optional[int],
    south_edge: str,
    rotate_90cw: bool,
) -> Tuple[np.ndarray, np.ndarray, float, Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int]]]:
    """从透视校正画布（越界时回退到 stage_bgr 旋转裁剪）提取正立牌面切片，返回 (raw_crop, clean_crop, face_v, quad_stage)。"""
    sh, sw = stage_bgr.shape[:2]
    canvas = warp_ctx.canvas_size
    wx1 = int(round(proj["wx1"]))
    wy1 = int(round(proj["wy1"]))
    wx2 = int(round(proj["wx2"]))
    wy2 = int(round(proj["wy2"]))
    if 0 <= wx1 < wx2 <= canvas and 0 <= wy1 < wy2 <= canvas and (wx2 - wx1) >= 10 and (wy2 - wy1) >= 10:
        raw_crop = warp_ctx.warp_bgr_rotated_roi(rot_code, wy1, wy2, wx1, wx2, pad=0, flags=cv2.INTER_CUBIC)
        quad_stage, _ = _project_warped_rect_to_stage(
            wx1, wy1, wx2, wy2, rot_code, canvas, warp_ctx.H_inv, sw, sh
        )
    else:
        ix1, iy1, ix2, iy2 = bbox_stage
        raw_patch = stage_bgr[iy1:iy2, ix1:ix2]
        raw_crop = raw_patch if rot_code is None else cv2.rotate(raw_patch, rot_code)
        quad_stage = ((ix1, iy1), (ix2, iy1), (ix2, iy2), (ix1, iy2))

    clean_crop, face_v = _trim_discard_tile_face(raw_crop, south_edge=south_edge)
    if rotate_90cw:
        clean_crop = cv2.rotate(clean_crop, cv2.ROTATE_90_CLOCKWISE)
    return raw_crop, clean_crop, float(face_v), quad_stage


def _select_locator_hand_candidates(
    stage_bgr: np.ndarray,
    boxes: Sequence[Tuple[int, int, int, int, float]],
) -> Tuple[List[int], float, float, float]:
    """基于手牌带几何尺度与高度过滤定位候选框，返回 (按 cx 排序的索引列表, ref_h, y_top_med, y_bot_med)。"""
    sh, sw = stage_bgr.shape[:2]
    broad: List[int] = []
    for idx, (x1, y1, x2, y2, _score) in enumerate(boxes):
        bw = x2 - x1
        bh = y2 - y1
        if bw < 6 or bh < 8:
            continue
        cx = 0.5 * (x1 + x2)
        if not (0.01 * sw <= cx <= 0.98 * sw):
            continue
        if y1 < 0.60 * sh or y2 < 0.72 * sh:
            continue
        if not (0.075 * sh <= bh <= 0.22 * sh):
            continue
        if not (0.025 * sw <= bw <= 0.095 * sw):
            continue
        aspect = float(bw) / float(bh)
        if not (0.45 <= aspect <= 1.05):
            continue
        broad.append(idx)

    if not broad:
        return [], 0.0, 0.0, 0.0

    # 优先以画面左中区域立牌高度作为手牌参考高度，避免右侧较小副露干扰
    left_mid_hs = [
        float(boxes[i][3] - boxes[i][1])
        for i in broad
        if 0.5 * (boxes[i][0] + boxes[i][2]) < 0.80 * sw
    ]
    ref_pool = left_mid_hs if left_mid_hs else [float(boxes[i][3] - boxes[i][1]) for i in broad]
    ref_h = float(np.percentile(ref_pool, 75))

    height_ok = [
        i for i in broad
        if (0.82 * ref_h <= float(boxes[i][3] - boxes[i][1]) <= 1.22 * ref_h)
    ]
    if not height_ok:
        return [], ref_h, 0.0, 0.0

    y_bot_med = float(np.percentile([boxes[i][3] for i in height_ok], 75))
    base_row = [i for i in height_ok if abs(float(boxes[i][3]) - y_bot_med) <= 0.28 * ref_h]
    y_top_med = (
        float(np.median([boxes[i][1] for i in base_row]))
        if base_row
        else float(np.median([boxes[i][1] for i in height_ok]))
    )

    aligned: List[int] = []
    for i in height_ok:
        _, y1, _, y2, _ = boxes[i]
        on_row = abs(float(y2) - y_bot_med) <= 0.35 * ref_h
        lifted = (
            float(y1) >= (y_top_med - 0.90 * ref_h)
            and float(y2) >= (y_top_med + 0.08 * ref_h)
            and float(y2) <= (y_bot_med + 0.25 * ref_h)
        )
        if on_row or lifted:
            aligned.append(i)

    if not aligned:
        return [], ref_h, y_top_med, y_bot_med

    aligned.sort(key=lambda i: 0.5 * (boxes[i][0] + boxes[i][2]))
    med_w = float(np.median([boxes[i][2] - boxes[i][0] for i in aligned]))

    # 去重水平中心极近的重叠候选框（保留置信度更高者）
    deduped: List[int] = []
    for idx in aligned:
        if not deduped:
            deduped.append(idx)
            continue
        prev = deduped[-1]
        cx_cur = 0.5 * (boxes[idx][0] + boxes[idx][2])
        cx_prev = 0.5 * (boxes[prev][0] + boxes[prev][2])
        if abs(cx_cur - cx_prev) < 0.45 * med_w:
            if boxes[idx][4] > boxes[prev][4]:
                deduped[-1] = idx
        else:
            deduped.append(idx)

    # 剔除远在主手牌右侧 (> 0.95 * med_w) 的离散孤立杂框
    if len(deduped) >= 2:
        while len(deduped) >= 2:
            last_i = deduped[-1]
            prev_i = deduped[-2]
            gap = float(boxes[last_i][0] - boxes[prev_i][2])
            if gap > 0.95 * med_w and float(boxes[last_i][0]) > 0.72 * sw:
                deduped.pop()
            else:
                break

    if len(deduped) > 14:
        deduped = deduped[:14]

    return deduped, ref_h, y_top_med, y_bot_med


def _prepare_locator_hand_crops(
    stage_bgr: np.ndarray,
    boxes: Sequence[Tuple[int, int, int, int, float]],
    hand_indices: Sequence[int],
) -> List[Optional[np.ndarray]]:
    """提取定位到的手牌候选框原图切片，供整桌统一批量分类。"""
    crops: List[Optional[np.ndarray]] = []
    for idx in hand_indices:
        x1, y1, x2, y2, _ = boxes[idx]
        crops.append(stage_bgr[y1:y2, x1:x2])
    return crops


def _assemble_locator_hand_tiles(
    boxes: Sequence[Tuple[int, int, int, int, float]],
    hand_indices: Sequence[int],
    crops: Sequence[Optional[np.ndarray]],
    preds: Sequence[Tuple[str, float, float, bool]],
    ref_h: float,
    y_top_med: float,
    collect_tile_crops: bool,
) -> List[DetectedTile]:
    """根据手牌分类结果执行去 bad 过滤与第 14 张摸牌间距/抬起判定。"""
    if not hand_indices:
        return []

    kept: List[Tuple[Tuple[int, int, int, int], str, float, np.ndarray]] = []
    for idx, crop, (code, conf, _bad_p, is_bad) in zip(hand_indices, crops, preds):
        if is_bad or crop is None or code not in TILE_CN_NAMES:
            continue
        x1, y1, x2, y2, _ = boxes[idx]
        kept.append(((x1, y1, x2, y2), code, conf, crop))

    if not kept:
        return []

    med_w = float(np.median([b[2] - b[0] for b, _, _, _ in kept]))
    detected: List[DetectedTile] = []
    for pos, (bbox, code, conf, crop) in enumerate(kept):
        is_drawn = False
        if pos == len(kept) - 1 and len(kept) >= 2:
            prev_x2 = kept[pos - 1][0][2]
            gap = float(bbox[0] - prev_x2)
            dy_lift = float(y_top_med) - float(bbox[1])
            if (0.14 * med_w <= gap <= 0.85 * med_w) or (
                gap >= 0.08 * med_w and ref_h > 0.0 and dy_lift >= 0.15 * ref_h
            ):
                is_drawn = True
        detected.append(
            DetectedTile(
                code=code,
                confidence=conf,
                bbox_stage=bbox,
                is_drawn_tile=is_drawn,
                crop_bgr=(crop.copy() if collect_tile_crops else None),
            )
        )
    return detected


def _prepare_locator_river_items(
    stage_bgr: np.ndarray,
    warp_ctx: _TableWarpContext,
    boxes: Sequence[Tuple[int, int, int, int, float]],
    used_indices: set[int],
) -> List[Dict[str, object]]:
    """将定位框映射到四家牌河，完成分行排序、立直横置判定与正立裁剪（不调用分类器）。"""
    canvas = warp_ctx.canvas_size
    center = warp_ctx.center
    sq = warp_ctx.square_size
    h_mat = warp_ctx.H_mat

    seat_cands: Dict[str, List[Dict[str, object]]] = {s: [] for s in RIVER_SEAT_ORDER}
    for idx, (x1, y1, x2, y2, score) in enumerate(boxes):
        if idx in used_indices:
            continue
        best_seat: Optional[str] = None
        best_proj: Optional[Dict[str, float]] = None
        best_dist = float("inf")
        for seat, rot_code, _south in _LOCATOR_SEAT_CONFIGS:
            proj = _project_stage_box_to_seat(
                (float(x1), float(y1), float(x2), float(y2)),
                h_mat, rot_code, canvas, center, sq,
            )
            if proj is None:
                continue
            ux, uy, cw_s, ch_s = proj["ux"], proj["uy"], proj["cw_s"], proj["ch_s"]
            if not (0.48 <= uy <= 1.45):
                continue
            x_hi = 0.72 if uy <= 1.07 else 1.48
            if not (-0.72 <= ux <= x_hi):
                continue
            if not (0.08 <= cw_s <= 0.42 and 0.08 <= ch_s <= 0.42):
                continue
            du = max(0.0, -0.45 - ux, ux - 0.50)
            dv = max(0.0, 0.65 - uy, uy - 1.20)
            dist = du + dv
            if dist < best_dist:
                best_dist = dist
                best_seat = seat
                best_proj = proj
        if best_seat is not None and best_proj is not None:
            seat_cands[best_seat].append(
                {
                    "idx": idx,
                    "bbox_stage": (x1, y1, x2, y2),
                    "score": score,
                    "proj": best_proj,
                }
            )
            used_indices.add(idx)

    seat_meta = {s: (rot_code, south) for s, rot_code, south in _LOCATOR_SEAT_CONFIGS}
    prepared_items: List[Dict[str, object]] = []

    for seat in RIVER_SEAT_ORDER:
        items = seat_cands[seat]
        if not items:
            continue

        # 同一牌位去重（保留定位置信度更高的框）
        items.sort(key=lambda it: float(it["score"]), reverse=True)
        deduped: List[Dict[str, object]] = []
        for it in items:
            p = it["proj"]  # type: ignore[assignment]
            dup = False
            for kept in deduped:
                kp = kept["proj"]  # type: ignore[assignment]
                if abs(p["ux"] - kp["ux"]) < 0.09 and abs(p["uy"] - kp["uy"]) < 0.12:  # type: ignore[index]
                    dup = True
                    break
            if not dup:
                deduped.append(it)

        # 按规范 y 聚为最多 3 排（排距约 0.245*S，间距 > 0.13*S 触发新排）
        deduped.sort(key=lambda it: float(it["proj"]["uy"]))  # type: ignore[index]
        rows: List[List[Dict[str, object]]] = []
        for it in deduped:
            uy = float(it["proj"]["uy"])  # type: ignore[index]
            if not rows:
                rows.append([it])
                continue
            cur_mean_y = float(np.mean([x["proj"]["uy"] for x in rows[-1]]))  # type: ignore[index]
            if (uy - cur_mean_y) > 0.13 and len(rows) < 3:
                rows.append([it])
            else:
                rows[-1].append(it)

        ordered: List[Tuple[int, Dict[str, object]]] = []
        for r_idx, row_items in enumerate(rows):
            row_items.sort(key=lambda it: float(it["proj"]["ux"]))  # type: ignore[index]
            for it in row_items:
                ordered.append((r_idx, it))

        # 检测本家横置立直宣言牌（每家最多 1 张）
        aspects = [float(it["proj"]["aspect"]) for _, it in ordered]  # type: ignore[index]
        cws = [float(it["proj"]["cw_s"]) for _, it in ordered]  # type: ignore[index]
        if len(aspects) >= 2:
            sorted_ar = sorted(aspects)
            sorted_w = sorted(cws)
            cut = max(1, int(math.ceil(0.75 * len(sorted_ar))))
            med_ar = float(np.median(sorted_ar[:cut]))
            med_w = float(np.median(sorted_w[:cut]))
        else:
            med_ar, med_w = 0.75, 0.185

        riichi_pos: Optional[int] = None
        best_riichi_ar = 0.0
        for pos, (_, it) in enumerate(ordered):
            ar = float(it["proj"]["aspect"])  # type: ignore[index]
            cw_s = float(it["proj"]["cw_s"])  # type: ignore[index]
            if ar >= 1.05 and (ar >= max(1.05, med_ar * 1.25) or cw_s >= med_w * 1.15):
                if ar > best_riichi_ar:
                    best_riichi_ar = ar
                    riichi_pos = pos

        rot_code, south_edge = seat_meta[seat]
        for pos, (r_idx, it) in enumerate(ordered):
            is_riichi = (pos == riichi_pos)
            _, clean_crop, face_v, quad_stage = _extract_locator_warped_tile_crop(
                stage_bgr,
                warp_ctx,
                it["bbox_stage"],  # type: ignore[arg-type]
                it["proj"],  # type: ignore[arg-type]
                rot_code,
                south_edge,
                rotate_90cw=is_riichi,
            )
            prepared_items.append(
                {
                    "seat": seat,
                    "row": r_idx,
                    "is_riichi": is_riichi,
                    "bbox_stage": it["bbox_stage"],
                    "quad_stage": quad_stage,
                    "crop_bgr": clean_crop,
                    "face_v": face_v,
                }
            )
    return prepared_items


def _assemble_locator_rivers(
    prepared_items: Sequence[Dict[str, object]],
    preds: Sequence[Tuple[str, float, float, bool]],
    collect_tile_crops: bool,
) -> Dict[str, PlayerRiverResult]:
    """根据四家牌河分类结果过滤 bad、判定模切明暗并组装 PlayerRiverResult。"""
    surviving_by_seat: Dict[str, List[Dict[str, object]]] = {s: [] for s in RIVER_SEAT_ORDER}
    all_face_vs: List[float] = []
    for it, (code, conf, _bad_p, is_bad) in zip(prepared_items, preds):
        if is_bad or code not in TILE_CN_NAMES:
            continue
        it["code"] = code
        it["conf"] = conf
        surviving_by_seat[str(it["seat"])].append(it)
        all_face_vs.append(float(it["face_v"]))

    v_bright = float(np.percentile(all_face_vs, 90)) if all_face_vs else 0.0
    rivers: Dict[str, PlayerRiverResult] = {}
    for seat in RIVER_SEAT_ORDER:
        discard_tiles: List[DiscardTile] = []
        row_counters: Dict[int, int] = {}
        for it in surviving_by_seat[seat]:
            r_idx = int(it["row"])
            idx_in_row = row_counters.get(r_idx, 0)
            row_counters[r_idx] = idx_in_row + 1
            is_tsumo = (v_bright >= 195.0) and (float(it["face_v"]) < 0.87 * v_bright)
            crop = it["crop_bgr"]
            discard_tiles.append(
                DiscardTile(
                    code=str(it["code"]),
                    confidence=float(it["conf"]),
                    bbox_stage=it["bbox_stage"],  # type: ignore[arg-type]
                    quad_stage=it["quad_stage"],  # type: ignore[arg-type]
                    seat=seat,
                    row=r_idx,
                    index_in_row=idx_in_row,
                    is_riichi=bool(it["is_riichi"]),
                    is_tsumogiri=is_tsumo,
                    crop_bgr=(crop.copy() if (collect_tile_crops and crop is not None) else None),  # type: ignore[union-attr]
                )
            )
        seat_codes = [t.code for t in discard_tiles]
        rivers[seat] = PlayerRiverResult(
            seat=seat,
            seat_cn=RIVER_SEAT_CN[seat],
            tiles=discard_tiles,
            mpsz_ordered=format_mpsz(seat_codes, use_zero_for_aka=True, sort_tiles=False),
            mpsz_sorted=format_mpsz(seat_codes, use_zero_for_aka=True, sort_tiles=True),
        )
    return rivers


def _probe_flank_ankan_back_slot(
    warp_ctx: _TableWarpContext,
    rot_code: Optional[int],
    flank_ux: float,
    ref_uy: float,
    tw_s: float,
    th_s: float,
    sw: int,
    sh: int,
) -> Optional[Dict[str, object]]:
    """探测暗杠中间两张亮牌左右两侧的规范区域是否确为青绿色牌背，匹配时合成 'back' 槽位。"""
    canvas = warp_ctx.canvas_size
    center = warp_ctx.center
    sq = warp_ctx.square_size
    cx_w = center + flank_ux * sq
    cy_w = center + ref_uy * sq
    hw = 0.5 * tw_s * sq
    hh = 0.5 * th_s * sq
    wx1 = int(round(cx_w - hw))
    wx2 = int(round(cx_w + hw))
    wy1 = int(round(cy_w - hh))
    wy2 = int(round(cy_w + hh))
    if not (0 <= wx1 < wx2 <= canvas and 0 <= wy1 < wy2 <= canvas and (wx2 - wx1) >= 10 and (wy2 - wy1) >= 12):
        return None
    patch = warp_ctx.warp_bgr_rotated_roi(rot_code, wy1, wy2, wx1, wx2, pad=0, flags=cv2.INTER_CUBIC)
    if patch.size == 0:
        return None
    patch_hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    back_frac = float((_build_tile_back_mask(patch, hsv=patch_hsv) > 0).mean())
    face_frac = float((_build_river_tile_face_mask(patch, hsv=patch_hsv) > 0).mean())
    if back_frac < 0.22 or face_frac >= 0.40:
        return None
    quad_s, bbox_s = _project_warped_rect_to_stage(
        wx1, wy1, wx2, wy2, rot_code, canvas, warp_ctx.H_inv, sw, sh
    )
    return {
        "kind": "back",
        "x_center": cx_w,
        "ux": flank_ux,
        "uy": ref_uy,
        "cw_s": tw_s,
        "ch_s": th_s,
        "tiles_classified": [
            MeldTile(
                code="5z",
                confidence=0.0,
                bbox_stage=bbox_s,
                quad_stage=quad_s,
                is_called=False,
                is_kakan_added=False,
                is_face_down=True,
                crop_bgr=None,
            )
        ],
    }


def _synthesize_missing_ankan_backs(
    slots: List[Dict[str, object]],
    warp_ctx: _TableWarpContext,
    rot_code: Optional[int],
    tw_default: float,
    sw: int,
    sh: int,
) -> List[Dict[str, object]]:
    """当定位器仅检出暗杠中间两张亮牌而忽略两端扣放牌背时，借助牌背掩码补齐两侧 B 槽位供 DP 组合。"""
    if len(slots) < 2:
        return slots
    out_slots = list(slots)
    i = 0
    while i < len(out_slots) - 1:
        s1 = out_slots[i]
        s2 = out_slots[i + 1]
        if s1["kind"] != "upright" or s2["kind"] != "upright":
            i += 1
            continue
        t1_list = s1["tiles_classified"]  # type: ignore[assignment]
        t2_list = s2["tiles_classified"]  # type: ignore[assignment]
        if not t1_list or not t2_list:
            i += 1
            continue
        if _norm_meld_code(t1_list[0].code) != _norm_meld_code(t2_list[0].code):  # type: ignore[index]
            i += 1
            continue
        ux1, ux2 = float(s1["ux"]), float(s2["ux"])
        if (ux2 - ux1) > 0.30:
            i += 1
            continue
        # 若相邻位置已有 back 槽位则无需重复合成
        if (i > 0 and out_slots[i - 1]["kind"] == "back") or (
            i + 2 < len(out_slots) and out_slots[i + 2]["kind"] == "back"
        ):
            i += 1
            continue

        tw_est = max(0.14, min(0.24, 0.5 * (float(s1["cw_s"]) + float(s2["cw_s"])) if s1["cw_s"] else tw_default))
        th_est = max(0.18, min(0.32, 0.5 * (float(s1["ch_s"]) + float(s2["ch_s"]))))
        ref_uy = 0.5 * (float(s1["uy"]) + float(s2["uy"]))
        left_ux = ux1 - max(tw_est, ux2 - ux1)
        right_ux = ux2 + max(tw_est, ux2 - ux1)

        # 确认左右两侧预期槽位未被其它已检出牌占据
        occupied = any(
            abs(float(other["ux"]) - left_ux) < 0.12 or abs(float(other["ux"]) - right_ux) < 0.12
            for k, other in enumerate(out_slots)
            if k not in (i, i + 1)
        )
        if occupied:
            i += 1
            continue

        left_back = _probe_flank_ankan_back_slot(warp_ctx, rot_code, left_ux, ref_uy, tw_est, th_est, sw, sh)
        right_back = _probe_flank_ankan_back_slot(warp_ctx, rot_code, right_ux, ref_uy, tw_est, th_est, sw, sh)
        if left_back is not None and right_back is not None:
            out_slots.insert(i + 2, right_back)
            out_slots.insert(i, left_back)
            i += 4
            continue
        i += 1
    return out_slots


def _prepare_locator_meld_slots(
    stage_bgr: np.ndarray,
    warp_ctx: _TableWarpContext,
    boxes: Sequence[Tuple[int, int, int, int, float]],
    used_indices: set[int],
) -> Tuple[Dict[str, List[Dict[str, object]]], List[Optional[np.ndarray]]]:
    """将剩余定位框映射到四家副露带，识别横置/加杠叠牌并提取正立切片（不调用分类器）。"""
    canvas = warp_ctx.canvas_size
    center = warp_ctx.center
    sq = warp_ctx.square_size
    h_mat = warp_ctx.H_mat

    seat_cands: Dict[str, List[Dict[str, object]]] = {s: [] for s in RIVER_SEAT_ORDER}
    for idx, (x1, y1, x2, y2, score) in enumerate(boxes):
        if idx in used_indices:
            continue
        best_seat: Optional[str] = None
        best_proj: Optional[Dict[str, float]] = None
        best_dist = float("inf")
        for seat, rot_code, _south in _LOCATOR_SEAT_CONFIGS:
            cfg = _LOCATOR_MELD_ZONE_CFGS[seat]
            proj = _project_stage_box_to_seat(
                (float(x1), float(y1), float(x2), float(y2)),
                h_mat, rot_code, canvas, center, sq,
            )
            if proj is None:
                continue
            ux, uy, cw_s, ch_s = proj["ux"], proj["uy"], proj["cw_s"], proj["ch_s"]
            if not (cfg["y_min"] <= uy <= cfg["y_max"] and cfg["x_min"] <= ux <= cfg["x_max"]):
                continue
            if not (0.08 <= cw_s <= 0.45 and 0.08 <= ch_s <= 0.45):
                continue
            y_mid = 0.5 * (cfg["y_min"] + cfg["y_max"])
            dist = abs(uy - y_mid) + max(0.0, cfg["anchor_min"] - ux) * 0.2
            if dist < best_dist:
                best_dist = dist
                best_seat = seat
                best_proj = proj
        if best_seat is not None and best_proj is not None:
            seat_cands[best_seat].append(
                {
                    "idx": idx,
                    "bbox_stage": (x1, y1, x2, y2),
                    "score": score,
                    "proj": best_proj,
                }
            )

    seat_meta = {s: (rot_code, south) for s, rot_code, south in _LOCATOR_SEAT_CONFIGS}
    seat_slot_specs: Dict[str, List[Dict[str, object]]] = {s: [] for s in RIVER_SEAT_ORDER}
    meld_crops: List[Optional[np.ndarray]] = []

    for seat in RIVER_SEAT_ORDER:
        items = seat_cands[seat]
        if not items:
            continue
        cfg = _LOCATOR_MELD_ZONE_CFGS[seat]
        rot_code, south_edge = seat_meta[seat]

        # 同位置去重（不合并垂直堆叠的加杠上下两张牌）
        items.sort(key=lambda it: float(it["score"]), reverse=True)
        deduped: List[Dict[str, object]] = []
        for it in items:
            p = it["proj"]  # type: ignore[assignment]
            dup = False
            for kept in deduped:
                kp = kept["proj"]  # type: ignore[assignment]
                if abs(p["ux"] - kp["ux"]) < 0.08 and abs(p["uy"] - kp["uy"]) < 0.08:  # type: ignore[index]
                    dup = True
                    break
            if not dup:
                deduped.append(it)

        # 从座位最右侧锚点向左连续追踪，隔离中段牌墙或其它杂项
        deduped.sort(key=lambda it: float(it["proj"]["ux"]), reverse=True)  # type: ignore[index]
        if float(deduped[0]["proj"]["ux"]) < cfg["anchor_min"]:  # type: ignore[index]
            continue

        chained: List[Dict[str, object]] = [deduped[0]]
        cur_min_ux = float(deduped[0]["proj"]["ux"])  # type: ignore[index]
        for it in deduped[1:]:
            ux = float(it["proj"]["ux"])  # type: ignore[index]
            if (cur_min_ux - ux) <= 0.55:
                chained.append(it)
                cur_min_ux = min(cur_min_ux, ux)
            else:
                break

        # 1) 识别垂直堆叠的加杠 (stacked) 双牌对
        chained.sort(key=lambda it: float(it["proj"]["ux"]))  # type: ignore[index]
        paired: set[int] = set()
        raw_slots: List[Dict[str, object]] = []
        for i in range(len(chained)):
            if i in paired:
                continue
            pi = chained[i]["proj"]  # type: ignore[assignment]
            best_j: Optional[int] = None
            best_dx = 0.11
            for j in range(i + 1, len(chained)):
                if j in paired:
                    continue
                pj = chained[j]["proj"]  # type: ignore[assignment]
                dx = abs(float(pi["ux"]) - float(pj["ux"]))  # type: ignore[index]
                dy = abs(float(pi["uy"]) - float(pj["uy"]))  # type: ignore[index]
                if dx <= best_dx and 0.10 <= dy <= 0.36:
                    best_dx = dx
                    best_j = j
            if best_j is not None:
                paired.add(i)
                paired.add(best_j)
                # uy 较大者为底座鸣牌，uy 较小者为上方加杠牌
                a, b = chained[i], chained[best_j]
                if float(a["proj"]["uy"]) >= float(b["proj"]["uy"]):  # type: ignore[index]
                    lo_it, up_it = a, b
                else:
                    lo_it, up_it = b, a
                raw_slots.append({"kind": "stacked", "items": [lo_it, up_it]})

        unpaired_items = [chained[i] for i in range(len(chained)) if i not in paired]
        if unpaired_items:
            ars = sorted(float(it["proj"]["aspect"]) for it in unpaired_items)  # type: ignore[index]
            cws = sorted(float(it["proj"]["cw_s"]) for it in unpaired_items)  # type: ignore[index]
            chs = sorted(float(it["proj"]["ch_s"]) for it in unpaired_items)  # type: ignore[index]
            up_ar_ref = float(np.percentile(ars, 35)) if len(ars) >= 2 else 0.73
            up_w_ref = float(np.percentile(cws, 35)) if len(cws) >= 2 else cfg["tw_up"]
            up_h_ref = float(np.percentile(chs, 75)) if len(chs) >= 2 else 0.245
            for it in unpaired_items:
                ar = float(it["proj"]["aspect"])  # type: ignore[index]
                cw_s = float(it["proj"]["cw_s"])  # type: ignore[index]
                ch_s = float(it["proj"]["ch_s"])  # type: ignore[index]
                shorter_than_upright = (ch_s <= 0.92 * up_h_ref)
                is_sideways = (
                    (ar >= 1.15)
                    or (
                        shorter_than_upright
                        and ar >= 0.95
                        and (ar >= up_ar_ref * 1.28 or cw_s >= up_w_ref * 1.14)
                    )
                )
                raw_slots.append({"kind": ("sideways" if is_sideways else "upright"), "items": [it]})

        # 按规范 x 从左到右排序（与 _group_meld_slots 约定一致）
        raw_slots.sort(
            key=lambda sl: float(np.mean([it["proj"]["ux"] for it in sl["items"]]))  # type: ignore[index,attr-defined]
        )

        for sl in raw_slots:
            kind = str(sl["kind"])
            sl_items: List[Dict[str, object]] = sl["items"]  # type: ignore[assignment]
            is_stacked = (kind == "stacked")
            is_sideways = (kind == "sideways")
            tile_entries: List[Dict[str, object]] = []
            for t_idx, it in enumerate(sl_items):
                raw_crop, clean_crop, _, quad_stage = _extract_locator_warped_tile_crop(
                    stage_bgr,
                    warp_ctx,
                    it["bbox_stage"],  # type: ignore[arg-type]
                    it["proj"],  # type: ignore[arg-type]
                    rot_code,
                    south_edge,
                    rotate_90cw=(is_stacked or is_sideways),
                )
                tile_entries.append(
                    {
                        "bbox_stage": it["bbox_stage"],
                        "quad_stage": quad_stage,
                        "raw_crop": raw_crop,
                        "clean_crop": clean_crop,
                        "is_called": bool(is_stacked or is_sideways),
                        "is_kakan_added": bool(is_stacked and t_idx == 1),
                    }
                )
                meld_crops.append(clean_crop)

            ux_mean = float(np.mean([it["proj"]["ux"] for it in sl_items]))  # type: ignore[index]
            uy_mean = float(np.mean([it["proj"]["uy"] for it in sl_items]))  # type: ignore[index]
            cw_mean = float(np.mean([it["proj"]["cw_s"] for it in sl_items]))  # type: ignore[index]
            ch_mean = float(np.mean([it["proj"]["ch_s"] for it in sl_items]))  # type: ignore[index]
            seat_slot_specs[seat].append(
                {
                    "kind": kind,
                    "x_center": center + ux_mean * sq,
                    "ux": ux_mean,
                    "uy": uy_mean,
                    "cw_s": cw_mean,
                    "ch_s": ch_mean,
                    "entries": tile_entries,
                }
            )
    return seat_slot_specs, meld_crops


def _assemble_locator_melds(
    warp_ctx: _TableWarpContext,
    seat_slot_specs: Dict[str, List[Dict[str, object]]],
    meld_preds: Sequence[Tuple[str, float, float, bool]],
    sw: int,
    sh: int,
    collect_tile_crops: bool,
) -> Dict[str, PlayerMeldsResult]:
    """根据四家副露分类结果执行暗杠牌背判定/补齐，并复用 _group_meld_slots 动态规划分组。"""
    seat_meta = {s: (rot_code, south) for s, rot_code, south in _LOCATOR_SEAT_CONFIGS}
    melds: Dict[str, PlayerMeldsResult] = {}
    meld_pred_idx = 0

    for seat in RIVER_SEAT_ORDER:
        cfg = _LOCATOR_MELD_ZONE_CFGS[seat]
        rot_code, _ = seat_meta[seat]
        final_slots: List[Dict[str, object]] = []
        for spec in seat_slot_specs[seat]:
            kind = str(spec["kind"])
            entries: List[Dict[str, object]] = spec["entries"]  # type: ignore[assignment]
            slot_preds = meld_preds[meld_pred_idx:meld_pred_idx + len(entries)]
            meld_pred_idx += len(entries)
            classified_tiles: List[MeldTile] = []
            slot_kind = kind
            drop_slot = False

            for ent, (code, conf, _bad_p, is_bad) in zip(entries, slot_preds):
                raw_crop: np.ndarray = ent["raw_crop"]  # type: ignore[assignment]
                clean_crop: np.ndarray = ent["clean_crop"]  # type: ignore[assignment]

                is_face_down = False
                need_back_check = (kind == "upright") or (
                    kind == "sideways" and (is_bad or conf < 0.45)
                )
                if need_back_check and raw_crop.size > 0:
                    raw_hsv = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2HSV)
                    back_frac = float((_build_tile_back_mask(raw_crop, hsv=raw_hsv) > 0).mean())
                    face_frac = float((_build_river_tile_face_mask(raw_crop, hsv=raw_hsv) > 0).mean())
                    if kind == "upright":
                        if (is_bad or conf < 0.45) and back_frac >= 0.26 and face_frac < 0.38:
                            is_face_down = True
                        elif back_frac >= 0.40 and face_frac < 0.25:
                            is_face_down = True
                    elif kind == "sideways":
                        if back_frac >= 0.32 and face_frac < 0.35:
                            is_face_down = True

                if is_face_down:
                    slot_kind = "back"
                    classified_tiles.append(
                        MeldTile(
                            code="5z",
                            confidence=0.0,
                            bbox_stage=ent["bbox_stage"],  # type: ignore[arg-type]
                            quad_stage=ent["quad_stage"],  # type: ignore[arg-type]
                            is_called=False,
                            is_kakan_added=False,
                            is_face_down=True,
                            crop_bgr=None,
                        )
                    )
                    continue

                if is_bad or code not in TILE_CN_NAMES:
                    if kind == "stacked":
                        continue
                    drop_slot = True
                    break

                classified_tiles.append(
                    MeldTile(
                        code=code,
                        confidence=conf,
                        bbox_stage=ent["bbox_stage"],  # type: ignore[arg-type]
                        quad_stage=ent["quad_stage"],  # type: ignore[arg-type]
                        is_called=bool(ent["is_called"]),
                        is_kakan_added=bool(ent["is_kakan_added"]),
                        is_face_down=False,
                        crop_bgr=(clean_crop.copy() if collect_tile_crops else None),
                    )
                )

            if drop_slot or not classified_tiles:
                continue
            if slot_kind == "stacked" and len(classified_tiles) == 1:
                slot_kind = "sideways"
                classified_tiles[0].is_kakan_added = False
            final_slots.append(
                {
                    "kind": slot_kind,
                    "x_center": spec["x_center"],
                    "ux": spec["ux"],
                    "uy": spec["uy"],
                    "cw_s": spec["cw_s"],
                    "ch_s": spec["ch_s"],
                    "tiles_classified": classified_tiles,
                }
            )

        final_slots = _synthesize_missing_ankan_backs(
            final_slots, warp_ctx, rot_code, cfg["tw_up"], sw, sh
        )
        seat_groups = _group_meld_slots(final_slots)
        melds[seat] = PlayerMeldsResult(
            seat=seat,
            seat_cn=RIVER_SEAT_CN[seat],
            melds=seat_groups,
            mpsz_list=[g.mpsz for g in seat_groups],
        )
    return melds


def _analyze_stage_with_locator(
    stage_bgr: np.ndarray,
    stage_rect: Tuple[int, int, int, int],
    compass_quad: Optional[np.ndarray],
    *,
    locator: object,
    classifier: object,
    compute_advice: bool,
    collect_tile_crops: bool,
    locator_score_thresh: float,
    locator_nms_iou: float,
    locator_bad_thresh: float,
    recognition_start: float,
) -> HandRecognitionResult:
    """两阶段 CNN 识别：记分盘定位 -> 牌位定位器获取全桌牌框 -> 三阶段全桌合并批量分类 -> 手牌/四家牌河/四家副露结构化汇总。"""
    # 严格约定：未检测到记分盘时绝不回退比例 ROI，直接返回未检测到对局
    if compass_quad is None:
        return HandRecognitionResult(
            tiles=[],
            mpsz_compact="",
            mpsz_plain="",
            mpsz_split_drawn=None,
            stage_rect=stage_rect,
            rivers={},
            compass_quad_stage=None,
            drawn_tile=None,
            mahjong_detected=False,
            melds={},
            recognition_time_ms=max(0.0, (time.perf_counter() - recognition_start) * 1000.0),
            discard_advice=None,
        )

    warp_ctx = _build_table_warp_context(
        stage_bgr,
        compass_quad,
        tile_face_mask=None,
        canvas_size=2400,
        include_face_mask=False,
    )
    if warp_ctx is None:
        return HandRecognitionResult(
            tiles=[],
            mpsz_compact="",
            mpsz_plain="",
            mpsz_split_drawn=None,
            stage_rect=stage_rect,
            rivers={},
            compass_quad_stage=None,
            drawn_tile=None,
            mahjong_detected=False,
            melds={},
            recognition_time_ms=max(0.0, (time.perf_counter() - recognition_start) * 1000.0),
            discard_advice=None,
        )

    compass_quad_stage: Tuple[Tuple[float, float], ...] = tuple(
        (float(pt[0]), float(pt[1])) for pt in compass_quad
    )
    raw_boxes = locator.locate(  # type: ignore[attr-defined]
        stage_bgr,
        score_thresh=locator_score_thresh,
        nms_iou=locator_nms_iou,
    )

    sh, sw = stage_bgr.shape[:2]
    sanitized_boxes: List[Tuple[int, int, int, int, float]] = []
    for b in raw_boxes:
        ix1 = max(0, min(sw - 1, int(math.floor(float(b.x1)))))
        iy1 = max(0, min(sh - 1, int(math.floor(float(b.y1)))))
        ix2 = max(ix1 + 1, min(sw, int(math.ceil(float(b.x2)))))
        iy2 = max(iy1 + 1, min(sh, int(math.ceil(float(b.y2)))))
        if (ix2 - ix1) < 4 or (iy2 - iy1) < 4:
            continue
        sanitized_boxes.append((ix1, iy1, ix2, iy2, float(b.score)))

    # Phase 1: 完成全桌几何分配（手牌 -> 牌河 -> 副露）、used_indices 追踪与透视/旋转切片准备
    hand_indices, ref_h, y_top_med, _ = _select_locator_hand_candidates(stage_bgr, sanitized_boxes)
    used_indices: set[int] = set(hand_indices)
    hand_crops = _prepare_locator_hand_crops(stage_bgr, sanitized_boxes, hand_indices)

    river_prepared_items = _prepare_locator_river_items(
        stage_bgr, warp_ctx, sanitized_boxes, used_indices
    )
    river_crops: List[Optional[np.ndarray]] = [
        it["crop_bgr"] for it in river_prepared_items  # type: ignore[misc]
    ]

    seat_slot_specs, meld_crops = _prepare_locator_meld_slots(
        stage_bgr, warp_ctx, sanitized_boxes, used_indices
    )

    # Phase 2: 整桌单池批量分类（支持批量前向时仅调用 1 次以消除跨区域尾批次碎片）
    if hasattr(classifier, "_predict_probs_summary_batch"):
        all_crops: List[Optional[np.ndarray]] = hand_crops + river_crops + meld_crops
        all_preds = _classify_crops_with_backend(
            classifier,
            all_crops,
            bad_reject_thresh=locator_bad_thresh,
            is_low_res=False,
            batch_size=CNN_TILE_DEFAULT_BATCH_SIZE,
        )
        n_hand = len(hand_crops)
        n_river = len(river_crops)
        hand_preds = all_preds[:n_hand]
        river_preds = all_preds[n_hand:n_hand + n_river]
        meld_preds = all_preds[n_hand + n_river:]
    else:
        hand_preds = _classify_crops_with_backend(
            classifier,
            hand_crops,
            bad_reject_thresh=locator_bad_thresh,
            is_low_res=False,
            batch_size=CNN_TILE_DEFAULT_BATCH_SIZE,
        )
        river_preds = _classify_crops_with_backend(
            classifier,
            river_crops,
            bad_reject_thresh=locator_bad_thresh,
            is_low_res=True,
            batch_size=CNN_TILE_DEFAULT_BATCH_SIZE,
        )
        meld_preds = _classify_crops_with_backend(
            classifier,
            meld_crops,
            bad_reject_thresh=locator_bad_thresh,
            is_low_res=True,
            batch_size=CNN_TILE_DEFAULT_BATCH_SIZE,
        )

    # Phase 3: 切分预测结果并组装手牌、四家牌河与四家副露结构化结果
    detected_tiles = _assemble_locator_hand_tiles(
        sanitized_boxes,
        hand_indices,
        hand_crops,
        hand_preds,
        ref_h,
        y_top_med,
        collect_tile_crops=collect_tile_crops,
    )
    rivers = _assemble_locator_rivers(
        river_prepared_items,
        river_preds,
        collect_tile_crops=collect_tile_crops,
    )
    melds = _assemble_locator_melds(
        warp_ctx,
        seat_slot_specs,
        meld_preds,
        sw,
        sh,
        collect_tile_crops=collect_tile_crops,
    )

    all_codes = [t.code for t in detected_tiles]
    mpsz_compact = format_mpsz(all_codes, use_zero_for_aka=True, sort_tiles=True)
    mpsz_plain = format_mpsz(all_codes, use_zero_for_aka=False, sort_tiles=True)

    drawn_tile = detected_tiles[-1] if (detected_tiles and detected_tiles[-1].is_drawn_tile) else None
    mpsz_split: Optional[str] = None
    if drawn_tile is not None and len(detected_tiles) >= 2:
        closed_codes = [t.code for t in detected_tiles[:-1]]
        mpsz_split = f"{format_mpsz(closed_codes, use_zero_for_aka=True, sort_tiles=True)} + {drawn_tile.code}"

    recognition_time_ms = max(0.0, (time.perf_counter() - recognition_start) * 1000.0)
    res = HandRecognitionResult(
        tiles=detected_tiles,
        mpsz_compact=mpsz_compact,
        mpsz_plain=mpsz_plain,
        mpsz_split_drawn=mpsz_split,
        stage_rect=stage_rect,
        rivers=rivers,
        compass_quad_stage=compass_quad_stage,
        drawn_tile=drawn_tile,
        mahjong_detected=True,
        melds=melds,
        recognition_time_ms=recognition_time_ms,
    )
    if compute_advice and res.tiles:
        res.discard_advice = compute_discard_advice_from_recognition(res)
    return res


def analyze_mahjong_image(
    client_bgr: np.ndarray,
    classifier: Optional[object] = None,
    from_screen: bool = False,
    prelocated_stage_rect: Optional[Tuple[int, int, int, int]] = None,
    prelocated_compass_quad: Optional[np.ndarray] = None,
    prelocated_compass_checked: bool = False,
    compute_advice: bool = True,
    collect_tile_crops: bool = False,
    locator: Optional[object] = None,
    locator_score_thresh: float = 0.35,
    locator_nms_iou: float = 0.45,
    locator_bad_thresh: float = 0.55,
) -> HandRecognitionResult:
    """输入窗口或屏幕缓冲区图像 (BGR)，输出下部手牌、四家牌河与四家副露完整识别结果"""
    if classifier is None:
        attached_clf = getattr(locator, "tile_classifier", None) if locator is not None else None
        classifier = attached_clf if attached_clf is not None else RiichiTileClassifier()

    recognition_start = time.perf_counter()
    ch, cw = client_bgr.shape[:2]
    if (
        prelocated_stage_rect is not None
        and 0 <= prelocated_stage_rect[0] < prelocated_stage_rect[2] <= cw
        and 0 <= prelocated_stage_rect[1] < prelocated_stage_rect[3] <= ch
    ):
        sx1, sy1, sx2, sy2 = prelocated_stage_rect
        stage_bgr = client_bgr[sy1:sy2, sx1:sx2]
        stage_rect = prelocated_stage_rect
        if prelocated_compass_quad is not None or prelocated_compass_checked:
            compass_quad = prelocated_compass_quad
        else:
            compass_quad = detect_table_compass(stage_bgr)
    elif from_screen and prelocated_compass_checked and prelocated_stage_rect is None:
        # 前置高光防抖阶段已扫描整张屏幕确认无雀魂对局窗口，直接跳过重复查找
        stage_bgr = client_bgr
        stage_rect = (0, 0, cw, ch)
        compass_quad = None
    else:
        capture_slot: Dict[str, object] = {}
        prev_capture = getattr(_STAGE_COMPASS_TLS, "capture", None)
        _STAGE_COMPASS_TLS.capture = capture_slot
        try:
            stage_bgr, stage_rect = extract_active_stage(client_bgr)
        finally:
            _STAGE_COMPASS_TLS.capture = prev_capture

        if capture_slot.get("stage") is stage_bgr and "compass" in capture_slot:
            compass_quad = capture_slot["compass"]  # type: ignore[assignment]
        else:
            compass_quad = detect_table_compass(stage_bgr)

    if locator is not None:
        return _analyze_stage_with_locator(
            stage_bgr,
            stage_rect,
            compass_quad,
            locator=locator,
            classifier=classifier,
            compute_advice=compute_advice,
            collect_tile_crops=collect_tile_crops,
            locator_score_thresh=locator_score_thresh,
            locator_nms_iou=locator_nms_iou,
            locator_bad_thresh=locator_bad_thresh,
            recognition_start=recognition_start,
        )

    has_compass = compass_quad is not None
    compass_quad_stage: Optional[Tuple[Tuple[float, float], ...]] = (
        tuple((float(pt[0]), float(pt[1])) for pt in compass_quad)
        if compass_quad is not None
        else None
    )
    stage_hsv: Optional[np.ndarray] = (
        cv2.cvtColor(stage_bgr, cv2.COLOR_BGR2HSV) if has_compass else None
    )
    stage_face_mask: Optional[np.ndarray] = (
        _build_river_tile_face_mask(stage_bgr, hsv=stage_hsv) if has_compass else None
    )
    table_warp_ctx: Optional[_TableWarpContext] = (
        _build_table_warp_context(
            stage_bgr,
            compass_quad,
            tile_face_mask=stage_face_mask,
            canvas_size=2400,
        )
        if has_compass
        else None
    )

    # Phase 1: 完成全部几何分割（手牌、牌河、副露），复用共享 HSV/白底掩码/2400x2400 透视画布与手牌框
    hand_items: List[Tuple[Tuple[int, int, int, int], bool, np.ndarray]] = []
    hand_bboxes_all: List[Tuple[int, int, int, int]] = []
    if not from_screen or has_compass:
        segmented = segment_bottom_hand_tiles(stage_bgr, stage_hsv=stage_hsv)
        hand_bboxes_all = [bbox for bbox, _ in segmented]
        for bbox, is_drawn in segmented:
            x1, y1, x2, y2 = bbox
            hand_items.append((bbox, is_drawn, stage_bgr[y1:y2, x1:x2]))

    rivers_raw: Dict[str, List[dict]] = {}
    melds_raw: Dict[str, List[dict]] = {s: [] for s in RIVER_SEAT_ORDER}
    v_bright = 0.0
    if has_compass and table_warp_ctx is not None:
        _, rivers_raw = segment_discard_rivers(
            stage_bgr,
            compass_quad=compass_quad,
            tile_bg_mask=stage_face_mask,
            warp_ctx=table_warp_ctx,
        )
        all_face_vs = [
            float(item["face_v"])
            for seat in RIVER_SEAT_ORDER
            for item in rivers_raw.get(seat, [])
        ]
        v_bright = float(np.percentile(all_face_vs, 90)) if all_face_vs else 0.0
        melds_raw = segment_player_melds(
            stage_bgr,
            compass_quad=compass_quad,
            hand_bboxes=hand_bboxes_all,
            tile_face_mask=stage_face_mask,
            warp_ctx=table_warp_ctx,
            stage_hsv=stage_hsv,
        )

    # Phase 2: 收集整桌全部待分类切片（牌河 + 手牌 + 明面副露），支持批量前向时仅调用 1 次
    river_crops: List[np.ndarray] = [
        item["crop_bgr"]
        for seat in RIVER_SEAT_ORDER
        for item in rivers_raw.get(seat, [])
    ]
    hand_crops: List[np.ndarray] = [crop for _, _, crop in hand_items]
    meld_crops: List[np.ndarray] = [
        t_info["crop_bgr"]
        for seat in RIVER_SEAT_ORDER
        for slot in melds_raw.get(seat, [])
        for t_info in slot["tiles"]
        if not t_info["is_face_down"]
    ]

    if hasattr(classifier, "classify_tiles_batch"):
        all_crops = river_crops + hand_crops + meld_crops
        all_preds: List[Tuple[str, float]] = (
            list(
                classifier.classify_tiles_batch(  # type: ignore[attr-defined]
                    all_crops, batch_size=CNN_TILE_DEFAULT_BATCH_SIZE
                )
            )
            if all_crops
            else []
        )
        n_river = len(river_crops)
        n_hand = len(hand_crops)
        river_preds = all_preds[:n_river]
        hand_preds = all_preds[n_river:n_river + n_hand]
        meld_preds = all_preds[n_river + n_hand:]
    else:
        river_preds = [
            classifier.classify_tile(crop, is_low_res=True)  # type: ignore[attr-defined]
            for crop in river_crops
        ]
        hand_preds = [
            classifier.classify_tile(crop)  # type: ignore[attr-defined]
            for crop in hand_crops
        ]
        meld_preds = [
            classifier.classify_tile(crop, is_low_res=True)  # type: ignore[attr-defined]
            for crop in meld_crops
        ]

    # Phase 3: 组装 rivers、detected_tiles 与 melds 结果
    rivers: Dict[str, PlayerRiverResult] = {}
    river_pred_idx = 0
    for seat in RIVER_SEAT_ORDER:
        seat_items = rivers_raw.get(seat, [])
        discard_tiles: List[DiscardTile] = []
        for item in seat_items:
            code, conf = river_preds[river_pred_idx]
            river_pred_idx += 1
            is_tsumo = (v_bright >= 195.0) and (float(item["face_v"]) < 0.87 * v_bright)
            discard_tiles.append(
                DiscardTile(
                    code=code,
                    confidence=conf,
                    bbox_stage=item["bbox_stage"],
                    quad_stage=item["quad_stage"],
                    seat=seat,
                    row=item["row"],
                    index_in_row=item["index_in_row"],
                    is_riichi=item["is_riichi"],
                    is_tsumogiri=is_tsumo,
                    crop_bgr=(
                        item["crop_bgr"].copy()
                        if (collect_tile_crops and item.get("crop_bgr") is not None)
                        else None
                    ),
                )
            )
        seat_codes = [t.code for t in discard_tiles]
        rivers[seat] = PlayerRiverResult(
            seat=seat,
            seat_cn=RIVER_SEAT_CN[seat],
            tiles=discard_tiles,
            mpsz_ordered=format_mpsz(seat_codes, use_zero_for_aka=True, sort_tiles=False),
            mpsz_sorted=format_mpsz(seat_codes, use_zero_for_aka=True, sort_tiles=True),
        )

    detected_tiles: List[DetectedTile] = []
    if not from_screen or has_compass:
        for (bbox, is_drawn, crop), (code, conf) in zip(hand_items, hand_preds):
            detected_tiles.append(
                DetectedTile(
                    code=code,
                    confidence=conf,
                    bbox_stage=bbox,
                    is_drawn_tile=is_drawn,
                    crop_bgr=(crop.copy() if collect_tile_crops else None),
                )
            )
        if not has_compass and sum(1 for t in detected_tiles if t.code == "5z") > 4:
            detected_tiles = []

    melds: Dict[str, PlayerMeldsResult] = {}
    meld_pred_idx = 0
    for seat in RIVER_SEAT_ORDER:
        slots = melds_raw.get(seat, [])
        for slot in slots:
            classified_tiles: List[MeldTile] = []
            for t_info in slot["tiles"]:  # type: ignore[attr-defined]
                if t_info["is_face_down"]:
                    code, conf = "5z", 0.0
                else:
                    code, conf = meld_preds[meld_pred_idx]
                    meld_pred_idx += 1
                classified_tiles.append(
                    MeldTile(
                        code=code,
                        confidence=conf,
                        bbox_stage=t_info["bbox_stage"],
                        quad_stage=t_info["quad_stage"],
                        is_called=bool(t_info["is_called"]),
                        is_kakan_added=bool(t_info["is_kakan_added"]),
                        is_face_down=bool(t_info["is_face_down"]),
                        crop_bgr=(
                            t_info["crop_bgr"].copy()
                            if (
                                collect_tile_crops
                                and not t_info["is_face_down"]
                                and t_info["crop_bgr"] is not None
                            )
                            else None
                        ),
                    )
                )
            slot["tiles_classified"] = classified_tiles
        seat_groups = _group_meld_slots(slots)
        melds[seat] = PlayerMeldsResult(
            seat=seat,
            seat_cn=RIVER_SEAT_CN[seat],
            melds=seat_groups,
            mpsz_list=[g.mpsz for g in seat_groups],
        )

    all_codes = [t.code for t in detected_tiles]
    # 手牌本身在雀魂界面中默认已理牌（右侧摸牌除外），合并记法按日麻标准理牌输出
    mpsz_compact = format_mpsz(all_codes, use_zero_for_aka=True, sort_tiles=True)
    mpsz_plain = format_mpsz(all_codes, use_zero_for_aka=False, sort_tiles=True)

    drawn_tile = detected_tiles[-1] if (detected_tiles and detected_tiles[-1].is_drawn_tile) else None
    mpsz_split: Optional[str] = None
    if drawn_tile is not None and len(detected_tiles) >= 2:
        closed_codes = [t.code for t in detected_tiles[:-1]]
        mpsz_split = f"{format_mpsz(closed_codes, use_zero_for_aka=True, sort_tiles=True)} + {drawn_tile.code}"

    mahjong_detected = bool(has_compass) if from_screen else bool(has_compass or detected_tiles)
    recognition_time_ms = max(0.0, (time.perf_counter() - recognition_start) * 1000.0)

    res = HandRecognitionResult(
        tiles=detected_tiles,
        mpsz_compact=mpsz_compact,
        mpsz_plain=mpsz_plain,
        mpsz_split_drawn=mpsz_split,
        stage_rect=stage_rect,
        rivers=rivers,
        compass_quad_stage=compass_quad_stage,
        drawn_tile=drawn_tile,
        mahjong_detected=mahjong_detected,
        melds=melds,
        recognition_time_ms=recognition_time_ms,
    )
    if compute_advice and res.tiles:
        res.discard_advice = compute_discard_advice_from_recognition(res)
    return res


def capture_and_analyze_screen(
    monitor_index: Optional[int] = None,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    classifier: Optional[object] = None,
    screen_bgr: Optional[np.ndarray] = None,
    avoid_glare: bool = True,
    glare_max_retries: int = DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES,
    glare_retry_delay: float = DEFAULT_GLARE_DEBOUNCE_DELAY_SEC,
    compute_advice: bool = True,
    collect_tile_crops: bool = False,
    locator: Optional[object] = None,
    locator_score_thresh: float = 0.35,
    locator_nms_iou: float = 0.45,
    locator_bad_thresh: float = 0.55,
) -> Tuple[np.ndarray, HandRecognitionResult]:
    """
    直接从系统屏幕缓冲区截屏并识别画面中的雀魂麻将对局（若屏幕无雀魂窗口则返回 mahjong_detected=False）。
    当传入 screen_bgr 时跳过实际系统截屏，便于离线回放与单元测试。
    """
    preloc = _PrelocatedStage()
    if screen_bgr is None:
        screen_bgr, _ = capture_screen_buffer_bgr(
            monitor_index=monitor_index,
            bbox=bbox,
            avoid_glare=avoid_glare,
            glare_max_retries=glare_max_retries,
            glare_retry_delay=glare_retry_delay,
            _prelocated_out=preloc,
        )
    result = analyze_mahjong_image(
        screen_bgr,
        classifier=classifier,
        from_screen=True,
        prelocated_stage_rect=preloc.stage_rect,
        prelocated_compass_quad=preloc.compass_quad,
        prelocated_compass_checked=preloc.compass_checked,
        compute_advice=compute_advice,
        collect_tile_crops=collect_tile_crops,
        locator=locator,
        locator_score_thresh=locator_score_thresh,
        locator_nms_iou=locator_nms_iou,
        locator_bad_thresh=locator_bad_thresh,
    )
    return screen_bgr, result


def _draw_label_box(
    vis: np.ndarray, label: str, lx: int, ly: int,
    color: Tuple[int, int, int], font_scale: float = 0.38, thickness: int = 1,
) -> None:
    (tw_txt, th_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(vis, (lx - 1, ly - th_txt - 1), (lx + tw_txt + 1, ly + 2), (20, 20, 20), -1)
    cv2.putText(vis, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)


def save_debug_visualization(
    client_bgr: np.ndarray,
    result: HandRecognitionResult,
    out_path: Path,
) -> None:
    """在原图上绘制手牌、四家牌河与四家副露检测框及识别出的 MPSZ 编码，便于人工核对"""
    vis = client_bgr.copy()
    sx1, sy1, _, _ = result.stage_rect

    if result.compass_quad_stage is not None:
        c_pts = np.array(
            [[int(round(sx1 + x)), int(round(sy1 + y))] for x, y in result.compass_quad_stage],
            dtype=np.int32,
        )
        cv2.polylines(vis, [c_pts], True, (200, 200, 0), 1, cv2.LINE_AA)

    seat_colors = {
        "self": (255, 220, 0),
        "right": (0, 165, 255),
        "across": (255, 100, 255),
        "left": (0, 255, 255),
    }

    for seat in RIVER_SEAT_ORDER:
        river = result.rivers.get(seat)
        if river is None:
            continue
        base_color = seat_colors[seat]
        for t in river.tiles:
            color = (0, 60, 255) if t.is_riichi else base_color
            pts = np.array(
                [[sx1 + x, sy1 + y] for x, y in t.quad_stage],
                dtype=np.int32,
            )
            cv2.polylines(vis, [pts], True, color, 2, cv2.LINE_AA)

            gx1 = sx1 + t.bbox_stage[0]
            gy1 = sy1 + t.bbox_stage[1]
            gx2 = sx1 + t.bbox_stage[2]
            gy2 = sy1 + t.bbox_stage[3]
            label = f"{t.code}*" if t.is_riichi else t.code
            if seat == "across":
                lx, ly = gx1, max(16, gy1 - 3)
            elif seat == "self":
                lx, ly = gx1, min(vis.shape[0] - 4, gy2 + 12)
            elif seat == "left":
                lx, ly = max(2, gx1 - 24), min(vis.shape[0] - 4, (gy1 + gy2) // 2 + 4)
            else:
                lx, ly = min(vis.shape[1] - 26, gx2 + 3), min(vis.shape[0] - 4, (gy1 + gy2) // 2 + 4)

            _draw_label_box(vis, label, lx, ly, color)

    for seat in RIVER_SEAT_ORDER:
        mres = result.melds.get(seat)
        if mres is None:
            continue
        for grp in mres.melds:
            for t in grp.tiles:
                color = (0, 215, 255) if (t.is_called or t.is_kakan_added) else (255, 190, 90)
                if t.is_face_down:
                    color = (180, 180, 180)
                pts = np.array(
                    [[sx1 + x, sy1 + y] for x, y in t.quad_stage],
                    dtype=np.int32,
                )
                cv2.polylines(vis, [pts], True, color, 2, cv2.LINE_AA)
                gx1 = sx1 + t.bbox_stage[0]
                gy1 = sy1 + t.bbox_stage[1]
                gy2 = sy1 + t.bbox_stage[3]
                if t.is_face_down:
                    label = f"{t.code}#"
                elif t.is_kakan_added:
                    label = f"{t.code}+"
                elif t.is_called:
                    label = f"{t.code}*"
                else:
                    label = t.code
                if seat == "across":
                    lx, ly = gx1, min(vis.shape[0] - 4, gy2 + 12)
                else:
                    lx, ly = gx1, max(16, gy1 - 3)
                _draw_label_box(vis, label, lx, ly, color)

    for t in result.tiles:
        x1, y1, x2, y2 = t.bbox_stage
        gx1, gy1, gx2, gy2 = sx1 + x1, sy1 + y1, sx1 + x2, sy1 + y2
        color = (0, 215, 255) if t.is_drawn_tile else (0, 230, 80)
        label = f"+{t.code}" if t.is_drawn_tile else t.code
        cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), color, 2)
        cv2.putText(
            vis,
            label,
            (gx1 + 2, max(22, gy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    parts: List[str] = []
    if not result.mahjong_detected:
        summary = "No Mahjong Soul window detected"
        summary_color = (0, 120, 255)
    else:
        if result.tiles:
            if result.drawn_tile is not None:
                parts.append(f"Hand ({len(result.tiles) - 1}+1): {result.mpsz_split_drawn or result.mpsz_compact}")
            else:
                parts.append(f"Hand ({len(result.tiles)}): {result.mpsz_compact}")
        if result.rivers:
            river_counts = "/".join(str(len(result.rivers[s].tiles)) if s in result.rivers else "0" for s in RIVER_SEAT_ORDER)
            parts.append(f"Rivers: {river_counts}")
        if result.melds and any(result.melds[s].melds for s in RIVER_SEAT_ORDER if s in result.melds):
            meld_counts = "/".join(str(len(result.melds[s].melds)) if s in result.melds else "0" for s in RIVER_SEAT_ORDER)
            parts.append(f"Melds: {meld_counts}")
        summary = " | ".join(parts) if parts else "No tiles detected"
        summary_color = (80, 255, 120)
    (sum_w, _), _ = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
    cv2.rectangle(vis, (12, 12), (min(vis.shape[1] - 12, 36 + sum_w), 54), (20, 20, 20), -1)
    cv2.putText(vis, summary, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.78, summary_color, 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 兼容中文路径写入
    ok, encoded = cv2.imencode(".png", vis)
    if not ok:
        raise RuntimeError(f"无法将调试标注图编码为 PNG: {out_path}")
    out_path.write_bytes(encoded.tobytes())


def format_debug_boxes_txt(
    client_bgr: np.ndarray,
    result: HandRecognitionResult,
) -> str:
    """将截图分辨率及每张检测到的麻将牌编码与四角像素坐标格式化为文本。"""
    height, width = int(client_bgr.shape[0]), int(client_bgr.shape[1])
    sx1, sy1, _, _ = result.stage_rect
    lines: List[str] = [f"{width}x{height}"]

    def _bbox_to_corners(
        bbox_stage: Tuple[int, int, int, int],
    ) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
        x1, y1, x2, y2 = bbox_stage
        gx1 = int(round(sx1 + x1))
        gy1 = int(round(sy1 + y1))
        gx2 = int(round(sx1 + x2))
        gy2 = int(round(sy1 + y2))
        return ((gx1, gy1), (gx2, gy1), (gx2, gy2), (gx1, gy2))

    def _quad_to_corners(
        quad_stage: Sequence[Tuple[int, int]],
        bbox_stage: Tuple[int, int, int, int],
    ) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
        if len(quad_stage) == 4:
            return tuple((int(round(sx1 + x)), int(round(sy1 + y))) for x, y in quad_stage)  # type: ignore[return-value]
        return _bbox_to_corners(bbox_stage)

    def _format_line(
        code: str,
        corners: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int]],
    ) -> str:
        return f"{code} " + " ".join(f"{x},{y}" for x, y in corners)

    for t in result.tiles:
        lines.append(_format_line(t.code, _bbox_to_corners(t.bbox_stage)))

    for seat in RIVER_SEAT_ORDER:
        river = result.rivers.get(seat)
        if river is None:
            continue
        for t in river.tiles:
            lines.append(_format_line(t.code, _quad_to_corners(t.quad_stage, t.bbox_stage)))

    for seat in RIVER_SEAT_ORDER:
        mres = result.melds.get(seat)
        if mres is None:
            continue
        for grp in mres.melds:
            for t in grp.tiles:
                lines.append(_format_line(t.code, _quad_to_corners(t.quad_stage, t.bbox_stage)))

    return "\n".join(lines) + "\n"


def save_debug_boxes_txt(
    client_bgr: np.ndarray,
    result: HandRecognitionResult,
    out_path: Path,
) -> None:
    """将图片分辨率与每张检测到牌的牌面编码及四角像素坐标保存为 UTF-8 文本文件。"""
    content = format_debug_boxes_txt(client_bgr, result)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8", newline="\n")


def format_recognition_time(elapsed_ms: float) -> str:
    """格式化纯图像识别耗时（毫秒，保留 1 位小数）"""
    return f"{max(0.0, float(elapsed_ms)):.1f} ms"


def format_recognition_report(
    result: HandRecognitionResult,
    source_desc: str,
    show_cn: bool = False,
    show_advice: bool = True,
    advice_top_k: int = 5,
) -> str:
    """将标准日麻手牌、牌河与副露识别报告格式化为多行文本"""
    lines: List[str] = [f"画面来源: {source_desc}"]
    if not result.mahjong_detected:
        lines.append("未在画面中检测到雀魂麻将对局窗口（请确认雀魂已打开、处于对局界面且未被其他窗口遮挡）。")
        if result.recognition_time_ms is not None:
            lines.append(f"识别耗时: {format_recognition_time(result.recognition_time_ms)}")
        return "\n".join(lines)

    lines.append("--- 手牌识别结果 ---")
    if not result.tiles:
        lines.append("未在画面下部检测到麻将立牌（若处于非对局或手牌被遮挡界面可忽略）。")
    else:
        hand_mpsz = result.mpsz_split_drawn or result.mpsz_compact
        lines.append(f"日麻牌理记法 (MPSZ): {hand_mpsz}")

        if show_cn:
            cn_seq = []
            for t in result.tiles:
                cn = TILE_CN_NAMES.get(t.code, t.code)
                if t.is_drawn_tile:
                    cn_seq.append(f"[摸牌: {cn}({t.code})]")
                else:
                    cn_seq.append(f"{cn}({t.code})")
            lines.append(f"从左到右中文牌面: {' '.join(cn_seq)}")

    if result.rivers:
        lines.append("--- 牌河识别结果 ---")
        for seat in RIVER_SEAT_ORDER:
            river = result.rivers.get(seat)
            if river is None or not river.tiles:
                lines.append(f"{RIVER_SEAT_CN[seat]} (0 张): (空)")
                continue
            if show_cn:
                seq_cn = [
                    f"{TILE_CN_NAMES.get(t.code, t.code)}[立直]" if t.is_riichi else TILE_CN_NAMES.get(t.code, t.code)
                    for t in river.tiles
                ]
                lines.append(f"{river.seat_cn} ({len(river.tiles)} 张): {river.mpsz_ordered} | 中文: {' '.join(seq_cn)}")
            else:
                lines.append(f"{river.seat_cn} ({len(river.tiles)} 张): {river.mpsz_ordered}")

    if result.melds:
        lines.append("--- 副露识别结果 ---")
        for seat in RIVER_SEAT_ORDER:
            mres = result.melds.get(seat)
            if mres is None or not mres.melds:
                lines.append(f"{RIVER_SEAT_CN[seat]} (0 组): (无)")
                continue
            grp_descs = [
                f"{g.meld_type_cn}[{g.mpsz}](鸣{g.called_tile})" if g.called_tile else f"{g.meld_type_cn}[{g.mpsz}]"
                for g in mres.melds
            ]
            lines.append(f"{mres.seat_cn} ({len(mres.melds)} 组): {' '.join(grp_descs)}")

    if result.rivers or result.melds:
        lines.append("--- 牌河+副露汇总 ---")
        combined_mpsz = format_table_visible_mpsz(result)
        lines.append(f"牌河+副露 (MPSZ): {combined_mpsz or '(空)'}")

    if show_advice and result.discard_advice is not None:
        adv = result.discard_advice
        lines.append("--- 切牌建议 ---")
        if adv.is_win:
            lines.append("结论: 已自摸和牌！")
        elif adv.options:
            top_n = max(1, int(advice_top_k))
            for rank, opt in enumerate(adv.options[:top_n], start=1):
                status = "听牌" if opt.shanten == 0 else f"{opt.shanten}向听"
                if opt.ukeire_count == 0:
                    status += "（空听/无进张）"
                tile_label = f"{tile_to_str(opt.discard_idx, chinese=True)}({tile_to_str(opt.discard_idx, chinese=False)})"
                lines.append(
                    f"  {rank}. 打 {tile_label:<8} -> [{status}] 有效进张 {opt.ukeire_count:>2} 张"
                )
            if adv.note:
                lines.append(adv.note)
        elif adv.note:
            lines.append(adv.note)

    if result.recognition_time_ms is not None:
        lines.append(f"识别耗时: {format_recognition_time(result.recognition_time_ms)}")

    return "\n".join(lines)


def print_recognition_report(
    result: HandRecognitionResult,
    source_desc: str,
    show_cn: bool = False,
    show_advice: bool = True,
    advice_top_k: int = 5,
) -> None:
    """在终端打印标准日麻手牌、牌河与副露识别报告"""
    print(
        format_recognition_report(
            result,
            source_desc,
            show_cn=show_cn,
            show_advice=show_advice,
            advice_top_k=advice_top_k,
        )
    )


# ============================================================================
# 持续监视与终端原地刷新
# ============================================================================

DEFAULT_WATCH_INTERVAL_SEC: float = 1.0
MIN_WATCH_INTERVAL_SEC: float = 0.1  # 最小分度值 100ms
WATCH_INTERVAL_STEP_SEC: float = 0.1


def parse_watch_interval(value: float) -> float:
    """校验并规范化持续监视刷新间隔（最小 0.1 秒 / 100ms，且必须为 0.1 秒的整数倍）"""
    if not math.isfinite(value) or value < MIN_WATCH_INTERVAL_SEC - 1e-9:
        raise ValueError("监视间隔必须大于等于 0.1 秒（100ms）")
    steps = round(value / WATCH_INTERVAL_STEP_SEC)
    if abs(value - steps * WATCH_INTERVAL_STEP_SEC) > 1e-6:
        raise ValueError("监视间隔的最小分度值为 0.1 秒（100ms），请传入 0.1 秒的整数倍，如 0.1、0.5、1.0")
    return round(steps * WATCH_INTERVAL_STEP_SEC, 1)


def _enable_windows_ansi() -> bool:
    """在 Windows 控制台上启用 ANSI / VT100 虚拟终端序列支持"""
    if sys.platform != "win32":
        return True
    try:
        kernel32 = ctypes.windll.kernel32
        STD_OUTPUT_HANDLE = -11
        ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        handle = kernel32.GetStdHandle(STD_OUTPUT_HANDLE)
        if not handle or handle == -1:
            return False
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        if mode.value & ENABLE_VIRTUAL_TERMINAL_PROCESSING:
            return True
        return bool(kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING))
    except Exception:
        return False


def _terminal_display_width(text: str) -> int:
    """估算文本在等宽终端中占用的显示列数（宽字符/全角按 2 列计，其余按 1 列计）"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


class InPlaceTerminalRenderer:
    """基于 ANSI 转义序列的终端原地覆写渲染器（避免持续监视时刷屏）"""

    def __init__(
        self,
        stream: Optional[object] = None,
        columns: Optional[int] = None,
        lines: Optional[int] = None,
    ) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self._columns = columns
        self._lines = lines
        self._prev_rows: int = 0
        self._rendered: bool = False
        self._cursor_hidden: bool = False
        if self._is_tty() and sys.platform == "win32":
            _enable_windows_ansi()

    def _is_tty(self) -> bool:
        isatty = getattr(self.stream, "isatty", None)
        if callable(isatty):
            try:
                return bool(isatty())
            except Exception:
                return False
        return False

    def _get_terminal_size(self) -> Tuple[int, int]:
        if self._columns is not None and self._lines is not None:
            return max(1, int(self._columns)), max(1, int(self._lines))
        ts = shutil.get_terminal_size(fallback=(120, 40))
        cols = max(1, int(self._columns)) if self._columns is not None else max(1, ts.columns)
        lines = max(1, int(self._lines)) if self._lines is not None else max(1, ts.lines)
        return cols, lines

    def render(self, text: str) -> None:
        raw_lines = text.split("\n") if text else [""]
        term_cols, term_lines = self._get_terminal_size()

        parts: List[str] = []
        if not self._rendered and self._is_tty() and not self._cursor_hidden:
            parts.append("\x1b[?25l")
            self._cursor_hidden = True

        if self._rendered:
            parts.append("\r")
            move_up = min(self._prev_rows - 1, max(term_lines - 1, 0))
            if move_up > 0:
                parts.append(f"\x1b[{move_up}A")

        parts.append("\n".join(f"{line}\x1b[K" for line in raw_lines))
        parts.append("\x1b[J")
        buf = "".join(parts)

        self.stream.write(buf)
        flush = getattr(self.stream, "flush", None)
        if callable(flush):
            flush()

        rows = sum(
            max(1, (_terminal_display_width(line) - 1) // max(term_cols, 1) + 1) if line else 1
            for line in raw_lines
        )
        self._prev_rows = rows
        self._rendered = True

    def finish(self) -> None:
        parts: List[str] = []
        if self._cursor_hidden:
            parts.append("\x1b[?25h")
            self._cursor_hidden = False
        if self._rendered:
            parts.append("\n")
            self._rendered = False
            self._prev_rows = 0
        if parts:
            self.stream.write("".join(parts))
            flush = getattr(self.stream, "flush", None)
            if callable(flush):
                flush()


def _capture_live_source(
    *,
    from_screen: bool,
    window_keyword: str = "雀魂麻将",
    monitor_index: Optional[int] = None,
    avoid_glare: bool = True,
    glare_max_retries: int = DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES,
    glare_retry_delay: float = DEFAULT_GLARE_DEBOUNCE_DELAY_SEC,
    _prelocated_out: Optional[_PrelocatedStage] = None,
    _geometry_cache: Optional[_WatchGeometryCache] = None,
    _static_nogame_bgr: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, str]:
    """实时捕获屏幕缓冲区或雀魂窗口画面（内置牌面高光防抖重截），返回 (client_bgr, source_desc)。"""
    if from_screen:
        scr_kwargs: Dict[str, object] = {
            "monitor_index": monitor_index,
            "avoid_glare": avoid_glare,
            "glare_max_retries": glare_max_retries,
            "glare_retry_delay": glare_retry_delay,
            "_prelocated_out": _prelocated_out,
        }
        if _geometry_cache is not None:
            scr_kwargs["_geometry_cache"] = _geometry_cache
        if _static_nogame_bgr is not None:
            scr_kwargs["_static_nogame_bgr"] = _static_nogame_bgr
        client_bgr, cap_rect = capture_screen_buffer_bgr(**scr_kwargs)  # type: ignore[arg-type]
        source_desc = (
            f"屏幕缓冲区 (区域={cap_rect[0]},{cap_rect[1]}..{cap_rect[2]},{cap_rect[3]}, "
            f"分辨率={client_bgr.shape[1]}x{client_bgr.shape[0]})"
        )
        return client_bgr, source_desc

    hwnd, win_title, proc_name = find_mahjong_window(window_keyword)
    win_kwargs: Dict[str, object] = {
        "avoid_glare": avoid_glare,
        "glare_max_retries": glare_max_retries,
        "glare_retry_delay": glare_retry_delay,
    }
    if _prelocated_out is not None:
        win_kwargs["_prelocated_out"] = _prelocated_out
    if _geometry_cache is not None:
        win_kwargs["_geometry_cache"] = _geometry_cache
    client_bgr = capture_window_client_bgr(hwnd, **win_kwargs)  # type: ignore[arg-type]
    source_desc = (
        f"窗口「{win_title}」(WGC, HWND={hwnd}, 进程={proc_name or '未知'}, "
        f"分辨率={client_bgr.shape[1]}x{client_bgr.shape[0]})"
    )
    return client_bgr, source_desc


def _save_debug_artifacts(
    client_bgr: np.ndarray, result: HandRecognitionResult, debug_dir: Path,
    *, from_screen: bool, img_path: Optional[Path] = None,
) -> Tuple[Path, Path, Path]:
    """按时间戳与防重名序号成组保存原始截图（*_raw.png）、调试标注图（*_debug.png）与检测框坐标文本（*_boxes.txt），返回 (raw_out, vis_out, txt_out)。"""
    debug_dir.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", client_bgr)
    if not ok:
        raise RuntimeError("无法将原始截图编码为 PNG")
    raw_bytes = enc.tobytes()

    if img_path is not None:
        prefix = img_path.stem or "image"
    else:
        prefix = "screen" if from_screen else "window"

    now_ts = time.time()
    sec = math.floor(now_ts)
    ms = int(round((now_ts - sec) * 1000))
    if ms >= 1000:
        sec += 1
        ms = 0
    ms = max(0, ms)
    ts_ms = f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(sec))}_{ms:03d}"
    base = f"{prefix}_{ts_ms}"

    dup_idx = 0
    while True:
        stem = base if dup_idx == 0 else f"{base}_{dup_idx:02d}"
        raw_out = debug_dir / f"{stem}_raw.png"
        vis_out = debug_dir / f"{stem}_debug.png"
        txt_out = debug_dir / f"{stem}_boxes.txt"
        if raw_out.exists() or vis_out.exists() or txt_out.exists():
            dup_idx += 1
            continue
        try:
            with raw_out.open("xb") as fp:
                fp.write(raw_bytes)
            break
        except FileExistsError:
            dup_idx += 1

    try:
        save_debug_visualization(client_bgr, result, vis_out)
        save_debug_boxes_txt(client_bgr, result, txt_out)
    except Exception:
        raw_out.unlink(missing_ok=True)
        vis_out.unlink(missing_ok=True)
        txt_out.unlink(missing_ok=True)
        raise
    return raw_out, vis_out, txt_out


def _sanitize_tile_source_tag(source_tag: str) -> str:
    """将来源标签清洗为纯 ASCII 安全文件名片段，含非 ASCII 或被裁剪字符时附加 8 位 SHA1 摘要。"""
    raw = str(source_tag or "").strip()
    if not raw:
        return "frame"
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    truncated = len(cleaned) > 24
    ascii_part = cleaned[:24].rstrip("_")
    if not truncated and ascii_part == raw:
        return ascii_part
    digest = hashlib.sha1(source_tag.encode("utf-8")).hexdigest()[:8]
    prefix = ascii_part if ascii_part else "src"
    return f"{prefix}_{digest}"


def _tile_dataset_state_signature(result: HandRecognitionResult) -> Tuple:
    """生成用于 watch 模式去重的当前牌桌可见牌状态签名。"""
    return (
        tuple((t.code, bool(t.is_drawn_tile)) for t in result.tiles),
        tuple(
            (seat, tuple(t.code for t in result.rivers[seat].tiles))
            for seat in RIVER_SEAT_ORDER
            if seat in result.rivers
        ),
        tuple(
            (seat, tuple((g.meld_type, g.mpsz) for g in result.melds[seat].melds))
            for seat in RIVER_SEAT_ORDER
            if seat in result.melds
        ),
    )


def save_tile_crops_dataset(
    result: HandRecognitionResult,
    dataset_dir: Path = DEFAULT_TILE_DATASET_DIR,
    *,
    source_tag: str = "frame",
    client_bgr: Optional[np.ndarray] = None,
) -> List[Path]:
    """将手牌、四家牌河与四家副露可见牌面按日麻 MPSZ 标签分目录保存为 PNG 训练切片。"""
    if not result.mahjong_detected:
        return []

    candidates: List[Tuple[str, Optional[np.ndarray], str]] = []

    for idx, t in enumerate(result.tiles):
        crop = t.crop_bgr
        if crop is None and client_bgr is not None:
            ch, cw = client_bgr.shape[:2]
            sx1, sy1, _, _ = result.stage_rect
            bx1, by1, bx2, by2 = t.bbox_stage
            gx1 = max(0, min(cw, int(sx1 + bx1)))
            gy1 = max(0, min(ch, int(sy1 + by1)))
            gx2 = max(0, min(cw, int(sx1 + bx2)))
            gy2 = max(0, min(ch, int(sy1 + by2)))
            if gx2 > gx1 and gy2 > gy1:
                crop = client_bgr[gy1:gy2, gx1:gx2]
        region_tag = f"hand_drawn_{idx:02d}" if t.is_drawn_tile else f"hand_{idx:02d}"
        candidates.append((t.code, crop, region_tag))

    for seat in RIVER_SEAT_ORDER:
        if seat not in result.rivers:
            continue
        for t in result.rivers[seat].tiles:
            region_tag = f"river_{seat}_r{t.row}_{t.index_in_row:02d}" + ("_riichi" if t.is_riichi else "")
            candidates.append((t.code, t.crop_bgr, region_tag))

    for seat in RIVER_SEAT_ORDER:
        if seat not in result.melds:
            continue
        for g_idx, grp in enumerate(result.melds[seat].melds):
            for t_idx, t in enumerate(grp.tiles):
                if t.is_face_down:
                    continue
                suffix = "_kakan" if t.is_kakan_added else ("_called" if t.is_called else "")
                region_tag = f"meld_{seat}_g{g_idx:02d}_{grp.meld_type}_{t_idx:02d}{suffix}"
                candidates.append((t.code, t.crop_bgr, region_tag))

    dataset_root = Path(dataset_dir)
    if (dataset_root / "tile").is_dir() and not any(
        (dataset_root / c).is_dir() for c in TILE_CN_NAMES
    ):
        tile_root = dataset_root / "tile"
    else:
        tile_root = dataset_root
    safe_tag = _sanitize_tile_source_tag(source_tag)
    now_ts = time.time()
    ts_ms = time.strftime("%Y%m%d_%H%M%S", time.localtime(now_ts)) + f"_{int((now_ts % 1.0) * 1000):03d}"

    saved_paths: List[Path] = []
    seq = 0
    for code, crop, region_tag in candidates:
        if code not in TILE_CN_NAMES:
            continue
        if (
            crop is None
            or not isinstance(crop, np.ndarray)
            or crop.size == 0
            or crop.ndim < 2
            or crop.shape[0] < 2
            or crop.shape[1] < 2
        ):
            continue
        label_dir = tile_root / code
        label_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{safe_tag}_{ts_ms}_{seq:04d}_{region_tag}"
        out_path = label_dir / f"{stem}.png"
        if out_path.exists():
            dup_idx = 1
            while True:
                cand_path = label_dir / f"{stem}_{dup_idx}.png"
                if not cand_path.exists():
                    out_path = cand_path
                    break
                dup_idx += 1
        ok, encoded = cv2.imencode(".png", crop)
        if not ok:
            raise RuntimeError(f"无法将牌面切片编码为 PNG: {out_path}")
        out_path.write_bytes(encoded.tobytes())
        saved_paths.append(out_path)
        seq += 1

    return saved_paths


# ============================================================================
# [计划删除 / Deprecated]
# 因为已经有了前置截屏高光防抖，这部分 watch 模式下的 3 帧多数投票防抖代码计划删除。
# 当前默认关闭，仅在显式附带 --watch-meld-debounce 参数时才会启用。
# ============================================================================
class _WatchMeldStabilizer:
    """[计划删除] watch 模式下的跨帧副露防抖器（因为已经有了前置防抖，这部分代码计划删除，仅在附带参数时启用）。"""

    def __init__(self, window_size: int = 3) -> None:
        self._window_size = max(1, int(window_size))
        self._history: Dict[str, List[List[MeldGroup]]] = {s: [] for s in RIVER_SEAT_ORDER}

    def reset(self) -> None:
        for seat in RIVER_SEAT_ORDER:
            self._history[seat].clear()

    def stabilize(self, result: HandRecognitionResult) -> None:
        if not result.mahjong_detected:
            self.reset()
            return
        if not result.melds:
            return

        for seat in RIVER_SEAT_ORDER:
            mres = result.melds.get(seat)
            if mres is None:
                continue
            cur_groups = list(mres.melds)
            hist = self._history[seat]
            if not cur_groups:
                # 连续 2 帧无副露（如新开局）才清空该座位历史，避免单帧漏检闪空
                if not hist or len(hist[-1]) == 0:
                    hist.clear()
                    continue
                hist.append([])
                if len(hist) > self._window_size:
                    hist.pop(0)
                continue

            # 若组数发生变化（新增副露或换局），立即重置该座位窗口以零延迟响应新局面
            non_empty_hist = [h for h in hist if h]
            if non_empty_hist and len(non_empty_hist[-1]) != len(cur_groups):
                hist.clear()
                non_empty_hist = []

            hist.append(cur_groups)
            if len(hist) > self._window_size:
                hist.pop(0)

            aligned = [h for h in hist if len(h) == len(cur_groups)]
            if len(aligned) <= 1:
                continue

            stable_groups: List[MeldGroup] = []
            for g_idx, cur_g in enumerate(cur_groups):
                cands = [h[g_idx] for h in aligned if len(h[g_idx].tiles) == len(cur_g.tiles)]
                if not cands:
                    stable_groups.append(cur_g)
                    continue
                # 统计 (meld_type, mpsz) 频次，优先明确类型（非 open）、高出现频次与高平均置信度
                bucket_cnt: Dict[Tuple[str, str], int] = {}
                bucket_conf: Dict[Tuple[str, str], float] = {}
                bucket_rep: Dict[Tuple[str, str], MeldGroup] = {}
                for g in cands:
                    key = (g.meld_type, g.mpsz)
                    bucket_cnt[key] = bucket_cnt.get(key, 0) + 1
                    mean_c = float(np.mean([t.confidence for t in g.tiles])) if g.tiles else 0.0
                    bucket_conf[key] = max(bucket_conf.get(key, 0.0), mean_c)
                    bucket_rep[key] = g
                best_key = max(
                    bucket_cnt.keys(),
                    key=lambda k: (1 if k[0] != "open" else 0, bucket_cnt[k], bucket_conf[k]),
                )
                stable_groups.append(bucket_rep[best_key])

            mres.melds = stable_groups
            mres.mpsz_list = [g.mpsz for g in stable_groups]


def run_watch_loop(
    *,
    from_screen: bool,
    window_keyword: str = "雀魂麻将",
    monitor_index: Optional[int] = None,
    interval: float = DEFAULT_WATCH_INTERVAL_SEC,
    show_cn: bool = False,
    save: bool = False,
    debug_dir: Path = Path("debug_output"),
    save_tiles: bool = False,
    tile_dataset_dir: Path = DEFAULT_TILE_DATASET_DIR,
    classifier: Optional[object] = None,
    locator: Optional[object] = None,
    locator_score_thresh: float = 0.35,
    locator_nms_iou: float = 0.45,
    locator_bad_thresh: float = 0.55,
    renderer: Optional[InPlaceTerminalRenderer] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    max_iterations: Optional[int] = None,
    avoid_glare: bool = True,
    glare_max_retries: int = DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES,
    glare_retry_delay: float = DEFAULT_GLARE_DEBOUNCE_DELAY_SEC,
    watch_meld_debounce: bool = False,
    show_advice: bool = True,
    advice_top_k: int = 5,
) -> int:
    """持续监视窗口或屏幕画面，并在终端中原地覆写刷新识别结果"""
    interval_sec = parse_watch_interval(interval)
    if max_iterations is not None and max_iterations <= 0:
        return 0

    clf = classifier if classifier is not None else RiichiTileClassifier()
    rend = renderer if renderer is not None else InPlaceTerminalRenderer()
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    debug_path = Path(debug_dir)
    tile_dataset_path = Path(tile_dataset_dir)
    # [计划删除] 因为已经有了前置防抖，3 帧多数投票防抖默认关闭，仅在附带 --watch-meld-debounce 参数时启用
    meld_stabilizer = _WatchMeldStabilizer(window_size=3) if watch_meld_debounce else None
    last_valid_advice: Optional[DiscardAdviceResult] = None
    last_saved_tile_sig: Optional[Tuple] = None
    total_saved_tiles: int = 0
    # Tier L1: 跨帧舞台矩形与记分盘四角几何缓存
    geometry_cache: Optional[_WatchGeometryCache] = None
    # Tier L2: 严格逐像素全等 (np.array_equal) 静止帧识别结果缓存（--watch-meld-debounce 时禁用）
    l2_stage_bgr: Optional[np.ndarray] = None
    l2_stage_rect: Optional[Tuple[int, int, int, int]] = None
    l2_client_bgr: Optional[np.ndarray] = None
    l2_result: Optional[HandRecognitionResult] = None

    count = 0
    try:
        while True:
            tick_start = time.monotonic()
            client_bgr: Optional[np.ndarray] = None
            source_desc = ""
            error_text: Optional[str] = None

            preloc = _PrelocatedStage()
            static_nogame_hint: Optional[np.ndarray] = (
                l2_client_bgr
                if (
                    from_screen
                    and not watch_meld_debounce
                    and l2_result is not None
                    and not l2_result.mahjong_detected
                    and l2_client_bgr is not None
                )
                else None
            )
            try:
                client_bgr, source_desc = _capture_live_source(
                    from_screen=from_screen,
                    window_keyword=window_keyword,
                    monitor_index=monitor_index,
                    avoid_glare=avoid_glare,
                    glare_max_retries=glare_max_retries,
                    glare_retry_delay=glare_retry_delay,
                    _prelocated_out=preloc,
                    _geometry_cache=geometry_cache,
                    _static_nogame_bgr=static_nogame_hint,
                )
            except (RuntimeError, ValueError) as exc:
                if from_screen:
                    error_text = f"画面来源: 屏幕缓冲区\n屏幕缓冲区获取失败：{exc}"
                else:
                    error_text = f"画面来源: 窗口「{window_keyword}」\n窗口获取失败：{exc}"

            if error_text is not None or client_bgr is None:
                geometry_cache = None
                l2_stage_bgr = None
                l2_stage_rect = None
                l2_client_bgr = None
                l2_result = None
                frame_text = error_text or f"画面来源: {'屏幕缓冲区' if from_screen else f'窗口「{window_keyword}」'}\n画面获取失败"
            else:
                # Tier L1: 若前置高光防抖未验证缓存（如 --no-glare-debounce 或窗口模式未命中），直接做 <1ms 校验
                l1_hit = False
                if geometry_cache is not None:
                    if preloc.compass_checked:
                        if (
                            preloc.stage_rect == geometry_cache.stage_rect
                            and preloc.compass_quad is not None
                            and client_bgr.shape[:2] == geometry_cache.frame_shape
                        ):
                            l1_hit = True
                        else:
                            geometry_cache = None
                    else:
                        if _validate_cached_stage_and_compass(client_bgr, geometry_cache):
                            preloc.stage_rect = geometry_cache.stage_rect
                            preloc.compass_quad = geometry_cache.compass_quad
                            preloc.compass_checked = True
                            l1_hit = True
                        else:
                            geometry_cache = None

                # Tier L2: 仅对严格逐像素完全一致 (np.array_equal) 的静止帧复用结果（绝不做模糊差分）
                l2_t0 = time.perf_counter()
                l2_eligible = (not watch_meld_debounce) and (not preloc.glare_detected)
                result: Optional[HandRecognitionResult] = None
                if l2_eligible and l2_result is not None:
                    if l2_result.mahjong_detected:
                        if (
                            l1_hit
                            and preloc.stage_rect is not None
                            and l2_stage_rect == preloc.stage_rect
                            and l2_stage_bgr is not None
                        ):
                            sx1, sy1, sx2, sy2 = preloc.stage_rect
                            cur_stage_view = client_bgr[sy1:sy2, sx1:sx2]
                            if (
                                cur_stage_view.shape == l2_stage_bgr.shape
                                and np.array_equal(cur_stage_view, l2_stage_bgr)
                            ):
                                elapsed_ms = max(0.0, (time.perf_counter() - l2_t0) * 1000.0)
                                result = replace(l2_result, recognition_time_ms=elapsed_ms)
                    elif (
                        l2_client_bgr is not None
                        and client_bgr.shape == l2_client_bgr.shape
                        and np.array_equal(client_bgr, l2_client_bgr)
                    ):
                        elapsed_ms = max(0.0, (time.perf_counter() - l2_t0) * 1000.0)
                        result = replace(l2_result, recognition_time_ms=elapsed_ms)

                if result is None:
                    result = analyze_mahjong_image(
                        client_bgr,
                        classifier=clf,
                        from_screen=from_screen,
                        prelocated_stage_rect=preloc.stage_rect,
                        prelocated_compass_quad=preloc.compass_quad,
                        prelocated_compass_checked=preloc.compass_checked,
                        compute_advice=show_advice,
                        collect_tile_crops=save_tiles,
                        locator=locator,
                        locator_score_thresh=locator_score_thresh,
                        locator_nms_iou=locator_nms_iou,
                        locator_bad_thresh=locator_bad_thresh,
                    )
                    # [计划删除] 仅在显式启用 --watch-meld-debounce 时执行 3 帧多数投票防抖
                    if meld_stabilizer is not None:
                        meld_stabilizer.stabilize(result)

                    # 刷新 Tier L1 几何缓存
                    if result.mahjong_detected and result.compass_quad_stage is not None:
                        if not l1_hit or geometry_cache is None:
                            geometry_cache = _make_watch_geometry_cache(
                                client_bgr.shape[:2],
                                result.stage_rect,
                                result.compass_quad_stage,
                            )
                    else:
                        geometry_cache = None

                    # 刷新 Tier L2 严格全等帧缓存（高光回退帧或 --watch-meld-debounce 绝不写入 L2）
                    if l2_eligible:
                        if result.mahjong_detected and geometry_cache is not None:
                            sx1, sy1, sx2, sy2 = result.stage_rect
                            l2_stage_bgr = client_bgr[sy1:sy2, sx1:sx2].copy()
                            l2_stage_rect = result.stage_rect
                            l2_client_bgr = None
                            l2_result = result
                        elif not result.mahjong_detected:
                            l2_stage_bgr = None
                            l2_stage_rect = None
                            l2_client_bgr = client_bgr.copy()
                            l2_result = result
                        else:
                            l2_stage_bgr = None
                            l2_stage_rect = None
                            l2_client_bgr = None
                            l2_result = None
                    else:
                        l2_stage_bgr = None
                        l2_stage_rect = None
                        l2_client_bgr = None
                        l2_result = None

                if not result.mahjong_detected:
                    geometry_cache = None
                    last_valid_advice = None
                    last_saved_tile_sig = None
                elif show_advice:
                    cur_adv = result.discard_advice
                    if cur_adv is not None and (cur_adv.is_win or cur_adv.options):
                        last_valid_advice = cur_adv
                    elif last_valid_advice is not None and cur_adv is not None:
                        # 绝不原地修改 result.discard_advice，避免污染 L2 缓存对象
                        result = replace(result, discard_advice=last_valid_advice)
                frame_text = format_recognition_report(
                    result,
                    source_desc,
                    show_cn=show_cn,
                    show_advice=show_advice,
                    advice_top_k=advice_top_k,
                )
                if save:
                    raw_out, vis_out, txt_out = _save_debug_artifacts(
                        client_bgr, result, debug_path, from_screen=from_screen
                    )
                    frame_text += f"\n原始截图已保存至: {raw_out.resolve()}"
                    frame_text += f"\n调试标注图已保存至: {vis_out.resolve()}"
                    frame_text += f"\n检测框数据已保存至: {txt_out.resolve()}"
                if save_tiles:
                    if not result.mahjong_detected:
                        last_saved_tile_sig = None
                    else:
                        sig = _tile_dataset_state_signature(result)
                        if sig != last_saved_tile_sig:
                            saved_tile_paths = save_tile_crops_dataset(
                                result,
                                tile_dataset_path,
                                source_tag=("screen" if from_screen else "window"),
                                client_bgr=client_bgr,
                            )
                            last_saved_tile_sig = sig
                            total_saved_tiles += len(saved_tile_paths)
                            frame_text += (
                                f"\n牌面切片本次保存 {len(saved_tile_paths)} 张"
                                f"（累计 {total_saved_tiles} 张）至: {tile_dataset_path.resolve()}"
                            )
                        else:
                            frame_text += (
                                f"\n牌面切片无变化（累计已保存 {total_saved_tiles} 张）: "
                                f"{tile_dataset_path.resolve()}"
                            )

            now_ts = time.time()
            tenths = min(9, int((now_ts % 1.0) * 10))
            now_str = time.strftime("%H:%M:%S", time.localtime(now_ts)) + f".{tenths}"
            frame_text += f"\n[持续监视 | 间隔: {interval_sec:.1f}s | 更新: {now_str} | 按 Ctrl+C 退出]"
            rend.render(frame_text)

            count += 1
            if max_iterations is not None and count >= max_iterations:
                break

            remaining = max(0.0, interval_sec - (time.monotonic() - tick_start))
            sleeper(remaining)
    except KeyboardInterrupt:
        return 0
    finally:
        rend.finish()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    # 确保 Windows 终端 UTF-8 中文正常输出（同时覆盖 stdout 与 stderr）
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    parser = argparse.ArgumentParser(description="雀魂麻将零入侵牌桌识别与何切建议工具（WGC 捕获，识别手牌、四家牌河与副露并实时计算最优切牌）")
    parser.add_argument("--window", default="雀魂麻将", help="要查找并通过 Windows Graphics Capture (WGC) 捕获的窗口标题关键字（默认：雀魂麻将）")
    parser.add_argument("--image", default=None, help="可选：直接分析指定的本地截图路径，跳过实时窗口截取")
    parser.add_argument("--screen", action="store_true", help="直接从系统屏幕缓冲区截屏并分析（无需按标题查找窗口句柄）")
    parser.add_argument("--monitor", type=int, default=None, help="配合 --screen 使用：显示器编号（默认为主屏；0=全虚拟桌面；1,2,...=指定显示器）")
    parser.add_argument("--debug-dir", default="debug_output", help="保存截图、识别标注图与检测框数据文本的目录（默认：debug_output）")
    parser.add_argument(
        "--save",
        action="store_true",
        help="同时保存原始截图（*_raw.png）、调试标注图（*_debug.png）与检测框坐标数据（*_boxes.txt），并自动附加时间戳与序号防止重名覆盖（默认仅在内存中处理，不保存文件）",
    )
    parser.add_argument(
        "--save-tiles",
        action="store_true",
        help="启用牌面截图保存：将手牌、四家牌河与四家副露可见牌面按日麻 MPSZ 标记分类保存到视觉识别训练数据集目录",
    )
    parser.add_argument(
        "--tile-dataset-dir",
        default=str(DEFAULT_TILE_DATASET_DIR),
        help="配合 --save-tiles 使用：牌面训练切片输出根目录（默认：vision_training/data_set/tile）",
    )
    parser.add_argument(
        "--no-glare-debounce",
        action="store_true",
        help="关闭截图时的牌面高光遮挡检测与自动重截防抖（默认开启）",
    )
    parser.add_argument(
        "--glare-retries",
        type=int,
        default=DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES,
        help=f"检测到牌面高光遮挡时的最大重截次数（默认：{DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES}）",
    )
    parser.add_argument(
        "--glare-delay",
        type=float,
        default=DEFAULT_GLARE_DEBOUNCE_DELAY_SEC,
        help=f"高光防抖两次重截之间的间隔秒数（默认：{DEFAULT_GLARE_DEBOUNCE_DELAY_SEC}）",
    )
    parser.add_argument(
        "--cn",
        "--chinese",
        dest="show_cn",
        action="store_true",
        help="在手牌与牌河输出中附加中文牌面（默认仅输出 MPSZ 记法）",
    )
    parser.add_argument(
        "--no-advice",
        action="store_true",
        help="关闭牌理向听与切牌建议输出（默认开启）",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="切牌建议最多展示前 K 项候选（默认：5）",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="持续监视当前窗口或屏幕，按设定间隔原地刷新输出（按 Ctrl+C 退出）",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_WATCH_INTERVAL_SEC,
        help="配合 --watch 使用：监视刷新间隔，单位秒（默认：1.0，最小分度值 0.1 秒 / 100ms）",
    )
    # [计划删除] 因为已经有了前置防抖，这部分 3 帧多数投票防抖参数与逻辑计划删除
    parser.add_argument(
        "--watch-meld-debounce",
        action="store_true",
        help="配合 --watch 使用：启用旧版 3 帧多数投票副露防抖（默认关闭；因已有前置高光防抖，该功能计划删除）",
    )
    parser.add_argument(
        "--cnn-model",
        default=None,
        help="可选：使用训练好的 CNN 单牌分类模型路径（.onnx 或 .pt）替代传统规则分类器",
    )
    parser.add_argument(
        "--locator-model",
        default=None,
        help="可选：使用训练好的 CNN 牌位定位模型路径（.onnx 或 .pt），须配合 --cnn-model 联合启用两阶段识别",
    )
    parser.add_argument(
        "--locator-score-thresh",
        type=float,
        default=0.35,
        help="配合 --locator-model 使用：定位热力图峰值阈值（默认：0.35）",
    )
    parser.add_argument(
        "--locator-nms-iou",
        type=float,
        default=0.45,
        help="配合 --locator-model 使用：定位候选框 NMS IoU 阈值（默认：0.45）",
    )
    parser.add_argument(
        "--locator-bad-thresh",
        type=float,
        default=0.55,
        help="配合 --locator-model 使用：单牌分类器拒绝 bad 误检的概率阈值（默认：0.55）",
    )
    args = parser.parse_args(argv)

    try:
        watch_interval = parse_watch_interval(args.interval)
    except ValueError as exc:
        parser.error(str(exc))

    if args.glare_retries < 0:
        parser.error("--glare-retries 不能为负数")
    if not math.isfinite(args.glare_delay) or args.glare_delay < 0.0:
        parser.error("--glare-delay 必须为非负有限数值")
    if args.top_k < 1:
        parser.error("--top-k 必须大于等于 1")
    if not math.isfinite(args.locator_score_thresh) or not (0.0 <= args.locator_score_thresh <= 1.0):
        parser.error("--locator-score-thresh 必须在 [0.0, 1.0] 范围内")
    if not math.isfinite(args.locator_nms_iou) or not (0.0 <= args.locator_nms_iou <= 1.0):
        parser.error("--locator-nms-iou 必须在 [0.0, 1.0] 范围内")
    if not math.isfinite(args.locator_bad_thresh) or not (0.0 <= args.locator_bad_thresh <= 1.0):
        parser.error("--locator-bad-thresh 必须在 [0.0, 1.0] 范围内")

    if args.watch and args.image:
        parser.error("--watch 仅支持监视窗口或屏幕（--screen），不能与 --image 同时使用")

    if args.locator_model and not args.cnn_model:
        print("错误：使用 --locator-model 启用两阶段 CNN 识别时，必须同时指定 --cnn-model 单牌分类模型路径。", file=sys.stderr)
        return 1

    cnn_model_path: Optional[Path] = Path(args.cnn_model) if args.cnn_model else None
    locator_model_path: Optional[Path] = Path(args.locator_model) if args.locator_model else None
    if cnn_model_path is not None and not cnn_model_path.exists():
        print(f"错误：找不到 CNN 模型文件 {cnn_model_path}", file=sys.stderr)
        return 1
    if locator_model_path is not None and not locator_model_path.exists():
        print(f"错误：找不到定位模型文件 {locator_model_path}", file=sys.stderr)
        return 1

    cnn_classifier = TileCnnBackend(cnn_model_path) if cnn_model_path is not None else None
    locator_backend = (
        TileLocatorBackend(
            locator_model_path,
            tile_classifier=cnn_classifier,
            bad_reject_thresh=args.locator_bad_thresh,
            score_thresh=args.locator_score_thresh,
            nms_iou=args.locator_nms_iou,
        )
        if locator_model_path is not None
        else None
    )

    avoid_glare = not args.no_glare_debounce
    debug_dir = Path(args.debug_dir)
    tile_dataset_dir = Path(args.tile_dataset_dir)
    if args.watch:
        return run_watch_loop(
            from_screen=args.screen,
            window_keyword=args.window,
            monitor_index=args.monitor,
            interval=watch_interval,
            show_cn=args.show_cn,
            save=args.save,
            debug_dir=debug_dir,
            save_tiles=args.save_tiles,
            tile_dataset_dir=tile_dataset_dir,
            classifier=cnn_classifier,
            locator=locator_backend,
            locator_score_thresh=args.locator_score_thresh,
            locator_nms_iou=args.locator_nms_iou,
            locator_bad_thresh=args.locator_bad_thresh,
            avoid_glare=avoid_glare,
            glare_max_retries=args.glare_retries,
            glare_retry_delay=args.glare_delay,
            watch_meld_debounce=args.watch_meld_debounce,
            show_advice=not args.no_advice,
            advice_top_k=args.top_k,
        )

    from_screen = False
    img_path: Optional[Path] = None
    preloc = _PrelocatedStage()

    if args.image:
        img_path = Path(args.image)
        if not img_path.exists():
            print(f"错误：找不到图像文件 {img_path}", file=sys.stderr)
            return 1
        raw_bytes = np.fromfile(str(img_path), dtype=np.uint8)
        client_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if client_bgr is None:
            print(f"错误：无法解码图像文件 {img_path}", file=sys.stderr)
            return 1
        source_desc = f"本地图像文件 ({img_path})"
    else:
        from_screen = bool(args.screen)
        try:
            client_bgr, source_desc = _capture_live_source(
                from_screen=from_screen,
                window_keyword=args.window,
                monitor_index=args.monitor,
                avoid_glare=avoid_glare,
                glare_max_retries=args.glare_retries,
                glare_retry_delay=args.glare_delay,
                _prelocated_out=preloc,
            )
        except (RuntimeError, ValueError) as exc:
            prefix = "屏幕缓冲区获取失败" if from_screen else "窗口获取失败"
            print(f"{prefix}：{exc}", file=sys.stderr)
            return 2

    result = analyze_mahjong_image(
        client_bgr,
        classifier=cnn_classifier,
        from_screen=from_screen,
        prelocated_stage_rect=preloc.stage_rect,
        prelocated_compass_quad=preloc.compass_quad,
        prelocated_compass_checked=preloc.compass_checked,
        compute_advice=not args.no_advice,
        collect_tile_crops=args.save_tiles,
        locator=locator_backend,
        locator_score_thresh=args.locator_score_thresh,
        locator_nms_iou=args.locator_nms_iou,
        locator_bad_thresh=args.locator_bad_thresh,
    )
    print_recognition_report(
        result,
        source_desc,
        show_cn=args.show_cn,
        show_advice=not args.no_advice,
        advice_top_k=args.top_k,
    )

    if args.save:
        raw_out, vis_out, txt_out = _save_debug_artifacts(
            client_bgr, result, debug_dir, from_screen=from_screen, img_path=img_path
        )
        print(f"原始截图已保存至: {raw_out.resolve()}")
        print(f"调试标注图已保存至: {vis_out.resolve()}")
        print(f"检测框数据已保存至: {txt_out.resolve()}")

    if args.save_tiles:
        source_tag = img_path.stem if img_path is not None else ("screen" if from_screen else "window")
        saved_tiles = save_tile_crops_dataset(
            result,
            tile_dataset_dir,
            source_tag=source_tag,
            client_bgr=client_bgr,
        )
        print(f"牌面切片已保存 (共 {len(saved_tiles)} 张) 至: {tile_dataset_dir.resolve()}")

    if from_screen and not result.mahjong_detected:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())