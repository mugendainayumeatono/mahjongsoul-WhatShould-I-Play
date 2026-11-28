#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
雀魂麻将 (Mahjong Soul) 窗口捕获与下部手牌识别脚本

功能：
1. 自动查找本地运行的“雀魂麻将”窗口（支持桌面客户端 Jantama_MahjongSoul 与浏览器窗口），
   自动适配 Windows 高 DPI 缩放、WebGL 硬件加速渲染截图（PrintWindow PW_RENDERFULLCONTENT + ImageGrab 回退）。
2. 自动去除窗口黑边还原 16:9 游戏画布，定位画面下部立牌手牌区域，精确切分紧邻的每一张麻将牌（兼容摸牌间距与鼠标悬停弹起牌）。
3. 识别全部 37 种日麻牌面（1m-9m/0m, 1p-9p/0p, 1s-9s/0s, 1z-7z），按日本立直麻将常见 MPSZ 记录法输出结果。

用法：
    python recognize_mahjong.py
    python recognize_mahjong.py --image path/to/screenshot.png
    python recognize_mahjong.py --window-title "雀魂麻将" --debug-dir ./debug_out
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab

# Windows 平台按需导入 pywin32
if sys.platform == "win32":
    import win32api
    import win32con
    import win32gui
    import win32process
    import win32ui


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


@dataclass
class DetectedTile:
    """单张检测到的手牌信息"""
    code: str                     # 日麻单张编码，如 '1m', '0p', '7z'
    confidence: float             # 分类置信度 (0~1)
    bbox_stage: Tuple[int, int, int, int]  # 在 16:9 游戏舞台中的 (x1, y1, x2, y2)
    is_drawn_tile: bool = False   # 是否为右侧独立自摸牌（与主手牌存在明显间距）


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


@dataclass
class PlayerRiverResult:
    """单家牌河识别结果（按出牌时间顺序排列）"""
    seat: str
    seat_cn: str
    tiles: List[DiscardTile]
    mpsz_ordered: str
    mpsz_sorted: str


@dataclass
class HandRecognitionResult:
    """整副手牌与四家牌河识别结果"""
    tiles: List[DetectedTile]
    mpsz_compact: str             # 标准合并记法（赤五记为0），如 12306m456p789s112z
    mpsz_plain: str               # 不区分赤宝牌记法（赤五记为5），如 12356m456p789s112z
    mpsz_split_drawn: Optional[str]  # 若存在摸牌间距，输出如 "12306m456p789s11z + 2z"
    stage_rect: Tuple[int, int, int, int]  # (sx1, sy1, sx2, sy2)
    rivers: Dict[str, PlayerRiverResult] = field(default_factory=dict)
    compass_quad_stage: Optional[Tuple[Tuple[float, float], ...]] = None
    drawn_tile: Optional[DetectedTile] = None
    mahjong_detected: bool = False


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


# ============================================================================
# Windows 窗口定位与高清截图
# ============================================================================

def enable_dpi_awareness() -> None:
    """启用 Per-Monitor DPI 感知，防止 Windows 125%/150%/200% 缩放导致窗口底部被裁切"""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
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


def _get_process_name_by_hwnd(hwnd: int) -> str:
    """根据窗口句柄获取进程可执行文件名"""
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        hproc = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not hproc:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = ctypes.c_ulong(512)
            if ctypes.windll.kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
                return os.path.basename(buf.value)
        finally:
            ctypes.windll.kernel32.CloseHandle(hproc)
    except Exception:
        pass
    return ""


def find_mahjong_window(target_title: str = "雀魂麻将") -> Tuple[int, str, str]:
    """
    查找“雀魂麻将”窗口，返回 (hwnd, window_title, process_name)。
    优先级：
    1. 进程名为 Jantama_MahjongSoul.exe 或标题完全等于 "雀魂麻将"
    2. 标题包含 target_title（排除编辑器和终端窗口）
    3. 标题包含 "雀魂" / "Mahjong Soul" / "Jantama"
    """
    if sys.platform != "win32":
        raise RuntimeError("窗口捕获仅支持 Windows 平台，非 Windows 环境请使用 --image 参数。")

    enable_dpi_awareness()
    candidates: List[Tuple[int, int, str, str]] = []

    def _enum_cb(hwnd: int, _) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd).strip()
        if not title:
            return True
        proc_name = _get_process_name_by_hwnd(hwnd)
        proc_lower = proc_name.lower()
        if proc_lower in EXCLUDED_PROCESS_NAMES:
            return True

        # 过滤过小的悬浮框/辅助窗口
        try:
            l, t, r, b = win32gui.GetClientRect(hwnd)
            if (r - l) < 320 or (b - t) < 200:
                if not win32gui.IsIconic(hwnd):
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
            candidates.append((score, hwnd, title, proc_name))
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
        desk = get_current_desktop_name()
        if desk.lower() != "default":
            raise RuntimeError(
                f"当前终端运行在隔离桌面环境 ({desk}) 中，无法跨沙箱枚举用户主桌面 (Default) 上的“{target_title}”窗口。\n"
                f"请在普通 Windows 终端（PowerShell / CMD）中直接运行本脚本，或在设置中关闭终端沙箱 (Terminal Sandbox) 后重试。"
            )
        raise RuntimeError(f"未找到标题包含“{target_title}”的可见窗口，请确认雀魂麻将已打开。")

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_hwnd, best_title, best_proc = candidates[0]
    return best_hwnd, best_title, best_proc


def capture_window_client_bgr(hwnd: int) -> np.ndarray:
    """
    截取指定窗口的客户区 (Client Area) 画面，返回 OpenCV BGR 数组。
    优先使用 PrintWindow(PW_RENDERFULLCONTENT=2) 捕获硬件加速画面（即使窗口被部分遮挡也可正常截取），
    若驱动不支持导致全黑则自动回退到前台 ImageGrab。
    """
    enable_dpi_awareness()
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        time.sleep(0.25)

    wx1, wy1, wx2, wy2 = win32gui.GetWindowRect(hwnd)
    win_w, win_h = wx2 - wx1, wy2 - wy1
    cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
    client_w, client_h = cr - cl, cb - ct
    cx1, cy1 = win32gui.ClientToScreen(hwnd, (cl, ct))
    cx2, cy2 = cx1 + client_w, cy1 + client_h

    if win_w <= 0 or win_h <= 0 or client_w <= 0 or client_h <= 0:
        raise RuntimeError(f"窗口尺寸异常: window=({win_w}x{win_h}), client=({client_w}x{client_h})")

    # 方法1：PrintWindow + PW_RENDERFULLCONTENT (2) 捕获 Electron/Chromium WebGL 内容
    hwnd_dc = win32gui.GetWindowDC(hwnd)
    mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    save_dc = mfc_dc.CreateCompatibleDC()
    bitmap = win32ui.CreateBitmap()
    bitmap.CreateCompatibleBitmap(mfc_dc, win_w, win_h)
    save_dc.SelectObject(bitmap)

    try:
        PW_RENDERFULLCONTENT = 0x00000002
        ok = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), PW_RENDERFULLCONTENT)
        bmp_info = bitmap.GetInfo()
        bmp_bytes = bitmap.GetBitmapBits(True)
        full_bgra = np.frombuffer(bmp_bytes, dtype=np.uint8).reshape((bmp_info["bmHeight"], bmp_info["bmWidth"], 4))
        full_bgr = full_bgra[:, :, :3].copy()
    finally:
        win32gui.DeleteObject(bitmap.GetHandle())
        save_dc.DeleteDC()
        mfc_dc.DeleteDC()
        win32gui.ReleaseDC(hwnd, hwnd_dc)

    # 裁剪出纯净客户区（去除标题栏与 Windows 阴影边框）
    ox1 = max(0, min(win_w - 1, cx1 - wx1))
    oy1 = max(0, min(win_h - 1, cy1 - wy1))
    ox2 = max(ox1 + 1, min(win_w, ox1 + client_w))
    oy2 = max(oy1 + 1, min(win_h, oy1 + client_h))
    client_bgr = full_bgr[oy1:oy2, ox1:ox2]

    if ok and client_bgr.size > 0 and float(client_bgr.std()) > 4.5 and float(client_bgr.mean()) > 4.0:
        return client_bgr

    # 方法2：回退到前台屏幕区域截取
    try:
        win32gui.SetForegroundWindow(hwnd)
        time.sleep(0.18)
    except Exception:
        pass
    cx1, cy1 = win32gui.ClientToScreen(hwnd, (0, 0))
    cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
    pil_img = ImageGrab.grab(bbox=(cx1, cy1, cx1 + (cr - cl), cy1 + (cb - ct)), all_screens=True)
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def list_display_monitors() -> List[Tuple[int, int, int, int]]:
    """
    枚举当前系统所有显示器的桌面坐标区域 [(left, top, right, bottom), ...]，
    并将主显示器排在第一位（索引 0）。
    """
    if sys.platform != "win32":
        return []
    enable_dpi_awareness()
    monitors: List[Tuple[bool, Tuple[int, int, int, int]]] = []
    try:
        for hmon, _, _ in win32api.EnumDisplayMonitors():
            info = win32api.GetMonitorInfo(hmon)
            rect = tuple(int(v) for v in info["Monitor"])
            is_primary = bool(info.get("Flags", 0) & 1)
            monitors.append((is_primary, rect))
    except Exception:
        pass
    if not monitors:
        w = int(win32api.GetSystemMetrics(0))
        h = int(win32api.GetSystemMetrics(1))
        if w > 0 and h > 0:
            return [(0, 0, w, h)]
        return []
    monitors.sort(key=lambda item: (0 if item[0] else 1, item[1][0], item[1][1]))
    return [rect for _, rect in monitors]


def capture_screen_buffer_bgr(
    monitor_index: Optional[int] = None,
    bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    直接从系统屏幕显示缓冲区 (GDI GetDC(0) + BitBlt CAPTUREBLT，异常或黑屏时回退 ImageGrab)
    抓取屏幕图像，返回 (screen_bgr, (left, top, right, bottom))。

    参数:
        monitor_index: None 表示主显示器；0 表示跨所有显示器的完整虚拟桌面；
                       >= 1 表示第 N 块显示器（1-based，按 list_display_monitors() 顺序）。
        bbox: 可选的显式截取区域 (left, top, right, bottom)，优先级高于 monitor_index。
    """
    if bbox is not None:
        left, top, right, bottom = (int(v) for v in bbox)
        if right <= left or bottom <= top:
            raise ValueError(f"截取区域 bbox 无效: {bbox}")
    elif monitor_index is not None and monitor_index < 0:
        raise ValueError(f"显示器编号 monitor_index 不能为负数: {monitor_index}")

    if sys.platform != "win32":
        pil_img = ImageGrab.grab(bbox=bbox)
        rgb = np.array(pil_img)
        if rgb.size == 0:
            raise RuntimeError("无法从屏幕缓冲区获取有效画面（截取结果为空）。")
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if bbox is None:
            return bgr, (0, 0, bgr.shape[1], bgr.shape[0])
        return bgr, (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))

    enable_dpi_awareness()

    if bbox is not None:
        left, top, right, bottom = (int(v) for v in bbox)
    elif monitor_index is None:
        left, top = 0, 0
        right = int(win32api.GetSystemMetrics(0))
        bottom = int(win32api.GetSystemMetrics(1))
    elif monitor_index == 0:
        left = int(win32api.GetSystemMetrics(76))
        top = int(win32api.GetSystemMetrics(77))
        right = left + int(win32api.GetSystemMetrics(78))
        bottom = top + int(win32api.GetSystemMetrics(79))
    else:
        monitors = list_display_monitors()
        if monitor_index > len(monitors):
            raise ValueError(f"显示器编号 {monitor_index} 超出范围（共检测到 {len(monitors)} 块显示器）")
        left, top, right, bottom = monitors[monitor_index - 1]

    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        raise RuntimeError(f"屏幕缓冲区尺寸异常: ({width}x{height})")

    screen_bgr: Optional[np.ndarray] = None
    src_dc = None
    mfc_dc = None
    mem_dc = None
    bmp = None
    try:
        src_dc = win32gui.GetDC(0)
        if src_dc:
            mfc_dc = win32ui.CreateDCFromHandle(src_dc)
            mem_dc = mfc_dc.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(mfc_dc, width, height)
            mem_dc.SelectObject(bmp)
            CAPTUREBLT = 0x40000000
            mem_dc.BitBlt((0, 0), (width, height), mfc_dc, (left, top), win32con.SRCCOPY | CAPTUREBLT)
            bmp_info = bmp.GetInfo()
            bmp_bytes = bmp.GetBitmapBits(True)
            bgra = np.frombuffer(bmp_bytes, dtype=np.uint8).reshape((bmp_info["bmHeight"], bmp_info["bmWidth"], 4))
            candidate = bgra[:, :, :3].copy()
            if candidate.size > 0 and (float(candidate.std()) > 1.0 or float(candidate.mean()) > 1.0):
                screen_bgr = candidate
    except Exception:
        screen_bgr = None
    finally:
        if bmp is not None:
            try:
                win32gui.DeleteObject(bmp.GetHandle())
            except Exception:
                pass
        if mem_dc is not None:
            try:
                mem_dc.DeleteDC()
            except Exception:
                pass
        if mfc_dc is not None:
            try:
                mfc_dc.DeleteDC()
            except Exception:
                pass
        if src_dc:
            try:
                win32gui.ReleaseDC(0, src_dc)
            except Exception:
                pass

    if screen_bgr is None:
        try:
            pil_img = ImageGrab.grab(bbox=(left, top, right, bottom), all_screens=True)
            rgb = np.array(pil_img)
            if rgb.size > 0:
                candidate = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if candidate.size > 0 and (float(candidate.std()) > 1.0 or float(candidate.mean()) > 1.0):
                    screen_bgr = candidate
        except Exception:
            screen_bgr = None

    if screen_bgr is None or screen_bgr.size == 0 or (float(screen_bgr.std()) <= 1.0 and float(screen_bgr.mean()) <= 1.0):
        desk = get_current_desktop_name()
        if desk.lower() != "default":
            raise RuntimeError(
                f"当前终端运行在隔离桌面环境 ({desk}) 中，无法跨沙箱读取用户主桌面 (Default) 的屏幕缓冲区。\n"
                f"请在普通 Windows 终端（PowerShell / CMD）中直接运行本脚本，或在设置中关闭终端沙箱 (Terminal Sandbox) 后重试。"
            )
        raise RuntimeError("无法从屏幕缓冲区获取有效画面（截取结果为空或全黑）。")

    return screen_bgr, (left, top, right, bottom)


# ============================================================================
# 16:9 游戏舞台提取与下部手牌分割
# ============================================================================

def _locate_embedded_mahjong_stage(full_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    当输入图像为整张桌面截图（含浏览器/任务栏等其它窗口）而非单纯游戏窗口时，
    全局搜索桌央场风/记分盘并吸附到游戏窗口四边，返回 (x1, y1, x2, y2)。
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
    tile_bg = _build_river_tile_face_mask(small)
    tile_bar = cv2.dilate(tile_bg, np.ones((3, 3), dtype=np.uint8))

    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    dark = (v_ch < 120) & (s_ch < 130)
    red_b = ((h_ch <= 12) | (h_ch >= 168)) & (s_ch > 110) & (v_ch < 195)
    cmask = ((tile_bar == 0) & (dark | red_b)).astype(np.uint8) * 255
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
    if (wx2_r - wx1_r) >= 240 and (wy2_r - wy1_r) >= 180:
        q_rough = detect_table_compass(full_bgr[wy1_r:wy2_r, wx1_r:wx2_r])
        if q_rough is not None:
            q_abs = q_rough + np.array([wx1_r, wy1_r], dtype=np.float32)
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

    full_gray = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    xa_h = max(0, int(round(fcx - 1.5 * fcw)))
    xb_h = min(fw, int(round(fcx + 1.5 * fcw)))
    if xb_h - xa_h < 20:
        return None
    dy = np.abs(full_gray[1:, xa_h:xb_h] - full_gray[:-1, xa_h:xb_h]).mean(axis=1)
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
    dx = np.abs(full_gray[ya_v:yb_v, 1:] - full_gray[ya_v:yb_v, :-1]).mean(axis=0)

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
    if detect_table_compass(crop) is None:
        return None
    return (wx1, wy1, wx2, wy2)


def extract_active_stage(client_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    去除窗口非 16:9 比例产生的上下/左右黑边，并支持从整张桌面截图中自动裁剪出雀魂游戏画布。
    返回 (stage_bgr, (sx1, sy1, sx2, sy2))。
    """
    h, w = client_bgr.shape[:2]
    gray = cv2.cvtColor(client_bgr, cv2.COLOR_BGR2GRAY)

    # 检测上下左右纯黑边 (亮度均值与高分位都很低)
    row_p95 = np.percentile(gray, 95, axis=1)
    col_p95 = np.percentile(gray, 95, axis=0)

    valid_rows = np.where(row_p95 > 16)[0]
    valid_cols = np.where(col_p95 > 16)[0]

    if len(valid_rows) < h * 0.4 or len(valid_cols) < w * 0.4:
        sx1, sy1, sx2, sy2 = 0, 0, w, h
        stage_bgr = client_bgr
    else:
        sy1, sy2 = int(valid_rows[0]), int(valid_rows[-1]) + 1
        sx1, sx2 = int(valid_cols[0]), int(valid_cols[-1]) + 1
        stage_bgr = client_bgr[sy1:sy2, sx1:sx2]

    if detect_table_compass(stage_bgr) is None:
        embedded = _locate_embedded_mahjong_stage(stage_bgr)
        if embedded is not None:
            ex1, ey1, ex2, ey2 = embedded
            return stage_bgr[ey1:ey2, ex1:ex2], (sx1 + ex1, sy1 + ey1, sx1 + ex2, sy1 + ey2)

    return stage_bgr, (sx1, sy1, sx2, sy2)


def _fill_interior_holes(mask_u8: np.ndarray) -> np.ndarray:
    """填充二值掩码内部封闭孔洞（使麻将牌白底内部的彩色图案变成实心白色矩形）"""
    h, w = mask_u8.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask_u8
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask_u8, holes)


def segment_bottom_hand_tiles(stage_bgr: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], bool]]:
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

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    H_ch, S_ch, V_ch = cv2.split(hsv)
    L_ch = lab[:, :, 0]

    # 自适应象牙白牌底阈值（兼顾正常亮牌与立直/食替变暗状态）
    p92_v = float(np.percentile(V_ch, 92))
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

    # 若存在宽度接近单张牌的独立块（如右侧自摸牌），优先用其宽度校准单牌节距；否则融合牌高比例与16:9画布标准牌宽比例
    single_widths = [
        (b[2] - b[0]) for b in standing_blocks
        if 0.60 * ref_face_h <= (b[2] - b[0]) <= 0.86 * ref_face_h
    ]
    est_pitch = (
        float(np.median(single_widths))
        if single_widths
        else (0.5 * (0.722 * ref_face_h) + 0.5 * (0.0458 * sw))
    )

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
            seam_sig = np.zeros(bw, dtype=np.float32)

            block_gray = gray_roi[by1:by2, bx1:bx2]
            grad_x = np.abs(cv2.Sobel(block_gray, cv2.CV_32F, 1, 0, ksize=3))

            for x in range(2, bw - 2):
                yt, yb = int(col_top[x]), int(col_bot[x])
                ch = yb - yt
                if ch < med_h * 0.6:
                    continue
                # 上下留白带无牌面花纹干扰，拼缝处亮度显著下降且水平梯度升高
                m_top = block_gray[yt + int(0.03 * ch):yt + int(0.13 * ch), x]
                m_bot = block_gray[yb - int(0.13 * ch):yb - int(0.03 * ch), x]
                margin_dark = 255.0 - 0.5 * (
                    (float(m_top.mean()) if m_top.size else 240.0) +
                    (float(m_bot.mean()) if m_bot.size else 240.0)
                )
                edge_strength = float(grad_x[yt + int(0.05 * ch):yb - int(0.05 * ch), x].mean())
                # 若左右两列存在悬停高度阶跃，也是极强的分界信号
                step_jump = abs(float(col_top[min(bw - 1, x + 2)]) - float(col_top[max(0, x - 2)])) * 4.0
                seam_sig[x] = margin_dark * 1.4 + edge_strength * 0.5 + step_jump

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

            if (ty2_rel - ty1_rel) > med_h * 1.12:
                ty1_rel = ty2_rel - int(round(med_h))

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

    if 1 <= len(results) <= 13 and not results[-1][1]:
        probed_drawn = _probe_drawn_tile_right_of_hand(stage_bgr, results)
        if probed_drawn is not None:
            results.append(probed_drawn)

    return results


def _probe_drawn_tile_right_of_hand(
    stage_bgr: np.ndarray,
    hand_results: Sequence[Tuple[Tuple[int, int, int, int], bool]],
) -> Optional[Tuple[Tuple[int, int, int, int], bool]]:
    """
    当主连通域流程未检出右侧独立摸牌时（例如 1s 等深色图案贴边导致 floodFill 泄入牌内），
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
    py1 = max(0, y_top_med - int(round(0.42 * tile_h)))
    py2 = min(sh, y_bot_med + int(round(0.12 * tile_h)))
    if (px2 - px1) < 0.85 * tile_w or (py2 - py1) < 0.85 * tile_h:
        return None

    probe_bgr = stage_bgr[py1:py2, px1:px2]
    p_hsv = cv2.cvtColor(probe_bgr, cv2.COLOR_BGR2HSV)
    p_bgr_i16 = probe_bgr.astype(np.int16)
    p_chroma = p_bgr_i16.max(axis=2) - p_bgr_i16.min(axis=2)

    v_min = max(122, min(168, int(round(hand_face_v * 0.62))))
    p_ivory = (p_hsv[:, :, 2] >= v_min) & (p_hsv[:, :, 1] <= 38) & (p_chroma <= 38)
    p_clean = cv2.morphologyEx(p_ivory.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

    # 先过滤掉牌间高亮竖条/小噪点，再轻微闭运算将因深色图案分割成多段的同一张单牌重新连成整块
    n_pre, lbl_pre, st_pre, _ = cv2.connectedComponentsWithStats(p_clean, connectivity=8)
    filtered_fg = np.zeros_like(p_clean)
    min_pre_area = tile_w * tile_h * 0.14
    min_pre_h = tile_h * 0.52
    for lbl in range(1, n_pre):
        _, _, _, ch_i, area_i = st_pre[lbl]
        if area_i >= min_pre_area or ch_i >= min_pre_h:
            filtered_fg[lbl_pre == lbl] = 255

    if int((filtered_fg > 0).sum()) < int(tile_w * tile_h * 0.25):
        return None

    close_h = max(5, int(round(0.14 * tile_h)))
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

        gx1, gy1, gx2, gy2 = px1 + int(cx), py1 + int(cy), px1 + int(cx + cw), py1 + int(cy + ch)
        gap = gx1 - last_x2
        if not (0.12 * tile_w <= gap <= 0.78 * tile_w):
            continue
        if not (0.78 * tile_w <= cw <= 1.22 * tile_w):
            continue
        if not (0.85 * tile_h <= ch <= 1.18 * tile_h):
            continue
        if abs(gy2 - y_bot_med) > 0.40 * tile_h or gy1 < (y_top_med - 0.42 * tile_h):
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

def _build_river_tile_face_mask(stage_bgr: np.ndarray) -> np.ndarray:
    """构建牌河白色/模切灰白/粉色宝牌底二值掩码，排除高饱和桌布花纹干扰"""
    hsv = cv2.cvtColor(stage_bgr, cv2.COLOR_BGR2HSV)
    b = stage_bgr[:, :, 0].astype(np.int16)
    g = stage_bgr[:, :, 1].astype(np.int16)
    r = stage_bgr[:, :, 2].astype(np.int16)
    chroma = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
    neutral = (hsv[:, :, 2] >= 130) & (hsv[:, :, 1] <= 26) & (chroma <= 26)
    pink_dora = (
        (r >= 155) & (g >= 120) & (b >= 118)
        & ((r - g) >= 18) & ((r - g) <= 68)
        & (np.abs(g - b) <= 16)
        & (hsv[:, :, 1] <= 74)
    )
    return (neutral | pink_dora).astype(np.uint8) * 255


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
    if not (540 <= orig_h <= 660):
        scale = float(H_WORK) / float(orig_h)
        work_w = max(64, int(round(orig_w * scale)))
        work_h = H_WORK
        interp = cv2.INTER_AREA if orig_h > H_WORK else cv2.INTER_CUBIC
        work_bgr = cv2.resize(stage_bgr, (work_w, work_h), interpolation=interp)
        work_tile_mask = _build_river_tile_face_mask(work_bgr)
    else:
        work_w, work_h = orig_w, orig_h
        work_bgr = stage_bgr
        work_tile_mask = tile_bg_mask if tile_bg_mask is not None else _build_river_tile_face_mask(work_bgr)

    scale_x = float(work_w) / float(orig_w)
    scale_y = float(work_h) / float(orig_h)

    rx1, rx2 = int(round(work_w * 0.33)), int(round(work_w * 0.67))
    ry1, ry2 = int(round(work_h * 0.24)), int(round(work_h * 0.60))
    if rx2 - rx1 < 40 or ry2 - ry1 < 40:
        return None

    roi_bgr = work_bgr[ry1:ry2, rx1:rx2]
    roi_h, roi_w = roi_bgr.shape[:2]
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    tile_barrier = cv2.dilate(work_tile_mask[ry1:ry2, rx1:rx2], np.ones((3, 3), dtype=np.uint8))

    # 记分盘主体为深灰黑框，东北角/各角点缀风牌标志（红/蓝/深色），但不得跨越牌底隔离带
    h_ch, s_ch, v_ch = roi_hsv[:, :, 0], roi_hsv[:, :, 1], roi_hsv[:, :, 2]
    dark_body = (v_ch < 120) & (s_ch < 130)
    red_badge = ((h_ch <= 12) | (h_ch >= 168)) & (s_ch > 110) & (v_ch < 195)
    c_mask = ((tile_barrier == 0) & (dark_body | red_badge)).astype(np.uint8) * 255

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
            comp_h = roi_hsv[:, :, 0][comp_roi]
            comp_s = roi_hsv[:, :, 1][comp_roi]
            comp_v = roi_hsv[:, :, 2][comp_roi]
            gold_frac = float(((comp_h >= 12) & (comp_h <= 38) & (comp_s >= 50) & (comp_v >= 85)).mean())
            if gold_frac < 0.008:
                continue
            if area > best_area:
                best_area = float(area)
                best_lbl = lbl

    if best_lbl < 0:
        return None

    bx, by, bw, bh, _ = stats[best_lbl]
    comp = (labels == best_lbl)

    ys_list: List[float] = []
    ls_list: List[float] = []
    rs_list: List[float] = []
    for yr in range(int(bh * 0.12), int(bh * 0.88)):
        xs = np.where(comp[by + yr, bx:bx + bw])[0]
        if len(xs) > bw * 0.70:
            ys_list.append(float(ry1 + by + yr))
            ls_list.append(float(rx1 + bx + xs[0]))
            rs_list.append(float(rx1 + bx + xs[-1]))

    tops: List[float] = []
    bots: List[float] = []
    for xr in range(int(bw * 0.20), int(bw * 0.80)):
        ys = np.where(comp[by:by + bh, bx + xr])[0]
        if len(ys) > bh * 0.70:
            tops.append(float(ry1 + by + ys[0]))
            bots.append(float(ry1 + by + ys[-1]))

    if len(ys_list) < 8 or len(tops) < 8 or len(bots) < 8:
        return None

    def _fit_x_of_y(ys: List[float], xs: List[float]) -> Optional[Tuple[float, float]]:
        pts = np.stack([xs, ys], axis=1).reshape(-1, 1, 2).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        if abs(float(vy)) < 1e-4:
            return None
        m = float(vx) / float(vy)
        b = float(x0) - m * float(y0)
        return m, b

    fit_l = _fit_x_of_y(ys_list, ls_list)
    fit_r = _fit_x_of_y(ys_list, rs_list)
    if fit_l is None or fit_r is None:
        return None

    ml, bl = fit_l
    mr, br = fit_r
    y_top = float(np.median(tops))
    y_bot = float(np.median(bots))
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
    quad_work[:, 0] /= scale_x
    quad_work[:, 1] /= scale_y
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
        return crop_bgr, float(np.percentile(v_ch, 85))

    face_v = float(np.percentile(white_vals, 85))

    def _scan_trim(edge: str, max_frac: float, v_ratio: float) -> int:
        if edge in ("top", "bottom"):
            limit = int(ch * max_frac)
            rng = range(0, limit) if edge == "top" else range(ch - 1, ch - 1 - limit, -1)
            trimmed = 0
            for idx in rng:
                rv80 = float(np.percentile(v_ch[idx, :], 80))
                if rv80 < face_v * v_ratio:
                    trimmed += 1
                else:
                    break
            return trimmed
        limit = int(cw * max_frac)
        rng = range(0, limit) if edge == "left" else range(cw - 1, cw - 1 - limit, -1)
        trimmed = 0
        for idx in rng:
            cv80 = float(np.percentile(v_ch[:, idx], 80))
            if cv80 < face_v * v_ratio:
                trimmed += 1
            else:
                break
        return trimmed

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
    x_start: int,
    x_end: int,
    tw_nom: float,
    th_nom: float,
    col_top_full: np.ndarray,
    col_height_full: np.ndarray,
    x_origin: int,
) -> Optional[Tuple[int, int]]:
    """
    在连续舍牌水平区间 [x_start, x_end] 中检测是否存在横置立直宣言牌。
    横置牌宽度约为 1.25~1.55 * tw_nom，且顶部明显低于直立牌（或高度明显更矮）。
    """
    span = x_end - x_start
    if span < tw_nom * 1.15:
        return None

    rel_a = max(0, x_start - x_origin)
    rel_b = min(len(col_top_full), x_end - x_origin)
    if rel_b - rel_a < int(tw_nom * 1.1):
        return None

    tops_seg = col_top_full[rel_a:rel_b]
    heights_seg = col_height_full[rel_a:rel_b]
    valid_h = heights_seg > (th_nom * 0.35)
    if int(valid_h.sum()) < int(tw_nom * 0.8):
        return None

    # 计算总宽度相对直立牌节距的余数，判断是否具备横置多出的 ~0.35 * tw_nom
    upright_est = span / tw_nom
    frac_mod = upright_est - math.floor(upright_est) if "math" in globals() else (upright_est - int(upright_est))
    # 单独一张横置牌: span 在 [1.18*tw_nom, 1.62*tw_nom] 且高度 < 0.84 * th_nom
    if 1.18 * tw_nom <= span <= 1.62 * tw_nom and float(np.median(heights_seg[valid_h])) < 0.84 * th_nom:
        return (x_start, x_end)

    # 多张牌中包含一张横置牌时，总宽通常偏离整倍节距 0.18..0.68
    if not (0.18 <= frac_mod <= 0.72):
        return None

    ref_top = float(np.percentile(tops_seg[valid_h], 25))
    ref_h = float(np.percentile(heights_seg[valid_h], 80))
    low_mask = valid_h & (
        ((tops_seg - ref_top) >= max(4.0, 0.12 * th_nom))
        | ((ref_h - heights_seg) >= max(8.0, 0.11 * th_nom))
    )
    # 寻找最长连续“顶部下沉或高度明显变矮”片段
    best_len = 0
    best_seg = None
    cur_start: Optional[int] = None
    for i, flag in enumerate(low_mask):
        if flag and cur_start is None:
            cur_start = i
        elif not flag and cur_start is not None:
            if i - cur_start > best_len:
                best_len = i - cur_start
                best_seg = (cur_start, i)
            cur_start = None
    if cur_start is not None and (len(low_mask) - cur_start) > best_len:
        best_len = len(low_mask) - cur_start
        best_seg = (cur_start, len(low_mask))

    if best_seg is None:
        return None
    if 1.15 * tw_nom <= best_len <= 1.62 * tw_nom:
        return (x_start + best_seg[0], x_start + best_seg[1])
    return None


def segment_discard_rivers(
    stage_bgr: np.ndarray,
) -> Tuple[Optional[np.ndarray], Dict[str, List[dict]]]:
    """
    基于桌央记分盘单应性变换，将四家牌河统一旋转到正下方标准视角并逐张切分。
    返回 (compass_quad_stage, {seat: [tile_dict, ...]})。
    """
    sh, sw = stage_bgr.shape[:2]
    tile_bg = _build_river_tile_face_mask(stage_bgr)
    compass_quad = detect_table_compass(stage_bgr, tile_bg)
    if compass_quad is None:
        return None, {}

    S = 360.0
    C = 900.0
    CANVAS = 1800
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
        return compass_quad, {}

    warped = cv2.warpPerspective(stage_bgr, H_mat, (CANVAS, CANVAS), flags=cv2.INTER_CUBIC)
    w_tile = cv2.warpPerspective(tile_bg, H_mat, (CANVAS, CANVAS), flags=cv2.INTER_NEAREST)
    w_solid = cv2.morphologyEx(w_tile, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    w_solid = _fill_interior_holes(w_solid)
    w_solid = cv2.morphologyEx(w_solid, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))

    seat_configs = [
        ("self",   None,                          "bottom", 0.181),
        ("right",  cv2.ROTATE_90_CLOCKWISE,       "left",   0.189),
        ("across", cv2.ROTATE_180,                "top",    0.180),
        ("left",   cv2.ROTATE_90_COUNTERCLOCKWISE, "right",  0.190),
    ]

    rivers_raw: Dict[str, List[dict]] = {seat: [] for seat in RIVER_SEAT_ORDER}

    for seat, rot_code, south_edge, tw_ratio in seat_configs:
        w_img = warped if rot_code is None else cv2.rotate(warped, rot_code)
        w_msk = w_solid if rot_code is None else cv2.rotate(w_solid, rot_code)
        w_gray = cv2.cvtColor(w_img, cv2.COLOR_BGR2GRAY).astype(np.float32)

        tw_nom = tw_ratio * S
        th_nom = 0.252 * S

        x_zone1 = int(round(C - 0.66 * S))
        x_zone2 = int(round(C + 1.40 * S))
        slot0_a = int(round(C - 0.55 * S))
        slot0_b = int(round(C - 0.35 * S))

        # 定位第 0 排起始 y
        y_scan_a = int(round(C + 0.52 * S))
        y_scan_b = int(round(C + 0.72 * S))
        slot0_row_occ = (w_msk[y_scan_a:y_scan_b, slot0_a:slot0_b] > 0).mean(axis=1)
        hit_y = np.where(slot0_row_occ >= 0.30)[0]
        if len(hit_y) == 0:
            continue

        ry_cur = y_scan_a + int(hit_y[0])
        x_row0_start: Optional[int] = None

        for r_idx in range(3):
            if r_idx > 0:
                # 仅当上一排满 6 张（或含横置立直牌 >= 5 张）时才继续探测下一排
                prev_row_tiles = [t for t in rivers_raw[seat] if t["row"] == r_idx - 1]
                prev_has_riichi = any(t["is_riichi"] for t in prev_row_tiles)
                if len(prev_row_tiles) < (5 if prev_has_riichi else 6):
                    break

                # 在上一排底边下方寻找第 r_idx 排起始 y
                search_ya = max(ry_cur + int(0.18 * S), ry_prev_bot)
                search_yb = min(CANVAS - int(0.20 * S), search_ya + int(0.14 * S))
                if search_yb <= search_ya:
                    break
                sx_a = x_row0_start if x_row0_start is not None else slot0_a
                sx_b = min(CANVAS, sx_a + int(round(0.20 * S)))
                occ_next = (w_msk[search_ya:search_yb, sx_a:sx_b] > 0).mean(axis=1)
                hits_next = np.where(occ_next >= 0.30)[0]
                if len(hits_next) == 0:
                    break
                ry_cand = search_ya + int(hits_next[0])
                # 确认左侧第 0 张位置确实存在实体牌块（防止误入下方头像/按钮）
                check_h = min(CANVAS, ry_cand + int(round(0.20 * S)))
                if float((w_msk[ry_cand:check_h, sx_a:sx_b] > 0).mean()) < 0.35:
                    break
                ry_cur = ry_cand

            # 对家(across)第0排顶边在原画面为南侧(+y)，先剥离顶边露出的3D牌身立面再搜索排间暗缝
            if r_idx == 0 and south_edge == "top":
                fv_ya = min(CANVAS - 2, ry_cur + int(round(0.08 * S)))
                fv_yb = min(CANVAS - 1, ry_cur + int(round(0.18 * S)))
                if fv_yb > fv_ya:
                    fv_top = float(np.percentile(w_gray[fv_ya:fv_yb, slot0_a:slot0_b], 85))
                    top_lim = min(CANVAS - 2, ry_cur + int(round(0.08 * S)))
                    while ry_cur < top_lim and float(np.percentile(w_gray[ry_cur, slot0_a:slot0_b], 85)) < fv_top * 0.90:
                        ry_cur += 1

            # 确定本排底边 ry2：默认约 0.285*S，若下方存在紧邻下一排则在 [0.195*S, 0.275*S] 找水平暗缝谷底
            ry_max = min(CANVAS, ry_cur + int(round(0.295 * S)))
            seam_ya = ry_cur + int(round(0.21 * S))
            seam_yb = min(ry_max, ry_cur + int(round(0.288 * S)))
            ry2 = ry_max
            if seam_yb > seam_ya + 4:
                x_check_a = x_row0_start if x_row0_start is not None else slot0_a
                x_check_b = min(CANVAS, x_check_a + int(round(0.95 * S)))
                row_fill_seam = (w_msk[seam_ya:seam_yb, x_check_a:x_check_b] > 0).mean(axis=1)
                min_idx = int(np.argmin(row_fill_seam))
                if float(row_fill_seam[min_idx]) < 0.38:
                    ry2 = seam_ya + min_idx + 1
                else:
                    # 掩码上下排连在一起时，在 [0.195*S, 0.275*S] 用每行 85 分位亮度找牌间暗缝（不受字形笔画干扰）
                    seam_g_ya = ry_cur + int(round(0.195 * S))
                    seam_g_yb = min(ry_max, ry_cur + int(round(0.275 * S)))
                    if seam_g_yb > seam_g_ya + 2:
                        row_p85_seam = np.percentile(w_gray[seam_g_ya:seam_g_yb, x_check_a:x_check_b], 85, axis=1)
                        ry2 = seam_g_ya + int(np.argmin(row_p85_seam)) + 1

            if ry2 - ry_cur < int(0.14 * S):
                break

            row_msk = w_msk[ry_cur:ry2, x_zone1:x_zone2] > 0
            row_gray = w_gray[ry_cur:ry2, x_zone1:x_zone2]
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
            max_bridge = int(round(0.065 * S))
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
            if gap_run <= max_bridge:
                pass
            x_end = x_zone1 + rel_end
            if x_end - x_start < int(round(0.48 * tw_nom)):
                break

            # 剥离左右两家首/尾牌在原图南侧(+y)突出的 3D 牌身立面，避免整体网格偏移
            w_hsv_row = cv2.cvtColor(w_img[ry_cur:ry2, x_zone1:x_zone2], cv2.COLOR_BGR2HSV)
            v_row = w_hsv_row[:, :, 2]
            s_row = w_hsv_row[:, :, 1]
            if south_edge == "left":
                ref_a = max(0, rel_start + int(round(0.06 * S)))
                ref_b = min(v_row.shape[1], rel_start + int(round(0.16 * S)))
                if ref_b > ref_a:
                    ref_vals = v_row[:, ref_a:ref_b][s_row[:, ref_a:ref_b] < 74]
                    if ref_vals.size >= 12:
                        fv0 = float(np.percentile(ref_vals, 85))
                        trim_lim = min(rel_end - int(round(0.45 * tw_nom)), rel_start + int(round(0.08 * S)))
                        while rel_start < trim_lim and float(np.percentile(v_row[:, rel_start], 80)) < fv0 * 0.90:
                            rel_start += 1
                        x_start = x_zone1 + rel_start
                        if r_idx == 0:
                            x_row0_start = x_start
            elif south_edge == "right":
                ref_a = max(0, rel_end - int(round(0.16 * S)))
                ref_b = min(v_row.shape[1], rel_end - int(round(0.06 * S)))
                if ref_b > ref_a:
                    ref_vals = v_row[:, ref_a:ref_b][s_row[:, ref_a:ref_b] < 74]
                    if ref_vals.size >= 12:
                        fvn = float(np.percentile(ref_vals, 85))
                        trim_lim = max(rel_start + int(round(0.45 * tw_nom)), rel_end - int(round(0.08 * S)))
                        while rel_end > trim_lim and float(np.percentile(v_row[:, rel_end - 1], 80)) < fvn * 0.90:
                            rel_end -= 1
                        x_end = x_zone1 + rel_end

            if x_end - x_start < int(round(0.48 * tw_nom)):
                break

            # 计算垂直拼缝信号与每列顶边/高度（用于精确定位切分边界与横置立直牌）
            rh = ry2 - ry_cur
            rw = row_msk.shape[1]
            col_has = row_msk.any(axis=0)
            col_top = np.where(col_has, np.argmax(row_msk, axis=0), rh).astype(np.float32)
            col_bot = np.where(col_has, rh - np.argmax(row_msk[::-1, :], axis=0), 0).astype(np.float32)
            col_h = np.maximum(0.0, col_bot - col_top)

            seam_sig = np.zeros(rw, dtype=np.float32)
            for rx in range(2, rw - 2):
                if not col_has[rx]:
                    continue
                yt, yb = int(col_top[rx]), int(col_bot[rx])
                ch = yb - yt
                if ch < th_nom * 0.45:
                    continue
                m_top = row_gray[yt + int(0.03 * ch):yt + int(0.13 * ch), rx]
                m_bot = row_gray[yb - int(0.13 * ch):yb - int(0.03 * ch), rx]
                margin_dark = 255.0 - 0.5 * (
                    (float(m_top.mean()) if m_top.size else 235.0) +
                    (float(m_bot.mean()) if m_bot.size else 235.0)
                )
                step_jump = abs(float(col_top[min(rw - 1, rx + 2)]) - float(col_top[max(0, rx - 2)])) * 3.0
                seam_sig[rx] = margin_dark * 1.4 + step_jump

            riichi_iv = _detect_riichi_tile_interval(
                x_start, x_end, tw_nom, th_nom, col_top, col_h, x_zone1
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

            # 先测量本排直立牌的统一上下边界，避免单张暗色大花纹牌纵向上下被半截
            upright_ys: List[Tuple[int, int]] = []
            tile_ys: List[Tuple[int, int]] = []
            for tx1, tx2, is_riichi in intervals:
                tw_slice = max(1, tx2 - tx1)
                mc1 = tx1 + int(tw_slice * 0.20)
                mc2 = max(mc1 + 1, tx2 - int(tw_slice * 0.20))
                inner_msk = w_msk[ry_cur:ry2, mc1:mc2] > 0
                valid_cols = np.where(inner_msk.sum(axis=0) >= th_nom * 0.35)[0]
                if len(valid_cols) > 0:
                    tops = np.argmax(inner_msk[:, valid_cols], axis=0)
                    bots = (ry2 - ry_cur) - np.argmax(inner_msk[::-1, valid_cols], axis=0)
                    ty1_i = ry_cur + int(np.median(tops))
                    ty2_i = ry_cur + int(np.median(bots))
                else:
                    ty1_i, ty2_i = ry_cur, ry2
                tile_ys.append((ty1_i, ty2_i))
                if not is_riichi and (ty2_i - ty1_i) >= th_nom * 0.72:
                    upright_ys.append((ty1_i, ty2_i))

            if upright_ys:
                row_ty1 = int(np.median([p[0] for p in upright_ys]))
                row_ty2 = int(np.median([p[1] for p in upright_ys]))
            else:
                row_ty1, row_ty2 = ry_cur, ry2

            for idx_in_row, ((tx1, tx2, is_riichi), (ty1, ty2)) in enumerate(zip(intervals, tile_ys)):
                if not is_riichi and (
                    (ty2 - ty1) < (row_ty2 - row_ty1) * 0.84
                    or (ty2 - ty1) > (row_ty2 - row_ty1) * 1.12
                ):
                    ty1, ty2 = row_ty1, row_ty2

                if ty2 - ty1 < 12 or tx2 - tx1 < 10:
                    continue

                raw_crop = w_img[ty1:ty2, tx1:tx2]
                clean_crop, face_v = _trim_discard_tile_face(raw_crop, south_edge=south_edge)
                if is_riichi:
                    clean_crop = cv2.rotate(clean_crop, cv2.ROTATE_90_CLOCKWISE)

                # 将 4 个角点逆旋转并逆单应性投影回 stage_bgr 坐标系
                pts_rot = np.array(
                    [[tx1, ty1], [tx2, ty1], [tx2, ty2], [tx1, ty2]],
                    dtype=np.float32,
                )
                pts_warped = _inverse_rotate_points(pts_rot, rot_code, CANVAS)
                pts_stage = cv2.perspectiveTransform(pts_warped.reshape(1, 4, 2), H_inv).reshape(4, 2)
                pts_stage[:, 0] = np.clip(pts_stage[:, 0], 0, sw - 1)
                pts_stage[:, 1] = np.clip(pts_stage[:, 1], 0, sh - 1)

                quad_stage = tuple((int(round(px)), int(round(py))) for px, py in pts_stage)
                bx1 = int(math.floor(float(pts_stage[:, 0].min()))) if "math" in globals() else int(np.floor(pts_stage[:, 0].min()))
                by1 = int(np.floor(pts_stage[:, 1].min()))
                bx2 = int(np.ceil(pts_stage[:, 0].max()))
                by2 = int(np.ceil(pts_stage[:, 1].max()))

                rivers_raw[seat].append(
                    {
                        "crop_bgr": clean_crop,
                        "face_v": face_v,
                        "quad_stage": quad_stage,
                        "bbox_stage": (bx1, by1, bx2, by2),
                        "row": r_idx,
                        "index_in_row": idx_in_row,
                        "is_riichi": is_riichi,
                    }
                )

            ry_prev_bot = ry2

    return compass_quad, rivers_raw


# ============================================================================
# 37种日麻牌面高精度分类器（颜色解耦 + 拓扑几何不变量 + 多字体笔迹模板融合）
# ============================================================================

class RiichiTileClassifier:
    """日本立直麻将 37 种牌面分类器"""

    def __init__(self) -> None:
        self._man_templates = self._build_kanji_templates("一二三四五伍六七八九")
        self._wind_templates = self._build_kanji_templates("東南西北")
        self._hatsu_templates = self._build_kanji_templates("發发")

    @staticmethod
    def _find_available_fonts() -> List[str]:
        candidates = [
            r"C:\Windows\Fonts\simkai.ttf",
            r"C:\Windows\Fonts\STKAITI.TTF",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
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
            bot_ar = float(bands[1][1] - bands[1][0]) / float(max(gw, 1))
            gap_ratio = float(bands[1][0] - bands[0][1]) / float(max(gh, 1))
            top_h_ratio = float(bands[0][1] - bands[0][0]) / float(max(gh, 1))
            if bot_center > 0.18 and bot_ar < 0.36 and gap_ratio >= 0.16:
                return "2m", 0.96
            if bot_center > 0.18 and gap_ratio < 0.16 and top_h_ratio >= 0.38:
                return "3m", 0.92
            if bot_center < 0.08:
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
        if holes >= 1 and bot_bar > 0.32 and (left_wall < 0.22 or mid_band >= 0.74):
            bonuses["五"] += 0.12
        if bot_half_center < 0.05 and len(bands) >= 1 and top_w_ratio > 0.58:
            bonuses["六"] += 0.14
        if (bot_tip_center < 0.06 and top_w_ratio < 0.42 and ar < 0.72) or (bot_tip_center < 0.08 and row_max > 0.65 and ar < 0.85):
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
        if top_span > 0.58 and top_mid > 0.20 and valley_x >= 0.12:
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
        """判断四角独立元素是细长索子竹条 (True) 还是圆形筒子饼纹 (False)"""
        h, w = mask.shape
        quads = [
            mask[:int(0.46 * h), :int(0.46 * w)],
            mask[:int(0.46 * h), int(0.54 * w):],
            mask[int(0.54 * h):, :int(0.46 * w)],
            mask[int(0.54 * h):, int(0.54 * w):],
        ]
        ratios: List[float] = []
        for q in quads:
            ys, xs = np.where(q > 0)
            if len(ys) >= 8:
                bh = float(ys.max() - ys.min() + 1)
                bw = float(max(xs.max() - xs.min() + 1, 1))
                ratios.append(bh / bw)
        if not ratios:
            return False
        return float(np.median(ratios)) > 1.48

    @staticmethod
    def _strip_edge_seam_artifacts(mask: np.ndarray) -> np.ndarray:
        """剥离低分辨率舍牌外围残留的紧贴边界窄条拼缝/立体暗边噪点"""
        h, w = mask.shape
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        out = mask.copy()
        for lbl in range(1, n_lbl):
            x, y, bw, bh, _ = stats[lbl]
            x2, y2 = x + bw, y + bh
            if (x <= 3 and bw <= int(0.28 * w)) or (x2 >= w - 3 and bw <= int(0.28 * w)):
                out[labels == lbl] = False
            elif (y <= 3 and bh <= int(0.20 * h)) or (y2 >= h - 3 and bh <= int(0.20 * h)):
                out[labels == lbl] = False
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
        is_ink = (absorb > 48.0) | ((Sc > 65) & (Vc < 228))
        is_ink = cv2.morphologyEx(is_ink.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8)) > 0
        if is_small:
            is_ink = self._strip_edge_seam_artifacts(is_ink)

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

        # 膨胀红绿区域，剥离红/绿图案外围的抗锯齿/深色描边，得到真正独立的黑/深藏青笔迹
        halo_k = 11 if is_small else 5
        rg_u8 = ((red | green | gold).astype(np.uint8)) * 255
        halo = cv2.dilate(rg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_k, halo_k))) > 0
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

        # ====================================================================
        # 分支 A：全红牌面（含立体压纹暗影兼容）-> 红中 (7z) 或 赤五 (0m / 0p / 0s)
        # ====================================================================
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

            # 赤五万 vs 赤五筒 / 赤五索：赤五万在上下中轴 (x≈0.5, y≈0.22 & 0.78) 有浓密汉字笔迹；赤五筒/赤五索上下中间为空白
            top_center_red = float(red[int(0.10 * H):int(0.34 * H), int(0.43 * W):int(0.57 * W)].mean())
            bot_center_red = float(red[int(0.64 * H):int(0.90 * H), int(0.43 * W):int(0.57 * W)].mean())
            if top_center_red > 0.10 and bot_center_red > 0.12:
                return "0m", 0.96

            if self._is_stick_vs_circle(red):
                return "0s", 0.95
            return "0p", 0.95

        # ====================================================================
        # 分支 B：纯绿牌面 -> 2s / 3s / 4s / 6s / 8s / 6z(发)（兼顾低分辨率少红 1s）
        # ====================================================================
        if g_frac > 0.65 and r_frac < 0.055 and d_frac < 0.09:
            if is_small and r_frac > 0.025 and d_frac > 0.04:
                return "1s", 0.90
            ys, xs = np.where(green)
            x_span = float(xs.max() - xs.min() + 1) / W if len(xs) else 0.0
            mid_y = self._center_valley_y(green, half_win=10)
            mid_x = float(green[:, int(0.41 * W):int(0.59 * W)].mean())

            cy_g = int(round(0.5 * (float(ys.min()) + float(ys.max())))) if len(ys) else int(0.50 * H)
            top_xs = np.where(green[:max(2, cy_g - 2), :])[1]
            bot_xs = np.where(green[min(H - 2, cy_g + 2):, :])[1]
            top_x_span = float(top_xs.max() - top_xs.min() + 1) / W if len(top_xs) else 0.0
            bot_x_span = float(bot_xs.max() - bot_xs.min() + 1) / W if len(bot_xs) else 0.0

            # 2s：上下各一根居中竹条，横向极窄
            if x_span < 0.38 and mid_y < 0.05:
                return "2s", 0.97

            # 3s：上窄（1根居中）下宽（2根分立）
            if top_x_span < 0.38 and bot_x_span > 0.48 and mid_y < 0.09:
                return "3s", 0.97

            # 4s：四角2x2竹条，十字中心上下与左右皆留白
            if mid_x < 0.035 and mid_y < 0.05 and top_x_span > 0.45 and bot_x_span > 0.45:
                return "4s", 0.97

            # 6z(發) vs 6s / 8s：發字跨越水平中线且上下不对称；6s与8s在水平中线 y≈0.50 处有清晰断层且上下高度对称
            sym_ud = self._sym_iou(green, axis=0)
            sym_lr = self._sym_iou(green, axis=1)
            if mid_y > 0.09 or (sym_ud < 0.56 and sym_lr < 0.62):
                return "6z", 0.96

            # 6s vs 8s：6s为三列竖直竹条，列间 [0.33..0.41] 与 [0.59..0.67] 有两条纵向空白走廊；8s由斜向M/W竹条桥接无空谷
            px = green.mean(axis=0)
            val_l = float(px[int(0.32 * W):int(0.41 * W)].min())
            val_r = float(px[int(0.59 * W):int(0.68 * W)].min())
            center_col = float(px[int(0.45 * W):int(0.55 * W)].max())
            outer_col = max(float(px[int(0.14 * W):int(0.30 * W)].max()), 1e-4)

            if val_l < 0.035 and val_r < 0.035 and center_col > 0.65 * outer_col:
                return "6s", 0.96
            return "8s", 0.95

        # ====================================================================
        # 分支 C：无红色冷色牌面 -> 风牌 (1z~4z) / 纯冷色筒子 (2p / 4p / 8p) / 少红一索 (1s)
        # ====================================================================
        if r_frac < 0.05:
            ys, xs = np.where(cool)
            y_span = float(ys.max() - ys.min() + 1) / H if len(ys) else 0.0
            x_span = float(xs.max() - xs.min() + 1) / W if len(xs) else 0.0
            mid_y = self._center_valley_y(cool, half_win=8)
            mid_x = self._center_valley_x(cool, half_win=7)
            sym_lr = self._sym_iou(cool, axis=1)
            sym_ud = self._sym_iou(cool, axis=0)

            # 4p：2x2 四角圆饼，纵横十字中心走廊皆空且中段无圆饼
            mid_band_cool = float(cool[int(0.38 * H):int(0.62 * H), :].mean())
            if mid_y < 0.030 and mid_x < 0.030 and x_span > 0.45 and mid_band_cool < 0.04:
                return "4p", 0.97

            # 2p：上下两枚居中圆饼，水平中带留白，纵向中轴线有浓密墨迹
            if mid_y < 0.030 and mid_x >= 0.06:
                return "2p", 0.97

            # 8p：左右两列各4枚圆饼，纵向中轴走廊空或高度对称，且上下高度跨度大（区别于“北”等风字牌）
            side_col_max = max(
                float(cool.mean(axis=0)[int(0.14 * W):int(0.40 * W)].max()),
                float(cool.mean(axis=0)[int(0.60 * W):int(0.86 * W)].max()),
                1e-4,
            )
            if y_span > 0.66 and sym_lr > 0.65 and sym_ud > 0.62 and (
                mid_x < 0.030 or (sym_lr > 0.76 and sym_ud > 0.62) or (sym_lr > 0.70 and sym_ud > 0.70 and mid_x < 0.55 * side_col_max)
            ):
                return "8p", 0.97

            # 1s 在极小牌河截图下红色蝴蝶结可能被抗锯齿吞没（r_frac < 0.05），表现为高绿占比 + 中带非空 + 少量黑/红边缘
            if g_frac > 0.45 and mid_y >= 0.05 and (d_frac >= 0.06 or r_frac >= 0.02):
                return "1s", 0.90

            return self._classify_wind_kanji(cool)

        # ====================================================================
        # 分支 D：红+冷混合色牌面 -> 万子(1m~9m) / 筒子(1p,3p,5p,6p,7p,9p) / 索子(1s,5s,7s,9s)
        # ====================================================================
        red_tot = float(max(int(red.sum()), 1))
        cool_tot = float(max(int(cool.sum()), 1))

        red_top_share = float(red[:int(0.47 * H), :].sum()) / red_tot
        red_bot_share = float(red[int(0.46 * H):, :].sum()) / red_tot
        cool_top_share = float(cool[:int(0.50 * H), :].sum()) / cool_tot
        cool_top_60 = float(cool[:int(0.60 * H), :].sum()) / cool_tot

        # D1. 上冷下红：万子 (1m~9m) 或 6p / 7p
        if red_top_share < 0.14 and red_bot_share > 0.82 and (cool_top_share > 0.62 or cool_top_60 > 0.78):
            # 万子下半部为居中“萬”字（纵向中轴无断层）；6p/7p 下半部为 2x2 四枚红饼，纵向正中轴有空白走廊且左右对称
            bot_red_roi = red[int(0.48 * H):int(0.94 * H), :]
            bot_red_valley = self._center_valley_x(bot_red_roi, half_win=3)
            if bot_red_valley < 0.045 and g_frac < 0.45 and self._sym_iou(bot_red_roi, axis=1) > 0.52:
                top_cool_roi = cool[int(0.05 * H):int(0.47 * H), :]
                top_cool_valley = self._center_valley_x(top_cool_roi, half_win=4)
                top_cool_sym = self._sym_iou(top_cool_roi, axis=1)
                if top_cool_valley < 0.035 or top_cool_sym > 0.65:
                    return "6p", 0.96
                return "7p", 0.96

            red_ys_d1 = np.where(red)[0]
            top_cut = min(int(0.60 * H), max(int(0.46 * H), int(red_ys_d1.min()))) if len(red_ys_d1) else int(0.50 * H)
            top_numeral_mask = pure_dark[:top_cut, :]
            if int(top_numeral_mask.sum()) < 12:
                top_numeral_mask = cool[:top_cut, :]
            return self._classify_manzu_numeral(top_numeral_mask)

        # D2. 上红下绿：七索 (7s，顶部居中1根红竹 + 下方6根绿竹)
        red_ys, red_xs = np.where(red)
        mean_red_y = float(red_ys.mean()) / H if len(red_ys) else 0.5
        if mean_red_y < 0.36 and red_bot_share < 0.12 and g_frac > 0.22:
            return "7s", 0.97

        # D3. 九筒 (9p)：中间横排3枚红饼（红墨集中在 y∈[0.34,0.66] 且横向跨度宽，中段左右边缘无黑圈包裹）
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

        # D4. 九索 (9s)：中间竖列3根红竹，左右两侧各一列绿竹（按墨迹实际横向包围盒自适应定位中轴）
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
        if rel_red_mid > 0.72 and red_y_span > 0.60 and green_left > 0.06 and green_right > 0.06:
            return "9s", 0.97

        # D5. 中心红图案类：5p / 5s / 3p / 1p / 1s(幺鸡)
        tl = float(cool[:int(0.38 * H), :int(0.38 * W)].mean())
        tr = float(cool[:int(0.38 * H), int(0.62 * W):].mean())
        bl = float(cool[int(0.62 * H):, :int(0.38 * W)].mean())
        br = float(cool[int(0.62 * H):, int(0.62 * W):].mean())
        cool_mid_x = self._center_valley_x(cool, half_win=7)
        cool_mid_y = self._center_valley_y(cool, half_win=8)

        # 四角全有冷色元素、且冷色不在十字中轴出现（中心留给独立红五元素）：5p 或 5s
        if (
            min(tl, tr, bl, br) > 0.045
            and cool_mid_x < 0.075
            and cool_mid_y < 0.075
            and red_mid_col_share > 0.55
            and red_mid_row_share > 0.48
        ):
            if (g_frac > 0.42 and d_frac < 0.12) or self._is_stick_vs_circle(cool):
                return "5s", 0.96
            return "5p", 0.96

        # 对角两角有大圆饼、另外两对角空白 + 中心红圆：3p
        diag1_ok = (min(tl, br) > 0.065) and (max(tr, bl) < 0.025)
        diag2_ok = (min(tr, bl) > 0.065) and (max(tl, br) < 0.025)
        if (diag1_ok or diag2_ok) and red_mid_row_share > 0.60:
            return "3p", 0.97

        # 一筒 (1p 大饼) vs 一索 (1s 幺鸡)：
        # 1p 为居中大圆盘，牌面顶端 13% 与底端 13% 留白，且无绿色羽纹；1s 为纵向站立孔雀/麻雀图，绿羽丰富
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
# 完整识别流水线与调试可视化
# ============================================================================

def analyze_mahjong_image(
    client_bgr: np.ndarray,
    classifier: Optional[RiichiTileClassifier] = None,
    recognize_hand: bool = True,
    recognize_rivers: bool = True,
    from_screen: bool = False,
) -> HandRecognitionResult:
    """输入窗口或屏幕缓冲区图像 (BGR)，输出下部手牌与四家牌河完整识别结果"""
    if classifier is None:
        classifier = RiichiTileClassifier()

    stage_bgr, stage_rect = extract_active_stage(client_bgr)

    rivers: Dict[str, PlayerRiverResult] = {}
    compass_quad_stage: Optional[Tuple[Tuple[float, float], ...]] = None
    if recognize_rivers:
        compass_quad, rivers_raw = segment_discard_rivers(stage_bgr)
        if compass_quad is not None:
            compass_quad_stage = tuple((float(pt[0]), float(pt[1])) for pt in compass_quad)

        all_face_vs = [
            float(item["face_v"])
            for seat in RIVER_SEAT_ORDER
            for item in rivers_raw.get(seat, [])
        ]
        v_bright = float(np.percentile(all_face_vs, 90)) if all_face_vs else 0.0

        for seat in RIVER_SEAT_ORDER:
            seat_items = rivers_raw.get(seat, [])
            discard_tiles: List[DiscardTile] = []
            for item in seat_items:
                code, conf = classifier.classify_tile(item["crop_bgr"], is_low_res=True)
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
        has_compass = compass_quad_stage is not None
    else:
        has_compass = detect_table_compass(stage_bgr) is not None

    detected_tiles: List[DetectedTile] = []
    if recognize_hand and (not from_screen or has_compass):
        segmented = segment_bottom_hand_tiles(stage_bgr)
        for bbox, is_drawn in segmented:
            x1, y1, x2, y2 = bbox
            crop = stage_bgr[y1:y2, x1:x2]
            code, conf = classifier.classify_tile(crop)
            detected_tiles.append(
                DetectedTile(
                    code=code,
                    confidence=conf,
                    bbox_stage=bbox,
                    is_drawn_tile=is_drawn,
                )
            )
        if not has_compass and sum(1 for t in detected_tiles if t.code == "5z") > 4:
            detected_tiles = []

    if from_screen and not has_compass:
        detected_tiles = []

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

    return HandRecognitionResult(
        tiles=detected_tiles,
        mpsz_compact=mpsz_compact,
        mpsz_plain=mpsz_plain,
        mpsz_split_drawn=mpsz_split,
        stage_rect=stage_rect,
        rivers=rivers,
        compass_quad_stage=compass_quad_stage,
        drawn_tile=drawn_tile,
        mahjong_detected=mahjong_detected,
    )


def capture_and_analyze_screen(
    monitor_index: Optional[int] = None,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    classifier: Optional[RiichiTileClassifier] = None,
    recognize_hand: bool = True,
    recognize_rivers: bool = True,
    screen_bgr: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, HandRecognitionResult]:
    """
    直接从系统屏幕缓冲区截屏并识别画面中的雀魂麻将对局（若屏幕无雀魂窗口则返回 mahjong_detected=False）。
    当传入 screen_bgr 时跳过实际系统截屏，便于离线回放与单元测试。
    """
    if screen_bgr is None:
        screen_bgr, _ = capture_screen_buffer_bgr(monitor_index=monitor_index, bbox=bbox)
    result = analyze_mahjong_image(
        screen_bgr,
        classifier=classifier,
        recognize_hand=recognize_hand,
        recognize_rivers=recognize_rivers,
        from_screen=True,
    )
    return screen_bgr, result


def save_debug_visualization(
    client_bgr: np.ndarray,
    result: HandRecognitionResult,
    out_path: Path,
) -> None:
    """在原图上绘制手牌与四家牌河检测框及识别出的 MPSZ 编码，便于人工核对"""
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

            (tw_txt, th_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.rectangle(vis, (lx - 1, ly - th_txt - 1), (lx + tw_txt + 1, ly + 2), (20, 20, 20), -1)
            cv2.putText(vis, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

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
        summary = " | ".join(parts) if parts else "No tiles detected"
        summary_color = (80, 255, 120)
    (sum_w, _), _ = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
    cv2.rectangle(vis, (12, 12), (min(vis.shape[1] - 12, 36 + sum_w), 54), (20, 20, 20), -1)
    cv2.putText(vis, summary, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.78, summary_color, 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 兼容中文路径写入
    ok, encoded = cv2.imencode(".png", vis)
    if ok:
        out_path.write_bytes(encoded.tobytes())


def print_recognition_report(result: HandRecognitionResult, source_desc: str) -> None:
    """在终端打印标准日麻手牌与牌河识别报告"""
    print(f"画面来源: {source_desc}")
    if not result.mahjong_detected:
        print("未在画面中检测到雀魂麻将对局窗口（请确认雀魂已打开、处于对局界面且未被其他窗口遮挡）。")
        return
    if not result.tiles:
        print("未在画面下部检测到麻将立牌（若仅识别牌河或处于非对局界面可忽略）。")
    else:
        cn_seq = []
        code_seq = []
        for t in result.tiles:
            cn = TILE_CN_NAMES.get(t.code, t.code)
            if t.is_drawn_tile:
                cn_seq.append(f"[摸牌: {cn}({t.code})]")
                code_seq.append(f"| {t.code}")
            else:
                cn_seq.append(f"{cn}({t.code})")
                code_seq.append(t.code)

        if result.drawn_tile is not None:
            dt = result.drawn_tile
            print(f"检测张数: {len(result.tiles)} 张（含自摸牌: {TILE_CN_NAMES.get(dt.code, dt.code)}({dt.code})）")
        else:
            print(f"检测张数: {len(result.tiles)} 张（当前无摸牌）")
        print(f"日麻牌理记法 (MPSZ): {result.mpsz_compact}")
        if result.mpsz_plain != result.mpsz_compact:
            print(f"普通五记法 (不含赤0): {result.mpsz_plain}")
        if result.mpsz_split_drawn:
            print(f"手牌 + 自摸拆分记法: {result.mpsz_split_drawn}")
        print(f"从左到右逐张编码: {' '.join(code_seq)}")
        print(f"从左到右中文牌面: {' '.join(cn_seq)}")

    if result.rivers:
        print("--- 牌河识别结果 ---")
        for seat in RIVER_SEAT_ORDER:
            river = result.rivers.get(seat)
            if river is None or not river.tiles:
                print(f"{RIVER_SEAT_CN[seat]} (0 张): (空)")
                continue
            seq_codes = [f"{t.code}[立直]" if t.is_riichi else t.code for t in river.tiles]
            seq_cn = [
                f"{TILE_CN_NAMES.get(t.code, t.code)}[立直]" if t.is_riichi else TILE_CN_NAMES.get(t.code, t.code)
                for t in river.tiles
            ]
            print(
                f"{river.seat_cn} ({len(river.tiles)} 张): {' '.join(seq_codes)} "
                f"| MPSZ(出牌序): {river.mpsz_ordered} "
                f"| 中文: {' '.join(seq_cn)}"
            )


def main(argv: Optional[Sequence[str]] = None) -> int:
    # 确保 Windows 终端 UTF-8 中文正常输出
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="雀魂麻将窗口下部手牌与四家牌河识别工具（输出日麻 MPSZ 记录法）")
    parser.add_argument("--window-title", default="雀魂麻将", help="要查找的窗口标题关键字（默认：雀魂麻将）")
    parser.add_argument("--image", default=None, help="可选：直接分析指定的本地截图路径，跳过实时窗口截取")
    parser.add_argument("--screen", action="store_true", help="直接从系统屏幕缓冲区截屏并分析（无需按标题查找窗口句柄）")
    parser.add_argument("--monitor", type=int, default=None, help="配合 --screen 使用：显示器编号（默认为主屏；0=全虚拟桌面；1,2,...=指定显示器）")
    parser.add_argument("--debug-dir", default="test_data", help="保存截图与识别标注图的目录（默认：test_data）")
    parser.add_argument("--no-save", action="store_true", help="不保存调试截图")
    parser.add_argument("--no-rivers", action="store_true", help="跳过四家牌河识别")
    parser.add_argument("--no-hand", action="store_true", help="跳过下部手牌识别")
    args = parser.parse_args(argv)

    debug_dir = Path(args.debug_dir)
    from_screen = False
    img_path: Optional[Path] = None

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
    elif args.screen:
        from_screen = True
        try:
            client_bgr, cap_rect = capture_screen_buffer_bgr(monitor_index=args.monitor)
            source_desc = (
                f"屏幕缓冲区 (区域={cap_rect[0]},{cap_rect[1]}..{cap_rect[2]},{cap_rect[3]}, "
                f"分辨率={client_bgr.shape[1]}x{client_bgr.shape[0]})"
            )
        except (RuntimeError, ValueError) as exc:
            print(f"屏幕缓冲区获取失败：{exc}", file=sys.stderr)
            return 2
    else:
        try:
            hwnd, win_title, proc_name = find_mahjong_window(args.window_title)
            client_bgr = capture_window_client_bgr(hwnd)
            source_desc = f"窗口「{win_title}」(HWND={hwnd}, 进程={proc_name or '未知'}, 分辨率={client_bgr.shape[1]}x{client_bgr.shape[0]})"
        except RuntimeError as exc:
            print(f"窗口获取失败：{exc}", file=sys.stderr)
            return 2

    result = analyze_mahjong_image(
        client_bgr,
        recognize_hand=not args.no_hand,
        recognize_rivers=not args.no_rivers,
        from_screen=from_screen,
    )
    print_recognition_report(result, source_desc)

    if not args.no_save:
        debug_dir.mkdir(parents=True, exist_ok=True)
        if img_path is None:
            raw_name = "captured_screen.png" if from_screen else "captured_window.png"
            vis_name = "detected_screen_debug.png" if from_screen else "detected_window_debug.png"
            raw_out = debug_dir / raw_name
            ok, enc = cv2.imencode(".png", client_bgr)
            if ok:
                raw_out.write_bytes(enc.tobytes())
        else:
            vis_name = f"{img_path.stem}_debug.png"
        vis_out = debug_dir / vis_name
        save_debug_visualization(client_bgr, result, vis_out)
        print(f"调试标注图已保存至: {vis_out.resolve()}")

    if from_screen and not result.mahjong_detected:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
