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
import math
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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

DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES: int = 5
DEFAULT_GLARE_DEBOUNCE_DELAY_SEC: float = 0.12


@dataclass
class _PrelocatedStage:
    """前置高光防抖阶段已定位的游戏舞台与记分盘结果，供 analyze_mahjong_image 直接复用"""
    stage_rect: Optional[Tuple[int, int, int, int]] = None
    compass_quad: Optional[np.ndarray] = None
    compass_checked: bool = False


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


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]


class _SizeInt32(ctypes.Structure):
    _fields_ = [("Width", ctypes.c_int32), ("Height", ctypes.c_int32)]


class _DXGI_SAMPLE_DESC(ctypes.Structure):
    _fields_ = [("Count", ctypes.c_uint32), ("Quality", ctypes.c_uint32)]


class _D3D11_TEXTURE2D_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", ctypes.c_uint32), ("Height", ctypes.c_uint32), ("MipLevels", ctypes.c_uint32),
        ("ArraySize", ctypes.c_uint32), ("Format", ctypes.c_uint32), ("SampleDesc", _DXGI_SAMPLE_DESC),
        ("Usage", ctypes.c_uint32), ("BindFlags", ctypes.c_uint32), ("CPUAccessFlags", ctypes.c_uint32),
        ("MiscFlags", ctypes.c_uint32),
    ]


class _D3D11_MAPPED_SUBRESOURCE(ctypes.Structure):
    _fields_ = [("pData", ctypes.c_void_p), ("RowPitch", ctypes.c_uint32), ("DepthPitch", ctypes.c_uint32)]


def _guid_from_str(guid_str: str) -> _GUID:
    return _GUID.from_buffer_copy(uuid.UUID(guid_str).bytes_le)


# WinRT / COM / D3D11 接口 IID（严格按 Windows SDK ABI 定义）
_IID_IGraphicsCaptureSessionStatics = _guid_from_str("2224A540-5974-49AA-B232-0882536F4CB5")
_IID_IGraphicsCaptureItemInterop = _guid_from_str("3628E81B-3CAC-4C60-B7F4-23CE0E0C3356")
_IID_IGraphicsCaptureItem = _guid_from_str("79C3F95B-31F7-4EC2-A464-632EF5D30760")
_IID_IDirect3D11CaptureFramePoolStatics2 = _guid_from_str("589B103F-6BBC-5DF5-A991-02E28B3B66D5")
_IID_IDirect3D11CaptureFramePool = _guid_from_str("24EB6D22-1975-422E-82E7-780DBD8DDF24")
_IID_IGraphicsCaptureSession = _guid_from_str("814E42A9-F70F-4AD7-939B-FDDCC6EB880D")
_IID_IGraphicsCaptureSession2 = _guid_from_str("2C39AE40-7D2E-5044-804E-8B6799D4CF9E")
_IID_IGraphicsCaptureSession3 = _guid_from_str("F2CDD966-22AE-5EA1-9596-3A289344C3BE")
_IID_IDirect3D11CaptureFrame = _guid_from_str("FA50C623-38DA-4B32-ACF3-FA9734AD800E")
_IID_IDirect3DDxgiInterfaceAccess = _guid_from_str("A9B3D012-3DF2-4EE3-B8D1-8695F457D3C1")
_IID_IClosable = _guid_from_str("30D5A829-7FA4-4026-83BB-D75BAE4EA99E")
_IID_IDXGIDevice = _guid_from_str("54EC77FA-1377-44E6-8C32-88FD5F44C84C")
_IID_IDirect3DDevice = _guid_from_str("A37624AB-8D5F-4650-9D3E-9EAE3D9BC670")
_IID_ID3D11Texture2D = _guid_from_str("6F15AAF2-D208-4E89-9AB4-489535D34F9C")

_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_DWMWA_CLOAKED = 14
_DXGI_FORMAT_B8G8R8A8_UNORM = 87
_DXGI_FORMAT_R8G8B8A8_UNORM = 28
_D3D_DRIVER_TYPE_HARDWARE = 1
_D3D_DRIVER_TYPE_WARP = 5
_D3D11_CREATE_DEVICE_BGRA_SUPPORT = 0x20
_D3D11_SDK_VERSION = 7
_D3D11_USAGE_STAGING = 3
_D3D11_CPU_ACCESS_READ = 0x20000
_D3D11_MAP_READ = 1
_RO_INIT_MULTITHREADED = 1
_RPC_E_CHANGED_MODE = -2147417850  # 0x80010106
_WGC_DEFAULT_TIMEOUT_SEC = 1.5
_WGC_POLL_INTERVAL_SEC = 0.005

_WGC_TLS = threading.local()
_WIN_API_LOCK = threading.Lock()
_WIN_APIS: Optional[Dict[str, object]] = None
_WGC_MTA_COOKIE: Optional[ctypes.c_void_p] = None


class _WGCDeviceError(RuntimeError):
    """内部异常：标识缓存的 D3D11/WGC 设备可能失效（如 GPU 重置），允许重建设备后重试一次。"""


def _hr_hex(hr: int) -> str:
    return f"0x{int(hr) & 0xFFFFFFFF:08X}"


def _get_win_apis() -> Dict[str, object]:
    """惰性加载并绑定 Windows DLL 原型，避免修改全局 ctypes.windll 及 64 位指针截断。"""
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

        p_void, p_proc, p_guid = ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_PROCESSENTRY32W), ctypes.POINTER(_GUID)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _bind(kernel32, "CreateToolhelp32Snapshot", ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32)
        _bind(kernel32, "Process32FirstW", ctypes.c_int, ctypes.c_void_p, p_proc)
        _bind(kernel32, "Process32NextW", ctypes.c_int, ctypes.c_void_p, p_proc)
        _bind(kernel32, "CloseHandle", ctypes.c_int, ctypes.c_void_p)

        dwmapi = ctypes.WinDLL("dwmapi")
        _bind(dwmapi, "DwmGetWindowAttribute", ctypes.c_long, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32)

        combase = ctypes.WinDLL("combase")
        _bind(combase, "RoInitialize", ctypes.c_long, ctypes.c_int)
        _bind(combase, "CoIncrementMTAUsage", ctypes.c_long, p_void)
        _bind(combase, "WindowsCreateString", ctypes.c_long, ctypes.c_wchar_p, ctypes.c_uint32, p_void)
        _bind(combase, "WindowsDeleteString", ctypes.c_long, ctypes.c_void_p)
        _bind(combase, "RoGetActivationFactory", ctypes.c_long, ctypes.c_void_p, p_guid, p_void)

        d3d11 = ctypes.WinDLL("d3d11")
        _bind(
            d3d11, "D3D11CreateDevice", ctypes.c_long,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, p_void, ctypes.c_void_p, p_void,
        )
        _bind(d3d11, "CreateDirect3D11DeviceFromDXGIDevice", ctypes.c_long, ctypes.c_void_p, p_void)

        _WIN_APIS = {
            "kernel32": kernel32,
            "dwmapi": dwmapi,
            "combase": combase,
            "d3d11": d3d11,
        }
        return _WIN_APIS


def _com_vtable_fn(ptr: ctypes.c_void_p, slot: int, restype, *argtypes):
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[slot])


def _com_release(ptr: Optional[ctypes.c_void_p]) -> None:
    if ptr is not None and ptr.value:
        try:
            _com_vtable_fn(ptr, 2, ctypes.c_ulong)(ptr)
        except Exception:
            pass
        ptr.value = None


def _com_query_interface(ptr: ctypes.c_void_p, iid: _GUID) -> Tuple[int, ctypes.c_void_p]:
    out = ctypes.c_void_p()
    fn = _com_vtable_fn(
        ptr, 0, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
    )
    hr = int(fn(ptr, ctypes.byref(iid), ctypes.byref(out)))
    return hr, out


def _com_close_and_release(ptr: Optional[ctypes.c_void_p]) -> None:
    if ptr is None or not ptr.value:
        return
    closable = ctypes.c_void_p()
    try:
        hr, closable = _com_query_interface(ptr, _IID_IClosable)
        if hr >= 0 and closable.value:
            _com_vtable_fn(closable, 6, ctypes.c_long)(closable)
    except Exception:
        pass
    finally:
        _com_release(closable)
        _com_release(ptr)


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


@dataclass
class _WGCThreadDevice:
    """线程内复用的 Direct3D 11 与 WinRT IDirect3DDevice 上下文。"""
    d3d_device: ctypes.c_void_p
    d3d_context: ctypes.c_void_p
    winrt_device: ctypes.c_void_p


def _ensure_winrt_initialized() -> None:
    """
    每线程初始化一次 WinRT (MTA)，兼容调用线程已处于 STA 的场景 (RPC_E_CHANGED_MODE)，
    并通过进程级 CoIncrementMTAUsage 保持 MTA 存活，避免多线程退出时触发 CO_E_SERVER_STOPPING。
    注意：不得在每次捕获后调用 RoUninitialize，避免与 WGC 后台帧投递线程清理竞态导致进程退出异常。
    """
    global _WGC_MTA_COOKIE
    if getattr(_WGC_TLS, "winrt_initialized", False):
        return
    combase = _get_win_apis()["combase"]
    if _WGC_MTA_COOKIE is None and hasattr(combase, "CoIncrementMTAUsage"):
        with _WIN_API_LOCK:
            if _WGC_MTA_COOKIE is None:
                cookie = ctypes.c_void_p()
                try:
                    if int(combase.CoIncrementMTAUsage(ctypes.byref(cookie))) >= 0 and cookie.value:
                        _WGC_MTA_COOKIE = cookie
                except Exception:
                    pass
    hr = int(combase.RoInitialize(_RO_INIT_MULTITHREADED))
    if hr < 0 and hr != _RPC_E_CHANGED_MODE:
        raise RuntimeError(f"初始化 Windows Runtime (WinRT) 失败 (HRESULT={_hr_hex(hr)})。")
    _WGC_TLS.winrt_initialized = True


def _get_winrt_activation_factory(class_name: str, iid: _GUID) -> ctypes.c_void_p:
    _ensure_winrt_initialized()
    combase = _get_win_apis()["combase"]
    hstr = ctypes.c_void_p()
    hr = int(combase.WindowsCreateString(class_name, len(class_name), ctypes.byref(hstr)))
    if hr < 0 or not hstr.value:
        raise RuntimeError(f"创建 WinRT 类名 HSTRING 失败: {class_name} (HRESULT={_hr_hex(hr)})")
    factory = ctypes.c_void_p()
    try:
        hr = int(combase.RoGetActivationFactory(hstr, ctypes.byref(iid), ctypes.byref(factory)))
    finally:
        combase.WindowsDeleteString(hstr)
    if hr < 0 or not factory.value:
        raise RuntimeError(
            f"获取 WinRT 激活工厂失败: {class_name} (HRESULT={_hr_hex(hr)})，"
            "请确认当前系统为 Windows 10 1903 及以上版本。"
        )
    return factory


def is_wgc_supported() -> bool:
    """检查当前 Windows 系统环境是否支持 Windows Graphics Capture (WGC)。"""
    if sys.platform != "win32":
        return False
    factory = ctypes.c_void_p()
    try:
        factory = _get_winrt_activation_factory(
            "Windows.Graphics.Capture.GraphicsCaptureSession",
            _IID_IGraphicsCaptureSessionStatics,
        )
        supported = ctypes.c_ubyte(0)
        hr = int(
            _com_vtable_fn(factory, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_ubyte))(
                factory, ctypes.byref(supported)
            )
        )
        return hr >= 0 and bool(supported.value)
    except Exception:
        return False
    finally:
        _com_release(factory)


def _reset_wgc_thread_device() -> None:
    """释放当前线程缓存的 Direct3D 11 / WinRT 设备上下文。"""
    dev: Optional[_WGCThreadDevice] = getattr(_WGC_TLS, "device", None)
    _WGC_TLS.device = None
    if dev is None:
        return
    _com_close_and_release(dev.winrt_device)
    _com_release(dev.d3d_context)
    _com_release(dev.d3d_device)


def _get_or_create_wgc_device() -> Tuple[_WGCThreadDevice, bool]:
    """
    获取当前线程缓存的 Direct3D 11 + WinRT 设备上下文，返回 (device, was_cached)。
    优先创建硬件加速 D3D11 设备，不可用时自动回退至 WARP 软件光栅器。
    """
    cached: Optional[_WGCThreadDevice] = getattr(_WGC_TLS, "device", None)
    if (
        cached is not None
        and cached.d3d_device.value
        and cached.d3d_context.value
        and cached.winrt_device.value
    ):
        return cached, True

    _ensure_winrt_initialized()
    d3d11 = _get_win_apis()["d3d11"]

    d3d_device = ctypes.c_void_p()
    d3d_context = ctypes.c_void_p()
    dxgi_device = ctypes.c_void_p()
    inspectable = ctypes.c_void_p()
    winrt_device = ctypes.c_void_p()
    success = False
    try:
        last_hr = -1
        for driver_type in (_D3D_DRIVER_TYPE_HARDWARE, _D3D_DRIVER_TYPE_WARP):
            d3d_device = ctypes.c_void_p()
            d3d_context = ctypes.c_void_p()
            last_hr = int(
                d3d11.D3D11CreateDevice(
                    None,
                    driver_type,
                    None,
                    _D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None,
                    0,
                    _D3D11_SDK_VERSION,
                    ctypes.byref(d3d_device),
                    None,
                    ctypes.byref(d3d_context),
                )
            )
            if last_hr >= 0 and d3d_device.value and d3d_context.value:
                break
            _com_release(d3d_context)
            _com_release(d3d_device)
        if last_hr < 0 or not d3d_device.value or not d3d_context.value:
            raise RuntimeError(
                f"无法初始化 Direct3D 11 设备用于 Windows Graphics Capture (HRESULT={_hr_hex(last_hr)})。"
            )

        hr, dxgi_device = _com_query_interface(d3d_device, _IID_IDXGIDevice)
        if hr < 0 or not dxgi_device.value:
            raise RuntimeError(f"查询 IDXGIDevice 接口失败 (HRESULT={_hr_hex(hr)})。")

        hr = int(d3d11.CreateDirect3D11DeviceFromDXGIDevice(dxgi_device, ctypes.byref(inspectable)))
        if hr < 0 or not inspectable.value:
            raise RuntimeError(f"创建 WinRT Direct3D11Device 失败 (HRESULT={_hr_hex(hr)})。")

        hr, winrt_device = _com_query_interface(inspectable, _IID_IDirect3DDevice)
        if hr < 0 or not winrt_device.value:
            raise RuntimeError(f"查询 WinRT IDirect3DDevice 接口失败 (HRESULT={_hr_hex(hr)})。")

        dev = _WGCThreadDevice(
            d3d_device=d3d_device,
            d3d_context=d3d_context,
            winrt_device=winrt_device,
        )
        _WGC_TLS.device = dev
        success = True
        return dev, False
    finally:
        _com_release(inspectable)
        _com_release(dxgi_device)
        if not success:
            _com_close_and_release(winrt_device)
            _com_release(d3d_context)
            _com_release(d3d_device)


def _wgc_capture_item_frame_bgr(
    item_ptr: ctypes.c_void_p,
    device: _WGCThreadDevice,
    timeout_sec: float = _WGC_DEFAULT_TIMEOUT_SEC,
) -> np.ndarray:
    """
    通过已创建的 IGraphicsCaptureItem 抓取单帧并拷贝至 CPU 内存，返回连续 OpenCV BGR 数组。
    所有 COM/WinRT/D3D11 临时资源均在 finally 中按逆序严格 Close 与 Release，避免 --watch 泄漏。
    """
    item_size = _SizeInt32()
    hr = int(
        _com_vtable_fn(item_ptr, 7, ctypes.c_long, ctypes.POINTER(_SizeInt32))(
            item_ptr, ctypes.byref(item_size)
        )
    )
    if hr < 0 or item_size.Width <= 0 or item_size.Height <= 0:
        raise RuntimeError(
            f"WGC 捕获目标尺寸无效: size=({item_size.Width}x{item_size.Height}, HRESULT={_hr_hex(hr)})。"
        )

    pool_statics = ctypes.c_void_p()
    pool_ptr = ctypes.c_void_p()
    session_ptr = ctypes.c_void_p()
    frame_ptr = ctypes.c_void_p()
    surface_ptr = ctypes.c_void_p()
    dxgi_access_ptr = ctypes.c_void_p()
    src_tex_ptr = ctypes.c_void_p()
    staging_tex_ptr = ctypes.c_void_p()
    mapped_staging = False

    try:
        pool_statics = _get_winrt_activation_factory(
            "Windows.Graphics.Capture.Direct3D11CaptureFramePool",
            _IID_IDirect3D11CaptureFramePoolStatics2,
        )
        create_pool_fn = _com_vtable_fn(
            pool_statics,
            6,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            _SizeInt32,
            ctypes.POINTER(ctypes.c_void_p),
        )
        hr = int(
            create_pool_fn(
                pool_statics,
                device.winrt_device,
                _DXGI_FORMAT_B8G8R8A8_UNORM,
                1,
                item_size,
                ctypes.byref(pool_ptr),
            )
        )
        if hr < 0 or not pool_ptr.value:
            raise _WGCDeviceError(f"创建 WGC Direct3D11CaptureFramePool 失败 (HRESULT={_hr_hex(hr)})。")

        create_session_fn = _com_vtable_fn(
            pool_ptr, 10, ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
        )
        hr = int(create_session_fn(pool_ptr, item_ptr, ctypes.byref(session_ptr)))
        if hr < 0 or not session_ptr.value:
            raise _WGCDeviceError(f"创建 WGC GraphicsCaptureSession 失败 (HRESULT={_hr_hex(hr)})。")

        # 关闭鼠标指针捕获 (Win10 2004+) 与黄色边框 (Win11 22000+)，旧系统静默忽略
        for opt_iid in (_IID_IGraphicsCaptureSession2, _IID_IGraphicsCaptureSession3):
            opt_ptr = ctypes.c_void_p()
            try:
                hr_opt, opt_ptr = _com_query_interface(session_ptr, opt_iid)
                if hr_opt >= 0 and opt_ptr.value:
                    _com_vtable_fn(opt_ptr, 7, ctypes.c_long, ctypes.c_ubyte)(opt_ptr, 0)
            except Exception:
                pass
            finally:
                _com_release(opt_ptr)

        hr = int(_com_vtable_fn(session_ptr, 6, ctypes.c_long)(session_ptr))
        if hr < 0:
            raise _WGCDeviceError(f"启动 WGC StartCapture 失败 (HRESULT={_hr_hex(hr)})。")

        try_get_next_frame = _com_vtable_fn(
            pool_ptr, 7, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p)
        )
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        content_size = _SizeInt32()

        while True:
            cand_frame = ctypes.c_void_p()
            hr = int(try_get_next_frame(pool_ptr, ctypes.byref(cand_frame)))
            if hr < 0:
                _com_close_and_release(cand_frame)
                raise _WGCDeviceError(f"WGC TryGetNextFrame 调用失败 (HRESULT={_hr_hex(hr)})。")
            if cand_frame.value:
                cs = _SizeInt32()
                hr_cs = int(
                    _com_vtable_fn(cand_frame, 8, ctypes.c_long, ctypes.POINTER(_SizeInt32))(
                        cand_frame, ctypes.byref(cs)
                    )
                )
                if hr_cs >= 0 and cs.Width > 0 and cs.Height > 0:
                    frame_ptr = cand_frame
                    content_size = cs
                    break
                _com_close_and_release(cand_frame)

            if time.monotonic() >= deadline:
                raise TimeoutError("WGC 等待窗口画面帧超时。")
            time.sleep(_WGC_POLL_INTERVAL_SEC)

        hr = int(
            _com_vtable_fn(frame_ptr, 6, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                frame_ptr, ctypes.byref(surface_ptr)
            )
        )
        if hr < 0 or not surface_ptr.value:
            raise _WGCDeviceError(f"获取 WGC 帧表面 IDirect3DSurface 失败 (HRESULT={_hr_hex(hr)})。")

        hr, dxgi_access_ptr = _com_query_interface(surface_ptr, _IID_IDirect3DDxgiInterfaceAccess)
        if hr < 0 or not dxgi_access_ptr.value:
            raise _WGCDeviceError(f"查询 IDirect3DDxgiInterfaceAccess 失败 (HRESULT={_hr_hex(hr)})。")

        hr = int(
            _com_vtable_fn(
                dxgi_access_ptr,
                3,
                ctypes.c_long,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_void_p),
            )(dxgi_access_ptr, ctypes.byref(_IID_ID3D11Texture2D), ctypes.byref(src_tex_ptr))
        )
        if hr < 0 or not src_tex_ptr.value:
            raise _WGCDeviceError(f"提取 WGC ID3D11Texture2D 纹理失败 (HRESULT={_hr_hex(hr)})。")

        src_desc = _D3D11_TEXTURE2D_DESC()
        _com_vtable_fn(src_tex_ptr, 10, None, ctypes.POINTER(_D3D11_TEXTURE2D_DESC))(
            src_tex_ptr, ctypes.byref(src_desc)
        )
        if src_desc.Width <= 0 or src_desc.Height <= 0:
            raise RuntimeError(f"WGC 纹理尺寸异常: ({src_desc.Width}x{src_desc.Height})")

        staging_desc = _D3D11_TEXTURE2D_DESC()
        staging_desc.Width = src_desc.Width
        staging_desc.Height = src_desc.Height
        staging_desc.MipLevels = 1
        staging_desc.ArraySize = 1
        staging_desc.Format = src_desc.Format
        staging_desc.SampleDesc.Count = 1
        staging_desc.SampleDesc.Quality = 0
        staging_desc.Usage = _D3D11_USAGE_STAGING
        staging_desc.BindFlags = 0
        staging_desc.CPUAccessFlags = _D3D11_CPU_ACCESS_READ
        staging_desc.MiscFlags = 0

        hr = int(
            _com_vtable_fn(
                device.d3d_device,
                5,
                ctypes.c_long,
                ctypes.POINTER(_D3D11_TEXTURE2D_DESC),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(device.d3d_device, ctypes.byref(staging_desc), None, ctypes.byref(staging_tex_ptr))
        )
        if hr < 0 or not staging_tex_ptr.value:
            raise _WGCDeviceError(f"创建 D3D11 Staging 纹理失败 (HRESULT={_hr_hex(hr)})。")

        _com_vtable_fn(
            device.d3d_context, 47, None, ctypes.c_void_p, ctypes.c_void_p
        )(device.d3d_context, staging_tex_ptr, src_tex_ptr)

        mapped = _D3D11_MAPPED_SUBRESOURCE()
        hr = int(
            _com_vtable_fn(
                device.d3d_context,
                14,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(_D3D11_MAPPED_SUBRESOURCE),
            )(device.d3d_context, staging_tex_ptr, 0, _D3D11_MAP_READ, 0, ctypes.byref(mapped))
        )
        if hr < 0 or not mapped.pData:
            raise _WGCDeviceError(f"映射 D3D11 Staging 纹理内存失败 (HRESULT={_hr_hex(hr)})。")
        mapped_staging = True

        valid_w = min(int(src_desc.Width), int(content_size.Width))
        valid_h = min(int(src_desc.Height), int(content_size.Height))
        row_pitch = int(mapped.RowPitch)
        if valid_w <= 0 or valid_h <= 0 or row_pitch < valid_w * 4:
            raise RuntimeError(
                f"WGC 纹理映射布局异常: size=({valid_w}x{valid_h}), row_pitch={row_pitch}"
            )

        total_bytes = row_pitch * valid_h
        raw_buf = (ctypes.c_ubyte * total_bytes).from_address(mapped.pData)
        rows = np.frombuffer(raw_buf, dtype=np.uint8).reshape((valid_h, row_pitch))
        bgra = rows[:, : valid_w * 4].reshape((valid_h, valid_w, 4))
        if int(src_desc.Format) == _DXGI_FORMAT_R8G8B8A8_UNORM:
            frame_bgr = np.ascontiguousarray(bgra[:, :, [2, 1, 0]])
        else:
            frame_bgr = np.ascontiguousarray(bgra[:, :, :3])
        return frame_bgr
    finally:
        if mapped_staging and staging_tex_ptr.value:
            try:
                _com_vtable_fn(
                    device.d3d_context, 15, None, ctypes.c_void_p, ctypes.c_uint32
                )(device.d3d_context, staging_tex_ptr, 0)
            except Exception:
                pass
        _com_release(staging_tex_ptr)
        _com_release(src_tex_ptr)
        _com_release(dxgi_access_ptr)
        _com_release(surface_ptr)
        _com_close_and_release(frame_ptr)
        _com_close_and_release(session_ptr)
        _com_close_and_release(pool_ptr)
        _com_release(pool_statics)


def _capture_window_frame_wgc(
    hwnd: int,
    timeout_sec: float = _WGC_DEFAULT_TIMEOUT_SEC,
) -> np.ndarray:
    """通过 Windows Graphics Capture (WGC) 捕获指定 HWND 的完整 DWM 窗口帧（BGR）。"""
    if not is_wgc_supported():
        raise RuntimeError(
            "当前系统环境不支持 Windows Graphics Capture (WGC)，"
            "请确认系统为 Windows 10 1903 及以上版本且已启用桌面窗口管理器 (DWM)。"
        )

    interop_ptr = ctypes.c_void_p()
    item_ptr = ctypes.c_void_p()
    try:
        interop_ptr = _get_winrt_activation_factory(
            "Windows.Graphics.Capture.GraphicsCaptureItem",
            _IID_IGraphicsCaptureItemInterop,
        )
        create_for_window = _com_vtable_fn(
            interop_ptr,
            3,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(ctypes.c_void_p),
        )
        hr = int(
            create_for_window(
                interop_ptr,
                ctypes.c_void_p(int(hwnd)),
                ctypes.byref(_IID_IGraphicsCaptureItem),
                ctypes.byref(item_ptr),
            )
        )
        if hr < 0 or not item_ptr.value:
            iso_msg = _isolated_desktop_error_message(
                f"Windows Graphics Capture (WGC) 无法跨沙箱捕获用户主桌面 (Default) 上的窗口 (HWND={hwnd}, HRESULT={_hr_hex(hr)})"
            )
            if iso_msg is not None:
                raise RuntimeError(iso_msg)
            raise RuntimeError(
                f"Windows Graphics Capture (WGC) 无法绑定目标窗口 (HWND={hwnd}, HRESULT={_hr_hex(hr)})，"
                "请确认窗口未最小化、未隐藏且处于正常显示状态。"
            )

        for attempt in range(2):
            device, was_cached = _get_or_create_wgc_device()
            try:
                return _wgc_capture_item_frame_bgr(item_ptr, device, timeout_sec=timeout_sec)
            except _WGCDeviceError as exc:
                _reset_wgc_thread_device()
                if attempt == 0 and was_cached:
                    continue
                raise RuntimeError(str(exc)) from exc
            except TimeoutError as exc:
                iso_msg = _isolated_desktop_error_message(
                    f"Windows Graphics Capture (WGC) 等待窗口画面帧超时 (HWND={hwnd})"
                )
                if iso_msg is not None:
                    raise RuntimeError(iso_msg) from exc
                try:
                    is_win = bool(win32gui.IsWindow(hwnd))
                    is_min = bool(win32gui.IsIconic(hwnd)) if is_win else False
                except win32gui.error:
                    is_win = False
                    is_min = False
                if not is_win:
                    raise RuntimeError(f"捕获过程中目标窗口已关闭 (HWND={hwnd})。") from exc
                if is_min:
                    raise RuntimeError(
                        f"捕获过程中目标窗口被最小化 (HWND={hwnd})，请手动还原窗口后重试。"
                    ) from exc
                raise RuntimeError(
                    f"Windows Graphics Capture (WGC) 等待窗口画面帧超时 (HWND={hwnd})，"
                    "请确认目标窗口未最小化且正常渲染。"
                ) from exc
        raise RuntimeError(f"Windows Graphics Capture (WGC) 捕获窗口失败 (HWND={hwnd})。")
    finally:
        _com_release(item_ptr)
        _com_release(interop_ptr)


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


def _locate_stage_for_glare_check(
    client_bgr: np.ndarray,
    from_screen: bool,
    stage_rect_hint: Optional[Tuple[int, int, int, int]] = None,
    compass_quad_hint: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]], Optional[np.ndarray], bool]:
    """
    为高光预检定位雀魂游戏舞台，返回 (stage_bgr, stage_rect, compass_quad, compass_checked)：
    - 窗口捕获模式 (from_screen=False)：画面本身已是游戏窗口，仅快速裁黑边 (<0.2ms)，不执行记分盘检测。
    - 直接读屏模式 (from_screen=True)：不假设窗口全屏/最大化，通过桌央记分盘自动查找并裁出桌面中任意位置/大小的雀魂窗口；
      重截期间优先复用首帧定位到的 stage_rect_hint 与 compass_quad_hint，并透传给后续 analyze_mahjong_image 避免重复定位。
    """
    h, w = client_bgr.shape[:2]
    if not from_screen:
        stage, rect = _fast_strip_black_borders_with_rect(client_bgr)
        return stage, rect, None, False

    if stage_rect_hint is not None:
        hx1, hy1, hx2, hy2 = stage_rect_hint
        if 0 <= hx1 < hx2 <= w and 0 <= hy1 < hy2 <= h and (hx2 - hx1) >= 240 and (hy2 - hy1) >= 180:
            return client_bgr[hy1:hy2, hx1:hx2], stage_rect_hint, compass_quad_hint, (compass_quad_hint is not None)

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
            prelocated_out.stage_rect = chk.stage_rect
            prelocated_out.compass_quad = chk.compass_quad
            prelocated_out.compass_checked = chk.compass_checked

    for attempt in range(attempts):
        frame = capture_fn()
        check = detect_tile_face_glare(
            frame,
            from_screen=from_screen,
            stage_rect_hint=cached_stage_rect,
            compass_quad_hint=cached_compass_quad,
        )
        if check.stage_rect is not None:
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
    )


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
    *,
    avoid_glare: bool = True,
    glare_max_retries: int = DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES,
    glare_retry_delay: float = DEFAULT_GLARE_DEBOUNCE_DELAY_SEC,
    _prelocated_out: Optional[_PrelocatedStage] = None,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    直接从系统屏幕显示缓冲区 (GDI GetDC(0) + BitBlt CAPTUREBLT，异常或黑屏时回退 ImageGrab)
    抓取屏幕图像，返回 (screen_bgr, (left, top, right, bottom))。
    默认开启牌面高光防抖：若截图中检测到牌面高光遮挡，将自动短暂停顿并重截，直至无遮挡或达到重试上限。

    参数:
        monitor_index: None 表示主显示器；0 表示跨所有显示器的完整虚拟桌面；
                       >= 1 表示第 N 块显示器（1-based，按 list_display_monitors() 顺序）。
        bbox: 可选的显式截取区域 (left, top, right, bottom)，优先级高于 monitor_index。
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

    if sys.platform != "win32":
        def _grab_non_win_once() -> np.ndarray:
            pil_img = ImageGrab.grab(bbox=bbox)
            rgb = np.array(pil_img)
            if rgb.size == 0:
                raise RuntimeError("无法从屏幕缓冲区获取有效画面（截取结果为空）。")
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if avoid_glare and glare_max_retries > 0:
            bgr = _capture_with_glare_debounce(
                _grab_non_win_once,
                from_screen=True,
                max_retries=glare_max_retries,
                retry_delay_sec=glare_retry_delay,
                prelocated_out=_prelocated_out,
            )
        else:
            bgr = _grab_non_win_once()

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

    def _grab_win_once() -> np.ndarray:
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
            for cleanup in (
                (lambda: win32gui.DeleteObject(bmp.GetHandle())) if bmp is not None else None,
                mem_dc.DeleteDC if mem_dc is not None else None,
                mfc_dc.DeleteDC if mfc_dc is not None else None,
                (lambda: win32gui.ReleaseDC(0, src_dc)) if src_dc else None,
            ):
                if cleanup is not None:
                    try:
                        cleanup()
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
            iso_msg = _isolated_desktop_error_message("无法跨沙箱读取用户主桌面 (Default) 的屏幕缓冲区")
            if iso_msg is not None:
                raise RuntimeError(iso_msg)
            raise RuntimeError("无法从屏幕缓冲区获取有效画面（截取结果为空或全黑）。")

        return screen_bgr

    if avoid_glare and glare_max_retries > 0:
        final_bgr = _capture_with_glare_debounce(
            _grab_win_once,
            from_screen=True,
            max_retries=glare_max_retries,
            retry_delay_sec=glare_retry_delay,
            prelocated_out=_prelocated_out,
        )
    else:
        final_bgr = _grab_win_once()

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
    crop_compass = detect_table_compass(crop)
    if crop_compass is None:
        return None
    return (wx1, wy1, wx2, wy2), crop, crop_compass


def _extract_active_stage_with_compass(
    client_bgr: np.ndarray,
) -> Tuple[np.ndarray, Tuple[int, int, int, int], Optional[np.ndarray]]:
    """
    去除窗口黑边并定位雀魂画布，同时返回已检测到的桌央记分盘四角坐标以避免重复检测。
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


def _compute_vertical_seam_signal(
    gray_band: np.ndarray, col_top: np.ndarray, col_bot: np.ndarray, min_col_h: float,
    margin_end_frac: float = 0.13, default_margin: float = 235.0,
    col_valid: Optional[np.ndarray] = None, grad_x: Optional[np.ndarray] = None,
    step_weight: float = 0.0, clamp_nonneg: bool = False,
) -> np.ndarray:
    """计算相邻麻将牌垂直拼缝响应信号（复用手牌、牌河与副露三处共用的上下留白暗度 + 可选梯度/高度阶跃逻辑）。"""
    h, w = gray_band.shape[:2]
    seam_sig = np.zeros(w, dtype=np.float32)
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
            (float(m_top.mean()) if m_top.size else default_margin) +
            (float(m_bot.mean()) if m_bot.size else default_margin)
        )
        val = margin_dark * 1.4
        if grad_x is not None:
            val += float(grad_x[yt + int(0.05 * ch):yb - int(0.05 * ch), rx].mean()) * 0.5
        if step_weight > 0.0:
            val += abs(float(col_top[min(w - 1, rx + 2)]) - float(col_top[max(0, rx - 2)])) * step_weight
        seam_sig[rx] = max(0.0, val) if clamp_nonneg else val
    return seam_sig


def _fill_interior_holes(mask_u8: np.ndarray, max_hole_area: Optional[int] = None) -> np.ndarray:
    """填充二值掩码内部封闭孔洞（使麻将牌白底内部的彩色图案变成实心白色矩形）；可选限制最大孔洞面积以防误填大块背景"""
    h, w = mask_u8.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask_u8
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    if max_hole_area is not None:
        n_hl, lbl_hl, st_hl, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
        if n_hl > 1:
            keep_lut = np.zeros(n_hl, dtype=np.uint8)
            keep_lut[1:] = (st_hl[1:, cv2.CC_STAT_AREA] <= max_hole_area).astype(np.uint8) * 255
            holes = keep_lut[lbl_hl]
        else:
            holes = np.zeros_like(holes)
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
    b = stage_bgr[:, :, 0].astype(np.int16)
    g = stage_bgr[:, :, 1].astype(np.int16)
    r = stage_bgr[:, :, 2].astype(np.int16)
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
        interp = cv2.INTER_AREA if orig_h > H_WORK else cv2.INTER_CUBIC
        work_bgr = cv2.resize(stage_bgr, (work_w, work_h), interpolation=interp)
    else:
        work_w, work_h = orig_w, orig_h
        work_bgr = stage_bgr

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

    # 将桌央白底掩码中的狭长立直棒（宽/高<=16px、长宽比>=2.0）与四角小字标从河牌隔离带中剔除，
    # 避免立直棒在记分盘边框内挖出凹槽导致单应性矩阵畸变；仅计算中心 ROI 的牌面掩码避免整帧开销
    if tile_bg_mask is not None and is_work_native:
        raw_tm = tile_bg_mask[ry1:ry2, rx1:rx2]
    else:
        raw_tm = _build_river_tile_face_mask(roi_bgr, hsv=roi_hsv)
    n_tm, lbl_tm, st_tm, _ = cv2.connectedComponentsWithStats(raw_tm, connectivity=8)
    clean_tm = np.zeros_like(raw_tm)
    stick_mask = np.zeros_like(raw_tm)
    for t_lbl in range(1, n_tm):
        tx, ty, tw, th, t_area = st_tm[t_lbl]
        touches_border = (tx <= 1 or ty <= 1 or (tx + tw) >= (roi_w - 1) or (ty + th) >= (roi_h - 1))
        short_side = min(tw, th)
        long_side = max(tw, th)
        if (not touches_border) and short_side <= 15 and long_side >= 20 and (float(long_side) / float(max(short_side, 1)) >= 2.1) and t_area <= 550:
            stick_mask[lbl_tm == t_lbl] = 255
            continue
        if (not touches_border) and t_area < 250 and short_side <= 16 and long_side <= 22:
            continue
        clean_tm[lbl_tm == t_lbl] = 255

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
    comp = (labels == best_lbl)

    ys_list: List[float] = []
    ls_list: List[float] = []
    rs_list: List[float] = []
    for yr in range(int(bh * 0.12), int(bh * 0.88)):
        xs = np.where(comp[by + yr, bx:bx + bw])[0]
        if len(xs) > bw * 0.55:
            ys_list.append(float(ry1 + by + yr))
            ls_list.append(float(rx1 + bx + xs[0]))
            rs_list.append(float(rx1 + bx + xs[-1]))

    tops: List[float] = []
    bots: List[float] = []
    for xr in range(int(bw * 0.18), int(bw * 0.82)):
        ys = np.where(comp[by:by + bh, bx + xr])[0]
        if len(ys) > bh * 0.55:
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

    def _fit_outer_side(ys: List[float], xs: List[float], side: str) -> Optional[Tuple[float, float]]:
        """拟合外包络直线，免疫彩色/异形立直棒或回合发光条在边中段造成的内凹缺口"""
        y_arr = np.array(ys, dtype=np.float32)
        x_arr = np.array(xs, dtype=np.float32)
        n = len(y_arr)
        span_y = float(y_arr[-1] - y_arr[0])
        if n < 8 or span_y < 15.0:
            return _fit_x_of_y(ys, xs)
        idx_top = np.where(y_arr <= y_arr[0] + 0.40 * span_y)[0]
        idx_bot = np.where(y_arr >= y_arr[0] + 0.60 * span_y)[0]
        best: Optional[Tuple[float, float, float]] = None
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
        if best is None:
            return _fit_x_of_y(ys, xs)
        _, m, b = best
        inliers = np.abs(x_arr - (m * y_arr + b)) <= 2.5
        if int(inliers.sum()) >= 6:
            refit = _fit_x_of_y(y_arr[inliers].tolist(), x_arr[inliers].tolist())
            if refit is not None:
                return refit
        return m, b

    def _outer_plateau(vals: List[float], want_min: bool) -> float:
        """取最外侧平台中位数，同时忽略极端角落风牌凸起与中段立直棒凹槽"""
        arr = np.sort(np.array(vals, dtype=np.float32))
        if not want_min:
            arr = arr[::-1]
        min_cnt = max(4, int(round(0.12 * len(arr))))
        for v in arr:
            inliers = arr[np.abs(arr - v) <= 2.0]
            if len(inliers) >= min_cnt:
                return float(np.median(inliers))
        return float(np.median(arr))

    fit_l = _fit_outer_side(ys_list, ls_list, side="left")
    fit_r = _fit_outer_side(ys_list, rs_list, side="right")
    if fit_l is None or fit_r is None:
        return None

    ml, bl = fit_l
    mr, br = fit_r
    y_top = _outer_plateau(tops, want_min=True)
    y_bot = _outer_plateau(bots, want_min=False)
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

    # 排除宝牌流光/镜面高光像素 (V>=246) 对基准象牙白亮度的拉偏，防止 3D 侧壁剥离误吞正常牌面
    non_glare_vals = white_vals[white_vals < 246]
    ref_white_vals = non_glare_vals if non_glare_vals.size >= max(8, int(white_vals.size * 0.25)) else white_vals
    face_v = float(np.percentile(ref_white_vals, 85))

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

    b_msk = sub_msk & (v_r >= float(np.percentile(neutral_v, 85)) * 0.85)
    b_has, rh_sub = b_msk.any(axis=0), b_msk.shape[0]
    b_top = np.where(b_has, np.argmax(b_msk, axis=0), rh_sub).astype(np.float32)
    b_bot = np.where(b_has, rh_sub - np.argmax(b_msk[::-1, :], axis=0), 0).astype(np.float32)
    b_h = np.maximum(0.0, b_bot - b_top)
    b_valid = b_h > (th_nom * 0.30)
    if int(b_valid.sum()) < int(tw_nom * 0.8):
        return None

    b_ref_h = float(np.percentile(b_h[b_valid], 80))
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
    """单帧共用的桌央透视校正画布（2400x2400 中央 1800x1800 子区域对应牌河标准画布）"""
    compass_quad: np.ndarray
    H_mat: np.ndarray
    H_inv: np.ndarray
    warped_bgr: np.ndarray
    warped_face: np.ndarray
    canvas_size: int = 2400
    square_size: float = 360.0
    center: float = 1200.0


def _build_table_warp_context(
    stage_bgr: np.ndarray,
    compass_quad: np.ndarray,
    tile_face_mask: Optional[np.ndarray] = None,
    canvas_size: int = 2400,
) -> Optional[_TableWarpContext]:
    """构建牌河与副露共用的单应性透视画布与白底掩码"""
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

    face_mask = tile_face_mask if tile_face_mask is not None else _build_river_tile_face_mask(stage_bgr)
    warped_bgr = cv2.warpPerspective(stage_bgr, H_mat, (canvas_size, canvas_size), flags=cv2.INTER_CUBIC)
    warped_face = cv2.warpPerspective(face_mask, H_mat, (canvas_size, canvas_size), flags=cv2.INTER_NEAREST)
    return _TableWarpContext(
        compass_quad=compass_quad,
        H_mat=H_mat,
        H_inv=H_inv,
        warped_bgr=warped_bgr,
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
    warped = warp_ctx.warped_bgr[pad:pad + CANVAS, pad:pad + CANVAS] if pad > 0 else warp_ctx.warped_bgr
    w_tile = warp_ctx.warped_face[pad:pad + CANVAS, pad:pad + CANVAS] if pad > 0 else warp_ctx.warped_face
    w_solid = cv2.morphologyEx(w_tile, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    # 限制最大填洞面积 (~2.5 张牌)，防止桌面闭合反光线围成的整块桌布背景被误填成虚假第 3 排牌河
    w_solid = _fill_interior_holes(w_solid, max_hole_area=int(round(0.12 * S * S)))
    w_solid = cv2.morphologyEx(w_solid, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))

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
    y_roi2 = CANVAS

    for seat, rot_code, south_edge, tw_ratio in seat_configs:
        w_msk = w_solid if rot_code is None else cv2.rotate(w_solid, rot_code)
        w_raw_t = w_tile if rot_code is None else cv2.rotate(w_tile, rot_code)

        # 定位第 0 排起始 y（先判空，无河牌的座位直接跳过，避免无意义的 BGR ROI 旋转与灰度转换）
        slot0_row_occ = (w_msk[y_scan_a:y_scan_b, slot0_a:slot0_b] > 0).mean(axis=1)
        hit_y = np.where(slot0_row_occ >= 0.30)[0]
        if len(hit_y) == 0:
            continue

        w_img_roi = _slice_rotated_roi(warped, rot_code, y_roi1, y_roi2, x_zone1, x_zone2)
        w_gray_roi = cv2.cvtColor(w_img_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)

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
                sx_a = x_row0_start if x_row0_start is not None else slot0_a
                sx_b = min(CANVAS, sx_a + int(round(0.20 * S)))
                if prev_seam_line is not None:
                    sm_p, y0_p, x0_p = prev_seam_line
                    sx_mid = 0.5 * float(sx_a + sx_b)
                    search_ya = max(ry_cur + int(0.18 * S), int(round(y0_p + sm_p * (sx_mid - x0_p))))
                else:
                    search_ya = max(ry_cur + int(0.18 * S), ry_prev_bot)
                search_yb = min(CANVAS - int(0.20 * S), search_ya + int(0.14 * S))
                if search_yb <= search_ya:
                    break
                occ_next = (w_msk[search_ya:search_yb, sx_a:sx_b] > 0).mean(axis=1)
                hits_next = np.where(occ_next >= 0.30)[0]
                if len(hits_next) == 0:
                    break
                ry_cand = search_ya + int(hits_next[0])
                # 确认左侧第 0 张位置确实存在实体白底牌块（同时校验填洞前原始白底掩码，防止误入桌布/头像/按钮）
                check_h = min(CANVAS, ry_cand + int(round(0.20 * S)))
                if (
                    float((w_msk[ry_cand:check_h, sx_a:sx_b] > 0).mean()) < 0.35
                    or float((w_raw_t[ry_cand:check_h, sx_a:sx_b] > 0).mean()) < 0.25
                ):
                    break
                ry_cur = ry_cand

            # 对家(across)第0排顶边在原画面为南侧(+y)，先剥离顶边露出的3D牌身立面再搜索排间暗缝
            if r_idx == 0 and south_edge == "top":
                fv_ya = min(CANVAS - 2, ry_cur + int(round(0.08 * S)))
                fv_yb = min(CANVAS - 1, ry_cur + int(round(0.18 * S)))
                if fv_yb > fv_ya:
                    fv_top = float(np.percentile(w_gray_roi[fv_ya - y_roi1:fv_yb - y_roi1, slot0_a - x_zone1:slot0_b - x_zone1], 85))
                    top_lim = min(CANVAS - 2, ry_cur + int(round(0.08 * S)))
                    while ry_cur < top_lim and float(np.percentile(w_gray_roi[ry_cur - y_roi1, slot0_a - x_zone1:slot0_b - x_zone1], 85)) < fv_top * 0.90:
                        ry_cur += 1

            # 确定本排底边 ry2：默认约 0.285*S，若下方存在紧邻下一排则在 [0.195*S, 0.285*S] 找水平/微倾暗缝谷底
            ry_max = min(CANVAS, ry_cur + int(round(0.295 * S)))
            seam_ya = ry_cur + int(round(0.21 * S))
            seam_yb = min(ry_max, ry_cur + int(round(0.288 * S)))
            ry2 = ry_max
            cur_seam_line: Optional[Tuple[float, float, float]] = None
            if seam_yb > seam_ya + 4:
                x_check_a = x_row0_start if x_row0_start is not None else slot0_a
                x_check_b = min(CANVAS, x_check_a + int(round(0.95 * S)))
                row_fill_seam = (w_msk[seam_ya:seam_yb, x_check_a:x_check_b] > 0).mean(axis=1)
                min_idx = int(np.argmin(row_fill_seam))
                if float(row_fill_seam[min_idx]) < 0.38:
                    ry2 = seam_ya + min_idx + 1
                else:
                    # 掩码上下排连在一起时，按单牌切片采样暗缝谷底并拟合微倾直线，防止斜视角下左右牌上下互侵
                    seam_g_ya = ry_cur + int(round(0.195 * S))
                    seam_g_yb = min(ry_max, ry_cur + int(round(0.285 * S)))
                    if seam_g_yb > seam_g_ya + 2:
                        row_p85_seam = np.percentile(w_gray_roi[seam_g_ya - y_roi1:seam_g_yb - y_roi1, x_check_a - x_zone1:x_check_b - x_zone1], 85, axis=1)
                        ry2 = seam_g_ya + int(np.argmin(row_p85_seam)) + 1
                        s_pts_x: List[float] = []
                        s_pts_y: List[float] = []
                        for k_sl in range(6):
                            sl_a = int(round(x_check_a + k_sl * tw_nom))
                            sl_b = min(CANVAS, int(round(x_check_a + (k_sl + 1) * tw_nom)))
                            if sl_b - sl_a < 16:
                                break
                            if float((w_msk[seam_g_ya:seam_g_yb, sl_a:sl_b] > 0).mean()) >= 0.50:
                                sl_p85 = np.percentile(w_gray_roi[seam_g_ya - y_roi1:seam_g_yb - y_roi1, sl_a - x_zone1:sl_b - x_zone1], 85, axis=1)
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

            row_msk = w_msk[ry_cur:ry2, x_zone1:x_zone2] > 0
            row_gray = w_gray_roi[ry_cur - y_roi1:ry2 - y_roi1, :]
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

            # 剥离左右两家首/尾牌在原图南侧(+y)突出的 3D 牌身立面，避免整体网格偏移
            w_hsv_row = cv2.cvtColor(w_img_roi[ry_cur - y_roi1:ry2 - y_roi1, :], cv2.COLOR_BGR2HSV)
            v_row = w_hsv_row[:, :, 2]
            s_row = w_hsv_row[:, :, 1]
            if south_edge == "left":
                ref_a = max(0, rel_start + int(round(0.06 * S)))
                ref_b = min(v_row.shape[1], rel_start + int(round(0.16 * S)))
                if ref_b > ref_a:
                    ref_vals = v_row[:, ref_a:ref_b][s_row[:, ref_a:ref_b] < 74]
                    if ref_vals.size >= 12:
                        ng_vals = ref_vals[ref_vals < 246]
                        use_vals = ng_vals if ng_vals.size >= max(8, int(ref_vals.size * 0.25)) else ref_vals
                        fv0 = float(np.percentile(use_vals, 85))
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
                        ng_vals = ref_vals[ref_vals < 246]
                        use_vals = ng_vals if ng_vals.size >= max(8, int(ref_vals.size * 0.25)) else ref_vals
                        fvn = float(np.percentile(use_vals, 85))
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
                w_img_row=w_img_roi[ry_cur - y_roi1:ry2 - y_roi1, :],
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
                    loc_ry1 = max(0, min(ry2 - 14, int(round(y0_p + sm_p * (tx_ctr - x0_p)))))
                loc_ry2 = ry2
                if cur_seam_line is not None:
                    sm_c, y0_c, x0_c = cur_seam_line
                    loc_ry2 = min(CANVAS, max(loc_ry1 + 14, int(round(y0_c + sm_c * (tx_ctr - x0_c)))))

                tw_slice = max(1, tx2 - tx1)
                mc1 = tx1 + int(tw_slice * 0.20)
                mc2 = max(mc1 + 1, tx2 - int(tw_slice * 0.20))
                inner_msk = w_msk[loc_ry1:loc_ry2, mc1:mc2] > 0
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

                raw_crop = w_img_roi[ty1 - y_roi1:ty2 - y_roi1, tx1 - x_zone1:tx2 - x_zone1]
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


def _build_tile_back_mask(stage_bgr: np.ndarray) -> np.ndarray:
    """构建雀魂青绿色牌背二值掩码（用于暗杠两端扣放牌检测），排除蓝色桌布底色"""
    hsv = cv2.cvtColor(stage_bgr, cv2.COLOR_BGR2HSV)
    b = stage_bgr[:, :, 0].astype(np.int16)
    g = stage_bgr[:, :, 1].astype(np.int16)
    r = stage_bgr[:, :, 2].astype(np.int16)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    back = (
        (h_ch >= 52) & (h_ch <= 92)
        & (s_ch >= 24) & (s_ch <= 115)
        & (v_ch >= 95) & (v_ch <= 225)
        & ((g - r) > 6)
        & (g >= (b - 12))
        & ((b - g) <= 15)
    )
    return back.astype(np.uint8) * 255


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

    stage_back_mask = _build_tile_back_mask(stage_bgr)

    # 先擦除下部手牌立牌区域的掩码，避免立牌误渗入自家或上家(left)副露角落
    if hand_bboxes is None:
        hand_bboxes = [bbox for bbox, _ in segment_bottom_hand_tiles(stage_bgr)]
    warped_bgr = warp_ctx.warped_bgr
    warped_face = warp_ctx.warped_face.copy() if hand_bboxes else warp_ctx.warped_face
    for hx1, hy1, hx2, hy2 in hand_bboxes:
        px1 = max(0, int(hx1) - 4)
        py1 = max(0, int(hy1) - 4)
        px2 = min(sw, int(hx2) + 4)
        py2 = min(sh, int(hy2) + 4)
        if px2 > px1 and py2 > py1:
            stage_back_mask[py1:py2, px1:px2] = 0
            box_pts = np.array(
                [[px1, py1], [px2, py1], [px2, py2], [px1, py2]],
                dtype=np.float32,
            ).reshape(1, 4, 2)
            poly_w = cv2.perspectiveTransform(box_pts, H_mat).reshape(4, 2)
            cv2.fillConvexPoly(warped_face, np.round(poly_w).astype(np.int32), 0)

    warped_back = cv2.warpPerspective(stage_back_mask, H_mat, (CANVAS, CANVAS), flags=cv2.INTER_NEAREST)

    seat_cfgs = {
        "self":   {"rot": None,                          "south": "bottom", "y_base": (2.00, 2.48), "y_kakan": 1.78, "x_anchor": (1.90, 2.38), "x_min": 0.25, "tw_up": 0.194 * S, "tw_side": 0.264 * S},
        "right":  {"rot": cv2.ROTATE_90_CLOCKWISE,       "south": "left",   "y_base": (1.90, 2.35), "y_kakan": 1.68, "x_anchor": (1.76, 2.12), "x_min": 0.10, "tw_up": 0.180 * S, "tw_side": 0.236 * S},
        "across": {"rot": cv2.ROTATE_180,                "south": "top",    "y_base": (1.68, 2.12), "y_kakan": 1.48, "x_anchor": (1.76, 2.10), "x_min": 0.10, "tw_up": 0.170 * S, "tw_side": 0.232 * S},
        "left":   {"rot": cv2.ROTATE_90_COUNTERCLOCKWISE, "south": "right",  "y_base": (2.10, 2.66), "y_kakan": 1.88, "x_anchor": (1.76, 2.25), "x_min": 0.10, "tw_up": 0.202 * S, "tw_side": 0.265 * S},
    }

    def _project_rect(tx1: int, ty1: int, tx2: int, ty2: int, rot_code: Optional[int]) -> Tuple[Tuple[Tuple[int, int], ...], Tuple[int, int, int, int]]:
        return _project_warped_rect_to_stage(tx1, ty1, tx2, ty2, rot_code, CANVAS, H_inv, sw, sh)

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

        w_face_roi = _slice_rotated_roi(warped_face, rot_code, ya, yb, xa, xb)
        face_roi = cv2.morphologyEx(w_face_roi, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        face_roi = cv2.morphologyEx(face_roi, cv2.MORPH_CLOSE, np.ones((7, 5), dtype=np.uint8))
        face_roi = _fill_interior_holes(face_roi)
        w_back_roi = _slice_rotated_roi(warped_back, rot_code, ya, yb, xa, xb)
        back_raw = cv2.morphologyEx(w_back_roi, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        back_roi = _fill_interior_holes(back_raw)

        # 仅保留真正成块的暗杠牌背（宽度 >= 0.13*S 且位于底座高度，剥离 3D 牌身侧面薄绿边），且要求水平上邻近亮牌面
        back_roi_base = np.zeros_like(back_roi)
        y_base_off_b = max(0, y_base_a)
        b_nc, b_lbls, b_stats, _ = cv2.connectedComponentsWithStats(back_roi[y_base_off_b:, :], connectivity=8)
        min_back_w = max(16, int(round(0.13 * S)))
        min_back_h = max(18, int(round(0.16 * S)))
        has_face_cols = (face_roi > 0).any(axis=0)
        if not has_face_cols.any():
            continue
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
        col_top_raw = np.full(rw_seg, float(comb_roi.shape[0]), dtype=np.float32)
        col_bot_raw = np.zeros(rw_seg, dtype=np.float32)
        col_has = np.zeros(rw_seg, dtype=bool)
        max_v_gap = max(14, int(round(0.05 * S)))
        y_base_off = max(0, y_base_a)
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

        def _medfilt1d(arr: np.ndarray, valid: np.ndarray, k: int = 7) -> np.ndarray:
            out_a = arr.copy()
            half = k // 2
            for ii in range(len(arr)):
                lo = max(0, ii - half)
                hi = min(len(arr), ii + half + 1)
                sub = arr[lo:hi][valid[lo:hi]]
                if sub.size > 0:
                    out_a[ii] = float(np.median(sub))
            return out_a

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

        w_img_roi = _slice_rotated_roi(warped_bgr, rot_code, ya, yb, xa, xb)

        if len(merged_runs) >= 2 and south_edge in ("left", "right"):
            _adjust_meld_run_3d_sidewall(
                merged_runs,
                w_img_roi,
                col_top,
                valid_cols,
                rel_start,
                y_up_top_rel,
                yb - ya,
                min_run,
                S,
            )

        roi_gray = cv2.cvtColor(w_img_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        seg_gray = roi_gray[:, rel_start:rel_end]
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
        x_origin_abs = xa + rel_start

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
                            w_img_roi[my_a - ya:my_b - ya, tx1 + 4 - xa:max(tx1 + 5, tx2 - 4) - xa],
                            cv2.COLOR_BGR2GRAY,
                        )
                        y_mid = my_a + int(np.argmin(np.percentile(col_mid, 85, axis=1))) + 1
                    else:
                        y_mid = mid_nom

                    clean_up, _ = _trim_discard_tile_face(
                        w_img_roi[ty_top_s - ya:y_mid - ya, tx1 - xa:tx2 - xa],
                        south_edge=south_edge,
                    )
                    clean_lo, _ = _trim_discard_tile_face(
                        w_img_roi[y_mid - ya:ty_bot_s - ya, tx1 - xa:tx2 - xa],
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
                            w_img_roi[ty1 - ya:ty2 - ya, tx1 - xa:tx2 - xa],
                            south_edge=south_edge,
                        )
                        kind, tile_info = "upright", _make_meld_tile_info(clean_crop, quad_s, bbox_s)
                else:
                    clean_crop, _ = _trim_discard_tile_face(
                        w_img_roi[ty1 - ya:ty2 - ya, tx1 - xa:tx2 - xa],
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

def analyze_mahjong_image(
    client_bgr: np.ndarray,
    classifier: Optional[RiichiTileClassifier] = None,
    recognize_hand: bool = True,
    recognize_rivers: bool = True,
    recognize_melds: bool = True,
    from_screen: bool = False,
    prelocated_stage_rect: Optional[Tuple[int, int, int, int]] = None,
    prelocated_compass_quad: Optional[np.ndarray] = None,
    prelocated_compass_checked: bool = False,
    compute_advice: bool = True,
) -> HandRecognitionResult:
    """输入窗口或屏幕缓冲区图像 (BGR)，输出下部手牌、四家牌河与四家副露完整识别结果"""
    if classifier is None:
        classifier = RiichiTileClassifier()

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

    has_compass = compass_quad is not None
    compass_quad_stage: Optional[Tuple[Tuple[float, float], ...]] = (
        tuple((float(pt[0]), float(pt[1])) for pt in compass_quad)
        if compass_quad is not None
        else None
    )
    stage_face_mask: Optional[np.ndarray] = (
        _build_river_tile_face_mask(stage_bgr)
        if (has_compass and (recognize_rivers or recognize_melds))
        else None
    )
    table_warp_ctx: Optional[_TableWarpContext] = (
        _build_table_warp_context(
            stage_bgr,
            compass_quad,
            tile_face_mask=stage_face_mask,
            canvas_size=(2400 if recognize_melds else 1800),
        )
        if (compass_quad is not None and (recognize_rivers or recognize_melds))
        else None
    )

    rivers: Dict[str, PlayerRiverResult] = {}
    if recognize_rivers:
        rivers_raw: Dict[str, List[dict]] = {}
        if has_compass:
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

    detected_tiles: List[DetectedTile] = []
    hand_bboxes_all: List[Tuple[int, int, int, int]] = []
    if recognize_hand and (not from_screen or has_compass):
        segmented = segment_bottom_hand_tiles(stage_bgr)
        hand_bboxes_all = [bbox for bbox, _ in segmented]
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

    melds: Dict[str, PlayerMeldsResult] = {}
    if recognize_melds:
        melds_raw = (
            segment_player_melds(
                stage_bgr,
                compass_quad=compass_quad,
                hand_bboxes=(hand_bboxes_all if recognize_hand else None),
                tile_face_mask=stage_face_mask,
                warp_ctx=table_warp_ctx,
            )
            if has_compass
            else {s: [] for s in RIVER_SEAT_ORDER}
        )
        for seat in RIVER_SEAT_ORDER:
            slots = melds_raw.get(seat, [])
            for slot in slots:
                classified_tiles: List[MeldTile] = []
                for t_info in slot["tiles"]:  # type: ignore[attr-defined]
                    if t_info["is_face_down"]:
                        code, conf = "5z", 0.0
                    else:
                        code, conf = classifier.classify_tile(t_info["crop_bgr"], is_low_res=True)
                    classified_tiles.append(
                        MeldTile(
                            code=code,
                            confidence=conf,
                            bbox_stage=t_info["bbox_stage"],
                            quad_stage=t_info["quad_stage"],
                            is_called=bool(t_info["is_called"]),
                            is_kakan_added=bool(t_info["is_kakan_added"]),
                            is_face_down=bool(t_info["is_face_down"]),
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
    if compute_advice and recognize_hand and res.tiles:
        res.discard_advice = compute_discard_advice_from_recognition(res)
    return res


def capture_and_analyze_screen(
    monitor_index: Optional[int] = None,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    classifier: Optional[RiichiTileClassifier] = None,
    recognize_hand: bool = True,
    recognize_rivers: bool = True,
    recognize_melds: bool = True,
    screen_bgr: Optional[np.ndarray] = None,
    avoid_glare: bool = True,
    glare_max_retries: int = DEFAULT_GLARE_DEBOUNCE_MAX_RETRIES,
    glare_retry_delay: float = DEFAULT_GLARE_DEBOUNCE_DELAY_SEC,
    compute_advice: bool = True,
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
        recognize_hand=recognize_hand,
        recognize_rivers=recognize_rivers,
        recognize_melds=recognize_melds,
        from_screen=True,
        prelocated_stage_rect=preloc.stage_rect,
        prelocated_compass_quad=preloc.compass_quad,
        prelocated_compass_checked=preloc.compass_checked,
        compute_advice=compute_advice,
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


def format_recognition_time(elapsed_ms: float) -> str:
    """格式化纯图像识别耗时（毫秒，保留 1 位小数）"""
    return f"{max(0.0, float(elapsed_ms)):.1f} ms"


def format_recognition_report(
    result: HandRecognitionResult,
    source_desc: str,
    show_cn: bool = False,
    show_hand: bool = True,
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

    if show_hand:
        lines.append("--- 手牌识别结果 ---")
        if not result.tiles:
            lines.append("未在画面下部检测到麻将立牌（若仅识别牌河或处于非对局界面可忽略）。")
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

    if show_advice and show_hand and result.discard_advice is not None:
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
    show_hand: bool = True,
    show_advice: bool = True,
    advice_top_k: int = 5,
) -> None:
    """在终端打印标准日麻手牌、牌河与副露识别报告"""
    print(
        format_recognition_report(
            result,
            source_desc,
            show_cn=show_cn,
            show_hand=show_hand,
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
) -> Tuple[np.ndarray, str]:
    """实时捕获屏幕缓冲区或雀魂窗口画面（内置牌面高光防抖重截），返回 (client_bgr, source_desc)。"""
    if from_screen:
        client_bgr, cap_rect = capture_screen_buffer_bgr(
            monitor_index=monitor_index,
            avoid_glare=avoid_glare,
            glare_max_retries=glare_max_retries,
            glare_retry_delay=glare_retry_delay,
            _prelocated_out=_prelocated_out,
        )
        source_desc = (
            f"屏幕缓冲区 (区域={cap_rect[0]},{cap_rect[1]}..{cap_rect[2]},{cap_rect[3]}, "
            f"分辨率={client_bgr.shape[1]}x{client_bgr.shape[0]})"
        )
        return client_bgr, source_desc

    hwnd, win_title, proc_name = find_mahjong_window(window_keyword)
    client_bgr = capture_window_client_bgr(
        hwnd,
        avoid_glare=avoid_glare,
        glare_max_retries=glare_max_retries,
        glare_retry_delay=glare_retry_delay,
    )
    source_desc = (
        f"窗口「{win_title}」(WGC, HWND={hwnd}, 进程={proc_name or '未知'}, "
        f"分辨率={client_bgr.shape[1]}x{client_bgr.shape[0]})"
    )
    return client_bgr, source_desc


def _save_debug_artifacts(
    client_bgr: np.ndarray, result: HandRecognitionResult, debug_dir: Path,
    *, from_screen: bool, img_path: Optional[Path] = None,
) -> Path:
    """按统一命名规则保存实时原图（非 --image 模式）与调试标注图，返回标注图路径。"""
    debug_dir.mkdir(parents=True, exist_ok=True)
    if img_path is None:
        raw_name = "captured_screen.png" if from_screen else "captured_window.png"
        vis_name = "detected_screen_debug.png" if from_screen else "detected_window_debug.png"
        ok, enc = cv2.imencode(".png", client_bgr)
        if ok:
            (debug_dir / raw_name).write_bytes(enc.tobytes())
    else:
        vis_name = f"{img_path.stem}_debug.png"
    vis_out = debug_dir / vis_name
    save_debug_visualization(client_bgr, result, vis_out)
    return vis_out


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
    recognize_hand: bool = True,
    recognize_rivers: bool = True,
    recognize_melds: bool = True,
    show_cn: bool = False,
    save: bool = False,
    debug_dir: Path = Path("debug_output"),
    classifier: Optional[RiichiTileClassifier] = None,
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
    # [计划删除] 因为已经有了前置防抖，3 帧多数投票防抖默认关闭，仅在附带 --watch-meld-debounce 参数时启用
    meld_stabilizer = _WatchMeldStabilizer(window_size=3) if (recognize_melds and watch_meld_debounce) else None
    last_valid_advice: Optional[DiscardAdviceResult] = None

    count = 0
    try:
        while True:
            tick_start = time.monotonic()
            client_bgr: Optional[np.ndarray] = None
            source_desc = ""
            error_text: Optional[str] = None

            preloc = _PrelocatedStage()
            try:
                client_bgr, source_desc = _capture_live_source(
                    from_screen=from_screen,
                    window_keyword=window_keyword,
                    monitor_index=monitor_index,
                    avoid_glare=avoid_glare,
                    glare_max_retries=glare_max_retries,
                    glare_retry_delay=glare_retry_delay,
                    _prelocated_out=preloc,
                )
            except (RuntimeError, ValueError) as exc:
                if from_screen:
                    error_text = f"画面来源: 屏幕缓冲区\n屏幕缓冲区获取失败：{exc}"
                else:
                    error_text = f"画面来源: 窗口「{window_keyword}」\n窗口获取失败：{exc}"

            if error_text is not None or client_bgr is None:
                frame_text = error_text or f"画面来源: {'屏幕缓冲区' if from_screen else f'窗口「{window_keyword}」'}\n画面获取失败"
            else:
                result = analyze_mahjong_image(
                    client_bgr,
                    classifier=clf,
                    recognize_hand=recognize_hand,
                    recognize_rivers=recognize_rivers,
                    recognize_melds=recognize_melds,
                    from_screen=from_screen,
                    prelocated_stage_rect=preloc.stage_rect,
                    prelocated_compass_quad=preloc.compass_quad,
                    prelocated_compass_checked=preloc.compass_checked,
                    compute_advice=show_advice,
                )
                # [计划删除] 仅在显式启用 --watch-meld-debounce 时执行 3 帧多数投票防抖
                if meld_stabilizer is not None:
                    meld_stabilizer.stabilize(result)
                if not result.mahjong_detected:
                    last_valid_advice = None
                elif recognize_hand and show_advice:
                    cur_adv = result.discard_advice
                    if cur_adv is not None and (cur_adv.is_win or cur_adv.options):
                        last_valid_advice = cur_adv
                    elif last_valid_advice is not None and cur_adv is not None:
                        result.discard_advice = last_valid_advice
                frame_text = format_recognition_report(
                    result,
                    source_desc,
                    show_cn=show_cn,
                    show_hand=recognize_hand,
                    show_advice=show_advice,
                    advice_top_k=advice_top_k,
                )
                if save:
                    vis_out = _save_debug_artifacts(
                        client_bgr, result, debug_path, from_screen=from_screen
                    )
                    frame_text += f"\n调试标注图已保存至: {vis_out.resolve()}"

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
    parser.add_argument("--debug-dir", default="debug_output", help="保存截图与识别标注图的目录（默认：debug_output）")
    parser.add_argument("--save", action="store_true", help="保存截图与调试标注图（默认仅在内存中处理，不保存截图）")
    parser.add_argument("--no-rivers", action="store_true", help="跳过四家牌河识别")
    parser.add_argument("--no-hand", action="store_true", help="跳过下部手牌识别")
    parser.add_argument("--no-melds", action="store_true", help="跳过四家副露识别")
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

    if args.watch and args.image:
        parser.error("--watch 仅支持监视窗口或屏幕（--screen），不能与 --image 同时使用")

    avoid_glare = not args.no_glare_debounce
    debug_dir = Path(args.debug_dir)
    if args.watch:
        return run_watch_loop(
            from_screen=args.screen,
            window_keyword=args.window,
            monitor_index=args.monitor,
            interval=watch_interval,
            recognize_hand=not args.no_hand,
            recognize_rivers=not args.no_rivers,
            recognize_melds=not args.no_melds,
            show_cn=args.show_cn,
            save=args.save,
            debug_dir=debug_dir,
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
        recognize_hand=not args.no_hand,
        recognize_rivers=not args.no_rivers,
        recognize_melds=not args.no_melds,
        from_screen=from_screen,
        prelocated_stage_rect=preloc.stage_rect,
        prelocated_compass_quad=preloc.compass_quad,
        prelocated_compass_checked=preloc.compass_checked,
        compute_advice=not args.no_advice,
    )
    print_recognition_report(
        result,
        source_desc,
        show_cn=args.show_cn,
        show_hand=not args.no_hand,
        show_advice=not args.no_advice,
        advice_top_k=args.top_k,
    )

    if args.save:
        vis_out = _save_debug_artifacts(
            client_bgr, result, debug_dir, from_screen=from_screen, img_path=img_path
        )
        print(f"调试标注图已保存至: {vis_out.resolve()}")

    if from_screen and not result.mahjong_detected:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())