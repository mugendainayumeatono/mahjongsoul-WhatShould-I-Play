"""From-scratch CNN training & ONNX export pipeline for Mahjong Soul tiles & boards.

Trains strictly from random initialization (Kaiming init, zero pretrained weights):
1. `MahjongTileCNN`: 38-class 64x64 tile classifier (37 MPSZ classes + `bad`).
2. `MahjongDetectorCNN`: 37-class 640x640 CenterNet-FPN multi-tile board detector.
3. `MahjongLocatorCNN`: class-agnostic 640x640 CenterNet-FPN tile locator (heatmap + box only).

Exports ONNX (`opset_version=13`) and verifies OpenCV DNN (`cv2.dnn.readNetFromONNX`)
numerical parity against PyTorch logits (< 1e-3 max abs diff).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import json
import os
import queue
import random
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from vision_training.cnn.constants import (
    ALLOWED_CONFIG_KEYS,
    BAD_CLASS,
    CLASSIFIER_CLASSES,
    COMMON_TRAINING_PARAMS,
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
from vision_training.cnn.dataset import (
    TableSample,
    TileSample,
    build_table_board_torch_dataset,
    build_tile_torch_dataset,
    compute_class_weights,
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
from vision_training.cnn.models import (
    create_detector_cnn,
    create_detector_loss,
    create_locator_cnn,
    create_locator_loss,
    create_tile_cnn,
    describe_tile_cnn_architecture,
)


def _has_tpu_hardware_env() -> bool:
    """Return True if environment variables or device nodes indicate a TPU runtime."""
    if str(os.environ.get("PJRT_DEVICE", "")).strip().upper() == "TPU":
        return True
    for env_key in ("COLAB_TPU_ADDR", "TPU_NAME", "XRT_TPU_CONFIG", "TPU_ACCELERATOR_TYPE"):
        if str(os.environ.get(env_key, "")).strip():
            return True
    if Path("/dev/accel0").exists():
        return True
    pci_dir = Path("/sys/bus/pci/devices")
    if pci_dir.is_dir():
        try:
            for vendor_file in pci_dir.glob("*/vendor"):
                try:
                    if vendor_file.read_text(encoding="utf-8", errors="ignore").strip().lower() == "0x1ae0":
                        return True
                except OSError:
                    continue
        except OSError:
            pass
    return False


def _try_init_torch_tpu(index: Optional[int] = None):
    """Try initializing native TorchTPU (`torch_tpu`) device, returning device or None."""
    import torch

    imported_torch_tpu = False
    try:
        importlib.import_module("torch_tpu")
        imported_torch_tpu = True
    except ImportError:
        pass

    accel_is_tpu = False
    accel_mod = getattr(torch, "accelerator", None)
    if accel_mod is not None:
        try:
            is_avail = getattr(accel_mod, "is_available", None)
            curr_acc = getattr(accel_mod, "current_accelerator", None)
            if callable(is_avail) and is_avail() and callable(curr_acc):
                acc = curr_acc()
                if getattr(acc, "type", "") == "tpu":
                    accel_is_tpu = True
        except Exception:
            pass

    if not imported_torch_tpu and not accel_is_tpu and getattr(torch, "tpu", None) is None:
        return None

    dev_str = "tpu" if index is None else f"tpu:{index}"
    try:
        dev = torch.device(dev_str)
        torch.zeros(1, device=dev)
        return dev
    except Exception:
        return None


def _try_init_torch_xla(index: Optional[int] = None, require_tpu_hw: bool = True):
    """Try initializing PyTorch/XLA (`torch_xla`) device, returning device or None."""
    if _has_tpu_hardware_env():
        os.environ.setdefault("PJRT_DEVICE", "TPU")

    try:
        torch_xla = importlib.import_module("torch_xla")
    except ImportError:
        return None

    try:
        xm = importlib.import_module("torch_xla.core.xla_model")
    except ImportError:
        xm = None

    try:
        dev_fn = getattr(torch_xla, "device", None)
        if callable(dev_fn):
            dev = dev_fn() if index is None else dev_fn(index)
        elif xm is not None and callable(getattr(xm, "xla_device", None)):
            dev = xm.xla_device() if index is None else xm.xla_device(index)
        else:
            return None
    except Exception:
        return None

    if require_tpu_hw:
        hw_type = ""
        try:
            xr = importlib.import_module("torch_xla.runtime")
            dt_fn = getattr(xr, "device_type", None)
            if callable(dt_fn):
                hw_type = str(dt_fn() or "")
        except Exception:
            pass
        if not hw_type and xm is not None:
            hw_fn = getattr(xm, "xla_device_hw", None)
            if callable(hw_fn):
                try:
                    hw_type = str(hw_fn(dev) or "")
                except Exception:
                    pass
        if hw_type:
            if "TPU" not in hw_type.upper():
                return None
        elif not _has_tpu_hardware_env():
            return None

    return dev


def _is_tpu_device(device) -> bool:
    return getattr(device, "type", "") in ("xla", "tpu")


def _is_xla_device(device) -> bool:
    return getattr(device, "type", "") == "xla"


VALID_TPU_COMPILE_MODES: Tuple[str, ...] = ("auto", "on", "off")


def _dataloader_worker_init(_worker_id: int) -> None:
    """Keep OpenCV single-threaded inside DataLoader workers to avoid CPU oversubscription."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass


def _dataloader_kwargs_for_device(
    device,
    num_workers: int,
    *,
    persistent: bool = True,
    prefetch_factor: int = 4,
) -> Dict[str, Any]:
    """Return optimized DataLoader kwargs, isolating spawned CPU workers from TPU `/dev/accel0`."""
    if num_workers <= 0:
        return {}
    kwargs: Dict[str, Any] = {
        "worker_init_fn": _dataloader_worker_init,
        "persistent_workers": bool(persistent),
        "prefetch_factor": max(2, int(prefetch_factor)),
    }
    if _is_tpu_device(device):
        if getattr(device, "type", "") == "tpu":
            os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        kwargs["multiprocessing_context"] = "spawn"
    return kwargs


def _unwrap_compiled_model(model):
    """Unwrap torch.compile (`_orig_mod`) wrappers so checkpoints/ONNX keep clean state_dict keys."""
    cur = model
    while hasattr(cur, "_orig_mod"):
        nxt = getattr(cur, "_orig_mod")
        if nxt is cur:
            break
        cur = nxt
    return cur


def _move_batch_to_device(batch: Any, device, *, non_blocking: bool = False) -> Any:
    """Recursively transfer a DataLoader batch (tensors, tuples, lists, dicts) onto `device`."""
    if hasattr(batch, "to") and callable(batch.to):
        return batch.to(device, non_blocking=non_blocking)
    if isinstance(batch, dict):
        return {
            k: _move_batch_to_device(v, device, non_blocking=non_blocking)
            for k, v in batch.items()
        }
    if isinstance(batch, tuple):
        return tuple(
            _move_batch_to_device(v, device, non_blocking=non_blocking)
            for v in batch
        )
    if isinstance(batch, list):
        return [
            _move_batch_to_device(v, device, non_blocking=non_blocking)
            for v in batch
        ]
    return batch


class _DevicePrefetchLoader:
    """Overlap CPU DataLoader + H2D transfer with TPU computation via double-buffered prefetch."""

    def __init__(
        self,
        loader,
        device,
        *,
        non_blocking: bool = False,
        max_prefetch: int = 2,
    ) -> None:
        self._loader = loader
        self._device = device
        self._non_blocking = bool(non_blocking)
        self._max_prefetch = max(1, int(max_prefetch))

    def __len__(self) -> int:
        return len(self._loader)

    def __iter__(self):
        if _is_xla_device(self._device):
            try:
                pl = importlib.import_module("torch_xla.distributed.parallel_loader")
                mp_loader_cls = getattr(pl, "MpDeviceLoader", None)
                if mp_loader_cls is not None:
                    yield from mp_loader_cls(self._loader, self._device)
                    return
            except Exception:
                pass

        if not _is_tpu_device(self._device):
            for batch in self._loader:
                yield _move_batch_to_device(batch, self._device, non_blocking=self._non_blocking)
            return

        buf: "queue.Queue[Tuple[str, Any]]" = queue.Queue(maxsize=self._max_prefetch)
        stop_event = threading.Event()

        def _producer() -> None:
            try:
                for batch in self._loader:
                    if stop_event.is_set():
                        return
                    moved = _move_batch_to_device(batch, self._device, non_blocking=False)
                    while not stop_event.is_set():
                        try:
                            buf.put(("batch", moved), timeout=0.2)
                            break
                        except queue.Full:
                            continue
                if not stop_event.is_set():
                    buf.put(("done", None))
            except BaseException as exc:
                while not stop_event.is_set():
                    try:
                        buf.put(("error", exc), timeout=0.2)
                        break
                    except queue.Full:
                        continue

        worker = threading.Thread(target=_producer, name="tpu-prefetch", daemon=True)
        worker.start()
        try:
            while True:
                kind, payload = buf.get()
                if kind == "batch":
                    yield payload
                elif kind == "done":
                    break
                elif kind == "error":
                    raise payload
        finally:
            stop_event.set()
            worker.join(timeout=2.0)


def _pad_batch_to_static_size(x_batch, target_batch_size: int):
    """Zero-pad a partial batch along dim=0 to keep TPU forward shapes static."""
    valid_bs = int(x_batch.size(0))
    if valid_bs >= target_batch_size:
        return x_batch, valid_bs
    import torch

    pad_n = target_batch_size - valid_bs
    pad = torch.zeros(
        (pad_n, *x_batch.shape[1:]),
        dtype=x_batch.dtype,
        device=x_batch.device,
    )
    return torch.cat([x_batch, pad], dim=0), valid_bs


def _slice_preds(preds: Any, valid_bs: int) -> Any:
    """Slice model prediction tensor(s) back to `[:valid_bs]` after static-shape val padding."""
    if isinstance(preds, tuple):
        return tuple(p[:valid_bs] for p in preds)
    if isinstance(preds, list):
        return [p[:valid_bs] for p in preds]
    return preds[:valid_bs]


def _configure_tpu_compilation_cache(device) -> Optional[str]:
    """Enable a local persistent XLA/PJRT compilation cache directory on TPU runtimes."""
    if not _is_tpu_device(device):
        return None
    cache_dir = (
        os.environ.get("MAHJONG_TPU_CACHE_DIR", "").strip()
        or str(Path(tempfile.gettempdir()) / "mahjong_tpu_compile_cache")
    )
    try:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    os.environ.setdefault("XLA_PERSISTENT_CACHE_PATH", cache_dir)
    if _is_xla_device(device):
        try:
            xr = importlib.import_module("torch_xla.runtime")
            init_cache = getattr(xr, "initialize_cache", None)
            if callable(init_cache):
                init_cache(cache_dir, readonly=False)
        except Exception:
            pass
    return cache_dir


def _supports_foreach_adamw(torch_mod, device) -> bool:
    """Probe whether `AdamW(..., foreach=True)` executes cleanly on `device`."""
    try:
        if "foreach" not in inspect.signature(torch_mod.optim.AdamW).parameters:
            return False
    except (TypeError, ValueError):
        return False
    try:
        p1 = torch_mod.nn.Parameter(torch_mod.ones((4,), device=device, dtype=torch_mod.float32))
        p2 = torch_mod.nn.Parameter(torch_mod.ones((2, 2), device=device, dtype=torch_mod.float32))
        opt = torch_mod.optim.AdamW([p1, p2], lr=1e-3, weight_decay=1e-4, foreach=True)
        loss = (p1 * p1).sum() + (p2 * p2).sum()
        loss.backward()
        _step_optimizer(opt, device)
        return True
    except Exception:
        return False


def _create_adamw_optimizer(params, *, lr: float, weight_decay: float, device) -> Tuple[Any, bool]:
    """Create AdamW with vectorized `foreach=True` when supported on the target device."""
    import torch

    use_foreach = False
    if device.type == "cuda" or _is_tpu_device(device):
        use_foreach = _supports_foreach_adamw(torch, device)
    kwargs: Dict[str, Any] = {"lr": lr, "weight_decay": weight_decay}
    try:
        if "foreach" in inspect.signature(torch.optim.AdamW).parameters:
            kwargs["foreach"] = use_foreach
    except (TypeError, ValueError):
        use_foreach = False
    return torch.optim.AdamW(params, **kwargs), use_foreach


def _clip_grad_norm(parameters, max_norm: float, *, use_foreach: Optional[bool] = None) -> None:
    import torch

    kwargs: Dict[str, Any] = {}
    if use_foreach is not None:
        try:
            if "foreach" in inspect.signature(torch.nn.utils.clip_grad_norm_).parameters:
                kwargs["foreach"] = bool(use_foreach)
        except (TypeError, ValueError):
            pass
    torch.nn.utils.clip_grad_norm_(parameters, max_norm, **kwargs)


def _maybe_compile_model_for_tpu(
    model,
    device,
    *,
    use_amp: bool,
    amp_dtype,
    compile_mode: str = "auto",
    device_backend: str = "",
) -> Tuple[Any, Dict[str, Any]]:
    """Probe and optionally apply `torch.compile` on TPU with strict `on` vs observable `auto`."""
    mode = str(compile_mode or "auto").strip().lower()
    if mode not in VALID_TPU_COMPILE_MODES:
        raise ValueError(
            f"Unsupported --tpu-compile mode {compile_mode!r}; "
            f"expected one of {', '.join(VALID_TPU_COMPILE_MODES)}."
        )

    backend_label = device_backend or getattr(device, "type", "unknown")
    if not _is_tpu_device(device):
        return model, {
            "requested": mode,
            "enabled": False,
            "backend": None,
            "reason": f"non-TPU device ({backend_label})",
        }
    if mode == "off":
        return model, {
            "requested": mode,
            "enabled": False,
            "backend": None,
            "reason": "explicitly disabled (--tpu-compile off)",
        }

    import torch
    import torch.nn as nn
    from vision_training.cnn.models import _make_batchnorm2d

    compile_fn = getattr(torch, "compile", None)
    if not callable(compile_fn):
        msg = f"torch.compile is unavailable in this PyTorch build on {backend_label}"
        if mode == "on":
            raise RuntimeError(f"Requested --tpu-compile=on failed: {msg}. Refusing silent fallback.")
        print(f"[WARNING] {msg}; continuing in eager TPU mode.")
        return model, {"requested": mode, "enabled": False, "backend": None, "reason": msg}

    registered: List[str] = []
    try:
        dynamo = getattr(torch, "_dynamo", None)
        list_backends = getattr(dynamo, "list_backends", None) if dynamo is not None else None
        if callable(list_backends):
            registered = [str(b) for b in list_backends()]
    except Exception:
        registered = []

    if _is_xla_device(device):
        preferred = ("openxla",)
    else:
        preferred = ("openxla", "tpu", "torch_tpu", "inductor")

    candidates = [b for b in preferred if (not registered or b in registered)]
    errors: List[str] = []

    for cand in candidates:
        try:
            probe = nn.Sequential(
                nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
                _make_batchnorm2d(8),
                nn.ReLU(inplace=True),
            ).to(device)
            compiled_probe = compile_fn(probe, backend=cand)
            x_probe = torch.randn((2, 3, 16, 16), device=device, dtype=torch.float32)
            with _autocast_ctx(device, use_amp, amp_dtype):
                y_probe = compiled_probe(x_probe)
            loss_probe = y_probe.float().mean()
            loss_probe.backward()
            if _is_xla_device(device):
                _xla_sync()
            if not bool(torch.isfinite(loss_probe.detach().float()).item()):
                raise RuntimeError("compiled probe produced non-finite loss")

            compiled_model = compile_fn(model, backend=cand)
            return compiled_model, {
                "requested": mode,
                "enabled": True,
                "backend": cand,
                "reason": f"verified torch.compile(backend={cand!r}) on {backend_label}",
            }
        except Exception as exc:
            errors.append(f"{cand}: {exc}")

    detail = "; ".join(errors) if errors else f"no fusing compiler backend registered (available={registered})"
    if mode == "on":
        raise RuntimeError(
            f"Requested --tpu-compile=on failed on {backend_label}: {detail}. Refusing silent fallback."
        )
    print(f"[WARNING] TPU torch.compile unavailable on {backend_label} ({detail}); continuing in eager mode.")
    return model, {
        "requested": mode,
        "enabled": False,
        "backend": None,
        "reason": f"unavailable ({detail})",
    }


def _collect_resource_stats(device) -> Dict[str, Any]:
    """Collect host RSS peak and accelerator memory telemetry when available."""
    stats: Dict[str, Any] = {
        "host_vm_hwm_mib": None,
        "cuda_max_memory_allocated_mib": None,
        "cuda_max_memory_reserved_mib": None,
        "tpu_memory_info": None,
        "tpu_memory_note": None,
    }
    try:
        status_path = Path("/proc/self/status")
        if status_path.is_file():
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    stats["host_vm_hwm_mib"] = round(kb / 1024.0, 2)
                    break
    except Exception:
        pass
    if stats["host_vm_hwm_mib"] is None:
        try:
            import resource

            rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            stats["host_vm_hwm_mib"] = round(rss / 1024.0, 2)
        except Exception:
            pass
    if stats["host_vm_hwm_mib"] is None and os.name == "nt":
        try:
            import ctypes
            import ctypes.wintypes as wt

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wt.DWORD),
                    ("PageFaultCount", wt.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wt.HANDLE
            mem_fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
            mem_fn.argtypes = [wt.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wt.DWORD]
            mem_fn.restype = wt.BOOL
            if mem_fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                stats["host_vm_hwm_mib"] = round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    dev_type = getattr(device, "type", "cpu")
    if dev_type == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                stats["cuda_max_memory_allocated_mib"] = round(
                    float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2
                )
                stats["cuda_max_memory_reserved_mib"] = round(
                    float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0), 2
                )
        except Exception:
            pass
    elif _is_tpu_device(device):
        tpu_mem = None
        if _is_xla_device(device):
            try:
                xm = importlib.import_module("torch_xla.core.xla_model")
                mem_fn = getattr(xm, "get_memory_info", None)
                if callable(mem_fn):
                    tpu_mem = mem_fn(device)
            except Exception:
                tpu_mem = None
        else:
            try:
                import torch

                tpu_mod = getattr(torch, "tpu", None)
                if tpu_mod is not None:
                    for fn_name in ("memory_stats", "mem_get_info", "max_memory_allocated"):
                        fn = getattr(tpu_mod, fn_name, None)
                        if callable(fn):
                            try:
                                val = fn()
                                tpu_mem = {fn_name: val} if not isinstance(val, dict) else val
                                break
                            except Exception:
                                continue
            except Exception:
                tpu_mem = None
        if tpu_mem is not None:
            stats["tpu_memory_info"] = tpu_mem
        else:
            stats["tpu_memory_note"] = (
                f"backend '{dev_type}' does not expose live TPU HBM memory stats via PyTorch API"
            )
    return stats


def _xla_sync() -> None:
    try:
        torch_xla = importlib.import_module("torch_xla")
        sync_fn = getattr(torch_xla, "sync", None)
        if callable(sync_fn):
            sync_fn()
            return
    except ImportError:
        pass
    try:
        xm = importlib.import_module("torch_xla.core.xla_model")
        mark_fn = getattr(xm, "mark_step", None)
        if callable(mark_fn):
            mark_fn()
    except ImportError:
        pass


def _step_optimizer(optimizer, device) -> None:
    if _is_xla_device(device):
        xm = None
        torch_xla = None
        try:
            xm = importlib.import_module("torch_xla.core.xla_model")
        except ImportError:
            pass
        try:
            torch_xla = importlib.import_module("torch_xla")
        except ImportError:
            pass

        opt_step = getattr(xm, "optimizer_step", None) if xm is not None else None
        sync_fn = getattr(torch_xla, "sync", None) if torch_xla is not None else None
        if callable(opt_step):
            if callable(sync_fn):
                opt_step(optimizer, barrier=False)
                sync_fn()
            else:
                opt_step(optimizer, barrier=True)
            return
        optimizer.step()
        _xla_sync()
        return

    optimizer.step()


def _cpu_state_dict(model) -> Dict[str, Any]:
    raw_model = _unwrap_compiled_model(model)
    state = raw_model.state_dict()
    if any(getattr(getattr(v, "device", None), "type", "") == "xla" for v in state.values()):
        _xla_sync()
    return {
        k: v.detach().cpu().clone() if hasattr(v, "detach") else v
        for k, v in state.items()
    }


def _seed_everything(seed: int, device=None) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if device is not None and _is_xla_device(device):
        try:
            xm = importlib.import_module("torch_xla.core.xla_model")
            set_rng = getattr(xm, "set_rng_state", None)
            if callable(set_rng):
                set_rng(seed, device=device)
        except Exception:
            pass


def _parse_indexed_device(device_spec: str) -> Optional[int]:
    if ":" not in device_spec:
        return None
    _, idx_str = device_spec.split(":", 1)
    try:
        return int(idx_str)
    except ValueError as exc:
        raise ValueError(f"Invalid device index in {device_spec!r}") from exc


def _resolve_device_with_backend(device_arg: str) -> Tuple[Any, str]:
    import torch

    cleaned = str(device_arg or "auto").strip()
    lowered = cleaned.lower()

    if lowered == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda"), "cuda"
        tpu_dev = _try_init_torch_tpu()
        if tpu_dev is not None:
            return tpu_dev, "torch_tpu"
        xla_dev = _try_init_torch_xla(require_tpu_hw=True)
        if xla_dev is not None:
            return xla_dev, "torch_xla"
        return torch.device("cpu"), "cpu"

    if lowered == "tpu" or lowered.startswith("tpu:"):
        idx = _parse_indexed_device(lowered)
        tpu_dev = _try_init_torch_tpu(index=idx)
        if tpu_dev is not None:
            return tpu_dev, "torch_tpu"
        xla_dev = _try_init_torch_xla(index=idx, require_tpu_hw=False)
        if xla_dev is not None:
            return xla_dev, "torch_xla"
        raise RuntimeError(
            f"Requested TPU device {device_arg!r}, but neither 'torch_tpu' nor 'torch_xla' TPU backend is available."
        )

    if lowered == "xla" or lowered.startswith("xla:"):
        idx = _parse_indexed_device(lowered)
        xla_dev = _try_init_torch_xla(index=idx, require_tpu_hw=False)
        if xla_dev is not None:
            return xla_dev, "torch_xla"
        raise RuntimeError(
            f"Requested XLA device {device_arg!r}, but 'torch_xla' backend is not available."
        )

    dev = torch.device(cleaned)
    return dev, str(getattr(dev, "type", cleaned))


def _resolve_device(device_arg: str):
    dev, _ = _resolve_device_with_backend(device_arg)
    return dev


def _make_grad_scaler(use_scaler: bool):
    if not use_scaler:
        return None
    import torch

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def _cuda_supports_bf16(torch_mod) -> Tuple[bool, str]:
    """Return whether CUDA supports native (non-emulated) BF16 hardware execution."""
    cuda_mod = getattr(torch_mod, "cuda", None)
    is_bf16_fn = getattr(cuda_mod, "is_bf16_supported", None) if cuda_mod is not None else None
    if not callable(is_bf16_fn):
        return False, "torch.cuda.is_bf16_supported is unavailable"

    supported = False
    try:
        sig = inspect.signature(is_bf16_fn)
        if "including_emulation" in sig.parameters:
            supported = bool(is_bf16_fn(including_emulation=False))
        else:
            supported = bool(is_bf16_fn())
    except (TypeError, ValueError):
        supported = bool(is_bf16_fn())

    dev_name = ""
    try:
        get_name = getattr(cuda_mod, "get_device_name", None)
        if callable(get_name):
            name_val = str(get_name(0) or "").strip()
            if name_val:
                dev_name = f" ({name_val})"
    except Exception:
        pass

    if not supported:
        return (
            False,
            f"CUDA device{dev_name} does not support native BF16 "
            "(requires Ampere/SM>=8.0 or newer, e.g. L4/A100/H100)",
        )
    return True, f"native CUDA BF16 supported{dev_name}"


def _build_autocast_context(torch_mod, device, amp_dtype):
    """Build a strict PyTorch autocast context manager without silent fallback."""
    if amp_dtype is None:
        return contextlib.nullcontext()

    dev_type = getattr(device, "type", "cpu")
    amp_mod = getattr(torch_mod, "amp", None)
    autocast_fn = getattr(amp_mod, "autocast", None) if amp_mod is not None else None
    if autocast_fn is not None:
        return autocast_fn(device_type=dev_type, dtype=amp_dtype, enabled=True)
    if dev_type == "cuda":
        cuda_amp = getattr(getattr(torch_mod, "cuda", None), "amp", None)
        cuda_autocast = getattr(cuda_amp, "autocast", None) if cuda_amp is not None else None
        if cuda_autocast is not None:
            return cuda_autocast(dtype=amp_dtype, enabled=True)
    raise RuntimeError(
        f"PyTorch autocast API is unavailable for device_type={dev_type!r} and dtype={amp_dtype}."
    )


def _probe_autocast_dtype(torch_mod, device, amp_dtype) -> Tuple[bool, str]:
    """Verify via a tiny conv2d probe that autocast actively lowers dtype on `device`."""
    dev_type = getattr(device, "type", "cpu")
    amp_mod = getattr(torch_mod, "amp", None)
    if getattr(amp_mod, "autocast", None) is not None:
        is_avail = getattr(getattr(amp_mod, "autocast_mode", None), "is_autocast_available", None)
        if callable(is_avail):
            try:
                if not is_avail(dev_type):
                    return False, f"torch.amp.autocast is unavailable for device type '{dev_type}'"
            except Exception as exc:
                return False, f"torch.amp.autocast_mode.is_autocast_available('{dev_type}') failed: {exc}"

    try:
        with torch_mod.no_grad():
            x = torch_mod.ones((1, 1, 3, 3), device=device, dtype=torch_mod.float32)
            w = torch_mod.ones((1, 1, 3, 3), device=device, dtype=torch_mod.float32)
            with _build_autocast_context(torch_mod, device, amp_dtype):
                out = torch_mod.nn.functional.conv2d(x, w)
        if _is_xla_device(device):
            _xla_sync()
    except Exception as exc:
        return False, f"autocast probe failed on device '{device}' with dtype={amp_dtype}: {exc}"

    if getattr(out, "dtype", None) != amp_dtype:
        return (
            False,
            f"autocast on device '{device}' with dtype={amp_dtype} did not lower conv2d dtype "
            f"(got {getattr(out, 'dtype', None)}); refusing silent fallback",
        )

    try:
        is_finite = bool(torch_mod.isfinite(out).all().item())
    except Exception as exc:
        return False, f"autocast probe finiteness check failed on device '{device}': {exc}"
    if not is_finite:
        return False, f"autocast probe produced non-finite output on device '{device}' with dtype={amp_dtype}"

    return True, f"verified conv2d autocast ({dev_type}, {amp_dtype})"


def _resolve_training_precision(
    device,
    precision_arg: str,
    device_backend: str = "",
) -> Dict[str, Any]:
    """Resolve and strictly verify training numeric precision with zero silent fallback."""
    requested = str(precision_arg or "").strip().lower()
    if requested not in VALID_TRAINING_PRECISIONS:
        raise ValueError(
            "Training parameter 'precision' must be one of "
            f"{', '.join(VALID_TRAINING_PRECISIONS)} (got {precision_arg!r})."
        )

    dev_type = getattr(device, "type", "cpu")
    backend_label = device_backend or dev_type

    def _make_info(
        effective: str,
        use_amp: bool,
        amp_dtype: Any,
        amp_dtype_name: Optional[str],
        use_scaler: bool,
        reason: str,
    ) -> Dict[str, Any]:
        return {
            "requested": requested,
            "effective": effective,
            "use_amp": use_amp,
            "amp_dtype": amp_dtype,
            "amp_dtype_name": amp_dtype_name,
            "use_scaler": use_scaler,
            "autocast_device_type": dev_type if use_amp else None,
            "reason": reason,
        }

    if requested == "fp32":
        return _make_info("fp32", False, None, None, False, f"explicit fp32 on {backend_label}")

    if requested == "auto" and dev_type == "cpu":
        return _make_info("fp32", False, None, None, False, "auto precision selects fp32 on cpu")

    import torch

    if dev_type == "cuda":
        if requested == "bf16":
            bf16_hw, hw_msg = _cuda_supports_bf16(torch)
            if not bf16_hw:
                raise RuntimeError(
                    f"Requested precision 'bf16' is not supported on device '{device}' ({backend_label}): "
                    f"{hw_msg}. Refusing silent fallback; use 'fp16', 'fp32', or 'auto'."
                )
            ok, probe_msg = _probe_autocast_dtype(torch, device, torch.bfloat16)
            if not ok:
                raise RuntimeError(
                    f"Requested precision 'bf16' failed verification on device '{device}' ({backend_label}): "
                    f"{probe_msg}. Refusing silent fallback."
                )
            return _make_info(
                "bf16",
                True,
                torch.bfloat16,
                "bfloat16",
                False,
                f"explicit bf16 ({hw_msg}; {probe_msg}; GradScaler disabled)",
            )

        if requested == "fp16":
            ok, probe_msg = _probe_autocast_dtype(torch, device, torch.float16)
            if not ok:
                raise RuntimeError(
                    f"Requested precision 'fp16' failed verification on device '{device}' ({backend_label}): "
                    f"{probe_msg}. Refusing silent fallback."
                )
            return _make_info(
                "fp16",
                True,
                torch.float16,
                "float16",
                True,
                f"explicit fp16 ({probe_msg}; GradScaler enabled)",
            )

        # requested == "auto" on CUDA: prefer native BF16 (Ampere+), else FP16 (e.g. T4)
        bf16_hw, hw_msg = _cuda_supports_bf16(torch)
        if bf16_hw:
            ok_bf16, probe_bf16 = _probe_autocast_dtype(torch, device, torch.bfloat16)
            if not ok_bf16:
                raise RuntimeError(
                    f"Auto precision selected 'bf16' on BF16-capable CUDA device '{device}' ({backend_label}), "
                    f"but verification failed: {probe_bf16}. Refusing silent fallback."
                )
            return _make_info(
                "bf16",
                True,
                torch.bfloat16,
                "bfloat16",
                False,
                f"auto selected bf16 ({hw_msg}; {probe_bf16}; GradScaler disabled)",
            )

        ok_fp16, probe_fp16 = _probe_autocast_dtype(torch, device, torch.float16)
        if not ok_fp16:
            raise RuntimeError(
                f"Auto precision could not verify CUDA AMP on device '{device}' ({backend_label}) "
                f"(bf16: {hw_msg}; fp16: {probe_fp16}). Refusing silent fallback to fp32; "
                "explicitly set precision='fp32' to run without AMP."
            )
        return _make_info(
            "fp16",
            True,
            torch.float16,
            "float16",
            True,
            f"auto selected fp16 ({hw_msg}; {probe_fp16}; GradScaler enabled)",
        )

    if _is_tpu_device(device):
        if requested == "fp16":
            raise RuntimeError(
                f"Requested precision 'fp16' is not supported on TPU/XLA device '{device}' ({backend_label}). "
                "Refusing silent fallback; use 'bf16', 'fp32', or 'auto'."
            )
        ok, probe_msg = _probe_autocast_dtype(torch, device, torch.bfloat16)
        if not ok:
            raise RuntimeError(
                f"Precision '{requested}' requires verified BF16 autocast on TPU device '{device}' "
                f"({backend_label}), but verification failed: {probe_msg}. Refusing silent fallback to fp32; "
                "explicitly set precision='fp32' to run without BF16."
            )
        mode_label = "explicit bf16" if requested == "bf16" else "auto selected bf16"
        return _make_info(
            "bf16",
            True,
            torch.bfloat16,
            "bfloat16",
            False,
            f"{mode_label} on {backend_label} ({probe_msg}; GradScaler disabled)",
        )

    if dev_type == "cpu":
        if requested == "fp16":
            raise RuntimeError(
                "Requested precision 'fp16' is not supported on CPU (AMP FP16 + GradScaler requires CUDA). "
                "Refusing silent fallback; use 'fp32', 'bf16', or 'auto'."
            )
        ok, probe_msg = _probe_autocast_dtype(torch, device, torch.bfloat16)
        if not ok:
            raise RuntimeError(
                f"Requested precision 'bf16' is not supported on CPU: {probe_msg}. "
                "Refusing silent fallback; use 'fp32' or 'auto'."
            )
        return _make_info(
            "bf16",
            True,
            torch.bfloat16,
            "bfloat16",
            False,
            f"explicit bf16 on cpu ({probe_msg}; GradScaler disabled)",
        )

    if requested == "auto":
        return _make_info("fp32", False, None, None, False, f"auto precision selects fp32 on {backend_label}")
    if requested == "bf16":
        ok, probe_msg = _probe_autocast_dtype(torch, device, torch.bfloat16)
        if not ok:
            raise RuntimeError(
                f"Requested precision 'bf16' is not supported on device '{device}' ({backend_label}): "
                f"{probe_msg}. Refusing silent fallback."
            )
        return _make_info(
            "bf16",
            True,
            torch.bfloat16,
            "bfloat16",
            False,
            f"explicit bf16 on {backend_label} ({probe_msg}; GradScaler disabled)",
        )
    raise RuntimeError(
        f"Requested precision '{requested}' is not supported on device '{device}' ({backend_label}). "
        "Refusing silent fallback."
    )


def _precision_summary_dict(precision_info: Dict[str, Any]) -> Dict[str, Any]:
    """Return a JSON-serializable summary of resolved precision metadata."""
    return {
        "requested": precision_info["requested"],
        "effective": precision_info["effective"],
        "use_amp": bool(precision_info["use_amp"]),
        "amp_dtype": precision_info["amp_dtype_name"],
        "use_scaler": bool(precision_info["use_scaler"]),
        "autocast_device_type": precision_info["autocast_device_type"],
        "reason": precision_info["reason"],
    }


def _autocast_ctx(device, use_amp: bool, amp_dtype=None):
    if not use_amp:
        return contextlib.nullcontext()
    import torch

    if amp_dtype is None:
        resolved = _resolve_training_precision(device, "auto")
        if not resolved["use_amp"] or resolved["amp_dtype"] is None:
            raise RuntimeError(
                f"AMP autocast requested on device '{device}', but resolved precision is "
                f"'{resolved['effective']}' without an autocast dtype."
            )
        amp_dtype = resolved["amp_dtype"]

    return _build_autocast_context(torch, device, amp_dtype)


def _save_labels_json(output_dir: Path) -> Path:
    labels_path = output_dir / "labels.json"
    payload = {
        "classifier_classes": list(CLASSIFIER_CLASSES),
        "tile_classes": list(TILE_CLASSES),
        "bad_class": BAD_CLASS,
        "tile_input_size": TILE_INPUT_SIZE,
        "detector_input_size": DETECTOR_INPUT_SIZE,
        "detector_stride": DETECTOR_STRIDE,
        "locator_input_size": LOCATOR_INPUT_SIZE,
        "locator_stride": LOCATOR_STRIDE,
        "locator_outputs": list(LOCATOR_OUTPUT_NAMES),
    }
    labels_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return labels_path


def _export_and_verify_tile_onnx(
    model,
    onnx_path: Path,
    *,
    tol: float = 1e-3,
) -> float:
    import torch

    export_model = model.cpu().eval()
    dummy = torch.randn(1, 3, TILE_INPUT_SIZE, TILE_INPUT_SIZE, dtype=torch.float32)

    export_kwargs: Dict[str, Any] = {
        "opset_version": 13,
        "input_names": ["input"],
        "output_names": ["logits"],
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(export_model, dummy, str(onnx_path), **export_kwargs)

    rng = np.random.default_rng(12345)
    test_np = rng.uniform(-1.0, 1.0, size=(1, 3, TILE_INPUT_SIZE, TILE_INPUT_SIZE)).astype(np.float32)
    with torch.no_grad():
        pt_out = export_model(torch.from_numpy(test_np)).cpu().numpy().astype(np.float32)

    net = cv2.dnn.readNetFromONNX(np.frombuffer(onnx_path.read_bytes(), dtype=np.uint8))
    net.setInput(test_np)
    cv_out = np.asarray(net.forward(), dtype=np.float32)

    max_diff = float(np.max(np.abs(pt_out - cv_out)))
    if max_diff >= tol:
        raise AssertionError(
            f"Tile ONNX vs PyTorch parity failed: max_abs_diff={max_diff:.6f} >= {tol}"
        )
    return max_diff


def _export_and_verify_detector_onnx(
    model,
    onnx_path: Path,
    *,
    tol: float = 1e-3,
) -> Dict[str, float]:
    import torch

    export_model = model.cpu().eval()
    dummy = torch.randn(1, 3, DETECTOR_INPUT_SIZE, DETECTOR_INPUT_SIZE, dtype=torch.float32)

    export_kwargs: Dict[str, Any] = {
        "opset_version": 13,
        "input_names": ["input"],
        "output_names": ["hm_logits", "box_pred", "cls_logits"],
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(export_model, dummy, str(onnx_path), **export_kwargs)

    rng = np.random.default_rng(54321)
    test_np = rng.uniform(
        -1.0, 1.0, size=(1, 3, DETECTOR_INPUT_SIZE, DETECTOR_INPUT_SIZE)
    ).astype(np.float32)
    with torch.no_grad():
        pt_hm, pt_box, pt_cls = export_model(torch.from_numpy(test_np))
        pt_outputs = {
            1: pt_hm.cpu().numpy().astype(np.float32),
            4: pt_box.cpu().numpy().astype(np.float32),
            len(TILE_CLASSES): pt_cls.cpu().numpy().astype(np.float32),
        }

    net = cv2.dnn.readNetFromONNX(np.frombuffer(onnx_path.read_bytes(), dtype=np.uint8))
    out_names = list(net.getUnconnectedOutLayersNames())
    net.setInput(test_np)
    cv_outs = net.forward(out_names) if out_names else [net.forward()]
    if not isinstance(cv_outs, (list, tuple)):
        cv_outs = [cv_outs]

    cv_by_ch: Dict[int, np.ndarray] = {}
    for arr in cv_outs:
        arr_np = np.asarray(arr, dtype=np.float32)
        if arr_np.ndim == 4:
            cv_by_ch[arr_np.shape[1]] = arr_np

    diffs: Dict[str, float] = {}
    for ch, name in ((1, "hm_logits"), (4, "box_pred"), (len(TILE_CLASSES), "cls_logits")):
        if ch not in cv_by_ch:
            raise RuntimeError(
                f"ONNX detector missing output for channel={ch}; got {[np.asarray(x).shape for x in cv_outs]}"
            )
        diff = float(np.max(np.abs(pt_outputs[ch] - cv_by_ch[ch])))
        if diff >= tol:
            raise AssertionError(
                f"Detector ONNX vs PyTorch parity failed on {name}: max_abs_diff={diff:.6f} >= {tol}"
            )
        diffs[name] = diff
    return diffs


def export_locator_onnx(
    model,
    onnx_path: Path,
    *,
    tol: float = 1e-3,
) -> Dict[str, float]:
    """Export MahjongLocatorCNN to static (1,3,640,640) opset-13 ONNX and verify cv2.dnn parity."""
    import torch

    export_model = model.cpu().eval()
    dummy = torch.randn(1, 3, LOCATOR_INPUT_SIZE, LOCATOR_INPUT_SIZE, dtype=torch.float32)

    export_kwargs: Dict[str, Any] = {
        "opset_version": 13,
        "input_names": ["input"],
        "output_names": list(LOCATOR_OUTPUT_NAMES),
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(export_model, dummy, str(onnx_path), **export_kwargs)

    rng = np.random.default_rng(67890)
    test_np = rng.uniform(
        -1.0, 1.0, size=(1, 3, LOCATOR_INPUT_SIZE, LOCATOR_INPUT_SIZE)
    ).astype(np.float32)
    with torch.no_grad():
        pt_hm, pt_box = export_model(torch.from_numpy(test_np))
        pt_outputs = {
            1: pt_hm.cpu().numpy().astype(np.float32),
            4: pt_box.cpu().numpy().astype(np.float32),
        }

    net = cv2.dnn.readNetFromONNX(np.frombuffer(onnx_path.read_bytes(), dtype=np.uint8))
    out_names = list(net.getUnconnectedOutLayersNames())
    net.setInput(test_np)
    cv_outs = net.forward(out_names) if out_names else [net.forward()]
    if not isinstance(cv_outs, (list, tuple)):
        cv_outs = [cv_outs]

    cv_by_ch: Dict[int, np.ndarray] = {}
    for arr in cv_outs:
        arr_np = np.asarray(arr, dtype=np.float32)
        if arr_np.ndim == 4:
            cv_by_ch[arr_np.shape[1]] = arr_np

    diffs: Dict[str, float] = {}
    for ch, name in ((1, "hm_logits"), (4, "box_pred")):
        if ch not in cv_by_ch:
            raise RuntimeError(
                f"ONNX locator missing output for channel={ch}; got {[np.asarray(x).shape for x in cv_outs]}"
            )
        diff = float(np.max(np.abs(pt_outputs[ch] - cv_by_ch[ch])))
        if diff >= tol:
            raise AssertionError(
                f"Locator ONNX vs PyTorch parity failed on {name}: max_abs_diff={diff:.6f} >= {tol}"
            )
        diffs[name] = diff
    return diffs


_export_and_verify_locator_onnx = export_locator_onnx


def _train_tile_stage(
    train_samples: Sequence[TileSample],
    val_samples: Sequence[TileSample],
    output_dir: Path,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device,
    num_workers: int,
    export_onnx: bool,
    width_mult: float = DEFAULT_TILE_WIDTH_MULT,
    block_type: str = DEFAULT_TILE_BLOCK_TYPE,
    precision_info: Optional[Dict[str, Any]] = None,
    tpu_compile: str = "auto",
    device_backend: str = "",
) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    arch_info = describe_tile_cnn_architecture(
        num_classes=len(CLASSIFIER_CLASSES),
        width_mult=width_mult,
        block_type=block_type,
        input_size=TILE_INPUT_SIZE,
    )
    resolved_width_mult = float(arch_info["width_mult"])
    resolved_block_type = str(arch_info["block_type"])
    dropout = (
        DEFAULT_TILE_DROPOUT_LIGHTWEIGHT
        if (resolved_block_type == "dwsep" or resolved_width_mult <= 0.5)
        else DEFAULT_TILE_DROPOUT_STANDARD
    )

    resolved_prec = (
        precision_info
        if precision_info is not None
        else _resolve_training_precision(device, "auto", device_backend=device_backend)
    )
    is_tpu = _is_tpu_device(device)
    print(
        f"\n=== Stage 1: Tile Classifier ({len(train_samples)} train, {len(val_samples)} val, "
        f"epochs={epochs}, batch_size={batch_size}, block_type={resolved_block_type}, "
        f"width_mult={resolved_width_mult}, dropout={dropout}, channels={list(arch_info['channels'])}, "
        f"params={arch_info['params']:,}, flops={arch_info['total_flops'] / 1e6:.2f}M, "
        f"device={device}, precision={resolved_prec['effective']}) ==="
    )

    train_ds = build_tile_torch_dataset(
        train_samples,
        augment=True,
        size=TILE_INPUT_SIZE,
        seed=seed,
        cache_images=True,
        precompute_tensors=False,
    )
    # Precompute validation tensors once in RAM (~20 MB for 412 tiles): zero disk I/O & zero worker spawn
    val_ds = build_tile_torch_dataset(
        val_samples,
        augment=False,
        size=TILE_INPUT_SIZE,
        seed=seed,
        cache_images=True,
        precompute_tensors=True,
    )

    pin_mem = device.type == "cuda"
    train_dl_kwargs = _dataloader_kwargs_for_device(device, num_workers, persistent=True, prefetch_factor=4)
    train_drop_last = bool(is_tpu and len(train_ds) >= batch_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=train_drop_last,
        **train_dl_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
        drop_last=False,
    )

    class_weights_np = compute_class_weights(
        train_samples, num_classes=len(CLASSIFIER_CLASSES)
    )
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    use_scaler = bool(resolved_prec["use_scaler"])
    use_amp = bool(resolved_prec["use_amp"])
    amp_dtype = resolved_prec["amp_dtype"]
    scaler = _make_grad_scaler(use_scaler)

    raw_model = create_tile_cnn(
        num_classes=len(CLASSIFIER_CLASSES),
        width_mult=resolved_width_mult,
        dropout=dropout,
        block_type=resolved_block_type,
    ).to(device)
    model, compile_info = _maybe_compile_model_for_tpu(
        raw_model,
        device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        compile_mode=tpu_compile,
        device_backend=device_backend,
    )
    optimizer, optimizer_foreach = _create_adamw_optimizer(
        raw_model.parameters(), lr=lr, weight_decay=1e-4, device=device
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.01
    )

    tpu_opt_meta: Dict[str, Any] = {
        "compile": compile_info,
        "static_shape_drop_last": train_drop_last,
        "static_shape_val_pad": bool(is_tpu),
        "persistent_workers": bool(train_dl_kwargs.get("persistent_workers", False)),
        "prefetch_factor": train_dl_kwargs.get("prefetch_factor"),
        "device_prefetch": bool(is_tpu),
        "val_precomputed_in_ram": True,
        "optimizer_foreach": bool(optimizer_foreach),
    }
    if is_tpu:
        print(
            f"[TPU Opt][Tile] compile={compile_info['enabled']} (backend={compile_info['backend']}), "
            f"drop_last={train_drop_last}, val_pad=True, persistent_workers={tpu_opt_meta['persistent_workers']}, "
            f"prefetch_factor={tpu_opt_meta['prefetch_factor']}, device_prefetch=True, foreach={optimizer_foreach}"
        )

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    ckpt_path = output_dir / "tile_cnn_best.pt"
    history: List[Dict[str, float]] = []

    train_iter_loader = _DevicePrefetchLoader(train_loader, device, non_blocking=pin_mem, max_prefetch=2)
    val_iter_loader = _DevicePrefetchLoader(val_loader, device, non_blocking=pin_mem, max_prefetch=2)

    try:
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            if hasattr(train_ds, "set_epoch"):
                train_ds.set_epoch(epoch)
            model.train()
            tr_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            tr_correct = torch.zeros((), dtype=torch.float32, device=device)
            tr_total = 0
            optimizer_stepped = False
            data_sec = 0.0
            step_sec = 0.0

            t_fetch = time.perf_counter()
            for x_batch, y_batch in train_iter_loader:
                t_step_start = time.perf_counter()
                data_sec += t_step_start - t_fetch

                optimizer.zero_grad(set_to_none=True)

                with _autocast_ctx(device, use_amp, amp_dtype):
                    logits = model(x_batch)
                loss = criterion(logits.float(), y_batch)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    _clip_grad_norm(raw_model.parameters(), 5.0, use_foreach=optimizer_foreach)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale_before:
                        optimizer_stepped = True
                else:
                    loss.backward()
                    _clip_grad_norm(raw_model.parameters(), 5.0, use_foreach=optimizer_foreach)
                    _step_optimizer(optimizer, device)
                    optimizer_stepped = True

                bs = int(y_batch.size(0))
                tr_loss_sum = tr_loss_sum + loss.detach().float() * float(bs)
                tr_correct = tr_correct + (logits.detach().argmax(dim=1) == y_batch).sum().float()
                tr_total += bs

                t_fetch = time.perf_counter()
                step_sec += t_fetch - t_step_start

            if optimizer_stepped:
                scheduler.step()

            model.eval()
            val_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            val_correct = torch.zeros((), dtype=torch.float32, device=device)
            val_total = 0
            with torch.no_grad():
                for x_batch, y_batch in val_iter_loader:
                    valid_bs = int(y_batch.size(0))
                    if is_tpu and valid_bs < batch_size:
                        x_in, _ = _pad_batch_to_static_size(x_batch, batch_size)
                    else:
                        x_in = x_batch
                    with _autocast_ctx(device, use_amp, amp_dtype):
                        logits_raw = model(x_in)
                    logits = _slice_preds(logits_raw, valid_bs) if (is_tpu and valid_bs < batch_size) else logits_raw
                    loss = criterion(logits.float(), y_batch)
                    val_loss_sum = val_loss_sum + loss.detach().float() * float(valid_bs)
                    val_correct = val_correct + (logits.detach().argmax(dim=1) == y_batch).sum().float()
                    val_total += valid_bs
                    if _is_xla_device(device):
                        _xla_sync()

            if _is_xla_device(device):
                _xla_sync()

            tr_loss = float(tr_loss_sum.item()) / max(1, tr_total)
            tr_acc = float(tr_correct.item()) / max(1, tr_total)
            val_loss = float(val_loss_sum.item()) / max(1, val_total)
            val_acc = float(val_correct.item()) / max(1, val_total)
            elapsed = time.perf_counter() - t0
            samples_per_sec = float(tr_total) / max(1e-6, data_sec + step_sec)

            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": tr_loss,
                    "train_acc": tr_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "epoch_sec": round(elapsed, 3),
                    "data_sec": round(data_sec, 3),
                    "step_sec": round(step_sec, 3),
                    "samples_per_sec": round(samples_per_sec, 1),
                }
            )
            print(
                f"[Tile Epoch {epoch:02d}/{epochs:02d}] "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
                f"({elapsed:.1f}s | data={data_sec:.2f}s step={step_sec:.2f}s {samples_per_sec:.0f}/s)"
            )

            improved = (val_acc > best_val_acc) or (
                abs(val_acc - best_val_acc) < 1e-6 and val_loss < best_val_loss
            )
            if improved:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_epoch = epoch
                torch.save(
                    {
                        "model_state_dict": _cpu_state_dict(model),
                        "classes": list(CLASSIFIER_CLASSES),
                        "num_classes": len(CLASSIFIER_CLASSES),
                        "input_size": TILE_INPUT_SIZE,
                        "width_mult": resolved_width_mult,
                        "block_type": resolved_block_type,
                        "dropout": float(dropout),
                        "epoch": epoch,
                        "val_acc": val_acc,
                        "val_loss": val_loss,
                        "precision": resolved_prec["effective"],
                        "from_scratch": True,
                    },
                    ckpt_path,
                )
    finally:
        del train_iter_loader, val_iter_loader, train_loader, val_loader
        if hasattr(train_ds, "close"):
            train_ds.close()
        if hasattr(val_ds, "close"):
            val_ds.close()

    onnx_max_diff: Optional[float] = None
    onnx_path: Optional[Path] = None
    onnx_size_bytes: Optional[int] = None
    if export_onnx:
        best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_width_mult = (
            float(best_ckpt.get("width_mult", LEGACY_TILE_WIDTH_MULT))
            if isinstance(best_ckpt, dict)
            else LEGACY_TILE_WIDTH_MULT
        )
        ckpt_block_type = (
            str(best_ckpt.get("block_type", LEGACY_TILE_BLOCK_TYPE))
            if isinstance(best_ckpt, dict)
            else LEGACY_TILE_BLOCK_TYPE
        )
        ckpt_dropout = (
            float(best_ckpt.get("dropout", dropout))
            if isinstance(best_ckpt, dict) and best_ckpt.get("dropout") is not None
            else float(dropout)
        )
        export_model = create_tile_cnn(
            num_classes=len(CLASSIFIER_CLASSES),
            width_mult=ckpt_width_mult,
            dropout=ckpt_dropout,
            block_type=ckpt_block_type,
        )
        export_model.load_state_dict(best_ckpt["model_state_dict"])
        onnx_path = output_dir / "tile_cnn.onnx"
        onnx_max_diff = _export_and_verify_tile_onnx(export_model, onnx_path)
        onnx_size_bytes = onnx_path.stat().st_size if onnx_path.is_file() else None
        size_mb = (onnx_size_bytes / (1024 * 1024)) if onnx_size_bytes is not None else 0.0
        print(
            f"Exported & verified tile ONNX: {onnx_path} "
            f"({size_mb:.2f} MB, OpenCV DNN max_abs_diff={onnx_max_diff:.6e} < 1e-3)"
        )

    return {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "width_mult": resolved_width_mult,
        "block_type": resolved_block_type,
        "dropout": float(dropout),
        "architecture": arch_info,
        "checkpoint": str(ckpt_path),
        "onnx": str(onnx_path) if onnx_path else None,
        "onnx_size_bytes": onnx_size_bytes,
        "onnx_max_abs_diff": onnx_max_diff,
        "tpu_optimization": tpu_opt_meta,
        "history": history,
    }


def _train_detector_stage(
    train_samples: Sequence[TableSample],
    val_samples: Sequence[TableSample],
    output_dir: Path,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device,
    num_workers: int,
    export_onnx: bool,
    precision_info: Optional[Dict[str, Any]] = None,
    tpu_compile: str = "auto",
    device_backend: str = "",
) -> Dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    if not train_samples:
        raise ValueError("Board detector stage requires at least 1 training table sample.")

    resolved_prec = (
        precision_info
        if precision_info is not None
        else _resolve_training_precision(device, "auto", device_backend=device_backend)
    )
    is_tpu = _is_tpu_device(device)
    print(
        f"\n=== Stage 2: Board Detector ({len(train_samples)} train tables, "
        f"{len(val_samples)} val tables, epochs={epochs}, batch_size={batch_size}, "
        f"device={device}, precision={resolved_prec['effective']}) ==="
    )

    pin_mem = device.type == "cuda"
    train_workers = min(num_workers, max(1, len(train_samples))) if num_workers > 0 else 0
    train_dl_kwargs = _dataloader_kwargs_for_device(device, train_workers, persistent=True, prefetch_factor=4)
    val_precompute = len(val_samples) <= 64
    val_workers = 0 if val_precompute else (min(num_workers, 2) if num_workers > 0 else 0)
    val_dl_kwargs = _dataloader_kwargs_for_device(device, val_workers, persistent=True, prefetch_factor=2)

    train_ds = build_table_board_torch_dataset(
        train_samples,
        class_agnostic=False,
        augment=True,
        img_size=DETECTOR_INPUT_SIZE,
        stride=DETECTOR_STRIDE,
        seed=seed,
        cache_images=(len(train_samples) <= 256),
        precompute_tensors=False,
    )
    train_drop_last = bool(is_tpu and len(train_ds) >= batch_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=train_workers,
        pin_memory=pin_mem,
        drop_last=train_drop_last,
        **train_dl_kwargs,
    )
    val_ds = build_table_board_torch_dataset(
        val_samples,
        class_agnostic=False,
        augment=False,
        img_size=DETECTOR_INPUT_SIZE,
        stride=DETECTOR_STRIDE,
        seed=seed + 99999,
        cache_images=(len(val_samples) <= 256),
        precompute_tensors=val_precompute,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=pin_mem,
        drop_last=False,
        **val_dl_kwargs,
    )

    use_scaler = bool(resolved_prec["use_scaler"])
    use_amp = bool(resolved_prec["use_amp"])
    amp_dtype = resolved_prec["amp_dtype"]
    scaler = _make_grad_scaler(use_scaler)

    raw_model = create_detector_cnn(num_classes=len(TILE_CLASSES), base_channels=32).to(device)
    model, compile_info = _maybe_compile_model_for_tpu(
        raw_model,
        device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        compile_mode=tpu_compile,
        device_backend=device_backend,
    )
    criterion = create_detector_loss().to(device)
    optimizer, optimizer_foreach = _create_adamw_optimizer(
        raw_model.parameters(), lr=lr, weight_decay=1e-4, device=device
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.01
    )

    tpu_opt_meta: Dict[str, Any] = {
        "compile": compile_info,
        "static_shape_drop_last": train_drop_last,
        "static_shape_val_pad": bool(is_tpu),
        "persistent_workers": bool(train_dl_kwargs.get("persistent_workers", False)),
        "prefetch_factor": train_dl_kwargs.get("prefetch_factor"),
        "device_prefetch": bool(is_tpu),
        "val_precomputed_in_ram": bool(val_precompute),
        "optimizer_foreach": bool(optimizer_foreach),
    }
    if is_tpu:
        print(
            f"[TPU Opt][Detector] compile={compile_info['enabled']} (backend={compile_info['backend']}), "
            f"drop_last={train_drop_last}, val_pad=True, persistent_workers={tpu_opt_meta['persistent_workers']}, "
            f"prefetch_factor={tpu_opt_meta['prefetch_factor']}, device_prefetch=True, foreach={optimizer_foreach}"
        )

    best_val_loss = float("inf")
    best_epoch = 0
    ckpt_path = output_dir / "board_detector_best.pt"
    history: List[Dict[str, float]] = []

    train_iter_loader = _DevicePrefetchLoader(train_loader, device, non_blocking=pin_mem, max_prefetch=2)
    val_iter_loader = _DevicePrefetchLoader(val_loader, device, non_blocking=pin_mem, max_prefetch=2)

    try:
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            if hasattr(train_ds, "set_epoch"):
                train_ds.set_epoch(epoch)

            model.train()
            tr_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            tr_hm_sum = torch.zeros((), dtype=torch.float32, device=device)
            tr_box_sum = torch.zeros((), dtype=torch.float32, device=device)
            tr_cls_sum = torch.zeros((), dtype=torch.float32, device=device)
            tr_total = 0
            optimizer_stepped = False
            data_sec = 0.0
            step_sec = 0.0

            t_fetch = time.perf_counter()
            for x_batch, targets_dev in train_iter_loader:
                t_step_start = time.perf_counter()
                data_sec += t_step_start - t_fetch

                optimizer.zero_grad(set_to_none=True)

                with _autocast_ctx(device, use_amp, amp_dtype):
                    preds = model(x_batch)
                loss, loss_parts = criterion.compute_loss_components(preds, targets_dev)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    _clip_grad_norm(raw_model.parameters(), 5.0, use_foreach=optimizer_foreach)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale_before:
                        optimizer_stepped = True
                else:
                    loss.backward()
                    _clip_grad_norm(raw_model.parameters(), 5.0, use_foreach=optimizer_foreach)
                    _step_optimizer(optimizer, device)
                    optimizer_stepped = True

                bs = int(x_batch.size(0))
                tr_loss_sum = tr_loss_sum + loss.detach().float() * float(bs)
                tr_hm_sum = tr_hm_sum + loss_parts["hm_loss"].detach().float() * float(bs)
                tr_box_sum = tr_box_sum + loss_parts["box_loss"].detach().float() * float(bs)
                tr_cls_sum = tr_cls_sum + loss_parts["cls_loss"].detach().float() * float(bs)
                tr_total += bs

                t_fetch = time.perf_counter()
                step_sec += t_fetch - t_step_start

            if optimizer_stepped:
                scheduler.step()

            model.eval()
            val_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            val_hm_sum = torch.zeros((), dtype=torch.float32, device=device)
            val_box_sum = torch.zeros((), dtype=torch.float32, device=device)
            val_cls_sum = torch.zeros((), dtype=torch.float32, device=device)
            val_total = 0
            with torch.no_grad():
                for x_batch, targets_dev in val_iter_loader:
                    valid_bs = int(x_batch.size(0))
                    if is_tpu and valid_bs < batch_size:
                        x_in, _ = _pad_batch_to_static_size(x_batch, batch_size)
                    else:
                        x_in = x_batch
                    with _autocast_ctx(device, use_amp, amp_dtype):
                        preds_raw = model(x_in)
                    preds = _slice_preds(preds_raw, valid_bs) if (is_tpu and valid_bs < batch_size) else preds_raw
                    loss, loss_parts = criterion.compute_loss_components(preds, targets_dev)
                    val_loss_sum = val_loss_sum + loss.detach().float() * float(valid_bs)
                    val_hm_sum = val_hm_sum + loss_parts["hm_loss"].detach().float() * float(valid_bs)
                    val_box_sum = val_box_sum + loss_parts["box_loss"].detach().float() * float(valid_bs)
                    val_cls_sum = val_cls_sum + loss_parts["cls_loss"].detach().float() * float(valid_bs)
                    val_total += valid_bs
                    if _is_xla_device(device):
                        _xla_sync()

            if _is_xla_device(device):
                _xla_sync()

            tr_loss = float(tr_loss_sum.item()) / max(1, tr_total)
            val_loss = float(val_loss_sum.item()) / max(1, val_total)
            val_hm = float(val_hm_sum.item()) / max(1, val_total)
            val_box = float(val_box_sum.item()) / max(1, val_total)
            val_cls = float(val_cls_sum.item()) / max(1, val_total)
            elapsed = time.perf_counter() - t0
            samples_per_sec = float(tr_total) / max(1e-6, data_sec + step_sec)

            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": tr_loss,
                    "train_hm_loss": float(tr_hm_sum.item()) / max(1, tr_total),
                    "train_box_loss": float(tr_box_sum.item()) / max(1, tr_total),
                    "train_cls_loss": float(tr_cls_sum.item()) / max(1, tr_total),
                    "val_loss": val_loss,
                    "val_hm_loss": val_hm,
                    "val_box_loss": val_box,
                    "val_cls_loss": val_cls,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "epoch_sec": round(elapsed, 3),
                    "data_sec": round(data_sec, 3),
                    "step_sec": round(step_sec, 3),
                    "samples_per_sec": round(samples_per_sec, 1),
                }
            )
            print(
                f"[Detector Epoch {epoch:02d}/{epochs:02d}] "
                f"train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} "
                f"(hm={val_hm:.3f}, box={val_box:.3f}, cls={val_cls:.3f}) "
                f"({elapsed:.1f}s | data={data_sec:.2f}s step={step_sec:.2f}s {samples_per_sec:.1f}/s)"
            )

            eval_loss = val_loss if val_total > 0 else tr_loss
            if eval_loss < best_val_loss:
                best_val_loss = eval_loss
                best_epoch = epoch
                torch.save(
                    {
                        "model_state_dict": _cpu_state_dict(model),
                        "tile_classes": list(TILE_CLASSES),
                        "num_classes": len(TILE_CLASSES),
                        "base_channels": 32,
                        "input_size": DETECTOR_INPUT_SIZE,
                        "stride": DETECTOR_STRIDE,
                        "epoch": epoch,
                        "val_loss": eval_loss,
                        "precision": resolved_prec["effective"],
                        "from_scratch": True,
                    },
                    ckpt_path,
                )
    finally:
        del train_iter_loader, val_iter_loader, train_loader, val_loader
        if hasattr(train_ds, "close"):
            train_ds.close()
        if hasattr(val_ds, "close"):
            val_ds.close()

    onnx_diffs: Optional[Dict[str, float]] = None
    onnx_path: Optional[Path] = None
    if export_onnx:
        best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        export_model = create_detector_cnn(
            num_classes=len(TILE_CLASSES), base_channels=32
        )
        export_model.load_state_dict(best_ckpt["model_state_dict"])
        onnx_path = output_dir / "board_detector.onnx"
        onnx_diffs = _export_and_verify_detector_onnx(export_model, onnx_path)
        print(
            f"Exported & verified detector ONNX: {onnx_path} "
            f"(OpenCV DNN max_abs_diff={onnx_diffs})"
        )

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "checkpoint": str(ckpt_path),
        "onnx": str(onnx_path) if onnx_path else None,
        "onnx_max_abs_diff": onnx_diffs,
        "tpu_optimization": tpu_opt_meta,
        "history": history,
    }


def train_tile_locator(
    train_samples: Sequence[TableSample],
    val_samples: Sequence[TableSample],
    output_dir: Path,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device,
    num_workers: int,
    export_onnx: bool,
    precision_info: Optional[Dict[str, Any]] = None,
    tpu_compile: str = "auto",
    device_backend: str = "",
) -> Dict[str, Any]:
    """Train the class-agnostic 640x640 MahjongLocatorCNN from scratch and optionally export ONNX."""
    import torch
    from torch.utils.data import DataLoader

    if not train_samples:
        raise ValueError("Tile locator stage requires at least 1 training table sample.")

    resolved_prec = (
        precision_info
        if precision_info is not None
        else _resolve_training_precision(device, "auto", device_backend=device_backend)
    )
    is_tpu = _is_tpu_device(device)
    print(
        f"\n=== Stage 3: Tile Locator ({len(train_samples)} train tables, "
        f"{len(val_samples)} val tables, epochs={epochs}, batch_size={batch_size}, "
        f"device={device}, precision={resolved_prec['effective']}) ==="
    )

    pin_mem = device.type == "cuda"
    train_workers = min(num_workers, max(1, len(train_samples))) if num_workers > 0 else 0
    train_dl_kwargs = _dataloader_kwargs_for_device(device, train_workers, persistent=True, prefetch_factor=4)
    val_precompute = len(val_samples) <= 64
    val_workers = 0 if val_precompute else (min(num_workers, 2) if num_workers > 0 else 0)
    val_dl_kwargs = _dataloader_kwargs_for_device(device, val_workers, persistent=True, prefetch_factor=2)

    train_ds = build_table_board_torch_dataset(
        train_samples,
        class_agnostic=True,
        augment=True,
        img_size=LOCATOR_INPUT_SIZE,
        stride=LOCATOR_STRIDE,
        seed=seed,
        cache_images=(len(train_samples) <= 256),
        precompute_tensors=False,
    )
    train_drop_last = bool(is_tpu and len(train_ds) >= batch_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=train_workers,
        pin_memory=pin_mem,
        drop_last=train_drop_last,
        **train_dl_kwargs,
    )
    val_ds = build_table_board_torch_dataset(
        val_samples,
        class_agnostic=True,
        augment=False,
        img_size=LOCATOR_INPUT_SIZE,
        stride=LOCATOR_STRIDE,
        seed=seed + 99999,
        cache_images=(len(val_samples) <= 256),
        precompute_tensors=val_precompute,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=pin_mem,
        drop_last=False,
        **val_dl_kwargs,
    )

    use_scaler = bool(resolved_prec["use_scaler"])
    use_amp = bool(resolved_prec["use_amp"])
    amp_dtype = resolved_prec["amp_dtype"]
    scaler = _make_grad_scaler(use_scaler)

    raw_model = create_locator_cnn(
        base_channels=LOCATOR_BASE_CHANNELS,
        fpn_channels=LOCATOR_FPN_CHANNELS,
    ).to(device)
    model, compile_info = _maybe_compile_model_for_tpu(
        raw_model,
        device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        compile_mode=tpu_compile,
        device_backend=device_backend,
    )
    criterion = create_locator_loss().to(device)
    optimizer, optimizer_foreach = _create_adamw_optimizer(
        raw_model.parameters(), lr=lr, weight_decay=1e-4, device=device
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.01
    )

    tpu_opt_meta: Dict[str, Any] = {
        "compile": compile_info,
        "static_shape_drop_last": train_drop_last,
        "static_shape_val_pad": bool(is_tpu),
        "persistent_workers": bool(train_dl_kwargs.get("persistent_workers", False)),
        "prefetch_factor": train_dl_kwargs.get("prefetch_factor"),
        "device_prefetch": bool(is_tpu),
        "val_precomputed_in_ram": bool(val_precompute),
        "optimizer_foreach": bool(optimizer_foreach),
    }
    if is_tpu:
        print(
            f"[TPU Opt][Locator] compile={compile_info['enabled']} (backend={compile_info['backend']}), "
            f"drop_last={train_drop_last}, val_pad=True, persistent_workers={tpu_opt_meta['persistent_workers']}, "
            f"prefetch_factor={tpu_opt_meta['prefetch_factor']}, device_prefetch=True, foreach={optimizer_foreach}"
        )

    best_val_loss = float("inf")
    best_epoch = 0
    ckpt_path = output_dir / "tile_locator_best.pt"
    history: List[Dict[str, float]] = []

    train_iter_loader = _DevicePrefetchLoader(train_loader, device, non_blocking=pin_mem, max_prefetch=2)
    val_iter_loader = _DevicePrefetchLoader(val_loader, device, non_blocking=pin_mem, max_prefetch=2)

    try:
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            if hasattr(train_ds, "set_epoch"):
                train_ds.set_epoch(epoch)

            model.train()
            tr_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            tr_hm_sum = torch.zeros((), dtype=torch.float32, device=device)
            tr_box_sum = torch.zeros((), dtype=torch.float32, device=device)
            tr_total = 0
            optimizer_stepped = False
            data_sec = 0.0
            step_sec = 0.0

            t_fetch = time.perf_counter()
            for x_batch, targets_dev in train_iter_loader:
                t_step_start = time.perf_counter()
                data_sec += t_step_start - t_fetch

                optimizer.zero_grad(set_to_none=True)

                with _autocast_ctx(device, use_amp, amp_dtype):
                    preds = model(x_batch)
                loss, loss_parts = criterion.compute_loss_components(preds, targets_dev)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    _clip_grad_norm(raw_model.parameters(), 5.0, use_foreach=optimizer_foreach)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale_before:
                        optimizer_stepped = True
                else:
                    loss.backward()
                    _clip_grad_norm(raw_model.parameters(), 5.0, use_foreach=optimizer_foreach)
                    _step_optimizer(optimizer, device)
                    optimizer_stepped = True

                bs = int(x_batch.size(0))
                tr_loss_sum = tr_loss_sum + loss.detach().float() * float(bs)
                tr_hm_sum = tr_hm_sum + loss_parts["hm_loss"].detach().float() * float(bs)
                tr_box_sum = tr_box_sum + loss_parts["box_loss"].detach().float() * float(bs)
                tr_total += bs

                t_fetch = time.perf_counter()
                step_sec += t_fetch - t_step_start

            if optimizer_stepped:
                scheduler.step()

            model.eval()
            val_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            val_hm_sum = torch.zeros((), dtype=torch.float32, device=device)
            val_box_sum = torch.zeros((), dtype=torch.float32, device=device)
            val_total = 0
            with torch.no_grad():
                for x_batch, targets_dev in val_iter_loader:
                    valid_bs = int(x_batch.size(0))
                    if is_tpu and valid_bs < batch_size:
                        x_in, _ = _pad_batch_to_static_size(x_batch, batch_size)
                    else:
                        x_in = x_batch
                    with _autocast_ctx(device, use_amp, amp_dtype):
                        preds_raw = model(x_in)
                    preds = _slice_preds(preds_raw, valid_bs) if (is_tpu and valid_bs < batch_size) else preds_raw
                    loss, loss_parts = criterion.compute_loss_components(preds, targets_dev)
                    val_loss_sum = val_loss_sum + loss.detach().float() * float(valid_bs)
                    val_hm_sum = val_hm_sum + loss_parts["hm_loss"].detach().float() * float(valid_bs)
                    val_box_sum = val_box_sum + loss_parts["box_loss"].detach().float() * float(valid_bs)
                    val_total += valid_bs
                    if _is_xla_device(device):
                        _xla_sync()

            if _is_xla_device(device):
                _xla_sync()

            tr_loss = float(tr_loss_sum.item()) / max(1, tr_total)
            val_loss = float(val_loss_sum.item()) / max(1, val_total)
            val_hm = float(val_hm_sum.item()) / max(1, val_total)
            val_box = float(val_box_sum.item()) / max(1, val_total)
            elapsed = time.perf_counter() - t0
            samples_per_sec = float(tr_total) / max(1e-6, data_sec + step_sec)

            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": tr_loss,
                    "train_hm_loss": float(tr_hm_sum.item()) / max(1, tr_total),
                    "train_box_loss": float(tr_box_sum.item()) / max(1, tr_total),
                    "val_loss": val_loss,
                    "val_hm_loss": val_hm,
                    "val_box_loss": val_box,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "epoch_sec": round(elapsed, 3),
                    "data_sec": round(data_sec, 3),
                    "step_sec": round(step_sec, 3),
                    "samples_per_sec": round(samples_per_sec, 1),
                }
            )
            print(
                f"[Locator Epoch {epoch:02d}/{epochs:02d}] "
                f"train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} "
                f"(hm={val_hm:.3f}, box={val_box:.3f}) "
                f"({elapsed:.1f}s | data={data_sec:.2f}s step={step_sec:.2f}s {samples_per_sec:.1f}/s)"
            )

            eval_loss = val_loss if val_total > 0 else tr_loss
            if eval_loss < best_val_loss:
                best_val_loss = eval_loss
                best_epoch = epoch
                torch.save(
                    {
                        "model_state_dict": _cpu_state_dict(model),
                        "model_type": "tile_locator",
                        "base_channels": LOCATOR_BASE_CHANNELS,
                        "fpn_channels": LOCATOR_FPN_CHANNELS,
                        "input_size": LOCATOR_INPUT_SIZE,
                        "stride": LOCATOR_STRIDE,
                        "output_names": list(LOCATOR_OUTPUT_NAMES),
                        "epoch": epoch,
                        "val_loss": eval_loss,
                        "precision": resolved_prec["effective"],
                        "from_scratch": True,
                    },
                    ckpt_path,
                )
    finally:
        del train_iter_loader, val_iter_loader, train_loader, val_loader
        if hasattr(train_ds, "close"):
            train_ds.close()
        if hasattr(val_ds, "close"):
            val_ds.close()

    onnx_diffs: Optional[Dict[str, float]] = None
    onnx_path: Optional[Path] = None
    if export_onnx:
        best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        export_model = create_locator_cnn(
            base_channels=int(best_ckpt.get("base_channels", LOCATOR_BASE_CHANNELS)),
            fpn_channels=int(best_ckpt.get("fpn_channels", LOCATOR_FPN_CHANNELS)),
        )
        export_model.load_state_dict(best_ckpt["model_state_dict"])
        onnx_path = output_dir / "tile_locator.onnx"
        onnx_diffs = export_locator_onnx(export_model, onnx_path)
        print(
            f"Exported & verified locator ONNX: {onnx_path} "
            f"(OpenCV DNN max_abs_diff={onnx_diffs})"
        )

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "checkpoint": str(ckpt_path),
        "onnx": str(onnx_path) if onnx_path else None,
        "onnx_max_abs_diff": onnx_diffs,
        "tpu_optimization": tpu_opt_meta,
        "history": history,
    }


_train_locator_stage = train_tile_locator


def _plot_training_curves(
    output_dir: Path,
    tile_res: Optional[Dict[str, Any]],
    det_res: Optional[Dict[str, Any]],
    locator_res: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping training_curves.png (matplotlib unavailable: {exc})")
        return None

    ncols = (
        int(tile_res is not None) * 2
        + int(det_res is not None)
        + int(locator_res is not None)
    )
    if ncols == 0:
        return None

    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))
    if ncols == 1:
        axes = [axes]
    idx = 0

    if tile_res is not None:
        hist = tile_res["history"]
        ep = [h["epoch"] for h in hist]
        ax1 = axes[idx]
        idx += 1
        ax1.plot(ep, [h["train_loss"] for h in hist], label="train_loss")
        ax1.plot(ep, [h["val_loss"] for h in hist], label="val_loss")
        ax1.set_title("Tile CNN Loss")
        ax1.set_xlabel("Epoch")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2 = axes[idx]
        idx += 1
        ax2.plot(ep, [h["train_acc"] for h in hist], label="train_acc")
        ax2.plot(ep, [h["val_acc"] for h in hist], label="val_acc")
        ax2.set_title("Tile CNN Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylim(0.0, 1.05)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    if det_res is not None:
        hist = det_res["history"]
        ep = [h["epoch"] for h in hist]
        ax3 = axes[idx]
        idx += 1
        ax3.plot(ep, [h["train_loss"] for h in hist], label="train_loss")
        ax3.plot(ep, [h["val_loss"] for h in hist], label="val_loss")
        ax3.set_title("Board Detector Loss")
        ax3.set_xlabel("Epoch")
        ax3.legend()
        ax3.grid(True, alpha=0.3)

    if locator_res is not None:
        hist = locator_res["history"]
        ep = [h["epoch"] for h in hist]
        ax4 = axes[idx]
        idx += 1
        ax4.plot(ep, [h["train_loss"] for h in hist], label="train_loss")
        ax4.plot(ep, [h["val_loss"] for h in hist], label="val_loss")
        ax4.set_title("Tile Locator Loss")
        ax4.set_xlabel("Epoch")
        ax4.legend()
        ax4.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = output_dir / "training_curves.png"
    fig.savefig(str(out_path), dpi=140)
    plt.close(fig)
    return out_path


def _annotate_locator_boxes(img_bgr: np.ndarray, boxes: Sequence[Any]) -> np.ndarray:
    """Draw raw LocatorBox bounding boxes and score banner onto a copy of img_bgr."""
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    for box in boxes:
        if hasattr(box, "x1"):
            x1, y1, x2, y2 = float(box.x1), float(box.y1), float(box.x2), float(box.y2)
            score = float(getattr(box, "score", 0.0))
        elif hasattr(box, "bbox_xyxy"):
            x1, y1, x2, y2 = [float(v) for v in box.bbox_xyxy]
            score = float(getattr(box, "detector_score", getattr(box, "score", 0.0)))
        else:
            continue
        ix1 = max(0, min(w - 1, int(round(x1))))
        iy1 = max(0, min(h - 1, int(round(y1))))
        ix2 = max(0, min(w - 1, int(round(x2))))
        iy2 = max(0, min(h - 1, int(round(y2))))
        cv2.rectangle(vis, (ix1, iy1), (ix2, iy2), (60, 220, 255), 2)
        cv2.putText(
            vis,
            f"{score:.2f}",
            (ix1 + 2, max(12, iy1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (60, 220, 255),
            1,
            cv2.LINE_AA,
        )
    banner = f"Located {len(boxes)} tiles"
    (bw, bh), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
    cv2.rectangle(vis, (10, 10), (min(w - 10, 32 + bw), 22 + bh + 10), (20, 20, 20), -1)
    cv2.putText(
        vis,
        banner,
        (20, 16 + bh),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (60, 220, 255),
        2,
        cv2.LINE_AA,
    )
    return vis


def _run_sample_screenshot_inference(
    sample_path: Path,
    output_dir: Path,
) -> Dict[str, Optional[str]]:
    outputs: Dict[str, Optional[str]] = {
        "sample_annotated_detector": None,
        "sample_annotated_locator": None,
        "sample_annotated_hybrid": None,
    }
    try:
        from vision_training.infer_screenshot import (
            BoardDetectorBackend,
            TileCnnBackend,
            annotate_detections_on_image,
        )
    except ImportError as exc:
        print(f"Skipping sample screenshot inference (inference backend unavailable: {exc})")
        return outputs

    try:
        from vision_training.infer_screenshot import TileLocatorBackend
    except ImportError:
        try:
            from mahjongsoul_advisor import TileLocatorBackend
        except Exception:
            TileLocatorBackend = None

    if not sample_path.exists():
        print(f"Sample screenshot not found, skipping visual check: {sample_path}")
        return outputs

    img_bgr = read_image_bgr(sample_path)

    det_onnx = output_dir / "board_detector.onnx"
    det_pt = output_dir / "board_detector_best.pt"
    det_model = det_onnx if det_onnx.exists() else (det_pt if det_pt.exists() else None)

    loc_onnx = output_dir / "tile_locator.onnx"
    loc_pt = output_dir / "tile_locator_best.pt"
    loc_model = loc_onnx if loc_onnx.exists() else (loc_pt if loc_pt.exists() else None)

    tile_onnx = output_dir / "tile_cnn.onnx"
    tile_pt = output_dir / "tile_cnn_best.pt"
    tile_model = tile_onnx if tile_onnx.exists() else (tile_pt if tile_pt.exists() else None)

    if det_model is not None:
        try:
            detector = BoardDetectorBackend(det_model, tile_model)
            detections = detector.detect(img_bgr)
            vis_det = annotate_detections_on_image(img_bgr, detections)
            out_det = output_dir / "sample_annotated_detector.png"
            write_image_png(out_det, vis_det)
            outputs["sample_annotated_detector"] = str(out_det)
            print(f"Saved sample detector annotation ({len(detections)} tiles): {out_det}")
        except Exception as exc:
            print(f"Skipping sample_annotated_detector.png: {exc}")

    if loc_model is not None:
        if TileLocatorBackend is None:
            print("Skipping sample_annotated_locator.png: TileLocatorBackend unavailable")
        else:
            try:
                loc_backend = TileLocatorBackend(loc_model, tile_model)
                out_loc = output_dir / "sample_annotated_locator.png"
                if tile_model is not None:
                    loc_dets = loc_backend.detect(img_bgr)
                    vis_loc = annotate_detections_on_image(img_bgr, loc_dets)
                    write_image_png(out_loc, vis_loc)
                    outputs["sample_annotated_locator"] = str(out_loc)
                    print(f"Saved sample locator+classifier annotation ({len(loc_dets)} tiles): {out_loc}")
                else:
                    loc_boxes = loc_backend.locate(img_bgr)
                    vis_loc = _annotate_locator_boxes(img_bgr, loc_boxes)
                    write_image_png(out_loc, vis_loc)
                    outputs["sample_annotated_locator"] = str(out_loc)
                    print(f"Saved sample locator box annotation ({len(loc_boxes)} boxes): {out_loc}")
            except Exception as exc:
                print(f"Skipping sample_annotated_locator.png: {exc}")

    if tile_model is not None:
        try:
            import mahjongsoul_advisor as advisor

            clf = TileCnnBackend(tile_model)
            result = advisor.analyze_mahjong_image(img_bgr, classifier=clf)
            out_hyb = output_dir / "sample_annotated_hybrid.png"
            advisor.save_debug_visualization(img_bgr, result, out_hyb)
            outputs["sample_annotated_hybrid"] = str(out_hyb)
            print(f"Saved sample hybrid annotation: {out_hyb}")
        except Exception as exc:
            print(f"Skipping sample_annotated_hybrid.png: {exc}")

    return outputs


ALL_TRAINING_PARAMS: Tuple[str, ...] = ALLOWED_CONFIG_KEYS


def validate_training_params(
    params: Dict[str, Any],
    *,
    stage: str,
    check_required: bool = True,
) -> Dict[str, Any]:
    """Validate training parameter keys, types, ranges, and required completeness."""
    return validate_training_config(
        params,
        stage=stage,
        check_required=check_required,
    )


def _resolve_config_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    cwd_candidate = (Path.cwd() / candidate).resolve()
    if cwd_candidate.is_file():
        return cwd_candidate
    repo_candidate = (_REPO_ROOT / candidate).resolve()
    if repo_candidate.is_file():
        return repo_candidate
    return cwd_candidate


def _resolve_data_dir(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    vision_candidate = Path(__file__).resolve().parent / candidate
    if vision_candidate.is_dir():
        return vision_candidate
    repo_candidate = _REPO_ROOT / candidate
    if repo_candidate.is_dir():
        return repo_candidate
    return candidate


def load_training_config(config_path: Path) -> Dict[str, Any]:
    """Load and validate a JSON training parameter config file (without enforcing required keys yet)."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Training config file not found: {config_path}")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in training config '{config_path}': {exc}") from exc
    return validate_training_config(
        raw,
        stage="all",
        check_required=False,
        source_label=str(config_path),
    )


def resolve_training_params(args: argparse.Namespace) -> Tuple[Dict[str, Any], Optional[Path]]:
    """Merge optional JSON config file with CLI overrides and enforce all required training parameters."""
    parse_training_stages(args.stage)
    merged: Dict[str, Any] = {}
    resolved_config_path: Optional[Path] = None
    if args.config:
        resolved_config_path = _resolve_config_path(args.config)
        merged.update(load_training_config(resolved_config_path))

    for key in ALLOWED_CONFIG_KEYS:
        cli_val = getattr(args, key, None)
        if cli_val is not None:
            merged[key] = cli_val

    validated = validate_training_config(merged, stage=args.stage, check_required=True)
    return validated, resolved_config_path


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train Mahjong Soul Tile, Board Detector & Tile Locator CNNs strictly from scratch. "
            "Training hyperparameters have no built-in defaults and must be supplied via --config and/or CLI flags."
        )
    )
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Path to JSON training parameter config file "
            "(e.g. vision_training/configs/gpu_100epochs.json or vision_training/configs/tpu_100epochs.json). "
            "Explicit CLI arguments override values from this file."
        ),
    )
    parser.add_argument(
        "--stage",
        default="all",
        help=(
            "Training stage(s) to run: 'all' (default: tile,detector,locator), "
            "'tile', 'detector', 'locator', or a comma-separated subset like 'tile,locator'."
        ),
    )
    parser.add_argument(
        "--data-dir",
        default="data_set",
        help=(
            f"Dataset root directory containing '{TILE_DATASET_SUBDIR}/' (for tile) and "
            f"'{TABLE_DATASET_SUBDIR}/' (for detector/locator) subdirectories "
            "(default: data_set; do not pass data_set/tile)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="vision_training/outputs",
        help="Directory for checkpoints, ONNX models, curves, and summary JSON.",
    )
    parser.add_argument(
        "--sample-screenshot",
        default=None,
        help="Optional screenshot path to run post-training inference & annotation.",
    )
    parser.add_argument("--epochs-tile", type=int, default=None, help="Tile CNN epochs (overrides config).")
    parser.add_argument("--epochs-detector", type=int, default=None, help="Detector epochs (overrides config).")
    parser.add_argument("--epochs-locator", type=int, default=None, help="Locator epochs (overrides config).")
    parser.add_argument("--batch-size", type=int, default=None, help="Tile classifier batch size (overrides config).")
    parser.add_argument(
        "--detector-batch-size",
        type=int,
        default=None,
        help="Detector batch size (overrides config).",
    )
    parser.add_argument(
        "--locator-batch-size",
        type=int,
        default=None,
        help="Locator batch size (overrides config).",
    )
    parser.add_argument(
        "--tile-width-mult",
        "--width-mult",
        dest="tile_width_mult",
        type=float,
        default=None,
        help=(
            "Tile CNN channel width multiplier (> 0, overrides config; "
            f"default when omitted: {DEFAULT_TILE_WIDTH_MULT})."
        ),
    )
    parser.add_argument(
        "--tile-block-type",
        dest="tile_block_type",
        choices=VALID_TILE_BLOCK_TYPES,
        default=None,
        help=(
            "Tile CNN residual block type ('dwsep' or 'standard', overrides config; "
            f"default when omitted: {DEFAULT_TILE_BLOCK_TYPE})."
        ),
    )
    parser.add_argument("--lr", type=float, default=None, help="Initial AdamW learning rate (overrides config).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (overrides config).")
    parser.add_argument("--device", default=None, help="Compute device ('auto', 'cuda', 'tpu', 'xla', 'cpu'; overrides config).")
    parser.add_argument(
        "--precision",
        default=None,
        help=(
            "Training numeric precision ('auto', 'bf16', 'fp16', 'fp32'; overrides config). "
            "Unsupported device/precision combinations fail fast without silent fallback."
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker count (overrides config).",
    )
    onnx_group = parser.add_mutually_exclusive_group()
    onnx_group.add_argument(
        "--export-onnx",
        dest="export_onnx",
        action="store_true",
        default=None,
        help="Enable ONNX export and OpenCV DNN parity check (overrides config).",
    )
    onnx_group.add_argument(
        "--no-onnx",
        dest="export_onnx",
        action="store_false",
        default=None,
        help="Skip ONNX export and OpenCV DNN parity check (overrides config).",
    )
    parser.add_argument(
        "--tpu-compile",
        choices=VALID_TPU_COMPILE_MODES,
        default="auto",
        help=(
            "TPU torch.compile mode ('auto', 'on', 'off'; default: 'auto'). "
            "'on' requires a verified fusing compiler backend and fails fast without silent fallback."
        ),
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

    try:
        selected_stages = parse_training_stages(args.stage)
        normalized_stage = format_training_stages(selected_stages)
        training_params, resolved_config_path = resolve_training_params(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    seed = int(training_params["seed"])
    lr = float(training_params["lr"])
    device_name = str(training_params["device"])
    precision_name = str(training_params["precision"])
    num_workers = int(training_params["num_workers"])
    export_onnx = bool(training_params["export_onnx"])
    tpu_compile_mode = str(getattr(args, "tpu_compile", "auto") or "auto").strip().lower()

    data_dir = _resolve_data_dir(args.data_dir)
    output_dir = Path(args.output_dir)

    try:
        device, device_backend = _resolve_device_with_backend(device_name)
        tpu_cache_dir = _configure_tpu_compilation_cache(device)
        precision_info = _resolve_training_precision(
            device,
            precision_name,
            device_backend=device_backend,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(seed, device=device)
    print(
        f"Using device={device} (backend={device_backend}), "
        f"precision={precision_info['effective']} "
        f"(requested={precision_info['requested']}, "
        f"amp={precision_info['use_amp']}, "
        f"amp_dtype={precision_info['amp_dtype_name'] or 'none'}, "
        f"grad_scaler={precision_info['use_scaler']}, "
        f"reason={precision_info['reason']}), "
        f"tpu_compile={tpu_compile_mode}, "
        f"stages={','.join(selected_stages)}"
    )
    if tpu_cache_dir:
        print(f"TPU persistent compilation cache: {tpu_cache_dir}")

    need_tile = "tile" in selected_stages
    need_table = ("detector" in selected_stages) or ("locator" in selected_stages)

    tile_dir: Optional[Path] = None
    table_dir: Optional[Path] = None
    tile_dataset_summary: Optional[Dict[str, Any]] = None
    table_dataset_summary: Optional[Dict[str, Any]] = None
    tile_train_samples: List[TileSample] = []
    tile_val_samples: List[TileSample] = []
    table_train_samples: List[TableSample] = []
    table_val_samples: List[TableSample] = []

    try:
        if need_tile:
            tile_dir = resolve_tile_dataset_dir(data_dir)
            tile_samples = scan_tile_dataset(tile_dir)
            if not tile_samples:
                print(f"Error: no tile training images found in {tile_dir}", file=sys.stderr)
                return 1
            tile_dataset_summary = summarize_dataset(tile_samples)
            tile_train_samples, tile_val_samples = stratified_tile_split(
                tile_samples, val_ratio=0.15, seed=seed
            )
            print(
                f"Scanned {len(tile_samples)} tile crops from {tile_dir} -> "
                f"train={len(tile_train_samples)}, val={len(tile_val_samples)}"
            )
            scarce = tile_dataset_summary.get("scarce_classes")
            if scarce:
                print(f"Note: scarce tile classes (<20 samples): {scarce}")

        if need_table:
            table_dir = resolve_table_dataset_dir(data_dir)
            table_samples = scan_table_dataset(table_dir)
            if not table_samples:
                print(f"Error: no table training samples found in {table_dir}", file=sys.stderr)
                return 1
            table_dataset_summary = summarize_table_dataset(table_samples)
            table_train_samples, table_val_samples = stratified_table_split(
                table_samples, val_ratio=0.15, seed=seed
            )
            print(
                f"Scanned {len(table_samples)} table frames "
                f"({table_dataset_summary['non_empty_images']} non-empty, "
                f"{table_dataset_summary['empty_images']} empty, "
                f"{table_dataset_summary['total_boxes']} boxes) from {table_dir} -> "
                f"train={len(table_train_samples)}, val={len(table_val_samples)}"
            )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _save_labels_json(output_dir)
    start_ts = time.perf_counter()

    tile_res: Optional[Dict[str, Any]] = None
    det_res: Optional[Dict[str, Any]] = None
    locator_res: Optional[Dict[str, Any]] = None

    try:
        if "tile" in selected_stages:
            tile_width_mult = float(
                training_params.get("tile_width_mult", DEFAULT_TILE_WIDTH_MULT)
            )
            tile_block_type = str(
                training_params.get("tile_block_type", DEFAULT_TILE_BLOCK_TYPE)
            )
            tile_res = _train_tile_stage(
                tile_train_samples,
                tile_val_samples,
                output_dir,
                epochs=int(training_params["epochs_tile"]),
                batch_size=int(training_params["batch_size"]),
                lr=lr,
                seed=seed,
                device=device,
                num_workers=num_workers,
                export_onnx=export_onnx,
                width_mult=tile_width_mult,
                block_type=tile_block_type,
                precision_info=precision_info,
                tpu_compile=tpu_compile_mode,
                device_backend=device_backend,
            )

        if "detector" in selected_stages:
            det_res = _train_detector_stage(
                table_train_samples,
                table_val_samples,
                output_dir,
                epochs=int(training_params["epochs_detector"]),
                batch_size=int(training_params["detector_batch_size"]),
                lr=lr,
                seed=seed,
                device=device,
                num_workers=num_workers,
                export_onnx=export_onnx,
                precision_info=precision_info,
                tpu_compile=tpu_compile_mode,
                device_backend=device_backend,
            )

        if "locator" in selected_stages:
            locator_res = train_tile_locator(
                table_train_samples,
                table_val_samples,
                output_dir,
                epochs=int(training_params["epochs_locator"]),
                batch_size=int(training_params["locator_batch_size"]),
                lr=lr,
                seed=seed,
                device=device,
                num_workers=num_workers,
                export_onnx=export_onnx,
                precision_info=precision_info,
                tpu_compile=tpu_compile_mode,
                device_backend=device_backend,
            )
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    curves_path = _plot_training_curves(output_dir, tile_res, det_res, locator_res)

    sample_outputs: Dict[str, Optional[str]] = {}
    if args.sample_screenshot:
        sample_outputs = _run_sample_screenshot_inference(
            Path(args.sample_screenshot), output_dir
        )

    total_elapsed = time.perf_counter() - start_ts
    tpu_optimization_summary = {
        "tpu_compile_mode": tpu_compile_mode,
        "tpu_cache_dir": tpu_cache_dir,
        "stages": {
            name: res.get("tpu_optimization")
            for name, res in (
                ("tile", tile_res),
                ("detector", det_res),
                ("locator", locator_res),
            )
            if isinstance(res, dict) and "tpu_optimization" in res
        },
    }
    resource_stats = _collect_resource_stats(device)
    summary_payload = {
        "from_scratch": True,
        "stage": normalized_stage,
        "stages": list(selected_stages),
        "config": str(resolved_config_path) if resolved_config_path else None,
        "training_params": training_params,
        "device": str(device),
        "device_backend": device_backend,
        "precision": precision_info["effective"],
        "precision_requested": precision_info["requested"],
        "precision_info": _precision_summary_dict(precision_info),
        "tpu_optimization": tpu_optimization_summary,
        "resource_stats": resource_stats,
        "seed": seed,
        "data_dir": str(data_dir),
        "tile_data_dir": str(tile_dir) if tile_dir is not None else None,
        "table_data_dir": str(table_dir) if table_dir is not None else None,
        "output_dir": str(output_dir),
        "dataset_summary": tile_dataset_summary,
        "table_dataset_summary": table_dataset_summary,
        "split_counts": {
            "tile": {"train": len(tile_train_samples), "val": len(tile_val_samples)} if need_tile else None,
            "table": {"train": len(table_train_samples), "val": len(table_val_samples)} if need_table else None,
        },
        "tile_classifier": tile_res,
        "board_detector": det_res,
        "tile_locator": locator_res,
        "training_curves": str(curves_path) if curves_path else None,
        "sample_outputs": sample_outputs,
        "elapsed_sec": round(total_elapsed, 2),
    }
    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nTraining complete in {total_elapsed:.1f}s. Summary saved to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
