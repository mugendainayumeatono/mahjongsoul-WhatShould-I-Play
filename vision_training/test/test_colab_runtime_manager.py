#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline unit tests for vision_training/colab_runtime_manager.py."""

from __future__ import annotations

import base64
import contextlib
from datetime import datetime, timedelta, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.parse import parse_qs, urlparse
import zipfile

TEST_DIR = Path(__file__).resolve().parent
VISION_DIR = TEST_DIR.parent
REPO_ROOT = VISION_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision_training import colab_runtime_manager as crm
from vision_training import start_training
from vision_training.test.test_start_training import (
    _LoopbackKernelWsServer,
    _build_minimal_png_bytes,
    _ws_send_server_frame,
)


def _future_iso(hours: int = 1) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat().replace("+00:00", "Z")


_TMP_PREFIX = "crm_test_"


def _proc_state(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    # Format: pid (comm) S ...  -- comm may contain spaces/parentheses
    return raw.rsplit(")", 1)[-1].strip()[:1]


def _pid_running(pid: object) -> bool:
    """True if pid is a live (non-zombie) process; reaps our own exited children."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        return bool(crm._is_pid_alive(pid))
    if hasattr(os, "waitpid") and hasattr(os, "WNOHANG"):
        try:
            os.waitpid(pid, os.WNOHANG)
        except (ChildProcessError, OSError):
            pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if sys.platform.startswith("linux"):
        state = _proc_state(pid)
        if state in ("Z", "X", ""):
            return False
    return True


def _wait_pid_gone(pid: object, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_running(pid):
            return True
        time.sleep(0.05)
    return not _pid_running(pid)


def _find_daemon_pids(marker: str) -> list[int]:
    """Find singleton daemon processes whose command line mentions marker (e.g. a temp dir)."""
    pids: list[int] = []
    proc = Path("/proc")
    if proc.is_dir():
        marker_b = marker.encode("utf-8")
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                cmdline = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if b"_sd" in cmdline and marker_b in cmdline:
                pid = int(entry.name)
                if pid != os.getpid() and _pid_running(pid):
                    pids.append(pid)
        return pids

    if os.name == "nt":
        ps = (
            "Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" "
            "| Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"
        )
        enc = base64.b64encode(ps.encode("utf-16-le")).decode("ascii")
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-EncodedCommand", enc],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            ).stdout.strip()
            rows = json.loads(out) if out else []
            if isinstance(rows, dict):
                rows = [rows]
        except Exception:
            return pids
        matched: list[tuple[int, int]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            cmd = str(row.get("CommandLine") or "")
            pid = row.get("ProcessId")
            ppid = row.get("ParentProcessId") or 0
            if (
                isinstance(pid, int)
                and pid != os.getpid()
                and "_sd" in cmd
                and marker in cmd
                and _pid_running(pid)
            ):
                matched.append((pid, int(ppid) if isinstance(ppid, int) else 0))
        matched_pids = {pid for pid, _ in matched}
        trampoline_parent_pids = {ppid for _, ppid in matched if ppid in matched_pids}
        pids = sorted(pid for pid in matched_pids if pid not in trampoline_parent_pids)
    return pids


def _read_daemon_json(state_dir: Path) -> dict:
    path = Path(state_dir) / "daemon.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _daemon_pid(state_dir: Path) -> int | None:
    info = _read_daemon_json(state_dir)
    pid = info.get("pid", info.get("daemon_pid"))
    return pid if isinstance(pid, int) else None


def _kill_daemons_under(root: Path) -> None:
    """Terminate (SIGTERM then SIGKILL) and reap every singleton daemon tied to root."""
    root = Path(root)
    pids: set[int] = set()
    if root.exists():
        for daemon_json in list(root.rglob("daemon.json")) + ([root / "daemon.json"] if root.is_dir() else []):
            pid = _daemon_pid(daemon_json.parent)
            if pid and pid != os.getpid():
                pids.add(pid)
    if os.name != "nt" or (not pids and root.exists() and any(root.rglob("daemon.log"))):
        pids.update(_find_daemon_pids(str(root)))
    for pid in pids:
        if not _pid_running(pid):
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            continue
    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
    for pid in pids:
        if not _wait_pid_gone(pid, timeout=4.0):
            try:
                os.kill(pid, sigkill)
            except OSError:
                pass
            _wait_pid_gone(pid, timeout=3.0)


def tearDownModule() -> None:  # noqa: N802
    """Safety net: no singleton daemon spawned by these tests may outlive the module."""
    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
    for pid in _find_daemon_pids(_TMP_PREFIX):
        try:
            os.kill(pid, sigkill)
        except OSError:
            pass
        _wait_pid_gone(pid, timeout=3.0)


class _MockColabManagerState:
    """Shared state for a local loopback mock of the Colab REST API."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, list[str]], dict[str, str]]] = []
        self.specs_payload: list[dict] = [
            {
                "key": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
                "eligible": True,
            },
            {
                "key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
                "eligible": True,
            },
            {
                "key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"},
                "eligible": True,
            },
            {
                "key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                "eligible": True,
            },
            {
                "key": {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"},
                "eligible": True,
            },
            {
                "key": {"variant": "VARIANT_TPU", "accelerator": "V6E1", "shape": "SHAPE_STANDARD"},
                "eligible": True,
            },
            {
                "key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"},
                "eligible": False,
            },
        ]
        self.runtimes: list[dict] = []
        self.runtimes_by_name: dict[str, dict] = {}
        self.created_runtime_bodies: list[dict] = []
        self.created_runtime_queries: list[dict[str, list[str]]] = []
        self.create_runtime_responses: list[tuple[int, dict]] = []
        self.sticky_create_runtime_response: tuple[int, dict] | None = None
        self.op_outcomes: list[dict] = []
        self.op_counter = 0
        self.created_counter = 0
        self.deleted_runtimes: list[str] = []
        self.delete_failures: dict[str, tuple[int, str]] = {}
        self.delete_lro_runtimes: set[str] = set()
        self.delete_op_polls: dict[str, int] = {}
        self.sync_lifecycle_to_list: bool = False
        self.proxy_token: str = "secret-proxy-token"
        self.deleted_sessions: list[str] = []
        self.upload_chunks: dict[str, list[tuple[int | None, bytes]]] = {}
        self.assembled_files: dict[str, bytes] = {}
        # Seconds until connectionInfo.expireTime for created runtimes (short -> forces proactive refresh)
        self.runtime_expire_seconds: float = 7200.0
        self.runtime_get_counts: dict[str, int] = {}
        # Jupyter sessions / kernels tracked by the mock proxy
        self.lock = threading.RLock()
        self.session_counter = 0
        self.sessions: dict[str, dict] = {}
        self.created_sessions: list[dict] = []
        self.interrupted_kernels: list[str] = []
        self.kernel_interrupt_events: dict[str, threading.Event] = {}
        self.kernel_closed_events: dict[str, threading.Event] = {}
        self.unreachable_sessions_probe = False
        # WebSocket execution tracking
        self.ws_executions: list[dict] = []
        self.train_mode: str = "block"  # "block" (until interrupted/cancelled) or "fast"
        self.training_started = threading.Event()
        self.training_finished = threading.Event()
        self.training_aborted_by: list[str] = []
        self.heartbeat_event = threading.Event()
        self.shutdown_event = threading.Event()
        out_buf = io.BytesIO()
        with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("outputs/labels.json", json.dumps({"tile_classes": ["1m"]}))
            zf.writestr("outputs/tile_cnn.onnx", b"FAKE_ONNX_MODEL")
        self.assembled_files["content/mahjong_cnn_outputs.zip"] = out_buf.getvalue()

    def set_runtimes(self, runtimes: list[dict]) -> None:
        self.runtimes = list(runtimes)
        self.runtimes_by_name = {}
        for rt in runtimes:
            name = str(rt.get("name") or "")
            if name:
                self.runtimes_by_name[name] = rt

    # ----- Jupyter session helpers -----
    def add_session(self, name: str, *, execution_state: str = "idle") -> dict:
        with self.lock:
            self.session_counter += 1
            sid = f"sess-{self.session_counter}"
            kid = f"kern-{self.session_counter}"
            sess = {
                "id": sid,
                "name": name,
                "path": name,
                "type": "notebook",
                "kernel": {
                    "id": kid,
                    "name": "python3",
                    "execution_state": execution_state,
                    "last_activity": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "connections": 0,
                },
            }
            self.sessions[sid] = sess
            self.created_sessions.append(dict(sess))
            self.kernel_interrupt_events[kid] = threading.Event()
            self.kernel_closed_events[kid] = threading.Event()
            return sess

    def session_for_kernel(self, kernel_id: str) -> dict | None:
        with self.lock:
            for sess in self.sessions.values():
                if sess["kernel"]["id"] == kernel_id:
                    return sess
            for sess in self.created_sessions:
                if sess["kernel"]["id"] == kernel_id:
                    return sess
        return None

    def set_kernel_state(self, kernel_id: str, execution_state: str) -> None:
        with self.lock:
            for sess in self.sessions.values():
                if sess["kernel"]["id"] == kernel_id:
                    sess["kernel"]["execution_state"] = execution_state
                    sess["kernel"]["last_activity"] = (
                        datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                    )

    def session_names(self) -> list[str]:
        with self.lock:
            return [s["name"] for s in self.sessions.values()]

    def executions_for(self, session_name: str) -> list[dict]:
        with self.lock:
            return [e for e in self.ws_executions if e["session_name"] == session_name]

    def call_paths(self, method: str) -> list[str]:
        return [c[1] for c in list(self.calls) if c[0] == method]


_KEEPALIVE_TRAIN_SESSION = "_colab_rm_keepalive_train.ipynb"
_KEEPALIVE_HEARTBEAT_SESSION = "_colab_rm_keepalive.ipynb"


def _ws_frame_reader(rfile, out_q: "queue.Queue[tuple[int, bytes] | None]") -> None:
    """Read client WebSocket frames from a buffered file object, pushing (opcode, payload)."""
    try:
        while True:
            hdr = rfile.read(2)
            if not hdr or len(hdr) < 2:
                break
            b1, b2 = hdr[0], hdr[1]
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", rfile.read(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", rfile.read(8))[0]
            mask_key = rfile.read(4) if masked else None
            payload = rfile.read(length) if length else b""
            if mask_key:
                payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
            out_q.put((opcode, payload))
            if opcode == 0x8:
                break
    except Exception:
        pass
    out_q.put(None)


def _make_mock_colab_server(state: _MockColabManagerState) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0") or "0")
            return self.rfile.read(length) if length > 0 else b""

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            state.calls.append(("GET", parsed.path, qs, hdrs))

            if parsed.path == "/v1beta/runtimespecs":
                page = (qs.get("pageToken") or [""])[0]
                if not page:
                    self._send_json(
                        200,
                        {"runtimeSpecs": state.specs_payload[:3], "nextPageToken": "page2"},
                    )
                else:
                    self._send_json(200, {"runtimeSpecs": state.specs_payload[3:]})
                return

            if parsed.path == "/v1beta/runtimes":
                page = (qs.get("pageToken") or [""])[0]
                if len(state.runtimes) > 2:
                    if not page:
                        self._send_json(
                            200,
                            {"runtimes": state.runtimes[:2], "nextPageToken": "rt-page2"},
                        )
                    else:
                        self._send_json(200, {"runtimes": state.runtimes[2:]})
                else:
                    self._send_json(200, {"runtimes": state.runtimes})
                return

            if parsed.path.startswith("/v1beta/runtimes/"):
                rt_name = parsed.path[len("/v1beta/") :]
                state.runtime_get_counts[rt_name] = state.runtime_get_counts.get(rt_name, 0) + 1
                if rt_name in state.runtimes_by_name:
                    rt_obj = state.runtimes_by_name[rt_name]
                    conn = rt_obj.get("connectionInfo")
                    if isinstance(conn, dict) and conn.get("token") == state.proxy_token:
                        # Each refresh hands out a renewed expiry like the real API.
                        conn["expireTime"] = (
                            datetime.now(timezone.utc) + timedelta(seconds=state.runtime_expire_seconds)
                        ).isoformat().replace("+00:00", "Z")
                    self._send_json(200, rt_obj)
                    return
                self._send_json(404, {"error": {"code": 404, "message": f"Runtime {rt_name} not found"}})
                return

            if parsed.path.startswith("/v1/operations/op-create-") and parsed.path.endswith(":wait"):
                op_name = parsed.path[len("/v1/") : -len(":wait")]
                outcome = state.op_outcomes.pop(0) if state.op_outcomes else {}
                if "error" in outcome:
                    self._send_json(200, {"name": op_name, "done": True, "error": outcome["error"]})
                    return
                rt_obj = outcome.get("runtime")
                if rt_obj is None:
                    state.created_counter += 1
                    rt_name = f"runtimes/rt-created-{state.created_counter}"
                    rt_obj = {
                        "name": rt_name,
                        "state": "RUNNING",
                        "createTime": "2026-06-01T00:00:00Z",
                        "connectionInfo": {
                            "url": f"http://127.0.0.1:{self.server.server_port}",
                            "token": state.proxy_token,
                            "expireTime": (
                                datetime.now(timezone.utc) + timedelta(seconds=state.runtime_expire_seconds)
                            ).isoformat().replace("+00:00", "Z"),
                        },
                    }
                    if state.created_runtime_bodies:
                        last_spec = state.created_runtime_bodies[-1].get("runtimeSpec")
                        if isinstance(last_spec, dict) and not outcome.get("omit_spec"):
                            rt_obj["runtimeSpec"] = dict(last_spec)
                state.runtimes_by_name[rt_obj["name"]] = rt_obj
                if state.sync_lifecycle_to_list:
                    state.runtimes = [rt for rt in state.runtimes if rt.get("name") != rt_obj["name"]]
                    state.runtimes.append(rt_obj)
                self._send_json(200, {"name": op_name, "done": True, "response": rt_obj})
                return

            if parsed.path.startswith("/v1/operations/op-delete-") and parsed.path.endswith(":wait"):
                op_name = parsed.path[len("/v1/") : -len(":wait")]
                polls = state.delete_op_polls.get(op_name, 0) + 1
                state.delete_op_polls[op_name] = polls
                if polls == 1:
                    self._send_json(200, {"name": op_name, "done": False})
                else:
                    self._send_json(200, {"name": op_name, "done": True, "response": {}})
                return

            m_channels = re.match(r"^/api/kernels/([^/]+)/channels$", parsed.path)
            if m_channels and hdrs.get("upgrade", "").lower() == "websocket":
                if hdrs.get("x-colab-runtime-proxy-token") != state.proxy_token:
                    self._send_json(401, {"error": {"message": "proxy token unauthorized"}})
                    return
                self._serve_kernel_websocket(m_channels.group(1), hdrs)
                return

            if parsed.path in ("/api/sessions", "/api/kernels"):
                if hdrs.get("x-colab-runtime-proxy-token") != state.proxy_token:
                    self._send_json(401, {"error": {"message": "proxy token unauthorized"}})
                    return
                with state.lock:
                    sessions = [json.loads(json.dumps(s)) for s in state.sessions.values()]
                if parsed.path == "/api/sessions":
                    self._send_json(200, sessions)  # type: ignore[arg-type]
                else:
                    self._send_json(200, [s["kernel"] for s in sessions])  # type: ignore[arg-type]
                return

            if parsed.path in ("/api/contents",) or parsed.path.startswith(("/files/", "/api/contents/")):
                if hdrs.get("x-colab-runtime-proxy-token") != state.proxy_token:
                    self._send_json(401, {"error": {"message": "proxy token unauthorized"}})
                    return
                if parsed.path == "/api/contents":
                    self._send_json(
                        200,
                        {"type": "directory", "content": [{"name": "content", "type": "directory"}]},
                    )
                    return
                if parsed.path.startswith("/files/"):
                    rel = parsed.path[len("/files/") :]
                    if rel not in state.assembled_files:
                        self._send_json(404, {"error": {"message": "not found"}})
                        return
                    raw = state.assembled_files[rel]
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if parsed.path.startswith("/api/contents/"):
                    rel = parsed.path[len("/api/contents/") :]
                    if rel not in state.assembled_files:
                        self._send_json(404, {"error": {"message": "not found"}})
                        return
                    raw = state.assembled_files[rel]
                    self._send_json(
                        200,
                        {
                            "name": Path(rel).name,
                            "path": rel,
                            "type": "file",
                            "format": "base64",
                            "content": base64.b64encode(raw).decode("ascii"),
                        },
                    )
                    return

            self._send_json(404, {"error": {"message": f"Unhandled GET {parsed.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            body = self._read_body()
            state.calls.append(("POST", parsed.path, qs, hdrs))

            if parsed.path == "/v1beta/runtimes":
                if body:
                    state.created_runtime_bodies.append(json.loads(body.decode("utf-8")))
                state.created_runtime_queries.append(qs)
                if state.create_runtime_responses:
                    code, resp_obj = state.create_runtime_responses.pop(0)
                    self._send_json(code, resp_obj)
                    return
                if state.sticky_create_runtime_response is not None:
                    code, resp_obj = state.sticky_create_runtime_response
                    self._send_json(code, resp_obj)
                    return
                state.op_counter += 1
                self._send_json(200, {"name": f"operations/op-create-{state.op_counter}", "done": False})
                return

            if parsed.path == "/api/sessions":
                if hdrs.get("x-colab-runtime-proxy-token") != state.proxy_token:
                    self._send_json(401, {"error": {"message": "unauthorized"}})
                    return
                req = json.loads(body.decode("utf-8")) if body else {}
                sess = state.add_session(str(req.get("name") or req.get("path") or "untitled.ipynb"))
                resp = json.loads(json.dumps(sess))
                resp["req"] = req
                self._send_json(200, resp)
                return

            if parsed.path.startswith("/api/kernels/") and parsed.path.endswith("/interrupt"):
                if hdrs.get("x-colab-runtime-proxy-token") != state.proxy_token:
                    self._send_json(401, {"error": {"message": "unauthorized"}})
                    return
                kernel_id = parsed.path[len("/api/kernels/") : -len("/interrupt")]
                with state.lock:
                    state.interrupted_kernels.append(kernel_id)
                    ev = state.kernel_interrupt_events.get(kernel_id)
                if ev is not None:
                    ev.set()
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            self._send_json(404, {"error": {"message": f"Unhandled POST {parsed.path}"}})

        def do_PUT(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            raw_body = self._read_body()
            state.calls.append(("PUT", parsed.path, qs, hdrs))

            if hdrs.get("x-colab-runtime-proxy-token") != state.proxy_token:
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return

            if parsed.path.startswith("/api/contents/"):
                body = json.loads(raw_body.decode("utf-8"))
                rel = parsed.path[len("/api/contents/") :]
                raw = base64.b64decode(body["content"])
                chunk = body.get("chunk")
                entries = state.upload_chunks.setdefault(rel, [])
                entries.append((chunk, raw))
                if chunk is None or chunk == -1:
                    state.assembled_files[rel] = b"".join(part for _, part in entries)
                self._send_json(200, {"path": rel, "type": "file"})
                return

            self._send_json(404, {"error": {"message": f"Unhandled PUT {parsed.path}"}})

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            state.calls.append(("DELETE", parsed.path, qs, hdrs))

            if parsed.path.startswith("/v1beta/runtimes/"):
                rt_name = parsed.path[len("/v1beta/") :]
                if rt_name in state.delete_failures:
                    code, msg = state.delete_failures[rt_name]
                    self._send_json(code, {"error": {"code": code, "message": msg}})
                    return
                state.deleted_runtimes.append(rt_name)
                if state.sync_lifecycle_to_list:
                    state.runtimes_by_name.pop(rt_name, None)
                    state.runtimes = [rt for rt in state.runtimes if rt.get("name") != rt_name]
                if rt_name in state.delete_lro_runtimes:
                    op_id = rt_name.replace("/", "-")
                    self._send_json(200, {"name": f"operations/op-delete-{op_id}", "done": False})
                    return
                self._send_json(200, {})
                return

            if parsed.path.startswith("/api/sessions/"):
                sid = parsed.path[len("/api/sessions/") :]
                with state.lock:
                    state.deleted_sessions.append(sid)
                    sess = state.sessions.pop(sid, None)
                if sess is not None:
                    ev = state.kernel_closed_events.get(sess["kernel"]["id"])
                    if ev is not None:
                        ev.set()
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            self._send_json(404, {"error": {"message": f"Unhandled DELETE {parsed.path}"}})

        # ----- WebSocket kernel channel emulation -----
        def _ws_send_json(self, msg: dict) -> None:
            _ws_send_server_frame(self.connection, 0x1, json.dumps(msg).encode("utf-8"))

        def _iopub(self, parent_id: str, msg_type: str, content: dict) -> dict:
            return {
                "header": {"msg_id": f"srv-{time.monotonic_ns()}", "msg_type": msg_type},
                "msg_type": msg_type,
                "parent_header": {"msg_id": parent_id},
                "content": content,
            }

        def _serve_kernel_websocket(self, kernel_id: str, hdrs: dict[str, str]) -> None:
            self.close_connection = True
            ws_key = hdrs.get("sec-websocket-key", "")
            accept = base64.b64encode(
                hashlib.sha1((ws_key + start_training._WS_GUID).encode("ascii")).digest()
            ).decode("ascii")
            self.wfile.write(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii")
            )
            self.wfile.flush()
            frames: "queue.Queue[tuple[int, bytes] | None]" = queue.Queue()
            threading.Thread(target=_ws_frame_reader, args=(self.rfile, frames), daemon=True).start()
            try:
                while not state.shutdown_event.is_set():
                    try:
                        item = frames.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if item is None:
                        return
                    opcode, payload = item
                    if opcode == 0x8:
                        return
                    if opcode == 0x9:
                        _ws_send_server_frame(self.connection, 0xA, payload)
                        continue
                    if opcode != 0x1:
                        continue
                    try:
                        req = json.loads(payload.decode("utf-8"))
                    except Exception:
                        continue
                    if not self._handle_execute_request(kernel_id, req, frames):
                        return
            except OSError:
                return
            finally:
                state.set_kernel_state(kernel_id, "idle")
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        def _handle_execute_request(self, kernel_id: str, req: dict, frames) -> bool:
            msg_id = str((req.get("header") or {}).get("msg_id") or "")
            code = str((req.get("content") or {}).get("code") or "")
            sess = state.session_for_kernel(kernel_id)
            session_name = sess["name"] if sess else ""
            is_training = session_name == _KEEPALIVE_TRAIN_SESSION
            with state.lock:
                state.ws_executions.append(
                    {"kernel_id": kernel_id, "session_name": session_name, "code": code, "time": time.time()}
                )
            state.set_kernel_state(kernel_id, "busy")
            self._ws_send_json(self._iopub(msg_id, "status", {"execution_state": "busy"}))
            if not is_training:
                if session_name == _KEEPALIVE_HEARTBEAT_SESSION:
                    state.heartbeat_event.set()
                self._ws_send_json(self._iopub(msg_id, "execute_reply", {"status": "ok"}))
                self._ws_send_json(self._iopub(msg_id, "status", {"execution_state": "idle"}))
                state.set_kernel_state(kernel_id, "idle")
                return True

            self._ws_send_json(
                self._iopub(msg_id, "stream", {"name": "stdout", "text": "[detector] Epoch 1/5 started\n"})
            )
            state.training_started.set()
            if state.train_mode == "fast":
                self._ws_send_json(
                    self._iopub(msg_id, "stream", {"name": "stdout", "text": "[detector] Epoch 5/5 done\n"})
                )
                self._ws_send_json(self._iopub(msg_id, "execute_reply", {"status": "ok"}))
                self._ws_send_json(self._iopub(msg_id, "status", {"execution_state": "idle"}))
                state.set_kernel_state(kernel_id, "idle")
                state.training_finished.set()
                return True

            interrupt_ev = state.kernel_interrupt_events.setdefault(kernel_id, threading.Event())
            closed_ev = state.kernel_closed_events.setdefault(kernel_id, threading.Event())
            while not state.shutdown_event.is_set():
                if interrupt_ev.is_set():
                    state.training_aborted_by.append("interrupt")
                    self._ws_send_json(
                        self._iopub(
                            msg_id,
                            "error",
                            {"ename": "KeyboardInterrupt", "evalue": "", "traceback": ["KeyboardInterrupt"]},
                        )
                    )
                    self._ws_send_json(
                        self._iopub(msg_id, "execute_reply", {"status": "error", "ename": "KeyboardInterrupt"})
                    )
                    self._ws_send_json(self._iopub(msg_id, "status", {"execution_state": "idle"}))
                    state.set_kernel_state(kernel_id, "idle")
                    return True
                if closed_ev.is_set():
                    state.training_aborted_by.append("session_deleted")
                    return False
                try:
                    item = frames.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None or item[0] == 0x8:
                    state.training_aborted_by.append("client_closed")
                    return False
                if item[0] == 0x9:
                    _ws_send_server_frame(self.connection, 0xA, item[1])
            return False

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


class TestNormalizeAndHelpers(unittest.TestCase):
    def test_normalize_runtime_record_payload_variations(self) -> None:
        # 1) Standard runtimeSpec with VARIANT_ prefix and connectionInfo
        rec1 = crm.normalize_runtime_record(
            {
                "name": "runtimes/rt-t4",
                "runtimeSpec": {
                    "variant": "VARIANT_GPU",
                    "accelerator": "T4",
                    "shape": "SHAPE_STANDARD",
                },
                "state": "RUNNING",
                "createTime": "2026-06-01T10:00:00Z",
                "connectionInfo": {
                    "url": "https://proxy.example.com",
                    "token": "top-secret-proxy-token",
                    "expireTime": "2026-06-01T12:00:00Z",
                },
            }
        )
        self.assertEqual(
            rec1,
            {
                "name": "runtimes/rt-t4",
                "runtime_id": "rt-t4",
                "variant": "GPU",
                "accelerator": "T4",
                "shape": "SHAPE_STANDARD",
                "state": "RUNNING",
                "create_time": "2026-06-01T10:00:00Z",
                "expire_time": "2026-06-01T12:00:00Z",
                "has_connection_info": True,
            },
        )
        self.assertNotIn("token", json.dumps(rec1))

        # 2) Nested runtimeSpec.key + explicit expireTime
        rec2 = crm.normalize_runtime_record(
            {
                "name": "/runtimes/rt-a100",
                "runtimeSpec": {
                    "key": {
                        "variant": "VARIANT_GPU",
                        "accelerator": "A100",
                        "shape": "SHAPE_HIGHMEM",
                    }
                },
                "expireTime": "2026-06-01T15:00:00Z",
                "connectionInfo": {},
            }
        )
        self.assertEqual(rec2["name"], "runtimes/rt-a100")
        self.assertEqual(rec2["runtime_id"], "rt-a100")
        self.assertEqual(rec2["variant"], "GPU")
        self.assertEqual(rec2["accelerator"], "A100")
        self.assertEqual(rec2["shape"], "SHAPE_HIGHMEM")
        self.assertEqual(rec2["expire_time"], "2026-06-01T15:00:00Z")
        self.assertFalse(rec2["has_connection_info"])

        # 3) `spec` container without variant -> infer TPU for V5E1 / V6E1 / V2_8 / TPU_*
        for tpu_acc in ("V5E1", "V6E1", "V2_8", "TPU_V2"):
            rec_tpu = crm.normalize_runtime_record(
                {
                    "name": f"rt-{tpu_acc.lower()}",
                    "spec": {"accelerator": tpu_acc, "shape": "SHAPE_STANDARD"},
                }
            )
            self.assertEqual(rec_tpu["name"], f"runtimes/rt-{tpu_acc.lower()}")
            self.assertEqual(rec_tpu["runtime_id"], f"rt-{tpu_acc.lower()}")
            self.assertEqual(rec_tpu["variant"], "TPU")
            self.assertEqual(rec_tpu["accelerator"], tpu_acc)

        # 4) `spec.key` with NONE -> infer CPU when variant absent or UNSPECIFIED
        rec_cpu = crm.normalize_runtime_record(
            {
                "runtimeId": "rt-cpu-1",
                "spec": {
                    "key": {
                        "variant": "VARIANT_UNSPECIFIED",
                        "accelerator": "NONE",
                        "shape": "SHAPE_STANDARD",
                    }
                },
            }
        )
        self.assertEqual(rec_cpu["name"], "runtimes/rt-cpu-1")
        self.assertEqual(rec_cpu["runtime_id"], "rt-cpu-1")
        self.assertEqual(rec_cpu["variant"], "CPU")
        self.assertEqual(rec_cpu["accelerator"], "NONE")
        self.assertFalse(rec_cpu["has_connection_info"])

        # 5) GPU inference when variant absent and accelerator is L4 or V100 (V100 must NOT infer TPU)
        for gpu_acc in ("L4", "V100"):
            rec_gpu = crm.normalize_runtime_record(
                {
                    "name": f"runtimes/rt-{gpu_acc.lower()}",
                    "key": {"accelerator": gpu_acc, "shape": "SHAPE_STANDARD"},
                }
            )
            self.assertEqual(rec_gpu["variant"], "GPU")
            self.assertEqual(rec_gpu["accelerator"], gpu_acc)

        # 6) fallback_spec fills missing fields without overriding payload fields
        rec_fb = crm.normalize_runtime_record(
            {"name": "runtimes/rt-minimal", "connectionInfo": {"url": "http://x", "token": "t"}},
            fallback_spec={"variant": "VARIANT_TPU", "accelerator": "V6E1", "shape": "SHAPE_HIGHMEM"},
        )
        self.assertEqual(rec_fb["variant"], "TPU")
        self.assertEqual(rec_fb["accelerator"], "V6E1")
        self.assertEqual(rec_fb["shape"], "SHAPE_HIGHMEM")
        self.assertTrue(rec_fb["has_connection_info"])

    def test_filter_runtime_records(self) -> None:
        records = [
            crm.normalize_runtime_record(
                {"name": "runtimes/r1", "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4"}}
            ),
            crm.normalize_runtime_record(
                {"name": "runtimes/r2", "runtimeSpec": {"accelerator": "V5E1"}}
            ),
            crm.normalize_runtime_record(
                {"name": "runtimes/r3", "runtimeSpec": {"accelerator": "NONE"}}
            ),
        ]
        self.assertEqual(
            [r["name"] for r in crm.filter_runtime_records(records, accelerator="v5e1")],
            ["runtimes/r2"],
        )
        self.assertEqual(
            [r["name"] for r in crm.filter_runtime_records(records, variant="VARIANT_TPU")],
            ["runtimes/r2"],
        )
        self.assertEqual(
            [r["name"] for r in crm.filter_runtime_records(records, variant="gpu")],
            ["runtimes/r1"],
        )
        self.assertEqual(
            [r["name"] for r in crm.filter_runtime_records(records, variant="cpu", accelerator="none")],
            ["runtimes/r3"],
        )
        self.assertEqual(
            crm.filter_runtime_records(records, variant="GPU", accelerator="V5E1"),
            [],
        )

    def test_resolve_runtime_targets_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            single_json = tmp / "single.json"
            single_json.write_text(json.dumps({"name": "runtimes/rt-a"}), encoding="utf-8")

            list_json = tmp / "list.json"
            list_json.write_text(
                json.dumps([{"name": "runtimes/rt-b"}, {"runtime_id": "rt-a"}, {"name": "rt-c"}]),
                encoding="utf-8",
            )

            wrapper_json = tmp / "wrapper.json"
            wrapper_json.write_text(
                json.dumps({"runtimes": [{"name": "runtimes/rt-d"}]}),
                encoding="utf-8",
            )

            empty_json = tmp / "empty.json"
            empty_json.write_text("[]", encoding="utf-8")

            bad_json = tmp / "bad.json"
            bad_json.write_text("{not-json", encoding="utf-8")

            resolved = crm.resolve_runtime_targets(
                ["rt-a", str(single_json), str(list_json), "/runtimes/rt-c", str(wrapper_json)]
            )
            self.assertEqual(resolved, ["runtimes/rt-a", "runtimes/rt-b", "runtimes/rt-c", "runtimes/rt-d"])

            self.assertEqual(crm.resolve_single_runtime_target(str(single_json)), "runtimes/rt-a")
            self.assertEqual(crm.resolve_single_runtime_target(str(wrapper_json)), "runtimes/rt-d")
            self.assertEqual(crm.resolve_single_runtime_target("bare-123"), "runtimes/bare-123")

            with self.assertRaises(ValueError):
                crm.resolve_single_runtime_target(str(list_json))
            with self.assertRaises(ValueError):
                crm.resolve_runtime_targets([str(empty_json)])
            with self.assertRaises(ValueError):
                crm.resolve_runtime_targets([str(bad_json)])
            with self.assertRaises(ValueError):
                crm.resolve_runtime_targets([str(tmp / "nonexistent.json")])
            with self.assertRaises(ValueError):
                crm.resolve_runtime_targets(["runtimes/"])


class _CrmMockServerMixin:
    """setUp/tearDown + helpers shared by CLI and singleton-daemon tests (no test methods)."""

    extra_env: dict[str, str] = {}

    def setUp(self) -> None:
        env = {
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
        env.update(self.extra_env)
        self._env_patch = mock.patch.dict(os.environ, env, clear=False)
        self._env_patch.start()
        # Never touch the developer's real default state dir (or a real daemon living there).
        default_tmp = Path(tempfile.mkdtemp(prefix=_TMP_PREFIX)).resolve()
        self.addCleanup(shutil.rmtree, default_tmp, True)
        self.addCleanup(_kill_daemons_under, default_tmp)
        self._default_state_patch = mock.patch.object(crm, "DEFAULT_STATE_DIR", default_tmp / "default_state")
        self._default_state_patch.start()
        self.addCleanup(self._default_state_patch.stop)
        self.state = _MockColabManagerState()
        self.srv = _make_mock_colab_server(self.state)
        self.srv_thread = threading.Thread(
            target=self.srv.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self.srv_thread.start()
        self.base_url = f"http://127.0.0.1:{self.srv.server_port}"

    def tearDown(self) -> None:
        self.state.shutdown_event.set()
        self.srv.shutdown()
        self.srv.server_close()
        self._env_patch.stop()

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with mock.patch.object(sys, "stdout", out_buf), mock.patch.object(sys, "stderr", err_buf):
            rc = crm.main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    @contextlib.contextmanager
    def _daemon_tmpdir(self):
        """Temp dir whose singleton daemons are killed BEFORE the directory is removed."""
        tmp = Path(tempfile.mkdtemp(prefix=_TMP_PREFIX)).resolve()
        try:
            yield str(tmp)
        finally:
            _kill_daemons_under(tmp)
            shutil.rmtree(tmp, ignore_errors=True)

    def _new_state_dir(self) -> Path:
        tmp = Path(tempfile.mkdtemp(prefix=_TMP_PREFIX)).resolve()
        # LIFO cleanup: daemons are terminated first, then the directory is removed.
        self.addCleanup(shutil.rmtree, tmp, True)
        self.addCleanup(_kill_daemons_under, tmp)
        return tmp / "rm_state"

    def _cleanup_state_daemons(self, state_dir: Path) -> None:
        """Terminate & reap the singleton daemon (and any legacy job PIDs) for state_dir."""
        _kill_daemons_under(Path(state_dir))

    def _auth(self, token: str = "tok-ok") -> list[str]:
        return ["--acc-tok", token, "--api", self.base_url]

    def _wait_job_terminal(self, state_dir: Path, job_id: str, timeout: float = 15.0) -> dict:
        deadline = time.monotonic() + timeout
        rec: dict = {}
        while time.monotonic() < deadline:
            rc_st, out_st, err_st = self._run_cli(["status", job_id, "--state", str(state_dir), "-j"])
            self.assertEqual(rc_st, 0, msg=err_st)
            rec = json.loads(out_st)
            if rec["effective_status"] in ("succeeded", "failed", "stopped", "exited"):
                return rec
            time.sleep(0.05)
        self.fail(f"Job {job_id} did not reach a terminal status: {rec}")

    def _acquire_bg(self, state_dir: Path, accelerator: str = "V5E1", *, token: str = "tok-ok", extra=()) -> dict:
        rc, out, err = self._run_cli(
            [
                "acquire",
                "--accel",
                accelerator,
                "--state",
                str(state_dir),
                "-j",
                *extra,
                *self._auth(token),
            ]
        )
        self.assertEqual(rc, 0, msg=err)
        launch = json.loads(out)
        self.assertIsInstance(launch.get("job_id"), str)
        return launch

    def _list_json(self, state_dir: Path, *extra: str) -> list[dict]:
        rc, out, err = self._run_cli(["list", "-j", "--state", str(state_dir), *extra, *self._auth()])
        self.assertEqual(rc, 0, msg=err)
        return json.loads(out)

    def _assert_no_secrets(self, state_dir: Path | None, secrets: tuple[str, ...], *texts: str) -> None:
        for text in texts:
            for secret in secrets:
                self.assertNotIn(secret, text)
        if state_dir is not None and Path(state_dir).exists():
            for path in Path(state_dir).rglob("*"):
                if not path.is_file() or path.suffix == ".zip":
                    continue
                try:
                    raw = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for secret in secrets:
                    self.assertNotIn(secret, raw, msg=f"secret leaked into {path}")


class TestColabRuntimeManagerCLI(_CrmMockServerMixin, unittest.TestCase):
    def test_shared_auth_options_before_and_after_subcommand_and_token_file(self) -> None:
        # 1) Options AFTER subcommand
        rc, out, err = self._run_cli(
            [
                "specs",
                "-j",
                "--acc-tok",
                "tok-after",
                "--quota",
                "proj-after",
                "--api",
                self.base_url,
            ]
        )
        self.assertEqual(rc, 0, msg=err)
        self.assertEqual(len(json.loads(out)), len(self.state.specs_payload))
        _, _, _, hdrs_after = self.state.calls[-1]
        self.assertEqual(hdrs_after.get("authorization"), "Bearer tok-after")
        self.assertEqual(hdrs_after.get("x-goog-user-project"), "proj-after")

        # 2) Options BEFORE subcommand
        self.state.calls.clear()
        rc2, out2, err2 = self._run_cli(
            [
                "--acc-tok",
                "tok-before",
                "--quota",
                "proj-before",
                "--api",
                self.base_url,
                "list",
                "-j",
            ]
        )
        self.assertEqual(rc2, 0, msg=err2)
        self.assertEqual(json.loads(out2), [])
        _, _, _, hdrs_before = self.state.calls[-1]
        self.assertEqual(hdrs_before.get("authorization"), "Bearer tok-before")
        self.assertEqual(hdrs_before.get("x-goog-user-project"), "proj-before")

        # 3) --tok resolution
        self.state.calls.clear()
        with tempfile.TemporaryDirectory() as tmpdir:
            tok_file = Path(tmpdir) / "creds.json"
            tok_file.write_text(
                json.dumps(
                    {
                        "access_token": "tok-from-file",
                        "expiry": _future_iso(1),
                        "quota_project_id": "proj-from-file",
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {
                    "COLAB_ACCESS_TOKEN": "",
                    "GOOGLE_OAUTH_ACCESS_TOKEN": "",
                    "COLAB_QUOTA_PROJECT": "",
                    "GOOGLE_CLOUD_QUOTA_PROJECT": "",
                    "GOOGLE_CLOUD_PROJECT": "",
                },
                clear=False,
            ):
                rc3, _, err3 = self._run_cli(
                    [
                        "list",
                        "-j",
                        "--tok",
                        str(tok_file),
                        "--api",
                        self.base_url,
                    ]
                )
        self.assertEqual(rc3, 0, msg=err3)
        _, _, _, hdrs_file = self.state.calls[-1]
        self.assertEqual(hdrs_file.get("authorization"), "Bearer tok-from-file")
        self.assertEqual(hdrs_file.get("x-goog-user-project"), "proj-from-file")

    def test_acquire_success_human_output_out_file_and_never_deletes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "nested" / "dir" / "acquired.json"
            rc, out, err = self._run_cli(
                [
                    "acquire",
                    "--fore",
                    "--accel",
                    "T4",
                    "--high",
                    "--rt",
                    "my-t4-rt",
                    "--wait-t",
                    "180",
                    "--out",
                    str(out_file),
                    "--acc-tok",
                    "tok-ok",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc, 0, msg=err)
            self.assertEqual(self.state.deleted_runtimes, [])
            self.assertFalse(any(c[0] == "DELETE" for c in self.state.calls))

            self.assertEqual(
                self.state.created_runtime_bodies[-1]["runtimeSpec"],
                {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"},
            )
            self.assertEqual(self.state.created_runtime_queries[-1].get("runtimeId"), ["my-t4-rt"])

            # Verify human-readable metadata and required usage hints
            self.assertIn("runtimes/rt-created-1", out)
            self.assertIn("GPU", out)
            self.assertIn("T4", out)
            self.assertIn("SHAPE_HIGHMEM", out)
            self.assertIn("RUNNING", out)
            self.assertIn(
                ".venv/bin/python vision_training/start_training.py --config <config.json> "
                "--existing-runtime runtimes/rt-created-1",
                out,
            )
            self.assertIn(
                ".venv/bin/python vision_training/colab_runtime_manager.py release runtimes/rt-created-1",
                out,
            )

            # Verify --out content
            self.assertTrue(out_file.is_file())
            saved = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["name"], "runtimes/rt-created-1")
            self.assertEqual(saved["runtime_id"], "rt-created-1")
            self.assertEqual(saved["variant"], "GPU")
            self.assertEqual(saved["accelerator"], "T4")
            self.assertEqual(saved["shape"], "SHAPE_HIGHMEM")
            self.assertEqual(saved["state"], "RUNNING")
            self.assertTrue(saved["has_connection_info"])
            self.assertNotIn("secret-proxy-token", out_file.read_text(encoding="utf-8"))

            # Verify acquire preserves spec via fallback_spec when response omits runtimeSpec
            self.state.op_outcomes = [{"omit_spec": True}]
            rc2, out2, err2 = self._run_cli(
                [
                    "acquire",
                    "--fore",
                    "--accel",
                    "V5E1",
                    "-j",
                    "--acc-tok",
                    "tok-ok",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc2, 0, msg=err2)
            parsed2 = json.loads(out2)
            self.assertEqual(parsed2["variant"], "TPU")
            self.assertEqual(parsed2["accelerator"], "V5E1")
            self.assertEqual(parsed2["shape"], "SHAPE_STANDARD")
            self.assertEqual(self.state.deleted_runtimes, [])

            # Verify --accel AUTO selects top eligible GPU (L4) and never deletes
            rc3, out3, err3 = self._run_cli(
                [
                    "acquire",
                    "--fore",
                    "--accel",
                    "AUTO",
                    "-j",
                    "--acc-tok",
                    "tok-ok",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc3, 0, msg=err3)
            parsed3 = json.loads(out3)
            self.assertEqual(parsed3["variant"], "GPU")
            self.assertEqual(parsed3["accelerator"], "L4")
            self.assertEqual(self.state.deleted_runtimes, [])

    def test_acquire_retry_via_provision_runtime_with_wait_and_json_stderr_separation(self) -> None:
        self.state.create_runtime_responses = [
            (429, {"error": {"code": 429, "message": "CreateAssignment: generic::resource_exhausted"}}),
        ]
        self.state.op_outcomes = [
            {"error": {"code": 4, "message": "context deadline exceeded"}},
            {"ok": True},
        ]
        sleep_calls: list[float] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "tpu.json"
            with mock.patch(
                "vision_training.start_training.time.sleep",
                side_effect=lambda secs: sleep_calls.append(secs),
            ):
                rc, out, err = self._run_cli(
                    [
                        "acquire",
                        "--fore",
                        "--accel",
                        "V6E1",
                        "--wait-i",
                        "12.5",
                        "--wait-r",
                        "5",
                        "--wait-t",
                        "240",
                        "--out",
                        str(out_file),
                        "-j",
                        "--acc-tok",
                        "tok-ok",
                        "--api",
                        self.base_url,
                    ]
                )

            self.assertEqual(rc, 0, msg=err)
            self.assertEqual(sleep_calls, [12.5, 12.5])
            post_calls = [c for c in self.state.calls if c[0] == "POST" and c[1] == "/v1beta/runtimes"]
            self.assertEqual(len(post_calls), 3)
            self.assertEqual(self.state.deleted_runtimes, [])

            # Stdout MUST be strictly valid JSON with zero progress noise
            parsed = json.loads(out)
            self.assertEqual(parsed["name"], "runtimes/rt-created-1")
            self.assertEqual(parsed["variant"], "TPU")
            self.assertEqual(parsed["accelerator"], "V6E1")
            self.assertTrue(parsed["has_connection_info"])

            # Progress and retry messages MUST be redirected to stderr
            self.assertIn("Provisioning Colab runtime", err)
            self.assertIn("[Wait 1/5]", err)
            self.assertIn("[Retry 1/5]", err)
            self.assertIn("[Wait 2/5]", err)
            self.assertIn("[Retry 2/5]", err)

            # File matches stdout JSON
            self.assertEqual(json.loads(out_file.read_text(encoding="utf-8")), parsed)

    def test_acquire_non_retryable_error_and_exhausted_retries(self) -> None:
        # 1) Non-retryable HTTP 403 fails fast without sleeping
        self.state.create_runtime_responses = [
            (403, {"error": {"code": 403, "message": "Permission denied for resource"}}),
        ]
        sleep_calls: list[float] = []
        with mock.patch(
            "vision_training.start_training.time.sleep",
            side_effect=lambda secs: sleep_calls.append(secs),
        ):
            rc, out, err = self._run_cli(
                [
                    "acquire",
                    "--fore",
                    "--accel",
                    "V6E1",
                    "--wait-r",
                    "10",
                    "-j",
                    "--acc-tok",
                    "tok-ok",
                    "--api",
                    self.base_url,
                ]
            )
        self.assertEqual(rc, 1)
        self.assertEqual(out.strip(), "")
        self.assertEqual(sleep_calls, [])
        self.assertIn("HTTP 403", err)
        post_calls = [c for c in self.state.calls if c[0] == "POST" and c[1] == "/v1beta/runtimes"]
        self.assertEqual(len(post_calls), 1)
        self.assertEqual(self.state.deleted_runtimes, [])

        # 2) Exhausted retryable errors exit 1 after wait_retries sleeps
        self.state.calls.clear()
        self.state.op_outcomes = [
            {"error": {"code": 4, "message": "context deadline exceeded"}},
            {"error": {"code": 4, "message": "context deadline exceeded"}},
            {"error": {"code": 4, "message": "context deadline exceeded"}},
        ]
        sleep_calls_retry: list[float] = []
        with mock.patch(
            "vision_training.start_training.time.sleep",
            side_effect=lambda secs: sleep_calls_retry.append(secs),
        ):
            rc2, _, err2 = self._run_cli(
                [
                    "acquire",
                    "--fore",
                    "--accel",
                    "V6E1",
                    "--wait-i",
                    "5",
                    "--wait-r",
                    "2",
                    "--acc-tok",
                    "tok-ok",
                    "--api",
                    self.base_url,
                ]
            )
        self.assertEqual(rc2, 1)
        self.assertEqual(sleep_calls_retry, [5.0, 5.0])
        self.assertIn("context deadline exceeded", err2)
        self.assertEqual(self.state.deleted_runtimes, [])

    def test_acquire_invalid_wait_args_fail_before_network(self) -> None:
        bad_arg_cases = (
            ["--accel", "T4", "--wait-t", "0"],
            ["--accel", "T4", "--wait-t", "-10"],
            ["--accel", "T4", "--wait-t", "nan"],
            ["--accel", "T4", "--wait-t", "inf"],
            ["--accel", "T4", "--wait-i", "-1"],
            ["--accel", "T4", "--wait-i", "nan"],
            ["--accel", "T4", "--wait-i", "inf"],
            ["--accel", "T4", "--wait-r", "-1"],
            ["--accel", "   "],
            [],
        )
        for flags in bad_arg_cases:
            self.state.calls.clear()
            rc, out, err = self._run_cli(
                [
                    "acquire",
                    *flags,
                    "--acc-tok",
                    "tok-ok",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc, 1, msg=f"Expected rc=1 for flags={flags}")
            self.assertEqual(out, "")
            self.assertIn("ERROR:", err)
            self.assertEqual(self.state.calls, [], msg=f"Should not call network for flags={flags}")

    def test_list_empty_non_empty_filters_modes_and_out_file(self) -> None:
        # 1) Empty list across all 3 output modes
        self.state.set_runtimes([])
        rc_empty_h, out_empty_h, err = self._run_cli(
            ["list", "--acc-tok", "tok-ok", "--api", self.base_url]
        )
        self.assertEqual(rc_empty_h, 0, msg=err)
        self.assertIn("No active Colab runtimes found", out_empty_h)

        rc_empty_j, out_empty_j, _ = self._run_cli(
            ["list", "-j", "--acc-tok", "tok-ok", "--api", self.base_url]
        )
        self.assertEqual(rc_empty_j, 0)
        self.assertEqual(json.loads(out_empty_j), [])

        rc_empty_n, out_empty_n, _ = self._run_cli(
            ["list", "--names", "--acc-tok", "tok-ok", "--api", self.base_url]
        )
        self.assertEqual(rc_empty_n, 0)
        self.assertEqual(out_empty_n, "")

        # 2) Non-empty paginated list with 3 runtimes (GPU T4, TPU V5E1 without explicit variant, CPU NONE)
        self.state.set_runtimes(
            [
                {
                    "name": "runtimes/rt-gpu-t4",
                    "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
                    "state": "RUNNING",
                    "connectionInfo": {"url": "http://proxy1", "token": "t1", "expireTime": _future_iso(1)},
                },
                {
                    "name": "runtimes/rt-tpu-v5e1",
                    "spec": {"accelerator": "V5E1", "shape": "SHAPE_STANDARD"},
                    "state": "RUNNING",
                },
                {
                    "name": "runtimes/rt-cpu",
                    "runtimeSpec": {"key": {"accelerator": "NONE", "shape": "SHAPE_HIGHMEM"}},
                    "state": "RUNNING",
                },
            ]
        )

        # Default human table + usage hints
        rc_tbl, out_tbl, _ = self._run_cli(
            ["list", "--acc-tok", "tok-ok", "--api", self.base_url]
        )
        self.assertEqual(rc_tbl, 0)
        self.assertIn("runtimes/rt-gpu-t4", out_tbl)
        self.assertIn("runtimes/rt-tpu-v5e1", out_tbl)
        self.assertIn("runtimes/rt-cpu", out_tbl)
        self.assertIn("--existing-runtime", out_tbl)
        self.assertIn("colab_runtime_manager.py release", out_tbl)

        # Filter by --accel (case-insensitive) + -j + --out
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "sub" / "tpu_list.json"
            rc_acc, out_acc, _ = self._run_cli(
                [
                    "list",
                    "--accel",
                    "v5e1",
                    "-j",
                    "--out",
                    str(out_file),
                    "--acc-tok",
                    "tok-ok",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc_acc, 0)
            arr = json.loads(out_acc)
            self.assertEqual(len(arr), 1)
            self.assertEqual(arr[0]["name"], "runtimes/rt-tpu-v5e1")
            self.assertEqual(arr[0]["variant"], "TPU")
            self.assertEqual(arr[0]["accelerator"], "V5E1")
            self.assertEqual(json.loads(out_file.read_text(encoding="utf-8")), arr)

            # Also verify --out works in human table mode
            human_out_file = Path(tmpdir) / "all_human.json"
            rc_hum_out, out_hum_out, _ = self._run_cli(
                [
                    "list",
                    "--out",
                    str(human_out_file),
                    "--acc-tok",
                    "tok-ok",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc_hum_out, 0)
            self.assertIn("Saved 3 runtime record(s)", out_hum_out)
            self.assertEqual(len(json.loads(human_out_file.read_text(encoding="utf-8"))), 3)

        # Filter by --var accepting VARIANT_GPU and lowercase cpu + --names
        rc_var1, out_var1, _ = self._run_cli(
            [
                "list",
                "--var",
                "VARIANT_GPU",
                "--names",
                "--acc-tok",
                "tok-ok",
                "--api",
                self.base_url,
            ]
        )
        self.assertEqual(rc_var1, 0)
        self.assertEqual(out_var1.strip().splitlines(), ["runtimes/rt-gpu-t4"])

        rc_var2, out_var2, _ = self._run_cli(
            [
                "list",
                "--var",
                "tpu",
                "--names",
                "--acc-tok",
                "tok-ok",
                "--api",
                self.base_url,
            ]
        )
        self.assertEqual(rc_var2, 0)
        self.assertEqual(out_var2.strip().splitlines(), ["runtimes/rt-tpu-v5e1"])

        # -j and --names are mutually exclusive
        with mock.patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                crm.parse_args(["list", "-j", "--names"])
        self.assertEqual(ctx.exception.code, 2)

    def test_get_by_full_name_bare_id_and_json_file(self) -> None:
        self.state.set_runtimes(
            [
                {
                    "name": "runtimes/rt-gpu-1",
                    "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                    "state": "RUNNING",
                    "createTime": "2026-06-01T08:00:00Z",
                    "connectionInfo": {"url": "http://proxy", "token": "tok", "expireTime": _future_iso(1)},
                },
                {
                    "name": "runtimes/rt-tpu-2",
                    "spec": {"accelerator": "V6E1", "shape": "SHAPE_STANDARD"},
                    "state": "RUNNING",
                },
            ]
        )

        # 1) Full resource name (human output)
        rc1, out1, err1 = self._run_cli(
            ["get", "runtimes/rt-gpu-1", "--acc-tok", "tok-ok", "--api", self.base_url]
        )
        self.assertEqual(rc1, 0, msg=err1)
        self.assertIn("runtimes/rt-gpu-1", out1)
        self.assertIn("L4", out1)
        self.assertIn("GPU", out1)
        self.assertIn("--existing-runtime runtimes/rt-gpu-1", out1)

        # 2) Bare ID via `inspect` alias with `-j`
        rc2, out2, err2 = self._run_cli(
            ["get", "rt-tpu-2", "-j", "--acc-tok", "tok-ok", "--api", self.base_url]
        )
        self.assertEqual(rc2, 0, msg=err2)
        parsed2 = json.loads(out2)
        self.assertEqual(parsed2["name"], "runtimes/rt-tpu-2")
        self.assertEqual(parsed2["runtime_id"], "rt-tpu-2")
        self.assertEqual(parsed2["variant"], "TPU")
        self.assertEqual(parsed2["accelerator"], "V6E1")

        # 3) JSON file containing single dict & 1-element list & error on 2-element list / missing file
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dict_file = tmp / "rt.json"
            dict_file.write_text(json.dumps({"name": "runtimes/rt-gpu-1"}), encoding="utf-8")
            one_list_file = tmp / "one.json"
            one_list_file.write_text(json.dumps([{"name": "runtimes/rt-tpu-2"}]), encoding="utf-8")
            two_list_file = tmp / "two.json"
            two_list_file.write_text(
                json.dumps([{"name": "runtimes/rt-gpu-1"}, {"name": "runtimes/rt-tpu-2"}]),
                encoding="utf-8",
            )

            rc3, out3, err3 = self._run_cli(
                ["get", str(dict_file), "-j", "--acc-tok", "tok-ok", "--api", self.base_url]
            )
            self.assertEqual(rc3, 0, msg=err3)
            self.assertEqual(json.loads(out3)["name"], "runtimes/rt-gpu-1")

            rc4, out4, err4 = self._run_cli(
                ["get", str(one_list_file), "-j", "--acc-tok", "tok-ok", "--api", self.base_url]
            )
            self.assertEqual(rc4, 0, msg=err4)
            self.assertEqual(json.loads(out4)["name"], "runtimes/rt-tpu-2")

            self.state.calls.clear()
            rc5, _, err5 = self._run_cli(
                ["get", str(two_list_file), "--acc-tok", "tok-ok", "--api", self.base_url]
            )
            self.assertEqual(rc5, 1)
            self.assertIn("ERROR:", err5)
            self.assertEqual(self.state.calls, [])

            rc6, _, err6 = self._run_cli(
                ["get", str(tmp / "missing.json"), "--acc-tok", "tok-ok", "--api", self.base_url]
            )
            self.assertEqual(rc6, 1)
            self.assertIn("not found", err6.lower())
            self.assertEqual(self.state.calls, [])

    def test_release_single_multiple_bare_ids_json_file_and_dedup(self) -> None:
        self.state.delete_lro_runtimes.add("runtimes/rt-2")
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            list_file = tmp / "active.json"
            list_file.write_text(
                json.dumps(
                    [
                        {"name": "runtimes/rt-2"},
                        {"name": "runtimes/rt-3"},
                    ]
                ),
                encoding="utf-8",
            )
            single_file = tmp / "one.json"
            single_file.write_text(json.dumps({"name": "runtimes/rt-1"}), encoding="utf-8")

            with mock.patch("vision_training.start_training.time.sleep"):
                rc, out, err = self._run_cli(
                    [
                        "release",
                        "rt-1",
                        "runtimes/rt-1",
                        str(list_file),
                        str(single_file),
                        "rt-3",
                        "-j",
                        "--acc-tok",
                        "tok-ok",
                        "--api",
                        self.base_url,
                    ]
                )
            self.assertEqual(rc, 0, msg=err)
            payload = json.loads(out)
            self.assertEqual(payload, {"released": ["runtimes/rt-1", "runtimes/rt-2", "runtimes/rt-3"], "failed": []})
            # Order preserved and each unique runtime deleted exactly once
            self.assertEqual(self.state.deleted_runtimes, ["runtimes/rt-1", "runtimes/rt-2", "runtimes/rt-3"])
            # Delete LRO for rt-2 was awaited until done=True
            self.assertEqual(self.state.delete_op_polls.get("operations/op-delete-runtimes-rt-2"), 2)

        # Single target via `delete` alias in human mode
        self.state.deleted_runtimes.clear()
        rc_del, out_del, err_del = self._run_cli(
            ["release", "runtimes/rt-solo", "--acc-tok", "tok-ok", "--api", self.base_url]
        )
        self.assertEqual(rc_del, 0, msg=err_del)
        self.assertEqual(self.state.deleted_runtimes, ["runtimes/rt-solo"])
        self.assertIn("Released Colab runtime: runtimes/rt-solo", out_del)

    def test_release_all_with_and_without_filters_and_zero_matches(self) -> None:
        self.state.set_runtimes(
            [
                {"name": "runtimes/rt-t4", "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4"}},
                {"name": "runtimes/rt-l4", "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "L4"}},
                {"name": "runtimes/rt-v5e1", "spec": {"accelerator": "V5E1"}},
            ]
        )

        # 1) -a with --accel filter
        rc1, out1, err1 = self._run_cli(
            [
                "release",
                "-a",
                "--accel",
                "v5e1",
                "-j",
                "--acc-tok",
                "tok-ok",
                "--api",
                self.base_url,
            ]
        )
        self.assertEqual(rc1, 0, msg=err1)
        self.assertEqual(json.loads(out1), {"released": ["runtimes/rt-v5e1"], "failed": []})
        self.assertEqual(self.state.deleted_runtimes, ["runtimes/rt-v5e1"])

        # 2) -a with --var filter
        self.state.deleted_runtimes.clear()
        rc2, out2, err2 = self._run_cli(
            [
                "release",
                "-a",
                "--var",
                "VARIANT_GPU",
                "-j",
                "--acc-tok",
                "tok-ok",
                "--api",
                self.base_url,
            ]
        )
        self.assertEqual(rc2, 0, msg=err2)
        self.assertEqual(json.loads(out2), {"released": ["runtimes/rt-t4", "runtimes/rt-l4"], "failed": []})
        self.assertEqual(self.state.deleted_runtimes, ["runtimes/rt-t4", "runtimes/rt-l4"])

        # 3) -a without filters releases everything
        self.state.deleted_runtimes.clear()
        rc3, out3, err3 = self._run_cli(
            ["release", "-a", "--acc-tok", "tok-ok", "--api", self.base_url]
        )
        self.assertEqual(rc3, 0, msg=err3)
        self.assertEqual(
            self.state.deleted_runtimes,
            ["runtimes/rt-t4", "runtimes/rt-l4", "runtimes/rt-v5e1"],
        )
        self.assertIn("3 released, 0 failed", out3)

        # 4) -a with 0 matches returns exit code 0 in both JSON and human modes
        self.state.deleted_runtimes.clear()
        rc4, out4, err4 = self._run_cli(
            [
                "release",
                "-a",
                "--accel",
                "H100",
                "-j",
                "--acc-tok",
                "tok-ok",
                "--api",
                self.base_url,
            ]
        )
        self.assertEqual(rc4, 0, msg=err4)
        self.assertEqual(json.loads(out4), {"released": [], "failed": []})
        self.assertEqual(self.state.deleted_runtimes, [])

        rc5, out5, err5 = self._run_cli(
            [
                "release",
                "-a",
                "--accel",
                "H100",
                "--acc-tok",
                "tok-ok",
                "--api",
                self.base_url,
            ]
        )
        self.assertEqual(rc5, 0, msg=err5)
        self.assertIn("No matching active Colab runtimes to release", out5)

    def test_release_partial_failure_and_validation_errors(self) -> None:
        # 1) Partial failure -> exit code 1, valid JSON output with released & failed
        self.state.delete_failures["runtimes/rt-bad"] = (500, "internal delete failure")
        rc_j, out_j, _ = self._run_cli(
            [
                "release",
                "rt-ok",
                "rt-bad",
                "-j",
                "--acc-tok",
                "tok-ok",
                "--api",
                self.base_url,
            ]
        )
        self.assertEqual(rc_j, 1)
        parsed = json.loads(out_j)
        self.assertEqual(parsed["released"], ["runtimes/rt-ok"])
        self.assertEqual(len(parsed["failed"]), 1)
        self.assertEqual(parsed["failed"][0]["name"], "runtimes/rt-bad")
        self.assertIn("HTTP 500", parsed["failed"][0]["error"])

        # Partial failure in human mode -> exit code 1, error on stderr
        rc_h, out_h, err_h = self._run_cli(
            [
                "release",
                "rt-ok",
                "rt-bad",
                "--acc-tok",
                "tok-ok",
                "--api",
                self.base_url,
            ]
        )
        self.assertEqual(rc_h, 1)
        self.assertIn("Released Colab runtime: runtimes/rt-ok", out_h)
        self.assertIn("Failed to release runtimes/rt-bad", err_h)

        # 2) Validation errors must return exit code 1 without network calls
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_json = Path(tmpdir) / "empty.json"
            empty_json.write_text("[]", encoding="utf-8")
            invalid_cases = (
                ["release"],  # missing targets and no -a
                ["release", "rt-1", "-a"],  # conflicting target + -a
                ["release", "rt-1", "--accel", "T4"],  # filter without -a
                ["release", "rt-1", "--var", "GPU"],  # filter without -a
                ["release", "rt-1", "--wait-t", "0"],
                ["release", "rt-1", "--wait-t", "-5"],
                ["release", "rt-1", "--wait-t", "nan"],
                ["release", "rt-1", "--wait-t", "inf"],
                ["release", str(empty_json)],
            )
            for cmd in invalid_cases:
                self.state.calls.clear()
                rc, out, err = self._run_cli(
                    [*cmd, "--acc-tok", "tok-ok", "--api", self.base_url]
                )
                self.assertEqual(rc, 1, msg=f"Expected rc=1 for cmd={cmd}")
                self.assertEqual(out, "")
                self.assertIn("ERROR:", err)
                self.assertEqual(self.state.calls, [], msg=f"Should not call network for cmd={cmd}")

    def test_specs_human_and_json(self) -> None:
        rc1, out1, err1 = self._run_cli(
            ["specs", "--acc-tok", "tok-ok", "--api", self.base_url]
        )
        self.assertEqual(rc1, 0, msg=err1)
        self.assertIn("Available Google Colab Runtime Specs:", out1)
        self.assertIn("V5E1", out1)
        self.assertIn("V6E1", out1)
        self.assertIn("T4", out1)

        rc2, out2, err2 = self._run_cli(
            ["specs", "-j", "--acc-tok", "tok-ok", "--api", self.base_url]
        )
        self.assertEqual(rc2, 0, msg=err2)
        parsed = json.loads(out2)
        self.assertEqual(len(parsed), len(self.state.specs_payload))
        accelerators = [item["key"]["accelerator"] for item in parsed]
        self.assertIn("V5E1", accelerators)
        self.assertIn("V6E1", accelerators)
        self.assertIn("A100", accelerators)

    def test_direct_script_and_module_cli_invocation(self) -> None:
        script_path = VISION_DIR / "colab_runtime_manager.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            # Direct script invocation even from an external working directory
            proc_script = subprocess.run(
                [sys.executable, str(script_path), "--help"],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_script.returncode, 0, msg=proc_script.stderr)
            self.assertIn("acquire", proc_script.stdout)
            self.assertIn("release", proc_script.stdout)

        # Module invocation from repository root
        proc_mod = subprocess.run(
            [sys.executable, "-m", "vision_training.colab_runtime_manager", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_mod.returncode, 0, msg=proc_mod.stderr)
        self.assertIn("acquire", proc_mod.stdout)
        self.assertIn("specs", proc_mod.stdout)

    def test_reuses_start_training_primitives(self) -> None:
        self.assertIs(crm.COLAB_API_BASE, start_training.COLAB_API_BASE)
        self.assertIs(crm.ColabApiError, start_training.ColabApiError)
        self.assertIs(crm.ColabRestClient, start_training.ColabRestClient)
        self.assertIs(crm._create_rest_client, start_training._create_rest_client)
        self.assertIs(crm.provision_runtime_with_wait, start_training.provision_runtime_with_wait)
        self.assertIs(crm.print_runtime_specs, start_training.print_runtime_specs)
        self.assertIs(crm.is_retryable_provisioning_error, start_training.is_retryable_provisioning_error)

    def test_cross_module_handoff_to_start_training_end_to_end(self) -> None:
        """Verify colab_runtime_manager outputs feed start_training --existing-runtime end-to-end."""
        oauth_token = "secret-oauth-token-cross-mod"
        proxy_token = "secret-proxy-token-cross-mod"
        self.state.sync_lifecycle_to_list = True
        self.state.proxy_token = proxy_token

        ws = _LoopbackKernelWsServer(
            proxy_token,
            fail_execution=False,
            stdout_text="Cross-module TPU training ok\n",
        )
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                acquired_file = tmp / "acquired_runtime.json"
                listed_file = tmp / "listed_runtimes.json"

                # 1) Acquire TPU runtime via colab_runtime_manager.main (--fore --out + -j)
                rc_acq, out_acq, err_acq = self._run_cli(
                    [
                        "acquire",
                        "--fore",
                        "--accel",
                        "V5E1",
                        "--out",
                        str(acquired_file),
                        "-j",
                        "--acc-tok",
                        oauth_token,
                        "--api",
                        self.base_url,
                    ]
                )
                self.assertEqual(rc_acq, 0, msg=err_acq)
                acquired_rec = json.loads(out_acq)
                expected_name = "runtimes/rt-created-1"
                self.assertEqual(acquired_rec["name"], expected_name)
                self.assertEqual(acquired_rec["variant"], "TPU")
                self.assertEqual(acquired_rec["accelerator"], "V5E1")
                self.assertEqual(self.state.deleted_runtimes, [])
                self.assertTrue(acquired_file.is_file())
                acquired_raw = acquired_file.read_text(encoding="utf-8")
                self.assertEqual(json.loads(acquired_raw), acquired_rec)
                for text in (out_acq, err_acq, acquired_raw):
                    self.assertNotIn(oauth_token, text)
                    self.assertNotIn(proxy_token, text)

                # 2) Query via colab_runtime_manager.main list --out and list --names
                rc_list, out_list, err_list = self._run_cli(
                    [
                        "list",
                        "--out",
                        str(listed_file),
                        "-j",
                        "--acc-tok",
                        oauth_token,
                        "--api",
                        self.base_url,
                    ]
                )
                self.assertEqual(rc_list, 0, msg=err_list)
                listed_recs = json.loads(out_list)
                self.assertEqual(len(listed_recs), 1)
                self.assertEqual(listed_recs[0]["name"], expected_name)
                listed_raw = listed_file.read_text(encoding="utf-8")
                self.assertEqual(json.loads(listed_raw), listed_recs)
                for text in (out_list, err_list, listed_raw):
                    self.assertNotIn(oauth_token, text)
                    self.assertNotIn(proxy_token, text)

                rc_names, out_names, err_names = self._run_cli(
                    [
                        "list",
                        "--names",
                        "--acc-tok",
                        oauth_token,
                        "--api",
                        self.base_url,
                    ]
                )
                self.assertEqual(rc_names, 0, msg=err_names)
                runtime_name_from_cli = out_names.strip()
                self.assertEqual(runtime_name_from_cli, expected_name)
                for text in (out_names, err_names):
                    self.assertNotIn(oauth_token, text)
                    self.assertNotIn(proxy_token, text)

                # 3) Feed all three outputs directly into start_training.resolve_existing_runtime
                rest_client = start_training.ColabRestClient(
                    access_token=oauth_token,
                    base_url=self.base_url,
                )
                self.state.calls.clear()
                for target_spec in (str(acquired_file), str(listed_file), runtime_name_from_cli):
                    resolved = start_training.resolve_existing_runtime(rest_client, target_spec)
                    self.assertEqual(resolved["name"], expected_name)
                    self.assertIn("connectionInfo", resolved)
                    self.assertEqual(start_training._extract_runtime_variant(resolved), "TPU")
                self.assertFalse(
                    any(m == "POST" and p == "/v1beta/runtimes" for m, p, _, _ in self.state.calls)
                )
                self.assertFalse(
                    any(m == "DELETE" and p.startswith("/v1beta/runtimes/") for m, p, _, _ in self.state.calls)
                )

                # 4) Feed all three outputs directly into start_training.main(["--existing-runtime", ...])
                data_dir = tmp / "data_set"
                (data_dir / "tile" / "1m").mkdir(parents=True)
                (data_dir / "tile" / "1m" / "a.png").write_bytes(_build_minimal_png_bytes())

                expected_keep_line = (
                    f"Keeping externally managed Colab runtime alive: {expected_name} "
                    f"(release via vision_training/colab_runtime_manager.py release {expected_name})"
                )

                cases = [
                    ("acquired_json", str(acquired_file), False, 0),
                    ("listed_json", str(listed_file), False, 0),
                    ("names_only_fail", runtime_name_from_cli, True, 1),
                ]
                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "_ws_channels_url",
                    lambda _self, k, s: f"ws://127.0.0.1:{ws.port}/api/kernels/{k}/channels?session_id={s}",
                ):
                    for label, existing_arg, should_fail, expected_rc in cases:
                        self.state.calls.clear()
                        self.state.deleted_runtimes.clear()
                        self.state.deleted_sessions.clear()
                        ws.fail_execution = should_fail
                        ws.fail_on_substring = "RUNTIME_VARIANT" if should_fail else None
                        ws.received_code = ""
                        ws.received_codes.clear()

                        build_dir = tmp / f"build_{label}"
                        out_dir = tmp / f"out_{label}"
                        train_out = io.StringIO()
                        train_err = io.StringIO()
                        with mock.patch.object(sys, "stdout", train_out), mock.patch.object(
                            sys, "stderr", train_err
                        ):
                            rc_train = start_training.main(
                                [
                                    "--config",
                                    "vision_training/configs/gpu_100epochs.json",
                                    "--stage",
                                    "tile",
                                    "--existing-runtime",
                                    existing_arg,
                                    "--data-dir",
                                    str(data_dir),
                                    "--build-dir",
                                    str(build_dir),
                                    "--output-dir",
                                    str(out_dir),
                                    "--access-token",
                                    oauth_token,
                                    "--api-base-url",
                                    self.base_url,
                                ]
                            )

                        stdout_text = train_out.getvalue()
                        stderr_text = train_err.getvalue()
                        self.assertEqual(rc_train, expected_rc, msg=f"{label}: {stderr_text}")
                        self.assertIn("RUNTIME_VARIANT = 'TPU'", ws.received_code)
                        self.assertFalse(
                            any(m == "POST" and p == "/v1beta/runtimes" for m, p, _, _ in self.state.calls),
                            msg=f"{label}: training must not call create_runtime",
                        )
                        self.assertFalse(
                            any(p == "/v1beta/runtimespecs" for _, p, _, _ in self.state.calls),
                            msg=f"{label}: training must not call list_runtime_specs",
                        )
                        self.assertFalse(
                            any(
                                m == "DELETE" and p.startswith("/v1beta/runtimes/")
                                for m, p, _, _ in self.state.calls
                            ),
                            msg=f"{label}: training must not call delete_runtime",
                        )
                        self.assertEqual(self.state.deleted_runtimes, [])
                        train_sessions = [
                            s["id"] for s in self.state.created_sessions if s["name"] == "mahjong_cnn_training.ipynb"
                        ]
                        self.assertEqual(len(self.state.deleted_sessions), 1)
                        self.assertEqual(self.state.deleted_sessions, train_sessions[-1:])
                        self.assertIn(expected_keep_line, stdout_text)
                        for text in (stdout_text, stderr_text):
                            self.assertNotIn(oauth_token, text)
                            self.assertNotIn(proxy_token, text)
                        if expected_rc == 0:
                            self.assertTrue((out_dir / "tile_cnn.onnx").is_file())

                # 5) Explicitly release via colab_runtime_manager.main using acquired --out
                rc_rel, out_rel, err_rel = self._run_cli(
                    [
                        "release",
                        str(acquired_file),
                        "-j",
                        "--acc-tok",
                        oauth_token,
                        "--api",
                        self.base_url,
                    ]
                )
                self.assertEqual(rc_rel, 0, msg=err_rel)
                self.assertEqual(json.loads(out_rel), {"released": [expected_name], "failed": []})
                self.assertEqual(self.state.deleted_runtimes, [expected_name])
                for text in (out_rel, err_rel):
                    self.assertNotIn(oauth_token, text)
                    self.assertNotIn(proxy_token, text)

                rc_after, out_after, err_after = self._run_cli(
                    [
                        "list",
                        "-j",
                        "--acc-tok",
                        oauth_token,
                        "--api",
                        self.base_url,
                    ]
                )
                self.assertEqual(rc_after, 0, msg=err_after)
                self.assertEqual(json.loads(out_after), [])
        finally:
            ws.close()

    def test_acquire_daemon_default_writes_log_out_file_and_never_leaks_token(self) -> None:
        secret_token = "tok-daemon-secret-never-leak"
        self.state.sync_lifecycle_to_list = True
        self.state.create_runtime_responses = [
            (429, {"error": {"code": 429, "message": "CreateAssignment: generic::resource_exhausted"}}),
        ]

        with self._daemon_tmpdir() as tmpdir:
            tmp = Path(tmpdir)
            state_dir = tmp / "rm_state"
            log_file = tmp / "custom_logs" / "v5e1_acquire.log"
            out_file = tmp / "acquired_daemon.json"
            self.addCleanup(self._cleanup_state_daemons, state_dir)

            rc, out, err = self._run_cli(
                [
                    "acquire",
                    "--accel",
                    "V5E1",
                    "--wait-i",
                    "0.05",
                    "--wait-r",
                    "5",
                    "--state",
                    str(state_dir),
                    "--log",
                    str(log_file),
                    "--out",
                    str(out_file),
                    "-j",
                    "--acc-tok",
                    secret_token,
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc, 0, msg=err)
            launch_info = json.loads(out)
            job_id = launch_info["job_id"]
            self.assertIsInstance(launch_info["pid"], int)
            self.assertEqual(launch_info["log_file"], str(log_file.resolve()))
            self.assertEqual(launch_info["out_file"], str(out_file.resolve()))
            self.assertNotIn(secret_token, out)
            self.assertNotIn(secret_token, err)

            # Poll acquire-status until daemon finishes provisioning
            deadline = time.monotonic() + 10.0
            status_rec = None
            while time.monotonic() < deadline:
                rc_st, out_st, err_st = self._run_cli(
                    [
                        "status",
                        job_id,
                        "--state",
                        str(state_dir),
                        "-j",
                    ]
                )
                self.assertEqual(rc_st, 0, msg=err_st)
                status_rec = json.loads(out_st)
                if status_rec["effective_status"] in ("succeeded", "failed", "stopped", "exited"):
                    break
                time.sleep(0.05)

            self.assertIsNotNone(status_rec)
            self.assertEqual(status_rec["effective_status"], "succeeded", msg=str(status_rec))
            self.assertEqual(status_rec["current_attempt"], 2)
            self.assertEqual(status_rec["total_attempts"], 6)
            self.assertEqual(status_rec["status_display"], "succeeded (2/6)")
            self.assertFalse(status_rec["alive"])
            self.assertEqual(status_rec["runtime"]["name"], "runtimes/rt-created-1")
            self.assertEqual(status_rec["runtime"]["variant"], "TPU")
            self.assertEqual(status_rec["runtime"]["accelerator"], "V5E1")
            self.assertEqual(self.state.deleted_runtimes, [])

            # Human-readable table & detail outputs show `succeeded (2/6)` in STATUS / status
            rc_tbl, out_tbl, err_tbl = self._run_cli(
                ["status", "--state", str(state_dir)]
            )
            self.assertEqual(rc_tbl, 0, msg=err_tbl)
            self.assertIn("succeeded (2/6)", out_tbl)
            rc_det, out_det, err_det = self._run_cli(
                ["status", job_id, "--state", str(state_dir)]
            )
            self.assertEqual(rc_det, 0, msg=err_det)
            self.assertIn("succeeded (2/6)", out_det)

            # Log file contains start, retry, and succeeded records without token
            self.assertTrue(log_file.is_file())
            log_text = log_file.read_text(encoding="utf-8")
            self.assertIn("[START ", log_text)
            self.assertIn("[Retry 1/5]", log_text)
            self.assertIn("[SUCCEEDED ", log_text)
            self.assertIn("runtimes/rt-created-1", log_text)
            self.assertNotIn(secret_token, log_text)
            self.assertNotIn("secret-proxy-token", log_text)

            # State JSON also never leaks secrets
            state_raw = Path(status_rec["state_file"]).read_text(encoding="utf-8")
            self.assertNotIn(secret_token, state_raw)
            self.assertNotIn("secret-proxy-token", state_raw)

            # Saved --out feeds directly into start_training.resolve_existing_runtime
            self.assertTrue(out_file.is_file())
            rest_client = start_training.ColabRestClient(
                access_token=secret_token,
                base_url=self.base_url,
            )
            resolved = start_training.resolve_existing_runtime(rest_client, str(out_file))
            self.assertEqual(resolved["name"], "runtimes/rt-created-1")

    def test_acquire_stop_flag_and_stop_acquire_subcommand(self) -> None:
        self.state.sticky_create_runtime_response = (
            429,
            {"error": {"code": 429, "message": "CreateAssignment: generic::resource_exhausted"}},
        )

        with self._daemon_tmpdir() as tmpdir:
            tmp = Path(tmpdir)
            state_dir = tmp / "rm_state"
            self.addCleanup(self._cleanup_state_daemons, state_dir)

            # 1) Launch first retrying background acquire (human launch output)
            rc1, out1, err1 = self._run_cli(
                [
                    "acquire",
                    "--accel",
                    "V5E1",
                    "--wait-i",
                    "5",
                    "--wait-r",
                    "50",
                    "--state",
                    str(state_dir),
                    "--acc-tok",
                    "tok-stop-1",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc1, 0, msg=err1)
            self.assertIn("Started background Colab runtime acquisition daemon:", out1)
            self.assertIn("colab_runtime_manager.py status ", out1)
            self.assertIn("colab_runtime_manager.py stop ", out1)

            # Poll briefly until attempt 1 has started, then verify human table displays running (<n>/51)
            deadline_run = time.monotonic() + 3.0
            running_jobs: list[dict] = []
            while time.monotonic() < deadline_run:
                rc_list1, out_list1, _ = self._run_cli(
                    ["status", "--run", "--state", str(state_dir), "-j"]
                )
                self.assertEqual(rc_list1, 0)
                running_jobs = json.loads(out_list1)
                if running_jobs and int(running_jobs[0].get("current_attempt") or 0) >= 1:
                    break
                time.sleep(0.05)

            self.assertEqual(len(running_jobs), 1)
            job1_id = running_jobs[0]["job_id"]
            job1_pid = running_jobs[0]["pid"]
            job1_log = Path(running_jobs[0]["log_file"])
            job1_attempt = running_jobs[0]["current_attempt"]
            self.assertGreaterEqual(job1_attempt, 1)
            self.assertEqual(running_jobs[0]["total_attempts"], 51)
            self.assertEqual(running_jobs[0]["status_display"], f"running ({job1_attempt}/51)")
            self.assertTrue(crm._is_pid_alive(job1_pid))
            daemon_pid = _daemon_pid(state_dir)
            self.assertIsInstance(daemon_pid, int)
            self.assertTrue(crm._is_pid_alive(daemon_pid))
            self.assertEqual(running_jobs[0].get("daemon_pid"), daemon_pid)
            self.assertTrue(running_jobs[0].get("daemon_alive"))
            self.assertTrue(running_jobs[0]["alive"])

            rc_tbl_run, out_tbl_run, err_tbl_run = self._run_cli(
                ["status", "--state", str(state_dir)]
            )
            self.assertEqual(rc_tbl_run, 0, msg=err_tbl_run)
            self.assertIn(f"running ({job1_attempt}/51)", out_tbl_run)

            # 2) Stop single running job via `acquire -s` without needing --job
            rc_stop1, out_stop1, err_stop1 = self._run_cli(
                [
                    "acquire",
                    "-s",
                    "--state",
                    str(state_dir),
                    "-j",
                ]
            )
            self.assertEqual(rc_stop1, 0, msg=err_stop1)
            stop_payload1 = json.loads(out_stop1)
            self.assertEqual(len(stop_payload1["stopped"]), 1)
            self.assertEqual(stop_payload1["stopped"][0]["job_id"], job1_id)
            self.assertEqual(stop_payload1["failed"], [])
            # `stop` cancels only the in-flight acquire job: the singleton daemon stays alive
            self.assertTrue(crm._is_pid_alive(daemon_pid))
            self.assertEqual(_daemon_pid(state_dir), daemon_pid)
            self.assertEqual(self.state.deleted_runtimes, [])

            rc_st1, out_st1, _ = self._run_cli(
                ["status", job1_id, "--state", str(state_dir), "-j"]
            )
            self.assertEqual(rc_st1, 0)
            st1_rec = json.loads(out_st1)
            self.assertEqual(st1_rec["effective_status"], "stopped")
            self.assertFalse(st1_rec["alive"])
            self.assertTrue(st1_rec.get("daemon_alive"))
            stopped_attempt = st1_rec["current_attempt"]
            self.assertGreaterEqual(stopped_attempt, 1)
            self.assertEqual(st1_rec["total_attempts"], 51)
            self.assertEqual(st1_rec["status_display"], f"stopped ({stopped_attempt}/51)")
            self.assertIn("[STOPPED ", job1_log.read_text(encoding="utf-8"))

            rc_tbl_stop, out_tbl_stop, _ = self._run_cli(
                ["status", "--state", str(state_dir)]
            )
            self.assertEqual(rc_tbl_stop, 0)
            self.assertIn(f"stopped ({stopped_attempt}/51)", out_tbl_stop)

            # Stopping an already-stopped job explicitly via stop-acquire reports already_stopped & exits 0
            rc_again, out_again, err_again = self._run_cli(
                ["stop", job1_id, "--state", str(state_dir), "-j"]
            )
            self.assertEqual(rc_again, 0, msg=err_again)
            again_payload = json.loads(out_again)
            self.assertEqual(again_payload["stopped"], [])
            self.assertEqual(len(again_payload["already_stopped"]), 1)
            self.assertEqual(again_payload["already_stopped"][0]["job_id"], job1_id)

            # 3) Launch two concurrent retrying daemons (V5E1 and L4)
            rc_a, out_a, err_a = self._run_cli(
                [
                    "acquire",
                    "--accel",
                    "V5E1",
                    "--wait-i",
                    "5",
                    "--wait-r",
                    "50",
                    "--state",
                    str(state_dir),
                    "-j",
                    "--acc-tok",
                    "tok-a",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc_a, 0, msg=err_a)
            job_a = json.loads(out_a)["job_id"]

            rc_b, out_b, err_b = self._run_cli(
                [
                    "acquire",
                    "--accel",
                    "L4",
                    "--wait-i",
                    "5",
                    "--wait-r",
                    "50",
                    "--state",
                    str(state_dir),
                    "-j",
                    "--acc-tok",
                    "tok-b",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc_b, 0, msg=err_b)
            job_b = json.loads(out_b)["job_id"]

            # Ambiguous `acquire -s` without --job or -a fails with exit 1 listing candidates
            rc_ambig, _, err_ambig = self._run_cli(
                ["acquire", "-s", "--state", str(state_dir)]
            )
            self.assertEqual(rc_ambig, 1)
            self.assertIn(job_a, err_ambig)
            self.assertIn(job_b, err_ambig)

            # Filtered `acquire -s --accel L4` stops only job_b
            rc_filt, out_filt, err_filt = self._run_cli(
                ["acquire", "-s", "--accel", "L4", "--state", str(state_dir), "-j"]
            )
            self.assertEqual(rc_filt, 0, msg=err_filt)
            filt_payload = json.loads(out_filt)
            self.assertEqual([x["job_id"] for x in filt_payload["stopped"]], [job_b])

            # `stop-acquire -a` stops the remaining job_a (human output)
            rc_all, out_all, err_all = self._run_cli(
                ["stop", "-a", "--state", str(state_dir)]
            )
            self.assertEqual(rc_all, 0, msg=err_all)
            self.assertIn(job_a, out_all)

            # Stopping when 0 jobs running returns exit 0 cleanly
            rc_none, out_none, _ = self._run_cli(["stop", "--state", str(state_dir)])
            self.assertEqual(rc_none, 0)
            self.assertIn("No running acquire daemon jobs found", out_none)

            # All acquire jobs were stopped, yet the SAME singleton daemon is still alive
            for jid in (job_a, job_b):
                rc_j, out_j, _ = self._run_cli(["status", jid, "--state", str(state_dir), "-j"])
                self.assertEqual(rc_j, 0)
                rec_j = json.loads(out_j)
                self.assertEqual(rec_j["effective_status"], "stopped")
                self.assertFalse(rec_j["alive"])
            self.assertTrue(crm._is_pid_alive(daemon_pid))
            self.assertEqual(_daemon_pid(state_dir), daemon_pid)
            self.assertEqual(self.state.deleted_runtimes, [])

            # 4) `exit` shuts the singleton daemon down cleanly
            rc_exit, out_exit, err_exit = self._run_cli(
                ["exit", "--state", str(state_dir), "-j", *self._auth()]
            )
            self.assertEqual(rc_exit, 0, msg=err_exit)
            exit_payload = json.loads(out_exit)
            self.assertTrue(exit_payload["daemon_exited"])
            self.assertEqual(exit_payload["daemon_pid"], daemon_pid)
            self.assertTrue(_wait_pid_gone(daemon_pid, timeout=10.0))
            self.assertFalse((state_dir / "daemon.json").exists())
            self.assertFalse((state_dir / "daemon.lock").exists())
            self.assertEqual(self.state.deleted_runtimes, [])

    def test_acquire_daemon_failure_records_error_in_log_and_state(self) -> None:
        self.state.sticky_create_runtime_response = (
            403,
            {"error": {"code": 403, "message": "Permission denied for resource"}},
        )

        with self._daemon_tmpdir() as tmpdir:
            state_dir = Path(tmpdir) / "rm_state"
            self.addCleanup(self._cleanup_state_daemons, state_dir)

            rc, out, err = self._run_cli(
                [
                    "acquire",
                    "--accel",
                    "V6E1",
                    "--wait-r",
                    "5",
                    "--state",
                    str(state_dir),
                    "-j",
                    "--acc-tok",
                    "tok-403",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc, 0, msg=err)
            job_id = json.loads(out)["job_id"]

            deadline = time.monotonic() + 10.0
            rec = None
            while time.monotonic() < deadline:
                rc_st, out_st, _ = self._run_cli(
                    ["status", job_id, "--state", str(state_dir), "-j"]
                )
                self.assertEqual(rc_st, 0)
                rec = json.loads(out_st)
                if rec["effective_status"] in ("succeeded", "failed", "stopped", "exited"):
                    break
                time.sleep(0.05)

            self.assertIsNotNone(rec)
            self.assertEqual(rec["effective_status"], "failed", msg=str(rec))
            self.assertEqual(rec["current_attempt"], 1)
            self.assertEqual(rec["total_attempts"], 6)
            self.assertEqual(rec["status_display"], "failed (1/6)")
            self.assertFalse(rec["alive"])
            self.assertIn("HTTP 403", rec["error"])
            log_text = Path(rec["log_file"]).read_text(encoding="utf-8")
            self.assertIn("[ERROR ", log_text)
            self.assertIn("HTTP 403", log_text)

            rc_tbl_fail, out_tbl_fail, _ = self._run_cli(
                ["status", "--state", str(state_dir)]
            )
            self.assertEqual(rc_tbl_fail, 0)
            self.assertIn("failed (1/6)", out_tbl_fail)

    def test_acquire_stop_and_daemon_flag_validation(self) -> None:
        with self._daemon_tmpdir() as tmpdir:
            state_dir = Path(tmpdir) / "rm_state"
            bad_cases = (
                ["acquire", "-s", "--fore", "--state", str(state_dir)],
                ["acquire", "-s", "--out", str(Path(tmpdir) / "x.json"), "--state", str(state_dir)],
                ["acquire", "-s", "--high", "--state", str(state_dir)],
                ["acquire", "-s", "--rt", "abc", "--state", str(state_dir)],
                ["acquire", "-s", "--log", str(Path(tmpdir) / "x.log"), "--state", str(state_dir)],
                ["acquire", "-s", "-a", "--job", "j1", "--state", str(state_dir)],
                ["acquire", "-s", "--job", "j1", "--accel", "T4", "--state", str(state_dir)],
                ["acquire", "-s", "--stop-t", "0", "--state", str(state_dir)],
                ["acquire", "-s", "--job", "does-not-exist", "--state", str(state_dir)],
                ["acquire", "--accel", "T4", "-a", "--state", str(state_dir)],
                ["acquire", "--accel", "T4", "--job", "j1", "--state", str(state_dir)],
                ["stop", "-a", "j1", "--state", str(state_dir)],
                ["stop", "j1", "--accel", "T4", "--state", str(state_dir)],
                ["stop", "--stop-t", "-1", "--state", str(state_dir)],
                ["status", "missing-job", "--state", str(state_dir)],
            )
            for argv in bad_cases:
                rc, _, err = self._run_cli(argv)
                self.assertEqual(rc, 1, msg=f"Expected rc=1 for argv={argv}")
                self.assertIn("ERROR:", err, msg=f"Expected ERROR message for argv={argv}")

    def test_acquire_foreground_with_log_file_and_status_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fg_log = tmp / "fg" / "acquire_fg.log"
            state_dir = tmp / "empty_state"
            rc, out, err = self._run_cli(
                [
                    "acquire",
                    "--fore",
                    "--accel",
                    "T4",
                    "--log",
                    str(fg_log),
                    "-j",
                    "--acc-tok",
                    "tok-fg",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc, 0, msg=err)
            parsed = json.loads(out)
            self.assertEqual(parsed["name"], "runtimes/rt-created-1")
            self.assertTrue(fg_log.is_file())
            fg_log_text = fg_log.read_text(encoding="utf-8")
            self.assertIn("Provisioning Colab runtime", fg_log_text)
            self.assertIn("runtimes/rt-created-1", fg_log_text)

            rc_empty, out_empty, _ = self._run_cli(["status", "--state", str(state_dir)])
            self.assertEqual(rc_empty, 0)
            self.assertIn("No acquire daemon jobs found.", out_empty)

    def test_refresh_job_record_legacy_attempt_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            job_file = Path(tmpdir) / "jobs" / "legacy_job.json"
            job_file.parent.mkdir(parents=True)
            job_file.write_text(
                json.dumps(
                    {
                        "job_id": "legacy_job",
                        "pid": 999999999,
                        "status": "stopped",
                        "accelerator": "V5E1",
                        "wait_retries": 10,
                        "log_file": str(Path(tmpdir) / "legacy.log"),
                    }
                ),
                encoding="utf-8",
            )
            refreshed = crm._refresh_job_record(job_file)
            self.assertIsNotNone(refreshed)
            self.assertEqual(refreshed["current_attempt"], 0)
            self.assertEqual(refreshed["total_attempts"], 11)
            self.assertEqual(refreshed["status_display"], "stopped (0/11)")
            table = crm._format_jobs_table([refreshed])
            self.assertIn("stopped (0/11)", table)

    def test_subcommands_are_single_name_with_no_aliases(self) -> None:
        parser = crm.build_parser()
        subparsers_actions = [
            action for action in parser._actions if getattr(action, "choices", None) is not None
        ]
        self.assertEqual(len(subparsers_actions), 1)
        self.assertEqual(
            set(subparsers_actions[0].choices.keys()),
            {
                "acquire",
                "stop",
                "status",
                "list",
                "get",
                "release",
                "specs",
                "long-keepalive",
                "cancel-long-keepalive",
                "exit",
            },
        )
        self.assertEqual(len(subparsers_actions[0].choices), 10)
        removed_aliases = (
            "create",
            "stop-acquire",
            "cancel-acquire",
            "acquire-status",
            "jobs",
            "ls",
            "inspect",
            "delete",
            "list-specs",
            "keepalive",
            "shutdown",
            "quit",
        )
        for alias in removed_aliases:
            with mock.patch.object(sys, "stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    crm.parse_args([alias])
            self.assertNotEqual(ctx.exception.code, 0, msg=f"Removed alias {alias!r} should fail")

    def test_acquire_default_wait_interval_and_100_total_attempts(self) -> None:
        parsed = crm.parse_args(["acquire", "--accel", "V5E1"])
        self.assertEqual(parsed.wait_interval, 3.0)
        self.assertEqual(parsed.wait_retries, 99)

        with self._daemon_tmpdir() as tmpdir:
            state_dir = Path(tmpdir) / "rm_state"
            self.addCleanup(self._cleanup_state_daemons, state_dir)

            rc, out, err = self._run_cli(
                [
                    "acquire",
                    "--accel",
                    "V5E1",
                    "--state",
                    str(state_dir),
                    "-j",
                    "--acc-tok",
                    "tok-defaults",
                    "--api",
                    self.base_url,
                ]
            )
            self.assertEqual(rc, 0, msg=err)
            launch_info = json.loads(out)
            self.assertEqual(launch_info["wait_interval"], 3.0)
            self.assertEqual(launch_info["wait_retries"], 99)
            self.assertEqual(launch_info["total_attempts"], 100)
            job_id = launch_info["job_id"]

            deadline = time.monotonic() + 10.0
            rec = None
            while time.monotonic() < deadline:
                rc_st, out_st, _ = self._run_cli(
                    ["status", job_id, "--state", str(state_dir), "-j"]
                )
                self.assertEqual(rc_st, 0)
                rec = json.loads(out_st)
                if rec["effective_status"] in ("succeeded", "failed", "stopped", "exited"):
                    break
                time.sleep(0.05)

            self.assertIsNotNone(rec)
            self.assertEqual(rec["effective_status"], "succeeded", msg=str(rec))
            self.assertEqual(rec["current_attempt"], 1)
            self.assertEqual(rec["total_attempts"], 100)
            self.assertEqual(rec["status_display"], "succeeded (1/100)")


_TORCH_IMPORT_RE = re.compile(r"\b(import|from)\s+(torch|torch_xla|torch_tpu)\b")


class TestKeepAliveAssets(unittest.TestCase):
    """Offline checks for the independent keep-alive dataset, config and training package."""

    def test_keepalive_constants(self) -> None:
        self.assertEqual(crm.DAEMON_STATE_FILENAME, "daemon.json")
        self.assertEqual(crm.DAEMON_LOCK_FILENAME, "daemon.lock")
        self.assertEqual(crm.DEFAULT_KEEPALIVE_INTERVAL, 300.0)
        self.assertEqual(crm.DEFAULT_LONG_KEEPALIVE_INTERVAL, 1800.0)
        self.assertEqual(crm.KEEPALIVE_HEARTBEAT_SESSION_NAME, _KEEPALIVE_HEARTBEAT_SESSION)
        self.assertEqual(crm.KEEPALIVE_TRAIN_SESSION_NAME, _KEEPALIVE_TRAIN_SESSION)
        self.assertEqual(
            Path(crm.DEFAULT_KEEPALIVE_DATA_DIR).resolve(), (VISION_DIR / "keepalive_data_set").resolve()
        )
        self.assertEqual(
            Path(crm.DEFAULT_KEEPALIVE_CONFIG).resolve(),
            (VISION_DIR / "configs" / "keepalive_detector_5epochs.json").resolve(),
        )

    def test_keepalive_dataset_covers_all_classes_with_split(self) -> None:
        import cv2
        import numpy as np
        from vision_training.cnn.constants import CLASSIFIER_CLASSES, TILE_CLASSES
        from vision_training.cnn.dataset import (
            scan_table_dataset,
            scan_tile_dataset,
            stratified_table_split,
            stratified_tile_split,
        )

        data_dir = VISION_DIR / "keepalive_data_set"
        self.assertTrue(data_dir.is_dir())
        # Canonical layout matching vision_training/data_set/: tile/ and table/ only
        self.assertEqual({p.name for p in data_dir.iterdir() if p.is_dir()}, {"tile", "table"})

        # 1) Tile dataset: all 38 classes, >=2 images per class, 15% stratified split
        tile_samples = scan_tile_dataset(data_dir)
        labels = {s.label for s in tile_samples}
        self.assertEqual(labels, set(CLASSIFIER_CLASSES))
        self.assertEqual(len(CLASSIFIER_CLASSES), 38)
        per_class_counts: dict[str, int] = {}
        for s in tile_samples:
            per_class_counts[s.label] = per_class_counts.get(s.label, 0) + 1
        for label in CLASSIFIER_CLASSES:
            self.assertGreaterEqual(per_class_counts.get(label, 0), 2, msg=f"class {label} needs >=2 samples")
        train, val = stratified_tile_split(tile_samples, val_ratio=0.15, seed=42)
        self.assertGreater(len(train), 0)
        self.assertGreater(len(val), 0)
        self.assertEqual({s.label for s in train}, set(CLASSIFIER_CLASSES))
        self.assertEqual({s.label for s in val}, set(CLASSIFIER_CLASSES))

        # 2) Table dataset: 5 non-empty + 1 empty real 796x597 frames with *_boxes.txt annotations
        table_dir = data_dir / "table"
        jpg_files = sorted(table_dir.glob("keepalive_*_raw.jpg"))
        box_files = sorted(table_dir.glob("keepalive_*_boxes.txt"))
        self.assertEqual(len(jpg_files), 6)
        self.assertEqual(len(box_files), 6)
        non_empty_frames = 0
        empty_frames = 0
        covered_table_labels: set[str] = set()
        for jpg_path, box_path in zip(jpg_files, box_files):
            img = cv2.imdecode(np.fromfile(str(jpg_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(img, msg=f"Failed to decode {jpg_path}")
            self.assertEqual(img.shape[:2], (597, 796), msg=f"Expected 796x597 for {jpg_path}")
            lines = [ln.strip() for ln in box_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreaterEqual(len(lines), 1)
            self.assertEqual(lines[0], "796x597")
            if len(lines) == 1:
                empty_frames += 1
            else:
                non_empty_frames += 1
                for ln in lines[1:]:
                    covered_table_labels.add(ln.split()[0])
        self.assertEqual(non_empty_frames, 5)
        self.assertEqual(empty_frames, 1)
        self.assertTrue(covered_table_labels.issubset(set(TILE_CLASSES)))
        self.assertGreaterEqual(len(covered_table_labels), 30)

        table_samples = scan_table_dataset(data_dir)
        self.assertEqual(len(table_samples), 6)
        t_train, t_val = stratified_table_split(table_samples, val_ratio=0.15, seed=42)
        self.assertGreaterEqual(len(t_train), 4)
        self.assertGreaterEqual(len(t_val), 1)
        self.assertEqual(len(t_train) + len(t_val), 6)

        # 3) Git-tracked & compact: never ignored, total footprint under 1 MB
        total = sum(p.stat().st_size for p in data_dir.rglob("*") if p.is_file())
        self.assertLess(total, 1_000_000)
        for sample_path in (
            data_dir / "tile" / "1m" / "keepalive_01.png",
            data_dir / "table" / "keepalive_01_raw.jpg",
            data_dir / "table" / "keepalive_01_boxes.txt",
        ):
            self.assertTrue(sample_path.is_file(), msg=f"Missing expected asset: {sample_path}")
            proc = subprocess.run(
                ["git", "check-ignore", "-q", str(sample_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, msg=f"{sample_path} must not be git-ignored")

    def test_keepalive_config_validates(self) -> None:
        cfg_path = VISION_DIR / "configs" / "keepalive_detector_5epochs.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(raw["epochs_detector"], 5)
        self.assertEqual(raw["detector_batch_size"], 4)
        self.assertNotIn("boards_per_epoch", raw)
        self.assertNotIn("val_boards", raw)
        self.assertIs(raw["export_onnx"], False)
        validated = start_training.validate_training_config(cfg_path, stage="detector")
        self.assertEqual(validated["epochs_detector"], 5)
        self.assertEqual(validated["detector_batch_size"], 4)
        self.assertNotIn("boards_per_epoch", validated)
        self.assertNotIn("val_boards", validated)
        self.assertIs(validated["export_onnx"], False)
        start_training.validate_training_config(cfg_path, stage="all")

        # Legacy synthetic-board keys must be rejected by the updated schema
        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_cfg = Path(tmpdir) / "legacy_keepalive.json"
            legacy_cfg.write_text(
                json.dumps({**raw, "boards_per_epoch": 400, "val_boards": 60}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                start_training.validate_training_config(legacy_cfg, stage="detector")

    @staticmethod
    def _snapshot(path: Path) -> list[tuple[str, int, int]] | None:
        if not path.exists():
            return None
        return sorted(
            (str(p.relative_to(path)), p.stat().st_size, p.stat().st_mtime_ns) for p in path.rglob("*")
        )

    def test_build_keepalive_training_package_contents(self) -> None:
        build_before = self._snapshot(VISION_DIR / "build")
        outputs_before = self._snapshot(VISION_DIR / "outputs")
        with tempfile.TemporaryDirectory() as tmpdir:
            staging = Path(tmpdir) / "keepalive_pkg"
            pkg_path, stats = crm.build_keepalive_training_package(REPO_ROOT, staging)
            pkg_path = Path(pkg_path)
            self.assertEqual(pkg_path.name, "keepalive_training_package.zip")
            self.assertEqual(pkg_path.parent.resolve(), staging.resolve())
            self.assertTrue(zipfile.is_zipfile(pkg_path))
            self.assertIsInstance(stats, dict)
            for value in stats.values():
                self.assertIsInstance(value, int)
            self.assertEqual(stats["tile_images"], 76)
            self.assertEqual(stats["tile_classes"], 38)
            self.assertEqual(stats["dataset_classes"], 38)
            self.assertEqual(stats["table_images"], 6)
            self.assertEqual(stats["table_annotations"], 6)
            self.assertEqual(stats["table_samples"], 6)
            self.assertEqual(stats["table_files"], 12)
            self.assertEqual(stats["dataset_images"], 82)
            self.assertEqual(stats["dataset_files"], 88)
            with zipfile.ZipFile(pkg_path) as zf:
                names = set(zf.namelist())
                nb_name = next(n for n in names if n.endswith("colab_train_cnn.ipynb"))
                notebook = json.loads(zf.read(nb_name).decode("utf-8"))
            # Training code (no deleted synthetic_board.py)
            self.assertIn("vision_training/train_cnn.py", names)
            self.assertTrue(any(n.startswith("vision_training/cnn/") and n.endswith(".py") for n in names))
            self.assertNotIn("vision_training/cnn/synthetic_board.py", names)
            # Validated config
            self.assertIn("vision_training/configs/keepalive_detector_5epochs.json", names)
            # Independent dataset: BOTH tile/<class>/*.png (38 classes) AND table/*_raw.jpg + *_boxes.txt
            from vision_training.cnn.constants import CLASSIFIER_CLASSES

            tile_entries = [
                n for n in names if n.startswith("vision_training/keepalive_data_set/tile/") and n.endswith(".png")
            ]
            self.assertEqual(
                {n.split("/")[3] for n in tile_entries},
                set(CLASSIFIER_CLASSES),
            )
            self.assertGreaterEqual(len(tile_entries), 76)
            table_img_entries = [
                n for n in names if n.startswith("vision_training/keepalive_data_set/table/") and n.endswith("_raw.jpg")
            ]
            table_box_entries = [
                n for n in names if n.startswith("vision_training/keepalive_data_set/table/") and n.endswith("_boxes.txt")
            ]
            self.assertEqual(len(table_img_entries), 6)
            self.assertEqual(len(table_box_entries), 6)
            self.assertFalse(any(n.startswith("vision_training/data_set/") for n in names))
            self.assertFalse(any("rclone" in n.lower() for n in names))
            self.assertFalse(any(n.endswith("data_set.zip") for n in names))
            # Patched notebook: detector stage, no Drive mount
            code_blob = "\n".join(
                "".join(c.get("source", [])) for c in notebook.get("cells", []) if c.get("cell_type") == "code"
            )
            self.assertIn('STAGE = "detector"', code_blob)
            self.assertIn('DRIVE_MOUNT_METHOD = "none"', code_blob)
            self.assertIn("keepalive_detector_5epochs.json", code_blob)
        self.assertEqual(self._snapshot(VISION_DIR / "build"), build_before)
        self.assertEqual(self._snapshot(VISION_DIR / "outputs"), outputs_before)

    def test_build_keepalive_training_package_rejects_missing_table_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            staging = tmp / "staging"

            # 1) Missing table/ subdirectory altogether (tile-only dataset)
            tile_only = tmp / "tile_only"
            (tile_only / "tile" / "1m").mkdir(parents=True)
            (tile_only / "tile" / "1m" / "a.png").write_bytes(_build_minimal_png_bytes())
            with self.assertRaisesRegex(ValueError, "table/"):
                crm.build_keepalive_training_package(REPO_ROOT, staging, data_dir=tile_only)

            # 2) table/ has image but no *_boxes.txt annotation
            no_boxes = tmp / "no_boxes"
            (no_boxes / "table").mkdir(parents=True)
            (no_boxes / "table" / "sample_raw.png").write_bytes(_build_minimal_png_bytes())
            with self.assertRaisesRegex(ValueError, "_boxes.txt"):
                crm.build_keepalive_training_package(REPO_ROOT, staging, data_dir=no_boxes)

            # 3) table/ has *_boxes.txt with no matching image
            no_image = tmp / "no_image"
            (no_image / "table").mkdir(parents=True)
            (no_image / "table" / "sample_boxes.txt").write_text("796x597\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "paired"):
                crm.build_keepalive_training_package(REPO_ROOT, staging, data_dir=no_image)

            # 4) CLI long-keepalive rejects tile-only --data locally before touching daemon/network
            err_buf = io.StringIO()
            with mock.patch.object(sys, "stderr", err_buf):
                rc = crm.main(["long-keepalive", "--ar", "--data", str(tile_only)])
            self.assertEqual(rc, 1)
            self.assertIn("table/", err_buf.getvalue())

    def test_build_keepalive_training_script_gpu_and_tpu(self) -> None:
        import ast

        cfg = "vision_training/configs/keepalive_detector_5epochs.json"
        gpu_script = crm.build_keepalive_training_script(cfg, runtime_variant="GPU")
        ast.parse(gpu_script)
        for needle in (
            "RUNTIME_VARIANT = 'GPU'",
            "keepalive_training_package.zip",
            "keepalive_work",
            "train_cnn.py",
            "--stage",
            "detector",
            "vision_training/keepalive_data_set",
            cfg,
            "start_new_session",
            "PR_SET_PDEATHSIG",
            "killpg",
        ):
            self.assertIn(needle, gpu_script)
        self.assertNotIn("mahjong_cnn_outputs.zip", gpu_script)
        self.assertNotIn("mahjong_cnn_work", gpu_script)
        self.assertNotIn("drive.mount", gpu_script)
        self.assertNotIn("rclone", gpu_script.lower())

        tpu_script = crm.build_keepalive_training_script(cfg, runtime_variant="TPU")
        ast.parse(tpu_script)
        self.assertIn("RUNTIME_VARIANT = 'TPU'", tpu_script)
        self.assertIn("--device", tpu_script)
        self.assertIn('"tpu"', tpu_script)
        self.assertNotIn("mahjong_cnn_outputs.zip", tpu_script)


class TestSingletonDaemonKeepAlive(_CrmMockServerMixin, unittest.TestCase):
    """End-to-end tests against a REAL detached singleton daemon process and a loopback Colab mock."""

    extra_env = {"_COLAB_RM_KEEPALIVE_INTERVAL": "0.3"}

    def _wait_for(self, predicate, timeout: float, msg: str = "") -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        self.fail(msg or "condition not met in time")

    def _register_runtime(self, rt_id: str, *, url: str | None = None) -> str:
        name = f"runtimes/{rt_id}"
        rt = {
            "name": name,
            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            "state": "RUNNING",
            "connectionInfo": {
                "url": url or self.base_url,
                "token": self.state.proxy_token,
                "expireTime": _future_iso(2),
            },
        }
        self.state.set_runtimes([*self.state.runtimes, rt])
        return name

    def _train_session(self) -> dict | None:
        for sess in reversed(self.state.created_sessions):
            if sess["name"] == _KEEPALIVE_TRAIN_SESSION:
                return sess
        return None

    # ------------------------------------------------------------------ singleton daemon
    def test_singleton_daemon_persists_after_acquire_and_is_shared_sequentially(self) -> None:
        secret = "tok-singleton-secret-oauth"
        self.state.proxy_token = "secret-proxy-token-singleton"
        self.state.sync_lifecycle_to_list = True
        state_dir = self._new_state_dir()

        launch1 = self._acquire_bg(state_dir, "V5E1", token=secret)
        rec1 = self._wait_job_terminal(state_dir, launch1["job_id"])
        self.assertEqual(rec1["effective_status"], "succeeded", msg=str(rec1))
        self.assertFalse(rec1["alive"])
        daemon_pid = _daemon_pid(state_dir)
        self.assertIsInstance(daemon_pid, int)
        self.assertEqual(launch1["pid"], daemon_pid)
        # The daemon does NOT exit after the acquire job succeeds
        time.sleep(0.5)
        self.assertTrue(_pid_running(daemon_pid))
        self.assertTrue(crm._is_pid_alive(daemon_pid))
        self.assertEqual(rec1.get("daemon_pid"), daemon_pid)
        self.assertTrue(rec1.get("daemon_alive"))

        # Second sequential acquire reuses the exact same daemon PID
        launch2 = self._acquire_bg(state_dir, "T4", token=secret)
        self.assertEqual(launch2["pid"], daemon_pid)
        rec2 = self._wait_job_terminal(state_dir, launch2["job_id"])
        self.assertEqual(rec2["effective_status"], "succeeded", msg=str(rec2))
        self.assertEqual(rec2["runtime"]["name"], "runtimes/rt-created-2")
        self.assertEqual(_daemon_pid(state_dir), daemon_pid)
        self.assertTrue(_pid_running(daemon_pid))
        self.assertEqual(_find_daemon_pids(str(state_dir)), [daemon_pid])

        # Human status shows the daemon summary header
        rc_h, out_h, err_h = self._run_cli(["status", "--state", str(state_dir)])
        self.assertEqual(rc_h, 0, msg=err_h)
        self.assertIn(str(daemon_pid), out_h)

        # daemon.json is 0600 and never contains secrets
        if os.name == "posix":
            mode = (state_dir / "daemon.json").stat().st_mode & 0o777
            self.assertEqual(mode, 0o600)
        self.assertEqual(self.state.deleted_runtimes, [])
        self._assert_no_secrets(state_dir, (secret, self.state.proxy_token), out_h, err_h)

    def test_concurrent_acquires_spawn_exactly_one_daemon(self) -> None:
        state_dir = self._new_state_dir()
        script = VISION_DIR / "colab_runtime_manager.py"
        procs = [
            subprocess.Popen(
                [
                    sys.executable,
                    str(script),
                    "acquire",
                    "--accel",
                    acc,
                    "--state",
                    str(state_dir),
                    "-j",
                    *self._auth("tok-concurrent"),
                ],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for acc in ("V5E1", "T4", "L4", "V6E1")
        ]
        launches = []
        for proc in procs:
            out, err = proc.communicate(timeout=60)
            self.assertEqual(proc.returncode, 0, msg=err)
            launches.append(json.loads(out))
        daemon_pid = _daemon_pid(state_dir)
        self.assertIsInstance(daemon_pid, int)
        self.assertEqual({lc["pid"] for lc in launches}, {daemon_pid})
        self.assertEqual(len({lc["job_id"] for lc in launches}), 4)
        for lc in launches:
            rec = self._wait_job_terminal(state_dir, lc["job_id"])
            self.assertEqual(rec["effective_status"], "succeeded", msg=str(rec))
        self.assertEqual(_find_daemon_pids(str(state_dir)), [daemon_pid])
        self.assertTrue(_pid_running(daemon_pid))
        created = sorted(n for n in self.state.runtimes_by_name if n.startswith("runtimes/rt-created-"))
        self.assertEqual(len(created), 4)

    # ------------------------------------------------------------------ normal keep-alive
    def test_normal_keepalive_refreshes_token_heartbeats_pure_python_and_untracks_404(self) -> None:
        secret = "tok-keepalive-secret-oauth"
        self.state.runtime_expire_seconds = 60.0  # within the 5-minute refresh margin
        state_dir = self._new_state_dir()

        launch = self._acquire_bg(state_dir, "T4", token=secret)
        rec = self._wait_job_terminal(state_dir, launch["job_id"])
        self.assertEqual(rec["effective_status"], "succeeded", msg=str(rec))
        rt_name = rec["runtime"]["name"]
        daemon_pid = _daemon_pid(state_dir)

        # Heartbeats execute on the dedicated keep-alive session, repeatedly
        self._wait_for(
            lambda: len(self.state.executions_for(_KEEPALIVE_HEARTBEAT_SESSION)) >= 2,
            timeout=20.0,
            msg="expected >= 2 keep-alive heartbeats",
        )
        self.assertIn(_KEEPALIVE_HEARTBEAT_SESSION, [s["name"] for s in self.state.created_sessions])
        for execution in self.state.executions_for(_KEEPALIVE_HEARTBEAT_SESSION):
            code = execution["code"]
            compile(code, "<heartbeat>", "exec")
            self.assertIsNone(_TORCH_IMPORT_RE.search(code), msg=code)
            self.assertNotIn("torch", code)
            self.assertNotIn("/dev/accel", code)
        # Proactive connectionInfo refresh via GET /v1beta/runtimes/{id} before expireTime
        self._wait_for(
            lambda: self.state.runtime_get_counts.get(rt_name, 0) >= 1,
            timeout=10.0,
            msg="expected proactive runtimes.get refresh",
        )
        self.assertIn(rt_name, (state_dir / "daemon.json").read_text(encoding="utf-8"))
        self.assertEqual(self.state.deleted_runtimes, [])

        # Remote runtime disappears (HTTP 404) -> daemon auto-untracks it
        self.state.runtimes_by_name.pop(rt_name, None)
        self.state.runtime_expire_seconds = 60.0
        self._wait_for(
            lambda: rt_name not in (state_dir / "daemon.json").read_text(encoding="utf-8"),
            timeout=20.0,
            msg="runtime not untracked after HTTP 404",
        )
        time.sleep(0.6)
        count_after = len(self.state.executions_for(_KEEPALIVE_HEARTBEAT_SESSION))
        time.sleep(1.2)
        self.assertLessEqual(len(self.state.executions_for(_KEEPALIVE_HEARTBEAT_SESSION)), count_after + 1)
        self.assertTrue(_pid_running(daemon_pid))
        self._assert_no_secrets(state_dir, (secret, self.state.proxy_token))

    # ------------------------------------------------------------------ long keep-alive
    def test_long_keepalive_waits_interval_then_trains_detector_without_drive_or_download(self) -> None:
        secret = "tok-long-keepalive-secret"
        self.state.train_mode = "fast"
        state_dir = self._new_state_dir()
        rt_name = self._register_runtime("rt-long")

        t0 = time.monotonic()
        rc, out, err = self._run_cli(
            [
                "long-keepalive",
                rt_name,
                "--int",
                "2",
                "--state",
                str(state_dir),
                "-j",
                *self._auth(secret),
            ]
        )
        self.assertEqual(rc, 0, msg=err)
        json.loads(out)
        daemon_pid = _daemon_pid(state_dir)
        self.assertTrue(_pid_running(daemon_pid))

        # Default: does NOT start immediately (waits --int before Cycle #1)
        time.sleep(0.8)
        self.assertFalse(self.state.training_started.is_set())
        self.assertNotIn("content/keepalive_training_package.zip", self.state.upload_chunks)
        self.assertTrue(self.state.training_finished.wait(timeout=60.0), msg="Cycle #1 never completed")
        self.assertGreaterEqual(time.monotonic() - t0, 1.9)

        # Uploaded package: code + independent dataset (tile/ + table/), no rclone.conf / Drive / bundle zips
        self.assertIn("content/keepalive_training_package.zip", self.state.assembled_files)
        pkg_raw = self.state.assembled_files["content/keepalive_training_package.zip"]
        with zipfile.ZipFile(io.BytesIO(pkg_raw)) as zf:
            pkg_names = set(zf.namelist())
        self.assertIn("vision_training/train_cnn.py", pkg_names)
        self.assertTrue(
            any(n.startswith("vision_training/keepalive_data_set/tile/") and n.endswith(".png") for n in pkg_names)
        )
        self.assertTrue(
            any(n.startswith("vision_training/keepalive_data_set/table/") and n.endswith("_raw.jpg") for n in pkg_names)
        )
        self.assertTrue(
            any(n.startswith("vision_training/keepalive_data_set/table/") and n.endswith("_boxes.txt") for n in pkg_names)
        )
        uploaded = set(self.state.upload_chunks)
        self.assertFalse(any("rclone" in p for p in uploaded), msg=str(uploaded))
        self.assertNotIn("content/mahjong_cnn_bundle.zip", uploaded)
        self.assertNotIn("content/data_set.zip", uploaded)

        # Training executed --stage detector with the 5-epoch keep-alive config, no Drive mount
        train_execs = self.state.executions_for(_KEEPALIVE_TRAIN_SESSION)
        self.assertGreaterEqual(len(train_execs), 1)
        code = train_execs[0]["code"]
        self.assertIn("detector", code)
        self.assertIn("vision_training/keepalive_data_set", code)
        self.assertIn("keepalive_detector_5epochs.json", code)
        self.assertIn("keepalive_training_package.zip", code)
        self.assertNotIn("drive.mount", code)
        self.assertNotIn("rclone", code.lower())

        # Training session is deleted after completion; outputs are never downloaded
        train_sess = self._train_session()
        self.assertIsNotNone(train_sess)
        self._wait_for(
            lambda: train_sess["id"] in self.state.deleted_sessions,
            timeout=10.0,
            msg="training session not deleted after completion",
        )
        all_get_paths = self.state.call_paths("GET")
        self.assertFalse(any("mahjong_cnn_outputs.zip" in p for p in all_get_paths), msg=str(all_get_paths))
        self.assertEqual(self.state.deleted_runtimes, [])

        # Long keep-alive log captured remote output; daemon still alive
        log_path = state_dir / "logs" / "long_keepalive.log"
        self._wait_for(lambda: log_path.is_file(), timeout=5.0, msg="long_keepalive.log missing")
        self.assertIn("Epoch", log_path.read_text(encoding="utf-8", errors="replace"))
        self.assertTrue(_pid_running(daemon_pid))
        self._assert_no_secrets(state_dir, (secret, self.state.proxy_token), out, err)

        rc_c, out_c, err_c = self._run_cli(
            ["cancel-long-keepalive", "--state", str(state_dir), "-j"]
        )
        self.assertEqual(rc_c, 0, msg=err_c)
        self.assertTrue(_pid_running(daemon_pid))

    def test_long_keepalive_single_instance_and_runtime_auto_selection(self) -> None:
        state_dir = self._new_state_dir()

        # 0 active runtimes -> automatically pre-arms on the singleton daemon
        rc0, out0, err0 = self._run_cli(
            ["long-keepalive", "--int", "3600", "--state", str(state_dir), "-j", *self._auth()]
        )
        self.assertEqual(rc0, 0, msg=err0)
        armed_payload = json.loads(out0)
        self.assertTrue(armed_payload["enabled"])
        self.assertTrue(armed_payload["armed"])
        self.assertIsNone(armed_payload["runtime_name"])
        self.assertEqual(armed_payload["last_run_status"], "armed")
        daemon_pid = _daemon_pid(state_dir)
        self.assertTrue(_pid_running(daemon_pid))

        # Re-enabling while already armed is rejected (single-instance limit)
        rc_dup, _, err_dup = self._run_cli(
            ["long-keepalive", "--int", "3600", "--state", str(state_dir), *self._auth()]
        )
        self.assertEqual(rc_dup, 1)
        self.assertIn("already armed", err_dup.lower())

        # Cancel armed state cleanly before testing active runtime selection
        rc_disarm, out_disarm, err_disarm = self._run_cli(
            ["cancel-long-keepalive", "--state", str(state_dir), "-j"]
        )
        self.assertEqual(rc_disarm, 0, msg=err_disarm)
        disarm_payload = json.loads(out_disarm)
        self.assertTrue(disarm_payload["cancelled"])
        self.assertTrue(disarm_payload["was_armed"])
        self.assertIsNone(disarm_payload["runtime_name"])
        self.assertFalse(disarm_payload["training_aborted"])

        rt_a = self._register_runtime("rt-a")
        rt_b = self._register_runtime("rt-b")

        # >1 active runtimes without explicit target -> error listing candidates
        rc_amb, _, err_amb = self._run_cli(["long-keepalive", "--state", str(state_dir), *self._auth()])
        self.assertEqual(rc_amb, 1)
        self.assertIn(rt_a, err_amb)
        self.assertIn(rt_b, err_amb)

        rc1, out1, err1 = self._run_cli(
            ["long-keepalive", rt_a, "--int", "3600", "--state", str(state_dir), "-j", *self._auth()]
        )
        self.assertEqual(rc1, 0, msg=err1)
        self.assertEqual(_daemon_pid(state_dir), daemon_pid)

        # Second runtime is rejected (single-instance limit) with a clear message
        rc2, out2, err2 = self._run_cli(
            ["long-keepalive", rt_b, "--int", "3600", "--state", str(state_dir), *self._auth()]
        )
        self.assertEqual(rc2, 1)
        self.assertIn("ERROR", err2)
        self.assertIn(rt_a, err2)
        self.assertTrue(_pid_running(daemon_pid))

        listed = {r["name"]: r for r in self._list_json(state_dir)}
        self.assertTrue(listed[rt_a]["long_keepalive_enabled"])
        self.assertTrue(listed[rt_a]["keepalive_managed"])
        self.assertFalse(listed[rt_b]["long_keepalive_enabled"])
        rc_tbl, out_tbl, _ = self._run_cli(["list", "--state", str(state_dir), *self._auth()])
        self.assertEqual(rc_tbl, 0)
        self.assertIn("KEEPALIVE", out_tbl)
        self.assertIn("long", out_tbl)
        self.assertIn("cancel-long-keepalive", out_tbl)

        # Releasing rt_a with --state notifies the daemon to unregister & clear long-keepalive
        rc_rel, _, err_rel = self._run_cli(
            ["release", rt_a, "--state", str(state_dir), "-j", *self._auth()]
        )
        self.assertEqual(rc_rel, 0, msg=err_rel)
        self.assertEqual(self.state.deleted_runtimes, [rt_a])
        self.state.set_runtimes([r for r in self.state.runtimes if r["name"] != rt_a])
        self._wait_for(
            lambda: rt_a not in (state_dir / "daemon.json").read_text(encoding="utf-8"),
            timeout=5.0,
            msg="released runtime not unregistered from daemon",
        )
        # Now with exactly 1 active runtime (rt_b), omitting [runtime] auto-selects rt_b
        rc_auto, out_auto, err_auto = self._run_cli(
            ["long-keepalive", "--int", "3600", "--state", str(state_dir), "-j", *self._auth()]
        )
        self.assertEqual(rc_auto, 0, msg=err_auto)
        self.assertIn(rt_b, out_auto)
        listed2 = {r["name"]: r for r in self._list_json(state_dir)}
        self.assertTrue(listed2[rt_b]["long_keepalive_enabled"])
        self.assertTrue(_pid_running(daemon_pid))

    def test_cancel_long_keepalive_aborts_running_training_immediately(self) -> None:
        secret = "tok-cancel-secret-oauth"
        self.state.train_mode = "block"
        state_dir = self._new_state_dir()
        rt_name = self._register_runtime("rt-cancel")

        rc, out, err = self._run_cli(
            [
                "long-keepalive",
                rt_name,
                "--imm",
                "--int",
                "3600",
                "--state",
                str(state_dir),
                "-j",
                *self._auth(secret),
            ]
        )
        self.assertEqual(rc, 0, msg=err)
        daemon_pid = _daemon_pid(state_dir)
        self.assertTrue(self.state.training_started.wait(timeout=60.0), msg="training never started")
        train_sess = self._train_session()
        self.assertIsNotNone(train_sess)

        # list / get report the active keep-alive training
        rec = {r["name"]: r for r in self._list_json(state_dir)}[rt_name]
        self.assertTrue(rec["is_training"])
        self.assertEqual(rec["training_source"], "keepalive")
        self.assertEqual(rec["training_display"], "yes (keepalive)")
        self.assertTrue(rec["long_keepalive_enabled"])
        rc_tbl, out_tbl, _ = self._run_cli(["list", "--state", str(state_dir), *self._auth()])
        self.assertEqual(rc_tbl, 0)
        self.assertIn("TRAINING", out_tbl)
        self.assertIn("yes (keepalive)", out_tbl)
        self.assertIn("cancel-long-keepalive", out_tbl)
        rc_get, out_get, err_get = self._run_cli(
            ["get", rt_name, "-j", "--state", str(state_dir), *self._auth()]
        )
        self.assertEqual(rc_get, 0, msg=err_get)
        self.assertTrue(json.loads(out_get)["is_training"])

        # Cancel while training is actively running -> immediate interrupt + session delete
        started = time.monotonic()
        rc_c, out_c, err_c = self._run_cli(
            [
                "cancel-long-keepalive",
                "--wait-t",
                "15",
                "--state",
                str(state_dir),
                "-j",
            ]
        )
        elapsed = time.monotonic() - started
        self.assertEqual(rc_c, 0, msg=err_c)
        self.assertLess(elapsed, 10.0, msg=f"cancel took {elapsed:.1f}s")
        payload = json.loads(out_c)
        self.assertTrue(payload["training_aborted"], msg=str(payload))
        self.assertIn(train_sess["kernel"]["id"], self.state.interrupted_kernels)
        self.assertIn(train_sess["id"], self.state.deleted_sessions)
        self.assertNotIn(_KEEPALIVE_TRAIN_SESSION, self.state.session_names())

        # list now reports TRAINING = no; daemon keeps running for normal keep-alive
        rec_after = {r["name"]: r for r in self._list_json(state_dir)}[rt_name]
        self.assertFalse(rec_after["is_training"])
        self.assertEqual(rec_after["training_display"], "no")
        self.assertFalse(rec_after["long_keepalive_enabled"])
        rc_tbl2, out_tbl2, _ = self._run_cli(["list", "--state", str(state_dir), *self._auth()])
        self.assertEqual(rc_tbl2, 0)
        self.assertNotIn("yes (keepalive)", out_tbl2)
        self.assertTrue(_pid_running(daemon_pid))
        self.assertEqual(_daemon_pid(state_dir), daemon_pid)
        self.assertEqual(self.state.deleted_runtimes, [])

        # Cancelling again (nothing active) is a clean no-op
        rc_again, _, err_again = self._run_cli(
            ["cancel-long-keepalive", "--state", str(state_dir), "-j"]
        )
        self.assertEqual(rc_again, 0, msg=err_again)
        self.assertTrue(_pid_running(daemon_pid))
        self._assert_no_secrets(state_dir, (secret, self.state.proxy_token), out, err, out_c, err_c)

    def test_long_keepalive_prearm_before_acquire_auto_starts_and_respects_interval(self) -> None:
        secret = "tok-prearm-secret-oauth"
        self.state.sync_lifecycle_to_list = True
        self.state.train_mode = "fast"
        state_dir = self._new_state_dir()

        # 1) Pre-arm long-keepalive BEFORE any runtime exists (auto-arms when 0 runtimes)
        rc_arm, out_arm, err_arm = self._run_cli(
            [
                "long-keepalive",
                "--int",
                "2",
                "--state",
                str(state_dir),
                "-j",
                *self._auth(secret),
            ]
        )
        self.assertEqual(rc_arm, 0, msg=err_arm)
        arm_data = json.loads(out_arm)
        self.assertTrue(arm_data["enabled"])
        self.assertTrue(arm_data["armed"])
        self.assertIsNone(arm_data["runtime_name"])
        self.assertIsNotNone(arm_data["armed_at"])
        self.assertIsNone(arm_data["started_at"])
        self.assertIsNone(arm_data["next_run_at"])
        self.assertEqual(arm_data["last_run_status"], "armed")
        daemon_pid = _daemon_pid(state_dir)
        self.assertTrue(_pid_running(daemon_pid))

        # status and empty list both reflect armed state
        rc_st, out_st, err_st = self._run_cli(["status", "--state", str(state_dir)])
        self.assertEqual(rc_st, 0, msg=err_st)
        self.assertIn("long_keepalive=armed", out_st)
        rc_ls0, out_ls0, err_ls0 = self._run_cli(["list", "--state", str(state_dir), *self._auth(secret)])
        self.assertEqual(rc_ls0, 0, msg=err_ls0)
        self.assertIn("Long-term keep-alive: armed", out_ls0)

        # Wait >1s before acquiring to verify interval countdown starts AFTER acquisition (not from arm time)
        time.sleep(1.2)
        self.assertFalse(self.state.training_started.is_set())

        # 2) Acquire a runtime -> armed long-keepalive automatically activates on the acquired runtime
        t_acq = time.monotonic()
        launch = self._acquire_bg(state_dir, "V5E1", token=secret)
        self.assertEqual(launch["pid"], daemon_pid)
        rec = self._wait_job_terminal(state_dir, launch["job_id"])
        self.assertEqual(rec["effective_status"], "succeeded", msg=str(rec))
        rt_name = rec["runtime"]["name"]

        # Verify daemon transitioned from armed -> active on rt_name, and job log recorded activation
        daemon_state = json.loads((state_dir / "daemon.json").read_text(encoding="utf-8"))
        self.assertTrue(daemon_state["long_keepalive"]["enabled"])
        self.assertFalse(daemon_state["long_keepalive"]["armed"])
        self.assertEqual(daemon_state["long_keepalive"]["runtime_name"], rt_name)
        self.assertIsNotNone(daemon_state["long_keepalive"]["started_at"])
        self.assertIn("Auto-started pre-armed long-term keep-alive", Path(rec["log_file"]).read_text(encoding="utf-8"))

        # Verify interval waited from acquisition time (not arm time), then completed Cycle #1
        time.sleep(0.8)
        self.assertFalse(self.state.training_started.is_set())
        self.assertTrue(self.state.training_finished.wait(timeout=60.0), msg="auto-started Cycle #1 never finished")
        self.assertGreaterEqual(time.monotonic() - t_acq, 1.9)

        listed = {r["name"]: r for r in self._list_json(state_dir)}
        self.assertTrue(listed[rt_name]["long_keepalive_enabled"])
        self.assertTrue(listed[rt_name]["keepalive_managed"])
        self._assert_no_secrets(state_dir, (secret, self.state.proxy_token), out_arm, err_arm, out_st, out_ls0)

    def test_long_keepalive_prearm_during_retrying_acquire_and_survives_stop_and_failure(self) -> None:
        secret = "tok-prearm-retry-secret"
        self.state.sync_lifecycle_to_list = True
        self.state.train_mode = "fast"
        self.state.sticky_create_runtime_response = (
            429,
            {"error": {"code": 429, "message": "CreateAssignment: generic::resource_exhausted"}},
        )
        state_dir = self._new_state_dir()

        # 1) Start background acquire retrying on 429
        launch1 = self._acquire_bg(
            state_dir, "V6E1", token=secret, extra=("--wait-i", "0.5", "--wait-r", "50")
        )
        daemon_pid = _daemon_pid(state_dir)

        # 2) While acquire is retrying (0 active runtimes), arm long-keepalive --imm (human output)
        rc_arm, out_arm, err_arm = self._run_cli(
            [
                "long-keepalive",
                "--imm",
                "--int",
                "3600",
                "--state",
                str(state_dir),
                *self._auth(secret),
            ]
        )
        self.assertEqual(rc_arm, 0, msg=err_arm)
        self.assertIn("Armed long-term periodic training keep-alive", out_arm)
        self.assertIn("status:       armed", out_arm)

        # 3) Stopping the retrying acquire job does NOT disarm long-keepalive
        rc_stop, _, err_stop = self._run_cli(
            ["stop", launch1["job_id"], "--state", str(state_dir), "-j"]
        )
        self.assertEqual(rc_stop, 0, msg=err_stop)
        d_after_stop = json.loads((state_dir / "daemon.json").read_text(encoding="utf-8"))
        self.assertTrue(d_after_stop["long_keepalive"]["enabled"])
        self.assertTrue(d_after_stop["long_keepalive"]["armed"])

        # 4) A failed acquire job also leaves long-keepalive armed for fallback attempts
        launch2 = self._acquire_bg(
            state_dir, "L4", token=secret, extra=("--wait-i", "0.1", "--wait-r", "0")
        )
        rec2 = self._wait_job_terminal(state_dir, launch2["job_id"])
        self.assertEqual(rec2["effective_status"], "failed", msg=str(rec2))
        d_after_fail = json.loads((state_dir / "daemon.json").read_text(encoding="utf-8"))
        self.assertTrue(d_after_fail["long_keepalive"]["enabled"])
        self.assertTrue(d_after_fail["long_keepalive"]["armed"])
        self.assertFalse(self.state.training_started.is_set())

        # 5) Clear 429 and run fallback acquire -> immediately activates armed --imm keep-alive!
        self.state.sticky_create_runtime_response = None
        launch3 = self._acquire_bg(state_dir, "V5E1", token=secret)
        self.assertEqual(launch3["pid"], daemon_pid)
        rec3 = self._wait_job_terminal(state_dir, launch3["job_id"])
        self.assertEqual(rec3["effective_status"], "succeeded", msg=str(rec3))
        rt_name = rec3["runtime"]["name"]

        self.assertTrue(self.state.training_finished.wait(timeout=60.0), msg="immediate Cycle #1 never finished")
        listed = {r["name"]: r for r in self._list_json(state_dir)}
        self.assertTrue(listed[rt_name]["long_keepalive_enabled"])
        self._assert_no_secrets(state_dir, (secret, self.state.proxy_token), out_arm, err_arm)

    def test_long_keepalive_explicit_arm_flag_cancel_concurrent_and_exit(self) -> None:
        secret = "tok-explicit-arm-secret"
        self.state.sync_lifecycle_to_list = True
        self.state.train_mode = "fast"
        state_dir = self._new_state_dir()

        # Cannot combine explicit runtime target with --ar
        rc_bad, _, err_bad = self._run_cli(
            ["long-keepalive", "runtimes/rt-x", "--ar", "--state", str(state_dir), *self._auth(secret)]
        )
        self.assertEqual(rc_bad, 1)
        self.assertIn("--ar", err_bad)

        # Even when an unrelated runtime already exists on Colab, --ar pre-arms for the NEXT acquired runtime
        rt_existing = self._register_runtime("rt-existing")
        rc_arm, out_arm, err_arm = self._run_cli(
            [
                "long-keepalive",
                "--ar",
                "--int",
                "3600",
                "--state",
                str(state_dir),
                "-j",
                *self._auth(secret),
            ]
        )
        self.assertEqual(rc_arm, 0, msg=err_arm)
        self.assertTrue(json.loads(out_arm)["armed"])

        # Cancelling while armed (human output) prevents subsequent acquire from starting long-keepalive
        rc_c, out_c, err_c = self._run_cli(
            ["cancel-long-keepalive", "--state", str(state_dir)]
        )
        self.assertEqual(rc_c, 0, msg=err_c)
        self.assertIn("Cancelled armed long-term keep-alive", out_c)

        launch_no_lk = self._acquire_bg(state_dir, "T4", token=secret)
        rec_no_lk = self._wait_job_terminal(state_dir, launch_no_lk["job_id"])
        self.assertEqual(rec_no_lk["effective_status"], "succeeded", msg=str(rec_no_lk))
        listed_no_lk = {r["name"]: r for r in self._list_json(state_dir)}
        self.assertFalse(listed_no_lk[rec_no_lk["runtime"]["name"]]["long_keepalive_enabled"])
        self.assertTrue(listed_no_lk[rec_no_lk["runtime"]["name"]]["keepalive_managed"])
        self.assertFalse(listed_no_lk[rt_existing]["long_keepalive_enabled"])

        # Re-arm with --ar, then run 2 concurrent acquires -> exactly ONE acquires long-keepalive
        rc_arm2, _, err_arm2 = self._run_cli(
            [
                "long-keepalive",
                "--ar",
                "--int",
                "3600",
                "--state",
                str(state_dir),
                "-j",
                *self._auth(secret),
            ]
        )
        self.assertEqual(rc_arm2, 0, msg=err_arm2)
        lc_a = self._acquire_bg(state_dir, "L4", token=secret)
        lc_b = self._acquire_bg(state_dir, "V5E1", token=secret)
        rec_a = self._wait_job_terminal(state_dir, lc_a["job_id"])
        rec_b = self._wait_job_terminal(state_dir, lc_b["job_id"])
        self.assertEqual(rec_a["effective_status"], "succeeded", msg=str(rec_a))
        self.assertEqual(rec_b["effective_status"], "succeeded", msg=str(rec_b))
        rt_a = rec_a["runtime"]["name"]
        rt_b = rec_b["runtime"]["name"]
        listed_conc = {r["name"]: r for r in self._list_json(state_dir)}
        long_enabled_pair = [n for n in (rt_a, rt_b) if listed_conc[n]["long_keepalive_enabled"]]
        self.assertEqual(len(long_enabled_pair), 1, msg=str(listed_conc))
        self.assertTrue(listed_conc[rt_a]["keepalive_managed"])
        self.assertTrue(listed_conc[rt_b]["keepalive_managed"])
        self.assertFalse(listed_conc[rt_existing]["long_keepalive_enabled"])

        # Cancel, re-arm, then exit while armed -> cleanly reports cancelled_long_keepalive=True, training_aborted=False
        rc_c2, _, err_c2 = self._run_cli(["cancel-long-keepalive", "--state", str(state_dir), "-j"])
        self.assertEqual(rc_c2, 0, msg=err_c2)
        rc_arm3, _, err_arm3 = self._run_cli(
            ["long-keepalive", "--ar", "--int", "3600", "--state", str(state_dir), "-j", *self._auth(secret)]
        )
        self.assertEqual(rc_arm3, 0, msg=err_arm3)
        rc_ex, out_ex, err_ex = self._run_cli(
            ["exit", "--keep", "--state", str(state_dir), "-j", *self._auth(secret)]
        )
        self.assertEqual(rc_ex, 0, msg=err_ex)
        ex_payload = json.loads(out_ex)
        self.assertTrue(ex_payload["daemon_exited"])
        self.assertTrue(ex_payload["cancelled_long_keepalive"])
        self.assertFalse(ex_payload["training_aborted"])
        self.assertFalse((state_dir / "daemon.json").exists())
        self.assertFalse((state_dir / "daemon.lock").exists())

    def test_long_keepalive_prearm_auto_starts_on_foreground_acquire(self) -> None:
        secret = "tok-prearm-fg-secret"
        self.state.sync_lifecycle_to_list = True
        self.state.train_mode = "fast"
        state_dir = self._new_state_dir()

        rc_arm, _, err_arm = self._run_cli(
            [
                "long-keepalive",
                "--imm",
                "--int",
                "3600",
                "--state",
                str(state_dir),
                "-j",
                *self._auth(secret),
            ]
        )
        self.assertEqual(rc_arm, 0, msg=err_arm)

        rc_fg, out_fg, err_fg = self._run_cli(
            [
                "acquire",
                "--fore",
                "--accel",
                "T4",
                "--state",
                str(state_dir),
                *self._auth(secret),
            ]
        )
        self.assertEqual(rc_fg, 0, msg=err_fg)
        self.assertIn("Auto-started armed long-term keep-alive", out_fg)
        self.assertTrue(self.state.training_finished.wait(timeout=60.0), msg="fg auto-started Cycle #1 never finished")
        listed = self._list_json(state_dir)
        self.assertEqual(len(listed), 1)
        self.assertTrue(listed[0]["long_keepalive_enabled"])
        self.assertTrue(listed[0]["keepalive_managed"])
        self._assert_no_secrets(state_dir, (secret, self.state.proxy_token), out_fg, err_fg)

    def test_cancel_long_keepalive_without_daemon_is_clean(self) -> None:
        state_dir = self._new_state_dir()
        rc, out, err = self._run_cli(["cancel-long-keepalive", "--state", str(state_dir), "-j"])
        self.assertEqual(rc, 0, msg=err)
        json.loads(out)
        self.assertEqual(_find_daemon_pids(str(state_dir)), [])

    # ------------------------------------------------------------------ list / get status
    def test_list_and_get_training_status_external_idle_and_unreachable(self) -> None:
        state_dir = self._new_state_dir()
        rt_ext = self._register_runtime("rt-ext")
        rt_dead = self._register_runtime("rt-dead", url="http://proxy1")
        ext_sess = self.state.add_session("mahjong_cnn_training.ipynb", execution_state="busy")

        started = time.monotonic()
        recs = {r["name"]: r for r in self._list_json(state_dir)}
        self.assertLess(time.monotonic() - started, 15.0)
        self.assertTrue(recs[rt_ext]["is_training"])
        self.assertEqual(recs[rt_ext]["training_source"], "external")
        self.assertEqual(recs[rt_ext]["training_display"], "yes (external)")
        self.assertFalse(recs[rt_ext]["keepalive_managed"])
        self.assertFalse(recs[rt_ext]["long_keepalive_enabled"])
        # Unreachable proxy URL never breaks list
        self.assertFalse(recs[rt_dead]["is_training"])
        self.assertIsNone(recs[rt_dead]["training_source"])
        self.assertEqual(recs[rt_dead]["training_display"], "no")
        for rec in recs.values():
            self.assertNotIn("token", json.dumps(rec).lower().replace("has_connection_info", ""))

        rc_tbl, out_tbl, err_tbl = self._run_cli(["list", "--state", str(state_dir), *self._auth()])
        self.assertEqual(rc_tbl, 0, msg=err_tbl)
        header_lines = [line for line in out_tbl.splitlines() if "NAME" in line and "VARIANT" in line]
        self.assertEqual(len(header_lines), 1, msg=out_tbl)
        for col in ("NAME", "VARIANT", "ACCELERATOR", "SHAPE", "STATE", "EXPIRE_TIME", "CONN", "TRAINING", "KEEPALIVE"):
            self.assertIn(col, header_lines[0])
        self.assertIn("yes (external)", out_tbl)

        rc_get, out_get, err_get = self._run_cli(
            ["get", rt_ext, "-j", "--state", str(state_dir), *self._auth()]
        )
        self.assertEqual(rc_get, 0, msg=err_get)
        got = json.loads(out_get)
        self.assertTrue(got["is_training"])
        self.assertEqual(got["training_source"], "external")
        rc_geth, out_geth, _ = self._run_cli(["get", rt_ext, "--state", str(state_dir), *self._auth()])
        self.assertEqual(rc_geth, 0)
        self.assertIn("is_training", out_geth)
        self.assertIn("training_source", out_geth)
        self.assertIn("keepalive_managed", out_geth)
        self.assertIn("long_keepalive_enabled", out_geth)

        rc_dead, out_dead, err_dead = self._run_cli(
            ["get", rt_dead, "-j", "--state", str(state_dir), *self._auth()]
        )
        self.assertEqual(rc_dead, 0, msg=err_dead)
        self.assertEqual(json.loads(out_dead)["training_display"], "no")

        # Idle external session -> no
        self.state.set_kernel_state(ext_sess["kernel"]["id"], "idle")
        recs = {r["name"]: r for r in self._list_json(state_dir)}
        self.assertEqual(recs[rt_ext]["training_display"], "no")
        self.assertFalse(recs[rt_ext]["is_training"])

        # Only the busy lightweight heartbeat session -> still no
        with self.state.lock:
            self.state.sessions.clear()
        self.state.add_session(_KEEPALIVE_HEARTBEAT_SESSION, execution_state="busy")
        recs = {r["name"]: r for r in self._list_json(state_dir)}
        self.assertEqual(recs[rt_ext]["training_display"], "no")

        # Busy keep-alive TRAIN session (seen remotely) -> yes (keepalive)
        self.state.add_session(_KEEPALIVE_TRAIN_SESSION, execution_state="busy")
        recs = {r["name"]: r for r in self._list_json(state_dir)}
        self.assertEqual(recs[rt_ext]["training_display"], "yes (keepalive)")
        self.assertEqual(recs[rt_ext]["training_source"], "keepalive")

        # --names skips remote probing entirely
        self.state.calls.clear()
        rc_n, out_n, _ = self._run_cli(["list", "--names", "--state", str(state_dir), *self._auth()])
        self.assertEqual(rc_n, 0)
        self.assertEqual(set(out_n.split()), {rt_ext, rt_dead})
        self.assertNotIn("/api/sessions", self.state.call_paths("GET"))

    def test_enrich_runtime_records_with_status_in_process(self) -> None:
        rt_ext = self._register_runtime("rt-enrich")
        self.state.add_session("mahjong_cnn_training.ipynb", execution_state="starting")
        raw = list(self.state.runtimes)
        records = [crm.normalize_runtime_record(r) for r in raw]
        baseline = json.loads(json.dumps(records))
        rest = start_training.ColabRestClient(access_token="tok-ok", base_url=self.base_url)
        with tempfile.TemporaryDirectory() as tmpdir:
            enriched = crm.enrich_runtime_records_with_status(
                records, raw, state_dir=Path(tmpdir) / "none", rest_client=rest, probe_remote=True
            )
            self.assertEqual(enriched[0]["name"], rt_ext)
            self.assertEqual(enriched[0]["training_display"], "yes (external)")
            # probe_remote=False never contacts the proxy
            self.state.calls.clear()
            offline = crm.enrich_runtime_records_with_status(
                [crm.normalize_runtime_record(r) for r in raw],
                raw,
                state_dir=Path(tmpdir) / "none",
                rest_client=rest,
                probe_remote=False,
            )
            self.assertEqual(offline[0]["training_display"], "no")
            self.assertNotIn("/api/sessions", self.state.call_paths("GET"))
        # normalize_runtime_record output itself is unchanged (compat)
        self.assertEqual([crm.normalize_runtime_record(r) for r in raw], baseline)
        self.assertNotIn("is_training", crm.normalize_runtime_record(raw[0]))

    # ------------------------------------------------------------------ exit
    def test_exit_releases_managed_runtimes_aborts_training_and_jobs_and_cleans_state(self) -> None:
        secret = "tok-exit-secret-oauth"
        self.state.sync_lifecycle_to_list = True
        self.state.train_mode = "block"
        state_dir = self._new_state_dir()

        launch1 = self._acquire_bg(state_dir, "V5E1", token=secret)
        rec1 = self._wait_job_terminal(state_dir, launch1["job_id"])
        self.assertEqual(rec1["effective_status"], "succeeded", msg=str(rec1))
        rt_name = rec1["runtime"]["name"]
        daemon_pid = _daemon_pid(state_dir)

        # An in-flight retrying acquire job
        self.state.sticky_create_runtime_response = (
            429,
            {"error": {"code": 429, "message": "CreateAssignment: generic::resource_exhausted"}},
        )
        launch2 = self._acquire_bg(
            state_dir, "L4", token=secret, extra=("--wait-i", "5", "--wait-r", "50")
        )
        self.assertEqual(launch2["pid"], daemon_pid)

        # Active long keep-alive training on the acquired runtime
        rc_lk, _, err_lk = self._run_cli(
            [
                "long-keepalive",
                rt_name,
                "--imm",
                "--int",
                "3600",
                "--state",
                str(state_dir),
                "-j",
                *self._auth(secret),
            ]
        )
        self.assertEqual(rc_lk, 0, msg=err_lk)
        self.assertTrue(self.state.training_started.wait(timeout=60.0), msg="training never started")
        train_sess = self._train_session()
        self.assertTrue((state_dir / "daemon.json").exists())
        self.assertTrue((state_dir / "tmp").exists())

        rc, out, err = self._run_cli(
            ["exit", "--wait-t", "60", "--state", str(state_dir), "-j", *self._auth(secret)]
        )
        self.assertEqual(rc, 0, msg=err)
        payload = json.loads(out)
        for key in (
            "daemon_exited",
            "daemon_pid",
            "stopped_jobs",
            "cancelled_long_keepalive",
            "training_aborted",
            "closed_sessions",
            "released_runtimes",
            "failed_releases",
            "cleaned_paths",
        ):
            self.assertIn(key, payload)
        self.assertTrue(payload["daemon_exited"])
        self.assertEqual(payload["daemon_pid"], daemon_pid)
        self.assertTrue(payload["cancelled_long_keepalive"])
        self.assertTrue(payload["training_aborted"])
        self.assertIn(launch2["job_id"], json.dumps(payload["stopped_jobs"]))
        self.assertEqual(payload["released_runtimes"], [rt_name])
        self.assertEqual(payload["failed_releases"], [])
        self.assertEqual(self.state.deleted_runtimes, [rt_name])
        self.assertTrue(
            train_sess["kernel"]["id"] in self.state.interrupted_kernels
            or train_sess["id"] in self.state.deleted_sessions
        )

        self.assertTrue(_wait_pid_gone(daemon_pid, timeout=15.0))
        self.assertFalse((state_dir / "tmp").exists())
        self.assertFalse((state_dir / "daemon.json").exists())
        self.assertFalse((state_dir / "daemon.lock").exists())
        self.assertEqual(_find_daemon_pids(str(state_dir)), [])

        rec2 = self._wait_job_terminal(state_dir, launch2["job_id"])
        self.assertEqual(rec2["effective_status"], "stopped")
        self.assertFalse(rec2["alive"])
        self._assert_no_secrets(state_dir, (secret, self.state.proxy_token), out, err)

        # exit when no daemon is running -> rc=0 cleanly
        rc_again, out_again, err_again = self._run_cli(
            ["exit", "--state", str(state_dir), "-j", *self._auth(secret)]
        )
        self.assertEqual(rc_again, 0, msg=err_again)
        self.assertFalse(json.loads(out_again)["daemon_exited"])
        self.assertEqual(self.state.deleted_runtimes, [rt_name])

    def test_exit_keep_runtimes_preserves_remote_runtimes(self) -> None:
        self.state.sync_lifecycle_to_list = True
        state_dir = self._new_state_dir()
        launch = self._acquire_bg(state_dir, "T4")
        rec = self._wait_job_terminal(state_dir, launch["job_id"])
        self.assertEqual(rec["effective_status"], "succeeded", msg=str(rec))
        daemon_pid = _daemon_pid(state_dir)

        rc, out, err = self._run_cli(
            ["exit", "--keep", "--state", str(state_dir), "-j", *self._auth()]
        )
        self.assertEqual(rc, 0, msg=err)
        payload = json.loads(out)
        self.assertTrue(payload["daemon_exited"])
        self.assertEqual(payload["released_runtimes"], [])
        self.assertEqual(self.state.deleted_runtimes, [])
        self.assertTrue(_wait_pid_gone(daemon_pid, timeout=15.0))
        self.assertFalse((state_dir / "daemon.json").exists())
        self.assertFalse((state_dir / "daemon.lock").exists())
        self.assertIn(rec["runtime"]["name"], self.state.runtimes_by_name)

    def test_exit_without_daemon_cleans_stale_files(self) -> None:
        state_dir = self._new_state_dir()
        # Completely absent state dir
        rc0, out0, err0 = self._run_cli(["exit", "--state", str(state_dir), "-j"])
        self.assertEqual(rc0, 0, msg=err0)
        self.assertFalse(json.loads(out0)["daemon_exited"])

        # Stale daemon.json (dead pid) + lock + tmp/
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "daemon.json").write_text(
            json.dumps({"pid": 999999999, "port": 9, "token": "x" * 64}), encoding="utf-8"
        )
        (state_dir / "daemon.lock").write_text("", encoding="utf-8")
        (state_dir / "tmp" / "keepalive_pkg").mkdir(parents=True)
        rc1, out1, err1 = self._run_cli(["exit", "--state", str(state_dir)])
        self.assertEqual(rc1, 0, msg=err1)
        self.assertFalse((state_dir / "daemon.json").exists())
        self.assertFalse((state_dir / "daemon.lock").exists())
        self.assertFalse((state_dir / "tmp").exists())
        self.assertEqual(self.state.deleted_runtimes, [])

    def test_cli_prefix_flags_reject_full_names_abbrevs_any_and_inconsistent_combos(self) -> None:
        """Verify full long names & extra abbrevs are rejected, ANY is rejected, and help matches behavior."""
        # 1) All removed full long flag names must fail argparse (SystemExit code 2)
        removed_full_flags = (
            ["--access-token", "tok", "specs"],
            ["--token-file", "tok.json", "specs"],
            ["--quota-project", "p", "specs"],
            ["--api-base-url", self.base_url, "specs"],
            ["acquire", "--accelerator", "T4"],
            ["acquire", "--accel", "T4", "--high-mem"],
            ["acquire", "--accel", "T4", "--runtime-id", "rt1"],
            ["acquire", "--accel", "T4", "--wait-timeout", "10"],
            ["acquire", "--accel", "T4", "--wait-interval", "1"],
            ["acquire", "--accel", "T4", "--wait-retries", "1"],
            ["acquire", "--accel", "T4", "--out-file", "x.json"],
            ["acquire", "--accel", "T4", "--foreground"],
            ["acquire", "--accel", "T4", "--log-file", "x.log"],
            ["acquire", "--accel", "T4", "--state-dir", "s"],
            ["acquire", "--stop"],
            ["acquire", "-s", "--job-id", "j1"],
            ["acquire", "-s", "--all"],
            ["acquire", "-s", "--stop-timeout", "5"],
            ["acquire", "--accel", "T4", "--json"],
            ["status", "--running-only"],
            ["list", "--variant", "GPU"],
            ["list", "--names-only"],
            ["long-keepalive", "--arm"],
            ["long-keepalive", "--interval", "60"],
            ["long-keepalive", "--data-dir", "d"],
            ["long-keepalive", "--config", "c.json"],
            ["long-keepalive", "--immediate"],
            ["exit", "--keep-runtimes"],
            ["--_singleton-daemon", "--state", "s"],
            ["--_sd", "--keepalive-interval", "10"],
        )
        for argv in removed_full_flags:
            with mock.patch.object(sys, "stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    crm.parse_args(argv)
            self.assertNotEqual(ctx.exception.code, 0, msg=f"Full flag should be rejected: {argv}")

        # 2) Partial truncations must be rejected (allow_abbrev=False)
        for abbrev_argv in (
            ["acquire", "--acc", "T4"],
            ["acquire", "--accel", "T4", "--foreg"],
            ["list", "--na"],
            ["exit", "--kee"],
        ):
            with mock.patch.object(sys, "stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    crm.parse_args(abbrev_argv)
            self.assertNotEqual(ctx.exception.code, 0, msg=f"Truncated abbrev should fail: {abbrev_argv}")

        # 3) acquire --accel ANY is rejected, while start_training.select_runtime_spec keeps ANY
        self.state.calls.clear()
        rc_any, out_any, err_any = self._run_cli(
            ["acquire", "--accel", "ANY", *self._auth()]
        )
        self.assertEqual(rc_any, 1)
        self.assertEqual(out_any, "")
        self.assertIn("ANY is not supported", err_any)
        self.assertEqual(self.state.calls, [])

        rest_client = start_training.ColabRestClient(access_token="tok-ok", base_url=self.base_url)
        any_spec = rest_client.select_runtime_spec(accelerator="ANY")
        self.assertEqual(any_spec["accelerator"], "L4")

        # 4) Pure local subcommands do NOT accept auth/API flags (neither after nor before subcommand)
        for local_cmd in ("stop", "status", "cancel-long-keepalive"):
            for auth_flag, auth_val in (
                ("--acc-tok", "t"),
                ("--tok", "t.json"),
                ("--quota", "q"),
                ("--api", self.base_url),
            ):
                with mock.patch.object(sys, "stderr", io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx_after:
                        crm.parse_args([local_cmd, auth_flag, auth_val])
                self.assertNotEqual(ctx_after.exception.code, 0)

                rc_before, _, err_before = self._run_cli([auth_flag, auth_val, local_cmd])
                self.assertEqual(rc_before, 1, msg=f"Expected rc=1 for {[auth_flag, auth_val, local_cmd]}")
                self.assertIn("ERROR:", err_before)

        # 5) Strict mode-specific & cross-flag validations
        with self._daemon_tmpdir() as tmpdir:
            state_dir = Path(tmpdir) / "rm_state"
            strict_bad_cases = (
                ["acquire", "-s", "--wait-t", "300", "--state", str(state_dir)],
                ["acquire", "-s", "--wait-i", "3", "--state", str(state_dir)],
                ["acquire", "-s", "--wait-r", "99", "--state", str(state_dir)],
                ["acquire", "-s", "--acc-tok", "tok", "--state", str(state_dir)],
                ["--acc-tok", "tok", "acquire", "-s", "--state", str(state_dir)],
                ["acquire", "--accel", "T4", "--stop-t", "5", "--state", str(state_dir)],
                ["status", "job-1", "--accel", "T4", "--state", str(state_dir)],
                ["status", "job-1", "--run", "--state", str(state_dir)],
                ["list", "--names", "--out", str(Path(tmpdir) / "out.json"), *self._auth()],
                ["exit", "--keep", "--wait-t", "120", "--state", str(state_dir)],
            )
            for argv in strict_bad_cases:
                rc_bad, _, err_bad = self._run_cli(argv)
                self.assertEqual(rc_bad, 1, msg=f"Expected rc=1 for {argv}")
                self.assertIn("ERROR:", err_bad, msg=f"Expected ERROR for {argv}")

        # 6) Help output across root and all subcommands matches actual flags & excludes ANY / auth on local cmds
        parser = crm.build_parser()
        root_help = parser.format_help()
        self.assertIn("--acc-tok", root_help)
        self.assertNotIn("--access-token", root_help)

        subparsers_action = next(a for a in parser._actions if getattr(a, "choices", None) is not None)
        for cmd_name, subp in subparsers_action.choices.items():
            sub_help = subp.format_help()
            for legacy in (
                "--access-token",
                "--token-file",
                "--quota-project",
                "--api-base-url",
                "--accelerator",
                "--high-mem",
                "--runtime-id",
                "--wait-timeout",
                "--wait-interval",
                "--wait-retries",
                "--out-file",
                "--foreground",
                "--log-file",
                "--state-dir",
                "--stop-timeout",
                "--job-id",
                "--running-only",
                "--variant",
                "--names-only",
                "--data-dir",
                "--config",
                "--interval",
                "--immediate",
                "--keep-runtimes",
            ):
                self.assertNotIn(legacy, sub_help, msg=f"{cmd_name} --help leaked legacy {legacy}")
            if cmd_name in ("stop", "status", "cancel-long-keepalive"):
                for auth_opt in ("--acc-tok", "--tok", "--quota", "--api"):
                    self.assertNotIn(auth_opt, sub_help, msg=f"{cmd_name} --help should omit {auth_opt}")
            if cmd_name == "acquire":
                self.assertNotIn("ANY", sub_help)
                self.assertIn("--accel", sub_help)


if __name__ == "__main__":
    unittest.main()
